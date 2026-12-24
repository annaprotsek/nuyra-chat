import json
import re
from datetime import datetime, timedelta
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from google.genai import errors as gemini_errors
from groq import APIError, Groq
from pydantic import BaseModel

import db
import knowledge
from mcp_client import mcp_servers
from tools import TOOLS, run_tool

load_dotenv()  # читаємо GROQ_API_KEY з .env

MODEL = "openai/gpt-oss-120b"
SYSTEM_PROMPT = (
    "Ти NUYRA — помічник. Відповідай тією мовою, якою пише користувач: "
    "українською або англійською. Для дати й часу, обчислень і погоди "
    "завжди користуйся інструментами, а не вгадуй. "
    "Якщо питання може стосуватися документів з бази знань — спершу шукай "
    "відповідь там (search_knowledge) і спирайся на знайдене, називаючи документ; "
    "якщо там цього немає — так і скажи, а потім відповідай сама. "
    "Коли користуєшся пошуком в інтернеті (search_web), спирайся на знайдені сторінки "
    "і вставляй посилання прямо в текст у форматі Markdown: [назва сайту](url). "
    "Ніколи не використовуй дужки 【】 і позначки на кшталт 【link1】 — лише [назва](url). "
    "Коли працюєш з Google Docs, Sheets чи Slides, завжди давай посилання на файл "
    "у форматі [назва файлу](url)."
)
MAX_TOOL_STEPS = 5  # скільки разів поспіль модель може викликати інструменти
MAX_WEB_SEARCHES = 2  # скільки пошуків в інтернеті на одну відповідь (економимо запити Tavily)
TITLE_PROMPT = (
    "You name chats. You get the first user message inside <message> tags. "
    "Do NOT answer it. Reply only with a short chat title (2-5 words) "
    "in the SAME language as the message (Ukrainian or English). "
    "No quotes, no final period, no formatting."
)
INDEX_HTML = Path(__file__).parent / "static" / "index.html"
QDRANT_DOWN = "База знань недоступна — перевір, чи запущений Qdrant (docker compose up -d)"

client = Groq()
db.init_db()  # створюємо таблиці (і переносимо стару історію) при старті сервера

app = FastAPI()


class ChatRequest(BaseModel):
    message: str
    use_knowledge: bool = True  # перемикач «Файли чату» у полі вводу
    use_web: bool = False       # перемикач «Пошук в інтернеті»
    services: list[str] = []    # увімкнені MCP-сервери з mcp_servers.json, напр. ["google", "github"]
    use_google: bool = False    # старий перемикач «Google» = services ["google"]


class RegenerateRequest(BaseModel):
    use_knowledge: bool = True
    use_web: bool = False
    services: list[str] = []
    use_google: bool = False


class RenameRequest(BaseModel):
    title: str


class ActionRequest(BaseModel):
    approve: bool               # «Так» — виконати дію в Google, «Ні» — скасувати
    use_knowledge: bool = True  # перемикачі — для відповіді NUYRA після дії
    use_web: bool = False
    services: list[str] = []


def enabled_services(req):
    """Які MCP-сервери користувач увімкнув у цьому запиті."""
    services = set(getattr(req, "services", []) or [])
    if getattr(req, "use_google", False):
        services.add("google")
    return services


def get_chat_or_404(chat_id):
    chat = db.get_chat(chat_id)
    if chat is None:
        raise HTTPException(status_code=404, detail="Чат не знайдено")
    return chat


def generate_title(first_message):
    """Окремий короткий запит: NUYRA придумує назву за першим повідомленням."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": TITLE_PROMPT},
            {"role": "user", "content": f"<message>{first_message}</message>"},
        ],
    )
    # беремо лише перший рядок і знімаємо лапки та Markdown-зірочки
    title = (response.choices[0].message.content.strip().splitlines() or [""])[0]
    title = title.strip("\"«»*# ")
    return title[:60] or db.NEW_CHAT_TITLE


def collect_sources(tool_name, tool_result, sources):
    """Запам'ятовуємо, звідки взято відповідь, щоб показати під нею «Джерело»:
    з бази знань — файл і сторінку (PDF) або розділ (DOCX);
    з інтернету — назву сторінки й посилання."""
    try:
        found = json.loads(tool_result)
    except ValueError:
        return
    if not isinstance(found, list):
        return  # «нічого не знайдено» або помилка
    for item in found:
        if tool_name == "search_web":
            source = {"type": "web", "title": item["title"], "url": item["url"]}
            if any(s.get("url") == source["url"] for s in sources):
                continue
        else:
            source = {"file": item["file"], "page": item["page"], "section": item.get("section")}
            if source in sources:
                continue
        sources.append(source)


MAX_WEB_SOURCES = 5  # скільки сайтів максимум показуємо під відповіддю
GOOGLE_KINDS = {  # частина посилання → вид чипа (іконка під відповіддю)
    "docs.google.com/document/": "doc",
    "docs.google.com/spreadsheets/": "sheet",
    "docs.google.com/presentation/": "slides",
    "mail.google.com/": "mail",
    "google.com/calendar/": "event",
    "github.com/": "github",
}


def collect_google_source(tool_result, sources):
    """Файл, лист чи подія Google, які NUYRA прочитала чи створила, — чип-посилання під відповіддю.
    Результати пошуку (drive_search, gmail_search, calendar_list_events) не беремо:
    там лише список знайденого, а не прочитане."""
    try:
        found = json.loads(tool_result)
    except ValueError:
        return
    if not isinstance(found, dict):
        return
    url = found.get("url") or (found.get("issue") or {}).get("url") or ""  # GitHub: {"issue": {"url"}}
    if not found.get("title") and "/issues/" in url:
        found["title"] = "GitHub issue #" + url.rstrip("/").rsplit("/", 1)[-1]
    if "api.github.com" in url:
        return  # технічна адреса API, а не сторінка для людини
    kind = next((k for part, k in GOOGLE_KINDS.items() if part in url), None)
    if not kind or any(s.get("url") == url for s in sources):
        return
    source = {"type": "google", "kind": kind, "title": found.get("title") or url, "url": url}
    if kind == "event" and found.get("start"):
        source["date"] = str(found["start"])[:10]  # «· 28 груд» у чипі
    sources.append(source)


# що NUYRA зробила — для блоку «Зроблено за N кроків» під відповіддю
STEP_TEXTS = {
    "search_knowledge": "Пошукала в базі знань",
    "search_web": "Пошукала в інтернеті",
    "drive_search": "Пошукала в Google Drive",
    "docs_read": "Прочитала документ",
    "sheets_read": "Прочитала таблицю",
    "slides_read": "Прочитала презентацію",
    "gmail_search": "Пошукала листи в Gmail",
    "gmail_read": "Прочитала лист",
    "calendar_list_events": "Подивилась календар",
    "get_me": "Перевірила акаунт GitHub",
    "search_repositories": "Пошукала репозиторії на GitHub",
    "get_file_contents": "Прочитала файл на GitHub",
    "list_commits": "Подивилась коміти",
    "list_issues": "Подивилась issues",
    "issue_read": "Прочитала issue",
    "list_pull_requests": "Подивилась pull requests",
    "pull_request_read": "Прочитала pull request",
}
FOUND_LISTS = (("files", "файл", "файли", "файлів"), ("messages", "лист", "листи", "листів"),
               ("events", "подія", "події", "подій"), ("results", "результат", "результати", "результатів"))


def describe_step(name, result):
    # крок для користувача: «Прочитала таблицю · «Графік лабораторних»» або «Подивилась календар · 2 події»
    step = {"text": STEP_TEXTS.get(name) or mcp_servers.describe(name)[0] or name}
    try:
        found = json.loads(result)
    except (TypeError, ValueError):
        return step
    if isinstance(found, dict):
        if found.get("error"):
            step["detail"] = "не вдалося"
        elif found.get("title"):
            step["detail"] = f"«{found['title']}»"
        else:
            for key, one, few, many in FOUND_LISTS:
                if isinstance(found.get(key), list):
                    count = len(found[key])
                    step["detail"] = plural(count, one, few, many) if count else "нічого не знайшла"
                    break
    elif isinstance(found, list):
        step["detail"] = plural(len(found), "результат", "результати", "результатів") if found else "нічого не знайшла"
    return step


def keep_cited_sources(answer, sources):
    """Сайтів після пошуку буває багато. Лишаємо ті, на які модель справді послалась
    у відповіді; якщо не послалась ні на який — перші MAX_WEB_SOURCES. Файли не чіпаємо."""
    web = [s for s in sources if s.get("type") == "web"]
    cited = [s for s in web if s["url"] in (answer or "")]
    keep = (cited or web)[:MAX_WEB_SOURCES]
    return [s for s in sources if s.get("type") != "web" or s in keep]


def mcp_tools(services):
    """Інструменти з увімкнених MCP-серверів — і ті, що читають, і ті, що змінюють.
    Які з них змінюють, сервер каже анотацією readOnlyHint=False; такі агент
    не виконує сам, а чекає на «Так» від користувача (див. run_agent)."""
    return mcp_servers.tools(services) if services else []


# ---------- ✋ дії в MCP-сервісах, які чекають на «Так / Ні» ----------

# що бачить користувач у картці: «Сервіс · дія», підписи кнопок і що написати після виконання
ACTION_KINDS = {
    # tool: (service, підзаголовок, кнопка «Так», після виконання, посилання)
    "docs_create": ("google", "Google Docs · створити документ", "Так, створити", "Документ створено", "Відкрити в Google Docs"),
    "docs_append_text": ("google", "Google Docs · дописати текст", "Так, дописати", "Текст дописано", "Відкрити в Google Docs"),
    "sheets_create": ("google", "Google Sheets · створити таблицю", "Так, створити", "Таблицю створено", "Відкрити в Google Sheets"),
    "sheets_append_rows": ("google", "Google Sheets · додати рядки", "Так, додати", "Рядки додано", "Відкрити в Google Sheets"),
    "slides_create": ("google", "Google Slides · створити презентацію", "Так, створити", "Презентацію створено", "Відкрити в Google Slides"),
    "slides_add_slide": ("google", "Google Slides · додати слайд", "Так, додати", "Слайд додано", "Відкрити в Google Slides"),
    "gmail_create_draft": ("gmail", "Gmail · створити чернетку", "Так, створити чернетку", "Чернетку створено", "Відкрити в Gmail"),
    "calendar_create_event": ("calendar", "Google Calendar · створити подію", "Так, додати подію", "Подію додано", "Відкрити в Calendar"),
}
PREVIEW_ROWS = 50   # стільки рядків таблиці передаємо в картку (видно 3, решта — «Показати повністю»)
MONTHS = ["СІЧ", "ЛЮТ", "БЕР", "КВІТ", "ТРАВ", "ЧЕРВ", "ЛИП", "СЕРП", "ВЕР", "ЖОВТ", "ЛИСТ", "ГРУД"]
WEEKDAYS = ["понеділок", "вівторок", "середа", "четвер", "п’ятниця", "субота", "неділя"]


def plural(n, one, few, many):
    """1 рядок, 2 рядки, 5 рядків."""
    if n % 10 == 1 and n % 100 != 11:
        return f"{n} {one}"
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return f"{n} {few}"
    return f"{n} {many}"


def event_when(args):
    """Блок дати («ГРУД / 28 / понеділок») і час «10:00–11:00» для картки події."""
    start, end = str(args.get("start", "")), str(args.get("end", ""))
    try:
        begin = datetime.fromisoformat(start if not args.get("all_day") else start[:10])
    except ValueError:
        return None, start.replace("T", " ")
    date = {"month": MONTHS[begin.month - 1], "day": str(begin.day), "weekday": WEEKDAYS[begin.weekday()]}
    if args.get("all_day"):
        last = end[:10] if end else ""
        if last and last != start[:10] and len(last) == 10:
            return date, f"увесь день, до {last[8:10]}.{last[5:7]}"
        return date, "увесь день"
    try:
        finish = datetime.fromisoformat(end) if end else begin + timedelta(hours=1)  # як у calendar_create_event
    except ValueError:
        return date, begin.strftime("%H:%M")
    if finish.date() != begin.date():
        return date, f"{begin:%H:%M} — {finish:%d.%m %H:%M}"
    return date, f"{begin:%H:%M}–{finish:%H:%M}"


def describe_action(tool, args):
    """Картка для користувача. Її складає сервер з ТИХ САМИХ параметрів, що підуть
    у сервіс, — тож модель не може написати одне, а зробити інше."""
    if tool in ("issue_write", "add_issue_comment"):
        return describe_github_action(tool, args)
    if tool not in ACTION_KINDS:
        return describe_other_action(tool, args)
    service, subtitle, approve, done, open_label = ACTION_KINDS[tool]
    card = {"service": service, "subtitle": subtitle, "heading": str(args.get("title", "")),
            "approve": approve, "done": done, "open": open_label, "fields": [], "text": None}
    fields = card["fields"]
    if "title" in args and tool.endswith("_create") and tool != "calendar_create_event":
        fields.append(["Назва", str(args["title"])])
    for key, label in (("document", "Документ"), ("spreadsheet", "Таблиця"),
                       ("presentation", "Презентація"), ("sheet", "Аркуш")):
        if args.get(key):
            fields.append([label, str(args[key])])

    if tool in ("docs_create", "docs_append_text"):
        card["text"] = str(args.get("text", ""))
        fields.append(["Обсяг", plural(len(card["text"]), "символ", "символи", "символів")])
        if tool == "docs_append_text":
            card["heading"] = "Дописати в документ"
    elif tool in ("sheets_create", "sheets_append_rows"):
        rows = [[str(c) for c in row] for row in (args.get("rows") or [])]
        columns = max((len(r) for r in rows), default=0)
        # у новій таблиці перший рядок — заголовок; при дописуванні всі рядки — дані
        header = rows[0] if tool == "sheets_create" and len(rows) > 1 else None
        body = rows[1:] if header else rows
        card["table"] = {"header": header, "rows": body[:PREVIEW_ROWS], "more": max(0, len(body) - PREVIEW_ROWS)}
        fields.append(["Обсяг", f"{plural(len(body), 'рядок', 'рядки', 'рядків')} · "
                                f"{plural(columns, 'стовпець', 'стовпці', 'стовпців')}"])
        if tool == "sheets_append_rows":
            card["heading"] = "Нові рядки в таблиці"
    elif tool == "slides_create":
        slides = args.get("slides") or []
        card["slides"] = {"items": [str(sl.get("title", "")) for sl in slides], "more": 0}
        fields.append(["Обсяг", plural(len(slides), "слайд", "слайди", "слайдів")])
    elif tool == "slides_add_slide":
        fields.append(["Заголовок слайда", str(args.get("title", ""))])
        card["text"] = str(args.get("body", "")) or None
    elif tool == "gmail_create_draft":
        card["heading"] = str(args.get("subject", "")) or "Чернетка листа"
        fields += [["Кому", str(args.get("to", ""))], ["Тема", str(args.get("subject", ""))]]
        if args.get("reply_to_message_id"):
            fields.append(["Відповідь на лист", "так, у тій самій розмові"])
        card["text"] = str(args.get("body", ""))
        card["letter"] = True   # показати як лист на білому тлі
        card["note"] = "Лише чернетка — надішлеш сама в Gmail"
    elif tool == "calendar_create_event":
        card["event"], when = event_when(args)
        fields.append(["Час", when])
        if args.get("location"):
            fields.append(["Місце", str(args["location"])])
        card["text"] = str(args.get("description", "")) or None
    card["title"] = card["heading"] or subtitle  # старе поле: так картку зрозуміє й старий фронтенд
    return card


GITHUB_STATES = {"open": "відкритий", "closed": "закритий"}


def describe_github_action(tool, args):
    """Картка для GitHub: українською, з репозиторієм і номером issue,
    а якщо модель передала параметр, якого тут немає, — його теж видно (нічого не ховаємо)."""
    repo = f"{args.get('owner', '?')}/{args.get('repo', '?')}"
    number = f"#{args.get('issue_number', '?')}"
    fields = [["Репозиторій", repo]]
    card = {"service": "github", "fields": fields, "code_fields": ["Репозиторій"],
            "open": "Відкрити на GitHub", "markdown": True, "text": str(args.get("body", "")) or None}
    known = {"owner", "repo", "method", "issue_number", "title", "body", "state", "labels"}
    state = GITHUB_STATES.get(str(args.get("state", "")).lower(), str(args.get("state", ""))) if args.get("state") else ""
    if tool == "add_issue_comment":
        card.update(subtitle="GitHub · додати коментар", heading=f"Коментар до issue {number}",
                    approve="Так, додати коментар", done="Коментар додано")
        fields.append(["Issue", number])
    elif args.get("method") == "update":
        card.update(subtitle="GitHub · змінити issue",
                    heading=f"Issue {number}" + (f" → {state}" if state else ""),
                    approve={"закритий": "Так, закрити", "відкритий": "Так, відкрити знову"}.get(state, "Так, змінити"),
                    done={"закритий": "Issue закрито", "відкритий": "Issue відкрито знову"}.get(state, "Issue змінено"))
        fields.append(["Issue", number + (f" {args['title']}" if args.get("title") and not args.get("body") else "")])
        if state:
            card["change"] = {"label": "Зміна", "to": state}  # «Зміна: → закритий»
    else:
        card.update(subtitle="GitHub · створити issue", heading=str(args.get("title", "")) or "Нове issue",
                    approve="Так, створити issue", done="Issue створено")
    if args.get("title") and (tool != "issue_write" or args.get("method") != "update" or args.get("body")):
        fields.append(["Назва", str(args["title"])])
    if args.get("labels"):
        card["labels"] = [str(label) for label in args["labels"]]
    for key, value in args.items():
        if key not in known:
            fields.append([key, value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)])
    card["title"] = card["heading"]
    return card


def describe_other_action(tool, args):
    """Картка для інструментів інших MCP-серверів: опис від сервера і всі параметри як є."""
    title, server = mcp_servers.describe(tool)
    fields = []
    text = None
    for key, value in args.items():
        value = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        if len(value) > 120 and text is None:
            text = value  # довгий параметр (текст листа, тіло issue) — окремим блоком повністю
            fields.append([key, plural(len(value), "символ", "символи", "символів")])
        else:
            fields.append([key, value])
    return {"service": mcp_servers.owner_id(tool), "subtitle": f"{server or 'Сервіс'} · {tool}",
            "heading": title, "title": title, "approve": "Так, виконати", "done": "Виконано",
            "open": "Відкрити", "fields": fields, "text": text}


def action_link(result):
    """Посилання «Відкрити в …» з результату інструмента (GitHub дає адресу API — перетворюємо)."""
    if not isinstance(result, dict):
        return ""
    issue = result.get("issue") if isinstance(result.get("issue"), dict) else {}
    url = result.get("html_url") or issue.get("html_url") or result.get("url") or issue.get("url") or ""
    match = re.match(r"https://api\.github\.com/repos/([^/]+/[^/]+)/(issues|pulls)/(\d+)", url)
    if match:
        url = f"https://github.com/{match[1]}/{match[2]}/{match[3]}"
    return url if url.startswith("https://") else ""


def propose_action(tool, arguments_json):
    """Дія, яку модель хоче виконати, — зберігаємо її замість виконання."""
    try:
        args = json.loads(arguments_json or "{}")
    except ValueError:
        return None
    return {"tool": tool, "server": mcp_servers.owner_id(tool), "arguments": args,
            "preview": describe_action(tool, args), "status": "pending"}


ACTION_STATUS_NOTE = {
    "done": "виконано",
    "failed": "не вдалося",
    "declined": "користувач відмовився, дію не виконано",
    "running": "виконується",
    "pending": "чекає на підтвердження",
}


def available_tools(use_knowledge, use_web, services=()):
    """Інструменти, які модель може викликати: вимкнені перемикачами — прибираємо,
    тоді модель про них просто не знає. Свої (tools.py) + з MCP-сервера Google."""
    hidden = set()
    if not use_knowledge:
        hidden.add("search_knowledge")
    if not use_web:
        hidden.add("search_web")
    return [t for t in TOOLS if t["function"]["name"] not in hidden] + mcp_tools(services)


def run_agent(history, chat_id, use_knowledge=True, use_web=False, services=(), sources=None, steps=None):
    """Цикл агента: модель або відповідає, або просить викликати інструмент.
    Ми викликаємо його, додаємо результат в історію і питаємо модель знову.
    chat_id — щоб search_knowledge шукав лише у файлах цього чату.
    Інструменти MCP виконує не tools.py, а їхній MCP-сервер (через mcp_client).
    Інструмент MCP, що ЗМІНЮЄ дані, агент не виконує: зупиняється і повертає
    дію, яку користувач має підтвердити кнопкою «Так».
    steps — список, у який дописуємо зроблені кроки (для «Зроблено за N кроків»).
    Повертає (відповідь, джерела, дія на підтвердження або None)."""
    tools = available_tools(use_knowledge, use_web, services)
    mcp_names = {t["function"]["name"] for t in mcp_tools(services)}
    write_names = {name for name in mcp_names if not mcp_servers.is_read_only(name)}
    sources = sources if sources is not None else []
    steps = steps if steps is not None else []
    web_searches = 0
    for _ in range(MAX_TOOL_STEPS):
        message = client.chat.completions.create(
            model=MODEL, messages=history, tools=tools
        ).choices[0].message
        if not message.tool_calls:
            # інструменти не потрібні — це фінальна відповідь
            return message.content, keep_cited_sources(message.content, sources), None

        # модель хоче щось змінити (Google, GitHub…) — не виконуємо, а питаємо користувача
        # (якщо змін кілька — беремо першу, решту модель запропонує після відповіді)
        write_call = next((c for c in message.tool_calls if c.function.name in write_names), None)
        action = write_call and propose_action(write_call.function.name, write_call.function.arguments)
        if action:
            steps.append({"text": "Підготувала картку для «Так»", "detail": action["preview"].get("heading") or ""})
            text = (message.content or "").strip() or ACTION_INTRO
            return text, keep_cited_sources(text, sources), action

        # запам'ятовуємо, які інструменти модель попросила…
        history.append({
            "role": "assistant",
            "content": message.content,
            "tool_calls": [call.model_dump() for call in message.tool_calls],
        })
        # …і додаємо результат кожного з них
        for call in message.tool_calls:
            name = call.function.name
            if name == "search_web" and web_searches >= MAX_WEB_SEARCHES:
                # модель любить шукати ще і ще — кожен пошук коштує запит Tavily
                result = "Ліміт пошуків в інтернеті для цієї відповіді вичерпано — відповідай за вже знайденим."
            elif name in write_names:
                # сюди потрапляємо, лише якщо параметри дії не розібрались, — без підтвердження
                # інструменти запису не виконуються НІКОЛИ
                result = '{"error": "Некоректні параметри — спробуй ще раз"}'
            elif name in mcp_names:
                result = mcp_servers.call(name, call.function.arguments)  # виклик через MCP (лише читання)
                collect_google_source(result, sources)
            else:
                result = run_tool(name, call.function.arguments, chat_id)
                web_searches += name == "search_web"
            if name in ("search_knowledge", "search_web"):
                collect_sources(name, result, sources)
            if name not in write_names:
                steps.append(describe_step(name, result))
            history.append({
                "role": "tool",
                "tool_call_id": call.id,  # щоб модель знала, на який виклик це відповідь
                "content": result,
            })

    # кроки скінчились, а модель усе ще хоче інструменти — просимо відповісти
    # за тим, що вже знайдено, без нових викликів (tool_choice="none")
    answer = client.chat.completions.create(
        model=MODEL, messages=history, tools=tools, tool_choice="none"
    ).choices[0].message.content
    if not answer:
        answer = "Вибач, я заплуталась в інструментах. Спробуй перефразувати питання."
    return answer, keep_cited_sources(answer, sources), None


ACTION_INTRO = "Ось що я пропоную зробити — натисни «Так», щоб виконати, або «Ні», щоб скасувати."


def knowledge_note(chat_id, use_knowledge=True):
    """Підказка для моделі: які документи зараз є в базі знань цього чату."""
    if not use_knowledge:
        return "\n\nКористувач вимкнув базу знань — відповідай без неї."
    try:
        files = [doc["file"] for doc in knowledge.list_documents(chat_id)]
    except Exception:
        return "\n\nБаза знань зараз недоступна."  # Qdrant не запущений — чат працює і без неї
    if not files:
        return "\n\nБаза знань цього чату порожня."
    return "\n\nДокументи в базі знань цього чату: " + ", ".join(files)


def web_note(use_web=False):
    """Підказка для моделі: чи можна зараз шукати в інтернеті."""
    if use_web:
        return "\n\nПошук в інтернеті увімкнено — для свіжої інформації користуйся search_web."
    return (
        "\n\nПошук в інтернеті вимкнено. Якщо питання потребує свіжої інформації "
        "(новини, події, ціни), чесно скажи, що можеш не знати останніх даних, і порадь "
        "увімкнути перемикач «Пошук в інтернеті» під полем вводу."
    )


def services_note(services=()):
    """Підказка для моделі про MCP-сервіси: які увімкнені (з інструкціями від самих
    серверів), які не підключені, а які користувач може увімкнути."""
    status = mcp_servers.status()
    on = [sid for sid in services if status.get(sid, {}).get("connected")]
    broken = [f"{status[sid]['label']} ({status[sid]['reason']})"
              for sid in services if sid in status and not status[sid]["connected"]]
    off = [s["label"] for sid, s in status.items() if sid not in services]
    note = ""
    if on:
        note += "\n\nУвімкнені сервіси: " + ", ".join(status[sid]["label"] for sid in on) + "."
        for text in mcp_servers.instructions(on):
            note += "\n- " + text
        note += ("\nКоли користувач просить щось створити чи змінити в сервісі — НЕ питай дозволу "
                 "текстом, а одразу викликай потрібний інструмент з повним готовим вмістом: NUYRA сама "
                 "покаже користувачу картку з цією дією і кнопками «Так / Ні» і виконає її лише після «Так». "
                 "Пропонуй одну зміну за раз і не кажи, що її вже зроблено, доки не отримаєш результат.")
    if broken:
        note += "\n\nНе підключені сервіси: " + "; ".join(broken) + " — скажи про це користувачу, якщо вони потрібні."
    if off:
        note += ("\n\nВимкнені сервіси: " + ", ".join(off) + ". Якщо користувач просить щось із них — "
                 "порадь увімкнути потрібний сервіс під полем вводу.")
    return note


def history_message(m, live_action_id=None):
    """Повідомлення з бази у форматі Groq. Дію в Google, на яку щойно відповів
    користувач (live_action_id), подаємо як справжній виклик інструмента з результатом —
    так модель продовжує розмову, ніби сама його викликала. Старіші дії — коротким
    підписом у тексті, щоб модель пам'ятала, що вже зроблено."""
    action = m.get("action")
    if not action:
        return [{"role": m["role"], "content": m["content"]}]
    if m["id"] == live_action_id:
        call_id = f"action_{m['id']}"
        return [
            {"role": "assistant", "content": m["content"], "tool_calls": [{
                "id": call_id, "type": "function",
                "function": {"name": action["tool"],
                             "arguments": json.dumps(action["arguments"], ensure_ascii=False)},
            }]},
            {"role": "tool", "tool_call_id": call_id,
             "content": json.dumps(action.get("result"), ensure_ascii=False)},
        ]
    result = action.get("result") or {}
    url = result.get("url", "") if isinstance(result, dict) else ""
    note = f"\n\n[{action['preview']['title']}: {ACTION_STATUS_NOTE.get(action['status'], action['status'])}{' — ' + url if url else ''}]"
    return [{"role": "assistant", "content": m["content"] + note}]


def build_history(messages, chat_id, use_knowledge=True, use_web=False, services=(), live_action_id=None):
    """System prompt + історія чату у форматі Groq (лише role і content, без id)."""
    system = (SYSTEM_PROMPT + knowledge_note(chat_id, use_knowledge) + web_note(use_web)
              + services_note(services))
    history = [{"role": "system", "content": system}]
    for m in messages:
        history += history_message(m, live_action_id)
    return history


@app.get("/")
def index():
    return FileResponse(INDEX_HTML)  # віддаємо сторінку чату


@app.get("/mcp/status")
def mcp_status():
    """Стан MCP-серверів з mcp_servers.json: {"google": {"label", "connected", "reason"?}, ...}"""
    return mcp_servers.status()


@app.post("/mcp/{service_id}/check")
def mcp_check(service_id: str):
    """Кнопка «Ще раз» / «Перевірити зараз»: заново підключаємось до сервера.
    .env перечитуємо — щоб щойно доданий GITHUB_TOKEN підхопився без перезапуску NUYRA."""
    load_dotenv(override=True)
    result = mcp_servers.check(service_id)
    if result is None:
        raise HTTPException(404, "Немає такого сервісу")
    return result


@app.get("/google/status")
def google_status():
    """Чи підключений Google (для статусу біля перемикача «Google»)."""
    return mcp_servers.status().get("google", {"connected": False, "reason": "Немає в mcp_servers.json"})


@app.get("/chats")
def list_chats():
    """Список для бічної панелі. files_count — скільки файлів у базі знань чату
    (скріпка біля назви)."""
    chats = db.list_chats()
    try:
        counts = knowledge.count_files_by_chat()
    except Exception:
        counts = {}  # Qdrant не запущений — список чатів усе одно показуємо
    for chat in chats:
        chat["files_count"] = counts.get(chat["id"], 0)
    return chats


@app.post("/chats", status_code=201)
def create_chat():
    return db.create_chat()


@app.patch("/chats/{chat_id}")
def rename_chat(chat_id: int, req: RenameRequest):
    get_chat_or_404(chat_id)
    title = req.title.strip()[:60]
    if not title:
        raise HTTPException(status_code=400, detail="Назва порожня")
    db.rename_chat(chat_id, title)
    return db.get_chat(chat_id)


@app.delete("/chats/{chat_id}", status_code=204)
def delete_chat(chat_id: int):
    get_chat_or_404(chat_id)
    # спершу база знань: якщо Qdrant недоступний, чат не чіпаємо,
    # інакше його файли лишилися б у Qdrant назавжди, нікому не видимі
    try:
        knowledge.delete_chat_documents(chat_id)
    except Exception:
        raise HTTPException(status_code=503, detail=QDRANT_DOWN)
    db.delete_chat(chat_id)


@app.get("/chats/{chat_id}/messages")
def chat_messages(chat_id: int):
    get_chat_or_404(chat_id)
    return db.get_messages(chat_id)


@app.post("/chats/{chat_id}/messages")
def send_message(chat_id: int, req: ChatRequest):
    chat = get_chat_or_404(chat_id)
    text = req.message.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Повідомлення порожнє")

    # нове повідомлення замість відповіді на картку «Так / Ні» — ту дію скасовуємо
    db.decline_pending_actions(chat_id)
    # модель нічого не пам'ятає, тому щоразу надсилаємо всю історію чату
    previous = db.get_messages(chat_id)
    services = enabled_services(req)
    history = build_history(previous, chat_id, req.use_knowledge, req.use_web, services)
    history.append({"role": "user", "content": text})

    steps = []
    try:
        answer, sources, action = run_agent(history, chat_id, req.use_knowledge, req.use_web, services, steps=steps)
    except APIError:
        raise HTTPException(status_code=502, detail="Groq не відповів, спробуй ще раз")

    # зберігаємо обидва повідомлення лише коли відповідь успішна
    user_message = db.add_message(chat_id, "user", text)
    assistant_message = db.add_message(chat_id, "assistant", answer, sources, action, steps)

    title = chat["title"]
    if not previous:  # це перше повідомлення в чаті — час придумати назву
        try:
            title = generate_title(text)
            db.rename_chat(chat_id, title)
        except APIError:
            pass  # назва не критична: якщо не вийшло, лишається «Новий чат»

    return {"title": title, "messages": [user_message, assistant_message]}


@app.post("/chats/{chat_id}/regenerate")
def regenerate(chat_id: int, req: RegenerateRequest | None = None):
    req = req or RegenerateRequest()  # старий фронт міг не надсилати тіло запиту
    get_chat_or_404(chat_id)
    messages = db.get_messages(chat_id)
    if not messages or messages[-1]["role"] != "assistant":
        raise HTTPException(status_code=400, detail="Немає відповіді, яку можна перегенерувати")

    old_answer = messages.pop()  # просимо модель відповісти так, ніби старої відповіді не було
    try:
        services = enabled_services(req)
        history = build_history(messages, chat_id, req.use_knowledge, req.use_web, services)
        steps = []
        answer, sources, action = run_agent(history, chat_id, req.use_knowledge, req.use_web, services, steps=steps)
    except APIError:
        raise HTTPException(status_code=502, detail="Groq не відповів, спробуй ще раз")

    db.delete_message(old_answer["id"])  # стару відповідь видаляємо лише після успіху
    return db.add_message(chat_id, "assistant", answer, sources, action, steps)


@app.post("/chats/{chat_id}/actions/{message_id}")
def answer_action(chat_id: int, message_id: int, req: ActionRequest):
    """Кнопки «Так / Ні» під карткою дії. «Так» — виконуємо інструмент на його
    MCP-сервері; «Ні» — ні. В обох випадках NUYRA потім відповідає новим повідомленням."""
    get_chat_or_404(chat_id)
    message = db.get_message(message_id)
    if not message or message["chat_id"] != chat_id or not message["action"]:
        raise HTTPException(status_code=404, detail="Дію не знайдено")
    if not db.claim_action(message_id, retry=req.approve):  # pending (або failed — «Спробувати ще») → running
        raise HTTPException(status_code=409, detail="Цю дію вже виконано або скасовано")

    action = message["action"]
    if req.approve:
        raw = mcp_servers.call(action["tool"], json.dumps(action["arguments"], ensure_ascii=False),
                               server_id=action.get("server", "google"))
        try:
            result = json.loads(raw)
        except ValueError:
            result = {"text": raw}
        status = "failed" if isinstance(result, dict) and "error" in result else "done"
        if status == "done" and isinstance(result, dict) and action_link(result):
            result["link"] = action_link(result)  # для кнопки «Відкрити в …» у картці
    else:
        result = {"declined": "Користувач натиснув «Ні» — дію не виконано. "
                              "Не пропонуй її знову, доки користувач сам не попросить."}
        status = "declined"
    db.finish_action(message_id, status, result)

    if status == "declined":
        # без моделі: інакше вона охоче пропонує ту саму дію знову
        reply = db.add_message(chat_id, "assistant", action_fallback(status, result))
        updated = db.get_message(message_id)
        updated.pop("chat_id")
        return {"action_message": updated, "message": reply}

    # NUYRA продовжує розмову, знаючи результат (і може запропонувати наступну дію)
    messages = db.get_messages(chat_id)
    messages = messages[: next(i for i, m in enumerate(messages) if m["id"] == message_id) + 1]
    sources = []
    if status == "done":
        collect_google_source(json.dumps(result), sources)
    # перший крок — сама дія, яку користувач підтвердив
    done_text = (action["preview"].get("done") or "Виконала дію") if status == "done" else "Дія не вдалася"
    steps = [{"text": done_text, "detail": "ти відповіла «Так»"}]
    try:
        # сервер цієї дії лишаємо увімкненим, щоб модель могла продовжити роботу з ним
        services = enabled_services(req) | {action.get("server", "google")}
        history = build_history(messages, chat_id, req.use_knowledge, req.use_web, services, message_id)
        answer, sources, next_action = run_agent(history, chat_id, req.use_knowledge, req.use_web, services,
                                                 sources, steps)
    except APIError:
        # Groq не відповів — дія вже виконана, тож відповідаємо самі, без моделі
        answer, next_action = action_fallback(status, result), None

    reply = db.add_message(chat_id, "assistant", answer, sources, next_action, steps)
    updated = db.get_message(message_id)
    updated.pop("chat_id")
    return {"action_message": updated, "message": reply}


def action_fallback(status, result):
    if status == "done":
        return f"Готово: [{result.get('title', 'файл')}]({result.get('url', '')})"
    if status == "failed":
        return f"Не вдалося: {result.get('error')}"
    return "Добре, нічого не змінюю. Якщо хочеш інакше — напиши, що саме змінити."


@app.delete("/messages/{message_id}", status_code=204)
def delete_message(message_id: int):
    if not db.delete_message(message_id):
        raise HTTPException(status_code=404, detail="Повідомлення не знайдено")


# ---------- 📚 база знань чату ----------
# у кожного чату своя база знань: файли одного чату не видно в іншому


@app.get("/chats/{chat_id}/knowledge")
def list_knowledge(chat_id: int):
    get_chat_or_404(chat_id)
    try:
        return knowledge.list_documents(chat_id)
    except Exception:
        raise HTTPException(status_code=503, detail=QDRANT_DOWN)


@app.post("/chats/{chat_id}/knowledge", status_code=201)
def upload_knowledge(chat_id: int, file: UploadFile):
    get_chat_or_404(chat_id)
    data = file.file.read(knowledge.MAX_FILE_SIZE + 1)  # +1 байт — щоб помітити завеликий файл
    try:
        return knowledge.add_document(chat_id, file.filename or "", data)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))  # проблема з самим файлом
    except gemini_errors.APIError:
        raise HTTPException(status_code=502, detail="Gemini не порахував ембединги, спробуй ще раз")
    except Exception:
        raise HTTPException(status_code=503, detail=QDRANT_DOWN)


@app.delete("/chats/{chat_id}/knowledge/{doc_id}", status_code=204)
def delete_knowledge(chat_id: int, doc_id: str):
    get_chat_or_404(chat_id)
    try:
        deleted = knowledge.delete_document(chat_id, doc_id)
    except Exception:
        raise HTTPException(status_code=503, detail=QDRANT_DOWN)
    if not deleted:
        raise HTTPException(status_code=404, detail="Документ не знайдено")
