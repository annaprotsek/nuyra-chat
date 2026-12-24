import json
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from google.genai import errors as gemini_errors
from groq import APIError, Groq
from pydantic import BaseModel

import db
import knowledge
from mcp_client import google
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
    use_google: bool = False    # перемикач «Google» (Docs, Sheets, Slides через MCP)


class RegenerateRequest(BaseModel):
    use_knowledge: bool = True
    use_web: bool = False
    use_google: bool = False


class RenameRequest(BaseModel):
    title: str


class ActionRequest(BaseModel):
    approve: bool               # «Так» — виконати дію в Google, «Ні» — скасувати
    use_knowledge: bool = True  # перемикачі — для відповіді NUYRA після дії
    use_web: bool = False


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
GOOGLE_KINDS = {"document": "doc", "spreadsheets": "sheet", "presentation": "slides"}


def collect_google_source(tool_result, sources):
    """Файл Google, який NUYRA прочитала чи створила, — чип-посилання під відповіддю.
    Результати drive_search не беремо: там лише список знайденого, а не прочитане."""
    try:
        found = json.loads(tool_result)
    except ValueError:
        return
    url = found.get("url", "") if isinstance(found, dict) else ""
    kind = next((k for part, k in GOOGLE_KINDS.items() if f"docs.google.com/{part}/" in url), None)
    if not kind or any(s.get("url") == url for s in sources):
        return
    sources.append({"type": "google", "kind": kind, "title": found.get("title") or url, "url": url})


def keep_cited_sources(answer, sources):
    """Сайтів після пошуку буває багато. Лишаємо ті, на які модель справді послалась
    у відповіді; якщо не послалась ні на який — перші MAX_WEB_SOURCES. Файли не чіпаємо."""
    web = [s for s in sources if s.get("type") == "web"]
    cited = [s for s in web if s["url"] in (answer or "")]
    keep = (cited or web)[:MAX_WEB_SOURCES]
    return [s for s in sources if s.get("type") != "web" or s in keep]


def google_tools(use_google):
    """Інструменти з MCP-сервера Google — і ті, що читають, і ті, що змінюють.
    Які з них змінюють, сервер каже анотацією readOnlyHint=False; такі агент
    не виконує сам, а чекає на «Так» від користувача (див. run_agent)."""
    if not use_google or not google.status()["connected"]:
        return []
    try:
        return google.tools(read_only=False)
    except Exception:
        return []  # MCP-сервер не стартував — чат працює і без Google


# ---------- ✋ дії в Google, які чекають на «Так / Ні» ----------

ACTION_TITLES = {
    "docs_create": "Створити Google-документ",
    "docs_append_text": "Дописати текст у Google-документ",
    "sheets_create": "Створити Google-таблицю",
    "sheets_append_rows": "Додати рядки в Google-таблицю",
    "slides_create": "Створити Google-презентацію",
    "slides_add_slide": "Додати слайд у Google-презентацію",
}
PREVIEW_ROWS = 8  # стільки рядків таблиці показуємо в картці


def describe_action(tool, args):
    """Картка для користувача. Її складає сервер з ТИХ САМИХ параметрів, що підуть
    у Google, — тож модель не може написати одне, а зробити інше."""
    fields, text, rows = [], None, None
    if "title" in args and tool.endswith("_create"):
        fields.append(["Назва", str(args["title"])])
    for key, label in (("document", "Документ"), ("spreadsheet", "Таблиця"),
                       ("presentation", "Презентація"), ("sheet", "Аркуш")):
        if args.get(key):
            fields.append([label, str(args[key])])
    if tool in ("docs_create", "docs_append_text"):
        text = str(args.get("text", ""))
        fields.append(["Текст", f"{len(text)} символів"])
    elif tool in ("sheets_create", "sheets_append_rows"):
        all_rows = args.get("rows") or []
        rows = [[str(c) for c in row] for row in all_rows[:PREVIEW_ROWS]]
        fields.append(["Рядків", str(len(all_rows))])
    elif tool == "slides_create":
        slides = args.get("slides") or []
        fields.append(["Слайдів", str(len(slides))])
        text = "\n".join(f"{i}. {s.get('title', '')}" for i, s in enumerate(slides, 1))
    elif tool == "slides_add_slide":
        fields.append(["Заголовок слайда", str(args.get("title", ""))])
        text = str(args.get("body", ""))
    return {"title": ACTION_TITLES.get(tool, tool), "fields": fields, "text": text, "rows": rows}


def propose_action(tool, arguments_json):
    """Дія, яку модель хоче виконати, — зберігаємо її замість виконання."""
    try:
        args = json.loads(arguments_json or "{}")
    except ValueError:
        return None
    return {"tool": tool, "arguments": args, "preview": describe_action(tool, args), "status": "pending"}


ACTION_STATUS_NOTE = {
    "done": "виконано",
    "failed": "не вдалося",
    "declined": "користувач відмовився, дію не виконано",
    "running": "виконується",
    "pending": "чекає на підтвердження",
}


def available_tools(use_knowledge, use_web, use_google=False):
    """Інструменти, які модель може викликати: вимкнені перемикачами — прибираємо,
    тоді модель про них просто не знає. Свої (tools.py) + з MCP-сервера Google."""
    hidden = set()
    if not use_knowledge:
        hidden.add("search_knowledge")
    if not use_web:
        hidden.add("search_web")
    return [t for t in TOOLS if t["function"]["name"] not in hidden] + google_tools(use_google)


def run_agent(history, chat_id, use_knowledge=True, use_web=False, use_google=False, sources=None):
    """Цикл агента: модель або відповідає, або просить викликати інструмент.
    Ми викликаємо його, додаємо результат в історію і питаємо модель знову.
    chat_id — щоб search_knowledge шукав лише у файлах цього чату.
    Інструменти Google виконує не tools.py, а MCP-сервер (через mcp_client).
    Інструмент Google, що ЗМІНЮЄ дані, агент не виконує: зупиняється і повертає
    дію, яку користувач має підтвердити кнопкою «Так».
    Повертає (відповідь, джерела, дія на підтвердження або None)."""
    tools = available_tools(use_knowledge, use_web, use_google)
    mcp_names = {t["function"]["name"] for t in google_tools(use_google)}
    write_names = {name for name in mcp_names if not google.is_read_only(name)}
    sources = sources if sources is not None else []
    web_searches = 0
    for _ in range(MAX_TOOL_STEPS):
        message = client.chat.completions.create(
            model=MODEL, messages=history, tools=tools
        ).choices[0].message
        if not message.tool_calls:
            # інструменти не потрібні — це фінальна відповідь
            return message.content, keep_cited_sources(message.content, sources), None

        # модель хоче щось змінити в Google — не виконуємо, а питаємо користувача
        # (якщо змін кілька — беремо першу, решту модель запропонує після відповіді)
        write_call = next((c for c in message.tool_calls if c.function.name in write_names), None)
        action = write_call and propose_action(write_call.function.name, write_call.function.arguments)
        if action:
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
                result = google.call(name, call.function.arguments)  # виклик через MCP (лише читання)
                collect_google_source(result, sources)
            else:
                result = run_tool(name, call.function.arguments, chat_id)
                web_searches += name == "search_web"
            if name in ("search_knowledge", "search_web"):
                collect_sources(name, result, sources)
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


def google_note(use_google=False):
    """Підказка для моделі: чи доступні Google Docs, Sheets і Slides."""
    if not use_google:
        return ("\n\nДоступ до Google вимкнено. Якщо користувач просить щось зробити з його "
                "Google-документами, таблицями чи презентаціями — порадь увімкнути перемикач «Google».")
    status = google.status()
    if not status["connected"]:
        return f"\n\nGoogle не підключено ({status['reason']}) — скажи про це користувачу."
    return ("\n\nGoogle підключено: можеш шукати файли в Google Drive (drive_search) і читати "
            "документи, таблиці й презентації користувача. Якщо назва неточна — спершу знайди файл "
            "через drive_search. Можеш також створювати документи, таблиці й презентації і "
            "дописувати в ті, що створила ти. Кожну таку зміну користувач підтверджує кнопкою "
            "«Так» — тому одразу клади в параметри повний готовий текст чи рядки, пропонуй одну "
            "зміну за раз і не кажи, що файл уже створено, доки не отримаєш результат.")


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


def build_history(messages, chat_id, use_knowledge=True, use_web=False, use_google=False, live_action_id=None):
    """System prompt + історія чату у форматі Groq (лише role і content, без id)."""
    system = (SYSTEM_PROMPT + knowledge_note(chat_id, use_knowledge) + web_note(use_web)
              + google_note(use_google))
    history = [{"role": "system", "content": system}]
    for m in messages:
        history += history_message(m, live_action_id)
    return history


@app.get("/")
def index():
    return FileResponse(INDEX_HTML)  # віддаємо сторінку чату


@app.get("/google/status")
def google_status():
    """Чи підключений Google (для статусу біля перемикача «Google»)."""
    return google.status()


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
    history = build_history(previous, chat_id, req.use_knowledge, req.use_web, req.use_google)
    history.append({"role": "user", "content": text})

    try:
        answer, sources, action = run_agent(history, chat_id, req.use_knowledge, req.use_web, req.use_google)
    except APIError:
        raise HTTPException(status_code=502, detail="Groq не відповів, спробуй ще раз")

    # зберігаємо обидва повідомлення лише коли відповідь успішна
    user_message = db.add_message(chat_id, "user", text)
    assistant_message = db.add_message(chat_id, "assistant", answer, sources, action)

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
        history = build_history(messages, chat_id, req.use_knowledge, req.use_web, req.use_google)
        answer, sources, action = run_agent(history, chat_id, req.use_knowledge, req.use_web, req.use_google)
    except APIError:
        raise HTTPException(status_code=502, detail="Groq не відповів, спробуй ще раз")

    db.delete_message(old_answer["id"])  # стару відповідь видаляємо лише після успіху
    return db.add_message(chat_id, "assistant", answer, sources, action)


@app.post("/chats/{chat_id}/actions/{message_id}")
def answer_action(chat_id: int, message_id: int, req: ActionRequest):
    """Кнопки «Так / Ні» під карткою дії. «Так» — виконуємо інструмент на MCP-сервері
    Google; «Ні» — ні. В обох випадках NUYRA потім відповідає новим повідомленням."""
    get_chat_or_404(chat_id)
    message = db.get_message(message_id)
    if not message or message["chat_id"] != chat_id or not message["action"]:
        raise HTTPException(status_code=404, detail="Дію не знайдено")
    if not db.claim_action(message_id):  # pending → running, лише один раз
        raise HTTPException(status_code=409, detail="Цю дію вже виконано або скасовано")

    action = message["action"]
    if req.approve:
        raw = google.call(action["tool"], json.dumps(action["arguments"], ensure_ascii=False))
        try:
            result = json.loads(raw)
        except ValueError:
            result = {"text": raw}
        status = "failed" if isinstance(result, dict) and "error" in result else "done"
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
    try:
        history = build_history(messages, chat_id, req.use_knowledge, req.use_web, True, message_id)
        answer, sources, next_action = run_agent(history, chat_id, req.use_knowledge, req.use_web, True, sources)
    except APIError:
        # Groq не відповів — дія вже виконана, тож відповідаємо самі, без моделі
        answer, next_action = action_fallback(status, result), None

    reply = db.add_message(chat_id, "assistant", answer, sources, next_action)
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
