"""MCP-сервер Google Workspace.

MCP (Model Context Protocol) — спільний стандарт, за яким AI-програма (клієнт)
підключається до набору інструментів (сервер). Цей сервер:
  • на запит «які є інструменти?» віддає їхні назви, описи й JSON-схеми параметрів —
    MCPServer будує все це сам з type hints і docstring кожної функції нижче;
  • на запит «виклич інструмент X з параметрами Y» — виконує функцію і повертає результат.

Спілкується через stdin/stdout (транспорт stdio): клієнт (NUYRA) запускає цей файл
як окремий процес. Тому тут НІКОЛИ не можна print() у stdout — це зламає протокол.

Кожен інструмент має анотацію readOnlyHint: True — лише читає, False — змінює дані.
Клієнт (NUYRA) за нею вирішує, чи питати підтвердження в користувача.

Запуск вручну (для MCP Inspector):  python -m mcp_google.server
"""

import base64
import html
import re
import uuid
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from typing import Literal

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from mcp_google.auth import CALENDAR_SCOPES, GMAIL_SCOPES, get_credentials, require

mcp = MCPServer(
    "google-workspace",
    instructions=(
        "Сервіси Google користувача. Drive, Docs, Sheets, Slides: читати можна будь-які файли, "
        "створювати — нові документи, таблиці й презентації, дописувати — лише у файли, створені "
        "NUYRA; якщо назва файлу неточна, спершу знайди його через drive_search. "
        "Gmail: шукати й читати листи (gmail_search, gmail_read) і створювати чернетки "
        "(gmail_create_draft); надсилати листи не можна — чернетку користувач надсилає сам у Gmail. "
        "Calendar: дивитися події (calendar_list_events) і створювати нові (calendar_create_event); "
        "для відносних дат («завтра», «у п'ятницю») спершу дізнайся сьогоднішню дату. "
        "Завжди давай посилання на файл, лист чи подію у форматі [назва](url)."
    ),
)

READ = ToolAnnotations(readOnlyHint=True)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False)  # лише додає, нічого не видаляє

MAX_TEXT = 15000  # стільки символів документа максимум віддаємо моделі
MAX_ROWS = 200    # стільки рядків таблиці максимум

MIME = {
    "doc": "application/vnd.google-apps.document",
    "sheet": "application/vnd.google-apps.spreadsheet",
    "slides": "application/vnd.google-apps.presentation",
}


# ---------- помічники ----------

def service(name, version):
    """Клієнт Google API (docs v1, sheets v4, slides v1, drive v3) з нашим токеном."""
    return build(name, version, credentials=get_credentials(), cache_discovery=False)


def file_id(value):
    """Приймає і id, і повне посилання https://docs.google.com/document/d/<id>/edit."""
    match = re.search(r"/d/([a-zA-Z0-9_-]+)", value)
    return match.group(1) if match else value.strip()


def explain(error: HttpError):
    """Помилку Google перекладаємо людською мовою — модель передасть її користувачу."""
    status = error.resp.status
    if status == 403:
        return ("Немає доступу. Змінювати можна лише файли, створені NUYRA; "
                "для читання — перевір, що файл є в твоєму Google Drive.")
    if status == 404:
        return "Файл не знайдено — перевір посилання або назву."
    return f"Google повернув помилку {status}: {error.reason}"


def google_call(func):
    """Обгортка для інструментів: помилки Google і авторизації — текстом, а не винятком."""
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except HttpError as error:
            return {"error": explain(error)}
        except Exception as error:  # NotAuthorized та інше
            return {"error": str(error)}
    wrapper.__name__, wrapper.__doc__ = func.__name__, func.__doc__
    wrapper.__annotations__ = func.__annotations__
    wrapper.__wrapped__ = func  # щоб MCPServer побачив справжні параметри функції
    return wrapper


def doc_url(kind, id_):
    path = {"doc": "document", "sheet": "spreadsheets", "slides": "presentation"}[kind]
    return f"https://docs.google.com/{path}/d/{id_}/edit"


# ---------- 🔎 Drive ----------

@mcp.tool(annotations=READ)
@google_call
def drive_search(name: str, file_type: Literal["any", "doc", "sheet", "slides"] = "any", limit: int = 10) -> dict:
    """Шукає файли в Google Drive користувача за частиною назви.
    file_type: doc — документи, sheet — таблиці, slides — презентації, any — усе.
    Повертає назву, тип, посилання (url) і дату зміни кожного файлу."""
    escaped = name.replace("\\", "\\\\").replace("'", "\\'")
    query = f"name contains '{escaped}' and trashed = false"
    if file_type != "any":
        query += f" and mimeType = '{MIME[file_type]}'"
    result = service("drive", "v3").files().list(
        q=query, pageSize=max(1, min(limit, 25)), orderBy="modifiedTime desc",
        fields="files(id, name, mimeType, webViewLink, modifiedTime)",
    ).execute()
    kinds = {v: k for k, v in MIME.items()}
    return {"files": [
        {"id": f["id"], "name": f["name"], "type": kinds.get(f["mimeType"], "other"),
         "url": f.get("webViewLink"), "modified": f.get("modifiedTime")}
        for f in result.get("files", [])
    ]}


# ---------- 📄 Docs ----------

def doc_text(document):
    """Текст документа: абзаци й таблиці по порядку."""
    parts = []

    def walk(content):
        for block in content:
            if "paragraph" in block:
                parts.append("".join(
                    el.get("textRun", {}).get("content", "") for el in block["paragraph"]["elements"]
                ))
            elif "table" in block:
                for row in block["table"]["tableRows"]:
                    cells = []
                    for cell in row["tableCells"]:
                        before = len(parts)
                        walk(cell["content"])
                        cells.append(" ".join(p.strip() for p in parts[before:]))
                        del parts[before:]
                    parts.append(" | ".join(cells) + "\n")

    walk(document.get("body", {}).get("content", []))
    return "".join(parts)


@mcp.tool(annotations=READ)
@google_call
def docs_read(document: str) -> dict:
    """Читає Google-документ. document — посилання на документ або його id."""
    doc = service("docs", "v1").documents().get(documentId=file_id(document)).execute()
    text = doc_text(doc)
    return {"title": doc["title"], "url": doc_url("doc", doc["documentId"]),
            "text": text[:MAX_TEXT], "truncated": len(text) > MAX_TEXT}


@mcp.tool(annotations=WRITE)
@google_call
def docs_create(title: str, text: str = "") -> dict:
    """Створює новий Google-документ з назвою title і текстом text (можна порожній)."""
    docs = service("docs", "v1").documents()
    doc = docs.create(body={"title": title}).execute()
    if text:
        docs.batchUpdate(documentId=doc["documentId"], body={"requests": [
            {"insertText": {"location": {"index": 1}, "text": text}}
        ]}).execute()
    return {"title": title, "url": doc_url("doc", doc["documentId"])}


@mcp.tool(annotations=WRITE)
@google_call
def docs_append_text(document: str, text: str) -> dict:
    """Дописує text у кінець Google-документа (лише документа, створеного NUYRA).
    document — посилання або id."""
    docs = service("docs", "v1").documents()
    doc_id = file_id(document)
    doc = docs.get(documentId=doc_id).execute()
    end = doc["body"]["content"][-1]["endIndex"] - 1  # перед останнім символом-переносом
    docs.batchUpdate(documentId=doc_id, body={"requests": [
        {"insertText": {"location": {"index": end}, "text": "\n" + text}}
    ]}).execute()
    return {"title": doc["title"], "url": doc_url("doc", doc_id), "appended_chars": len(text)}


# ---------- 📊 Sheets ----------

def first_sheet(sheets, spreadsheet_id):
    meta = sheets.get(spreadsheetId=spreadsheet_id, fields="properties.title,sheets.properties.title").execute()
    return meta["properties"]["title"], meta["sheets"][0]["properties"]["title"]


@mcp.tool(annotations=READ)
@google_call
def sheets_read(spreadsheet: str, range: str = "") -> dict:
    """Читає Google-таблицю. spreadsheet — посилання або id.
    range — діапазон у форматі A1, напр. "Аркуш1!A1:D20"; порожній — перший аркуш."""
    sheets = service("sheets", "v4").spreadsheets()
    sid = file_id(spreadsheet)
    title, sheet = first_sheet(sheets, sid)
    target = range or f"'{sheet}'!A1:Z{MAX_ROWS}"
    values = sheets.values().get(spreadsheetId=sid, range=target).execute().get("values", [])
    return {"title": title, "url": doc_url("sheet", sid), "range": target,
            "rows": values[:MAX_ROWS], "truncated": len(values) > MAX_ROWS}


@mcp.tool(annotations=WRITE)
@google_call
def sheets_create(title: str, rows: list[list[str]] | None = None) -> dict:
    """Створює нову Google-таблицю з назвою title.
    rows — рядки для заповнення, перший зазвичай заголовки, напр. [["Ім'я","Оцінка"],["Аня","5"]]."""
    sheets = service("sheets", "v4").spreadsheets()
    created = sheets.create(body={"properties": {"title": title}}, fields="spreadsheetId").execute()
    sid = created["spreadsheetId"]
    if rows:
        sheets.values().update(spreadsheetId=sid, range="A1", valueInputOption="USER_ENTERED",
                               body={"values": rows}).execute()
    return {"title": title, "url": doc_url("sheet", sid), "rows_written": len(rows or [])}


@mcp.tool(annotations=WRITE)
@google_call
def sheets_append_rows(spreadsheet: str, rows: list[list[str]], sheet: str = "") -> dict:
    """Додає рядки в кінець Google-таблиці (лише таблиці, створеної NUYRA).
    spreadsheet — посилання або id; sheet — назва аркуша (порожня — перший)."""
    sheets = service("sheets", "v4").spreadsheets()
    sid = file_id(spreadsheet)
    title, first = first_sheet(sheets, sid)
    sheets.values().append(spreadsheetId=sid, range=f"'{sheet or first}'!A1",
                           valueInputOption="USER_ENTERED", insertDataOption="INSERT_ROWS",
                           body={"values": rows}).execute()
    return {"title": title, "url": doc_url("sheet", sid), "rows_added": len(rows)}


# ---------- 🖼 Slides ----------

def new_id():
    return "n" + uuid.uuid4().hex[:20]  # id об'єктів у Slides: 5–50 символів, літери й цифри


def slide_requests(title, body):
    """Запити Slides API: новий слайд «заголовок + текст» і текст у ньому."""
    slide, title_box, body_box = new_id(), new_id(), new_id()
    return [
        {"createSlide": {
            "objectId": slide,
            "slideLayoutReference": {"predefinedLayout": "TITLE_AND_BODY"},
            "placeholderIdMappings": [
                {"layoutPlaceholder": {"type": "TITLE", "index": 0}, "objectId": title_box},
                {"layoutPlaceholder": {"type": "BODY", "index": 0}, "objectId": body_box},
            ],
        }},
        {"insertText": {"objectId": title_box, "text": title or " "}},
        {"insertText": {"objectId": body_box, "text": body or " "}},
    ]


@mcp.tool(annotations=READ)
@google_call
def slides_read(presentation: str) -> dict:
    """Читає текст усіх слайдів Google-презентації. presentation — посилання або id."""
    pres = service("slides", "v1").presentations().get(presentationId=file_id(presentation)).execute()
    slides = []
    for number, slide in enumerate(pres.get("slides", []), start=1):
        texts = []
        for element in slide.get("pageElements", []):
            for run in element.get("shape", {}).get("text", {}).get("textElements", []):
                texts.append(run.get("textRun", {}).get("content", ""))
        slides.append({"slide": number, "text": "".join(texts).strip()})
    return {"title": pres["title"], "url": doc_url("slides", pres["presentationId"]), "slides": slides}


@mcp.tool(annotations=WRITE)
@google_call
def slides_create(title: str, slides: list[dict[str, str]]) -> dict:
    """Створює Google-презентацію з назвою title.
    slides — список слайдів, кожен {"title": "...", "body": "..."}; у body пункти через перенос рядка."""
    api = service("slides", "v1").presentations()
    pres = api.create(body={"title": title}).execute()
    requests = [{"deleteObject": {"objectId": pres["slides"][0]["objectId"]}}]  # порожній стартовий слайд
    for s in slides:
        requests += slide_requests(s.get("title", ""), s.get("body", ""))
    api.batchUpdate(presentationId=pres["presentationId"], body={"requests": requests}).execute()
    return {"title": title, "url": doc_url("slides", pres["presentationId"]), "slides": len(slides)}


@mcp.tool(annotations=WRITE)
@google_call
def slides_add_slide(presentation: str, title: str, body: str = "") -> dict:
    """Додає слайд «заголовок + текст» у кінець Google-презентації (лише створеної NUYRA)."""
    api = service("slides", "v1").presentations()
    pid = file_id(presentation)
    api.batchUpdate(presentationId=pid, body={"requests": slide_requests(title, body)}).execute()
    pres = api.get(presentationId=pid, fields="title,slides.objectId").execute()
    return {"title": pres["title"], "url": doc_url("slides", pid), "slides": len(pres.get("slides", []))}


# ---------- ✉️ Gmail ----------
# Інструмента надсилання НЕМАЄ навмисно: NUYRA лише створює чернетку,
# а надсилає користувач сам у Gmail.

MAX_EMAIL = 8000  # стільки символів листа максимум віддаємо моделі


def gmail():
    require(GMAIL_SCOPES, "Gmail")
    return service("gmail", "v1").users()


def headers_of(message):
    return {h["name"].lower(): h["value"] for h in message.get("payload", {}).get("headers", [])}


def mail_url(thread_id):
    return f"https://mail.google.com/mail/u/0/#all/{thread_id}"


def email_text(payload):
    """Текст листа: спершу text/plain, інакше text/html без тегів."""
    plain, rich = [], []

    def walk(part):
        data = part.get("body", {}).get("data")
        mime = part.get("mimeType", "")
        if data and mime == "text/plain":
            plain.append(base64.urlsafe_b64decode(data).decode("utf-8", "replace"))
        elif data and mime == "text/html":
            rich.append(base64.urlsafe_b64decode(data).decode("utf-8", "replace"))
        for sub in part.get("parts", []):
            walk(sub)

    walk(payload)
    if plain:
        return "\n".join(plain)
    text = re.sub(r"<(style|script)[^>]*>.*?</\1>", " ", "\n".join(rich), flags=re.S | re.I)
    text = re.sub(r"<br\s*/?>|</p>|</div>", "\n", text, flags=re.I)
    return html.unescape(re.sub(r"<[^>]+>", " ", text))


@mcp.tool(annotations=READ)
@google_call
def gmail_search(query: str, limit: int = 10) -> dict:
    """Шукає листи в Gmail користувача. query — запит у синтаксисі пошуку Gmail,
    напр. "from:teacher@uni.edu", "subject:іспит", "is:unread newer_than:7d", "лабораторна".
    Повертає відправника, тему, дату, короткий уривок і id кожного листа."""
    users = gmail()
    found = users.messages().list(userId="me", q=query, maxResults=max(1, min(limit, 20))).execute()
    messages = []
    for item in found.get("messages", []):
        m = users.messages().get(userId="me", id=item["id"], format="metadata",
                                 metadataHeaders=["From", "To", "Subject", "Date"]).execute()
        h = headers_of(m)
        messages.append({"id": m["id"], "from": h.get("from"), "subject": h.get("subject"),
                         "date": h.get("date"), "snippet": html.unescape(m.get("snippet", "")),
                         "url": mail_url(m["threadId"])})
    return {"messages": messages}


@mcp.tool(annotations=READ)
@google_call
def gmail_read(message_id: str) -> dict:
    """Читає повний текст листа з Gmail за його id (id дає gmail_search)."""
    m = gmail().messages().get(userId="me", id=message_id, format="full").execute()
    h = headers_of(m)
    text = re.sub(r"\n{3,}", "\n\n", email_text(m.get("payload", {}))).strip()
    return {"title": h.get("subject") or "(без теми)", "from": h.get("from"), "to": h.get("to"),
            "date": h.get("date"), "url": mail_url(m["threadId"]),
            "text": text[:MAX_EMAIL], "truncated": len(text) > MAX_EMAIL}


@mcp.tool(annotations=WRITE)
@google_call
def gmail_create_draft(to: str, subject: str, body: str, reply_to_message_id: str = "") -> dict:
    """Створює ЧЕРНЕТКУ листа в Gmail (не надсилає — користувач надішле сам).
    to — адреса отримувача; body — повний текст листа.
    reply_to_message_id — id листа (з gmail_search), якщо це відповідь: чернетка буде в тій самій розмові."""
    users = gmail()
    email = EmailMessage()
    email["To"], email["Subject"] = to, subject
    email.set_content(body)
    draft = {}
    if reply_to_message_id:
        original = users.messages().get(userId="me", id=reply_to_message_id, format="metadata",
                                        metadataHeaders=["Message-ID", "Subject"]).execute()
        message_header = headers_of(original).get("message-id")
        if message_header:
            email["In-Reply-To"] = email["References"] = message_header
        draft["threadId"] = original["threadId"]
    draft["raw"] = base64.urlsafe_b64encode(email.as_bytes()).decode()
    created = users.drafts().create(userId="me", body={"message": draft}).execute()
    return {"title": f"Чернетка: {subject}", "to": to,
            "url": f"https://mail.google.com/mail/u/0/#drafts?compose={created['message']['id']}"}


# ---------- 📅 Calendar ----------
# Лише перегляд і створення подій: редагувати чи видаляти наявні NUYRA не може.

def calendar():
    require(CALENDAR_SCOPES, "Google Calendar")
    return service("calendar", "v3").events()


def calendar_timezone(events):
    """Часовий пояс календаря користувача (напр. Europe/Kyiv) — з відповіді events.list."""
    return events.list(calendarId="primary", maxResults=1).execute().get("timeZone", "UTC")


def event_brief(e):
    start, end = e.get("start", {}), e.get("end", {})
    return {"title": e.get("summary", "(без назви)"),
            "start": start.get("dateTime") or start.get("date"),
            "end": end.get("dateTime") or end.get("date"),
            "location": e.get("location"), "url": e.get("htmlLink")}


@mcp.tool(annotations=READ)
@google_call
def calendar_list_events(days_ahead: int = 7, days_back: int = 0, query: str = "") -> dict:
    """Події з основного Google Calendar користувача: від days_back днів тому до days_ahead днів уперед
    (від зараз). query — необов'язковий пошук за текстом, напр. "іспит"."""
    now = datetime.now(timezone.utc)
    params = {"calendarId": "primary", "singleEvents": True, "orderBy": "startTime", "maxResults": 50,
              "timeMin": (now - timedelta(days=max(0, days_back))).isoformat(),
              "timeMax": (now + timedelta(days=max(0, min(days_ahead, 366)))).isoformat()}
    if query:
        params["q"] = query
    result = calendar().list(**params).execute()
    return {"timezone": result.get("timeZone"), "events": [event_brief(e) for e in result.get("items", [])]}


@mcp.tool(annotations=WRITE)
@google_call
def calendar_create_event(title: str, start: str, end: str = "", description: str = "",
                          location: str = "", all_day: bool = False) -> dict:
    """Створює подію в основному Google Calendar користувача.
    start — дата й час початку у форматі "2026-12-25T10:00" (час користувача) або "2026-12-25", якщо all_day.
    end — кінець у тому ж форматі; порожній — через 1 годину (або той самий день, якщо all_day)."""
    events = calendar()
    if all_day:
        day = datetime.fromisoformat(start[:10]).date()
        last = datetime.fromisoformat(end[:10]).date() if end else day
        body = {"start": {"date": day.isoformat()},
                "end": {"date": (last + timedelta(days=1)).isoformat()}}  # у Google кінець — наступний день
    else:
        tz = calendar_timezone(events)
        begin = datetime.fromisoformat(start).replace(tzinfo=None)
        finish = datetime.fromisoformat(end).replace(tzinfo=None) if end else begin + timedelta(hours=1)
        body = {"start": {"dateTime": begin.isoformat(), "timeZone": tz},
                "end": {"dateTime": finish.isoformat(), "timeZone": tz}}
    body.update({"summary": title, "description": description, "location": location})
    created = events.insert(calendarId="primary", body=body).execute()
    return event_brief(created)


if __name__ == "__main__":
    mcp.run()  # транспорт stdio: читаємо запити з stdin, відповіді пишемо в stdout
