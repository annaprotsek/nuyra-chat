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

import re
import uuid
from typing import Literal

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from mcp_google.auth import get_credentials

mcp = MCPServer(
    "google-workspace",
    instructions=(
        "Інструменти для Google Docs, Sheets, Slides і пошуку в Google Drive. "
        "Читати можна будь-які файли користувача, змінювати — лише створені NUYRA."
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


if __name__ == "__main__":
    mcp.run()  # транспорт stdio: читаємо запити з stdin, відповіді пишемо в stdout
