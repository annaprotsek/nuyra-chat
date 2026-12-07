"""База знань (RAG): документи живуть у векторній базі Qdrant (запуск: docker compose up -d).

Як це працює:
1. Користувач завантажує файл через UI (PDF, DOCX, TXT або MD).
2. Витягуємо з нього текст і ріжемо на шматки (chunks).
3. Gemini перетворює кожен шматок на ембединг — список чисел, що описує зміст.
4. Шматки разом з ембедингами кладемо в Qdrant. Локально файл не зберігаємо.
5. На питання теж рахуємо ембединг, і Qdrant сам знаходить найближчі шматки.

У кожного чату своя база знань: у payload кожної точки лежить chat_id,
і всі функції нижче працюють лише з файлами одного чату — вони не змішуються.

Кожен документ у Qdrant — це кілька точок (points), по одній на шматок.
У payload кожної точки лежить doc_id, тож документ можна знайти або видалити цілком.

З терміналу:  python knowledge.py 5             — список документів чату 5
              python knowledge.py 5 файл.pdf    — завантажити файл у чат 5
"""

import hashlib
import io
import logging
import sys
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import docx
from docx.table import Table
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader
from qdrant_client import QdrantClient, models

EMBED_MODEL = "gemini-embedding-001"
QDRANT_URL = "http://localhost:6333"
COLLECTION = "knowledge"
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 МБ
CHUNK_SIZE = 800     # приблизна довжина шматка в символах
CHUNK_OVERLAP = 2    # скільки останніх рядків повторюємо на початку наступного шматка
EMBED_BATCH = 100    # Gemini приймає до 100 текстів за один запит

logging.getLogger("pypdf").setLevel(logging.ERROR)  # pypdf шумить про шрифти

_gemini = None   # «бібліотекар»: рахує ембединги
_qdrant = None   # «полиця»: зберігає ембединги і шукає серед них


def gemini():
    global _gemini
    if _gemini is None:  # створюємо при першому зверненні, коли .env уже прочитаний
        load_dotenv()
        _gemini = genai.Client()  # ключ береться з GEMINI_API_KEY
    return _gemini


def qdrant():
    global _qdrant
    if _qdrant is None:
        _qdrant = QdrantClient(url=QDRANT_URL, timeout=10)
    return _qdrant


# ---------- 1. файл → текст → шматки ----------

def extract_parts(filename, data):
    """Ділить файл на частини: список {"page", "section", "text"}.
    PDF — по сторінках; DOCX — по розділах (у Word немає сторінок, поки файл
    не відкрито, тож джерелом буде назва розділу); у TXT/MD частина одна."""
    extension = Path(filename).suffix.lower()
    if extension == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        return [
            {"page": number, "section": None, "text": page.extract_text() or ""}
            for number, page in enumerate(reader.pages, start=1)
        ]
    if extension == ".docx":
        return extract_docx(data)
    return [{"page": 1, "section": None, "text": data.decode("utf-8", errors="replace")}]


HEADING_STYLES = ("Heading", "Title", "Заголовок", "Название")  # англ. та укр./рос. Word


def is_heading(paragraph):
    style = paragraph.style.name if paragraph.style is not None else ""
    return style.startswith(HEADING_STYLES)


def table_text(table):
    """Таблицю записуємо рядками «клітинка | клітинка», щоб модель бачила, що з чим поруч.
    Об'єднані клітинки python-docx повертає кілька разів — прибираємо повтори."""
    lines = []
    for row in table.rows:
        cells = []
        for cell in row.cells:
            text = " ".join(cell.text.split())
            if text and (not cells or cells[-1] != text):
                cells.append(text)
        if cells:
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def extract_docx(data):
    """Абзаци й таблиці DOCX у тому порядку, як вони стоять у документі,
    згруповані за заголовками: кожен заголовок починає новий розділ."""
    document = docx.Document(io.BytesIO(data))
    parts = [{"page": None, "section": None, "lines": []}]  # текст до першого заголовка
    for block in document.iter_inner_content():  # абзаци і таблиці впереміш, по порядку
        if isinstance(block, Table):
            parts[-1]["lines"].append(table_text(block))
            continue
        text = block.text.strip()
        if not text:
            continue
        if is_heading(block):
            parts.append({"page": None, "section": text[:80], "lines": []})
        parts[-1]["lines"].append(text)
    return [
        {"page": p["page"], "section": p["section"], "text": "\n".join(p["lines"])}
        for p in parts if p["lines"]
    ]


def split_into_chunks(text):
    """У шпаргалках немає порожніх рядків між абзацами, тому ріжемо за довжиною:
    набираємо рядки, поки шматок не стане ~CHUNK_SIZE символів.
    Кілька рядків перекриваємо, щоб не розірвати команду і її опис."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    chunks, current = [], []
    for line in lines:
        current.append(line)
        if sum(len(l) for l in current) >= CHUNK_SIZE:
            chunks.append("\n".join(current))
            current = current[-CHUNK_OVERLAP:]
    if len(current) > CHUNK_OVERLAP or not chunks:  # залишок, якщо він не лише перекриття
        chunks.append("\n".join(current))
    return [c for c in chunks if c.strip()]


# ---------- 2. шматки → ембединги ----------

def embed(texts, task_type):
    """task_type підказує моделі, що це: документ у базі чи питання користувача."""
    vectors = []
    for start in range(0, len(texts), EMBED_BATCH):
        result = gemini().models.embed_content(
            model=EMBED_MODEL,
            contents=texts[start:start + EMBED_BATCH],
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.extend(e.values for e in result.embeddings)
    return vectors


# ---------- 3. робота з Qdrant ----------

def match(**conditions):
    """Фільтр Qdrant: точки, у яких усі payload[key] == value.
    Наприклад, match(chat_id=5, chunk=0) — перші шматки документів чату 5."""
    return models.Filter(must=[
        models.FieldCondition(key=key, match=models.MatchValue(value=value))
        for key, value in conditions.items()
    ])


def ensure_collection(vector_size):
    if not qdrant().collection_exists(COLLECTION):
        qdrant().create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
        )
    # індекс на chat_id — щоб пошук «лише в цьому чаті» був швидким;
    # якщо індекс уже є, Qdrant просто нічого не змінить
    qdrant().create_payload_index(COLLECTION, "chat_id", models.PayloadSchemaType.INTEGER)


def scroll_all(scroll_filter):
    """Усі точки під фільтром (без векторів). scroll віддає їх порціями —
    гортаємо, доки не закінчаться."""
    points, offset = [], None
    while True:
        batch, offset = qdrant().scroll(
            COLLECTION, scroll_filter=scroll_filter, limit=100,
            offset=offset, with_payload=True, with_vectors=False,
        )
        points += batch
        if offset is None:
            return points


def list_documents(chat_id):
    """Документи бази знань чату: беремо лише перший шматок кожного (chunk == 0) —
    у ньому записано назву файлу, кількість шматків і час завантаження."""
    if not qdrant().collection_exists(COLLECTION):
        return []
    documents = [
        {key: p.payload.get(key) for key in ("doc_id", "file", "chunks", "size", "uploaded_at")}
        for p in scroll_all(match(chat_id=chat_id, chunk=0))
    ]
    return sorted(documents, key=lambda d: d["uploaded_at"], reverse=True)


def count_files_by_chat():
    """{chat_id: кількість файлів} — для скріпки біля назви чату в бічній панелі."""
    if not qdrant().collection_exists(COLLECTION):
        return {}
    return Counter(p.payload.get("chat_id") for p in scroll_all(match(chunk=0)))


def delete_document(chat_id, doc_id):
    """Видаляє всі шматки документа з бази чату. False — якщо такого документа там немає."""
    if not qdrant().collection_exists(COLLECTION):
        return False
    selector = match(chat_id=chat_id, doc_id=doc_id)
    if not qdrant().count(COLLECTION, count_filter=selector).count:
        return False
    qdrant().delete(COLLECTION, points_selector=models.FilterSelector(filter=selector))
    return True


def delete_chat_documents(chat_id):
    """Видаляє всю базу знань чату — коли видаляють сам чат."""
    if qdrant().collection_exists(COLLECTION):
        qdrant().delete(COLLECTION, points_selector=models.FilterSelector(filter=match(chat_id=chat_id)))


def add_document(chat_id, filename, data):
    """Завантажує файл у базу знань чату і повертає опис документа.
    Файл з такою самою назвою в цьому чаті замінюється новою версією.
    Помилки у файлі (не той формат, порожній, завеликий) — ValueError з поясненням."""
    filename = Path(filename).name  # без шляху, лише назва
    extension = Path(filename).suffix.lower()
    if extension == ".doc":
        raise ValueError("Старий формат .doc не підтримується — збережи файл у Word як .docx")
    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Підтримуються лише файли PDF, DOCX, TXT і MD")
    if len(data) > MAX_FILE_SIZE:
        raise ValueError("Файл завеликий: максимум 20 МБ")

    try:
        parts = extract_parts(filename, data)
    except Exception:
        raise ValueError("Не вдалося прочитати файл — можливо, він пошкоджений")
    chunks = [
        {"page": part["page"], "section": part["section"], "text": piece}
        for part in parts
        for piece in split_into_chunks(part["text"])
    ]
    if not chunks:
        raise ValueError("У файлі не знайшлося тексту (можливо, це скан без текстового шару)")

    # doc_id — відбиток вмісту: той самий файл завжди має той самий id
    doc_id = hashlib.sha256(data).hexdigest()[:16]
    vectors = embed([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
    ensure_collection(len(vectors[0]))

    # стару версію з такою ж назвою (або цей самий файл) у цьому чаті прибираємо,
    # щоб не було дублікатів; в інших чатах його копії лишаються
    for old in list_documents(chat_id):
        if old["file"] == filename or old["doc_id"] == doc_id:
            delete_document(chat_id, old["doc_id"])

    uploaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    qdrant().upsert(COLLECTION, points=[
        models.PointStruct(
            # у id є chat_id: той самий файл у двох чатах — різні точки
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{chat_id}/{doc_id}#{number}")),
            vector=vector,
            payload={
                "chat_id": chat_id,
                "doc_id": doc_id,
                "file": filename,
                "page": chunk["page"],         # сторінка PDF (у DOCX — None)
                "section": chunk["section"],   # розділ DOCX (у PDF — None)
                "chunk": number,
                "chunks": len(chunks),
                "text": chunk["text"],
                "size": len(data),  # розмір файлу в байтах — для таблиці в UI
                "uploaded_at": uploaded_at,
            },
        )
        for number, (chunk, vector) in enumerate(zip(chunks, vectors))
    ])
    return {"doc_id": doc_id, "file": filename, "chunks": len(chunks),
            "size": len(data), "uploaded_at": uploaded_at}


# ---------- 4. пошук ----------

def search(chat_id, query, top_k=3):
    """Знаходить top_k шматків бази знань чату, найближчих за змістом до питання."""
    if not qdrant().collection_exists(COLLECTION):
        return []
    query_vector = embed([query], "RETRIEVAL_QUERY")[0]
    points = qdrant().query_points(
        COLLECTION, query=query_vector, query_filter=match(chat_id=chat_id), limit=top_k,
    ).points
    return [
        {"file": p.payload["file"], "page": p.payload["page"],
         "section": p.payload.get("section"), "text": p.payload["text"]}
        for p in points
    ]


if __name__ == "__main__":
    if len(sys.argv) < 2 or not sys.argv[1].isdigit():
        sys.exit("Використання: python knowledge.py <номер_чату> [файл.pdf ...]")
    chat_id = int(sys.argv[1])
    for path in sys.argv[2:]:
        doc = add_document(chat_id, path, Path(path).read_bytes())
        print(f"Завантажено {doc['file']}: {doc['chunks']} шматків")
    documents = list_documents(chat_id)
    print(f"У базі знань чату {chat_id} {len(documents)} документ(ів):")
    for doc in documents:
        print(f"  {doc['file']}  ({doc['chunks']} шматків, {doc['uploaded_at']}, id {doc['doc_id']})")
