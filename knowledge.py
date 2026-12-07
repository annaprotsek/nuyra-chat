"""База знань (RAG): документи живуть у векторній базі Qdrant (запуск: docker compose up -d).

Як це працює:
1. Користувач завантажує файл через UI (PDF, TXT або MD).
2. Витягуємо з нього текст і ріжемо на шматки (chunks).
3. Gemini перетворює кожен шматок на ембединг — список чисел, що описує зміст.
4. Шматки разом з ембедингами кладемо в Qdrant. Локально файл не зберігаємо.
5. На питання теж рахуємо ембединг, і Qdrant сам знаходить найближчі шматки.

Кожен документ у Qdrant — це кілька точок (points), по одній на шматок.
У payload кожної точки лежить doc_id, тож документ можна знайти або видалити цілком.

З терміналу:  python knowledge.py               — список документів
              python knowledge.py файл.pdf      — завантажити файл
"""

import hashlib
import io
import logging
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader
from qdrant_client import QdrantClient, models

EMBED_MODEL = "gemini-embedding-001"
QDRANT_URL = "http://localhost:6333"
COLLECTION = "knowledge"
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}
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

def extract_pages(filename, data):
    """Повертає список (номер_сторінки, текст). У TXT/MD «сторінка» одна."""
    extension = Path(filename).suffix.lower()
    if extension == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        return [(number, page.extract_text() or "") for number, page in enumerate(reader.pages, start=1)]
    return [(1, data.decode("utf-8", errors="replace"))]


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

def match(key, value):
    """Фільтр Qdrant: точки, у яких payload[key] == value."""
    return models.Filter(must=[models.FieldCondition(key=key, match=models.MatchValue(value=value))])


def ensure_collection(vector_size):
    if not qdrant().collection_exists(COLLECTION):
        qdrant().create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
        )


def list_documents():
    """Усі документи бази: беремо лише перший шматок кожного (chunk == 0) —
    у ньому записано назву файлу, кількість шматків і час завантаження."""
    if not qdrant().collection_exists(COLLECTION):
        return []
    documents, offset = [], None
    while True:  # scroll віддає точки порціями — гортаємо, доки не закінчаться
        points, offset = qdrant().scroll(
            COLLECTION, scroll_filter=match("chunk", 0), limit=100,
            offset=offset, with_payload=True, with_vectors=False,
        )
        documents += [
            # .get — у файлів, завантажених до появи поля size, його немає
            {key: p.payload.get(key) for key in ("doc_id", "file", "chunks", "size", "uploaded_at")}
            for p in points
        ]
        if offset is None:
            break
    return sorted(documents, key=lambda d: d["uploaded_at"], reverse=True)


def delete_document(doc_id):
    """Видаляє всі шматки документа. Повертає False, якщо такого документа немає."""
    if not qdrant().collection_exists(COLLECTION):
        return False
    if not qdrant().count(COLLECTION, count_filter=match("doc_id", doc_id)).count:
        return False
    qdrant().delete(COLLECTION, points_selector=models.FilterSelector(filter=match("doc_id", doc_id)))
    return True


def add_document(filename, data):
    """Завантажує файл у базу знань і повертає опис документа.
    Файл з такою самою назвою замінюється новою версією.
    Помилки у файлі (не той формат, порожній, завеликий) — ValueError з поясненням."""
    filename = Path(filename).name  # без шляху, лише назва
    if Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError("Підтримуються лише файли PDF, TXT і MD")
    if len(data) > MAX_FILE_SIZE:
        raise ValueError("Файл завеликий: максимум 20 МБ")

    try:
        pages = extract_pages(filename, data)
    except Exception:
        raise ValueError("Не вдалося прочитати файл — можливо, він пошкоджений")
    chunks = [
        {"page": page, "text": part}
        for page, text in pages
        for part in split_into_chunks(text)
    ]
    if not chunks:
        raise ValueError("У файлі не знайшлося тексту (можливо, це скан без текстового шару)")

    # doc_id — відбиток вмісту: той самий файл завжди має той самий id
    doc_id = hashlib.sha256(data).hexdigest()[:16]
    vectors = embed([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
    ensure_collection(len(vectors[0]))

    # стару версію з такою ж назвою (або цей самий файл) прибираємо, щоб не було дублікатів
    for old in list_documents():
        if old["file"] == filename or old["doc_id"] == doc_id:
            delete_document(old["doc_id"])

    uploaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    qdrant().upsert(COLLECTION, points=[
        models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}#{number}")),
            vector=vector,
            payload={
                "doc_id": doc_id,
                "file": filename,
                "page": chunk["page"],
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

def search(query, top_k=3):
    """Знаходить top_k шматків, найближчих за змістом до питання."""
    if not qdrant().collection_exists(COLLECTION):
        return []
    query_vector = embed([query], "RETRIEVAL_QUERY")[0]
    points = qdrant().query_points(COLLECTION, query=query_vector, limit=top_k).points
    return [
        {"file": p.payload["file"], "page": p.payload["page"], "text": p.payload["text"]}
        for p in points
    ]


if __name__ == "__main__":
    for path in sys.argv[1:]:
        doc = add_document(path, Path(path).read_bytes())
        print(f"Завантажено {doc['file']}: {doc['chunks']} шматків")
    documents = list_documents()
    print(f"У базі знань {len(documents)} документ(ів):")
    for doc in documents:
        print(f"  {doc['file']}  ({doc['chunks']} шматків, {doc['uploaded_at']}, id {doc['doc_id']})")
