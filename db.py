import json
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "chat.db"  # файл бази лежить поруч з кодом
NEW_CHAT_TITLE = "Новий чат"


def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # рядки можна читати як словник: row["role"]
    # у SQLite зв'язки між таблицями (FOREIGN KEY) вимкнені за замовчуванням —
    # без цього рядка ON DELETE CASCADE просто не спрацює
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    """Створює таблиці, якщо їх ще немає. Викликається при старті сервера."""
    with connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chats (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                title      TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id    INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                role       TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content    TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        migrate_old_messages(conn)
        add_sources_column(conn)
        add_action_column(conn)
        add_steps_column(conn)
        # індекс, щоб швидко знаходити повідомлення одного чату (як у завданні 24)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS messages_chat_id_idx ON messages (chat_id)"
        )


def migrate_old_messages(conn):
    """Стара база (до панелі чатів) не мала chat_id. Додаємо колонку
    і переносимо всю стару історію в «Перший чат»."""
    columns = [row["name"] for row in conn.execute("PRAGMA table_info(messages)")]
    if "chat_id" in columns:
        return  # база вже нового формату

    conn.execute(
        "ALTER TABLE messages ADD COLUMN chat_id INTEGER "
        "REFERENCES chats(id) ON DELETE CASCADE"
    )
    if conn.execute("SELECT 1 FROM messages LIMIT 1").fetchone():
        chat_id = conn.execute(
            "INSERT INTO chats (title) VALUES ('Перший чат')"
        ).lastrowid
        conn.execute("UPDATE messages SET chat_id = ?", (chat_id,))


def add_sources_column(conn):
    """Джерела відповіді (файл і сторінка з бази знань) зберігаємо як JSON-текст."""
    columns = [row["name"] for row in conn.execute("PRAGMA table_info(messages)")]
    if "sources" not in columns:
        conn.execute("ALTER TABLE messages ADD COLUMN sources TEXT")


def add_action_column(conn):
    """Дія, яку NUYRA пропонує виконати в Google і чекає на «Так / Ні».
    JSON: {"tool", "arguments", "preview", "status": pending|running|done|failed|declined, "result"}."""
    columns = [row["name"] for row in conn.execute("PRAGMA table_info(messages)")]
    if "action" not in columns:
        conn.execute("ALTER TABLE messages ADD COLUMN action TEXT")


def add_steps_column(conn):
    """Кроки, які NUYRA зробила перед відповіддю (для блоку «Зроблено за N кроків»).
    JSON: [{"text": "Прочитала таблицю", "detail": "«Графік лабораторних»"}, ...]."""
    columns = [row["name"] for row in conn.execute("PRAGMA table_info(messages)")]
    if "steps" not in columns:
        conn.execute("ALTER TABLE messages ADD COLUMN steps TEXT")


def list_chats():
    """Усі чати, найновіші зверху. created_at потрібен, щоб групувати їх за датою."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, title, created_at FROM chats ORDER BY id DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def create_chat():
    with connect() as conn:
        chat_id = conn.execute(
            "INSERT INTO chats (title) VALUES (?)", (NEW_CHAT_TITLE,)
        ).lastrowid
    return get_chat(chat_id)


def get_chat(chat_id):
    """Чат за id, або None, якщо такого немає."""
    with connect() as conn:
        row = conn.execute(
            "SELECT id, title, created_at FROM chats WHERE id = ?", (chat_id,)
        ).fetchone()
    return dict(row) if row else None


def rename_chat(chat_id, title):
    with connect() as conn:
        conn.execute("UPDATE chats SET title = ? WHERE id = ?", (title, chat_id))


def delete_chat(chat_id):
    """Повертає True, якщо чат існував. Повідомлення видаляються каскадно."""
    with connect() as conn:
        cursor = conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
    return cursor.rowcount > 0


def to_json(value):
    return json.dumps(value, ensure_ascii=False) if value else None


def row_to_message(row):
    return {**dict(row), "sources": json.loads(row["sources"] or "[]"),
            "action": json.loads(row["action"]) if row["action"] else None,
            "steps": json.loads(row["steps"] or "[]")}


def add_message(chat_id, role, content, sources=None, action=None, steps=None):
    """Повертає збережене повідомлення разом з id — він потрібен фронту для кнопок.
    sources — список {"file", "page", "section"}, {"type": "web", ...} або {"type": "google", ...},
    звідки взято відповідь (лише для NUYRA).
    action — дія в Google, що чекає на підтвердження (див. add_action_column).
    steps — що NUYRA зробила перед відповіддю (див. add_steps_column)."""
    sources = sources or []
    steps = steps or []
    with connect() as conn:
        message_id = conn.execute(
            "INSERT INTO messages (chat_id, role, content, sources, action, steps) VALUES (?, ?, ?, ?, ?, ?)",
            (chat_id, role, content, to_json(sources), to_json(action), to_json(steps)),
        ).lastrowid
    return {"id": message_id, "role": role, "content": content, "sources": sources,
            "action": action, "steps": steps}


def get_messages(chat_id):
    """Історія одного чату від найстарішого повідомлення до найновішого."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, role, content, sources, action, steps FROM messages WHERE chat_id = ? ORDER BY id",
            (chat_id,),
        ).fetchall()
    return [row_to_message(row) for row in rows]


def get_message(message_id):
    with connect() as conn:
        row = conn.execute(
            "SELECT id, chat_id, role, content, sources, action, steps FROM messages WHERE id = ?",
            (message_id,),
        ).fetchone()
    return row_to_message(row) if row else None


def claim_action(message_id, retry=False):
    """Атомарно переводить дію з pending у running. Повертає True лише першому,
    хто встиг — так подвійний клік «Так» не створить два документи.
    retry — «Спробувати ще»: дію, що завершилась помилкою, теж можна запустити знову."""
    allowed = ("pending", "failed") if retry else ("pending",)
    with connect() as conn:
        cursor = conn.execute(
            "UPDATE messages SET action = json_set(action, '$.status', 'running') "
            f"WHERE id = ? AND json_extract(action, '$.status') IN ({','.join('?' * len(allowed))})",
            (message_id, *allowed),
        )
    return cursor.rowcount == 1


def finish_action(message_id, status, result=None):
    """Записує, чим закінчилась дія: done / failed / declined (+ результат від Google)."""
    with connect() as conn:
        conn.execute(
            "UPDATE messages SET action = json_set(action, '$.status', ?, '$.result', json(?)) WHERE id = ?",
            (status, json.dumps(result, ensure_ascii=False), message_id),
        )


def decline_pending_actions(chat_id):
    """Користувач написав нове повідомлення, не відповівши на картку, — дію скасовуємо."""
    with connect() as conn:
        conn.execute(
            "UPDATE messages SET action = json_set(action, '$.status', 'declined') "
            "WHERE chat_id = ? AND json_extract(action, '$.status') = 'pending'",
            (chat_id,),
        )


def delete_message(message_id):
    """Повертає True, якщо повідомлення існувало."""
    with connect() as conn:
        cursor = conn.execute("DELETE FROM messages WHERE id = ?", (message_id,))
    return cursor.rowcount > 0
