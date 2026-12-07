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
    "Ніколи не використовуй дужки 【】 і позначки на кшталт 【link1】 — лише [назва](url)."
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


class RegenerateRequest(BaseModel):
    use_knowledge: bool = True
    use_web: bool = False


class RenameRequest(BaseModel):
    title: str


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


def keep_cited_sources(answer, sources):
    """Сайтів після пошуку буває багато. Лишаємо ті, на які модель справді послалась
    у відповіді; якщо не послалась ні на який — перші MAX_WEB_SOURCES. Файли не чіпаємо."""
    web = [s for s in sources if s.get("type") == "web"]
    cited = [s for s in web if s["url"] in (answer or "")]
    keep = (cited or web)[:MAX_WEB_SOURCES]
    return [s for s in sources if s.get("type") != "web" or s in keep]


def available_tools(use_knowledge, use_web):
    """Інструменти, які модель може викликати: вимкнені перемикачами — прибираємо,
    тоді модель про них просто не знає."""
    hidden = set()
    if not use_knowledge:
        hidden.add("search_knowledge")
    if not use_web:
        hidden.add("search_web")
    return [t for t in TOOLS if t["function"]["name"] not in hidden]


def run_agent(history, chat_id, use_knowledge=True, use_web=False):
    """Цикл агента: модель або відповідає, або просить викликати інструмент.
    Ми викликаємо його, додаємо результат в історію і питаємо модель знову.
    chat_id — щоб search_knowledge шукав лише у файлах цього чату.
    Повертає (відповідь, джерела з бази знань та інтернету)."""
    tools = available_tools(use_knowledge, use_web)
    sources = []
    web_searches = 0
    for _ in range(MAX_TOOL_STEPS):
        message = client.chat.completions.create(
            model=MODEL, messages=history, tools=tools
        ).choices[0].message
        if not message.tool_calls:
            # інструменти не потрібні — це фінальна відповідь
            return message.content, keep_cited_sources(message.content, sources)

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
    return answer, keep_cited_sources(answer, sources)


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


def build_history(messages, chat_id, use_knowledge=True, use_web=False):
    """System prompt + історія чату у форматі Groq (лише role і content, без id)."""
    system = SYSTEM_PROMPT + knowledge_note(chat_id, use_knowledge) + web_note(use_web)
    return [{"role": "system", "content": system}] + [
        {"role": m["role"], "content": m["content"]} for m in messages
    ]


@app.get("/")
def index():
    return FileResponse(INDEX_HTML)  # віддаємо сторінку чату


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

    # модель нічого не пам'ятає, тому щоразу надсилаємо всю історію чату
    previous = db.get_messages(chat_id)
    history = build_history(previous, chat_id, req.use_knowledge, req.use_web)
    history.append({"role": "user", "content": text})

    try:
        answer, sources = run_agent(history, chat_id, req.use_knowledge, req.use_web)
    except APIError:
        raise HTTPException(status_code=502, detail="Groq не відповів, спробуй ще раз")

    # зберігаємо обидва повідомлення лише коли відповідь успішна
    user_message = db.add_message(chat_id, "user", text)
    assistant_message = db.add_message(chat_id, "assistant", answer, sources)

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
        history = build_history(messages, chat_id, req.use_knowledge, req.use_web)
        answer, sources = run_agent(history, chat_id, req.use_knowledge, req.use_web)
    except APIError:
        raise HTTPException(status_code=502, detail="Groq не відповів, спробуй ще раз")

    db.delete_message(old_answer["id"])  # стару відповідь видаляємо лише після успіху
    return db.add_message(chat_id, "assistant", answer, sources)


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
