# NUYRA — AI assistant with memory and tool calling

🇺🇦 [Українська версія](README.uk.md)

NUYRA is a browser-based AI chat assistant built with **Python, FastAPI and SQLite**, powered by an LLM through the **Groq API**. It keeps several conversations at once, remembers them after a restart, and calls real tools instead of guessing (date & time, a safe calculator, live weather). Each chat has its own **knowledge base** (RAG over your PDF / DOCX / TXT / MD files), and NUYRA can **search the web** and cite its sources.

It answers in the language the user writes in — **English or Ukrainian**.

> Personal project. The same architecture (LLM + tools + persistent memory) is what I use to build customer-support and FAQ chatbots for businesses.

## Features

- **Multiple chats** — each conversation lives in its own thread
- **Auto-generated chat titles** from the first message
- **Persistent memory** — all chats are stored in SQLite and survive restarts
- **Tool calling (AI agent)** — the model decides when to call a tool:
  - current date and time
  - safe calculator (AST-based, no `eval()`, guards against huge powers)
  - weather for any city via Open-Meteo (no API key needed)
  - search in the chat's knowledge base
  - web search via Tavily
- **Per-chat knowledge base (RAG)** — upload PDF, DOCX, TXT or MD files to a chat and NUYRA answers from them, showing the source file and page (PDF) or section (DOCX). Files of one chat are never visible in another
- **Web search with sources** — turn on "Пошук в інтернеті" and NUYRA finds fresh information (news, releases, facts) and shows links to the pages it used
- **Upload queue** — drag & drop several files, see progress, retry failed ones
- **Message actions** — copy, regenerate, delete
- **Markdown rendering** — lists, bold text, code blocks
- **Light and dark theme**, mobile-friendly layout

## Tech stack

| Layer | Technology |
|---|---|
| Backend | Python, FastAPI, Uvicorn |
| LLM | Groq API (`openai/gpt-oss-120b`), function / tool calling |
| Storage | SQLite (chats, messages), Qdrant (vector store for the knowledge base) |
| Embeddings | Google Gemini `gemini-embedding-001` |
| Documents | pypdf (PDF), python-docx (DOCX) |
| External API | Open-Meteo (weather), Tavily (web search), httpx |
| Frontend | Single-page HTML + vanilla JavaScript |

## How it works

```
Browser (static/index.html)
   │  REST: /chats, /chats/{id}/messages, /chats/{id}/knowledge, /regenerate
   ▼
FastAPI (app.py) ──► Groq LLM ──► tool call? ──► tools.py
   │                    ▲                          ├─ datetime / calculator / weather
   │                    │                          ├─ search_knowledge ──► knowledge.py ──► Qdrant (filter: chat_id)
   │                    │                          └─ search_web ──► Tavily
   │                    └──────── tool result ─────┘
   ▼
SQLite (db.py) — chats and messages (+ answer sources)
```

**Knowledge base (RAG).** An uploaded file is split into ~800-character chunks, each chunk is turned into an embedding by Gemini and stored in Qdrant together with its `chat_id`, file name and page/section. When the model calls `search_knowledge`, the server (not the model) adds the current `chat_id` to the filter, so a chat can only ever see its own files. Deleting a chat deletes its chunks too.

The agent loop allows up to 5 consecutive tool calls per answer (at most 2 web searches); if the model still wants more, it is asked to answer from what it has already found.

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/chats` | list chats |
| POST | `/chats` | create a chat |
| PATCH | `/chats/{chat_id}` | rename a chat |
| DELETE | `/chats/{chat_id}` | delete a chat and its knowledge base |
| GET | `/chats/{chat_id}/messages` | chat history |
| POST | `/chats/{chat_id}/messages` | send a message, get the AI reply |
| POST | `/chats/{chat_id}/regenerate` | regenerate the last reply |
| DELETE | `/messages/{message_id}` | delete a message |
| GET | `/chats/{chat_id}/knowledge` | files in the chat's knowledge base |
| POST | `/chats/{chat_id}/knowledge` | upload a file (PDF, DOCX, TXT, MD; up to 20 MB) |
| DELETE | `/chats/{chat_id}/knowledge/{doc_id}` | delete a file from the chat's knowledge base |

## Run locally

```bash
git clone https://github.com/annaprotsek/nuyra-chat.git
cd nuyra-chat
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Get free API keys at [console.groq.com/keys](https://console.groq.com/keys) (LLM),
[aistudio.google.com/apikey](https://aistudio.google.com/apikey) (embeddings for the knowledge base)
and [app.tavily.com](https://app.tavily.com) (web search, 1,000 requests/month), then create a `.env` file:

```
GROQ_API_KEY=your_key
GEMINI_API_KEY=your_key
TAVILY_API_KEY=your_key
```

Start the Qdrant vector database (requires [Docker Desktop](https://www.docker.com/products/docker-desktop/)):

```bash
docker compose up -d
```

Qdrant dashboard: **http://localhost:6333/dashboard**

Start the server:

```bash
uvicorn app:app --reload
```

Open **http://127.0.0.1:8000**.

To add documents, open a chat, switch to the **База знань** (Knowledge base) tab and drop files there, or use the paperclip in the message box. From the terminal: `python knowledge.py <chat_id> lecture.pdf`.

### Open from your phone (same Wi-Fi)

```bash
uvicorn app:app --host 0.0.0.0
```

Find your computer's IPv4 address (`ipconfig` on Windows) and open `http://<that-ip>:8000` on the phone.

> There is no login yet, so only expose it on a trusted home network.

## Roadmap

- ~~Answer questions from uploaded documents (PDF / notes)~~ ✅ per-chat knowledge base (PDF, DOCX, TXT, MD)
- ~~Web search tool~~ ✅ Tavily web search with source links
- OCR for scanned PDFs
- Authentication and deployment

## Author

Anna Protsyk — AI chatbot & automation developer.
