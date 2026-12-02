# NUYRA — AI assistant with memory and tool calling

NUYRA is a browser-based AI chat assistant built with **Python, FastAPI and SQLite**, powered by an LLM through the **Groq API**. It keeps several conversations at once, remembers them after a restart, and calls real tools instead of guessing (date & time, a safe calculator, live weather).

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
- **Message actions** — copy, regenerate, delete
- **Markdown rendering** — lists, bold text, code blocks
- **Light and dark theme**, mobile-friendly layout

## Tech stack

| Layer | Technology |
|---|---|
| Backend | Python, FastAPI, Uvicorn |
| LLM | Groq API (`openai/gpt-oss-120b`), function / tool calling |
| Storage | SQLite |
| External API | Open-Meteo (weather), httpx |
| Frontend | Single-page HTML + vanilla JavaScript |

## How it works

```
Browser (static/index.html)
   │  REST: /chats, /chats/{id}/messages, /regenerate
   ▼
FastAPI (app.py) ──► Groq LLM ──► tool call? ──► tools.py (datetime / calculator / weather)
   │                    ▲                              │
   │                    └──────── tool result ─────────┘
   ▼
SQLite (db.py) — chats and messages
```

The agent loop allows up to 5 consecutive tool calls per answer, then returns the final reply.

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/chats` | list chats |
| POST | `/chats` | create a chat |
| DELETE | `/chats/{chat_id}` | delete a chat |
| GET | `/chats/{chat_id}/messages` | chat history |
| POST | `/chats/{chat_id}/messages` | send a message, get the AI reply |
| POST | `/chats/{chat_id}/regenerate` | regenerate the last reply |
| DELETE | `/messages/{message_id}` | delete a message |

## Run locally

```bash
git clone https://github.com/annaprotsek/nuyra-chat.git
cd nuyra-chat
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Get a free API key at [console.groq.com/keys](https://console.groq.com/keys) and create a `.env` file:

```
GROQ_API_KEY=your_key
```

Start the server:

```bash
uvicorn app:app --reload
```

Open **http://127.0.0.1:8000**.

### Open from your phone (same Wi-Fi)

```bash
uvicorn app:app --host 0.0.0.0
```

Find your computer's IPv4 address (`ipconfig` on Windows) and open `http://<that-ip>:8000` on the phone.

> There is no login yet, so only expose it on a trusted home network.

## Roadmap

- Answer questions from uploaded documents (PDF / notes)
- Web search tool
- Authentication and deployment

## Author

Anna Protsyk — AI chatbot & automation developer.
