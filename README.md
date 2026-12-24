# NUYRA — AI assistant with memory and tool calling

🇺🇦 [Українська версія](README.uk.md)

NUYRA is a browser-based AI chat assistant built with **Python, FastAPI and SQLite**, powered by an LLM through the **Groq API**. It keeps several conversations at once, remembers them after a restart, and calls real tools instead of guessing (date & time, a safe calculator, live weather). Each chat has its own **knowledge base** (RAG over your PDF / DOCX / TXT / MD files), NUYRA can **search the web** and cite its sources, and it works with your **Google Drive, Gmail, Google Calendar and GitHub through MCP** (Model Context Protocol) — reading on its own, but creating or changing anything only after you click «Так» (Yes).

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
  - Google Drive / Docs / Sheets / Slides, Gmail and Google Calendar via a custom **MCP server**
  - GitHub via GitHub's official remote **MCP server**
- **Per-chat knowledge base (RAG)** — upload PDF, DOCX, TXT or MD files to a chat and NUYRA answers from them, showing the source file and page (PDF) or section (DOCX). Files of one chat are never visible in another
- **Web search with sources** — turn on "Пошук в інтернеті" and NUYRA finds fresh information (news, releases, facts) and shows links to the pages it used
- **Services via MCP** — the «Сервіси» (Services) menu under the message box turns each service on or off:
  - **Google Drive** — find files, read Docs / Sheets / Slides, create and append to them
  - **Gmail** — search and read mail, create drafts (NUYRA never sends email)
  - **Google Calendar** — show events, create new ones
  - **GitHub** — read repositories, files, issues and pull requests, create / update issues and add comments
- **«Так / Ні» action cards** — every change is shown as a card with the exact content (document text, table preview, slide list, the email, an event date block, issue labels) and runs only after you confirm it; failed actions can be retried
- **Connections page** — the status of every service, what it can and deliberately can't do, step-by-step connect instructions and a «Перевірити зараз» (check now) button
- **Sources and steps** — chips under each answer link to the file, page, document, email, event or issue it used, and a «Зроблено за N кроків» block lists what NUYRA read before answering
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
| MCP | official `mcp` Python SDK (server + client; stdio and Streamable HTTP), Google APIs (Drive, Docs, Sheets, Slides, Gmail, Calendar) with OAuth, GitHub's remote MCP server |
| Frontend | Single-page HTML + vanilla JavaScript |

## How it works

```
Browser (static/index.html)
   │  REST: /chats, /chats/{id}/messages, /chats/{id}/knowledge, /regenerate
   ▼
FastAPI (app.py) ──► Groq LLM ──► tool call? ──► tools.py
   │                    ▲                          ├─ datetime / calculator / weather
   │                    │                          ├─ search_knowledge ──► knowledge.py ──► Qdrant (filter: chat_id)
   │                    │                          ├─ search_web ──► Tavily
   │                    │                          └─ MCP tools ──► mcp_client.py ══ MCP (stdio) ══► mcp_google/server.py ──► Google APIs
   │                    │                                                         ══ MCP (HTTP) ═══► api.githubcopilot.com/mcp ──► GitHub
   │                    └──────── tool result ─────┘
   ▼
SQLite (db.py) — chats and messages (+ answer sources)
```

**Knowledge base (RAG).** An uploaded file is split into ~800-character chunks, each chunk is turned into an embedding by Gemini and stored in Qdrant together with its `chat_id`, file name and page/section. When the model calls `search_knowledge`, the server (not the model) adds the current `chat_id` to the filter, so a chat can only ever see its own files. Deleting a chat deletes its chunks too.

**MCP.** Services are listed in `mcp_servers.json` (command or URL, required files / env variables / OAuth scopes, which tools to expose, texts for the UI). `mcp_client.py` opens one session per server — a subprocess over stdio or a remote server over Streamable HTTP — asks for the tool list and converts it to compact Groq tools.

- `mcp_google/server.py` is a standalone MCP server built with the official SDK: 15 tools for Drive / Docs / Sheets / Slides (`drive_search`, `docs_read`, `docs_create`, …), Gmail (`gmail_search`, `gmail_read`, `gmail_create_draft`) and Calendar (`calendar_list_events`, `calendar_create_event`). Google itself limits writes: `drive.readonly` + `drive.file` (change only files NUYRA created), `gmail.readonly` + `gmail.compose` (drafts, no sending), `calendar.events`.
- GitHub uses GitHub's official remote MCP server with a fine-grained token; only 10 tools are exposed (reading repos, files, commits, issues, PRs; writing issues and comments) — no code changes, merges or deletions.

Every tool carries the standard `readOnlyHint` annotation. Read-only tools run right away. A tool that changes data is **never** run by the agent: it stops, saves the proposed action, and the UI shows a card built by the server from the exact arguments, with «Так» / «Ні» buttons. The action is claimed atomically in SQLite, so a double click can't run it twice.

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
| POST | `/chats/{chat_id}/actions/{message_id}` | answer a proposed action: `{"approve": true/false}` (approve again to retry a failed one) |
| GET | `/mcp/status` | state of every MCP service: `ok`, `login`, `relogin` or `down` |
| POST | `/mcp/{service_id}/check` | reconnect to a service (re-reads `.env`) |
| GET | `/google/status` | is Google Drive connected (legacy) |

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

### Connect Google (optional)

1. In [Google Cloud Console](https://console.cloud.google.com) create a project and enable **Google Drive, Docs, Sheets, Slides, Gmail and Google Calendar APIs**.
2. Configure the OAuth consent screen (External, status *Testing*) and add your Gmail address as a **test user**.
3. Create an OAuth client of type **Desktop app**, download the JSON and save it as `google_credentials.json` in the project root.
4. Sign in once (opens a browser; on "Google hasn't verified this app" choose *Advanced → Go to NUYRA*):
   ```bash
   python -m mcp_google.auth
   ```
   The token is saved to `google_token.json`. Both files are secrets and are git-ignored.
5. Open **Сервіси** under the message box and turn on Google Drive, Gmail and / or Google Calendar.

### Connect GitHub (optional)

1. On github.com open *Settings → Developer settings → Fine-grained tokens* and create a token for the repositories you want (Issues: Read and write; Contents and Pull requests: Read).
2. Add it to `.env`:
   ```
   GITHUB_TOKEN=your_token
   ```
3. On the **Підключення** (Connections) page press **Перевірити зараз**, then turn on GitHub in **Сервіси**.

Inspect the MCP server on its own: `npx @modelcontextprotocol/inspector python -m mcp_google.server`.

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
- ~~Google Docs / Sheets / Slides~~ ✅ via a custom MCP server with confirmation of every change
- ~~More MCP servers~~ ✅ Gmail, Google Calendar and GitHub, with a services menu and a connections page
- Live progress while NUYRA works (streaming)
- OCR for scanned PDFs
- Authentication and deployment

## Author

Anna Protsyk — AI chatbot & automation developer.
