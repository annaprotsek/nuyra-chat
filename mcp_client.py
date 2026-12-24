"""NUYRA як MCP-клієнт: підключається до MCP-сервера Google (mcp_google/server.py).

Що робить клієнт за протоколом MCP:
  1. запускає сервер окремим процесом і говорить з ним через stdin/stdout (транспорт stdio);
  2. питає «які в тебе інструменти?» (list_tools) — отримує назви, описи, JSON-схеми;
  3. перекладає їх у формат інструментів Groq, щоб модель могла їх викликати;
  4. коли модель просить інструмент — передає виклик серверу (call_tool) і повертає результат.

Нюанс: MCP SDK асинхронний (asyncio), а наш агент у app.py — звичайний синхронний код.
Тому сеанс живе у власному фоновому потоці зі своїм event loop, а синхронні функції
нижче (tools(), call()) передають туди задачі й чекають на результат.
Сеанс відкривається один раз і тримається, поки працює NUYRA — сервер не стартує
заново на кожне повідомлення.
"""

import asyncio
import json
import sys
import threading
from pathlib import Path

from mcp import Client
from mcp.client.stdio import StdioServerParameters

from mcp_google.auth import CREDENTIALS_FILE, TOKEN_FILE

ROOT = Path(__file__).resolve().parent
SERVER = StdioServerParameters(
    command=sys.executable,             # той самий Python з .venv
    args=["-m", "mcp_google.server"],
    cwd=str(ROOT),
)
TIMEOUT = 60  # секунд на один виклик Google


class GoogleMCP:
    def __init__(self):
        self._loop = None
        self._client = None
        self._stop = None
        self._tools = None  # кеш: [Tool] з сервера
        self._lock = threading.Lock()

    # ---------- фоновий потік із сеансом ----------

    def _start(self):
        """Запускає потік, у якому відкритий MCP-сеанс; чекає, поки сеанс готовий."""
        ready = threading.Event()
        failure = []

        async def session():
            self._stop = asyncio.Event()
            try:
                async with Client(SERVER) as client:  # тут клієнт і сервер «знайомляться» (initialize)
                    self._client = client
                    ready.set()
                    await self._stop.wait()            # тримаємо сеанс відкритим
            except BaseException as error:              # сервер не стартував або впав
                failure.append(error)
            finally:
                self._client = None
                ready.set()

        def thread():
            self._loop = asyncio.new_event_loop()
            self._loop.run_until_complete(session())

        threading.Thread(target=thread, name="mcp-google", daemon=True).start()
        ready.wait(TIMEOUT)
        if self._client is None:
            raise RuntimeError(f"MCP-сервер Google не запустився: {failure[0] if failure else 'таймаут'}")

    def _run(self, coroutine_factory):
        """Виконує корутину в потоці сеансу і повертає результат (синхронно).
        Якщо сеанс упав — один раз перепідключаємось."""
        for attempt in range(2):
            with self._lock:
                if self._client is None:
                    self._tools = None
                    self._start()
                client, loop = self._client, self._loop
            future = asyncio.run_coroutine_threadsafe(coroutine_factory(client), loop)
            try:
                return future.result(TIMEOUT)
            except Exception:
                if attempt or self._client is not None:
                    raise  # помилка не через обірваний сеанс — віддаємо як є
        raise RuntimeError("MCP-сервер Google недоступний")

    # ---------- те, чим користується app.py ----------

    def status(self):
        """Чи можна користуватися Google: є паспорт застосунку і токен входу."""
        if not CREDENTIALS_FILE.exists():
            return {"connected": False, "reason": "Немає google_credentials.json"}
        if not TOKEN_FILE.exists():
            return {"connected": False, "reason": "Потрібен вхід: python -m mcp_google.auth"}
        return {"connected": True}

    def _list(self):
        if self._tools is None:
            self._tools = self._run(lambda c: c.list_tools()).tools
        return self._tools

    def tools(self, read_only=True):
        """Інструменти сервера у форматі Groq. read_only=True — лише ті, що нічого не змінюють
        (сервер позначає їх анотацією readOnlyHint)."""
        result = []
        for tool in self._list():
            is_read = bool(tool.annotations and tool.annotations.read_only_hint)
            if read_only and not is_read:
                continue
            result.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.input_schema,  # JSON Schema з MCP підходить Groq як є
                },
            })
        return result

    def is_read_only(self, name):
        return any(t.name == name and t.annotations and t.annotations.read_only_hint for t in self._list())

    def call(self, name, arguments_json):
        """Виклик інструмента на MCP-сервері. Повертає текст (JSON) для моделі."""
        try:
            arguments = json.loads(arguments_json or "{}")
        except ValueError:
            return json.dumps({"error": "Некоректні аргументи інструмента"}, ensure_ascii=False)
        try:
            result = self._run(lambda c: c.call_tool(name, arguments))
        except Exception as error:
            return json.dumps({"error": f"Google недоступний: {error}"}, ensure_ascii=False)
        text = "\n".join(block.text for block in result.content if hasattr(block, "text"))
        if result.is_error:
            return json.dumps({"error": text or "Помилка інструмента"}, ensure_ascii=False)
        return text

    def close(self):
        if self._loop and self._stop:
            self._loop.call_soon_threadsafe(self._stop.set)


google = GoogleMCP()  # один клієнт на всю NUYRA
