"""NUYRA як MCP-клієнт: підключається до MCP-серверів зі списку mcp_servers.json.

Що робить клієнт за протоколом MCP (для кожного сервера):
  1. підключається до сервера одним із двох транспортів:
     • stdio — запускає сервер окремим процесом і говорить через stdin/stdout (наш mcp_google);
     • Streamable HTTP — сервер десь в інтернеті, запити йдуть HTTP POST на URL (GitHub);
     протокол (JSON-RPC повідомлення initialize, tools/list, tools/call) однаковий — різний лише «дріт»;
  2. знайомиться з ним (initialize) — сервер може передати інструкції для моделі;
  3. питає «які в тебе інструменти?» (list_tools) — отримує назви, описи, JSON-схеми;
  4. перекладає їх у формат інструментів Groq, щоб модель могла їх викликати;
  5. коли модель просить інструмент — передає виклик потрібному серверу (call_tool).

Новий сервер додається записом у mcp_servers.json — без змін у коді, як у Claude Desktop.

Сервіс і процес — не одне й те саме: Google Drive, Gmail і Calendar — три сервіси
(окремі перемикачі, свої набори інструментів), але один процес mcp_google.server.
Сервіси з однаковою командою запуску ділять один процес — так економимо пам'ять.

Нюанс: MCP SDK асинхронний (asyncio), а наш агент у app.py — звичайний синхронний код.
Тому кожен сеанс живе у власному фоновому потоці зі своїм event loop, а синхронні
методи нижче передають туди задачі й чекають на результат. Сеанс відкривається один раз
(при першому використанні) і тримається, поки працює NUYRA.
"""

import asyncio
import json
import os
import re
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from mcp import Client
from mcp.client.stdio import StdioServerParameters
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

ROOT = Path(__file__).resolve().parent
CONFIG_FILE = ROOT / "mcp_servers.json"
TIMEOUT = 60  # секунд на один виклик
# Groq на безкоштовному тарифі обмежує токени за хвилину (інакше 429 і чекання по 20 с).
# Описи інструментів ідуть у КОЖЕН запит до моделі, а в GitHub вони — на сторінку,
# тому стискаємо їх і обрізаємо завеликі результати.
MAX_TOOL_DESCRIPTION = 300
MAX_PARAM_DESCRIPTION = 120
MAX_RESULT = 6000


def shorten(text, limit):
    text = " ".join((text or "").split())  # прибираємо переноси й зайві пробіли
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "…"


def compact_schema(schema):
    """Копія JSON Schema з короткими описами параметрів (самі параметри й типи не чіпаємо)."""
    if isinstance(schema, dict):
        return {k: shorten(v, MAX_PARAM_DESCRIPTION) if k == "description" and isinstance(v, str)
                else compact_schema(v) for k, v in schema.items()}
    if isinstance(schema, list):
        return [compact_schema(item) for item in schema]
    return schema


def expand_env(value):
    """"Bearer ${GITHUB_TOKEN}" → "Bearer <значення з .env>". Секрети лишаються в .env,
    а не в mcp_servers.json, який іде в git."""
    return re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m.group(1), ""), value)


@asynccontextmanager
async def http_transport(url, headers):
    """Транспорт Streamable HTTP з нашими заголовками (токен, обмеження інструментів)."""
    async with create_mcp_http_client(headers=headers) as http:
        async with streamable_http_client(url, http_client=http) as streams:
            yield streams


def root_cause(error):
    """asyncio загортає помилку в ExceptionGroup («unhandled errors in a TaskGroup») —
    дістаємо справжню, напр. «401 Unauthorized»."""
    while isinstance(error, BaseExceptionGroup) and error.exceptions:
        error = error.exceptions[0]
    return f"{type(error).__name__}: {error}"


MAX_RESOURCE = 20000  # стільки символів вбудованого файлу максимум віддаємо моделі


def block_text(block):
    """Результат інструмента в MCP — список блоків різних типів. Текст беремо з text,
    а вміст файлу (як get_file_contents у GitHub) — з вбудованого ресурсу (resource)."""
    if getattr(block, "text", None):
        return block.text
    resource = getattr(block, "resource", None)
    if resource is not None and getattr(resource, "text", None):
        return f"--- {resource.uri} ---\n{resource.text[:MAX_RESOURCE]}"
    return None


class MCPConnection:
    """Один MCP-сервер — процес (stdio) або адреса (HTTP) — і відкритий до нього сеанс."""

    def __init__(self, config, name):
        self.config = config
        self.name = name
        self._loop = None
        self._client = None
        self._stop = None
        self._tools = None         # кеш: [Tool] з сервера
        self._instructions = None  # інструкції сервера для моделі (з initialize)
        self.last_error = None     # чому сервер не запустився востаннє (для меню «Сервіси»)
        self._lock = threading.Lock()

    # ---------- фоновий потік із сеансом ----------

    def _start(self):
        """Запускає потік, у якому відкритий MCP-сеанс; чекає, поки сеанс готовий."""
        ready = threading.Event()
        failure = []
        async def session():
            self._stop = asyncio.Event()
            try:
                async with Client(self._transport()) as client:  # тут клієнт і сервер «знайомляться»
                    self._client = client
                    self._instructions = client.instructions
                    ready.set()
                    await self._stop.wait()           # тримаємо сеанс відкритим
            except BaseException as error:             # сервер не стартував або впав
                failure.append(error)
            finally:
                self._client = None
                ready.set()

        def thread():
            self._loop = asyncio.new_event_loop()
            self._loop.run_until_complete(session())

        threading.Thread(target=thread, name=f"mcp-{self.name}", daemon=True).start()
        ready.wait(TIMEOUT)
        if self._client is None:
            self.last_error = str(root_cause(failure[0])) if failure else "таймаут"
            raise RuntimeError(f"MCP-сервер {self.name} не запустився: {self.last_error}")
        self.last_error = None

    def _transport(self):
        if "url" in self.config:  # віддалений сервер
            headers = {k: expand_env(v) for k, v in self.config.get("headers", {}).items()}
            return http_transport(self.config["url"], headers)
        command = self.config["command"]
        return StdioServerParameters(
            command=sys.executable if command == "python" else command,  # той самий Python з .venv
            args=self.config.get("args", []), cwd=str(ROOT),
        )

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
        raise RuntimeError(f"MCP-сервер {self.name} недоступний")

    def list_tools(self):
        if self._tools is None:
            self._tools = self._run(lambda c: c.list_tools()).tools
        return self._tools

    def instructions(self):
        self.list_tools()  # відкриває сеанс, якщо ще не відкритий
        return self._instructions

    def call(self, name, arguments):
        result = self._run(lambda c: c.call_tool(name, arguments))
        text = "\n".join(filter(None, (block_text(block) for block in result.content)))
        if result.is_error:
            return json.dumps({"error": text or "Помилка інструмента"}, ensure_ascii=False)
        return text

    def close(self):
        if self._loop and self._stop:
            self._loop.call_soon_threadsafe(self._stop.set)


PUBLIC_FIELDS = ("description", "can", "cannot", "account", "connect")


class MCPService:
    """Сервіс з mcp_servers.json: назва для перемикача, умови підключення і (необов'язково)
    список інструментів, які з сервера беремо."""

    def __init__(self, service_id, config, connection):
        self.id = service_id
        self.config = config
        self.label = config.get("label", service_id)
        self.connection = connection

    def status(self):
        """Готовий, якщо є потрібні файли (токен входу), змінні в .env і дозволи в токені.
        state: ok — працює; login — потрібен вхід; relogin — повторний вхід; down — сервер не відповідає."""
        setup = self.config.get("setup")
        for name in self.config.get("requires_files", []):
            if not (ROOT / name).exists():
                return {"connected": False, "state": "login", "reason": setup or f"Немає файлу {name}"}
        for name in self.config.get("requires_env", []):
            if not os.environ.get(name):
                return {"connected": False, "state": "login", "reason": setup or f"Додай {name} у .env"}
        scopes = self.config.get("requires_scopes")
        if scopes:
            token = self.config.get("token_file", "google_token.json")
            granted = set(json.loads((ROOT / token).read_text(encoding="utf-8")).get("scopes", []))
            if not set(scopes) <= granted:
                return {"connected": False, "state": "relogin",
                        "reason": self.config.get("rescope", setup or "Потрібен повторний вхід")}
        if self.connection.last_error:
            return {"connected": True, "state": "down", "reason": "Сервер не відповідає"}
        return {"connected": True, "state": "ok"}

    def public(self):
        """Що показати в меню «Сервіси» і на сторінці «Підключення» (без секретів)."""
        return {"label": self.label, **{key: self.config[key] for key in PUBLIC_FIELDS if key in self.config}}

    def check(self):
        """«Перевірити зараз»: пробуємо (пере)підключитися до сервера і повертаємо новий стан."""
        if self.status()["state"] in ("ok", "down"):
            self.connection._tools = None
            try:
                self.list_tools()
            except Exception:
                pass
        return self.status()

    def list_tools(self):
        allowed = self.config.get("tools")  # лише ці інструменти (якщо список заданий)
        tools = self.connection.list_tools()
        return [t for t in tools if t.name in allowed] if allowed else tools

    def schema(self, tool):
        """Схема параметрів для моделі. Якщо в mcp_servers.json для інструмента є "params" —
        лишаємо обов'язкові параметри і лише перелічені необов'язкові (менше токенів)."""
        schema = tool.input_schema
        keep = self.config.get("params", {}).get(tool.name)
        if keep is not None:
            required = schema.get("required", [])
            schema = {**schema, "properties": {name: spec for name, spec in schema.get("properties", {}).items()
                                               if name in required or name in keep}}
        return compact_schema(schema)


def is_read_only(tool):
    """Інструмент лише читає — так каже сам сервер стандартною анотацією readOnlyHint.
    Немає анотації — вважаємо, що змінює (безпечніше: тоді спитаємо «Так / Ні»)."""
    return bool(tool.annotations and tool.annotations.read_only_hint)


class MCPRegistry:
    """Усі MCP-сервіси NUYRA. app.py працює лише з цим класом."""

    def __init__(self, config_file=CONFIG_FILE):
        config = json.loads(config_file.read_text(encoding="utf-8")) if config_file.exists() else {}
        connections = {}
        self.services = {}
        for sid, cfg in config.get("servers", {}).items():
            key = cfg.get("url") or (cfg["command"], tuple(cfg.get("args", [])))
            if key not in connections:  # однакова команда — один спільний процес
                connections[key] = MCPConnection(cfg, sid)
            self.services[sid] = MCPService(sid, cfg, connections[key])
        self._connections = list(connections.values())
        self._owner = {}  # назва інструмента → сервіс, якому він належить

    def status(self):
        """Стан кожного сервісу: {"google": {"label", "connected", "reason"?}, ...}"""
        return {sid: {**s.public(), **s.status()} for sid, s in self.services.items()}

    def check(self, service_id):
        service = self.services.get(service_id)
        if service is None:
            return None
        return {**service.public(), **service.check()}

    def _ready(self, enabled):
        return [s for sid, s in self.services.items() if sid in enabled and s.status()["connected"]]

    def tools(self, enabled):
        """Інструменти увімкнених і готових сервісів у форматі Groq.
        Сервер, що не стартував, пропускаємо — чат працює і без нього."""
        result = []
        for service in self._ready(enabled):
            try:
                tools = service.list_tools()
            except Exception:
                continue
            for tool in tools:
                owner = self._owner.setdefault(tool.name, service)
                if owner is not service:
                    continue  # така назва вже є в іншого сервісу — модель не розрізнила б їх
                result.append({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": shorten(tool.description, MAX_TOOL_DESCRIPTION),
                        "parameters": service.schema(tool),  # JSON Schema з MCP підходить Groq
                    },
                })
        return result

    def instructions(self, enabled):
        """Інструкції від серверів увімкнених сервісів (сервер передає їх при знайомстві).
        Кілька сервісів одного процесу — інструкції один раз."""
        notes, seen = [], set()
        for service in self._ready(enabled):
            if service.connection in seen:
                continue
            seen.add(service.connection)
            try:
                text = service.connection.instructions()
            except Exception:
                continue
            if text:
                notes.append(text)
        return notes

    def _tool(self, name, service_id=None):
        service = self._owner.get(name)
        if service is None and service_id in self.services:
            # після перезапуску NUYRA ще не знає, чий інструмент, — питаємо вказаний сервіс
            candidate = self.services[service_id]
            if any(t.name == name for t in candidate.list_tools()):
                service = self._owner[name] = candidate
        if service is None:
            return None, None
        return service, next((t for t in service.list_tools() if t.name == name), None)

    def owner_id(self, name):
        service = self._owner.get(name)
        return service.id if service else None

    def is_read_only(self, name):
        _, tool = self._tool(name)
        return bool(tool and is_read_only(tool))

    def describe(self, name):
        """Опис інструмента від сервера (перший рядок) і назва сервісу — для картки «Так / Ні»."""
        service, tool = self._tool(name)
        if not tool:
            return name, ""
        return (tool.description or name).strip().splitlines()[0], service.label

    def call(self, name, arguments_json, server_id=None):
        """Виклик інструмента на його сервері. Повертає текст (JSON) для моделі.
        server_id — сервіс дії, підтвердженої після перезапуску NUYRA."""
        try:
            service, _ = self._tool(name, server_id)
        except Exception as error:
            return json.dumps({"error": f"Сервіс недоступний: {error}"}, ensure_ascii=False)
        if service is None:
            return json.dumps({"error": f"Невідомий інструмент {name}"}, ensure_ascii=False)
        try:
            arguments = json.loads(arguments_json or "{}")
        except ValueError:
            return json.dumps({"error": "Некоректні аргументи інструмента"}, ensure_ascii=False)
        try:
            result = service.connection.call(name, arguments)
            if len(result) > MAX_RESULT:
                result = result[:MAX_RESULT] + "\n…[результат обрізано — попроси менше даних]"
            return result
        except Exception as error:
            return json.dumps({"error": f"{service.label} недоступний: {error}"}, ensure_ascii=False)

    def close(self):
        for connection in self._connections:
            connection.close()


mcp_servers = MCPRegistry()  # одна на всю NUYRA
