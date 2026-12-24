"""Авторизація в Google через OAuth.

Як це працює:
1. google_credentials.json — «паспорт» застосунку NUYRA з Google Cloud Console
   (каже Google, ХТО просить доступ).
2. Ти один раз входиш у свій акаунт і погоджуєшся — Google видає токен.
3. Токен лежить у google_token.json і сам оновлюється; повторно входити не треба
   (у режимі Testing Google просить вхід приблизно раз на 7 днів).

Обидва файли — секрети, вони в .gitignore.

Увійти (відкриє браузер):  python -m mcp_google.auth
"""

import json
from pathlib import Path

from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

ROOT = Path(__file__).resolve().parent.parent
CREDENTIALS_FILE = ROOT / "google_credentials.json"
TOKEN_FILE = ROOT / "google_token.json"

# Drive — рівень доступу «б»: читати можна всі твої документи, а змінювати —
# лише файли, які створила сама NUYRA. Це обмеження перевіряє Google, а не ми.
DRIVE_SCOPES = [
    "https://www.googleapis.com/auth/drive.readonly",  # читати Docs, Sheets, Slides, шукати в Drive
    "https://www.googleapis.com/auth/drive.file",      # створювати й змінювати лише свої файли
]
# Gmail і Calendar: такого вузького дозволу, як drive.file, у Google немає.
# gmail.compose технічно дозволяє й надсилати, calendar.events — змінювати будь-які події.
# Тому захист — у самому MCP-сервері: інструментів надсилання, редагування й видалення
# там просто немає, а створення проходить через картку «Так / Ні».
GMAIL_SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",  # шукати й читати листи
    "https://www.googleapis.com/auth/gmail.compose",   # створювати чернетки
]
CALENDAR_SCOPES = [
    "https://www.googleapis.com/auth/calendar.events",  # бачити й створювати події
]
SCOPES = DRIVE_SCOPES + GMAIL_SCOPES + CALENDAR_SCOPES


class NotAuthorized(Exception):
    """Немає токена або він протух — треба увійти ще раз."""


def get_credentials():
    """Токен для запитів до Google. Протухлий токен оновлює сам."""
    if not TOKEN_FILE.exists():
        raise NotAuthorized("NUYRA ще не підключена до Google — запусти: python -m mcp_google.auth")
    # без SCOPES: беремо ті дозволи, що справді видані (старий токен може не мати Gmail)
    creds = Credentials.from_authorized_user_file(str(TOKEN_FILE))
    if creds.valid:
        return creds
    if creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except RefreshError:
            raise NotAuthorized("Вхід у Google застарів — запусти ще раз: python -m mcp_google.auth")
        TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")
        return creds
    raise NotAuthorized("Вхід у Google недійсний — запусти ще раз: python -m mcp_google.auth")


def granted_scopes():
    """Які дозволи користувач уже дав (записані в google_token.json)."""
    if not TOKEN_FILE.exists():
        return set()
    return set(json.loads(TOKEN_FILE.read_text(encoding="utf-8")).get("scopes", []))


def require(scopes, service):
    """Перед викликом Gmail чи Calendar: якщо дозволу ще немає — зрозуміла помилка."""
    if not set(scopes) <= granted_scopes():
        raise NotAuthorized(f"Для {service} потрібен повторний вхід у Google: python -m mcp_google.auth")


def login():
    """Відкриває браузер з входом у Google і зберігає токен."""
    if not CREDENTIALS_FILE.exists():
        raise SystemExit(f"Не знайдено {CREDENTIALS_FILE.name} — завантаж його з Google Cloud Console")
    flow = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS_FILE), SCOPES)
    # port=0 — будь-який вільний порт; Google поверне тебе на http://localhost:<порт>
    creds = flow.run_local_server(
        port=0,
        prompt="consent",
        success_message="NUYRA підключена до Google ✓ Можна закрити цю вкладку.",
    )
    TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")
    print(f"Готово: токен збережено в {TOKEN_FILE.name}")


if __name__ == "__main__":
    login()
