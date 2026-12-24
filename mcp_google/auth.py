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

from pathlib import Path

from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

ROOT = Path(__file__).resolve().parent.parent
CREDENTIALS_FILE = ROOT / "google_credentials.json"
TOKEN_FILE = ROOT / "google_token.json"

# Рівень доступу «б»: читати можна всі твої документи, а змінювати —
# лише файли, які створила сама NUYRA. Це обмеження перевіряє Google, а не ми.
SCOPES = [
    "https://www.googleapis.com/auth/drive.readonly",  # читати Docs, Sheets, Slides, шукати в Drive
    "https://www.googleapis.com/auth/drive.file",      # створювати й змінювати лише свої файли
]


class NotAuthorized(Exception):
    """Немає токена або він протух — треба увійти ще раз."""


def get_credentials():
    """Токен для запитів до Google. Протухлий токен оновлює сам."""
    if not TOKEN_FILE.exists():
        raise NotAuthorized("NUYRA ще не підключена до Google — запусти: python -m mcp_google.auth")
    creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES)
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
