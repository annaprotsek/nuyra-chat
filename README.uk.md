# NUYRA

🇬🇧 [English version](README.md)

Твоя AI-помічниця в браузері. Пиши українською чи англійською — NUYRA відповість тією ж мовою.

## Що вміє

- 💬 веде кілька розмов одночасно — кожна у своєму чаті
- ✨ сама придумує назву для кожного чату
- 💾 пам'ятає всі розмови, навіть після перезапуску
- 🛠 знає точну дату й час, рахує без помилок і підказує погоду в будь-якому місті
- 📚 у кожного чату своя база знань: завантаж PDF, DOCX, TXT чи MD — і NUYRA відповідатиме за ними (RAG на Qdrant). Файли одного чату не видно в іншому
- 🌐 шукає свіжу інформацію в інтернеті й показує посилання на джерела — увімкни «Пошук в інтернеті» під полем вводу
- 📄 працює з твоїми Google Docs, Sheets і Slides через MCP: знаходить і читає файли, а створює чи дописує — лише після твого «Так» у картці з точним вмістом. Увімкни «Google» під полем вводу
- 📝 гарно форматує відповіді: списки, жирний текст, код
- ⧉ ↻ × копіювання, перегенерація й видалення повідомлень
- 🌙 має світлу й темну тему
- 📱 зручно відкривається на телефоні

## Як запустити

1. Завантаж проєкт:
   ```bash
   git clone https://github.com/annaprotsek/nuyra-chat.git
   cd nuyra-chat
   ```

2. Підготуй усе потрібне (один раз):
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. Отримай безкоштовні ключі на [console.groq.com/keys](https://console.groq.com/keys),
   [aistudio.google.com/apikey](https://aistudio.google.com/apikey) (для ембедингів бази знань)
   і [app.tavily.com](https://app.tavily.com) (для пошуку в інтернеті, 1000 запитів на місяць)
   та створи файл `.env` з такими рядками:
   ```
   GROQ_API_KEY=твій_ключ
   GEMINI_API_KEY=твій_ключ
   TAVILY_API_KEY=твій_ключ
   ```

4. Запусти векторну базу Qdrant (потрібен [Docker Desktop](https://www.docker.com/products/docker-desktop/)):
   ```bash
   docker compose up -d
   ```
   Панель Qdrant: **http://localhost:6333/dashboard**

5. Запусти чат:
   ```bash
   uvicorn app:app --reload
   ```
   і відкрий у браузері **http://127.0.0.1:8000** 🎉

6. *(необов'язково)* Підключи Google:
   - у [Google Cloud Console](https://console.cloud.google.com) створи проєкт і увімкни Google Drive, Docs, Sheets і Slides API;
   - налаштуй екран згоди (External, статус *Testing*) і додай свою пошту в **Test users**;
   - створи OAuth-клієнт типу **Desktop app**, завантаж JSON і збережи як `google_credentials.json` у корені проєкту;
   - увійди один раз (відкриється браузер; на «Google hasn't verified this app» — *Advanced → Go to NUYRA*):
     ```bash
     python -m mcp_google.auth
     ```
   Токен збережеться в `google_token.json`. Обидва файли — секрети, вони в `.gitignore`.

7. Додай документи в базу знань чату: відкрий вкладку **База знань** у шапці чату
   (або натисни скріпку в полі вводу) і вибери чи перетягни PDF, DOCX, TXT чи MD.
   Можна й з терміналу — вкажи номер чату і файли:
   ```bash
   python knowledge.py 5 Лекція_4.pdf
   ```

## Як відкрити з телефону

Телефон і комп'ютер мають бути в одній Wi-Fi мережі.

1. Запусти чат так:
   ```bash
   uvicorn app:app --host 0.0.0.0
   ```
2. Дізнайся адресу комп'ютера командою `ipconfig` (рядок `IPv4`, щось на зразок `192.168.0.105`).
3. Відкрий на телефоні `http://192.168.0.105:8000`.

> ⚠️ Поки в чаті немає пароля, тому відкривай його так лише вдома.
