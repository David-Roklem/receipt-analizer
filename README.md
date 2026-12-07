# receipt-analyzer — a Telegram bot that tracks expenses from receipt photos

You send the bot a photo of a receipt → OpenAI Vision (**gpt-6-luna**, the
cheapest vision model) extracts the date, store, amount, currency and
category → the record goes to Google Sheets. You can ask about your expenses
in plain text, and on the 1st of each month the bot sends you an analytical
digest for the previous month.

## Features

- 📷 **Receipt photo → a structured record.** The image is compressed to
  1024px / JPEG-80 before upload (direct vision token savings), the output is
  strictly validated against a Pydantic schema (`with_structured_output`),
  and hallucinations are blocked: a blurry receipt = an honest refusal.
- 📄 **Images sent as files** (mime `image/*`) are handled the same way as photos.
- 🗑 **An inline delete button** for the record — right on the confirmation card.
- 💬 **Free-form questions**: "How much did I spend on groceries this month?",
  "Show my last 5 receipts" — a light ReAct agent (LangGraph + `MemorySaver`)
  with tools that read and aggregate Google Sheets.
- ✍️ **Manual text input**: "Log: taxi 1500 AMD today" — for when the
  photo did not work out.
- 📊 **The monthly report**: on the 1st at `REPORT_HOUR` through the built-in
  `AsyncIOScheduler` (no system schedulers), or on demand with `/report`.
  All the math happens in Python; only a compact JSON summary goes to the LLM.
- 🔒 **A whitelist** (`ALLOWED_USER_IDS`): strangers cannot spend your OpenAI balance.

## Stack

aiogram 3 (long polling) · LangChain LCEL + LangGraph · gpt-6-luna ·
gspread (Google Sheets) · Pillow · APScheduler · pydantic-settings · uv

## Project structure

| File | Purpose |
|---|---|
| `pyproject.toml` | dependencies and the uv / ruff settings |
| `.env.example` | settings template → copy to `.env` |
| `src/config.py` | reading and validating settings (pydantic-settings) |
| `src/llm.py` | the chat model factory: the single place where the LLM provider is chosen |
| `src/schemas.py` | Pydantic models for the receipt / expense / summary + date and money helpers |
| `src/sheets.py` | the gspread wrapper: headers, add, delete, select, aggregate |
| `src/ai_engine.py` | LangChain/LangGraph: the vision chain, the ReAct agent, the digest |
| `src/monthly_report.py` | collecting month statistics + the LLM digest |
| `src/bot.py` | the aiogram 3 entry point + APScheduler |
| `scripts/selfcheck.py` | an offline project check without API keys |

## Installation (Windows)

### 0. Requirements

- Windows 10/11 and internet access.
- [uv](https://docs.astral.sh/uv/) — the only tool you need to manage the
  environment (it downloads Python 3.11+ by itself if it is missing).

### 1. Install uv

PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Restart the terminal and check:

```powershell
uv --version
```

### 2. Install the dependencies

In the project folder:

```powershell
uv sync
```

uv downloads Python (if needed), creates `.venv` and locks the versions in
`uv.lock`. No pip and no manual venv creation.

### 3. Create the Telegram bot

1. Message [@BotFather](https://t.me/BotFather) → `/newbot` → pick a name and
   a username.
2. Copy the token that looks like `1234567890:AA...` — this is
   `TELEGRAM_BOT_TOKEN`.
3. Get your numeric id from [@userinfobot](https://t.me/userinfobot) — this is
   `ALLOWED_USER_IDS`.

### 4. Get the OpenAI key

1. Go to [platform.openai.com](https://platform.openai.com/) → **API keys** →
   *Create new secret key*.
2. Top up your balance (Billing). The default model is **gpt-6-luna**:
   recognizing one receipt costs a fraction of a cent (see openai.com/pricing
   for current prices).

### 5. Set up Google Sheets

1. Open [console.cloud.google.com](https://console.cloud.google.com/) and
   create a project (for example, `receipt-analyzer`).
2. In the project, enable the **Google Sheets API**: APIs & Services →
   Library → Google Sheets API → Enable.
3. **APIs & Services → Credentials → Create credentials → Service account**.
   Any name; you can skip the role.
4. Open the service account → the **Keys** tab → *Add key → Create new key →
   JSON*. Put the downloaded file in the project root as `credentials.json`
   (this is `GOOGLE_CREDENTIALS_PATH`).
5. Copy the service account email
   (it looks like `bot@project.iam.gserviceaccount.com`).
6. Create an empty spreadsheet on
   [docs.google.com/spreadsheets](https://docs.google.com/spreadsheets/),
   click "Share" and add that email as an **Editor**.
7. Copy the spreadsheet id from the URL:
   `https://docs.google.com/spreadsheets/d/`**`<THIS_PART>`**`/edit` —
   this is `GOOGLE_SHEET_ID`.

The bot creates the worksheet named in `SHEET_NAME` and its header row
(Date, Merchant, Category, Amount, Currency, Items, Source) automatically
on the first start.

### 6. Fill in .env

```powershell
copy .env.example .env
```

Open `.env` and fill in: the bot token, your id, the OpenAI key, the
spreadsheet id. Do not forget `TIMEZONE` (for example `Asia/Yerevan` or
`Europe/Moscow`) — the report start hour depends on it.

### 7. Run the bot

```powershell
uv run python -m src.bot
```

The console shows `Google Sheets connected` and
`Bot started (long polling)`. Stop it with `Ctrl+C`.

A quick check without keys or network (imports, schemas, the agent, image
compression):

```powershell
uv run python scripts/selfcheck.py
```

## How to use it

| What you do | What happens |
|---|---|
| 📷 send a receipt photo | "Analyzing the receipt…" → a confirmation card with a delete button |
| 📄 send an image as a file | the same flow (mime `image/*`) |
| ✍️ "Log: taxi 1500 AMD today" | the agent saves a row to the sheet |
| 💬 "How much did I spend on groceries this month?" | the agent aggregates Google Sheets and answers |
| 💬 "Show my last 5 receipts" | the agent reads the last rows |
| `/report` | the analytical digest for the previous month, right now |
| the 1st of the month, `REPORT_HOUR`:00 | the same report goes to everyone on the whitelist |

If a receipt is blurry or cut off, the bot honestly refuses
("Could not recognize…") and asks you to retake the photo or type the
expense as text — **without retrying the LLM** and without extra token costs.

## Changing the model or the provider

- The model: `OPENAI_MODEL` in `.env` (default `gpt-6-luna`).
- The provider: `LLM_PROVIDER=openai` in `.env`. The single place where the
  choice is made is the `create_chat_model()` factory in `src/llm.py`; the
  rest of the code (prompts, schemas, chains, the agent) does not care about
  the provider.
- `anthropic` and `gemini` are kept for the future: their packages are
  intentionally not in the dependencies. If you select one, the bot explains
  what to install (the branch template is in the comments of `src/llm.py`).

## How the budget is saved

- only `gpt-6-luna` — the cheapest OpenAI vision model;
- photos are compressed to 1024px / JPEG-80 before upload → several times
  fewer input tokens;
- at most 1 retry, and only on a temporary API error
  (`.with_retry(stop_after_attempt=2)`); a physically unreadable photo is
  never "pushed" with retries;
- the monthly report: the math is done in Python, the LLM only gets a small
  JSON;
- an empty month → the report is built with no LLM call at all.

## Troubleshooting (Windows)

| Symptom | Cause and fix |
|---|---|
| `UnicodeEncodeError` / garbage in the console | run `chcp 65001` or `set PYTHONUTF8=1` (the code sets UTF-8 itself, but old terminals are picky) |
| `Service account key file not found` | check `GOOGLE_CREDENTIALS_PATH` and that `credentials.json` is in the project root |
| `gspread ... APIError: 403` | the spreadsheet is not shared with the service account email (Editor role) |
| `401 Incorrect API key` from OpenAI | check `OPENAI_API_KEY` and your account balance |
| `Conflict: terminated by other getUpdates` | the bot is already running in another window — stop it |
| The report arrives "not at 9 am" | set your time zone in `TIMEZONE` |
| An iPhone sends a HEIC file | retake it as a normal photo (Pillow does not read HEIC) or convert it to JPEG |
#   r e c e i p t - a n a l i z e r  
 