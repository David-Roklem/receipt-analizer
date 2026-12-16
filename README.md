# receipt-analyzer — a Telegram bot that tracks expenses from receipt photos

You send the bot a photo of a receipt → OpenAI Vision (the cheap
**gpt-6-luna** first, with one automatic **gpt-6.1-terra** retry when the
first pass is weak) extracts the date, store, amount, currency, category
and the full item list → the record goes to the month's own tab in Google
Sheets. You can ask about your expenses in plain text, and on the 1st of
each month the bot sends you an analytical digest for the previous month.

## Demo

[![A screen recording demonstrating the bot's work](screen_recording_bot_work_demonstration.mp4)](screen_recording_bot_work_demonstration.mp4)

A short screen recording of the full flow: a receipt photo → the extracted
expense card → the record in the Google spreadsheet.

## Features

- 📷 **Receipt photo → a structured record.** The image is compressed to
  1024px / JPEG-80 before upload (direct vision token savings), the output is
  strictly validated against a Pydantic schema (`with_structured_output`),
  and hallucinations are blocked: a blurry receipt = an honest refusal.
  The record carries the **full item list with prices** (translated to English)
  and the merchant name in Latin script. Recognition is two-tier: gpt-6-luna
  runs first, and gpt-6.1-terra retries once, only when the first result is
  weak (see "Model choice").
- 📄 **Images sent as files** (mime `image/*`) are handled the same way as photos.
- 🗑 **An inline delete button** for the record — right on the confirmation card.
- 📅 **Monthly tabs**: each month's expenses live in their own worksheet
  ('December 2026'), created automatically on the first record of the month.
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

aiogram 3 (long polling) · LangChain LCEL + LangGraph · gpt-6-luna +
gpt-6.1-terra fallback · gspread (Google Sheets) · Pillow · APScheduler ·
pydantic-settings · uv

## Project structure

| File | Purpose |
|---|---|
| `pyproject.toml` | dependencies and the uv / ruff settings |
| `.env.example` | settings template → copy to `.env` |
| `src/config.py` | reading and validating settings (pydantic-settings) |
| `src/llm.py` | the chat model factory: the single place where the LLM provider is chosen |
| `src/schemas.py` | Pydantic models for the receipt / expense / summary + date and money helpers |
| `src/sheets.py` | the gspread wrapper: monthly tabs, headers, add, delete, select, aggregate |
| `src/ai_engine.py` | LangChain/LangGraph: the vision chain, the ReAct agent, the digest |
| `src/monthly_report.py` | collecting month statistics + the LLM digest |
| `src/bot.py` | the aiogram 3 entry point + APScheduler |
| `src/logging_config.py` | logging setup: stdout/stderr split + a rotating log file |
| `scripts/selfcheck.py` | an offline project check without API keys |
| `Dockerfile` / `docker-compose.yml` | server deployment: the bot container + Dozzle |
| `.github/workflows/ci-cd.yml` | CI/CD: checks + deploy to the server on every push to `main` |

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

### 4. Get an LLM key (OpenAI or DeepSeek)

**OpenAI** (default):

1. Go to [platform.openai.com](https://platform.openai.com/) → **API keys** →
   *Create new secret key*.
2. Top up your balance (Billing). The primary model is **gpt-6-luna** —
   recognizing one receipt costs a fraction of a cent; the fallback
   **gpt-6.1-terra** is substantially pricier and runs only when the first
   pass is weak (see "Model choice" and openai.com/pricing for current
   prices).

**DeepSeek** (cheaper alternative):

1. Go to [platform.deepseek.com](https://platform.deepseek.com/) → **API keys**.
2. In `.env`, set `LLM_PROVIDER=deepseek` and `DEEPSEEK_API_KEY`. The bot then
   runs on **deepseek-flash** for everything, including receipt photos (see
   "Model choice"), so no OpenAI key is needed at all.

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

The bot creates a worksheet (tab) for each month — named like
`December 2026` — together with its header row (Date, Merchant, Category,
Amount, Currency, Items, Source): the first record of a month creates the
new tab automatically.

### 6. Fill in .env

```powershell
copy .env.example .env
```

Open `.env` and fill in: the bot token, your id, the LLM key (OpenAI or
DeepSeek — see step 4), the spreadsheet id. Do not forget `TIMEZONE` (for
example `Asia/Yerevan` or `Europe/Moscow`) — the report start hour depends
on it.

### 7. Run the bot

```powershell
uv run python -m src.bot
```

The console shows `Google Sheets connected` and
`Bot started (long polling)`. Stop it with `Ctrl+C`.

Everything is also written to `logs/bot.log`: INFO and below go to stdout,
warnings and errors to stderr, and the file is rotated daily (and early if it
grows past `LOG_MAX_BYTES`, default 10 MB), keeping the last
`LOG_BACKUP_DAYS` files (default 14). The settings: `LOG_LEVEL`, `LOG_DIR`,
`LOG_MAX_BYTES`, `LOG_BACKUP_DAYS` in `.env`.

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
expense as text. Before that it retries at most once with the more accurate
fallback model — never a retry loop, so the extra cost is bounded.

## Deployment on a server (Docker + Dozzle)

The repo ships everything for a one-command deployment: `Dockerfile` (the
bot image) and `docker-compose.yml` (the bot + [Dozzle](https://dozzle.dev/),
a lightweight web UI for container logs).

1. Install Docker with the compose plugin on the server.
2. Get the project there (`git clone` or scp): `src/`, `pyproject.toml`,
   `uv.lock`, `Dockerfile`, `docker-compose.yml`.
3. Put `.env` (from `.env.example`) and `credentials.json` next to
   `docker-compose.yml`.
4. Create the logs folder yourself so it belongs to your user, not root:
   `mkdir -p logs`.
5. Build and start: `docker compose up -d --build`.
6. Open `http://<server>:8080` once and complete Dozzle's first-run
   wizard: create your account (user + password). It is stored in the
   `dozzle_data` volume and survives restarts and updates — current
   Dozzle versions have no env-var auth, only this wizard.

**Dozzle** is then at `http://<server>:8080` (login from step 6): live log
stream of the bot
(stdout and stderr, errors highlighted), search, and the history of past
lines. It reads them from the Docker log buffer — capped at 10 MB × 3 files
per container (`logging:` in `docker-compose.yml`), so it shows recent
history, while `./logs/bot.log` on the host keeps the full one.

**Log files on the host**: the compose file mounts `./logs` into the
container as `/app/logs` — the rotating file survives rebuilds and restarts.

**Updating**: push to `main` — CI/CD deploys automatically (see the
"CI/CD" section below). Manually: `git pull && docker compose up -d --build`.

**Plain Docker logs**: `docker compose logs -f bot` (the same stream Dozzle
shows).

### CI/CD: deploy by pushing to main

`.github/workflows/ci-cd.yml` turns every push to `main` into a checked
release:

1. **ci job** (on a GitHub virtual machine): `uv sync --frozen` → `ruff` →
   `scripts/selfcheck.py` (offline by design: no keys, no `.env`, no
   network). A red check stops the pipeline — the server is not touched.
2. **deploy job** (on the server itself): `git pull --ff-only` →
   `docker compose up -d --build`, then the job waits for `Bot started` in
   the bot logs and goes red if the bot did not come up.

The deploy job runs on a **self-hosted runner** — a small agent service
living on the same VPS. It polls GitHub over an outgoing connection (no
open ports, no secrets in GitHub) and executes the deploy job right on the
server.

One-time setup (after the manual deployment above works):

1. In GitHub: *Settings → Actions → Runners → New self-hosted runner*,
   Linux x64. The dialog gives exact copy-paste commands (download,
   `config.sh --url … --token …`) — run them on the server in
   `~/actions-runner`.
2. Install the runner as a boot service: `sudo ./svc.sh install && sudo
   ./svc.sh start` (also in `~/actions-runner`).
3. Let the runner's user use Docker: `sudo usermod -aG docker $USER`, then
   restart the runner service so it picks up the group.
4. Push something to `main` and watch the **Actions** tab: `ci` runs on
   GitHub, then `deploy` runs on the server.

Notes:

- The deployment clone is expected at `~/receipt-analizer` — the path is
  written in the workflow file, edit it there if you clone elsewhere.
- Until the runner is installed, the `deploy` job sits in "Queued".
- Manual deploy without pushing: the Actions tab → *Run workflow*.
- A private repo needs the server's `git pull` to authenticate — an SSH
  deploy key or a token in the remote URL.
- Security: the runner executes workflow code on the server. For a public
  repo keep GitHub's default protection (fork PRs require approval before
  any workflow runs), or make the repo private.

## Changing the model or the provider

- The model: `OPENAI_MODEL` in `.env` (default `gpt-6-luna`); the fallback
  vision model: `OPENAI_FALLBACK_MODEL` in `.env` (default `gpt-6.1-terra`).
- The provider: `LLM_PROVIDER=openai` or `deepseek` in `.env`. The single
  place where the choice is made is the `create_chat_model()` factory in
  `src/llm.py`; the rest of the code (prompts, schemas, chains, the agent)
  does not care about the provider.
- DeepSeek: `DEEPSEEK_MODEL` (default `deepseek-flash`),
  `DEEPSEEK_FALLBACK_MODEL`, `DEEPSEEK_API_KEY`, and optional
  `DEEPSEEK_BASE_URL` (a proxy/relay). Both providers use the same
  `langchain-openai` client — the DeepSeek API is OpenAI-compatible.
- `OPENAI_BASE_URL` can point the openai provider at any other
  OpenAI-compatible endpoint (OpenRouter, vLLM, Ollama, ...).
- `anthropic` and `gemini` are kept for the future: their packages are
  intentionally not in the dependencies. If you select one, the bot explains
  what to install (the branch template is in the comments of `src/llm.py`).

Whichever provider is active, every LLM call is logged with the model name
and the result summary (see `logs/bot.log`): receipt extraction attempts
(primary/fallback), agent answers, the monthly digest.

### Model choice: luna vs terra

Experiment results on real receipts (Armenian text):

- **gpt-6-luna** is the cheapest, but it often cannot read item names
  (returns "item name unclear" or misreads them), and its line amounts do
  not always sum to the printed total.
- **gpt-6.1-terra** recognizes items and amounts accurately — on a test
  receipt its line items summed exactly to the printed total — but is
  substantially more expensive per receipt.
- The bot therefore runs **two-tier**: `OPENAI_MODEL` (luna) first; if the
  result is weak — the receipt was declared unreadable, the item list is
  empty, some item names are "unclear", or the merchant is missing — exactly
  one retry with `OPENAI_FALLBACK_MODEL` (terra). A clean luna pass costs
  luna only; a weak pass costs luna + terra.
- `temperature=0` is intentionally commented out in `src/llm.py`: the gpt-6
  models **reject the `temperature` parameter**. Extraction is therefore
  nondeterministic — the same photo can yield slightly different item names
  between runs.

### DeepSeek: one model for everything

With `LLM_PROVIDER=deepseek` the whole bot runs on **deepseek-flash**
(DeepSeek-V4.1): their API is OpenAI-compatible, and flash reads images
directly in chat completions — receipt photos, the ReAct agent, and the
monthly digest all work through the same `ChatOpenAI` client pointed at
`https://api.deepseek.com`.

- **Pricing** (per 1M tokens, see api-docs.deepseek.com for current): input
  $0.15 off-peak / $0.30 peak, output $0.60–$1.20 — several times cheaper
  than the OpenAI vision models per receipt.
- **Structured extraction runs through tool calling**, not the JSON
  response format: DeepSeek accepts OpenAI's `json_schema` parameter but
  does not enforce it — the model occasionally wraps the JSON in ```json
  fences, which crashes the strict parser. With tool calling the JSON
  arrives as tool-call arguments and parses cleanly (same route the ReAct
  agent already uses). `structured_output_method()` in `src/llm.py` picks
  the mode: native `json_schema` for the real OpenAI endpoint, tool
  calling for DeepSeek and any `OPENAI_BASE_URL` relay.
- **The fallback tier**: `deepseek-v4-pro` (the other current model) has no
  vision, so `DEEPSEEK_FALLBACK_MODEL` defaults to flash itself — the weak
  extraction retry re-asks the same model. At flash prices that retry is
  negligible; set the variable to another vision-capable model if one
  appears.
- Thinking mode is on by default in flash and is left as is — it usually
  helps extraction accuracy; the docs describe how to switch it if needed.
- The separate DeepSeek **OCR API** (`/v1/tools/ocr`, file parsing) is not
  used: it returns plain text without categories/structure, while the chat
  model returns the full `ReceiptExtraction` schema in one call.

## How the budget is saved

- gpt-6-luna runs first on every receipt; the substantially more expensive
  gpt-6.1-terra retries at most once, only when the first pass is weak
  (see "Model choice");
- photos are compressed to 1024px / JPEG-80 before upload → several times
  fewer input tokens;
- at most 1 retry per chain, and only on a temporary API error
  (`.with_retry(stop_after_attempt=2)`); a hopeless photo is never "pushed"
  with repeated retries — the model escalation happens at most once;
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
| In Docker the bot can't write `/app/logs` | the host `./logs` folder is owned by another uid: `sudo chown 1000:1000 logs` (the container runs as uid 1000) |
| Dozzle shows a compose snippet and waits | that's the first-run wizard: `/data` is not on a volume — the current `docker-compose.yml` already mounts `dozzle_data:/data`, so update the checkout and `docker compose up -d`, then complete the wizard in the browser |
| The Dozzle login is gone after an update | the `dozzle_data` volume must stay in `docker-compose.yml` — the account lives in `/data/users.yml` |
| CI/CD: the deploy job is stuck on "Queued" | the runner on the server is offline: `systemctl status actions.runner.*`, then `sudo ./svc.sh start` (or set the runner up — see README) |
| CI/CD: deploy is red — "did not report 'Bot started'" | the last 40 bot log lines are in the job log itself (and in Dozzle); usually `.env`, `credentials.json` or the network on the server |
| `git pull` on the server rejects local changes | something edited the clone: `git status` in `~/receipt-analizer`, stash or discard, then rerun the job |
