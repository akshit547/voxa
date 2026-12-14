# Voxa: Hinglish voice enquiry agent for Delta Trophies

## What it is

A voice agent that takes trophy and award enquiries in Hindi, English or Hinglish, collects the order details, confirms them, and saves the lead for the team to follow up on WhatsApp.

A call goes like this:

1. The caller taps **Start call** and talks.
2. The agent asks for name, phone number, product, quantity, event/deadline, engraving text and budget, one question at a time, in the caller's language.
3. It reads the phone number back digit by digit, then reads back a summary.
4. When the caller says yes, the lead is saved and a WhatsApp link with the summary is shown.

The agent does not quote prices, discounts or delivery dates. It says the team will confirm them.

The business name, greeting, fields and questions are in one file: `config/business.json`.

## Who it's for

Delta Trophies, and customers who prefer to speak rather than fill a form.

> **[YOUR WORDS: who exactly (owners, sales staff), what problem they have today (missed calls, incomplete enquiries), and why voice in Hindi/Hinglish fits them.]**

## How it works

```
Browser mic -> end-of-speech detection -> speech-to-text (Gemini)
            -> LLM fills the enquiry fields with tools (Gemini, one streaming call per turn)
            -> reply streamed back sentence by sentence -> browser text-to-speech
```

- **Server: `enquiry.py`.**
  - The LLM understands the caller and records details through tools.
  - Code handles everything that must be exact:
    - phone validation and the digit-by-digit read-back (`phone.py`)
    - the summary
    - re-asking unclear answers (twice, then it asks only for a callback number)
    - saving only after the summary was read back and the caller clearly said yes
    - removing money amounts the caller never said (`guards.py`)
- **Leads** are saved to SQLite (`storage.py`, default `data/voxa.db`), with a `wa.me` link and an optional webhook. If a call ends early but a phone number was given, a **partial** lead is saved.
- **`/admin`** (password protected, `admin.py`) shows every call: transcript, per-turn latency, outcome, feedback, and a "mark as failed + note" button. It also has CSV exports of leads and failed calls.
- **Stack:** Python 3.10+, FastAPI, Google Gemini API (`google-genai`), SQLite, plain HTML/CSS/JavaScript with the browser's MediaRecorder, Web Audio and SpeechSynthesis.

| File | Purpose |
|---|---|
| `main.py` | App entry point, `/health`, experimental modes (Assistant, Translate, Meeting) |
| `enquiry.py` | The enquiry agent: turns, rules, tools, saving leads |
| `ai.py` | Gemini calls: speech-to-text, streaming LLM, embeddings |
| `phone.py` | Spoken phone numbers to digits, and read-back |
| `storage.py` | SQLite tables and queries |
| `admin.py` | `/admin` pages and CSV exports |
| `guards.py` | Rate limits, upload limit, invented-price check |
| `static/index.html`, `static/enquiry.js` | The page and the browser side of a call |
| `config/business.json` | Business details, fields and questions |
| `tests/`, `scripts/run_conversations.py` | Unit tests, and scripted conversations against a running server |
| `FLOW.md` | Step-by-step request flow for every mode |

## Run locally

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

```bash
cp .env.example .env             # then set GEMINI_API_KEY and ADMIN_PASSWORD
```

```bash
uvicorn main:app --reload
```

Open http://localhost:8000 and http://localhost:8000/admin (user `admin`). The microphone works only on `localhost` or HTTPS.

Tests (no API key needed):

```bash
python -m unittest discover tests
```

Scripted conversations against a running server (uses the real model):

```bash
pip install -r requirements-dev.txt
```

```bash
python scripts/run_conversations.py --url http://localhost:8000
```

**Deploy (Render):**
- Web Service; build command `pip install -r requirements.txt`; start command `uvicorn main:app --host 0.0.0.0 --port $PORT`.
- Set `GEMINI_API_KEY` and `ADMIN_PASSWORD` in Environment.
- On the free plan the SQLite file is wiped on every deploy. Use a persistent disk and `DB_PATH` to keep data.

### Environment variables

All are in `.env.example`. `.env` is git-ignored, and keys are only used on the server.

| Name | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | required | Gemini API key |
| `ADMIN_PASSWORD` | empty = /admin off | Password for `/admin` |
| `ADMIN_USER` | `admin` | Username for `/admin` |
| `LEAD_WEBHOOK_URL` | empty = off | POST each saved lead as JSON to this URL |
| `DB_PATH` | `data/voxa.db` | SQLite file |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Model for speech-to-text and the experimental modes |
| `ENQUIRY_MODEL` | same as `GEMINI_MODEL` | Model for the enquiry agent |
| `ENQUIRY_HISTORY_TURNS` | `6` | Caller turns of history sent to the LLM |
| `CALL_MAX_TURNS`, `CALL_MAX_MINUTES` | `30`, `10` | Limits per call |
| `RATE_LIMIT_PER_MIN` | `60` | Requests per IP per minute on routes that use Gemini |
| `CALLS_PER_IP_PER_DAY` | `30` | New calls per IP per day |
| `EMBED_MODEL` | `gemini-embedding-001` | Embeddings (Meeting mode) |
| `TIMEZONE` | `Asia/Kolkata` | Times shown in /admin |
| `BUSINESS_CONFIG` | `config/business.json` | Business config file |

## Performance

Before: **[X]** s to first audio. After: **[Y]** s.

> **[YOUR MEASUREMENT: make a few real voice calls on a phone, then read "End of speech → answer audio (browser)" in /admin.]**

**What was measured during development** (live Render deploy, Gemini free tier, 14 Dec 2026, text path without speech-to-text; raw data in `measurements/`):

| | Before | After |
|---|---|---|
| Time to first sentence of the reply, median | 2150 ms (18 turns) | 648 ms (57 turns) |
| Time to first sentence, 90th percentile | 7939 ms | 6631 ms |
| Turns that failed with a Gemini error | 3 of 18 | 0 of 57 |

**What changed:**
1. One Gemini call per turn instead of two. Read-backs and the next question are spoken by the server from the config.
2. Streaming: each sentence is spoken as soon as it arrives.
3. End-of-speech wait cut from 1300 ms to 800 ms (1400 ms while a phone number is expected).
4. A short "ji, ek second…" plays if no answer has arrived 1.5 s after the caller stops.
5. A plain "yes" after a read-back is handled in code without an LLM call.
6. Shorter prompt, last 6 turns of history only, database writes moved off the reply path.

**Still slow:** Gemini's own response time on the free tier varied widely (single turns up to about 12 s), so the slowest turns did not improve much.

## Known limitations

- **Response time** depends mostly on the Gemini free tier, which also has rate limits.
- **Data and state:** on Render's free plan the database is wiped on every deploy or restart. Live call state and rate limits are in memory, so run a single instance.
- **Cold start:** the free server sleeps after about 15 idle minutes, and the first visit can take up to a minute.
- **Voice quality:** text-to-speech is the browser's built-in voice, so it depends on the device. Hindi voices may be missing.
- **End-of-speech detection** is based on loudness. In noisy places, tap "Tap when done". Voice interruption is desktop-only and off by default; tapping to interrupt always works.
- **Phone numbers:** only 10-digit Indian mobiles are accepted. Hindi two-digit number words (e.g. "अट्ठानवे") are not understood.
- **Confirmation and price checks:**
  - "Yes" detection uses a word list.
  - The price check only catches amounts written as digits next to a currency word or a percent sign.
- **Partial leads** contain a phone number that was read back but not finally confirmed.
- **Privacy:** caller transcripts, including names and phone numbers, are printed to the server log as well as stored in the database.
- **/admin** uses basic auth without CSRF protection. Use a long password over HTTPS.
- **Not a phone line:** this is a web page; there is no telephone number.

## Tester feedback

> **[YOUR WORDS: who tested it, what they said. Use the feedback stored in /admin; do not paraphrase into quotes nobody said.]**

## Failure log

| Date | What broke | Evidence | Fix |
|---|---|---|---|
| | | | |

> **[YOUR WORDS: fill from calls marked as failed in /admin (download `failed.csv`).]**

## Next steps

> **[YOUR WORDS]**

## Built with

- **[Claude Code](https://claude.com/claude-code)** (Anthropic's AI coding assistant) wrote most of this code and documentation, working from my instructions. Commits made with it carry a `Co-Authored-By: Claude` line.
- **Google Gemini API** (`gemini-3.5-flash-lite`, `gemini-embedding-001`) for speech-to-text, the agent and embeddings.
- **FastAPI**, **Uvicorn**, **SQLite**, **NumPy**, **python-dotenv**.
- Browser APIs: **MediaRecorder**, **Web Audio**, **SpeechSynthesis**.
- **Render** for hosting.
- **ruff** for formatting and linting.
- During development only (not in this repo): **Playwright** with headless Chromium for browser tests, and **espeak-ng** to generate test speech for latency measurements.
