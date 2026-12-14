# Voxa: voice enquiry agent for Delta Trophies

## What it is

A browser-based voice agent that answers enquiries for a trophy manufacturer. A customer presses **Start call** and talks naturally in Hindi, English or Hinglish. The agent:

1. Collects **name, phone number, product type, quantity, event/deadline, engraving text and budget**, one question at a time, in the caller's language.
2. Reads the phone number back **digit by digit**, then reads back a summary and asks for confirmation.
3. On "yes", **saves the lead** to SQLite, gives a real **WhatsApp (`wa.me`) link** with the summary prefilled, and optionally **POSTs it to a webhook**.
4. Never quotes prices, discounts, delivery dates or policies. Those are "confirmed by the team".

Every call is logged (full transcript, per-turn latency, errors, outcome, feedback) and reviewable on a password-protected **/admin** page, where failed calls can be marked with a note.

The business name, greeting, agent name and the fields to collect all live in one file: [`config/business.json`](config/business.json).

The app also keeps its earlier demo modes (Assistant with reminders and simulated messages, Translate, Meeting Q&A), described in [FLOW.md](FLOW.md).

## Who it's for

- **Small manufacturers and shops** (here: Delta Trophies) that miss enquiries when nobody can pick up, and want each one captured as a structured lead instead of a voicemail.
- **Their sales team**, who get a clean lead (phone verified digit by digit) plus a WhatsApp link to follow up.
- **Whoever runs the agent**, who uses `/admin` and the failure log below to see where real conversations break and fix them.

## Architecture

```
Browser (static/index.html + static/enquiry.js)
  mic ─► voice activity detection ─► WAV ─┐            ┌─► speechSynthesis (hi-IN / en-IN voice)
                                          ▼            │
FastAPI (main.py)            POST /enquiry/turn ──► reply JSON
  enquiry.py   conversation rules + tools ──► ai.py (Gemini: speech-to-text, LLM tool loop)
  phone.py     spoken number ─► digits, digit-by-digit read-back (plain code, unit-tested)
  storage.py   SQLite: calls, turns, leads
  admin.py     /admin (HTTP Basic auth)
  guards.py    per-IP rate limit, upload size limit
```

| File | What it does |
|---|---|
| `config/business.json` | Business name, greeting, "team will confirm" line, WhatsApp number, fields to collect |
| `enquiry.py` | The agent: turn handling, re-ask/fallback rules, tools (`record_field`, `mark_unclear`, `read_back_summary`, `save_lead`, `end_call`), WhatsApp links, webhook |
| `phone.py` | Hindi/English spoken numbers → digits; validation; read-back |
| `ai.py` | Gemini wrappers and the generic tool loop (shared with Assistant mode) |
| `storage.py` | SQLite tables and queries |
| `admin.py` | `/admin` dashboard, call transcripts, mark-as-failed |
| `guards.py` | Rate limiting and upload limits |
| `main.py` | App wiring, `/health`, and the older demo modes |
| `static/enquiry.js` | The call loop in the browser: listening, interruptions, UI states, feedback |

**Who decides what:** the LLM handles the conversation (wording, language, order). The rules that must never break are enforced in code:
- Phone numbers are validated by `phone.py`, not trusted from the model.
- Unclear answers are re-asked at most **2 times**, then the agent asks only for a callback number. If that is still unclear after 2 more tries, the call ends politely.
- The first silence gets "Are you still there?". The second silence ends the call.
- `save_lead` refuses unless the summary was read back in an **earlier** turn **and** the caller's latest message is a clear yes (`haan`, `हाँ`, `yes`, `sahi`…) with no "no / nahi / galat / change".
- If Gemini fails, the caller hears a fixed apology (no AI needed). After 3 failures in a row, the call ends.

**Robustness features:**
- **Speech detection:** the agent detects when the caller stops talking (1.3 s of quiet). After 9 s of silence it asks once, then ends.
- **UI states:** clear **Listening / Thinking / Speaking / Error** states.
- **Interruptions:** tap to interrupt, or optionally interrupt by voice. The agent is told it was cut off.
- **Language switching:** follows the caller's switches mid-call. Each reply's voice matches its script.
- **Mic and browser problems:** a specific fix-it message for a blocked, missing or busy mic, or an unsupported browser. Typing still works when the mic doesn't.
- **Cold starts:** a "waking up server" banner for Render free-plan cold starts.

## Setup (local)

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

Open http://localhost:8000 (the app) and http://localhost:8000/admin (username `admin`, your `ADMIN_PASSWORD`).

> **The microphone only works on `localhost` or HTTPS.** Opening the app via a LAN IP (e.g. `http://192.168.x.x:8000`) blocks it.

Run the tests (no API key or network needed; the AI is replaced by a script):

```bash
python -m unittest discover tests
```

To adapt it to another business, edit `config/business.json`. Keep a field with key `phone`. Field `type` can be `phone`, `integer` or omitted (free text). Set `whatsapp_number` (with country code, e.g. `919876543210`) so the WhatsApp link opens a chat with the business.

### Deploy on Render

1. **New → Web Service**, connect this repo. Runtime **Python**.
2. Build command: `pip install -r requirements.txt`
3. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
4. In **Environment**, add `GEMINI_API_KEY` and `ADMIN_PASSWORD` (plus any optional variables below).
5. **Keep the data:** Render's free disk is wiped on every deploy or restart. To keep calls and leads, add a **Persistent Disk** (paid plans) mounted at `/var/data` and set `DB_PATH=/var/data/voxa.db`.

## Environment variables

See [`.env.example`](.env.example).

| Name | Required | Default | Purpose |
|---|---|---|---|
| `GEMINI_API_KEY` | yes | | Gemini key, used only on the server |
| `ADMIN_PASSWORD` | for /admin | (admin off) | Password for `/admin` |
| `ADMIN_USER` | no | `admin` | Username for `/admin` |
| `LEAD_WEBHOOK_URL` | no | (off) | Each confirmed lead is POSTed here as JSON (has a `text` field for Slack/Google Chat). Point it at Zapier, Make or Google Apps Script to send email. |
| `DB_PATH` | no | `data/voxa.db` | SQLite file location |
| `GEMINI_MODEL` | no | `gemini-3.5-flash-lite` | Model for speech-to-text and the agent |
| `EMBED_MODEL` | no | `gemini-embedding-001` | Embeddings (Meeting mode) |
| `RATE_LIMIT_PER_MIN` | no | `60` | Requests per IP per minute on AI routes |
| `TIMEZONE` | no | `Asia/Kolkata` | Times in /admin and Assistant mode |
| `BUSINESS_CONFIG` | no | `config/business.json` | Business config file |

API keys are only read on the server. The browser never sees them, and `/health` only reports whether a key is set.

## Known limitations

- **Data is lost on Render's free plan:** each deploy or restart wipes SQLite. Use a persistent disk (see above) or move to Postgres for real use.
- **Cold start:** after ~15 idle minutes the free server sleeps. The first visit takes up to a minute. The banner only helps when the page is already open, because the page is served by the same sleeping server.
- **Latency:** each turn makes two Gemini calls (speech-to-text, then the agent), typically 2–4 s. There's no streaming, and the voice is the browser's built-in text-to-speech, whose quality and Hindi availability depend on the device.
- **Speech detection is loudness-based:** in a noisy room it may not notice the caller has stopped. Tapping "Tap when done" always works. Voice interruption is unreliable with laptop speakers (the agent hears itself), so it's off by default.
- **Phone numbers:** only 10-digit Indian mobiles are accepted (no landlines, no foreign numbers). English pairs like "ninety eight" work, but Hindi two-digit words like "अट्ठानवे" are not parsed. The caller is asked to repeat digit by digit.
- **"Yes" detection uses a word list.** An unusual way of confirming may just get the question asked again.
- **One server process:** live call state and the rate limiter are in memory. A restart mid-call ends the call ("call expired"), and running several instances would need shared storage.
- **Gemini free tier:** rate limits apply, Google may use free-tier data to improve its models, and model names get retired (set `GEMINI_MODEL` if that happens).
- **/admin** uses HTTP Basic auth without CSRF tokens. Use a long password, and only over HTTPS.
- **It's a web page, not a phone line.** Connecting a real number (e.g. via a telephony provider) is not included.
- The older demo modes (Assistant, Translate, Meeting) keep their state in memory and are not logged to SQLite.

## Failure log

Real conversations that went wrong, found via `/admin` (mark the call as failed, then summarise it here).

| date | what broke | evidence | fix |
|---|---|---|---|
| | | | |
