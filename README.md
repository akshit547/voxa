# Voxa: voice enquiry agent for Delta Trophies

## What it is

A mobile-friendly web page where a customer taps **Start call** and talks to an AI voice agent in **Hindi, English or Hinglish**. The agent:

1. Collects **name, phone number, product, quantity, event/deadline, engraving text and budget**, one question at a time, replying in the caller's language.
2. Reads the phone number back **digit by digit**, then reads back a summary and asks for confirmation.
3. On a clear "yes", **saves the lead** to SQLite and gives a real **WhatsApp (`wa.me`) link** with the summary prefilled. It can also POST the lead to a webhook.
4. **Never quotes prices, discounts or delivery dates.** Those are "confirmed by the team". Code removes any money amount the caller didn't say.
5. Falls back gracefully:
   - unclear speech → 2 re-asks, then it asks only for a callback number
   - silence → "are you still there?", then it ends the call
   - mic blocked → the caller can type
   - a dropped call that already has a phone number → a **partial lead** is saved

Every call is logged (transcript, per-stage latency, errors, outcome, feedback) and reviewable on a password-protected **/admin** page. There, failed calls can be marked with a note, and leads and failed calls can be exported as CSV.

Business name, greeting, fields, questions (English and Hindi), starter hints and privacy note all live in **one file: [`config/business.json`](config/business.json)**.

The earlier demo modes (Assistant, Translate, Meeting Q&A) are still there under **More (experimental)**. [FLOW.md](FLOW.md) walks through every function a call passes through.

## Who it's for

- **Small manufacturers and shops** (here: Delta Trophies) that miss enquiries when nobody picks up, and want each one captured as a structured lead instead of a voicemail.
- **Their sales team**, who get a clean lead (phone verified digit by digit) and a one-tap WhatsApp follow-up.
- **Whoever runs the agent**, who uses `/admin`, the latency numbers and the failure log below to find and fix what breaks in real conversations.

## Architecture

```
 Phone / desktop browser                                   FastAPI server (Render)
 ───────────────────────                                   ──────────────────────
 static/index.html + static/enquiry.js
   mic ─► end-of-speech detection (loudness, 800 ms) ─► WAV ─► POST /enquiry/turn
                                                               │ enquiry.py: caller_turn()
                                                               │   1. ai.transcribe_audio()   Gemini speech-to-text
                                                               │   2. rules: silence / unclear / caps (no LLM)
                                                               │   3. llm_reply(): ONE streaming Gemini call with tools
                                                               │        record_field · mark_unclear · read_back_summary
                                                               │        save_lead · end_call
                                                               │      server-spoken lines from config: phone read-back,
                                                               │      summary, next question (no second LLM call)
   speechSynthesis ◄── sentence ◄── sentence ◄── NDJSON stream ┘   4. storage.py (background thread): turns, latency
   (each sentence spoken as it arrives;                              leads ─► wa.me links + optional webhook
    "ji, ek second…" if nothing after 1.5 s)
                                                               admin.py  /admin  (HTTP Basic auth, CSV export)
                                                               guards.py rate limits, daily call cap, upload cap, price check
                                                               phone.py  spoken numbers ─► digits, digit-by-digit read-back
```

| File | What it does |
|---|---|
| `config/business.json` | The business: name, greeting, fields with questions in English/Hindi, hints, privacy note, acknowledgements |
| `enquiry.py` | The agent: turn handling, rules, tools, server-spoken lines, partial leads, WhatsApp links, webhook, timing |
| `ai.py` | Gemini wrappers: speech-to-text, streaming LLM call, retry on "503 high demand" |
| `phone.py` | Hindi/English spoken numbers → digits; validation; read-back |
| `storage.py` | SQLite (calls, turns, leads, latency), written by a background thread |
| `admin.py` | `/admin` dashboard, call pages, mark-as-failed, CSV exports |
| `guards.py` | Rate limits, daily call cap, upload size, invented-price check |
| `main.py` | App wiring, `/health`, and the experimental modes |
| `static/enquiry.js` | Browser call loop: listening, streaming playback, interruptions, timings, feedback |
| `tests/` | Unit tests (`test_*.py`) and scripted conversations (`conversations.json`) |
| `scripts/run_conversations.py` | Runs the scripted conversations against a server and times every turn |

**Who decides what:**
- **The LLM** understands the caller, extracts details through tools, and words ordinary questions.
- **Code** owns everything that must be exact or safe:
  - phone validation and the digit-by-digit read-back
  - the summary
  - re-ask limits and the callback fallback
  - "save only after the summary was read back **and** the caller's next message is a clear yes (`haan`, `हाँ`, `yes`, `sahi`…) without `no`/`nahi`/`galat`/`wait`"
  - removing invented prices
  - caps on turns, time and output tokens

## Setup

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

> **The microphone only works on `localhost` or HTTPS.** A LAN address like `http://192.168.x.x:8000` blocks it. Phones need the HTTPS deploy.

**Tests** (no API key or network needed; the AI is replaced by a script):

```bash
python -m unittest discover tests
```

**Scripted conversations against the real model** (needs `pip install -r requirements-dev.txt`). Six conversations: clean Hindi, Hinglish, English, a noisy phone number, a caller who changes their mind, and an off-topic caller. Each checks that the lead is saved with the right phone and quantity, that no prices are invented, that there are no delivery promises, and at most one question per reply.

```bash
python scripts/run_conversations.py --url https://your-app.onrender.com
```

### Deploy on Render

1. **New → Web Service**, connect this repo, runtime **Python**. **Choose Singapore as the region** (closest to India). The region can't be changed later; moving means creating a new service.
2. Build command: `pip install -r requirements.txt`
3. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
4. In **Environment**, add `GEMINI_API_KEY` and `ADMIN_PASSWORD`.
5. **Keep the data:** the free plan's disk is wiped on every deploy or restart. Add a **Persistent Disk** (paid) at `/var/data` and set `DB_PATH=/var/data/voxa.db`.

## Environment variables

Copy [`.env.example`](.env.example) to `.env`. `.env` is git-ignored, and keys are only read on the server: the browser never receives them.

| Name | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | (required) | Gemini key |
| `ADMIN_PASSWORD` | (admin off) | Password for `/admin` |
| `ADMIN_USER` | `admin` | Username for `/admin` |
| `LEAD_WEBHOOK_URL` | (off) | Each saved lead is POSTed here as JSON (with a `text` field for Slack/Google Chat). Point it at Zapier, Make or Google Apps Script to send email. |
| `DB_PATH` | `data/voxa.db` | SQLite file |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Model for speech-to-text and the experimental modes |
| `ENQUIRY_MODEL` | same as `GEMINI_MODEL` | Model for the enquiry agent (can be a faster one) |
| `GEMINI_THINKING` | (off) | `minimal`/`low`… for models that "think" before answering (see the latency section) |
| `ENQUIRY_HISTORY_TURNS` | `6` | Caller turns of history sent to the LLM |
| `CALL_MAX_TURNS` / `CALL_MAX_MINUTES` | `30` / `10` | Caps per call (cost control) |
| `RATE_LIMIT_PER_MIN` | `60` | Requests per IP per minute on routes that use Gemini |
| `CALLS_PER_IP_PER_DAY` | `30` | New calls per IP per day |
| `EMBED_MODEL` | `gemini-embedding-001` | Embeddings (Meeting mode) |
| `TIMEZONE` | `Asia/Kolkata` | Times in /admin |
| `BUSINESS_CONFIG` | `config/business.json` | Business config file |

## Latency: how it was measured and improved

**How it's measured:** every enquiry turn records each stage.
- **Server** (`[latency]` log lines on Render, and the `latency` table): speech-to-text, LLM first token, LLM complete, thinking tokens, server total.
- **Browser** (sent back to the server), all from the moment the end of speech is detected: request sent, first sentence received, "ji, ek second…" played, answer audio started.

`/admin` shows medians and 90th percentiles, and every call page shows its turns. `scripts/run_conversations.py` measures the text path from outside. All numbers below are from the **live Render deployment on the Gemini free tier (`gemini-3.5-flash-lite`), 14 Dec 2026**, measured from a US-based machine (~70 ms network to Render). Raw data is in `measurements/before_2026-12-14.json` and `measurements/after_2026-12-14.json`.

**Before** (what the measurement found):
- The **end-of-speech wait** was 1300 ms of guaranteed dead time.
- **Every turn where the agent used a tool took two sequential Gemini calls**: one to call the tool, then one to phrase the answer. Those turns took **6.2–8.5 s** of LLM time, against 1.0–2.2 s for plain turns.
- Nothing was streamed: the browser waited for the whole reply.
- **3 of 18 turns failed** on Gemini's free tier (one `503 high demand`, two `429 quota`). Part of the cause was the double calls.

**Changes, each tied to a measurement:**
1. **One Gemini call per turn.** The server speaks the phone read-back, the summary and the next question itself from the config. This removed the 6–8 s turns, halved Gemini usage, and made read-backs exact.
2. **Streaming.** The reply goes out sentence by sentence, and the browser speaks the first sentence while the rest arrives.
3. **End-of-speech wait** cut from 1300 to **800 ms**, and 1400 ms while a phone number is expected, because people pause between digit groups.
4. **"जी, एक सेकंड…" / "One moment…"** plays if nothing has arrived 1.5 s after the caller stops.
5. Shorter system prompt, only the last 6 turns of history, at most 1024 output tokens.
6. Database writes moved to a background thread. One quick retry on Gemini `503`.
7. Thinking tokens are recorded: the model reported **none**, so "minimal thinking" (a tempting guess) was ruled out by data and left off.
8. A short clear "yes" right after a read-back (phone or summary) is **handled in code with no Gemini call**: the next question, or saving the lead. This came from the test runs, where the model kept skipping the product question after the phone read-back. It fixes the order and removes a Gemini round trip from two turns of every call.

**Text path** (no speech-to-text): time to the first sentence of the reply, measured by the script:

| | Before (18 turns) | After (final version, 57 turns, 6 conversations) |
|---|---|---|
| Median | 2150 ms | **648 ms** |
| 90th percentile | 7939 ms | 6631 ms |
| Worst turn | 8491 ms | 12484 ms |
| Gemini errors (503/429) | 3 | **0** |
| Scripted conversations passing | 0 / 2 | **6 / 6** |

In the final version, 12 of the 57 turns were confirmations answered by code (median **79 ms**). The 45 turns that needed Gemini had a median of 866 ms but a 90th percentile of 7.7 s. An earlier run of nearly the same code had a 90th percentile of 4.3 s. That spread is Gemini free-tier variance, which is why the slowest turns didn't improve the way the median did.

**Voice path after the changes**, 8 turns with synthesized speech through `/enquiry/turn`:

| Stage | Range |
|---|---|
| Speech-to-text | 0.8 – 8.8 s |
| LLM first token | 0.5 – 6.9 s |
| First sentence received | 2.6 – 11.8 s |
| Voxa's own processing | ~10–60 ms |

**Where that leaves the ~2 s target:**
- The caller hears **something** (the acknowledgement) about **2.3 s** after they stop talking: 0.8 s wait + 1.5 s.
- The **answer itself** usually takes **3–5 s** and sometimes much longer, because **Gemini free-tier response time, not this code, is now the bottleneck**, and it varies up to 10×.
- The next steps that would actually move it:
  1. Send the audio straight to the agent model, so one Gemini call does both speech-to-text and the reply (removes a whole round trip).
  2. A paid Gemini tier, for steadier response times.
  3. A dedicated streaming speech-to-text service.

  Moving Render to Singapore helps Indian callers' network time, but that's tens of milliseconds, not seconds.

## Known limitations

- **Latency** depends mostly on Gemini's free tier (see above). Free-tier rate limits (429) can still happen under load. The caller then hears an apology, and the call ends after 3 failures in a row.
- **Data is lost on Render's free plan** at every deploy or restart (see Deploy). Live call state and the rate limiters are in memory, so run one instance.
- **Cold start:** the free server sleeps after ~15 idle minutes, and the first visit can take up to a minute. The "waking up" banner and retry only help when the page is already open, because the page is served by the same server.
- **Voice output** is the browser's built-in text-to-speech. Quality and Hindi voice availability depend on the device. Hinglish replies are sometimes written in Roman script, which the Hindi voice reads less well.
- **End-of-speech detection is loudness-based.** In noisy places it may not notice the caller stopped; "Tap when done" always works. Voice interruption is unreliable with speakers, so it's desktop-only and off by default. Tapping to interrupt always works.
- **Phone numbers:** only 10-digit Indian mobiles. Hindi two-digit words like "अट्ठानवे" aren't parsed; the caller is asked to repeat digit by digit.
- **"Yes" detection** is a word list. Unusual confirmations get asked again.
- **The price check** covers digits next to ₹/Rs/rupees/रुपये/% only. Amounts said entirely in words ("paanch sau rupaye") rely on the prompt.
- **Language detection for server-spoken lines** is a simple word count. Mixed sentences can occasionally get the wrong language.
- **Partial leads** contain an unconfirmed phone number (read back but not finally confirmed). They are labelled `partial`.
- **/admin** uses HTTP Basic auth without CSRF tokens. Use a long password, over HTTPS only.
- **It's a web page, not a phone line.** Telephony (a real number) is not included.
- **The experimental modes** (Assistant, Translate, Meeting) keep their state in memory and are not logged.

## Failure log

Real conversations that went wrong, found via `/admin`: mark the call as failed, download `failed.csv`, and summarise it here.

| date | what broke | evidence | fix |
|---|---|---|---|
| | | | |
