# Voxa

A voice assistant web demo that mirrors a smart-glasses assistant:

- **Assistant**: hold-to-talk → Gemini speech-to-text → Gemini (with tools) → spoken reply
- **Translate**: speak Hindi/Punjabi, get English subtitles every ~5 seconds
- **Meeting**: record a meeting, then ask questions about it (RAG over the transcript)

Tools available to the assistant: `get_time`, `set_reminder` (shown in the Reminders panel, alerts when due), and `send_message` (**simulated** WhatsApp/Slack, nothing is really sent).

Stack: FastAPI (`main.py`), one static page (`static/index.html`), Google Gemini for everything AI (speech-to-text, chat with tools, translation, `gemini-embedding-001` embeddings), browser SpeechSynthesis for voice output. All state is in memory and is lost on restart.

See [FLOW.md](FLOW.md) for a walkthrough of how each mode works in the code.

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
cp .env.example .env             # then put your real keys in .env
```

```bash
uvicorn main:app --reload
```

Open http://localhost:8000 and allow microphone access.

> **Microphone access only works on `localhost` or over HTTPS.** Opening the app via a LAN IP (e.g. `http://192.168.x.x:8000`) will block the mic.

### Getting a free API key

1. Go to https://aistudio.google.com/apikey and sign in with a Google account.
2. Click **Create API key** and copy it.
3. Put it in `.env` as `GEMINI_API_KEY=...` (locally) or in Render's Environment settings.

The free tier is rate-limited (fine for a demo) and Google may use free-tier prompts to improve its models, so don't record sensitive meetings. If a default model name stops working, set `GEMINI_MODEL` / `EMBED_MODEL` to a current one listed in AI Studio.

### Environment variables

| Name | Required | Default |
|---|---|---|
| `GEMINI_API_KEY` | yes | |
| `GEMINI_MODEL` | no | `gemini-3.5-flash-lite` |
| `EMBED_MODEL` | no | `gemini-embedding-001` |
| `TIMEZONE` | no | `Asia/Kolkata` (used by `get_time`) |

## Deploy on Render

1. Push this repo to GitHub.
2. In Render: **New → Web Service**, connect the repo.
3. Runtime: **Python**.
4. Build command: `pip install -r requirements.txt`
5. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT` (same as the `Procfile`).
6. Under **Environment**, add `GEMINI_API_KEY` (and optionally `GEMINI_MODEL`, `EMBED_MODEL`, `TIMEZONE`). You can delete the old `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` if you added them.
7. Deploy. Render serves over HTTPS, so the mic works.

Notes: run a single instance (state is in memory per process), and on the free plan the service sleeps when idle, which wipes reminders, history and meetings.

## Browser notes

- Chrome/Edge record `audio/webm`; Safari records `audio/mp4`. The page converts either to 16 kHz WAV before uploading, because Gemini always accepts WAV.
- Hindi (`hi-IN`) / Punjabi (`pa-IN`) voices depend on your OS/browser. If none is installed, the default voice is used.
