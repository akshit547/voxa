# Voxa

A voice assistant web demo that mirrors a smart-glasses assistant:

- **Assistant**: hold-to-talk → Whisper → Claude (with tools) → spoken reply
- **Translate**: speak Hindi/Punjabi, get English subtitles every ~5 seconds
- **Meeting**: record a meeting, then ask questions about it (RAG over the transcript)

Tools available to the assistant: `get_time`, `set_reminder` (shown in the Reminders panel, alerts when due), and `send_message` (**simulated** WhatsApp/Slack, nothing is really sent).

Stack: FastAPI (`main.py`), one static page (`static/index.html`), OpenAI Whisper + `text-embedding-3-small`, Anthropic Claude, browser SpeechSynthesis. All state is in memory and is lost on restart.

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

### Environment variables

| Name | Required | Default |
|---|---|---|
| `OPENAI_API_KEY` | yes | |
| `ANTHROPIC_API_KEY` | yes | |
| `ANTHROPIC_MODEL` | no | `claude-sonnet-5-5` |
| `TIMEZONE` | no | `Asia/Kolkata` (used by `get_time`) |

## Deploy on Render

1. Push this repo to GitHub.
2. In Render: **New → Web Service**, connect the repo.
3. Runtime: **Python**.
4. Build command: `pip install -r requirements.txt`
5. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT` (same as the `Procfile`).
6. Under **Environment**, add `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` (and optionally `ANTHROPIC_MODEL`, `TIMEZONE`).
7. Deploy. Render serves over HTTPS, so the mic works.

Notes: run a single instance (state is in memory per process), and on the free plan the service sleeps when idle, which wipes reminders, history and meetings.

## Browser notes

- Chrome/Edge record `audio/webm`; Safari records `audio/mp4`. Both work with Whisper.
- Hindi (`hi-IN`) / Punjabi (`pa-IN`) voices depend on your OS/browser. If none is installed, the default voice is used.
