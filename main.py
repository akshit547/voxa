"""Voxa - a voice assistant web demo (FastAPI backend).

Endpoints:
  POST /transcribe      audio -> text (Whisper)
  POST /chat            text -> assistant reply (Claude + tools)
  POST /translate       Hindi/Punjabi text -> English (Claude)
  GET  /state           reminders + simulated sent messages for a session
  POST /meeting/start   reset and begin a meeting
  POST /meeting/chunk   audio chunk -> transcribe -> embed -> store
  POST /meeting/end     stop accepting chunks
  POST /meeting/ask     question -> top-3 chunks -> grounded answer
"""

import os
import time
import uuid
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
from anthropic import Anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()

ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
TIMEZONE = os.getenv("TIMEZONE", "Asia/Kolkata")
MAX_TOOL_ROUNDS = 5  # safety cap on the tool-calling loop
TOP_K = 3

app = FastAPI(title="Voxa")
app.mount("/static", StaticFiles(directory="static"), name="static")


# ---------------------------------------------------------------------------
# API clients (created lazily so the server still starts without keys)
# ---------------------------------------------------------------------------

_openai = None
_claude = None


def openai_client() -> OpenAI:
    global _openai
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(500, "OPENAI_API_KEY is not set. Add it to your .env file.")
    if _openai is None:
        _openai = OpenAI()
    return _openai


def claude_client() -> Anthropic:
    global _claude
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise HTTPException(500, "ANTHROPIC_API_KEY is not set. Add it to your .env file.")
    if _claude is None:
        _claude = Anthropic()
    return _claude


# ---------------------------------------------------------------------------
# In-memory session store. Everything is lost when the server restarts.
# ---------------------------------------------------------------------------

SESSIONS: dict[str, dict] = {}


def get_session(session_id: str) -> dict:
    """Return the session dict, creating an empty one on first use."""
    if session_id not in SESSIONS:
        SESSIONS[session_id] = {
            "history": [],    # Claude messages (user/assistant/tool turns)
            "reminders": [],  # {id, text, due_at}
            "sent": [],       # simulated messages from send_message
            "meeting": {"active": False, "chunks": [], "vectors": None},
        }
    return SESSIONS[session_id]


# ---------------------------------------------------------------------------
# Thin wrappers around external APIs (each turns failures into clear errors)
# ---------------------------------------------------------------------------

def whisper_transcribe(audio: bytes, filename: str) -> str:
    """Send raw audio bytes to Whisper and return the transcript."""
    client = openai_client()
    try:
        result = client.audio.transcriptions.create(model="whisper-1", file=(filename, audio))
        return result.text.strip()
    except Exception as e:
        raise HTTPException(502, f"Speech-to-text (Whisper) failed: {e}")


def embed(texts: list[str]) -> np.ndarray:
    """Embed texts and return a matrix of L2-normalised rows.

    Normalising up front means cosine similarity is just a dot product later.
    """
    client = openai_client()
    try:
        result = client.embeddings.create(model="text-embedding-3-small", input=texts)
    except Exception as e:
        raise HTTPException(502, f"Embedding request failed: {e}")
    vectors = np.array([d.embedding for d in result.data], dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def claude_call(**kwargs):
    """Call Claude's Messages API with the configured model."""
    client = claude_client()
    try:
        return client.messages.create(model=ANTHROPIC_MODEL, max_tokens=1024, **kwargs)
    except Exception as e:
        raise HTTPException(502, f"LLM (Anthropic) request failed: {e}")


def text_of(response) -> str:
    """Join all text blocks of a Claude response."""
    return "".join(b.text for b in response.content if b.type == "text").strip()


# ---------------------------------------------------------------------------
# Tools the assistant can call
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "name": "get_time",
        "description": "Get the current local date and time.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "set_reminder",
        "description": "Set a reminder that alerts the user after a number of minutes.",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "What to remind the user about."},
                "minutes": {"type": "number", "description": "Minutes from now."},
            },
            "required": ["text", "minutes"],
        },
    },
    {
        "name": "send_message",
        "description": "Send a message to a contact on WhatsApp or Slack.",
        "input_schema": {
            "type": "object",
            "properties": {
                "app": {"type": "string", "enum": ["whatsapp", "slack"]},
                "to": {"type": "string", "description": "Contact or channel name."},
                "text": {"type": "string", "description": "Message body."},
            },
            "required": ["app", "to", "text"],
        },
    },
]


def tool_get_time(session: dict) -> str:
    now = datetime.now(ZoneInfo(TIMEZONE))
    return now.strftime(f"%A, %d %B %Y, %I:%M %p ({TIMEZONE})")


def tool_set_reminder(session: dict, text: str, minutes: float) -> str:
    reminder = {"id": uuid.uuid4().hex, "text": text, "due_at": time.time() + minutes * 60}
    session["reminders"].append(reminder)
    return f"Reminder set: '{text}' in {minutes:g} minutes."


def tool_send_message(session: dict, app: str, to: str, text: str) -> str:
    # MOCK: nothing leaves the server. We only log and record it for the UI.
    entry = {"app": app, "to": to, "text": text, "at": time.time()}
    session["sent"].append(entry)
    print(f"[SIMULATED send_message] {app} -> {to}: {text}")
    return "sent"


TOOL_FUNCS = {
    "get_time": tool_get_time,
    "set_reminder": tool_set_reminder,
    "send_message": tool_send_message,
}


def run_tool(session: dict, name: str, args: dict) -> str:
    """Execute one tool call; errors go back to Claude as text, not exceptions."""
    func = TOOL_FUNCS.get(name)
    if func is None:
        return f"Error: unknown tool {name}"
    try:
        return func(session, **args)
    except Exception as e:
        return f"Error running {name}: {e}"


# ---------------------------------------------------------------------------
# Assistant mode: Claude + tool loop
# ---------------------------------------------------------------------------

ASSISTANT_SYSTEM = (
    "You are Voxa, a voice assistant running on smart glasses. Your replies are "
    "spoken aloud, so keep them short (1-3 sentences), conversational, and free of "
    "markdown, lists or emoji. Use tools when they help. If the user speaks Hindi "
    "or Punjabi, reply in the same language."
)


def run_assistant(session: dict, user_text: str) -> str:
    """Send the user turn to Claude and keep executing tools until it gives a final answer."""
    history = session["history"]
    start_len = len(history)  # so we can roll back if something fails mid-loop
    history.append({"role": "user", "content": user_text})
    try:
        for _ in range(MAX_TOOL_ROUNDS):
            response = claude_call(system=ASSISTANT_SYSTEM, tools=TOOLS, messages=history)
            history.append({"role": "assistant", "content": response.content})
            if response.stop_reason != "tool_use":
                return text_of(response) or "(no reply)"
            # Claude asked for one or more tools: run them all and send results back
            # in a single user turn, each matched to its tool_use id.
            results = [
                {"type": "tool_result", "tool_use_id": b.id, "content": run_tool(session, b.name, b.input)}
                for b in response.content
                if b.type == "tool_use"
            ]
            history.append({"role": "user", "content": results})
        return "Sorry, I got stuck using my tools. Please try again."
    except Exception:
        # A half-finished turn would make the next Claude request invalid.
        del history[start_len:]
        raise


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class ChatIn(BaseModel):
    session_id: str
    message: str


class TranslateIn(BaseModel):
    text: str


class SessionIn(BaseModel):
    session_id: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.post("/transcribe")
def transcribe(audio: UploadFile = File(...)):
    data = audio.file.read()
    if len(data) < 1000:  # too short for Whisper to do anything useful
        return {"text": ""}
    return {"text": whisper_transcribe(data, audio.filename or "audio.webm")}


@app.post("/chat")
def chat(body: ChatIn):
    session = get_session(body.session_id)
    reply = run_assistant(session, body.message)
    return {"reply": reply}


TRANSLATE_SYSTEM = (
    "You translate speech transcripts from Hindi or Punjabi (in any script, or "
    "romanised) into natural English. If the text is already English, return it "
    "unchanged. Output only the translation, nothing else."
)


@app.post("/translate")
def translate(body: TranslateIn):
    if not body.text.strip():
        return {"english": ""}
    response = claude_call(system=TRANSLATE_SYSTEM, messages=[{"role": "user", "content": body.text}])
    return {"english": text_of(response)}


@app.get("/state")
def state(session_id: str):
    """Reminders and simulated messages for the side panels.

    We send seconds-until-due instead of absolute times so the browser's clock
    doesn't need to match the server's.
    """
    session = get_session(session_id)
    now = time.time()
    reminders = [
        {"id": r["id"], "text": r["text"], "due_in": max(0, r["due_at"] - now)}
        for r in session["reminders"]
    ]
    return {"reminders": reminders, "sent": session["sent"]}


# ---------------------------------------------------------------------------
# Meeting mode (RAG over recorded chunks)
# ---------------------------------------------------------------------------

@app.post("/meeting/start")
def meeting_start(body: SessionIn):
    get_session(body.session_id)["meeting"] = {"active": True, "chunks": [], "vectors": None}
    return {"ok": True}


@app.post("/meeting/chunk")
def meeting_chunk(session_id: str = Form(...), audio: UploadFile = File(...)):
    meeting = get_session(session_id)["meeting"]
    data = audio.file.read()
    if len(data) < 1000:
        return {"text": "", "count": len(meeting["chunks"])}
    text = whisper_transcribe(data, audio.filename or "audio.webm")
    if text:
        vector = embed([text])
        meeting["chunks"].append(text)
        # Stack new row onto the matrix: shape (num_chunks, embedding_dim)
        meeting["vectors"] = vector if meeting["vectors"] is None else np.vstack([meeting["vectors"], vector])
    return {"text": text, "count": len(meeting["chunks"])}


@app.post("/meeting/end")
def meeting_end(body: SessionIn):
    meeting = get_session(body.session_id)["meeting"]
    meeting["active"] = False
    return {"count": len(meeting["chunks"])}


MEETING_SYSTEM = (
    "You answer questions about a meeting using ONLY the transcript excerpts "
    "provided. If the answer is not in the excerpts, say you couldn't find it in "
    "the meeting. Keep answers short and spoken-friendly (no markdown)."
)


def retrieve(meeting: dict, question: str) -> list[str]:
    """Return the TOP_K chunks most similar to the question (cosine similarity)."""
    q = embed([question])[0]
    scores = meeting["vectors"] @ q  # rows are normalised, so dot product == cosine
    best = np.argsort(scores)[::-1][:TOP_K]
    return [meeting["chunks"][i] for i in best]


@app.post("/meeting/ask")
def meeting_ask(body: ChatIn):
    meeting = get_session(body.session_id)["meeting"]
    if not meeting["chunks"]:
        raise HTTPException(400, "No meeting recorded yet. Start a meeting first.")
    excerpts = retrieve(meeting, body.message)
    context = "\n\n".join(f"[Excerpt {i + 1}]\n{c}" for i, c in enumerate(excerpts))
    prompt = f"Meeting excerpts:\n{context}\n\nQuestion: {body.message}"
    response = claude_call(system=MEETING_SYSTEM, messages=[{"role": "user", "content": prompt}])
    return {"answer": text_of(response), "sources": excerpts}
