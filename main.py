"""Voxa - a voice assistant web demo (FastAPI backend).

All AI work (speech-to-text, chat with tools, translation, embeddings) uses the
Google Gemini API, which has a free tier. One key: GEMINI_API_KEY.

Endpoints:
  POST /transcribe      audio -> text (Gemini)
  POST /chat            text -> assistant reply (Gemini + tools)
  POST /translate       Hindi/Punjabi text -> English (Gemini)
  GET  /state           reminders + simulated sent messages for a session
  POST /meeting/start   reset and begin a meeting
  POST /meeting/chunk   audio chunk -> transcribe -> embed -> store
  POST /meeting/end     stop accepting chunks
  POST /meeting/ask     question -> top-3 chunks -> grounded answer
  GET  /health          liveness check (also used by the page to detect a cold start)
  /enquiry/*            the business enquiry voice agent (see enquiry.py)
  /admin                password-protected list of calls and leads (see admin.py)
"""

import os
import time
import uuid
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
from dotenv import load_dotenv

load_dotenv()  # before importing our modules, so they see the .env values

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google.genai import types
from pydantic import BaseModel

import admin
import enquiry
import storage
from ai import embed, gemini_call, run_tool_loop, text_of, transcribe_audio
from guards import rate_limit, read_audio

TIMEZONE = os.getenv("TIMEZONE", "Asia/Kolkata")
TOP_K = 3

app = FastAPI(title="Voxa")
app.mount("/static", StaticFiles(directory="static"), name="static")
app.include_router(enquiry.router)
app.include_router(admin.router)
storage.init()  # create the SQLite tables if they don't exist yet

# Every route that calls Gemini is rate limited per IP (see guards.py).
LIMITED = [Depends(rate_limit)]


# ---------------------------------------------------------------------------
# In-memory session store. Everything is lost when the server restarts.
# ---------------------------------------------------------------------------

SESSIONS: dict[str, dict] = {}


def get_session(session_id: str) -> dict:
    """Return the session dict, creating an empty one on first use."""
    if session_id not in SESSIONS:
        SESSIONS[session_id] = {
            "history": [],    # Gemini Content objects (user/model/tool turns)
            "reminders": [],  # {id, text, due_at}
            "sent": [],       # simulated messages from send_message
            "meeting": {"active": False, "chunks": [], "vectors": None},
        }
    return SESSIONS[session_id]


# ---------------------------------------------------------------------------
# Tools the assistant can call
# ---------------------------------------------------------------------------

# Gemini function declarations (JSON-schema style "parameters").
FUNCTION_DECLARATIONS = [
    {
        "name": "get_time",
        "description": "Get the current local date and time.",
    },
    {
        "name": "set_reminder",
        "description": "Set a reminder that alerts the user after a number of minutes.",
        "parameters": {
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
        "parameters": {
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
TOOLS = [types.Tool(function_declarations=FUNCTION_DECLARATIONS)]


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
    """Execute one tool call; errors go back to Gemini as text, not exceptions."""
    func = TOOL_FUNCS.get(name)
    if func is None:
        return f"Error: unknown tool {name}"
    try:
        return func(session, **args)
    except Exception as e:
        return f"Error running {name}: {e}"


# ---------------------------------------------------------------------------
# Assistant mode: Gemini + tool loop
# ---------------------------------------------------------------------------

ASSISTANT_SYSTEM = (
    "You are Voxa, a voice assistant running on smart glasses. Your replies are "
    "spoken aloud, so keep them short (1-3 sentences), conversational, and free of "
    "markdown, lists or emoji. Use tools when they help. If the user speaks Hindi "
    "or Punjabi, reply in the same language."
)


def run_assistant(session: dict, user_text: str) -> str:
    """One assistant turn: Gemini + the tool loop in ai.run_tool_loop."""
    reply = run_tool_loop(
        session["history"], user_text, ASSISTANT_SYSTEM, TOOLS,
        lambda name, args: run_tool(session, name, args),
    )
    return reply or "Sorry, I got stuck using my tools. Please try again."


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


@app.get("/health")
def health():
    """Cheap check with no AI call. Never returns secrets, only whether they are set."""
    return {"status": "ok", "ai_key_set": bool(os.getenv("GEMINI_API_KEY")), "db_ok": storage.ping()}


@app.post("/transcribe", dependencies=LIMITED)
def transcribe(audio: UploadFile = File(...)):
    data = read_audio(audio)
    if len(data) < 1000:  # too short to contain speech
        return {"text": ""}
    return {"text": transcribe_audio(data)}


@app.post("/chat", dependencies=LIMITED)
def chat(body: ChatIn):
    session = get_session(body.session_id)
    reply = run_assistant(session, body.message)
    return {"reply": reply}


TRANSLATE_SYSTEM = (
    "You translate speech transcripts from Hindi or Punjabi (in any script, or "
    "romanised) into natural English. If the text is already English, return it "
    "unchanged. Output only the translation, nothing else."
)


@app.post("/translate", dependencies=LIMITED)
def translate(body: TranslateIn):
    if not body.text.strip():
        return {"english": ""}
    response = gemini_call(body.text, TRANSLATE_SYSTEM)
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


@app.post("/meeting/chunk", dependencies=LIMITED)
def meeting_chunk(session_id: str = Form(...), audio: UploadFile = File(...)):
    meeting = get_session(session_id)["meeting"]
    data = read_audio(audio)
    if len(data) < 1000:
        return {"text": "", "count": len(meeting["chunks"])}
    text = transcribe_audio(data)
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


@app.post("/meeting/ask", dependencies=LIMITED)
def meeting_ask(body: ChatIn):
    meeting = get_session(body.session_id)["meeting"]
    if not meeting["chunks"]:
        raise HTTPException(400, "No meeting recorded yet. Start a meeting first.")
    excerpts = retrieve(meeting, body.message)
    context = "\n\n".join(f"[Excerpt {i + 1}]\n{c}" for i, c in enumerate(excerpts))
    prompt = f"Meeting excerpts:\n{context}\n\nQuestion: {body.message}"
    response = gemini_call(prompt, MEETING_SYSTEM)
    return {"answer": text_of(response), "sources": excerpts}
