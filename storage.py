"""Persistent storage in SQLite (Python's built-in sqlite3, no extra library).

Three tables:
  calls  - one row per enquiry call: start/end, why it ended, feedback, admin review
  turns  - every line of every call: caller, agent, tool calls, errors, with latency
  leads  - confirmed enquiries, with the WhatsApp links and webhook result

Logging must never break a live call, so log_* functions swallow their own errors.
"""

import json
import os
import sqlite3
import time
from contextlib import contextmanager

DB_PATH = os.getenv("DB_PATH", "data/voxa.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id TEXT PRIMARY KEY,
    started_at REAL,
    ended_at REAL,
    end_reason TEXT,          -- lead_saved, caller_ended, user_hangup, silence, unclear, error
    user_agent TEXT,
    lead_id INTEGER,
    error_count INTEGER DEFAULT 0,
    feedback_rating TEXT,     -- up / down
    feedback_comment TEXT,
    review_status TEXT,       -- 'failed' when marked in /admin
    review_note TEXT
);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    call_id TEXT,
    ts REAL,
    role TEXT,                -- caller, agent, tool, error
    text TEXT,
    event TEXT,               -- speech, text, silence (caller turns)
    interrupted INTEGER DEFAULT 0,
    stt_ms INTEGER,           -- speech-to-text time
    llm_ms INTEGER,           -- LLM + tools time
    total_ms INTEGER          -- whole server turn
);
CREATE TABLE IF NOT EXISTS leads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    call_id TEXT,
    created_at REAL,
    lead_type TEXT,           -- enquiry, or callback (line was unclear)
    data TEXT,                -- JSON of the collected fields
    wa_link TEXT,             -- customer -> business, summary prefilled
    customer_wa_link TEXT,    -- business -> customer, for follow-up
    webhook_status TEXT
);
"""


@contextmanager
def db():
    """Open a connection, commit on success, always close."""
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init():
    folder = os.path.dirname(DB_PATH)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with db() as conn:
        conn.executescript(SCHEMA)


def ping() -> bool:
    try:
        with db() as conn:
            conn.execute("SELECT 1")
        return True
    except Exception:
        return False


def _safe(fn):
    """Decorator: log and swallow storage errors so a call keeps going."""
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            print(f"[storage] {fn.__name__} failed: {e}")
    return wrapper


# ---------------------------------------------------------------------------
# Writes during a call
# ---------------------------------------------------------------------------

@_safe
def create_call(call_id: str, user_agent: str):
    with db() as conn:
        conn.execute("INSERT INTO calls (id, started_at, user_agent) VALUES (?, ?, ?)",
                     (call_id, time.time(), user_agent[:300]))


@_safe
def log_turn(call_id, role, text, event=None, interrupted=False, stt_ms=None, llm_ms=None, total_ms=None):
    with db() as conn:
        conn.execute(
            "INSERT INTO turns (call_id, ts, role, text, event, interrupted, stt_ms, llm_ms, total_ms)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (call_id, time.time(), role, text, event, int(bool(interrupted)), stt_ms, llm_ms, total_ms),
        )
        if role == "error":
            conn.execute("UPDATE calls SET error_count = error_count + 1 WHERE id = ?", (call_id,))
    print(f"[call {call_id[:8]}] {role}: {text}")  # also visible in Render's log stream


@_safe
def end_call(call_id: str, reason: str):
    """Record why the call ended. Only the first reason counts."""
    with db() as conn:
        conn.execute("UPDATE calls SET ended_at = ?, end_reason = ? WHERE id = ? AND ended_at IS NULL",
                     (time.time(), reason, call_id))


def save_lead(call_id, lead_type, fields, wa_link, customer_wa_link) -> int:
    """Save a confirmed lead. NOT wrapped in _safe: the agent must know if saving failed."""
    with db() as conn:
        cur = conn.execute(
            "INSERT INTO leads (call_id, created_at, lead_type, data, wa_link, customer_wa_link, webhook_status)"
            " VALUES (?, ?, ?, ?, ?, ?, 'pending')",
            (call_id, time.time(), lead_type, json.dumps(fields, ensure_ascii=False), wa_link, customer_wa_link),
        )
        conn.execute("UPDATE calls SET lead_id = ? WHERE id = ?", (cur.lastrowid, call_id))
        return cur.lastrowid


@_safe
def set_webhook_status(lead_id: int, status: str):
    with db() as conn:
        conn.execute("UPDATE leads SET webhook_status = ? WHERE id = ?", (status, lead_id))


def set_feedback(call_id: str, rating: str, comment: str) -> bool:
    with db() as conn:
        cur = conn.execute("UPDATE calls SET feedback_rating = ?, feedback_comment = ? WHERE id = ?",
                           (rating, comment, call_id))
        return cur.rowcount > 0


def set_review(call_id: str, status: str, note: str):
    with db() as conn:
        conn.execute("UPDATE calls SET review_status = ?, review_note = ? WHERE id = ?", (status, note, call_id))


# ---------------------------------------------------------------------------
# Reads for /admin
# ---------------------------------------------------------------------------

def list_calls(limit=200):
    with db() as conn:
        return conn.execute(
            """SELECT c.*,
                      (SELECT COUNT(*) FROM turns t WHERE t.call_id = c.id AND t.role = 'caller') AS caller_turns,
                      (SELECT AVG(total_ms) FROM turns t WHERE t.call_id = c.id AND t.role = 'agent') AS avg_ms
               FROM calls c ORDER BY started_at DESC LIMIT ?""",
            (limit,),
        ).fetchall()


def get_call(call_id: str):
    with db() as conn:
        return conn.execute("SELECT * FROM calls WHERE id = ?", (call_id,)).fetchone()


def get_turns(call_id: str):
    with db() as conn:
        return conn.execute("SELECT * FROM turns WHERE call_id = ? ORDER BY id", (call_id,)).fetchall()


def list_leads(limit=200):
    with db() as conn:
        return conn.execute("SELECT * FROM leads ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()


def stats() -> dict:
    with db() as conn:
        row = conn.execute(
            """SELECT COUNT(*) AS calls,
                      SUM(lead_id IS NOT NULL) AS leads,
                      SUM(review_status = 'failed') AS failed,
                      SUM(feedback_rating = 'up') AS up,
                      SUM(feedback_rating = 'down') AS down
               FROM calls"""
        ).fetchone()
        avg = conn.execute("SELECT AVG(total_ms) FROM turns WHERE role = 'agent' AND total_ms IS NOT NULL").fetchone()[0]
    return {**{k: row[k] or 0 for k in row.keys()}, "avg_turn_ms": int(avg) if avg else None}
