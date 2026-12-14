"""Persistent storage in SQLite (Python's built-in sqlite3, no extra library).

Three tables:
  calls  - one row per enquiry call: start/end, why it ended, feedback, admin review
  turns  - every line of every call: caller, agent, tool calls, errors, with latency
  leads  - saved enquiries (confirmed, callback or partial), WhatsApp links, webhook result
  latency - one row per turn: how long each stage of the voice pipeline took

Writes made during a call (log lines, timings) go through a background thread:
the reply is sent first and the database catches up a few milliseconds later.
Logging must never break a live call, so those writes swallow their own errors.
"""

import contextlib
import functools
import json
import os
import queue
import sqlite3
import statistics
import threading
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
CREATE TABLE IF NOT EXISTS latency (
    call_id TEXT,
    seq INTEGER,              -- turn number within the call
    kind TEXT,                -- llm (Gemini replied) or fixed (re-ask, silence, error: no LLM)
    stt_ms INTEGER,           -- server: speech-to-text
    llm_first_token_ms INTEGER,  -- server: LLM start -> first streamed chunk
    llm_done_ms INTEGER,      -- server: LLM start -> stream finished
    server_ms INTEGER,        -- server: request received -> last event sent
    prep_ms INTEGER,          -- browser: end of speech -> request sent (WAV conversion)
    first_sentence_ms INTEGER,   -- browser: end of speech -> first sentence received
    ack_ms INTEGER,           -- browser: end of speech -> "ji, ek second" played (if it was)
    audio_start_ms INTEGER,   -- browser: end of speech -> the answer starts playing
    thought_tokens INTEGER,   -- hidden "thinking" tokens the LLM used before answering
    PRIMARY KEY (call_id, seq)
);
"""


@contextmanager
def db():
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
        with contextlib.suppress(sqlite3.OperationalError):  # databases created before thought_tokens existed
            conn.execute("ALTER TABLE latency ADD COLUMN thought_tokens INTEGER")


def ping() -> bool:
    try:
        with db() as conn:
            conn.execute("SELECT 1")
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Background writer: one thread runs queued writes in order.
# ---------------------------------------------------------------------------

_writes: queue.Queue = queue.Queue()


def _writer():
    while True:
        fn, args, kwargs = _writes.get()
        try:
            fn(*args, **kwargs)
        except Exception as e:  # never let logging break a call
            print(f"[storage] {fn.__name__} failed: {e}")
        finally:
            _writes.task_done()


threading.Thread(target=_writer, daemon=True, name="db-writer").start()


def in_background(fn):
    """Decorator: queue this write instead of doing it now, so the reply isn't delayed."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        _writes.put((fn, args, kwargs))

    return wrapper


def flush():
    """Wait until every queued write is done (used before reads that must see them)."""
    _writes.join()


# ---------------------------------------------------------------------------
# Writes during a call
# ---------------------------------------------------------------------------


@in_background
def create_call(call_id: str, user_agent: str):
    with db() as conn:
        conn.execute(
            "INSERT INTO calls (id, started_at, user_agent) VALUES (?, ?, ?)", (call_id, time.time(), user_agent[:300])
        )


@in_background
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


LATENCY_SERVER = ("kind", "stt_ms", "llm_first_token_ms", "llm_done_ms", "server_ms", "thought_tokens")
LATENCY_CLIENT = ("prep_ms", "first_sentence_ms", "ack_ms", "audio_start_ms")


@in_background
def save_latency(call_id: str, seq: int, values: dict):
    """Store timings for one turn. Called twice: by the server, then with the browser's numbers."""
    cols = [c for c in LATENCY_SERVER + LATENCY_CLIENT if c in values]
    with db() as conn:
        conn.execute("INSERT INTO latency (call_id, seq) VALUES (?, ?) ON CONFLICT DO NOTHING", (call_id, seq))
        if cols:
            conn.execute(
                f"UPDATE latency SET {', '.join(c + ' = ?' for c in cols)} WHERE call_id = ? AND seq = ?",
                [values[c] for c in cols] + [call_id, seq],
            )


@in_background
def end_call(call_id: str, reason: str):
    """Record why the call ended. Only the first reason counts."""
    with db() as conn:
        conn.execute(
            "UPDATE calls SET ended_at = ?, end_reason = ? WHERE id = ? AND ended_at IS NULL",
            (time.time(), reason, call_id),
        )


def save_lead(call_id, lead_type, fields, wa_link, customer_wa_link) -> int:
    """Save a lead right away (not in the background): the agent must know if saving failed."""
    flush()  # make sure the call's own row exists first
    with db() as conn:
        cur = conn.execute(
            "INSERT INTO leads (call_id, created_at, lead_type, data, wa_link, customer_wa_link, webhook_status)"
            " VALUES (?, ?, ?, ?, ?, ?, 'pending')",
            (call_id, time.time(), lead_type, json.dumps(fields, ensure_ascii=False), wa_link, customer_wa_link),
        )
        conn.execute("UPDATE calls SET lead_id = ? WHERE id = ?", (cur.lastrowid, call_id))
        return cur.lastrowid


@in_background
def set_webhook_status(lead_id: int, status: str):
    with db() as conn:
        conn.execute("UPDATE leads SET webhook_status = ? WHERE id = ?", (status, lead_id))


def set_feedback(call_id: str, rating: str, comment: str) -> bool:
    flush()
    with db() as conn:
        cur = conn.execute(
            "UPDATE calls SET feedback_rating = ?, feedback_comment = ? WHERE id = ?", (rating, comment, call_id)
        )
        return cur.rowcount > 0


def set_review(call_id: str, status: str, note: str):
    with db() as conn:
        conn.execute("UPDATE calls SET review_status = ?, review_note = ? WHERE id = ?", (status, note, call_id))


# ---------------------------------------------------------------------------
# Reads for /admin
# ---------------------------------------------------------------------------


def list_calls(limit=200):
    flush()
    with db() as conn:
        return conn.execute(
            """SELECT c.*,
                      (SELECT COUNT(*) FROM turns t WHERE t.call_id = c.id AND t.role = 'caller') AS caller_turns,
                      (SELECT AVG(total_ms) FROM turns t WHERE t.call_id = c.id AND t.role = 'agent') AS avg_ms
               FROM calls c ORDER BY started_at DESC LIMIT ?""",
            (limit,),
        ).fetchall()


def get_call(call_id: str):
    flush()
    with db() as conn:
        return conn.execute("SELECT * FROM calls WHERE id = ?", (call_id,)).fetchone()


def get_turns(call_id: str):
    flush()
    with db() as conn:
        return conn.execute("SELECT * FROM turns WHERE call_id = ? ORDER BY id", (call_id,)).fetchall()


def get_latency(call_id: str):
    flush()
    with db() as conn:
        return conn.execute("SELECT * FROM latency WHERE call_id = ? ORDER BY seq", (call_id,)).fetchall()


def latency_summary() -> dict:
    """Median and 90th percentile of each stage, over LLM turns, for /admin."""
    flush()
    with db() as conn:
        rows = conn.execute("SELECT * FROM latency WHERE kind = 'llm'").fetchall()
    summary = {}
    for col in (
        "stt_ms",
        "llm_first_token_ms",
        "llm_done_ms",
        "server_ms",
        "first_sentence_ms",
        "audio_start_ms",
        "thought_tokens",
    ):
        values = sorted(r[col] for r in rows if r[col] is not None)
        if values:
            summary[col] = {
                "median": int(statistics.median(values)),
                "p90": values[min(len(values) - 1, int(0.9 * len(values)))],
                "n": len(values),
            }
    return summary


def list_leads(limit=200):
    with db() as conn:
        return conn.execute("SELECT * FROM leads ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()


def stats() -> dict:
    flush()
    with db() as conn:
        row = conn.execute(
            """SELECT COUNT(*) AS calls,
                      SUM(lead_id IS NOT NULL) AS leads,
                      SUM(review_status = 'failed') AS failed,
                      SUM(feedback_rating = 'up') AS up,
                      SUM(feedback_rating = 'down') AS down
               FROM calls"""
        ).fetchone()
        avg = conn.execute("SELECT AVG(total_ms) FROM turns WHERE role = 'agent' AND total_ms IS NOT NULL").fetchone()[
            0
        ]
    return {**{k: row[k] or 0 for k in row.keys()}, "avg_turn_ms": int(avg) if avg else None}


def list_failed_calls():
    flush()
    with db() as conn:
        return conn.execute("SELECT * FROM calls WHERE review_status = 'failed' ORDER BY started_at DESC").fetchall()
