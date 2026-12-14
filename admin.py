"""Password-protected /admin pages: every call, every lead, and a way to mark
failed calls with a note, to build a failure log from real conversations.

Login uses HTTP Basic auth (the browser's own username/password box):
username ADMIN_USER (default "admin"), password ADMIN_PASSWORD. If
ADMIN_PASSWORD is not set, /admin is switched off.

Pages are plain server-rendered HTML; every value goes through esc() because
transcripts are typed/spoken by the public.
"""

import csv
import io
import json
import os
import secrets
from datetime import datetime
from html import escape
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, Form, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials

import storage
from enquiry import FIELDS
from guards import rate_limit

router = APIRouter(prefix="/admin")
basic = HTTPBasic()
TZ = ZoneInfo(os.getenv("TIMEZONE", "Asia/Kolkata"))


def require_admin(credentials: HTTPBasicCredentials = Depends(basic), _=Depends(rate_limit)):
    password = os.getenv("ADMIN_PASSWORD", "")
    if not password:
        raise HTTPException(503, "Admin is switched off. Set ADMIN_PASSWORD to enable it.")
    # compare_digest takes the same time whether the guess is close or not (no timing hints).
    user_ok = secrets.compare_digest(credentials.username.encode(), os.getenv("ADMIN_USER", "admin").encode())
    pass_ok = secrets.compare_digest(credentials.password.encode(), password.encode())
    if not (user_ok and pass_ok):
        raise HTTPException(401, "Wrong username or password.", headers={"WWW-Authenticate": "Basic"})


ADMIN = [Depends(require_admin)]


# ---------------------------------------------------------------------------
# Small HTML helpers
# ---------------------------------------------------------------------------


def esc(value) -> str:
    return "" if value is None else escape(str(value))


def when(ts) -> str:
    return datetime.fromtimestamp(ts, TZ).strftime("%d %b %H:%M:%S") if ts else ""


def page(title: str, body: str) -> HTMLResponse:
    return HTMLResponse(f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{esc(title)}</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #0f1115; color: #e6e8eb; margin: 0; padding: 24px; }}
  a {{ color: #7aa2ff; }} h1 {{ margin-top: 0; }} h2 {{ margin-top: 32px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
  th, td {{ border-bottom: 1px solid #23262d; padding: 6px 8px; text-align: left; vertical-align: top; }}
  th {{ color: #9aa0a8; font-weight: 600; }}
  .stats span {{ display: inline-block; background: #171a20; border: 1px solid #23262d; border-radius: 8px; padding: 8px 14px; margin: 0 8px 8px 0; }}
  .failed {{ background: #2a1215; }} .muted {{ color: #7d838c; }}
  .role-caller {{ color: #93c5fd; }} .role-agent {{ color: #e6e8eb; }} .role-tool {{ color: #a3a3a3; font-size: 12px; }}
  .role-error {{ color: #ff6b78; }}
  input, textarea, button {{ font: inherit; }} textarea {{ width: 100%; max-width: 600px; }}
  button {{ background: #ff4f5e; color: #fff; border: 0; border-radius: 6px; padding: 6px 12px; cursor: pointer; }}
  button.plain {{ background: #2c3038; }}
</style></head><body>{body}</body></html>""")


def wa_link(url, text) -> str:
    return f'<a href="{esc(url)}" target="_blank" rel="noopener">{text}</a>' if url else ""


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------


@router.get("", dependencies=ADMIN)
def dashboard():
    s = storage.stats()
    conversion = f"{100 * s['leads'] // s['calls']}%" if s["calls"] else "n/a"
    stats = (
        f"<div class='stats'><span>Calls: <b>{s['calls']}</b></span><span>Leads: <b>{s['leads']}</b> ({conversion})</span>"
        f"<span>Marked failed: <b>{s['failed']}</b></span><span>👍 {s['up']} · 👎 {s['down']}</span>"
        f"<span>Avg reply time: <b>{s['avg_turn_ms'] or '–'} ms</b></span></div>"
    )

    lead_rows = ""
    for lead in storage.list_leads():
        d = json.loads(lead["data"])
        lead_rows += (
            f"<tr><td>#{lead['id']}<br><span class='muted'>{when(lead['created_at'])}</span></td>"
            f"<td>{esc(lead['lead_type'])}</td><td>{esc(d.get('name'))}</td><td>{esc(d.get('phone'))}</td>"
            f"<td>{esc(d.get('product'))}</td><td>{esc(d.get('quantity'))}</td><td>{esc(d.get('deadline'))}</td>"
            f"<td>{esc(d.get('engraving'))}</td><td>{esc(d.get('budget'))}</td>"
            f"<td>{wa_link(lead['customer_wa_link'], 'Message customer')}<br>{wa_link(lead['wa_link'], 'Summary link')}</td>"
            f"<td class='muted'>{esc(lead['webhook_status'])}</td>"
            f"<td><a href='/admin/calls/{esc(lead['call_id'])}'>call</a></td></tr>"
        )

    call_rows = ""
    for c in storage.list_calls():
        duration = f"{int(c['ended_at'] - c['started_at'])} s" if c["ended_at"] else "not ended"
        feedback = {"up": "👍", "down": "👎"}.get(c["feedback_rating"], "")
        css = " class='failed'" if c["review_status"] == "failed" else ""
        call_rows += (
            f"<tr{css}><td><a href='/admin/calls/{esc(c['id'])}'>{when(c['started_at'])}</a></td>"
            f"<td>{duration}</td><td>{c['caller_turns']}</td><td>{esc(c['end_reason'])}</td>"
            f"<td>{'#' + str(c['lead_id']) if c['lead_id'] else '–'}</td><td>{c['error_count'] or ''}</td>"
            f"<td>{int(c['avg_ms']) if c['avg_ms'] else ''}</td>"
            f"<td>{feedback} {esc(c['feedback_comment'])}</td>"
            f"<td>{'FAILED: ' if c['review_status'] == 'failed' else ''}{esc(c['review_note'])}</td></tr>"
        )

    latency = storage.latency_summary()
    stage_names = {
        "stt_ms": "Speech-to-text",
        "llm_first_token_ms": "LLM first token",
        "llm_done_ms": "LLM complete",
        "server_ms": "Server total",
        "first_sentence_ms": "End of speech → first sentence (browser)",
        "audio_start_ms": "End of speech → answer audio (browser)",
        "thought_tokens": "Thinking tokens (count)",
    }
    latency_rows = "".join(
        f"<tr><td>{name}</td><td>{latency[k]['median']}</td><td>{latency[k]['p90']}</td><td>{latency[k]['n']}</td></tr>"
        for k, name in stage_names.items()
        if k in latency
    )

    body = f"""<h1>Voxa admin</h1>{stats}
<p><a href="/admin/leads.csv">Download leads (CSV)</a> · <a href="/admin/failed.csv">Download failed calls (CSV)</a></p>
<h2>Latency (turns answered by the LLM)</h2>
<table style="max-width:700px"><tr><th>Stage</th><th>Median ms</th><th>90th percentile ms</th><th>Turns</th></tr>
{latency_rows or "<tr><td colspan=4 class='muted'>No timed turns yet.</td></tr>"}</table>
<h2>Leads</h2>
<table><tr><th>Lead</th><th>Type</th><th>Name</th><th>Phone</th><th>Product</th><th>Qty</th><th>Event / deadline</th>
<th>Engraving</th><th>Budget</th><th>WhatsApp</th><th>Webhook</th><th></th></tr>{lead_rows or "<tr><td colspan=12 class='muted'>No leads yet.</td></tr>"}</table>
<h2>Calls</h2>
<p class="muted">Open a call to read its full transcript and mark it as failed with a note.</p>
<table><tr><th>Started</th><th>Duration</th><th>Caller turns</th><th>Ended because</th><th>Lead</th><th>Errors</th>
<th>Avg reply ms</th><th>Feedback</th><th>Review</th></tr>{call_rows or "<tr><td colspan=9 class='muted'>No calls yet.</td></tr>"}</table>"""
    return page("Voxa admin", body)


@router.get("/calls/{call_id}", dependencies=ADMIN)
def call_detail(call_id: str):
    c = storage.get_call(call_id)
    if c is None:
        raise HTTPException(404, "No such call.")
    rows = ""
    for t in storage.get_turns(call_id):
        timing = " · ".join(
            f"{label} {t[key]} ms"
            for key, label in (("stt_ms", "speech-to-text"), ("llm_ms", "LLM"), ("total_ms", "total"))
            if t[key] is not None
        )
        flags = " ".join(
            x
            for x in (
                t["event"] if t["event"] not in (None, "speech") else "",
                "interrupted" if t["interrupted"] else "",
            )
            if x
        )
        rows += (
            f"<tr class='role-{esc(t['role'])}'><td class='muted'>{when(t['ts'])}</td><td>{esc(t['role'])}</td>"
            f"<td>{esc(t['text']) or '<span class=muted>(empty)</span>'}</td><td class='muted'>{esc(flags)}</td>"
            f"<td class='muted'>{timing}</td></tr>"
        )
    feedback = {"up": "👍", "down": "👎"}.get(c["feedback_rating"], "none")
    cols = (
        "kind",
        "stt_ms",
        "llm_first_token_ms",
        "llm_done_ms",
        "thought_tokens",
        "server_ms",
        "prep_ms",
        "first_sentence_ms",
        "ack_ms",
        "audio_start_ms",
    )
    latency_rows = "".join(
        "<tr>" + f"<td>{t['seq']}</td>" + "".join(f"<td>{esc(t[k])}</td>" for k in cols) + "</tr>"
        for t in storage.get_latency(call_id)
    )
    body = f"""<p><a href="/admin">← all calls</a></p>
<h1>Call {esc(call_id[:8])}</h1>
<p>Started {when(c["started_at"])} · ended {when(c["ended_at"]) or "–"} · ended because <b>{esc(c["end_reason"]) or "–"}</b>
 · lead {("#" + str(c["lead_id"])) if c["lead_id"] else "not saved"} · errors {c["error_count"]}
 · feedback {feedback} {esc(c["feedback_comment"])}</p>
<p class="muted">Browser: {esc(c["user_agent"])}</p>
<form method="post" action="/admin/calls/{esc(call_id)}/review">
  <p><b>Review:</b> {'<b style="color:#ff6b78">FAILED</b>' if c["review_status"] == "failed" else "not marked"}</p>
  <textarea name="note" rows="3" placeholder="What broke? e.g. 'phone read back wrong: caller said double 9'">{esc(c["review_note"])}</textarea><br>
  <button name="status" value="failed">Mark as failed + save note</button>
  <button name="status" value="" class="plain">Clear mark</button>
</form>
<h2>Latency per turn (ms)</h2>
<p class="muted">Server: speech-to-text, LLM first token, LLM complete, server total. Browser, measured from the end of speech:
request sent, first sentence received, "ji, ek second" played, answer audio started.</p>
<table><tr><th>Turn</th><th>Kind</th><th>STT</th><th>LLM first</th><th>LLM done</th><th>Thinking tokens</th><th>Server</th>
<th>Sent</th><th>First sentence</th><th>Ack</th><th>Audio</th></tr>{latency_rows or "<tr><td colspan=11 class='muted'>No timings.</td></tr>"}</table>
<h2>Transcript</h2>
<table><tr><th>Time</th><th>Who</th><th>Text</th><th>Flags</th><th>Latency</th></tr>{rows}</table>"""
    return page(f"Call {call_id[:8]}", body)


@router.post("/calls/{call_id}/review", dependencies=ADMIN)
def review_call(call_id: str, status: str = Form(""), note: str = Form("")):
    if storage.get_call(call_id) is None:
        raise HTTPException(404, "No such call.")
    storage.set_review(call_id, "failed" if status == "failed" else None, note.strip()[:2000])
    return RedirectResponse(f"/admin/calls/{call_id}", status_code=303)  # 303: reload as GET, no resubmit warning


# ---------------------------------------------------------------------------
# CSV exports
# ---------------------------------------------------------------------------


def csv_cell(value) -> str:
    """Stop spreadsheet formula injection: a caller could say "=HYPERLINK(...)" and it lands in a cell."""
    text = "" if value is None else str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@") else text


def csv_response(filename: str, header: list, rows: list) -> Response:
    out = io.StringIO()
    out.write("\ufeff")  # byte-order mark: Excel then shows Hindi text correctly
    writer = csv.writer(out)
    writer.writerow(header)
    writer.writerows([[csv_cell(v) for v in row] for row in rows])
    return Response(
        out.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def iso(ts) -> str:
    return datetime.fromtimestamp(ts, TZ).isoformat(timespec="seconds") if ts else ""


@router.get("/leads.csv", dependencies=ADMIN)
def leads_csv():
    rows = []
    for lead in storage.list_leads(limit=100_000):
        data = json.loads(lead["data"])
        rows.append(
            [
                lead["id"],
                iso(lead["created_at"]),
                lead["lead_type"],
                *[data.get(k, "") for k in FIELDS],
                lead["webhook_status"],
                lead["customer_wa_link"],
                lead["call_id"],
            ]
        )
    header = [
        "lead_id",
        "created",
        "type",
        *[f["label"] for f in FIELDS.values()],
        "webhook",
        "whatsapp_customer_link",
        "call_id",
    ]
    return csv_response("voxa-leads.csv", header, rows)


@router.get("/failed.csv", dependencies=ADMIN)
def failed_csv():
    rows = []
    for c in storage.list_failed_calls():
        transcript = " | ".join(f"{t['role']}: {t['text']}" for t in storage.get_turns(c["id"]) if t["role"] != "tool")
        rows.append(
            [
                c["id"],
                iso(c["started_at"]),
                c["end_reason"],
                c["lead_id"] or "",
                c["error_count"],
                c["feedback_rating"] or "",
                c["feedback_comment"] or "",
                c["review_note"] or "",
                transcript,
            ]
        )
    header = [
        "call_id",
        "started",
        "ended_because",
        "lead_id",
        "errors",
        "feedback",
        "feedback_comment",
        "failure_note",
        "transcript",
    ]
    return csv_response("voxa-failed-calls.csv", header, rows)
