"""Enquiry mode: a voice agent that takes order enquiries for the business in
config/business.json (Delta Trophies by default).

Endpoints (all under /enquiry):
  GET  /config    business name + field labels for the page
  POST /start     start a call; returns the greeting (no LLM call, so it's instant)
  POST /turn      one caller turn in (audio, typed text or "silence"), agent reply out
  POST /end       caller hung up
  POST /feedback  thumbs up/down + comment, stored with the call

Who decides what:
  - The LLM runs the conversation: wording, language, order of questions.
  - This file enforces the rules that must never break: phone numbers are
    validated in code, unclear speech is re-asked at most twice before falling
    back to a callback number, and a lead is only saved after the summary was
    read back AND the caller's next message is a clear "yes".
"""

import json
import os
import re
import time
import urllib.parse
import urllib.request
import uuid
from time import perf_counter

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile
from google.genai import types
from pydantic import BaseModel

import ai
import storage
from guards import rate_limit, read_audio
from phone import display, normalize_indian_mobile, read_back, spoken_to_digits

CONFIG_PATH = os.getenv("BUSINESS_CONFIG", "config/business.json")
with open(CONFIG_PATH, encoding="utf-8") as f:
    CONFIG = json.load(f)
FIELDS = {field["key"]: field for field in CONFIG["fields"]}
assert "phone" in FIELDS, "config/business.json must have a field with key 'phone'"

LEAD_WEBHOOK_URL = os.getenv("LEAD_WEBHOOK_URL", "")
MAX_REASKS = 2      # unclear answers: re-ask this many times, then ask for a callback number
MAX_SILENCES = 2    # 1st silence: "are you still there?", 2nd: end the call
MAX_ERRORS = 3      # technical failures in a row before ending the call
CALL_TTL = 60 * 60  # forget in-memory calls idle for an hour

router = APIRouter(prefix="/enquiry")

# ---------------------------------------------------------------------------
# Fixed phrases. Used when we must NOT depend on the LLM (it failed, or there
# was nothing to send it). Picked in the language of the agent's last reply.
# ---------------------------------------------------------------------------

CANNED = {
    "reask": {"en": "Sorry, I couldn't hear that clearly.", "hi": "माफ़ कीजिए, आवाज़ साफ़ नहीं आई।"},
    "fallback": {
        "en": "The line isn't very clear. Could you just tell me a phone number, slowly, digit by digit? Our team will call you back.",
        "hi": "लाइन साफ़ नहीं है। कृपया अपना फ़ोन नंबर धीरे-धीरे, एक-एक अंक करके बताइए, हमारी टीम आपको वापस कॉल करेगी।",
    },
    "give_up": {
        "en": "I'm sorry, I still can't hear you clearly. Please message us on WhatsApp or try again later. Goodbye!",
        "hi": "माफ़ कीजिए, आवाज़ अब भी साफ़ नहीं आ रही। कृपया हमें WhatsApp पर मैसेज करें या थोड़ी देर बाद कॉल करें। धन्यवाद!",
    },
    "still_there": {"en": "Are you still there?", "hi": "क्या आप लाइन पर हैं?"},
    "silence_end": {
        "en": "I can't hear anything, so I'll end the call now. Please call again any time. Goodbye!",
        "hi": "मुझे कुछ सुनाई नहीं दे रहा, इसलिए मैं कॉल बंद कर रही हूँ। कभी भी दोबारा कॉल करें। धन्यवाद!",
    },
    "tech_issue": {
        "en": "Sorry, I had a technical problem. Could you say that again?",
        "hi": "माफ़ कीजिए, कुछ तकनीकी दिक्कत हुई। क्या आप दोबारा बोल सकते हैं?",
    },
    "tech_end": {
        "en": "Sorry, we're having technical problems. Please message us on WhatsApp or try again later.",
        "hi": "माफ़ कीजिए, अभी तकनीकी दिक्कत है। कृपया WhatsApp पर मैसेज करें या थोड़ी देर बाद कोशिश करें।",
    },
    "goodbye": {"en": "Thank you for calling. Goodbye!", "hi": "कॉल करने के लिए धन्यवाद!"},
}


def lang_of(text: str) -> str:
    """'hi' if the text contains Devanagari, else 'en'."""
    return "hi" if re.search(r"[ऀ-ॿ]", text or "") else "en"


def canned(call: dict, key: str) -> str:
    return CANNED[key][lang_of(call["last_reply"])]


def last_question(text: str) -> str:
    """The last question in the agent's previous reply, to repeat it after a re-ask."""
    sentences = [s.strip() for s in re.findall(r"[^.!?।]+[.!?।]?", text or "") if s.strip()]
    questions = [s for s in sentences if s.endswith("?")]
    return questions[-1] if questions else (sentences[-1] if sentences else "")


# Words that count as a clear "yes" / "no" when confirming the summary.
YES_WORDS = {"yes", "yeah", "yep", "yup", "ok", "okay", "correct", "right", "sure", "confirm", "confirmed",
             "perfect", "fine", "haan", "han", "ha", "haa", "haanji", "hanji", "ji", "jee", "theek", "thik",
             "sahi", "bilkul", "हाँ", "हां", "हा", "जी", "हाँजी", "हांजी", "सही", "ठीक", "बिल्कुल", "बिलकुल"}
NO_WORDS = {"no", "not", "nope", "wrong", "change", "incorrect", "nahi", "nahin", "nai", "galat", "badlo",
            "नहीं", "नही", "गलत", "ग़लत", "बदलो", "बदलिए"}


def is_clear_yes(text: str) -> bool:
    words = set(re.split(r"[\s,.!?।]+", (text or "").lower()))
    return bool(words & YES_WORDS) and not (words & NO_WORDS)


def is_unclear(transcript: str) -> bool:
    """Empty, the STT's [unclear] marker, or only a bracketed noise note like "(music)"."""
    t = (transcript or "").strip()
    return not t or bool(re.fullmatch(r"[\[(][^\])]*[\])][.\s]*", t))


# ---------------------------------------------------------------------------
# In-memory state of live calls (the permanent record is in SQLite)
# ---------------------------------------------------------------------------

CALLS: dict[str, dict] = {}


def new_call() -> dict:
    call = {
        "id": uuid.uuid4().hex,
        "history": [],            # Gemini conversation
        "fields": {},             # collected details, e.g. {"name": "Ravi", "phone": "9876543210"}
        "turn": 0,                # caller turns sent to the LLM
        "unclear": 0,             # unclear answers since the last good one
        "silences": 0,            # silences in a row
        "errors": 0,              # technical failures in a row
        "callback_mode": False,   # line was unclear: only collect a callback number
        "summary_turn": None,     # turn when the summary was read back (None = not read / changed since)
        "last_reply": "",
        "last_caller": "",
        "ending": None,           # set by a tool when the call should end after this reply
        "done": False,
        "lead": None,
        "touched": time.time(),
    }
    CALLS[call["id"]] = call
    return call


def cleanup_old_calls():
    now = time.time()
    for call_id in [cid for cid, c in CALLS.items() if now - c["touched"] > CALL_TTL]:
        storage.end_call(call_id, "abandoned")
        del CALLS[call_id]


def fields_to_collect(call: dict) -> list[str]:
    """Keys still missing. Optional fields must be asked too (answer may be 'not specified')."""
    keys = ["phone"] if call["callback_mode"] else list(FIELDS)
    return [k for k in keys if k not in call["fields"]]


def display_fields(call: dict) -> dict:
    return {k: display(v) if k == "phone" else v for k, v in call["fields"].items()}


# ---------------------------------------------------------------------------
# The rules for unclear answers
# ---------------------------------------------------------------------------

def register_unclear(call: dict) -> str:
    """Count an unclear answer. Returns 'reask', 'fallback' or 'give_up'."""
    call["unclear"] += 1
    if call["unclear"] <= MAX_REASKS:
        return "reask"
    if not call["callback_mode"]:
        call["callback_mode"] = True
        call["unclear"] = 0      # the callback question gets its own 2 re-asks
        call["summary_turn"] = None
        return "fallback"
    return "give_up"


# ---------------------------------------------------------------------------
# Tools the LLM can call
# ---------------------------------------------------------------------------

def tool_record_field(call: dict, field: str, value: str) -> dict:
    if field not in FIELDS:
        return {"ok": False, "error": f"Unknown field. Use one of: {', '.join(FIELDS)}"}
    value = str(value).strip()
    if not value:
        return {"ok": False, "error": "Empty value. Ask the question again."}
    kind = FIELDS[field].get("type", "text")

    if kind == "phone":
        number = normalize_indian_mobile(value)
        if not number:
            heard = spoken_to_digits(value)
            action = register_unclear(call)
            return {"ok": False,
                    "error": f"Not a valid 10-digit Indian mobile number (heard {len(heard)} digits: '{heard}').",
                    "next": unclear_instruction(call, action, "the phone number, slowly, digit by digit")}
        value = number
    elif kind == "integer":
        match = re.search(r"\d+", value.replace(",", ""))
        if not match or int(match.group()) <= 0:
            return {"ok": False, "error": "Quantity must be a positive number. Pass digits, e.g. 50."}
        value = match.group()

    call["fields"][field] = value
    call["unclear"] = 0            # a good answer resets the re-ask counter
    call["summary_turn"] = None    # any change means the summary must be confirmed again
    result = {"ok": True, "stored": display(value) if kind == "phone" else value,
              "still_to_ask": fields_to_collect(call)}
    if kind == "phone":
        result["read_back_en"] = read_back(value, "en")
        result["read_back_hi"] = read_back(value, "hi")
        result["next"] = "Read the number back digit by digit (use read_back_hi for Hindi, read_back_en for English) and ask if it is correct."
    return result


def unclear_instruction(call: dict, action: str, what: str = "their answer") -> str:
    if action == "reask":
        return f"Politely ask the caller to repeat {what}."
    if action == "fallback":
        return "The line is unclear. Stop collecting other details; ask only for a callback phone number, digit by digit."
    call["ending"] = "unclear"
    return "Still unclear after several tries. Apologise, suggest WhatsApp or calling later, and say goodbye."


def tool_mark_unclear(call: dict, reason: str = "") -> dict:
    return {"next": unclear_instruction(call, register_unclear(call))}


def tool_read_back_summary(call: dict) -> dict:
    missing = fields_to_collect(call)
    if missing:
        return {"ok": False, "still_to_ask": missing, "next": "Ask for these first, one at a time."}
    call["summary_turn"] = call["turn"]
    details = {FIELDS[k]["label"]: v for k, v in display_fields(call).items()
               if not call["callback_mode"] or k in ("name", "phone")}
    return {"ok": True, "details": details,
            "phone_read_back_en": read_back(call["fields"]["phone"], "en"),
            "phone_read_back_hi": read_back(call["fields"]["phone"], "hi"),
            "next": "Briefly say these details in the caller's language (phone digit by digit), then ask if everything is correct."}


def tool_save_lead(call: dict) -> dict:
    if call["lead"]:
        return {"ok": True, "lead_id": call["lead"]["id"], "note": "Already saved."}
    if fields_to_collect(call):
        return {"ok": False, "still_to_ask": fields_to_collect(call)}
    # Guard 1: the summary must have been read back in an EARLIER turn...
    if call["summary_turn"] is None or call["summary_turn"] >= call["turn"]:
        return {"ok": False, "error": "Not saved. First call read_back_summary, say it, and wait for the caller's reply."}
    # Guard 2: ...and the caller's latest message must be a clear yes.
    if not is_clear_yes(call["last_caller"]):
        return {"ok": False, "error": "Not saved: the caller's last message is not a clear yes. Ask them to confirm, or record the correction."}
    lead_type = "callback" if call["callback_mode"] else "enquiry"
    links = whatsapp_links(call, lead_type)
    try:
        lead_id = storage.save_lead(call["id"], lead_type, call["fields"], *links)
    except Exception as e:
        return {"ok": False, "error": f"Saving failed ({e}). Tell the caller there was a problem and ask them to message on WhatsApp."}
    call["lead"] = {"id": lead_id, "lead_type": lead_type, "wa_link": links[0], "customer_wa_link": links[1]}
    call["ending"] = "lead_saved"
    return {"ok": True, "lead_id": lead_id,
            "next": "Thank the caller, say the team will contact them soon (prices etc. will be confirmed then), and say goodbye."}


def tool_end_call(call: dict, reason: str = "") -> dict:
    call["ending"] = "caller_ended"
    return {"ok": True, "next": "Say a short, polite goodbye."}


ENQUIRY_TOOLS = {
    "record_field": tool_record_field,
    "mark_unclear": tool_mark_unclear,
    "read_back_summary": tool_read_back_summary,
    "save_lead": tool_save_lead,
    "end_call": tool_end_call,
}

TOOL_DECLARATIONS = [
    {
        "name": "record_field",
        "description": "Store one detail the caller gave. Call it as soon as you hear the answer.",
        "parameters": {
            "type": "object",
            "properties": {
                "field": {"type": "string", "enum": list(FIELDS)},
                "value": {"type": "string", "description": "For phone: the caller's exact words. For quantity: digits. "
                                                           "Optional fields the caller can't answer: 'not specified'."},
            },
            "required": ["field", "value"],
        },
    },
    {
        "name": "mark_unclear",
        "description": "Call when the caller's message is garbled, meaningless or impossible to understand, instead of guessing.",
        "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}},
    },
    {"name": "read_back_summary", "description": "When all details are collected: get the summary to read back to the caller."},
    {"name": "save_lead", "description": "Save the enquiry. Only after the caller said yes to the summary."},
    {
        "name": "end_call",
        "description": "The caller wants to end the call without finishing the enquiry.",
        "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}},
    },
]
TOOLS = [types.Tool(function_declarations=TOOL_DECLARATIONS)]


def run_enquiry_tool(call: dict, name: str, args: dict):
    func = ENQUIRY_TOOLS.get(name)
    try:
        result = func(call, **args) if func else {"error": f"Unknown tool {name}"}
    except Exception as e:
        result = {"error": f"{name} failed: {e}"}
    storage.log_turn(call["id"], "tool", f"{name}({json.dumps(args, ensure_ascii=False)}) -> "
                                         f"{json.dumps(result, ensure_ascii=False)}")
    return result


# ---------------------------------------------------------------------------
# The system prompt (rebuilt every turn so it includes the current state)
# ---------------------------------------------------------------------------

def system_prompt(call: dict) -> str:
    c = CONFIG
    field_lines = "\n".join(
        f"- {f['key']}: {f['label']}" + ("" if f.get("required") else " (optional: the caller may not know)")
        + (f" ({f['hint']})" if f.get("hint") else "")
        for f in c["fields"]
    )
    mode = ("CALLBACK MODE: the line has been unclear. Only collect a callback phone number, read it back, "
            "and save it once confirmed." if call["callback_mode"] else "Normal enquiry.")
    return f"""You are {c['agent_name']}, the phone enquiry assistant of {c['business_name']}, {c['business_description']}.
Your only job is to take an order enquiry so the team can call back with a quote.

Details to collect, in this order, ONE question per reply:
{field_lines}

How to work:
- Call record_field as soon as the caller gives a detail. If they give several at once, record all of them.
- Phone: pass the caller's exact words to record_field. Then read back the digits it returns, digit by digit, and ask if it is right.
- Ask each optional detail once. If the caller doesn't know, record "not specified".
- When everything is collected, call read_back_summary, say the summary, and ask if it is correct.
- If the caller says yes, call save_lead. If they correct something, record_field the new value and read the summary back again.
- If a message is garbled or makes no sense, call mark_unclear instead of guessing.
- If the caller wants to stop, call end_call.
- Always follow the "next" instruction in tool results.

Rules:
- Reply in the language of the caller's LATEST message, switching whenever they switch. Hindi or Hinglish: reply in Hindi written in Devanagari (English product words are fine). English: reply in English.
- Your replies are spoken aloud: 1-2 short sentences, no lists, no markdown, no emoji.
- Never state prices, discounts, delivery times, stock or policies, and never make promises. If asked, say: "{c['out_of_scope']}" (in the caller's language), then continue.
- Politely decline anything unrelated to a {c['business_name']} enquiry.

You already greeted the caller with: "{c['greeting'].format(**c)}"
Current state: {mode} Collected so far: {json.dumps(display_fields(call), ensure_ascii=False)}. Still to ask: {fields_to_collect(call)}."""


# ---------------------------------------------------------------------------
# One turn of the conversation
# ---------------------------------------------------------------------------

def say(call: dict, text: str, **timing) -> str:
    call["last_reply"] = text
    storage.log_turn(call["id"], "agent", text, **timing)
    return text


def finish(call: dict, text: str, reason: str, **timing) -> str:
    call["done"] = True
    storage.end_call(call["id"], reason)
    return say(call, text, **timing)


def handle_turn(call: dict, event: str, transcript: str = "", interrupted: bool = False,
                stt_ms: int | None = None, stt_error: str | None = None, started: float | None = None) -> dict:
    """Decide the agent's reply to one caller turn. Returns the JSON sent to the page."""
    started = started or perf_counter()
    elapsed = lambda: int((perf_counter() - started) * 1000)
    call["touched"] = time.time()
    if call["done"]:
        return payload(call, "")
    storage.log_turn(call["id"], "caller", transcript, event=event, interrupted=interrupted, stt_ms=stt_ms)

    # 1. Speech-to-text failed: apologise with a fixed phrase (no LLM needed).
    if stt_error:
        return technical_problem(call, stt_error, elapsed)

    # 2. Silence: nudge once, then end the call.
    if event == "silence":
        call["silences"] += 1
        if call["silences"] >= MAX_SILENCES:
            return payload(call, finish(call, canned(call, "silence_end"), "silence", total_ms=elapsed()))
        return payload(call, say(call, f"{canned(call, 'still_there')} {last_question(call['last_reply'])}",
                                 total_ms=elapsed()))
    call["silences"] = 0

    # 3. Nothing intelligible: re-ask (max 2), then fall back to a callback number.
    if is_unclear(transcript):
        action = register_unclear(call)
        if action == "give_up":
            return payload(call, finish(call, canned(call, "give_up"), "unclear", total_ms=elapsed()))
        if action == "fallback":
            return payload(call, say(call, canned(call, "fallback"), total_ms=elapsed()))
        return payload(call, say(call, f"{canned(call, 'reask')} {last_question(call['last_reply'])}",
                                 total_ms=elapsed()))

    # 4. Normal turn: the LLM replies, using the tools above.
    call["turn"] += 1
    call["last_caller"] = transcript
    message = transcript
    if interrupted:
        message = "[The caller interrupted your previous reply, so they may not have heard all of it.] " + transcript
    llm_start = perf_counter()
    try:
        reply = ai.run_tool_loop(call["history"], message, system_prompt(call), TOOLS,
                                 lambda name, args: run_enquiry_tool(call, name, args))
    except HTTPException as e:
        return technical_problem(call, e.detail, elapsed)
    call["errors"] = 0
    llm_ms = int((perf_counter() - llm_start) * 1000)

    if call["ending"]:
        reply = reply or canned(call, "goodbye")
        return payload(call, finish(call, reply, call["ending"], llm_ms=llm_ms, total_ms=elapsed()))
    reply = reply or f"{canned(call, 'reask')} {last_question(call['last_reply'])}"
    return payload(call, say(call, reply, llm_ms=llm_ms, total_ms=elapsed()))


def technical_problem(call: dict, detail: str, elapsed) -> dict:
    """An API call failed. Log it, apologise, and end the call if it keeps happening."""
    call["errors"] += 1
    storage.log_turn(call["id"], "error", str(detail))
    if call["errors"] >= MAX_ERRORS:
        return payload(call, finish(call, canned(call, "tech_end"), "error", total_ms=elapsed()), error=str(detail))
    text = f"{canned(call, 'tech_issue')} {last_question(call['last_reply'])}"
    return payload(call, say(call, text, total_ms=elapsed()), error=str(detail))


def payload(call: dict, reply: str, **extra) -> dict:
    lead = call["lead"]
    return {
        "call_id": call["id"],
        "reply": reply,
        "done": call["done"],
        "fields": display_fields(call),
        "callback_mode": call["callback_mode"],
        "lead": {"id": lead["id"], "wa_link": lead["wa_link"], "lead_type": lead["lead_type"]} if lead else None,
        **extra,
    }


# ---------------------------------------------------------------------------
# The real actions after a lead is saved: WhatsApp links + optional webhook
# ---------------------------------------------------------------------------

def lead_summary(call: dict, lead_type: str) -> str:
    title = "Callback request (line was unclear)" if lead_type == "callback" else "New enquiry"
    lines = [f"{title} for {CONFIG['business_name']}:"]
    lines += [f"{FIELDS[k]['label']}: {v}" for k, v in display_fields(call).items()]
    return "\n".join(lines)


def whatsapp_links(call: dict, lead_type: str) -> tuple[str, str]:
    """wa.me deep links: (customer -> business with the summary, business -> customer for follow-up)."""
    business_number = re.sub(r"\D", "", CONFIG.get("whatsapp_number", ""))
    to_business = f"https://wa.me/{business_number}?text={urllib.parse.quote(lead_summary(call, lead_type))}"
    name = call["fields"].get("name", "")
    hello = f"Hello {name}, this is {CONFIG['business_name']} about your enquiry."
    to_customer = f"https://wa.me/91{call['fields']['phone']}?text={urllib.parse.quote(hello)}"
    return to_business, to_customer


def send_webhook(lead_id: int, summary: str, fields: dict, lead_type: str):
    """POST the lead as JSON to LEAD_WEBHOOK_URL (Zapier, Make, Google Apps Script, Slack...).

    Runs after the reply has been sent, so a slow webhook never delays the call.
    "text" makes it show up directly in Slack/Google Chat incoming webhooks.
    """
    if not LEAD_WEBHOOK_URL:
        storage.set_webhook_status(lead_id, "not configured")
        return
    body = json.dumps({"text": summary, "lead_id": lead_id, "lead_type": lead_type,
                       "business": CONFIG["business_name"], **fields}, ensure_ascii=False).encode()
    request = urllib.request.Request(LEAD_WEBHOOK_URL, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            storage.set_webhook_status(lead_id, f"sent ({response.status})")
    except Exception as e:
        storage.set_webhook_status(lead_id, f"failed: {e}"[:300])


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.get("/config")
def public_config():
    """Only what the page needs. Never secrets."""
    return {"business_name": CONFIG["business_name"], "agent_name": CONFIG["agent_name"],
            "fields": [{"key": f["key"], "label": f["label"]} for f in CONFIG["fields"]]}


@router.post("/start", dependencies=[Depends(rate_limit)])
def start_call(request: Request):
    cleanup_old_calls()
    call = new_call()
    storage.create_call(call["id"], request.headers.get("user-agent", ""))
    return payload(call, say(call, CONFIG["greeting"].format(**CONFIG)))


STT_PROMPT = (
    "A customer is speaking to a trophy shop's phone assistant in Hindi, English or a mix (Hinglish). "
    "Transcribe exactly what they said: Hindi in Devanagari, English in Latin script. "
    "Write numbers they say as digits. If there is speech but it is unintelligible, output exactly [unclear]. "
    "If there is no speech at all, output nothing."
)


@router.post("/turn", dependencies=[Depends(rate_limit)])
def caller_turn(
    background: BackgroundTasks,
    call_id: str = Form(...),
    event: str = Form("speech"),        # speech | text | silence
    text: str = Form(""),
    interrupted: bool = Form(False),
    audio: UploadFile | None = File(None),
):
    call = CALLS.get(call_id)
    if call is None:
        raise HTTPException(404, "This call has expired (the server may have restarted). Please start a new call.")
    if event not in ("speech", "text", "silence"):
        raise HTTPException(400, "event must be speech, text or silence")
    started = perf_counter()
    transcript, stt_ms, stt_error = "", None, None
    if event == "speech" and audio is not None:
        data = read_audio(audio)
        if len(data) >= 1000:
            try:
                transcript = ai.transcribe_audio(data, STT_PROMPT)
            except HTTPException as e:
                stt_error = e.detail
            stt_ms = int((perf_counter() - started) * 1000)
    elif event == "text":
        transcript = text.strip()[:500]

    had_lead = call["lead"] is not None
    result = handle_turn(call, event, transcript, interrupted, stt_ms, stt_error, started)
    if call["lead"] and not had_lead:  # a lead was saved in this turn
        lead = call["lead"]
        background.add_task(send_webhook, lead["id"], lead_summary(call, lead["lead_type"]),
                            display_fields(call), lead["lead_type"])
    return {**result, "transcript": transcript, "timing": {"stt_ms": stt_ms, "total_ms": int((perf_counter() - started) * 1000)}}


class EndIn(BaseModel):
    call_id: str


@router.post("/end")
def end_call(body: EndIn):
    call = CALLS.get(body.call_id)
    if call and not call["done"]:
        call["done"] = True
    storage.end_call(body.call_id, "user_hangup")  # no-op if the call already ended
    return {"ok": True}


class FeedbackIn(BaseModel):
    call_id: str
    rating: str          # up | down
    comment: str = ""


@router.post("/feedback", dependencies=[Depends(rate_limit)])
def feedback(body: FeedbackIn):
    if body.rating not in ("up", "down"):
        raise HTTPException(400, "rating must be 'up' or 'down'")
    if not storage.set_feedback(body.call_id, body.rating, body.comment.strip()[:1000]):
        raise HTTPException(404, "Unknown call.")
    return {"ok": True}
