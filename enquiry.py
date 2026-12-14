"""Enquiry mode: a voice agent that takes order enquiries for the business in
config/business.json (Delta Trophies by default).

Endpoints (all under /enquiry):
  GET  /config    business name, field labels, hints, privacy note for the page
  POST /start     start a call; returns the greeting (no LLM call, so it's instant)
  POST /turn      one caller turn in (audio, typed text or "silence"); the reply
                  streams back as NDJSON events: transcript, sentence..., done
  POST /timing    the browser reports its side of the turn's timings
  POST /end       caller hung up
  POST /feedback  thumbs up/down + comment, stored with the call

Who decides what:
  - The LLM understands the caller, extracts details (via tools) and words
    ordinary questions. ONE streaming Gemini call per turn.
  - This file says the things that must be exactly right, from the config, with
    no second LLM call: phone read-back digit by digit, the summary, the next
    question when the model said nothing, re-asks and fallbacks.
  - Code rules the LLM can't break: phone validation, max 2 re-asks then a
    callback number, save only after a read-back AND a clear "yes", no money
    amounts the caller didn't say, caps on call length.
"""

import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request
import uuid
from time import perf_counter

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from google.genai import types
from pydantic import BaseModel

import ai
import storage
from guards import daily_call_limit, invented_amounts, rate_limit, read_audio
from phone import display, normalize_indian_mobile, read_back, spoken_to_digits

CONFIG_PATH = os.getenv("BUSINESS_CONFIG", "config/business.json")
with open(CONFIG_PATH, encoding="utf-8") as f:
    CONFIG = json.load(f)
FIELDS = {field["key"]: field for field in CONFIG["fields"]}
assert "phone" in FIELDS, "config/business.json must have a field with key 'phone'"

LEAD_WEBHOOK_URL = os.getenv("LEAD_WEBHOOK_URL", "")
ENQUIRY_MODEL = os.getenv("ENQUIRY_MODEL", ai.GEMINI_MODEL)  # can be a faster model than other modes
HISTORY_TURNS = int(os.getenv("ENQUIRY_HISTORY_TURNS", "6"))  # caller turns of history sent to the LLM
MAX_OUTPUT_TOKENS = 1024  # caps cost per reply (replies are 1-2 sentences anyway)
MAX_REASKS = 2  # unclear answers: re-ask this many times, then ask for a callback number
MAX_SILENCES = 2  # 1st silence: "are you still there?", 2nd: end the call
MAX_ERRORS = 3  # technical failures in a row before ending the call
MAX_TURNS = int(os.getenv("CALL_MAX_TURNS", "30"))  # caps cost per call
MAX_CALL_SECONDS = int(os.getenv("CALL_MAX_MINUTES", "10")) * 60
CALL_TTL = 60 * 60  # forget in-memory calls idle for an hour
PHONE_SILENCE_MS = 1400  # callers pause while saying numbers: wait longer before ending their turn

router = APIRouter(prefix="/enquiry")

# ---------------------------------------------------------------------------
# Fixed phrases, said without the LLM. Picked in the caller's language.
# ---------------------------------------------------------------------------

CANNED = {
    "reask": {"en": "Sorry, I couldn't hear that clearly.", "hi": "माफ़ कीजिए, आवाज़ साफ़ नहीं आई।"},
    "phone_retry": {
        "en": "Sorry, I didn't get the full number. Could you say it again, slowly, digit by digit?",
        "hi": "माफ़ कीजिए, पूरा नंबर नहीं मिला। कृपया धीरे-धीरे, एक-एक अंक करके दोबारा बताइए।",
    },
    "fallback": {
        "en": "The line isn't very clear. Could you just tell me a phone number, slowly, digit by digit? Our team will call you back.",
        "hi": "लाइन साफ़ नहीं है। कृपया अपना फ़ोन नंबर धीरे-धीरे, एक-एक अंक करके बताइए, हमारी टीम आपको वापस कॉल करेगी।",
    },
    "give_up": {
        "en": "I'm sorry, I still can't hear you clearly. Please message us on WhatsApp or try again later. Goodbye!",
        "hi": "माफ़ कीजिए, आवाज़ अब भी साफ़ नहीं आ रही। कृपया हमें WhatsApp पर मैसेज करें या थोड़ी देर बाद कॉल करें। धन्यवाद!",
    },
    "confirm_again": {
        "en": "Shall I save these details? Please say yes, or tell me what to change.",
        "hi": "क्या मैं ये जानकारी सेव कर दूँ? हाँ बोलिए, या बताइए क्या बदलना है।",
    },
    "saved": {
        "en": "Thank you! Our team will call you soon with the quote. Goodbye!",
        "hi": "धन्यवाद! हमारी टीम जल्द ही आपको कोटेशन के लिए कॉल करेगी।",
    },
    "goodbye": {"en": "Thank you for calling. Goodbye!", "hi": "कॉल करने के लिए धन्यवाद!"},
    "still_there": {"en": "Are you still there?", "hi": "क्या आप लाइन पर हैं?"},
    "silence_end": {
        "en": "I can't hear anything, so I'll end the call now. Please call again any time. Goodbye!",
        "hi": "मुझे कुछ सुनाई नहीं दे रहा, इसलिए मैं कॉल बंद कर रही हूँ। कभी भी दोबारा कॉल करें। धन्यवाद!",
    },
    "tech_issue": {"en": "Sorry, I had a technical problem.", "hi": "माफ़ कीजिए, कुछ तकनीकी दिक्कत हुई।"},
    "tech_end": {
        "en": "Sorry, we're having technical problems. Please message us on WhatsApp or try again later.",
        "hi": "माफ़ कीजिए, अभी तकनीकी दिक्कत है। कृपया WhatsApp पर मैसेज करें या थोड़ी देर बाद कोशिश करें।",
    },
    "too_long": {
        "en": "I'll stop here. Our team will follow up using the details you shared. Goodbye!",
        "hi": "मैं यहीं रोकती हूँ। आपने जो जानकारी दी है, उससे हमारी टीम आपसे संपर्क करेगी। धन्यवाद!",
    },
}

# Common Hindi words written in Roman letters ("mujhe 20 trophies chahiye") = Hinglish.
HINGLISH_WORDS = {
    "hai",
    "hain",
    "mujhe",
    "mera",
    "meri",
    "mere",
    "chahiye",
    "haan",
    "han",
    "nahi",
    "nahin",
    "ji",
    "ke",
    "liye",
    "ka",
    "ki",
    "kya",
    "aur",
    "bhi",
    "hoon",
    "hu",
    "kuch",
    "sab",
    "theek",
    "sahi",
    "bilkul",
    "karna",
    "karo",
    "dena",
    "tak",
    "wala",
    "wali",
    "tareekh",
    "abhi",
    "kitne",
    "mein",
    "main",
    "likhna",
    "likhwana",
    "bol",
    "raha",
    "rahi",
    "hum",
    "humein",
    "aap",
    "apna",
    "naam",
    "number",
    "agle",
    "hafte",
    "tha",
    "thi",
    "lekin",
    "par",
    "toh",
    "to",
    "chahte",
    "chahti",
}
ENGLISH_WORDS = {
    "the",
    "is",
    "my",
    "i",
    "need",
    "want",
    "it",
    "for",
    "a",
    "an",
    "and",
    "we",
    "our",
    "you",
    "please",
    "yes",
    "no",
    "what",
    "how",
    "this",
    "that",
    "of",
    "on",
    "by",
    "with",
    "would",
    "like",
    "have",
    "do",
    "can",
    "am",
    "are",
    "will",
    "around",
    "about",
    "each",
    "everything",
    "correct",
}


def lang_of(text: str) -> str:
    """'hi' if the text contains Devanagari, else 'en'."""
    return "hi" if re.search(r"[ऀ-ॿ]", text or "") else "en"


def caller_lang(text: str, current: str = "en") -> str:
    """The caller's language: Devanagari -> 'hi'; Roman text -> whichever of Hinglish/English
    words it has more of. Unclear (e.g. "budget 800 per piece") -> stay in the current language."""
    if lang_of(text) == "hi":
        return "hi"
    words = re.findall(r"[a-z]+", (text or "").lower())
    hindi = sum(w in HINGLISH_WORDS for w in words)
    english = sum(w in ENGLISH_WORDS for w in words)
    if hindi == english:
        return current
    return "hi" if hindi > english else "en"


def last_question(text: str) -> str:
    """The last question in the agent's previous reply, to repeat it after a re-ask."""
    sentences = split_sentences(text)
    questions = [s for s in sentences if s.endswith("?")]
    return questions[-1] if questions else (sentences[-1] if sentences else "")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.findall(r"[^.!?।]+[.!?।]*", text or "") if s.strip()]


def pop_sentences(buffer: str) -> tuple[list[str], str]:
    """Complete sentences from the front of a streaming buffer, and the unfinished rest.

    A sentence is complete when its punctuation is followed by a space, or when a
    streamed chunk ends right after it (don't wait for the next chunk to start speaking).
    """
    done = []
    while match := re.search(r"[.!?।](\s+|$)", buffer):
        done.append(buffer[: match.start() + 1].strip())
        buffer = buffer[match.end() :]
    return [s for s in done if s], buffer


# Words that count as a clear "yes" / "no" when confirming the summary.
YES_WORDS = {
    "yes",
    "yeah",
    "yep",
    "yup",
    "ok",
    "okay",
    "correct",
    "right",
    "sure",
    "confirm",
    "confirmed",
    "perfect",
    "fine",
    "haan",
    "han",
    "ha",
    "haa",
    "haanji",
    "hanji",
    "ji",
    "jee",
    "theek",
    "thik",
    "sahi",
    "bilkul",
    "हाँ",
    "हां",
    "हा",
    "जी",
    "हाँजी",
    "हांजी",
    "सही",
    "ठीक",
    "बिल्कुल",
    "बिलकुल",
}
NO_WORDS = {
    "no",
    "not",
    "nope",
    "wrong",
    "change",
    "incorrect",
    "nahi",
    "nahin",
    "nai",
    "galat",
    "badlo",
    "wait",
    "नहीं",
    "नही",
    "गलत",
    "ग़लत",
    "बदलो",
    "बदलिए",
}


def is_clear_yes(text: str) -> bool:
    words = set(re.split(r"[\s,.!?।']+", (text or "").lower()))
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
        "started": time.time(),
        "lock": threading.Lock(),  # one turn at a time per call
        "history": [],  # Gemini conversation (trimmed to the last HISTORY_TURNS caller turns)
        "fields": {},  # collected details, e.g. {"name": "Ravi", "phone": "9876543210"}
        "seq": 0,  # every /turn request, for timings
        "turn": 0,  # caller turns sent to the LLM
        "said": "",  # everything the caller said (amounts in it may be repeated back)
        "unclear": 0,  # unclear answers since the last good one
        "silences": 0,  # silences in a row
        "errors": 0,  # technical failures in a row
        "callback_mode": False,  # line was unclear: only collect a callback number
        "summary_turn": None,  # turn when the summary was read back (None = not read / changed since)
        "awaiting": None,  # "phone" or "summary": we just read it back and asked "is that correct?"
        "last_reply": "",
        "last_caller": "",
        "ending": None,  # set when the call should end after this reply (the reason)
        "done": False,
        "lead": None,
        "touched": time.time(),
    }
    CALLS[call["id"]] = call
    return call


def cleanup_old_calls():
    now = time.time()
    for call_id in [cid for cid, c in CALLS.items() if now - c["touched"] > CALL_TTL]:
        if not CALLS[call_id]["done"]:
            finish(CALLS[call_id], "abandoned")
        del CALLS[call_id]


def fields_to_collect(call: dict) -> list[str]:
    """Keys still missing. Optional fields must be asked too (answer may be 'not specified')."""
    keys = ["phone"] if call["callback_mode"] else list(FIELDS)
    return [k for k in keys if k not in call["fields"]]


def display_fields(call: dict) -> dict:
    return {k: display(v) if k == "phone" else v for k, v in call["fields"].items()}


def register_unclear(call: dict) -> str:
    """Count an unclear answer. Returns 'reask', 'fallback' or 'give_up'."""
    call["unclear"] += 1
    if call["unclear"] <= MAX_REASKS:
        return "reask"
    if not call["callback_mode"]:
        call["callback_mode"] = True
        call["unclear"] = 0  # the callback question gets its own 2 re-asks
        call["summary_turn"] = None
        return "fallback"
    call["ending"] = "unclear"
    return "give_up"


# ---------------------------------------------------------------------------
# What the server says itself (exact, instant, no LLM)
# ---------------------------------------------------------------------------


def phone_confirm_text(number: str, lang: str) -> str:
    if lang == "hi":
        return f"आपका नंबर है: {read_back(number, 'hi')}। क्या यह सही है?"
    return f"I have your number as {read_back(number, 'en')}. Is that correct?"


def summary_text(call: dict, lang: str) -> str:
    keys = [k for k in FIELDS if k in call["fields"] and (not call["callback_mode"] or k in ("name", "phone"))]
    items = []
    for k in keys:
        label = FIELDS[k].get("label_hi", FIELDS[k]["label"]) if lang == "hi" else FIELDS[k]["label"]
        value = read_back(call["fields"][k], lang) if k == "phone" else call["fields"][k]
        items.append(f"{label}: {value}")
    if lang == "hi":
        return "एक बार दोहरा देती हूँ। " + "; ".join(items) + "। क्या सब सही है?"
    return "Let me read that back. " + "; ".join(items) + ". Is everything correct?"


def compose(call: dict, key: str, lang: str) -> str:
    if key == "phone_confirm":
        call["awaiting"] = "phone"
        return phone_confirm_text(call["fields"]["phone"], lang)
    if key == "summary":
        call["summary_turn"] = call["turn"]  # remember: the caller's NEXT message may confirm it
        call["awaiting"] = "summary"
        return summary_text(call, lang)
    if key == "next":  # the next missing question, or the summary when nothing is missing
        missing = fields_to_collect(call)
        return compose(call, f"ask:{missing[0]}" if missing else "summary", lang)
    if key.startswith("ask:"):
        return FIELDS[key[4:]].get(f"ask_{lang}") or FIELDS[key[4:]]["ask_en"]
    if key in ("reask", "still_there", "tech_issue"):  # apology + repeat the question we were waiting on
        return f"{CANNED[key][lang]} {last_question(call['last_reply'])}"
    return CANNED[key][lang]


# Lines that must be said even if the model also wrote something, most important first.
MUST_SAY = ("tech_end", "give_up", "fallback", "summary", "phone_confirm", "phone_retry", "confirm_again")


def after_tools(call: dict, says: list[str], lang: str, model_spoke: bool) -> str:
    """Decide the server's line after the tools ran (or '' if the model's own words are enough)."""
    for key in MUST_SAY:
        if key in says:
            return compose(call, key, lang)
    asks = [k for k in says if k.startswith("ask:")]
    if asks:
        return compose(call, asks[0], lang)
    if model_spoke:
        return ""
    for key in ("saved", "goodbye", "reask"):
        if key in says:
            return compose(call, key, lang)
    return compose(call, "next", lang)


# ---------------------------------------------------------------------------
# Tools the LLM can call. Each returns a result for the model, and optionally
# "say": which of the server's own lines should be spoken (see compose()).
# ---------------------------------------------------------------------------


def tool_record_field(call: dict, field: str, value: str) -> dict:
    if field not in FIELDS:
        return {"ok": False, "error": f"Unknown field. Use one of: {', '.join(FIELDS)}"}
    value = str(value).strip()
    if not value:
        return {"ok": False, "error": "Empty value.", "say": f"ask:{field}"}
    kind = FIELDS[field].get("type", "text")

    if kind == "phone":
        number = normalize_indian_mobile(value)
        if not number:
            heard = spoken_to_digits(value)
            action = register_unclear(call)
            return {
                "ok": False,
                "error": f"Not a valid 10-digit Indian mobile number (heard {len(heard)} digits: '{heard}').",
                "say": {"reask": "phone_retry", "fallback": "fallback", "give_up": "give_up"}[action],
            }
        value = number
    elif kind == "integer":
        match = re.search(r"\d+", value.replace(",", ""))
        if not match or int(match.group()) <= 0:
            return {"ok": False, "error": "Quantity must be a positive number.", "say": f"ask:{field}"}
        value = match.group()

    call["fields"][field] = value
    call["awaiting"] = None
    call["unclear"] = 0  # a good answer resets the re-ask counter
    call["summary_turn"] = None  # any change means the summary must be confirmed again
    result = {
        "ok": True,
        "stored": display(value) if kind == "phone" else value,
        "still_to_ask": fields_to_collect(call),
    }
    if kind == "phone":
        result["say"] = "phone_confirm"  # read back digit by digit, by the server
    return result


def tool_mark_unclear(call: dict, reason: str = "") -> dict:
    action = register_unclear(call)
    return {"ok": True, "action": action, "say": action}


def tool_read_back_summary(call: dict) -> dict:
    missing = fields_to_collect(call)
    if missing:
        return {"ok": False, "still_to_ask": missing}
    return {"ok": True, "say": "summary"}


def tool_save_lead(call: dict) -> dict:
    if call["lead"]:
        return {"ok": True, "lead_id": call["lead"]["id"], "note": "Already saved.", "say": "saved"}
    if fields_to_collect(call):
        return {"ok": False, "still_to_ask": fields_to_collect(call)}
    # Guard 1: the summary must have been read back in an EARLIER turn...
    if call["summary_turn"] is None or call["summary_turn"] >= call["turn"]:
        return {"ok": False, "error": "Read the summary back first.", "say": "summary"}
    # Guard 2: ...and the caller's latest message must be a clear yes.
    if not is_clear_yes(call["last_caller"]):
        return {"ok": False, "error": "The caller has not clearly said yes.", "say": "confirm_again"}
    try:
        save_lead_record(call, "callback" if call["callback_mode"] else "enquiry")
    except Exception as e:
        return {"ok": False, "error": f"Saving failed ({e})", "say": "tech_end"}
    call["ending"] = "lead_saved"
    return {"ok": True, "lead_id": call["lead"]["id"], "say": "saved"}


def tool_end_call(call: dict, reason: str = "") -> dict:
    call["ending"] = "caller_ended"
    return {"ok": True, "say": "goodbye"}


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
        "description": "Store one detail the caller gave.",
        "parameters": {
            "type": "object",
            "properties": {
                "field": {"type": "string", "enum": list(FIELDS)},
                "value": {
                    "type": "string",
                    "description": "Phone: the caller's exact words. Quantity: digits. "
                    "Optional detail the caller doesn't know: 'not specified'.",
                },
            },
            "required": ["field", "value"],
        },
    },
    {
        "name": "mark_unclear",
        "description": "The caller's message is garbled or makes no sense.",
        "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}},
    },
    {
        "name": "read_back_summary",
        "description": "Everything is collected: the system reads the summary to the caller.",
    },
    {"name": "save_lead", "description": "The caller said yes to the summary: save the enquiry."},
    {
        "name": "end_call",
        "description": "The caller wants to stop without finishing.",
        "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}},
    },
]
TOOLS = [types.Tool(function_declarations=TOOL_DECLARATIONS)]


def run_enquiry_tool(call: dict, name: str, args: dict) -> dict:
    func = ENQUIRY_TOOLS.get(name)
    try:
        result = func(call, **args) if func else {"ok": False, "error": f"Unknown tool {name}"}
    except Exception as e:
        result = {"ok": False, "error": f"{name} failed: {e}"}
    storage.log_turn(
        call["id"],
        "tool",
        f"{name}({json.dumps(args, ensure_ascii=False)}) -> {json.dumps(result, ensure_ascii=False)}",
    )
    return result


# ---------------------------------------------------------------------------
# The system prompt: short (fewer tokens = faster), rebuilt every turn with the state
# ---------------------------------------------------------------------------


def system_prompt(call: dict) -> str:
    c = CONFIG
    fields = "; ".join(
        f"{f['key']}" + ("" if f.get("required") else " (optional)") + (f" ({f['hint']})" if f.get("hint") else "")
        for f in c["fields"]
    )
    mode = "CALLBACK MODE (line unclear): collect only a phone number." if call["callback_mode"] else ""
    return f"""You are {c["agent_name"]}, phone assistant of {c["business_name"]}, {c["business_description"]}. Take an order enquiry so the team can call back with a quote.
Collect, in order: {fields}.
- Call record_field for every detail you hear (several at once is fine). Phone: the caller's exact words. Quantity: digits. Optional details the caller doesn't know: "not specified".
- After record_field, write your next short question in the same response, EXCEPT after recording the phone number: then write nothing (the system reads it back).
- When nothing is missing, call read_back_summary and write nothing. If the caller then says yes, call save_lead and write nothing. A correction: record_field again.
- Garbled message: mark_unclear. Caller wants to stop: end_call.
- Reply in the caller's latest language: Hindi or Hinglish -> Hindi in Devanagari; English -> English.
- 1-2 short spoken sentences, at most one question. No lists, markdown or emoji.
- Never state prices, discounts, delivery dates, stock or policies. If asked: "{c["out_of_scope"]}" (in the caller's language).
- Politely decline anything unrelated to {c["business_name"]}.
{mode}
Collected: {json.dumps(display_fields(call), ensure_ascii=False)}. Still to ask: {fields_to_collect(call)}.
Your next question must be about: {(fields_to_collect(call) or ["nothing: call read_back_summary"])[0]}."""


def trim_history(history: list, keep: int):
    """Keep only the last `keep` caller turns (the system prompt carries the collected details)."""
    starts = [i for i, c in enumerate(history) if c.role == "user" and c.parts and c.parts[0].text is not None]
    if len(starts) > keep:
        del history[: starts[-keep]]


def guard_sentence(call: dict, sentence: str) -> str:
    """Replace a sentence that names a money amount the caller never said."""
    invented = invented_amounts(sentence, call["said"] + " " + " ".join(call["fields"].values()))
    if not invented:
        return sentence
    storage.log_turn(call["id"], "error", f"price guard removed: {sentence}")
    return CONFIG["out_of_scope_hi"] if lang_of(sentence) == "hi" else CONFIG["out_of_scope"]


# ---------------------------------------------------------------------------
# One turn. A generator of events: {"type": "sentence", "text": ...} as soon as
# each sentence is ready, then {"type": "done", ...} with the call's state.
# ---------------------------------------------------------------------------


def emit(text: str):
    for sentence in split_sentences(text):
        yield {"type": "sentence", "text": sentence}
    return text


def turn_events(
    call: dict,
    event: str,
    transcript: str = "",
    interrupted: bool = False,
    stt_ms: int | None = None,
    stt_error: str | None = None,
    started: float | None = None,
):
    started = started or perf_counter()
    call["touched"] = time.time()
    call["seq"] += 1
    timing = {"kind": "fixed", "stt_ms": stt_ms}
    if call["done"]:
        yield done_event(call, "", timing)
        return
    storage.log_turn(call["id"], "caller", transcript, event=event, interrupted=interrupted, stt_ms=stt_ms)

    reply = yield from choose_reply(call, event, transcript, interrupted, stt_error, timing)

    if call["ending"] and not call["done"]:
        finish(call, call["ending"])
    timing["server_ms"] = int((perf_counter() - started) * 1000)
    call["last_reply"] = reply
    # Logging happens on the background thread: it does not delay the reply.
    storage.log_turn(call["id"], "agent", reply, llm_ms=timing.get("llm_done_ms"), total_ms=timing["server_ms"])
    storage.save_latency(call["id"], call["seq"], timing)
    print(
        f"[latency] call {call['id'][:8]} turn {call['seq']} ({timing['kind']}): stt {timing.get('stt_ms')} | "
        f"llm first token {timing.get('llm_first_token_ms')} | llm done {timing.get('llm_done_ms')} | "
        f"thinking tokens {timing.get('thought_tokens')} | "
        f"server total {timing['server_ms']} ms"
    )
    yield done_event(call, reply, timing)


def choose_reply(call, event, transcript, interrupted, stt_error, timing):
    """The order of checks for every caller turn. Returns the full reply text."""
    if stt_error:
        return (yield from technical_problem(call, stt_error))
    if call["seq"] > MAX_TURNS or time.time() - call["started"] > MAX_CALL_SECONDS:
        call["ending"] = "too_long"  # cost cap: a partial lead is still saved if we have a phone
        return (yield from emit(compose(call, "too_long", lang_of(call["last_reply"]))))
    if event == "silence":
        call["silences"] += 1
        if call["silences"] >= MAX_SILENCES:
            call["ending"] = "silence"
            return (yield from emit(compose(call, "silence_end", lang_of(call["last_reply"]))))
        return (yield from emit(compose(call, "still_there", lang_of(call["last_reply"]))))
    call["silences"] = 0
    if is_unclear(transcript):
        action = register_unclear(call)
        return (yield from emit(compose(call, action, lang_of(call["last_reply"]))))
    if call["awaiting"] and is_clear_yes(transcript) and len(transcript.split()) <= 6:
        return (yield from confirmed(call, transcript))
    return (yield from llm_reply(call, transcript, interrupted, timing))


def confirmed(call: dict, transcript: str):
    """A short clear "yes" right after a read-back: handled in code, with no LLM call.
    Faster (saves a whole Gemini round trip) and the question order can't drift."""
    awaiting, call["awaiting"] = call["awaiting"], None
    call["turn"] += 1
    call["last_caller"] = transcript
    call["said"] += " " + transcript
    lang = caller_lang(transcript, current=lang_of(call["last_reply"]))
    if awaiting == "summary":
        result = run_enquiry_tool(call, "save_lead", {})  # same guards as when the LLM calls it
        reply = compose(call, result.get("say") or "saved", lang)
    else:
        reply = compose(call, "next", lang)
    # Keep the LLM's history complete, so it knows what happened in this turn.
    call["history"] += [
        types.Content(role="user", parts=[types.Part.from_text(text=transcript)]),
        types.Content(role="model", parts=[types.Part.from_text(text=reply)]),
    ]
    return (yield from emit(reply))


def llm_reply(call, transcript, interrupted, timing):
    """One streaming Gemini call; speak sentences as they arrive; run tools; add the server's line."""
    call["turn"] += 1
    call["last_caller"] = transcript
    call["said"] += " " + transcript
    message = transcript
    if interrupted:
        message = "[The caller interrupted your previous reply, so they may not have heard all of it.] " + transcript
    history = call["history"]
    trim_history(history, HISTORY_TURNS - 1)  # -1: the turn added below is one of the N
    start_len = len(history)
    history.append(types.Content(role="user", parts=[types.Part.from_text(text=message)]))

    timing["kind"] = "llm"
    t0 = perf_counter()
    spoken, buffer, parts, calls = [], "", [], []
    try:
        for chunk in ai.gemini_stream(history, system_prompt(call), TOOLS, ENQUIRY_MODEL, MAX_OUTPUT_TOKENS):
            timing.setdefault("llm_first_token_ms", int((perf_counter() - t0) * 1000))
            if chunk.usage_metadata and chunk.usage_metadata.thoughts_token_count is not None:
                timing["thought_tokens"] = chunk.usage_metadata.thoughts_token_count  # hidden "thinking"
            content = chunk.candidates[0].content if chunk.candidates else None
            for part in content.parts if content and content.parts else []:
                parts.append(part)  # keep every part as received (they can carry "thought signatures")
                if part.function_call:
                    calls.append(part.function_call)
                elif part.text and not part.thought:
                    buffer += part.text
                    ready, buffer = pop_sentences(buffer)
                    for sentence in ready:
                        sentence = guard_sentence(call, sentence)
                        spoken.append(sentence)
                        yield {"type": "sentence", "text": sentence}
    except HTTPException as e:
        del history[start_len:]  # a half-finished turn would make the next request invalid
        return (yield from technical_problem(call, e.detail))
    if buffer.strip():
        sentence = guard_sentence(call, buffer.strip())
        spoken.append(sentence)
        yield {"type": "sentence", "text": sentence}
    timing["llm_done_ms"] = int((perf_counter() - t0) * 1000)
    call["errors"] = 0
    history.append(types.Content(role="model", parts=parts or [types.Part.from_text(text="…")]))

    model_text = " ".join(spoken)
    lang = lang_of(model_text) if model_text else caller_lang(transcript, current=lang_of(call["last_reply"]))
    if not calls:
        if model_text:
            return model_text
        return (yield from emit(compose(call, "reask", lang)))

    results = [(c, run_enquiry_tool(call, c.name, dict(c.args or {}))) for c in calls]
    history.append(
        types.Content(
            role="user",
            parts=[types.Part.from_function_response(name=c.name, id=c.id, response={"result": r}) for c, r in results],
        )
    )
    says = [r["say"] for _, r in results if r.get("say")]
    extra = after_tools(call, says, lang, model_spoke=bool(model_text))
    # A model turn after the tool results keeps the history in Gemini's expected order.
    history.append(types.Content(role="model", parts=[types.Part.from_text(text=extra or model_text or "…")]))
    if extra:
        yield from emit(extra)
    return " ".join(t for t in (model_text, extra) if t)


def technical_problem(call: dict, detail: str):
    """An API call failed. Log it, apologise, and end the call if it keeps happening."""
    call["errors"] += 1
    storage.log_turn(call["id"], "error", str(detail))
    yield {"type": "error", "message": str(detail)}
    if call["errors"] >= MAX_ERRORS:
        call["ending"] = "error"
        return (yield from emit(compose(call, "tech_end", lang_of(call["last_reply"]))))
    return (yield from emit(compose(call, "tech_issue", lang_of(call["last_reply"]))))


def finish(call: dict, reason: str):
    """End the call. If we have a valid phone number but no saved lead, save a partial one."""
    call["done"] = True
    if not call["lead"] and "phone" in call["fields"]:
        try:
            save_lead_record(call, "partial")
        except Exception as e:
            print(f"[enquiry] partial lead not saved: {e}")
    storage.end_call(call["id"], reason)


def expected_silence_ms(call: dict) -> int | None:
    """Tell the browser to wait longer for the end of speech when a phone number is coming."""
    missing = fields_to_collect(call)
    return PHONE_SILENCE_MS if missing and missing[0] == "phone" else None


def done_event(call: dict, reply: str, timing: dict) -> dict:
    lead = call["lead"]
    total = len(["phone"] if call["callback_mode"] else FIELDS)
    return {
        "type": "done",
        "call_id": call["id"],
        "turn_seq": call["seq"],
        "reply": reply,
        "done": call["done"],
        "fields": display_fields(call),
        "progress": [total - len(fields_to_collect(call)), total],
        "callback_mode": call["callback_mode"],
        "lead": {"id": lead["id"], "wa_link": lead["wa_link"], "lead_type": lead["lead_type"]} if lead else None,
        "end_silence_ms": expected_silence_ms(call),
        "timing": timing,
    }


# ---------------------------------------------------------------------------
# Saving a lead: SQLite + WhatsApp links + optional webhook
# ---------------------------------------------------------------------------

LEAD_TITLES = {
    "enquiry": "New enquiry",
    "callback": "Callback request (line was unclear)",
    "partial": "Partial enquiry (call ended before confirmation)",
}


def lead_summary(call: dict, lead_type: str) -> str:
    lines = [f"{LEAD_TITLES[lead_type]} for {CONFIG['business_name']}:"]
    lines += [f"{FIELDS[k]['label']}: {v}" for k, v in display_fields(call).items()]
    return "\n".join(lines)


def whatsapp_links(call: dict, lead_type: str) -> tuple[str, str]:
    """wa.me deep links: (customer -> business with the summary, business -> customer for follow-up)."""
    business_number = re.sub(r"\D", "", CONFIG.get("whatsapp_number", ""))
    to_business = f"https://wa.me/{business_number}?text={urllib.parse.quote(lead_summary(call, lead_type))}"
    hello = f"Hello {call['fields'].get('name', '')}, this is {CONFIG['business_name']} about your enquiry."
    to_customer = f"https://wa.me/91{call['fields']['phone']}?text={urllib.parse.quote(hello)}"
    return to_business, to_customer


def save_lead_record(call: dict, lead_type: str):
    links = whatsapp_links(call, lead_type)
    lead_id = storage.save_lead(call["id"], lead_type, call["fields"], *links)
    call["lead"] = {"id": lead_id, "lead_type": lead_type, "wa_link": links[0], "customer_wa_link": links[1]}
    # The webhook runs on its own thread, so a slow webhook never delays the call.
    threading.Thread(
        target=send_webhook, daemon=True, args=(lead_id, lead_summary(call, lead_type), display_fields(call), lead_type)
    ).start()


def send_webhook(lead_id: int, summary: str, fields: dict, lead_type: str):
    """POST the lead as JSON to LEAD_WEBHOOK_URL (Zapier, Make, Google Apps Script, Slack...).
    "text" makes it show up directly in Slack/Google Chat incoming webhooks."""
    if not LEAD_WEBHOOK_URL:
        storage.set_webhook_status(lead_id, "not configured")
        return
    body = json.dumps(
        {"text": summary, "lead_id": lead_id, "lead_type": lead_type, "business": CONFIG["business_name"], **fields},
        ensure_ascii=False,
    ).encode()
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
    return {
        "business_name": CONFIG["business_name"],
        "agent_name": CONFIG["agent_name"],
        "fields": [{"key": f["key"], "label": f["label"]} for f in CONFIG["fields"]],
        "starter_hints": CONFIG.get("starter_hints", []),
        "privacy_note": CONFIG.get("privacy_note", ""),
        "acknowledgements": CONFIG.get("acknowledgements", {}),
    }


@router.post("/start", dependencies=[Depends(rate_limit), Depends(daily_call_limit)])
def start_call(request: Request):
    cleanup_old_calls()
    call = new_call()
    storage.create_call(call["id"], request.headers.get("user-agent", ""))
    greeting = CONFIG["greeting"].format(**CONFIG)
    call["last_reply"] = greeting
    storage.log_turn(call["id"], "agent", greeting)
    event = done_event(call, greeting, {})
    event["end_silence_ms"] = None
    return event


STT_PROMPT = (
    "A customer is speaking to a trophy shop's phone assistant in Hindi, English or a mix (Hinglish). "
    "Transcribe exactly what they said, word for word. Do NOT translate: English words stay English "
    "(Latin script), Hindi words stay Hindi (Devanagari). "
    "Write numbers they say as digits. If there is speech but it is unintelligible, output exactly [unclear]. "
    "If there is no speech at all, output nothing."
)


@router.post("/turn", dependencies=[Depends(rate_limit)])
def caller_turn(
    call_id: str = Form(...),
    event: str = Form("speech"),  # speech | text | silence
    text: str = Form(""),
    interrupted: bool = Form(False),
    audio: UploadFile | None = File(None),
):
    """Streams NDJSON: one JSON object per line, sent the moment it's ready."""
    started = perf_counter()
    call = CALLS.get(call_id)
    if call is None:
        raise HTTPException(404, "This call has expired (the server may have restarted). Please start a new call.")
    if event not in ("speech", "text", "silence"):
        raise HTTPException(400, "event must be speech, text or silence")
    data = read_audio(audio) if event == "speech" and audio is not None else b""  # read before streaming starts
    if not call["lock"].acquire(blocking=False):
        raise HTTPException(409, "The previous answer is still being processed.")

    def events():
        try:
            transcript, stt_ms, stt_error = text.strip()[:500] if event == "text" else "", None, None
            if event == "speech" and len(data) >= 1000:
                try:
                    transcript = ai.transcribe_audio(data, STT_PROMPT)
                except HTTPException as e:
                    stt_error = e.detail
                stt_ms = int((perf_counter() - started) * 1000)
            yield {"type": "transcript", "text": transcript, "stt_ms": stt_ms}
            yield from turn_events(call, event, transcript, interrupted, stt_ms, stt_error, started)
        except Exception as e:  # the response has started: report errors as an event, not an HTTP status
            storage.log_turn(call_id, "error", f"turn crashed: {e}")
            yield {"type": "error", "message": f"Server error: {e}"}
            yield done_event(call, "", {})
        finally:
            call["lock"].release()

    lines = (json.dumps(e, ensure_ascii=False) + "\n" for e in events())
    return StreamingResponse(lines, media_type="application/x-ndjson")


class TimingIn(BaseModel):
    call_id: str
    turn_seq: int
    prep_ms: int | None = None
    first_sentence_ms: int | None = None
    ack_ms: int | None = None
    audio_start_ms: int | None = None


@router.post("/timing", dependencies=[Depends(rate_limit)])
def client_timing(body: TimingIn):
    """The browser's half of the latency measurement (all measured from the end of speech)."""
    values = {k: v for k, v in body.model_dump().items() if k not in ("call_id", "turn_seq") and v is not None}
    storage.save_latency(body.call_id, body.turn_seq, values)
    print(
        f"[latency] call {body.call_id[:8]} turn {body.turn_seq} browser: end of speech -> request sent "
        f"{body.prep_ms} | first sentence {body.first_sentence_ms} | ack {body.ack_ms} | answer audio {body.audio_start_ms} ms"
    )
    return {"ok": True}


class EndIn(BaseModel):
    call_id: str


@router.post("/end")
def hang_up(body: EndIn):
    call = CALLS.get(body.call_id)
    if call and not call["done"]:
        finish(call, "user_hangup")  # saves a partial lead if we already have a phone number
    else:
        storage.end_call(body.call_id, "user_hangup")  # no-op if the call already ended
    return {"ok": True}


class FeedbackIn(BaseModel):
    call_id: str
    rating: str  # up | down
    comment: str = ""


@router.post("/feedback", dependencies=[Depends(rate_limit)])
def feedback(body: FeedbackIn):
    if body.rating not in ("up", "down"):
        raise HTTPException(400, "rating must be 'up' or 'down'")
    if not storage.set_feedback(body.call_id, body.rating, body.comment.strip()[:1000]):
        raise HTTPException(404, "Unknown call.")
    return {"ok": True}
