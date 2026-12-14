"""Conversation rules of the enquiry agent, tested with a scripted fake LLM.

Run with: python -m unittest discover tests
No API key or network needed: ai.stream_call is replaced by a script.
"""

import json
import os
import tempfile
import unittest
import urllib.parse

os.environ["DB_PATH"] = os.path.join(tempfile.mkdtemp(), "test.db")  # before importing storage
os.environ["GEMINI_API_KEY"] = "test"

from fastapi import HTTPException
from fastapi.testclient import TestClient
from google.genai import types

import ai
import enquiry
import guards
import storage
from main import app

storage.init()


def chunk(*items):
    """One streamed Gemini chunk: ("call", name, args) for tool calls, or a string for text."""
    parts = [types.Part.from_function_call(name=i[1], args=i[2]) if isinstance(i, tuple)
             else types.Part.from_text(text=i) for i in items]
    return types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(role="model", parts=parts))])


class FakeLLM:
    """Each entry is one Gemini call: a list of chunks to stream, or an exception to raise."""
    def __init__(self, *calls):
        self.calls = list(calls)
        self.prompts, self.chunks_sent, self.count = [], 0, 0

    def __call__(self, contents, system, tools=None, model=None, max_tokens=None):
        self.count += 1
        self.prompts.append(contents[-1])
        item = self.calls.pop(0)
        if isinstance(item, Exception):
            raise item
        for c in (item if isinstance(item, list) else [item]):
            self.chunks_sent += 1
            yield c


def use_llm(*calls):
    fake = FakeLLM(*calls)
    ai.stream_call = fake
    return fake


def make_call():
    call = enquiry.new_call()
    storage.create_call(call["id"], "test")
    return call


def turn(call, text, **kw):
    """Run one turn and return the final 'done' event, plus the spoken sentences and any error."""
    events = list(enquiry.turn_events(call, kw.pop("event", "text"), text, **kw))
    done = events[-1]
    done["sentences"] = [e["text"] for e in events if e["type"] == "sentence"]
    done["error"] = next((e["message"] for e in events if e["type"] == "error"), None)
    return done


DETAILS = [
    ("call", "record_field", {"field": "product", "value": "trophy"}),
    ("call", "record_field", {"field": "quantity", "value": "50"}),
    ("call", "record_field", {"field": "deadline", "value": "annual day, 20 Jan"}),
    ("call", "record_field", {"field": "engraving", "value": "Best Player 2026"}),
    ("call", "record_field", {"field": "budget", "value": "500 rupees each"}),
]
FULL = {"name": "A", "phone": "9876543210", "product": "medal", "quantity": "10", "deadline": "Friday",
        "engraving": "none", "budget": "not specified"}


class HappyPath(unittest.TestCase):
    def test_full_enquiry_one_llm_call_per_turn(self):
        call = make_call()
        fake = use_llm(
            chunk(("call", "record_field", {"field": "name", "value": "Ravi"}), "Thanks Ravi. What's your phone number?"),
            chunk(("call", "record_field", {"field": "phone", "value": "nau aath saat chhe paanch chaar teen do ek shunya"})),
            # "yes" to the phone read-back is handled in code: no LLM call for it.
            # The model tries to save in the same turn as the read-back: must be refused.
            chunk(*DETAILS, ("call", "read_back_summary", {}), ("call", "save_lead", {})),
            # "Haan, sab sahi hai" to the summary is handled in code too.
        )
        r = turn(call, "My name is Ravi")
        self.assertEqual(r["sentences"], ["Thanks Ravi.", "What's your phone number?"])

        r = turn(call, "nau aath saat chhe paanch chaar teen do ek shunya")
        self.assertEqual(call["fields"]["phone"], "9876543210")
        # Read back digit by digit by the server, not by the model:
        self.assertIn("nine eight seven six five, four three two one zero", r["reply"])
        self.assertEqual(r["end_silence_ms"], None)

        r = turn(call, "yes")
        self.assertEqual(r["reply"], "Which product do you need: trophy, medal, memento, shield or something else?")
        r = turn(call, "50 trophies for annual day on 20 Jan, engraving Best Player 2026, 500 rupees each")
        self.assertIsNone(call["lead"], "save_lead in the same turn as the read-back must be refused")
        self.assertIn("Let me read that back", r["reply"])
        self.assertIn("Quantity: 50", r["reply"])
        self.assertEqual(r["progress"], [7, 7])

        r = turn(call, "Haan, sab sahi hai")
        self.assertTrue(r["done"])
        self.assertEqual(r["lead"]["lead_type"], "enquiry")
        self.assertIn("Phone: 98765 43210", urllib.parse.unquote(r["lead"]["wa_link"]))
        self.assertEqual(fake.count, 3, "one Gemini call per turn, none for a plain 'yes' to a read-back")
        self.assertEqual(storage.get_call(call["id"])["end_reason"], "lead_saved")

    def test_first_sentence_is_sent_before_the_stream_ends(self):
        call = make_call()
        fake = use_llm([chunk("Thanks Ra"), chunk("vi. What is"), chunk(" your number?")])
        events = enquiry.turn_events(call, "text", "I am Ravi")
        first = next(e for e in events if e["type"] == "sentence")
        self.assertEqual(first["text"], "Thanks Ravi.")
        self.assertLess(fake.chunks_sent, 3, "spoken before the last chunk arrived")
        rest = [e for e in events if e["type"] == "sentence"]
        self.assertEqual(rest[0]["text"], "What is your number?")

    def test_long_or_unclear_confirmation_still_goes_to_llm(self):
        call = make_call()
        call["fields"] = dict(FULL)
        call["awaiting"], call["summary_turn"] = "summary", 0
        fake = use_llm(chunk(("call", "record_field", {"field": "quantity", "value": "70"})))
        turn(call, "No wait, make it 70 trophies")
        self.assertEqual(fake.count, 1)
        self.assertEqual(call["fields"]["quantity"], "70")
        self.assertIsNone(call["lead"])

    def test_save_refused_when_caller_says_no(self):
        call = make_call()
        call["fields"] = dict(FULL)
        call["summary_turn"] = 0
        use_llm(chunk(("call", "save_lead", {})))
        r = turn(call, "No, quantity is wrong")
        self.assertIsNone(call["lead"])
        self.assertIn("tell me what to change", r["reply"])

    def test_hindi_phone_read_back(self):
        call = make_call()
        use_llm(chunk(("call", "record_field", {"field": "phone", "value": "नौ आठ सात छह पाँच चार तीन दो एक शून्य"})))
        r = turn(call, "मेरा नंबर नौ आठ सात छह पाँच चार तीन दो एक शून्य है")
        self.assertIn("नौ आठ सात छह पाँच, चार तीन दो एक शून्य", r["reply"])

    def test_interruption_is_passed_to_llm(self):
        call = make_call()
        fake = use_llm(chunk("Sure."))
        turn(call, "wait", interrupted=True)
        self.assertIn("interrupted", fake.prompts[0].parts[0].text)

    def test_model_silent_after_tool_asks_next_question_from_config(self):
        call = make_call()
        use_llm(chunk(("call", "record_field", {"field": "name", "value": "Ravi"})))
        r = turn(call, "I'm Ravi")
        self.assertEqual(r["reply"], "What is your phone number? Please say it digit by digit.")
        self.assertEqual(r["end_silence_ms"], enquiry.PHONE_SILENCE_MS, "waits longer while a phone number is coming")


class Trust(unittest.TestCase):
    def test_invented_price_is_replaced(self):
        call = make_call()
        use_llm(chunk("Each trophy costs ₹450. What is your name?"))
        r = turn(call, "how much is a trophy?")
        self.assertNotIn("450", r["reply"])
        self.assertIn("confirmed by our team", r["reply"])

    def test_callers_own_budget_can_be_repeated(self):
        call = make_call()
        use_llm(chunk("Okay, 800 rupees per piece. Any engraving?"))
        r = turn(call, "budget 800 rupees per piece")
        self.assertIn("800 rupees", r["reply"])

    def test_partial_lead_saved_when_call_drops(self):
        call = make_call()
        call["fields"] = {"name": "Ravi", "phone": "9876543210"}
        turn(call, "", event="silence")
        r = turn(call, "", event="silence")
        self.assertTrue(r["done"])
        self.assertEqual(r["lead"]["lead_type"], "partial")

    def test_turn_cap_ends_call(self):
        call = make_call()
        call["seq"] = enquiry.MAX_TURNS
        r = turn(call, "hello")
        self.assertTrue(r["done"])
        self.assertEqual(storage.get_call(call["id"])["end_reason"], "too_long")

    def test_history_is_trimmed(self):
        call = make_call()
        use_llm(*[chunk(f"Reply {i}.") for i in range(10)])
        for i in range(10):
            turn(call, f"message {i}")
        caller_turns = [c for c in call["history"] if c.role == "user"]
        self.assertLessEqual(len(caller_turns), enquiry.HISTORY_TURNS)


class ThinkingFallback(unittest.TestCase):
    def test_rejected_thinking_setting_is_dropped_once(self):
        saved, ai.THINKING_LEVEL, ai._thinking_supported = ai.THINKING_LEVEL, "minimal", True
        self.addCleanup(setattr, ai, "THINKING_LEVEL", saved)
        self.assertFalse(ai.thinking_rejected(Exception("503 UNAVAILABLE")))
        self.assertTrue(ai.thinking_rejected(Exception("400 INVALID_ARGUMENT: thinking_level is not supported")))
        self.assertIsNone(ai.thinking_config())
        self.assertFalse(ai.thinking_rejected(Exception("400 thinking")))  # only once
        ai._thinking_supported = True


class Robustness(unittest.TestCase):
    def test_unclear_reasks_twice_then_callback_then_gives_up(self):
        call = make_call()
        call["last_reply"] = "Welcome. What is your name?"
        r1 = turn(call, "", event="speech")
        self.assertIn("What is your name?", r1["reply"])
        turn(call, "[unclear]", event="speech")
        self.assertFalse(call["callback_mode"])
        r3 = turn(call, "(background noise)", event="speech")
        self.assertTrue(r3["callback_mode"])
        self.assertIn("phone number", r3["reply"])
        self.assertEqual(r3["progress"], [0, 1])
        for _ in range(2):
            self.assertFalse(turn(call, "", event="speech")["done"])
        self.assertTrue(turn(call, "", event="speech")["done"])
        self.assertEqual(storage.get_call(call["id"])["end_reason"], "unclear")

    def test_invalid_phone_counts_as_unclear_and_is_reasked(self):
        call = make_call()
        use_llm(chunk(("call", "record_field", {"field": "phone", "value": "nine eight seven"})))
        r = turn(call, "nine eight seven")
        self.assertIn("didn't get the full number", r["reply"])
        self.assertEqual(call["unclear"], 1)

    def test_silence_nudges_then_ends(self):
        call = make_call()
        call["last_reply"] = "आपका नाम क्या है?"
        r1 = turn(call, "", event="silence")
        self.assertIn("क्या आप लाइन पर हैं?", r1["reply"])  # Hindi, because the last reply was Hindi
        self.assertTrue(turn(call, "", event="silence")["done"])
        self.assertEqual(storage.get_call(call["id"])["end_reason"], "silence")

    def test_llm_errors_apologise_then_end(self):
        call = make_call()
        use_llm(*[HTTPException(502, "LLM (Gemini) request failed: 429")] * 3)
        r1 = turn(call, "hello")
        self.assertIn("technical problem", r1["reply"])
        self.assertIn("429", r1["error"])
        turn(call, "hello")
        self.assertTrue(turn(call, "hello")["done"])
        self.assertEqual(call["history"], [])  # failed turns are rolled back
        self.assertEqual(storage.get_call(call["id"])["error_count"], 3)

    def test_language_detection(self):
        self.assertEqual(enquiry.caller_lang("engraving mein Best Employee 2026 likhna hai"), "hi")
        self.assertEqual(enquiry.caller_lang("budget kuch 800 per piece", current="hi"), "hi")
        self.assertEqual(enquiry.caller_lang("25 pieces", current="en"), "en")
        self.assertEqual(enquiry.caller_lang("25 pieces", current="hi"), "hi")
        self.assertEqual(enquiry.caller_lang("mujhe 20 trophies chahiye"), "hi")
        self.assertEqual(enquiry.caller_lang("मुझे मेडल चाहिए"), "hi")
        self.assertEqual(enquiry.caller_lang("I need 20 trophies"), "en")

    def test_yes_detection(self):
        for text in ["yes", "Haan ji", "हाँ, सही है।", "that's right", "bilkul theek"]:
            self.assertTrue(enquiry.is_clear_yes(text), text)
        for text in ["no", "haan but change the quantity", "नहीं", "", "what?", "No wait, make it 70"]:
            self.assertFalse(enquiry.is_clear_yes(text), text)


def ndjson(response):
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


class Http(unittest.TestCase):
    def setUp(self):
        guards.per_minute.hits.clear()
        guards.calls_per_day.hits.clear()
        self.client = TestClient(app)

    def test_start_turn_timing_end_feedback(self):
        start = self.client.post("/enquiry/start").json()
        self.assertIn("Delta Trophies", start["reply"])
        use_llm(chunk("Nice to meet you. Your phone number?"))
        r = self.client.post("/enquiry/turn", data={"call_id": start["call_id"], "event": "text", "text": "I am Ravi"})
        self.assertEqual(r.headers["content-type"], "application/x-ndjson")
        events = ndjson(r)
        self.assertEqual([e["type"] for e in events], ["transcript", "sentence", "sentence", "done"])
        done = events[-1]
        self.assertIn("llm_first_token_ms", done["timing"])
        self.client.post("/enquiry/timing", json={"call_id": start["call_id"], "turn_seq": done["turn_seq"],
                                                  "prep_ms": 120, "first_sentence_ms": 900, "audio_start_ms": 1000})
        row = storage.get_latency(start["call_id"])[0]
        self.assertEqual((row["kind"], row["audio_start_ms"]), ("llm", 1000))
        self.client.post("/enquiry/end", json={"call_id": start["call_id"]})
        self.assertEqual(storage.get_call(start["call_id"])["end_reason"], "user_hangup")
        ok = self.client.post("/enquiry/feedback", json={"call_id": start["call_id"], "rating": "down", "comment": "slow"})
        self.assertEqual(ok.status_code, 200)
        roles = [t["role"] for t in storage.get_turns(start["call_id"])]
        self.assertEqual(roles, ["agent", "caller", "agent"])

    def test_expired_busy_and_health(self):
        r = self.client.post("/enquiry/turn", data={"call_id": "nope", "event": "text", "text": "hi"})
        self.assertEqual(r.status_code, 404)
        call = make_call()
        call["lock"].acquire()
        r = self.client.post("/enquiry/turn", data={"call_id": call["id"], "event": "text", "text": "hi"})
        self.assertEqual(r.status_code, 409)
        self.assertEqual(self.client.get("/health").json()["status"], "ok")

    def test_rate_limit_and_daily_cap(self):
        body = {"call_id": "x", "turn_seq": 1}
        codes = [self.client.post("/enquiry/timing", json=body).status_code for _ in range(guards.RATE_LIMIT_PER_MIN + 1)]
        self.assertEqual(codes[-1], 429)
        guards.per_minute.hits.clear()
        guards.calls_per_day.limit = 2
        try:
            codes = [self.client.post("/enquiry/start").status_code for _ in range(3)]
            self.assertEqual(codes, [200, 200, 429])
        finally:
            guards.calls_per_day.limit = guards.CALLS_PER_IP_PER_DAY

    def test_config_has_no_secrets(self):
        text = self.client.get("/enquiry/config").text
        self.assertNotIn("test", text.lower().replace("starter", ""))  # GEMINI_API_KEY is "test" in these tests
        self.assertIn("privacy_note", text)


class Admin(unittest.TestCase):
    def setUp(self):
        guards.per_minute.hits.clear()
        self.client = TestClient(app)
        os.environ["ADMIN_PASSWORD"] = "secret"

    def test_password_required(self):
        self.assertEqual(self.client.get("/admin").status_code, 401)
        self.assertEqual(self.client.get("/admin", auth=("admin", "wrong")).status_code, 401)
        os.environ["ADMIN_PASSWORD"] = ""
        self.assertEqual(self.client.get("/admin", auth=("admin", "")).status_code, 503)

    def test_mark_failed_with_note_and_escaping(self):
        call = make_call()
        storage.log_turn(call["id"], "caller", "<script>alert(1)</script>")
        auth = ("admin", "secret")
        r = self.client.post(f"/admin/calls/{call['id']}/review", data={"status": "failed", "note": "misheard phone"},
                             auth=auth, follow_redirects=False)
        self.assertEqual(r.status_code, 303)
        detail = self.client.get(f"/admin/calls/{call['id']}", auth=auth).text
        self.assertIn("misheard phone", detail)
        self.assertNotIn("<script>alert(1)", detail)  # transcripts are escaped
        self.assertIn("FAILED", self.client.get("/admin", auth=auth).text)

    def test_csv_exports(self):
        auth = ("admin", "secret")
        call = make_call()
        call["fields"] = {"name": "=HYPERLINK(\"x\")", "phone": "9876543210"}
        enquiry.finish(call, "user_hangup")  # saves a partial lead
        storage.log_turn(call["id"], "caller", "नमस्ते")
        self.client.post(f"/admin/calls/{call['id']}/review", data={"status": "failed", "note": "hung up"}, auth=auth)
        leads = self.client.get("/admin/leads.csv", auth=auth)
        self.assertEqual(leads.headers["content-type"], "text/csv; charset=utf-8")
        self.assertIn("'=HYPERLINK", leads.text)       # formula neutralised
        self.assertIn("partial", leads.text)
        failed = self.client.get("/admin/failed.csv", auth=auth).text
        self.assertIn("hung up", failed)
        self.assertIn("नमस्ते", failed)
        self.assertEqual(self.client.get("/admin/failed.csv").status_code, 401)


if __name__ == "__main__":
    unittest.main()
