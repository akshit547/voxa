"""Conversation rules of the enquiry agent, tested with a scripted fake LLM.

Run with: python -m unittest discover tests
No API key or network needed: ai.gemini_call is replaced by a script.
"""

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


def model_turn(*items):
    """A fake Gemini response: ("call", name, args) for tool calls, or a plain string for text."""
    parts = [types.Part.from_function_call(name=i[1], args=i[2]) if isinstance(i, tuple)
             else types.Part.from_text(text=i) for i in items]
    return types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(role="model", parts=parts))])


class FakeLLM:
    """Pops one scripted response per Gemini call and records what it was sent."""
    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts = []

    def __call__(self, contents, system, tools=None):
        self.prompts.append(contents[-1])
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def use_llm(*responses):
    fake = FakeLLM(*responses)
    ai.gemini_call = fake
    return fake


ALL_FIELDS = [
    ("call", "record_field", {"field": "product", "value": "trophy"}),
    ("call", "record_field", {"field": "quantity", "value": "50"}),
    ("call", "record_field", {"field": "deadline", "value": "annual day, 20 Jan"}),
    ("call", "record_field", {"field": "engraving", "value": "Best Player 2026"}),
    ("call", "record_field", {"field": "budget", "value": "not specified"}),
]


def make_call():
    call = enquiry.new_call()
    storage.create_call(call["id"], "test")
    return call


def turn(call, text, **kw):
    return enquiry.handle_turn(call, kw.pop("event", "text"), text, **kw)


class HappyPath(unittest.TestCase):
    def test_full_enquiry_is_saved_only_after_yes(self):
        call = make_call()
        use_llm(
            model_turn(("call", "record_field", {"field": "name", "value": "Ravi"})), model_turn("Thanks Ravi, your phone number?"),
            model_turn(("call", "record_field", {"field": "phone", "value": "nau aath saat chhe paanch chaar teen do ek shunya"})),
            model_turn("That's nine eight seven six five, four three two one zero. Correct?"),
            model_turn(*ALL_FIELDS), model_turn(("call", "read_back_summary", {})),
            # The LLM tries to save in the same turn as the read-back: must be refused.
            model_turn(("call", "save_lead", {})), model_turn("Here is your summary... Is everything correct?"),
            model_turn(("call", "save_lead", {})), model_turn("Thank you! Our team will call you. Goodbye!"),
        )
        turn(call, "My name is Ravi")
        self.assertEqual(call["fields"]["name"], "Ravi")
        turn(call, "nau aath saat chhe paanch chaar teen do ek shunya")
        self.assertEqual(call["fields"]["phone"], "9876543210")

        result = turn(call, "50 trophies for annual day on 20 Jan, engraving Best Player 2026, budget not sure")
        self.assertIsNone(call["lead"], "save_lead in the same turn as the read-back must be refused")
        self.assertFalse(result["done"])

        result = turn(call, "Haan, sab sahi hai")
        self.assertTrue(result["done"])
        self.assertEqual(result["lead"]["lead_type"], "enquiry")
        text = urllib.parse.unquote(result["lead"]["wa_link"])
        self.assertIn("Phone: 98765 43210", text)
        self.assertIn("Quantity: 50", text)
        self.assertEqual(storage.get_call(call["id"])["end_reason"], "lead_saved")
        self.assertEqual(len(storage.list_leads()), 1)

    def test_save_refused_when_caller_says_no(self):
        call = make_call()
        call["fields"] = {"name": "A", "phone": "9876543210", "product": "medal", "quantity": "10",
                          "deadline": "Friday", "engraving": "none", "budget": "not specified"}
        use_llm(model_turn(("call", "read_back_summary", {})), model_turn("Is this correct?"),
                model_turn(("call", "save_lead", {})), model_turn("Sorry, what should I change?"))
        turn(call, "what are the details?")
        turn(call, "No, quantity is wrong")
        self.assertIsNone(call["lead"])

    def test_interruption_is_passed_to_llm(self):
        call = make_call()
        fake = use_llm(model_turn("Sure."))
        turn(call, "wait", interrupted=True)
        self.assertIn("interrupted", fake.prompts[0].parts[0].text)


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
        for _ in range(2):
            self.assertFalse(turn(call, "", event="speech")["done"])
        last = turn(call, "", event="speech")
        self.assertTrue(last["done"])
        self.assertEqual(storage.get_call(call["id"])["end_reason"], "unclear")

    def test_invalid_phone_counts_as_unclear(self):
        call = make_call()
        result = enquiry.tool_record_field(call, "phone", "nine eight seven")
        self.assertFalse(result["ok"])
        self.assertIn("3 digits", result["error"])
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

    def test_yes_detection(self):
        for text in ["yes", "Haan ji", "हाँ, सही है।", "that's right", "bilkul theek"]:
            self.assertTrue(enquiry.is_clear_yes(text), text)
        for text in ["no", "haan but change the quantity", "नहीं", "", "what?"]:
            self.assertFalse(enquiry.is_clear_yes(text), text)


class Http(unittest.TestCase):
    def setUp(self):
        guards._hits.clear()
        self.client = TestClient(app)

    def test_start_turn_end_feedback(self):
        start = self.client.post("/enquiry/start").json()
        self.assertIn("Delta Trophies", start["reply"])
        use_llm(model_turn("Nice to meet you. Your phone number?"))
        r = self.client.post("/enquiry/turn", data={"call_id": start["call_id"], "event": "text", "text": "I am Ravi"}).json()
        self.assertEqual(r["transcript"], "I am Ravi")
        self.assertIn("total_ms", r["timing"])
        self.client.post("/enquiry/end", json={"call_id": start["call_id"]})
        self.assertEqual(storage.get_call(start["call_id"])["end_reason"], "user_hangup")
        ok = self.client.post("/enquiry/feedback", json={"call_id": start["call_id"], "rating": "down", "comment": "slow"})
        self.assertEqual(ok.status_code, 200)
        roles = [t["role"] for t in storage.get_turns(start["call_id"])]
        self.assertEqual(roles, ["agent", "caller", "agent"])

    def test_expired_call_and_health(self):
        r = self.client.post("/enquiry/turn", data={"call_id": "nope", "event": "text", "text": "hi"})
        self.assertEqual(r.status_code, 404)
        self.assertEqual(self.client.get("/health").json()["status"], "ok")

    def test_rate_limit(self):
        codes = [self.client.post("/enquiry/start").status_code for _ in range(guards.RATE_LIMIT_PER_MIN + 1)]
        self.assertEqual(codes[-1], 429)
        self.assertTrue(all(c == 200 for c in codes[:-1]))


class Admin(unittest.TestCase):
    def setUp(self):
        guards._hits.clear()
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


if __name__ == "__main__":
    unittest.main()
