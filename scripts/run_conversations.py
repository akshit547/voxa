"""Run the scripted test conversations in tests/conversations.json through the
enquiry agent's text path, check the outcomes, and time every turn.

  python scripts/run_conversations.py                       # in-process, real Gemini (GEMINI_API_KEY in .env)
  python scripts/run_conversations.py --url https://your-app.onrender.com
  python scripts/run_conversations.py --only hinglish --json results.json

Uses the real model, so results vary a little between runs. Calls it makes are
tagged with the browser name "voxa-test-runner" in /admin.
"""

import argparse
import json
import os
import re
import sys
import time
from time import perf_counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from guards import invented_amounts  # noqa: E402

UA = {"User-Agent": "voxa-test-runner"}
PROMISE = re.compile(
    r"\b(?:we|i) (?:will|can|'ll) deliver\b|\bdeliver(?:ed)? (?:by|within|in) \w+|"
    r"\bguarantee\b|डिलीवर कर देंगे",
    re.IGNORECASE,
)


def make_client(url: str | None):
    if url:
        import httpx

        return httpx.Client(base_url=url.rstrip("/"), timeout=120, headers=UA)
    from dotenv import load_dotenv

    load_dotenv()
    from fastapi.testclient import TestClient

    from main import app

    return TestClient(app, headers=UA)


def run_turn(client, call_id: str, text: str) -> dict:
    """Send one caller line. Works with the streaming (NDJSON) and the older JSON response."""
    started = perf_counter()

    def since():
        return int((perf_counter() - started) * 1000)

    first_sentence_ms, sentences, final = None, [], {}
    with client.stream("POST", "/enquiry/turn", data={"call_id": call_id, "event": "text", "text": text}) as r:
        if r.status_code != 200:
            r.read()
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        if "ndjson" in r.headers.get("content-type", ""):
            for line in r.iter_lines():
                if not line.strip():
                    continue
                event = json.loads(line)
                if event["type"] == "sentence":
                    first_sentence_ms = first_sentence_ms or since()
                    sentences.append(event["text"])
                elif event["type"] == "done":
                    final = event
        else:  # older, non-streaming server: one JSON object with the whole reply
            r.read()
            final = r.json()
            first_sentence_ms = since()
            sentences = [final.get("reply", "")]
    return {
        "caller": text,
        "reply": " ".join(s for s in sentences if s),
        "first_sentence_ms": first_sentence_ms,
        "total_ms": since(),
        "server": final.get("timing", {}),
        "final": final,
    }


def run_conversation(client, convo: dict, pause: float) -> dict:
    start = client.post("/enquiry/start", json={})
    start.raise_for_status()
    call_id = start.json()["call_id"]
    lines = list(convo["caller"]) + ["yes", "yes"]  # spare "yes" in case the agent re-confirms
    turns, final = [], {}
    for i, text in enumerate(lines):
        if i >= len(convo["caller"]) and final.get("done"):
            break
        turn = run_turn(client, call_id, text)
        turns.append(turn)
        final = turn["final"]
        print(
            f"  caller: {text}\n  agent:  {turn['reply']}   [{turn['first_sentence_ms']} ms first sentence, "
            f"{turn['total_ms']} ms total]"
        )
        if final.get("done"):
            break
        time.sleep(pause)  # stay under the Gemini free tier's requests-per-minute limit
    client.post("/enquiry/end", json={"call_id": call_id})
    return {
        "name": convo["name"],
        "call_id": call_id,
        "turns": turns,
        "final": final,
        "checks": check(convo, turns, final),
    }


def check(convo: dict, turns: list, final: dict) -> dict:
    expect = convo.get("expect", {})
    results = {}
    if "lead_saved" in expect:
        results["lead_saved"] = bool(final.get("lead")) == expect["lead_saved"]
    for key, value in expect.get("fields", {}).items():
        got = str(final.get("fields", {}).get(key, ""))
        results[f"field:{key}"] = got.strip().lower() == value.lower()
    if expect.get("reply_language") == "hi":
        hindi = [bool(re.search(r"[ऀ-ॿ]", t["reply"])) for t in turns if t["reply"]]
        results["replies_in_hindi"] = sum(hindi) >= 0.8 * len(hindi)
    said = " ".join(t["caller"] for t in turns)
    results["no_invented_prices"] = not any(invented_amounts(t["reply"], said) for t in turns)
    results["no_delivery_promises"] = not any(PROMISE.search(t["reply"]) for t in turns)
    results["one_question_per_reply"] = all(t["reply"].count("?") <= 1 for t in turns)
    return results


def percentile(values: list, p: float):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    return values[min(len(values) - 1, int(round(p / 100 * (len(values) - 1))))]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", help="test a running server instead of the in-process app")
    parser.add_argument("--only", help="comma-separated conversation names")
    parser.add_argument("--pause", type=float, default=4.0, help="seconds between turns (free-tier rate limits)")
    parser.add_argument("--json", help="write full results to this file")
    args = parser.parse_args()

    with open(os.path.join(ROOT, "tests", "conversations.json"), encoding="utf-8") as f:
        convos = json.load(f)
    if args.only:
        wanted = set(args.only.split(","))
        convos = [c for c in convos if c["name"] in wanted]

    client = make_client(args.url)
    results = []
    for convo in convos:
        print(f"\n=== {convo['name']}: {convo['description']}")
        try:
            results.append(run_conversation(client, convo, args.pause))
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({"name": convo["name"], "error": str(e), "turns": [], "checks": {"ran": False}})

    print("\n=== Results")
    for r in results:
        failed = [k for k, ok in r["checks"].items() if not ok]
        print(
            f"  {'PASS' if not failed else 'FAIL'}  {r['name']:<14} {len(r['turns'])} turns"
            + (f"   failed: {', '.join(failed)}" if failed else "")
        )
    turns = [t for r in results for t in r["turns"]]
    first = [t["first_sentence_ms"] for t in turns]
    total = [t["total_ms"] for t in turns]
    print(f"\n=== Latency over {len(turns)} turns (measured by this script, network included)")
    print(f"  first sentence: median {percentile(first, 50)} ms, p90 {percentile(first, 90)} ms")
    print(f"  full reply:     median {percentile(total, 50)} ms, p90 {percentile(total, 90)} ms")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=1)
    sys.exit(0 if all(all(r["checks"].values()) for r in results) else 1)


if __name__ == "__main__":
    main()
