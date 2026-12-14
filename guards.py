"""Small protections for a public demo: rate limits, daily call cap, upload size, invented prices."""

import os
import re
import time
from collections import defaultdict, deque
from threading import Lock

from fastapi import HTTPException, Request, UploadFile

RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "60"))
CALLS_PER_IP_PER_DAY = int(os.getenv("CALLS_PER_IP_PER_DAY", "30"))
MAX_AUDIO_BYTES = 5 * 1024 * 1024  # ~2.5 minutes of 16 kHz WAV; real turns are far shorter


def client_ip(request: Request) -> str:
    # On Render the app sits behind a proxy, which puts the real client IP first here.
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


class Limiter:
    """At most `limit` requests per IP in a rolling window of `seconds`.

    In memory, so it resets on restart and is per server process. That's enough
    to stop one browser (or script) from burning the free Gemini quota.
    """

    def __init__(self, limit: int, seconds: int, message: str):
        self.limit, self.seconds, self.message = limit, seconds, message
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = Lock()

    def check(self, request: Request):
        now = time.monotonic()
        ip = client_ip(request)
        with self.lock:
            hits = self.hits[ip]
            while hits and now - hits[0] > self.seconds:
                hits.popleft()
            if len(hits) >= self.limit:
                raise HTTPException(429, self.message, headers={"Retry-After": str(self.seconds)})
            hits.append(now)
            if len(self.hits) > 10_000:  # forget idle IPs so memory can't grow forever
                for key in [k for k, v in self.hits.items() if not v]:
                    del self.hits[key]


per_minute = Limiter(RATE_LIMIT_PER_MIN, 60, "Too many requests from your connection. Please wait a minute and try again.")
calls_per_day = Limiter(CALLS_PER_IP_PER_DAY, 24 * 3600, "Daily call limit reached for this connection. Please try again tomorrow.")
_hits = per_minute.hits  # kept for tests that reset the limiter


def rate_limit(request: Request):
    """FastAPI dependency for every route that costs Gemini quota."""
    per_minute.check(request)


def daily_call_limit(request: Request):
    """FastAPI dependency for starting a call: caps cost per visitor per day."""
    calls_per_day.check(request)


def read_audio(upload: UploadFile) -> bytes:
    """Read an uploaded recording, refusing anything unreasonably large."""
    data = upload.file.read(MAX_AUDIO_BYTES + 1)
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "Recording is too long. Please keep each answer under a minute.")
    return data


# ---------------------------------------------------------------------------
# Invented prices: the agent must never quote amounts the caller didn't say.
# ---------------------------------------------------------------------------

# A number written next to a currency sign/word, or a percentage (discounts).
_AMOUNT = re.compile(
    r"(?:₹|\brs\.?|\binr)\s*(\d[\d,]*)"
    r"|(\d[\d,]*)\s*(?:₹|rs\b\.?|rupees?\b|रुपये|रुपए|रु\.?|/-)"
    r"|(\d+)\s*(?:%|percent\b|प्रतिशत)",
    re.IGNORECASE,
)


def invented_amounts(reply: str, allowed_text: str) -> list[str]:
    """Money amounts / percentages in the reply that never appear in allowed_text.

    allowed_text is everything the caller said (plus their recorded budget), so
    repeating the caller's own budget back is fine, but "trophies cost ₹450" is not.
    """
    allowed = set(re.findall(r"\d+", allowed_text.replace(",", "")))
    found = []
    for match in _AMOUNT.finditer(reply):
        number = next(g for g in match.groups() if g).replace(",", "")
        if number not in allowed:
            found.append(match.group(0).strip())
    return found
