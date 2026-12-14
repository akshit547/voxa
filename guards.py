"""Small protections for a public demo: rate limiting and upload size checks."""

import os
import re
import time
from collections import defaultdict, deque
from threading import Lock

from fastapi import HTTPException, Request, UploadFile

RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "60"))
MAX_AUDIO_BYTES = 5 * 1024 * 1024  # ~2.5 minutes of 16 kHz WAV; real turns are far shorter

_hits: dict[str, deque] = defaultdict(deque)
_lock = Lock()


def client_ip(request: Request) -> str:
    # On Render the app sits behind a proxy, which puts the real client IP first here.
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def rate_limit(request: Request):
    """FastAPI dependency: allow RATE_LIMIT_PER_MIN requests per IP per rolling minute.

    In memory, so it resets on restart and is per server process. That's enough
    to stop one browser (or script) from burning the free Gemini quota.
    """
    now = time.monotonic()
    ip = client_ip(request)
    with _lock:
        hits = _hits[ip]
        while hits and now - hits[0] > 60:
            hits.popleft()
        if len(hits) >= RATE_LIMIT_PER_MIN:
            raise HTTPException(429, "Too many requests from your connection. Please wait a minute and try again.",
                                headers={"Retry-After": "60"})
        hits.append(now)
        if len(_hits) > 10_000:  # forget idle IPs so memory can't grow forever
            for key in [k for k, v in _hits.items() if not v]:
                del _hits[key]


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
