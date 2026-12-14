"""Thin wrappers around the Google Gemini API, shared by every mode.

Each function turns API failures into an HTTPException with a readable message,
which the page shows in its red error box.
"""

import os
import time

import numpy as np
from fastapi import HTTPException
from google import genai
from google.genai import types

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
MAX_TOOL_ROUNDS = 5  # safety cap on the tool-calling loop
# Some Gemini models "think" silently before answering, which adds delay. We record the
# thinking tokens of every enquiry turn: gemini-3.5-flash-lite reported none (Dec 2026), so
# this is off by default. For a model that does think, set GEMINI_THINKING=minimal.
THINKING_LEVEL = os.getenv("GEMINI_THINKING", "")
_thinking_supported = True  # set to False if the model rejects the setting

# ---------------------------------------------------------------------------
# API client (created lazily so the server still starts without a key)
# ---------------------------------------------------------------------------

_gemini = None


def gemini_client() -> genai.Client:
    global _gemini
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise HTTPException(
            500, "GEMINI_API_KEY is not set. Add it to .env locally, or to Environment settings on Render."
        )
    if _gemini is None:
        _gemini = genai.Client(api_key=key)
    return _gemini


# ---------------------------------------------------------------------------
# Speech-to-text, embeddings, plain LLM calls
# ---------------------------------------------------------------------------

TRANSCRIBE_PROMPT = (
    "Transcribe this audio exactly as spoken, in its original language and script "
    "(Hindi in Devanagari, Punjabi in Gurmukhi, English in Latin). Output only the "
    "transcript. If there is no speech, output nothing."
)


def thinking_config():
    if not THINKING_LEVEL or not _thinking_supported:
        return None
    return types.ThinkingConfig(thinking_level=THINKING_LEVEL)


def thinking_rejected(error: Exception) -> bool:
    """The model doesn't accept our thinking setting: stop sending it (once, for this process)."""
    global _thinking_supported
    text = str(error).lower()
    if _thinking_supported and THINKING_LEVEL and "400" in text and "think" in text:
        _thinking_supported = False
        print(f"[ai] model rejected thinking_level={THINKING_LEVEL!r}; continuing without it")
        return True
    return False


def is_overloaded(error: Exception) -> bool:
    """Google's "503 high demand" is usually gone a moment later, so it is worth one retry.
    Quota errors (429) are not retried: retrying only burns more quota."""
    text = str(error)
    return "503" in text or "UNAVAILABLE" in text or "overloaded" in text.lower()


def transcribe_audio(audio: bytes, prompt: str = TRANSCRIBE_PROMPT) -> str:
    """Send WAV audio to Gemini and return the transcript.

    The browser converts every recording to WAV first, because WAV is a format
    Gemini always accepts (Chrome's native WebM is not guaranteed to be).
    """
    for attempt in (1, 2, 3):
        try:
            response = gemini_client().models.generate_content(
                model=GEMINI_MODEL,
                contents=[types.Part.from_bytes(data=audio, mime_type="audio/wav"), prompt],
                config=types.GenerateContentConfig(thinking_config=thinking_config()),
            )
            return (response.text or "").strip()
        except HTTPException:
            raise
        except Exception as e:
            if thinking_rejected(e):
                continue
            if attempt == 1 and is_overloaded(e):
                time.sleep(0.4)
                continue
            raise HTTPException(502, f"Speech-to-text (Gemini) failed: {e}")


def embed(texts: list[str]) -> np.ndarray:
    """Embed texts and return a matrix of L2-normalised rows.

    Normalising up front means cosine similarity is just a dot product later.
    """
    try:
        result = gemini_client().models.embed_content(model=EMBED_MODEL, contents=texts)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(502, f"Embedding request (Gemini) failed: {e}")
    vectors = np.array([e.values for e in result.embeddings], dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def gemini_call(contents, system: str, tools=None):
    """Call Gemini with a system prompt and optional tools."""
    config = types.GenerateContentConfig(
        system_instruction=system,
        tools=tools,
        # We run the tool loop ourselves (see run_tool_loop), so turn off the SDK's automatic one.
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    try:
        return gemini_client().models.generate_content(model=GEMINI_MODEL, contents=contents, config=config)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(502, f"LLM (Gemini) request failed: {e}")


def stream_call(contents, system: str, tools=None, model: str | None = None, max_tokens: int | None = None):
    """Streaming Gemini call: yields response chunks as they arrive, so the
    first sentence can be spoken while the rest is still being written.

    Retries once on "503 high demand", but only before anything arrived, so a
    sentence is never sent twice.
    """
    for attempt in (1, 2, 3):
        config = types.GenerateContentConfig(
            system_instruction=system,
            tools=tools,
            max_output_tokens=max_tokens,
            thinking_config=thinking_config(),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        try:
            stream = gemini_client().models.generate_content_stream(
                model=model or GEMINI_MODEL, contents=contents, config=config)
            first = next(stream, None)
            break
        except HTTPException:
            raise
        except Exception as e:
            if thinking_rejected(e):
                continue
            if attempt == 1 and is_overloaded(e):
                time.sleep(0.4)
                continue
            raise HTTPException(502, f"LLM (Gemini) request failed: {e}")
    if first is None:
        return
    yield first
    try:
        yield from stream
    except Exception as e:
        raise HTTPException(502, f"LLM (Gemini) stream failed: {e}")


def text_of(response) -> str:
    """Text of a Gemini response ('' if it only contained tool calls)."""
    return (response.text or "").strip()


# ---------------------------------------------------------------------------
# Tool loop (used by Assistant mode and the Enquiry agent)
# ---------------------------------------------------------------------------

def run_tool_loop(history: list, user_text: str, system: str, tools, call_tool) -> str:
    """Send a user turn to Gemini and keep executing tools until it gives a final answer.

    history:   list of Gemini Content turns, updated in place
    call_tool: function(name, args) -> result (str or dict) that runs one tool
    """
    start_len = len(history)  # so we can roll back if something fails mid-loop
    history.append(types.Content(role="user", parts=[types.Part.from_text(text=user_text)]))
    try:
        for _ in range(MAX_TOOL_ROUNDS):
            response = gemini_call(history, system, tools)
            calls = response.function_calls
            if not response.candidates or not response.candidates[0].content:
                raise HTTPException(502, "Gemini returned an empty response (possibly blocked). Try rephrasing.")
            # Store the model turn exactly as returned (it may carry hidden
            # "thought signatures" Gemini needs to see again on the next call).
            history.append(response.candidates[0].content)
            if not calls:
                return text_of(response)
            # Gemini asked for one or more tools: run them all and send every
            # result back in a single turn, matched by name (and id when given).
            results = [
                types.Part.from_function_response(
                    name=c.name, id=c.id, response={"result": call_tool(c.name, c.args or {})}
                )
                for c in calls
            ]
            history.append(types.Content(role="user", parts=results))
        return ""
    except Exception:
        # A half-finished turn would make the next request invalid.
        del history[start_len:]
        raise
