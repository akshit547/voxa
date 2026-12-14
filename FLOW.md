# How Voxa works (request flow)

The code files:

- `static/index.html`: the page. It records audio, calls the backend, shows results, and speaks replies. Shared helpers used by every mode live here.
- `static/enquiry.js`: the browser side of Enquiry mode (the hands-free call loop).
- `main.py`: the FastAPI server. It wires everything together and holds the Assistant / Translate / Meeting routes.
- `ai.py`: the Gemini wrappers (speech-to-text, LLM, embeddings) and the generic tool loop.
- `enquiry.py`, `phone.py`, `storage.py`, `admin.py`, `guards.py`: Enquiry mode, phone-number parsing, SQLite, the admin page, and rate limiting. See section 4.

## Shared pieces

**Session.** When the page loads it creates a random `SESSION_ID` (saved in `sessionStorage`, so one per tab) and sends it with every request. On the server, `get_session()` looks it up in the `SESSIONS` dict, creating an empty one the first time. A session holds:
- `history`: the Gemini conversation for assistant mode (a list of `types.Content` turns)
- `reminders`: reminders created by the `set_reminder` tool
- `sent`: simulated messages from the `send_message` tool
- `meeting`: the meeting's text chunks and their embedding vectors

Everything is in memory, so restarting the server clears it.

**API wrappers (in `ai.py`).** Every external call goes through one small function that wraps it in `try/except` and turns failures into an `HTTPException` with a readable message:
- `transcribe_audio()`: WAV bytes → text. Gemini has no separate speech-to-text endpoint, so we send the audio to the normal model with `TRANSCRIBE_PROMPT` ("transcribe exactly, in the original script").
- `embed()`: list of texts → matrix of normalised vectors (`EMBED_MODEL`, default `gemini-embedding-001`)
- `gemini_call()`: one Gemini `generate_content` request with a system prompt and optional tools
- `gemini_client()` creates the client on first use and reports a clear error if `GEMINI_API_KEY` is missing.

The page's `api()` function reads that error's `detail` and `showError()` displays it in the red box.

**Recording.** `startRecording()` starts a `MediaRecorder` on the mic and returns a `stop()` that resolves with the audio `Blob`. For modes that need continuous chunks, `chunkLoop()` repeatedly records N seconds, stops, and starts again. (We restart the recorder instead of using `MediaRecorder` timeslices because only the first timeslice contains the file header, and the server needs a complete file.) Chunks are processed one after another in a queue so results show up in order, while recording continues.

**Audio format.** Before uploading, `toWav()` in the page decodes the recording (WebM in Chrome, MP4 in Safari) and re-renders it as 16 kHz mono WAV, because WAV is a format Gemini always accepts. Clips under 1 KB (a tap, not a hold) are skipped. `audioForm()` builds the upload form from the WAV.

**Speaking.** `speak()` uses the browser's `SpeechSynthesis`. It picks a `pa-IN` voice if the text is in Gurmukhi script, otherwise a `hi-IN` voice if one exists, otherwise the default voice.

---

## 1. Assistant mode

1. User presses and holds the mic button. The `pointerdown` handler calls `startRecording()`.
2. User releases. `releaseMic()` stops the recorder and gets the audio blob.
3. Page → `POST /transcribe` with the audio. Server: `transcribe()` → `transcribe_audio()` → returns `{text}`.
4. Page → `POST /chat` with `{session_id, message: text}` (`askAssistant()`). Server: `chat()` → `run_assistant()`.
5. `run_assistant()` calls `run_tool_loop()` in `ai.py`, the **tool loop**:
   - Append the user message to `history`.
   - Call Gemini with `TOOLS` (built from `FUNCTION_DECLARATIONS`) via `gemini_call()`. The SDK's automatic function calling is turned off so the loop is visible here.
   - Save the model's turn to `history` exactly as returned (it can carry hidden "thought signatures" Gemini needs on the next call).
   - If `response.function_calls` is not empty, run each one with `run_tool()` (which looks up the function in `TOOL_FUNCS`), append all results as one turn of `function_response` parts, and call Gemini again.
   - When Gemini stops asking for tools, return its text. The loop is capped at `MAX_TOOL_ROUNDS`.
   - If any call fails mid-loop, the partial turn is removed from `history` so the next request is still valid.
6. Page shows the reply in the chat log and calls `speak()`.
7. Page calls `refreshState()` so new reminders or messages appear immediately.

**Tools:**
- `tool_get_time()`: current time in `TIMEZONE`.
- `tool_set_reminder()`: stores `{id, text, due_at}` in `session["reminders"]`.
- `tool_send_message()`: **mock**. It only prints to the server log and appends to `session["sent"]`, then returns `"sent"`.

**Reminders panel.** Every 5 seconds the page calls `GET /state` (`state()` on the server), which returns reminders with `due_in` (seconds left) and the simulated messages. `renderState()` draws the side panels; `fireDueReminders()` speaks and shows an `alert()` once for each reminder whose `due_in` has reached 0. (The server sends seconds-left instead of a timestamp so the browser clock doesn't matter.)

## 2. Translate mode

1. User holds the mic button. `pointerdown` starts `chunkLoop()` with 4.5-second chunks; it runs while `holding` is true.
2. For each chunk, `translateChunk()`:
   - `POST /transcribe` → `transcribe()` → `transcribe_audio()` gives the Hindi/Punjabi text.
   - `POST /translate` with `{text}` → `translate()` calls `gemini_call()` with `TRANSLATE_SYSTEM` (a translate-only prompt) → returns `{english}`.
   - The page adds a subtitle line: original text small and grey, English large.
3. User releases. `releaseMic()` sets `holding = false`, the loop records its final partial chunk, processes it, and stops.

This is chunked, not true streaming: each subtitle appears a few seconds after it was spoken. Translation calls do not use or change the assistant `history`.

## 3. Meeting mode

**Recording:**
1. User clicks **Start meeting**. Page → `POST /meeting/start` → `meeting_start()` resets `session["meeting"]`.
2. `chunkLoop()` records 10-second chunks while `meetingRunning` is true.
3. Each chunk → `sendMeetingChunk()` → `POST /meeting/chunk` (audio + session_id). Server `meeting_chunk()`:
   - `transcribe_audio()` → text
   - `embed([text])` → one normalised vector
   - appends the text to `meeting["chunks"]` and stacks the vector onto the `meeting["vectors"]` numpy matrix (one row per chunk)
4. User clicks **End meeting**. `meetingRunning = false`; the loop sends the last chunk, then the page calls `POST /meeting/end` → `meeting_end()`, which returns the chunk count.

**Asking questions** (hold the mic, or type and press Send):
1. For voice: `releaseMic()` → `POST /transcribe` to get the question text.
2. `askMeeting()` → `POST /meeting/ask` with `{session_id, message}`. Server `meeting_ask()`:
   - `retrieve()` embeds the question and computes `vectors @ question_vector`. Because every vector was normalised to length 1 in `embed()`, this dot product **is** cosine similarity. `np.argsort` picks the top 3 chunks (`TOP_K`).
   - The 3 chunks are pasted into the prompt and Gemini is called with `MEETING_SYSTEM`, which tells it to answer only from those excerpts.
   - Returns `{answer, sources}`.
3. The page shows the answer with a collapsible "Sources" list and speaks it.

## Typed input

The text box does whatever the current mode does with speech: assistant → `askAssistant()`, translate → `translateText()`, meeting → `askMeeting()`. It's handy for testing without a mic.

## 4. Enquiry mode (Delta Trophies)

The business details and the fields to collect come from `config/business.json`, loaded once at the top of `enquiry.py` (`CONFIG`, `FIELDS`).

**Starting a call**
1. User taps **Start call**. `enquiryMicTap()` → `startCall()` in `static/enquiry.js`.
2. `startCall()` unlocks speech (iOS needs this inside the tap), calls `setupMic()` (checks the browser with `voiceProblems()`, asks for the mic via `getStream()`, and connects an `AnalyserNode` to measure loudness). If the mic fails, the call continues in **text-only** mode with a fix-it message from `micErrorMessage()`.
3. `ensureAwake()` pings `/health` and shows the "waking up" banner if the server is slow (cold start).
4. Page → `POST /enquiry/start` → `start_call()`: `new_call()` creates the in-memory state, `storage.create_call()` creates the database row, and the greeting from the config is returned without any LLM call.

**Each turn (the loop in `startCall()`)**
1. `agentSpeak()` speaks the reply (`speakAsync()`, voice picked by `applyVoice()`). While speaking it watches for a tap (`interruptRequested`), typed text, or (if the checkbox is on) the caller talking for 0.4 s. Any of these stops the speech, and the next turn is marked `interrupted`.
2. `listenTurn()` records with `startRecording()` and checks `micLevel()` every 50 ms. It learns the background noise (`noiseFloor`) and ends the turn when:
   - the caller spoke and then was quiet for 1.3 s (`speech`)
   - nobody spoke for 9 s (`silence`)
   - the caller tapped "Tap when done", or typed an answer (`text`)
3. `sendTurn()` converts the audio with `toWav()` and posts `call_id`, `event`, `interrupted` and the audio or text to `POST /enquiry/turn`.
4. Server `caller_turn()`: `read_audio()` (size limit) → `ai.transcribe_audio()` with `STT_PROMPT` (asks for digits and an `[unclear]` marker) → `handle_turn()`.
5. `handle_turn()` decides the reply, in this order:
   - speech-to-text failed → `technical_problem()`: fixed apology, and the call ends after 3 failures in a row
   - `silence` → "Are you still there?" + the last question (`last_question()`); the 2nd silence ends the call via `finish()`
   - unclear transcript (`is_unclear()`) → `register_unclear()`: re-ask twice, then switch to `callback_mode` and ask only for a phone number, then give up
   - otherwise → `ai.run_tool_loop()` with `system_prompt(call)` (rebuilt every turn with what's collected and what's missing) and the enquiry tools
6. The LLM's tools, all in `enquiry.py`:
   - `tool_record_field()`: stores a detail. Phone numbers go through `normalize_indian_mobile()` in `phone.py`; an invalid one counts as unclear. It returns `read_back()` text so the agent can say the number digit by digit.
   - `tool_mark_unclear()`: the LLM says it couldn't understand; it uses the same re-ask counter.
   - `tool_read_back_summary()`: only works when nothing is missing; remembers the turn in `summary_turn`.
   - `tool_save_lead()`: refuses unless the summary was read in an earlier turn AND `is_clear_yes()` approves the caller's last message. Then it calls `whatsapp_links()` and `storage.save_lead()`.
   - `tool_end_call()`: the caller wants to stop.

   Every tool call and result is logged by `run_enquiry_tool()`.
7. Every line is logged with `storage.log_turn()`: caller turns with `stt_ms`, agent turns with `llm_ms` and `total_ms`. `payload()` builds the response: the reply, `done`, the collected `fields`, `callback_mode`, and the `lead` once it's saved.
8. Back in the page, `showTurn()` shows the transcript and reply, `renderFields()` fills the side panel, and `renderLead()` shows the WhatsApp button. If the request itself failed (network), the page says its own "connection lost, please repeat" line, and gives up after 3 failures.

**After a lead is saved:** `caller_turn()` schedules `send_webhook()` as a background task, so the reply isn't delayed. It POSTs the lead to `LEAD_WEBHOOK_URL` and records the result with `storage.set_webhook_status()`.

**Ending:** the call ends when `done` is true, on **End call** (`hangUp()`), or when the tab closes (`pagehide` → `sendBeacon`). `finishCall()` posts `/enquiry/end` (`end_call()` records `user_hangup` unless another reason was already set) and shows the feedback box. `/enquiry/feedback` → `storage.set_feedback()`.

**Admin (`admin.py`):** `require_admin()` checks the Basic-auth login against `ADMIN_PASSWORD`. `dashboard()` shows `storage.stats()`, `list_leads()` and `list_calls()`. `call_detail()` shows `get_turns()`, and its form posts to `review_call()`, which calls `storage.set_review()` (mark as failed + note).

**Protection (`guards.py`):** `rate_limit()` is added as a dependency on every route that calls Gemini, plus `/admin`. `read_audio()` refuses uploads over 5 MB. `/health` (in `main.py`) never touches Gemini.
