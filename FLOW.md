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

The business details, the fields to collect (with their questions in English and Hindi), the starter hints, the privacy note and the "ji, ek second" phrases all come from `config/business.json`, loaded at the top of `enquiry.py` (`CONFIG`, `FIELDS`).

**Starting a call**
1. User taps **Start call**. `enquiryMicTap()` → `startCall()` in `static/enquiry.js`.
2. `startCall()`:
   - calls `unlockAudio()`, because iOS needs speech to start inside a tap
   - calls `setupMic()`, which checks the browser with `voiceProblems()`, asks for the mic via `getStream()`, and connects an `AnalyserNode` to measure loudness
   - if the mic fails, continues in **text-only** mode with a fix-it message from `micErrorMessage()`
3. `ensureAwake()` pings `/health` and shows the "waking up" banner on a cold start. `startRequest()` retries `POST /enquiry/start` once if the server was asleep.
4. Server `start_call()`: the daily call cap (`daily_call_limit`), `new_call()` (in-memory state), `storage.create_call()`. The greeting comes from the config, with no LLM call.

**Each turn (the loop in `startCall()`)**
1. `speakReply()` speaks the reply **sentence by sentence while it is still streaming in**:
   - Each sentence goes through `speakInterruptible()`, which stops on a tap, typed text, or (desktop checkbox) the caller talking over it.
   - If nothing has arrived 1.5 s after the caller stopped (`ACK_AFTER_MS`), it says a short acknowledgement from the config (`pickAck()`).
2. `listenTurn()` records and checks `micLevel()` every 50 ms. The turn ends after `call.endSilenceMs` of quiet: 800 ms normally, or 1400 ms when the server says a phone number is coming (`end_silence_ms`). It also ends after 9 s with no speech (`silence`), on a tap, or on typed text. It returns `eos`, the moment the end of speech was detected; every browser timing is measured from there.
3. `sendTurn()` converts the audio with `toWav()`, posts it to `POST /enquiry/turn`, and **reads the response line by line** as it arrives (NDJSON). `handleEvent()` shows the transcript, adds each sentence to the reply, and keeps the final `done` event.
4. Server `caller_turn()`:
   - `read_audio()` (size limit), then takes the call's lock, so only one turn runs at a time.
   - Then it streams `events()`: `ai.transcribe_audio()` → a `transcript` event → `turn_events()`.
5. `turn_events()` → `choose_reply()` checks, in order:
   - speech-to-text failed → `technical_problem()`
   - call too long (`MAX_TURNS` / `MAX_CALL_SECONDS`) → end, which saves a partial lead if there's a phone number
   - `silence` → "are you still there?"; the 2nd silence ends the call
   - unclear transcript → `register_unclear()` + `compose()`: re-ask twice, then callback mode, then give up
   - otherwise → `llm_reply()`
6. `llm_reply()` is **one streaming Gemini call** (`ai.gemini_stream()`):
   - The history is trimmed to the last `HISTORY_TURNS` caller turns (`trim_history()`), because the system prompt already lists what's collected.
   - Text is split into sentences as it streams (`pop_sentences()`). Each sentence passes `guard_sentence()`, which replaces invented money amounts, and is sent at once.
   - Tool calls are run with `run_enquiry_tool()`. A tool can ask the server to say one of its own exact lines (`"say"`).
   - `after_tools()` picks the line and `compose()` writes it from the config: the phone read-back (`phone_confirm_text()`), the summary (`summary_text()`), the next question, a re-ask, "saved" or "goodbye". The language comes from the model's text, or from `caller_lang()`.
   - So there is **no second LLM call** after a tool runs.
7. Tools (`enquiry.py`):
   - `tool_record_field()`: phone numbers go through `normalize_indian_mobile()`; an invalid one counts as unclear.
   - `tool_mark_unclear()`
   - `tool_read_back_summary()`
   - `tool_save_lead()`: refuses unless the summary was read in an earlier turn AND `is_clear_yes()` approves the caller's last message.
   - `tool_end_call()`
8. After the reply: if the call is ending, `finish()` runs, saving a **partial lead** when there's a phone number but no confirmed lead. Then, on the background thread: the agent line is logged (`storage.log_turn()`) and the server's timings are saved (`storage.save_latency()`), with a `[latency]` log line. The `done` event carries:
   - `fields` and `progress` ("4/7")
   - `callback_mode` and `lead`
   - `end_silence_ms`
   - `timing`
9. In the page, the loop waits for `done`, calls `reportTiming()` (`POST /enquiry/timing` → `client_timing()`, which stores the browser's numbers in the same latency row), then `renderFields()` and `renderLead()`, then listens again.

**Saving a lead:** `save_lead_record()` builds the WhatsApp links (`whatsapp_links()`), saves the lead immediately (`storage.save_lead()`), and starts `send_webhook()` on its own thread.

**Ending:** the call ends when `done` is true, on **End call** (`hangUp()`), or when the tab closes (`pagehide` → `sendBeacon`). `finishCall()` posts `/enquiry/end` (`hang_up()` → `finish()`) and shows the feedback box (`/enquiry/feedback` → `storage.set_feedback()`).

**Latency measurement**
- Server (`turn_events()`): `stt_ms`, `llm_first_token_ms`, `llm_done_ms`, `thought_tokens` (the model's hidden "thinking"), `server_ms`.
- Browser (`reportTiming()`), all from the end of speech: `prep_ms` (request sent), `first_sentence_ms`, `ack_ms`, `audio_start_ms` (the answer starts playing).
- Both are stored in the `latency` table, printed as `[latency]` lines, and summarised on `/admin`. `scripts/run_conversations.py` measures the text path from outside.

**Admin (`admin.py`):**
- `require_admin()` checks the Basic-auth login against `ADMIN_PASSWORD`.
- `dashboard()` shows the stats, the latency medians (`storage.latency_summary()`), the leads and the calls.
- `call_detail()` shows the per-turn latency (`get_latency()`), the transcript (`get_turns()`), and the mark-as-failed form (`review_call()`).
- `leads_csv()` and `failed_csv()` export CSV (`csv_cell()` blocks spreadsheet formulas).

**Protection (`guards.py`):** `rate_limit()` (per minute) on every route that costs Gemini quota, `daily_call_limit()` when starting a call, `read_audio()` (5 MB cap), `invented_amounts()` (the price check). `/health` never touches Gemini.
