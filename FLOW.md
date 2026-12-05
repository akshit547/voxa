# How Voxa works (request flow)

There are only two code files:

- `static/index.html`: the page. It records audio, calls the backend, shows results, and speaks replies.
- `main.py`: the FastAPI server. It talks to OpenAI (Whisper + embeddings) and Anthropic (Claude).

## Shared pieces

**Session.** When the page loads it creates a random `SESSION_ID` (saved in `sessionStorage`, so one per tab) and sends it with every request. On the server, `get_session()` looks it up in the `SESSIONS` dict, creating an empty one the first time. A session holds:
- `history`: the Claude conversation for assistant mode
- `reminders`: reminders created by the `set_reminder` tool
- `sent`: simulated messages from the `send_message` tool
- `meeting`: the meeting's text chunks and their embedding vectors

Everything is in memory, so restarting the server clears it.

**API wrappers.** Every external call goes through one small function that wraps it in `try/except` and turns failures into an `HTTPException` with a readable message:
- `whisper_transcribe()`: audio bytes → text (OpenAI `whisper-1`)
- `embed()`: list of texts → matrix of normalised vectors (OpenAI `text-embedding-3-small`)
- `claude_call()`: one Claude Messages API request
- `openai_client()` / `claude_client()` create the clients on first use and report a clear error if a key is missing.

The page's `api()` function reads that error's `detail` and `showError()` displays it in the red box.

**Recording.** `startRecording()` starts a `MediaRecorder` on the mic and returns a `stop()` that resolves with the audio `Blob`. For modes that need continuous chunks, `chunkLoop()` repeatedly records N seconds, stops, and starts again. (We restart the recorder instead of using `MediaRecorder` timeslices because only the first timeslice contains the file header, and Whisper needs a complete file.) Chunks are processed one after another in a queue so results show up in order, while recording continues.

**Speaking.** `speak()` uses the browser's `SpeechSynthesis`. It picks a `pa-IN` voice if the text is in Gurmukhi script, otherwise a `hi-IN` voice if one exists, otherwise the default voice.

---

## 1. Assistant mode

1. User presses and holds the mic button. The `pointerdown` handler calls `startRecording()`.
2. User releases. `releaseMic()` stops the recorder and gets the audio blob.
3. Page → `POST /transcribe` with the audio. Server: `transcribe()` → `whisper_transcribe()` → returns `{text}`.
4. Page → `POST /chat` with `{session_id, message: text}` (`askAssistant()`). Server: `chat()` → `run_assistant()`.
5. `run_assistant()` is the **tool loop**:
   - Append the user message to `history`.
   - Call Claude with the `TOOLS` list (`claude_call()`).
   - If Claude's `stop_reason` is `"tool_use"`, run every requested tool with `run_tool()` (which looks up the function in `TOOL_FUNCS`), append the results as a `tool_result` user turn, and call Claude again.
   - When Claude stops asking for tools, return its text. The loop is capped at `MAX_TOOL_ROUNDS`.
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
   - `POST /transcribe` → `transcribe()` → `whisper_transcribe()` gives the Hindi/Punjabi text.
   - `POST /translate` with `{text}` → `translate()` calls `claude_call()` with `TRANSLATE_SYSTEM` (a translate-only prompt) → returns `{english}`.
   - The page adds a subtitle line: original text small and grey, English large.
3. User releases. `releaseMic()` sets `holding = false`, the loop records its final partial chunk, processes it, and stops.

This is chunked, not true streaming: each subtitle appears a few seconds after it was spoken. Translation calls do not use or change the assistant `history`.

## 3. Meeting mode

**Recording:**
1. User clicks **Start meeting**. Page → `POST /meeting/start` → `meeting_start()` resets `session["meeting"]`.
2. `chunkLoop()` records 10-second chunks while `meetingRunning` is true.
3. Each chunk → `sendMeetingChunk()` → `POST /meeting/chunk` (audio + session_id). Server `meeting_chunk()`:
   - `whisper_transcribe()` → text
   - `embed([text])` → one normalised vector
   - appends the text to `meeting["chunks"]` and stacks the vector onto the `meeting["vectors"]` numpy matrix (one row per chunk)
4. User clicks **End meeting**. `meetingRunning = false`; the loop sends the last chunk, then the page calls `POST /meeting/end` → `meeting_end()`, which returns the chunk count.

**Asking questions** (hold the mic, or type and press Send):
1. For voice: `releaseMic()` → `POST /transcribe` to get the question text.
2. `askMeeting()` → `POST /meeting/ask` with `{session_id, message}`. Server `meeting_ask()`:
   - `retrieve()` embeds the question and computes `vectors @ question_vector`. Because every vector was normalised to length 1 in `embed()`, this dot product **is** cosine similarity. `np.argsort` picks the top 3 chunks (`TOP_K`).
   - The 3 chunks are pasted into the prompt and Claude is called with `MEETING_SYSTEM`, which tells it to answer only from those excerpts.
   - Returns `{answer, sources}`.
3. The page shows the answer with a collapsible "Sources" list and speaks it.

## Typed input

The text box does whatever the current mode does with speech: assistant → `askAssistant()`, translate → `translateText()`, meeting → `askMeeting()`. It's handy for testing without a mic.
