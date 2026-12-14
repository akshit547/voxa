// ---------------------------------------------------------------------------
// Enquiry mode: a hands-free "phone call" with the business's voice agent.
//
// Call loop:  agent speaks -> we listen until the caller stops talking
//             -> send the audio -> the reply streams back sentence by sentence,
//             and each sentence is spoken as soon as it arrives -> repeat.
//
// Uses helpers from index.html: $, esc, addMsg, showError, clearError, api,
// postJSON, toWav, startRecording, getStream, sleep, applyVoice, ensureAwake.
// ---------------------------------------------------------------------------
(() => {
  // Voice activity detection (VAD) settings. Levels are RMS loudness (0..1).
  const VAD = {
    minThreshold: 0.015,  // quietest sound that can count as speech
    speechMs: 250,        // need this much loud audio before we call it speech
    endSilenceMs: 800,    // caller is done after this much quiet (was 1300; the server asks for 1400 for phone numbers)
    noSpeechMs: 9000,     // nothing at all for this long = "silence" turn
    maxTurnMs: 30000,     // hard cap on one answer
    bargeInMs: 400,       // loud audio for this long while the agent talks = interruption
  };
  const ACK_AFTER_MS = 1500;  // no answer yet this long after the caller stopped: say "ji, ek second…"

  const call = {
    inCall: false, callId: null, state: 'idle', textOnly: false,
    interruptRequested: false, endTurnRequested: false, pendingText: null,
    netErrors: 0, config: null, lastReply: '', endSilenceMs: VAD.endSilenceMs,
  };
  let audioCtx = null, analyser = null, levelBuf = null, noiseFloor = 0.005;
  const now = () => performance.now();

  // ---------------------------------------------------------------- UI state
  const STATE_LABELS = {
    idle: 'Ready', connecting: 'Connecting…', listening: 'Listening…',
    thinking: 'Thinking…', speaking: 'Speaking…', error: 'Error',
  };
  const MIC_LABELS = {
    idle: 'Start call', connecting: 'Connecting…', listening: 'Tap when done',
    thinking: 'Thinking…', speaking: 'Tap to interrupt', error: 'Start call',
  };

  function setState(state, label) {
    call.state = state;
    const pill = $('callState');
    pill.className = 'pill ' + state;
    pill.textContent = label || STATE_LABELS[state];
    if (window.currentMode() === 'enquiry') {
      $('mic').textContent = call.inCall || state === 'connecting' ? MIC_LABELS[state] : 'Start call';
      $('mic').dataset.state = state;  // colour + animation per state (CSS)
    }
    $('endCall').disabled = !call.inCall;
    if (state !== 'listening') $('level').style.width = '0%';
  }

  // --------------------------------------------- browser + microphone checks
  // Returns a list of problems that make voice impossible. Typing still works.
  function voiceProblems() {
    const problems = [];
    if (!window.isSecureContext) problems.push('the page is not on HTTPS (or localhost)');
    if (!navigator.mediaDevices?.getUserMedia) problems.push('this browser cannot access a microphone');
    if (!window.MediaRecorder) problems.push('this browser cannot record audio (try Chrome, Edge or a recent Safari)');
    if (!(window.AudioContext || window.webkitAudioContext)) problems.push('this browser has no Web Audio support');
    return problems;
  }

  async function setupMic() {
    const problems = voiceProblems();
    if (problems.length) throw new Error('Voice is not available: ' + problems.join('; ') + '.');
    const stream = await getStream();  // throws a friendly message if permission is denied
    if (!audioCtx) {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      analyser = audioCtx.createAnalyser();
      analyser.fftSize = 1024;
      levelBuf = new Float32Array(analyser.fftSize);
      audioCtx.createMediaStreamSource(stream).connect(analyser);
    }
    await audioCtx.resume();  // must happen inside the tap, or the browser keeps it paused
  }

  // Current loudness of the microphone (root mean square of the waveform).
  function micLevel() {
    if (!analyser) return 0;
    analyser.getFloatTimeDomainData(levelBuf);
    let sum = 0;
    for (const x of levelBuf) sum += x * x;
    return Math.sqrt(sum / levelBuf.length);
  }
  // Speech must be clearly louder than the room's background noise.
  const speechThreshold = () => Math.max(VAD.minThreshold, noiseFloor * 3);

  // ------------------------------------------------------------- speaking
  // Speak one sentence and wait until it's finished. onStart fires when audio begins.
  function speakAsync(text, onStart) {
    return new Promise((resolve) => {
      if (!('speechSynthesis' in window) || !text) { onStart?.(); return resolve(); }
      const utter = new SpeechSynthesisUtterance(text);
      applyVoice(utter, text);
      // Some browsers occasionally never fire "end": never let the call hang on it.
      const timer = setTimeout(resolve, 5000 + text.length * 90);
      utter.onstart = () => onStart?.();
      utter.onend = utter.onerror = () => { clearTimeout(timer); resolve(); };
      speechSynthesis.speak(utter);
    });
  }

  // Voice interruption only where the checkbox is visible (it's hidden on phones: echo).
  const bargeInAllowed = () => $('bargeIn').checked && $('bargeIn').offsetParent !== null;

  // Speak one sentence; returns true if the caller interrupted (tap, typing, or talking over it).
  async function speakInterruptible(text, onStart) {
    let finished = false, loudMs = 0;
    speakAsync(text, onStart).then(() => { finished = true; });
    while (!finished && call.inCall) {
      await sleep(50);
      loudMs = bargeInAllowed() && micLevel() > Math.max(0.06, noiseFloor * 8) ? loudMs + 50 : 0;
      if (call.interruptRequested || loudMs >= VAD.bargeInMs || call.pendingText) {
        call.interruptRequested = false;
        window.speechSynthesis?.cancel();
        return true;
      }
    }
    return false;
  }

  function pickAck() {
    const lang = isHindi(call.lastReply) ? 'hi' : 'en';
    const list = call.config?.acknowledgements?.[lang] || ['…'];
    return list[Math.floor(Math.random() * list.length)];
  }

  // Speak a reply while it is still streaming in. Returns true if interrupted.
  async function speakReply(reply, marks) {
    let next = 0, acked = false;
    while (call.inCall) {
      if (next < reply.sentences.length) {
        setState('speaking');
        const interrupted = await speakInterruptible(reply.sentences[next++], () => { marks.audioStart ??= now(); });
        if (interrupted) return true;
      } else if (reply.ended) {
        return false;
      } else if (!acked && next === 0 && marks.eos && now() - marks.eos > ACK_AFTER_MS) {
        // Nothing to say yet: a short "ji, ek second…" so the caller knows they were heard.
        acked = true;
        marks.ack = now();
        setState('speaking');
        if (await speakInterruptible(pickAck())) return true;
        setState('thinking');
      } else {
        await Promise.race([reply.changed(), sleep(100)]);
      }
    }
    return false;
  }

  // ------------------------------------------------------------- listening
  function takeText() {
    const text = call.pendingText;
    call.pendingText = null;
    return {type: 'text', text, eos: now()};
  }

  // Record one answer. Ends on: quiet after speech, long silence, a tap, or typed text.
  async function listenTurn() {
    setState('listening', call.textOnly ? 'Type your answer below' : undefined);
    call.endTurnRequested = false;
    if (call.textOnly) {
      while (call.inCall && !call.pendingText) await sleep(100);
      return call.inCall ? takeText() : {type: 'aborted'};
    }
    const rec = await startRecording();
    const started = Date.now();
    let voicedMs = 0, lastVoice = 0;
    while (true) {
      await sleep(50);
      const t = Date.now();
      if (!call.inCall) { rec.stop(); return {type: 'aborted'}; }
      if (call.pendingText) { rec.stop(); return takeText(); }

      const level = micLevel();
      $('level').style.width = Math.min(100, level * 600) + '%';
      if (level > speechThreshold()) {
        voicedMs += 50;
        lastVoice = t;
      } else if (voicedMs === 0) {
        noiseFloor = noiseFloor * 0.95 + level * 0.05;  // learn the room's background noise
      }
      const heardSpeech = voicedMs >= VAD.speechMs;
      const done = call.endTurnRequested
        || (heardSpeech && t - lastVoice > call.endSilenceMs)
        || t - started > VAD.maxTurnMs;
      if (done) {
        const eos = now();  // "end of speech detected": all timings are measured from here
        return {type: 'speech', blob: await rec.stop(), eos};
      }
      if (!heardSpeech && t - started > VAD.noSpeechMs) { rec.stop(); return {type: 'silence', eos: now()}; }
    }
  }

  // ----------------------------------------------------- streaming the reply
  // A reply fills up while the server streams: transcript, sentences, then "done".
  function newReply(heard, interrupted) {
    let waiters = [];
    return {
      heard, interrupted, sentences: [], final: null, ended: false, netError: null, bubble: null,
      changed: () => new Promise(r => waiters.push(r)),
      notify() { waiters.splice(0).forEach(w => w()); },
    };
  }

  function handleEvent(ev, reply, marks) {
    if (ev.type === 'transcript') {
      const note = reply.interrupted ? ' <span class="muted">(interrupted)</span>' : '';
      if (reply.heard.type === 'silence') addMsg('sub', '<span class="muted">(no answer)</span>');
      else if (ev.text) addMsg('user', esc(ev.text) + note);
      else addMsg('sub', '<span class="muted">(couldn\'t make that out)</span>');
    } else if (ev.type === 'sentence') {
      marks.firstSentence ??= now();
      reply.sentences.push(ev.text);
      reply.bubble ??= addMsg('bot', '');
      reply.bubble.textContent += (reply.bubble.textContent ? ' ' : '') + ev.text;
    } else if (ev.type === 'error') {
      showError(ev.message);
    } else if (ev.type === 'done') {
      reply.final = ev;
    }
    reply.notify();
  }

  // POST the turn and read the NDJSON stream line by line as it arrives.
  async function sendTurn(heard, interrupted, reply, marks) {
    try {
      const form = new FormData();
      form.append('call_id', call.callId);
      form.append('event', heard.type);
      form.append('interrupted', interrupted ? 'true' : 'false');
      if (heard.type === 'text') form.append('text', heard.text);
      if (heard.type === 'speech') {
        const wav = await toWav(heard.blob);
        if (wav) form.append('audio', wav, 'answer.wav');
      }
      marks.sent = now();
      let res;
      try {
        res = await fetch('/enquiry/turn', {method: 'POST', body: form});
      } catch (e) {
        throw Object.assign(new Error('Cannot reach the server. Check your internet connection.'), {status: 0});
      }
      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        throw Object.assign(new Error(data.detail || `Request failed (${res.status})`), {status: res.status});
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      while (true) {
        const {value, done} = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, {stream: true});
        let newline;
        while ((newline = buffer.indexOf('\n')) >= 0) {
          const line = buffer.slice(0, newline);
          buffer = buffer.slice(newline + 1);
          if (line.trim()) handleEvent(JSON.parse(line), reply, marks);
        }
      }
    } catch (err) {
      reply.netError = err;
    }
    reply.ended = true;
    reply.notify();
  }

  // Send the browser's timings for this turn (all measured from the end of speech).
  function reportTiming(reply, marks) {
    const turnSeq = reply.final?.turn_seq;
    if (!marks.eos || !turnSeq) return;
    const since = (t) => (t ? Math.round(t - marks.eos) : null);
    postJSON('/enquiry/timing', {
      call_id: call.callId, turn_seq: turnSeq, prep_ms: since(marks.sent),
      first_sentence_ms: since(marks.firstSentence), ack_ms: since(marks.ack), audio_start_ms: since(marks.audioStart),
    }).catch(() => {});
  }

  // Said by the page itself when the server can't be reached.
  const OFFLINE = {
    en: 'Sorry, I lost the connection. Could you say that again?',
    hi: 'माफ़ कीजिए, कनेक्शन टूट गया। क्या आप दोबारा बोल सकते हैं?',
  };
  const isHindi = (text) => /[ऀ-ॿ]/.test(text || '');
  const fixedReply = (text, final = null) => Object.assign(newReply({}, false), {sentences: [text], ended: true, final});

  // Starting a call is the first request after a cold start: retry once if the server was asleep.
  async function startRequest() {
    try {
      return await postJSON('/enquiry/start', {});
    } catch (err) {
      if (![0, 502, 503, 504].includes(err.status)) throw err;
      setState('connecting', 'Waking up the server…');
      await ensureAwake();
      return postJSON('/enquiry/start', {});
    }
  }

  // ------------------------------------------------------------- the call
  async function startCall() {
    clearError();
    $('feedback').classList.add('hidden');
    $('leadResult').innerHTML = '';
    log.innerHTML = '';
    renderFields({}, false, null);
    window.unlockAudio();  // iOS/Safari: speech must first start inside a tap

    call.textOnly = false;
    setState('connecting');
    try {
      await setupMic();
    } catch (err) {
      call.textOnly = true;
      showError(err.message.replace(/\.?$/, '.') + ' You can still type your answers below.');
    }
    if (!('speechSynthesis' in window)) showError('This browser cannot speak, so replies will appear as text only.');
    await ensureAwake();

    let data;
    try {
      data = await startRequest();
    } catch (err) {
      setState('error');
      showError(err.message);
      return;
    }
    call.callId = data.call_id;
    call.inCall = true;
    call.netErrors = 0;
    call.endSilenceMs = VAD.endSilenceMs;
    addMsg('bot', esc(data.reply));
    let reply = fixedReply(data.reply, data), marks = {};

    while (call.inCall) {
      const interrupted = await speakReply(reply, marks);
      if (!call.inCall) break;
      while (!reply.ended) await reply.changed();  // need the final state (fields, done) before listening
      reportTiming(reply, marks);
      call.lastReply = reply.sentences.join(' ') || call.lastReply;

      if (reply.netError) {
        const err = reply.netError;
        setState('error');
        showError(err.message);
        if ([404, 409, 429].includes(err.status) || ++call.netErrors >= 3) break;  // can't continue
        reply = fixedReply(OFFLINE[isHindi(call.lastReply) ? 'hi' : 'en']);
        continue;
      }
      call.netErrors = 0;
      const final = reply.final || {};
      renderFields(final.fields, final.callback_mode, final.progress);
      if (final.lead) renderLead(final.lead);
      if (final.done) break;
      call.endSilenceMs = final.end_silence_ms || VAD.endSilenceMs;

      const heard = await listenTurn();
      if (heard.type === 'aborted' || !call.inCall) break;
      setState('thinking');
      marks = {eos: heard.eos};
      reply = newReply(heard, interrupted);
      sendTurn(heard, interrupted, reply, marks);  // not awaited: speaking starts with the first sentence
    }
    await finishCall();
  }

  // Runs once after every call that started: tell the server, ask for feedback.
  async function finishCall() {
    call.inCall = false;
    window.speechSynthesis?.cancel();
    setState(call.state === 'error' ? 'error' : 'idle');  // keep a visible error after a failed call
    postJSON('/enquiry/end', {call_id: call.callId}).catch(() => {});
    resetFeedback();
    $('feedback').classList.remove('hidden');
  }

  function hangUp() {
    call.inCall = false;  // the call loop notices and stops
    window.speechSynthesis?.cancel();
  }

  // ---------------------------------------------------------- details panel
  function renderFields(values = {}, callbackMode = false, progress = null) {
    const fields = call.config?.fields || [];
    $('leadFields').innerHTML = fields.map(f =>
      `<li class="${values[f.key] ? 'filled' : ''}"><span class="muted">${esc(f.label)}</span><div>${values[f.key] ? esc(values[f.key]) : '—'}</div></li>`
    ).join('');
    $('callbackBadge').classList.toggle('hidden', !callbackMode);
    const [got, total] = progress || [0, fields.length];
    $('progressText').textContent = `${got}/${total} details collected`;
    $('progressBar').style.width = (total ? (100 * got) / total : 0) + '%';
  }

  function renderLead(lead) {
    const label = {callback: 'Callback request saved', partial: 'Partial details saved'}[lead.lead_type] || 'Enquiry saved';
    $('leadResult').innerHTML =
      `<p>✅ ${label} (#${lead.id})</p>
       <a class="btn wa" href="${esc(lead.wa_link)}" target="_blank" rel="noopener">Send to ${esc(call.config?.business_name || 'us')} on WhatsApp</a>`;
    $('detailsPanel').open = true;  // show the result even if the panel was collapsed
  }

  // -------------------------------------------------------------- feedback
  let rating = null;
  function resetFeedback() {
    rating = null;
    $('fbComment').value = '';
    $('fbStatus').textContent = '';
    document.querySelectorAll('.fb-rate').forEach(b => b.classList.remove('active'));
  }
  document.querySelectorAll('.fb-rate').forEach(btn => btn.onclick = () => {
    rating = btn.dataset.rating;
    document.querySelectorAll('.fb-rate').forEach(b => b.classList.toggle('active', b === btn));
  });
  $('fbSend').onclick = async () => {
    if (!rating) { $('fbStatus').textContent = 'Pick 👍 or 👎 first.'; return; }
    try {
      await postJSON('/enquiry/feedback', {call_id: call.callId, rating, comment: $('fbComment').value});
      $('fbStatus').textContent = 'Thanks for the feedback!';
      setTimeout(() => $('feedback').classList.add('hidden'), 1500);
    } catch (err) { $('fbStatus').textContent = err.message; }
  };

  // ----------------------------------------------------- hooks for index.html
  // The big button: start a call, or during a call interrupt / finish your answer.
  window.enquiryMicTap = () => {
    if (!call.inCall) {
      if (call.state !== 'connecting') startCall();
    } else if (call.state === 'speaking') call.interruptRequested = true;
    else if (call.state === 'listening') call.endTurnRequested = true;
  };
  // Typed answers: allowed during a call (also interrupts the agent).
  window.enquiryText = (text) => {
    if (!call.inCall) { showError('Start a call first, then type your answers here.'); return; }
    call.pendingText = text;
  };
  window.enquiryInCall = () => call.inCall || call.state === 'connecting';
  window.enquiryShow = () => setState(call.state);
  $('endCall').onclick = hangUp;
  // Tab closed or reloaded mid-call: sendBeacon still delivers while the page unloads,
  // so the admin page shows "user_hangup" instead of a call that never ended.
  window.addEventListener('pagehide', () => {
    if (call.inCall) navigator.sendBeacon('/enquiry/end', new Blob([JSON.stringify({call_id: call.callId})], {type: 'application/json'}));
  });

  // Load the business name, field labels, hints and privacy note from the server's config file.
  api('/enquiry/config').then(config => {
    call.config = config;
    $('enquiryTab').textContent = config.business_name + ' Enquiry';
    $('leadTitle').textContent = config.business_name + ' enquiry';
    $('privacy').textContent = config.privacy_note || '';
    $('hints').innerHTML = (config.starter_hints || []).map(h =>
      `<button type="button" class="hint">“${esc(h)}”</button>`).join('');
    document.querySelectorAll('.hint').forEach((b, i) => b.onclick = () => {
      $('textInput').value = config.starter_hints[i];  // handy for testing without a mic
      $('textInput').focus();
    });
    renderFields({}, false, null);
  }).catch(() => {});
})();
