// ---------------------------------------------------------------------------
// Enquiry mode: a hands-free "phone call" with the business's voice agent.
//
// Call loop:  agent speaks -> we listen until the caller stops talking
//             -> send the audio -> agent replies -> repeat, until done.
//
// Uses helpers from index.html: $, esc, addMsg, showError, clearError, api,
// postJSON, toWav, startRecording, getStream, sleep, applyVoice, ensureAwake.
// ---------------------------------------------------------------------------
(() => {
  // Voice activity detection (VAD) settings. Levels are RMS loudness (0..1).
  const VAD = {
    minThreshold: 0.015,  // quietest sound that can count as speech
    speechMs: 250,        // need this much loud audio before we call it speech
    endSilenceMs: 1300,   // caller is done after this much quiet following speech
    noSpeechMs: 9000,     // nothing at all for this long = "silence" turn
    maxTurnMs: 30000,     // hard cap on one answer
    bargeInMs: 400,       // loud audio for this long while the agent talks = interruption
  };

  const E = {
    inCall: false, callId: null, state: 'idle', textOnly: false,
    interruptRequested: false, endTurnRequested: false, pendingText: null,
    netErrors: 0, config: null, lastReply: '',
  };
  let audioCtx = null, analyser = null, levelBuf = null, noiseFloor = 0.005;

  // ---------------------------------------------------------------- UI state
  const STATE_LABELS = {
    idle: 'Ready', connecting: 'Connecting…', listening: 'Listening…',
    thinking: 'Thinking…', speaking: 'Speaking…', error: 'Error',
  };
  const MIC_LABELS = {
    idle: 'Start call', connecting: '…', listening: 'Tap when done',
    thinking: '…', speaking: 'Tap to interrupt', error: 'Start call',
  };

  function setState(state, label) {
    E.state = state;
    const pill = $('callState');
    pill.className = 'pill ' + state;
    pill.textContent = label || STATE_LABELS[state];
    if (window.currentMode() === 'enquiry') $('mic').textContent = E.inCall ? MIC_LABELS[state] : 'Start call';
    $('mic').classList.toggle('recording', state === 'listening');
    $('endCall').disabled = !E.inCall;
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
    await audioCtx.resume();  // must happen inside the click, or the browser keeps it paused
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
  // Speak and wait until finished. Resolves early if interrupted.
  function speakAsync(text) {
    return new Promise((resolve) => {
      if (!('speechSynthesis' in window) || !text) return resolve();
      speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      applyVoice(utter, text);
      // Some browsers occasionally never fire "end": never let the call hang on it.
      const timer = setTimeout(resolve, 5000 + text.length * 90);
      utter.onend = utter.onerror = () => { clearTimeout(timer); resolve(); };
      speechSynthesis.speak(utter);
    });
  }

  // Returns true if the caller interrupted (tap, or talking over the agent).
  async function agentSpeak(text) {
    if (!text) return false;
    setState('speaking');
    let finished = false, loudMs = 0, interrupted = false;
    speakAsync(text).then(() => { finished = true; });
    while (!finished && E.inCall) {
      await sleep(50);
      const bargeIn = $('bargeIn').checked && micLevel() > Math.max(0.06, noiseFloor * 8);
      loudMs = bargeIn ? loudMs + 50 : 0;
      if (E.interruptRequested || loudMs >= VAD.bargeInMs || E.pendingText) {
        interrupted = true;
        break;
      }
    }
    E.interruptRequested = false;
    window.speechSynthesis?.cancel();
    return interrupted;
  }

  // ------------------------------------------------------------- listening
  function takeText() {
    const text = E.pendingText;
    E.pendingText = null;
    return {type: 'text', text};
  }

  // Record one answer. Ends on: quiet after speech, long silence, a tap, or typed text.
  async function listenTurn() {
    setState('listening', E.textOnly ? 'Type your answer below' : undefined);
    E.endTurnRequested = false;
    if (E.textOnly) {
      while (E.inCall && !E.pendingText) await sleep(100);
      return E.inCall ? takeText() : {type: 'aborted'};
    }
    const rec = await startRecording();
    const started = Date.now();
    let voicedMs = 0, lastVoice = 0;
    while (true) {
      await sleep(50);
      const now = Date.now();
      if (!E.inCall) { rec.stop(); return {type: 'aborted'}; }
      if (E.pendingText) { rec.stop(); return takeText(); }

      const level = micLevel();
      $('level').style.width = Math.min(100, level * 600) + '%';
      if (level > speechThreshold()) {
        voicedMs += 50;
        lastVoice = now;
      } else if (voicedMs === 0) {
        noiseFloor = noiseFloor * 0.95 + level * 0.05;  // learn the room's background noise
      }
      const heardSpeech = voicedMs >= VAD.speechMs;
      const done = E.endTurnRequested
        || (heardSpeech && now - lastVoice > VAD.endSilenceMs)
        || now - started > VAD.maxTurnMs;
      if (done) return {type: 'speech', blob: await rec.stop()};
      if (!heardSpeech && now - started > VAD.noSpeechMs) { rec.stop(); return {type: 'silence'}; }
    }
  }

  // ----------------------------------------------------------- server calls
  async function sendTurn(heard, interrupted) {
    const form = new FormData();
    form.append('call_id', E.callId);
    form.append('event', heard.type);
    form.append('interrupted', interrupted ? 'true' : 'false');
    if (heard.type === 'text') form.append('text', heard.text);
    if (heard.type === 'speech') {
      const wav = await toWav(heard.blob);
      if (wav) form.append('audio', wav, 'answer.wav');
    }
    return api('/enquiry/turn', {method: 'POST', body: form});
  }

  // Said by the page itself when the server can't be reached.
  const OFFLINE = {
    en: 'Sorry, I lost the connection. Could you say that again?',
    hi: 'माफ़ कीजिए, कनेक्शन टूट गया। क्या आप दोबारा बोल सकते हैं?',
  };
  const isHindi = (text) => /[ऀ-ॿ]/.test(text || '');

  // ------------------------------------------------------------- the call
  async function startCall() {
    clearError();
    $('feedback').classList.add('hidden');
    $('leadResult').innerHTML = '';
    log.innerHTML = '';
    renderFields({});
    // iOS/Safari only allow speech that starts inside a tap: say "nothing" now to unlock it.
    if ('speechSynthesis' in window) speechSynthesis.speak(new SpeechSynthesisUtterance(' '));
    else showError('This browser cannot speak, so replies will appear as text only.');

    E.textOnly = false;
    setState('connecting');
    try {
      await setupMic();
    } catch (err) {
      E.textOnly = true;
      showError(err.message.replace(/\.?$/, '.') + ' You can still type your answers below.');
    }
    await ensureAwake();

    let data;
    try {
      data = await postJSON('/enquiry/start', {});
    } catch (err) {
      setState('error');
      showError(err.message);
      return;
    }
    E.callId = data.call_id;
    E.inCall = true;
    E.netErrors = 0;
    let reply = data.reply, done = data.done;
    addMsg('bot', esc(reply));

    while (E.inCall) {
      E.lastReply = reply;
      const interrupted = await agentSpeak(reply);
      if (done || !E.inCall) break;
      const heard = await listenTurn();
      if (heard.type === 'aborted' || !E.inCall) break;

      setState('thinking');
      let res;
      try {
        res = await sendTurn(heard, interrupted);
        E.netErrors = 0;
      } catch (err) {
        setState('error');
        showError(err.message);
        if (err.status === 404 || err.status === 429 || ++E.netErrors >= 3) break;  // can't continue
        reply = OFFLINE[isHindi(E.lastReply) ? 'hi' : 'en'];
        continue;
      }
      showTurn(heard, res, interrupted);
      reply = res.reply;
      done = res.done;
    }
    await finishCall();
  }

  function showTurn(heard, res, interrupted) {
    const note = interrupted ? ' <span class="muted">(interrupted)</span>' : '';
    if (heard.type === 'silence') addMsg('sub', '<span class="muted">(no answer)</span>');
    else if (res.transcript) addMsg('user', esc(res.transcript) + note);
    else addMsg('sub', '<span class="muted">(couldn\'t make that out)</span>');
    if (res.error) showError(res.error); else clearError();
    renderFields(res.fields, res.callback_mode);
    if (res.lead) renderLead(res.lead);
    if (res.reply) addMsg('bot', esc(res.reply));
  }

  // Runs once after every call that started: tell the server, ask for feedback.
  async function finishCall() {
    E.inCall = false;
    window.speechSynthesis?.cancel();
    setState(E.state === 'error' ? 'error' : 'idle');  // keep a visible error after a failed call
    postJSON('/enquiry/end', {call_id: E.callId}).catch(() => {});
    resetFeedback();
    $('feedback').classList.remove('hidden');
  }

  function hangUp() {
    E.inCall = false;  // the call loop notices and stops
    window.speechSynthesis?.cancel();
  }

  // ------------------------------------------------------------ side panel
  function renderFields(values = {}, callbackMode = false) {
    const fields = E.config?.fields || [];
    $('leadFields').innerHTML = fields.map(f =>
      `<li><span class="muted">${esc(f.label)}</span><div>${values[f.key] ? esc(values[f.key]) : '—'}</div></li>`
    ).join('');
    $('callbackBadge').classList.toggle('hidden', !callbackMode);
  }

  function renderLead(lead) {
    const label = lead.lead_type === 'callback' ? 'Callback request saved' : 'Enquiry saved';
    $('leadResult').innerHTML =
      `<p>✅ ${label} (#${lead.id})</p>
       <a class="btn wa" href="${esc(lead.wa_link)}" target="_blank" rel="noopener">Send to ${esc(E.config?.business_name || 'us')} on WhatsApp</a>`;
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
      await postJSON('/enquiry/feedback', {call_id: E.callId, rating, comment: $('fbComment').value});
      $('fbStatus').textContent = 'Thanks for the feedback!';
      setTimeout(() => $('feedback').classList.add('hidden'), 1500);
    } catch (err) { $('fbStatus').textContent = err.message; }
  };

  // ----------------------------------------------------- hooks for index.html
  // The big button: start a call, or during a call interrupt / finish your answer.
  window.enquiryMicTap = () => {
    if (!E.inCall) {
      if (E.state !== 'connecting') startCall();
    } else if (E.state === 'speaking') E.interruptRequested = true;
    else if (E.state === 'listening') E.endTurnRequested = true;
  };
  // Typed answers: allowed during a call (also interrupts the agent).
  window.enquiryText = (text) => {
    if (!E.inCall) { showError('Start a call first, then type your answers here.'); return; }
    E.pendingText = text;
  };
  window.enquiryInCall = () => E.inCall || E.state === 'connecting';
  window.enquiryShow = () => setState(E.state);
  $('endCall').onclick = hangUp;
  // Tab closed or reloaded mid-call: sendBeacon still delivers while the page unloads,
  // so the admin page shows "user_hangup" instead of a call that never ended.
  window.addEventListener('pagehide', () => {
    if (E.inCall) navigator.sendBeacon('/enquiry/end', new Blob([JSON.stringify({call_id: E.callId})], {type: 'application/json'}));
  });

  // Load the business name and field labels from the server's config file.
  api('/enquiry/config').then(config => {
    E.config = config;
    $('enquiryTab').textContent = config.business_name + ' Enquiry';
    $('leadTitle').textContent = config.business_name + ' enquiry';
    renderFields({});
  }).catch(() => {});
})();
