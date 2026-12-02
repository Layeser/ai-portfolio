"use strict";
// Voice agent front end: record in the browser, stream each turn's events (SSE over fetch), render the conversation,
// the live trace and the workspace.

const $ = (id) => document.getElementById(id);
const els = { messages: $("messages"), empty: $("empty"), chips: $("chips"), mic: $("mic"), ring: $("ring"),
  status: $("status"), typed: $("typed"), text: $("text"), speak: $("speak"), trace: $("trace"),
  workspace: $("workspace"), models: $("models"), language: $("language") };

const EXAMPLES = [
  "Ajoute une réunion avec Paul demain à 15h",
  "What do I have tomorrow?",
  "Rappelle-moi d'appeler le dentiste vendredi à 9h",
  "Draft an email to Sarah to move our lunch to next week",
  "Marque le rapport mensuel comme terminé",
  "Supprime la tâche sur le contrat Dupont",
];

let session = null, busy = false, recorder = null, chunks = [], stream = null, audioCtx = null, raf = null,
  startedAt = 0, timer = null, lastState = null, currentTurn = null, turnLang = "en";

// ------------------------------------------------------------------------------------------------ helpers
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
function setStatus(text, rec = false) { els.status.textContent = text; els.status.classList.toggle("rec", rec); }
function setBusy(b) { busy = b; els.mic.classList.toggle("busy", b); }
function scroll(node) { node.scrollTop = node.scrollHeight; }
function short(v, n = 160) { const s = typeof v === "string" ? v : JSON.stringify(v); return s.length > n ? s.slice(0, n) + "…" : s; }
function argsText(args) { return Object.entries(args || {}).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", "); }

// ------------------------------------------------------------------------------------------------ session
async function init() {
  EXAMPLES.forEach((t) => { const c = el("button", "chip", t); c.onclick = () => sendText(t); els.chips.append(c); });
  try {
    const r = await fetch("/api/session", { method: "POST" });
    const s = await r.json();
    session = s.session;
    els.models.innerHTML = "";
    [`ASR: ${s.asr}`, `LLM: ${s.llm}`, "TTS: Piper (local)"].forEach((t) => els.models.append(el("span", "pill", t)));
    renderWorkspace(s.state);
  } catch (e) { setStatus("Server unreachable: is `make ui` running?"); }
}

// ------------------------------------------------------------------------------------------------ recording
async function startRecording() {
  if (busy || recorder) return;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
  } catch (e) { setStatus("Microphone not available: allow it in the browser, or type below."); return; }
  chunks = [];
  recorder = new MediaRecorder(stream);
  recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  recorder.onstop = onRecorded;
  recorder.start();
  els.mic.classList.add("recording");
  els.mic.setAttribute("aria-label", "Stop and send");
  startedAt = performance.now();
  timer = setInterval(() => setStatus(`Listening… ${((performance.now() - startedAt) / 1000).toFixed(1)} s — click to send`, true), 100);
  meter(stream);
}

function stopRecording() {
  if (!recorder) return;
  recorder.stop();
  stream.getTracks().forEach((t) => t.stop());
  clearInterval(timer); cancelAnimationFrame(raf);
  els.mic.classList.remove("recording"); els.mic.setAttribute("aria-label", "Start recording");
  els.ring.style.transform = "scale(1)";
}

function meter(s) {
  audioCtx = audioCtx || new AudioContext();
  const src = audioCtx.createMediaStreamSource(s), an = audioCtx.createAnalyser();
  an.fftSize = 512; src.connect(an);
  const buf = new Float32Array(an.fftSize);
  const tick = () => {
    an.getFloatTimeDomainData(buf);
    const rms = Math.sqrt(buf.reduce((a, x) => a + x * x, 0) / buf.length);
    els.ring.style.transform = `scale(${1 + Math.min(rms * 6, 0.6)})`;
    raf = requestAnimationFrame(tick);
  };
  tick();
}

async function onRecorded() {
  const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
  recorder = null;
  if (blob.size < 2000) { setStatus("Too short: click, speak, then click again."); return; }
  const form = new FormData();
  form.append("session", session); form.append("audio", blob, "speech.webm"); form.append("speak", els.speak.checked);
  form.append("language", els.language.value);
  await runTurn("/api/turn", form, URL.createObjectURL(blob));
}

function sendText(text) {
  if (busy || !text.trim()) return;
  const form = new FormData();
  form.append("session", session); form.append("text", text); form.append("speak", els.speak.checked);
  form.append("language", els.language.value);
  runTurn("/api/turn", form, null);
}

// ------------------------------------------------------------------------------------------------ a turn
async function runTurn(url, form, recordingUrl) {
  setBusy(true);
  setStatus(recordingUrl ? "Transcribing…" : "Thinking…");
  els.empty?.remove();
  currentTurn = newTurnCard();
  currentTurn.recordingUrl = recordingUrl;
  try {
    const r = await fetch(url, { method: "POST", body: form });
    if (!r.ok) throw new Error(await r.text());
    const reader = r.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const block = buf.slice(0, i); buf = buf.slice(i + 2);
        const ev = /^event: (.*)$/m.exec(block)?.[1], data = /^data: (.*)$/m.exec(block)?.[1];
        if (ev && data) handle(ev, JSON.parse(data));
      }
    }
  } catch (e) { addError(`Request failed: ${e.message}`); }
  setBusy(false);
  if (!els.status.classList.contains("rec")) setStatus("Ready");
}

function handle(ev, d) {
  if (ev === "heard") {
    turnLang = d.lang;
    addUser(d);
    step("🎙", d.typed ? "Typed text" : "Speech → text",
         d.typed ? `language guessed: ${d.lang.toUpperCase()}` :
         `“${d.text}” — ${d.lang.toUpperCase()} (${Math.round(d.lang_probability * 100)} %), ${d.seconds} s of audio`,
         d.ms);
    setStatus("Agent working…");
  } else if (ev === "trace") {
    traceEvent(d);
  } else if (ev === "pending") {
    addConfirm(d);
    setStatus("Waiting for your confirmation");
  } else if (ev === "answer") {
    currentTurn.answerNode = addBot(d.text);
  } else if (ev === "speech") {
    const audio = new Audio(`data:audio/wav;base64,${d.wav}`);
    if (currentTurn.answerNode) attachPlay(currentTurn.answerNode, audio);
    audio.play().catch(() => {});
  } else if (ev === "state") {
    renderWorkspace(d);
  } else if (ev === "done") {
    finishTurn(d);
  } else if (ev === "error") {
    addError(d.message);
  }
}

// ------------------------------------------------------------------------------------------------ chat
function addUser(d) {
  const m = el("div", "msg user", d.text || "(nothing heard)");
  const meta = el("div", "meta");
  meta.append(el("span", "lang", d.lang.toUpperCase()));
  meta.append(el("span", "", d.typed ? "typed" : `voice · ${d.seconds} s · heard in ${d.ms} ms`));
  if (currentTurn.recordingUrl) {
    const b = el("button", "play", "▶ my recording");
    b.onclick = () => new Audio(currentTurn.recordingUrl).play();
    meta.append(b);
  }
  m.append(meta);
  els.messages.append(m); scroll(els.messages);
}
function addBot(text) {
  const m = el("div", "msg bot", text);
  els.messages.append(m); scroll(els.messages);
  return m;
}
function attachPlay(node, audio) {
  const meta = el("div", "meta");
  const b = el("button", "play", "🔊 replay");
  b.onclick = () => { audio.currentTime = 0; audio.play(); };
  meta.append(b); node.append(meta);
}
function addError(text) { const m = el("div", "msg error", text); els.messages.append(m); scroll(els.messages); }

function addConfirm(actions) {
  const node = $("confirm-tpl").content.firstElementChild.cloneNode(true);
  const list = node.querySelector(".confirm-list");
  actions.forEach((a) => list.append(el("li", "", a.detail)));
  const answer = (approve) => {
    node.classList.add("done");
    node.querySelectorAll("button").forEach((b) => (b.disabled = true));
    node.querySelector(".confirm-title").textContent = approve ? "Confirmed" : "Cancelled";
    const form = new FormData();
    form.append("session", session); form.append("approve", approve); form.append("lang", turnLang);
    form.append("speak", els.speak.checked);
    runTurn("/api/confirm", form, null);
  };
  node.querySelector(".yes").onclick = () => answer(true);
  node.querySelector(".no").onclick = () => answer(false);
  els.messages.append(node); scroll(els.messages);
}

// ------------------------------------------------------------------------------------------------ trace
function newTurnCard() {
  els.trace.querySelector(".hint")?.remove();
  const card = el("div", "turn");
  const head = el("div", "turn-head");
  head.append(el("span", "", new Date().toLocaleTimeString()), el("span", "total", ""));
  card.append(head);
  els.trace.prepend(card);
  return { card, head };
}

function step(icon, title, detail, ms, err = false) {
  const s = el("div", "step" + (err ? " err" : ""));
  s.append(el("span", "icon", icon));
  const what = el("div", "what");
  what.append(el("div", "title", title));
  if (detail) what.append(el("div", "code", detail));
  s.append(what, el("span", "ms", ms !== undefined && ms !== null ? `${ms} ms` : ""));
  currentTurn.card.append(s);
}

function traceEvent(d) {
  if (d.node === "agent") {
    if (d.error) step("⚠️", "LLM error → fallback answer", d.error, d.ms, true);
    else if (d.tool_calls) step("🧠", "LLM decides", d.tool_calls.map((c) => `${c.name}(${argsText(c.args)})`).join("\n"), d.ms);
    else step("💬", "LLM answers", d.answer + (d.note ? ` (${d.note})` : ""), d.ms);
  } else if (d.node === "tool") {
    const bad = d.result && (d.result.error || d.result.refused);
    step(bad ? "⛔" : "🔧", d.name, short(d.result, 220), d.ms, !!d.result?.error);
  } else if (d.node === "confirm") {
    step("🛡️", `Human confirmation: ${d.approved ? "approved" : "refused"}`, d.actions.join(", "));
  }
}

function finishTurn(t) {
  if (t.tts_ms) step("🔊", "Text → speech", "Piper, local voice", t.tts_ms);
  const total = (t.asr_ms || 0) + (t.agent_ms || 0) + (t.tts_ms || 0);
  if (!total) return;
  currentTurn.head.querySelector(".total").textContent = `${(total / 1000).toFixed(2)} s`;
  const bar = el("div", "bar"), legend = el("div", "legend");
  const parts = [["asr", "speech → text", t.asr_ms], ["agent", "agent + tools", t.agent_ms], ["tts", "text → speech", t.tts_ms]]
    .filter(([, , v]) => v);
  parts.forEach(([k, label, v]) => {
    const sp = el("span", k); sp.style.width = `${(100 * v) / total}%`; bar.append(sp);
    const lg = el("span", ""); lg.append(el("i", k), `${label} ${v} ms`); legend.append(lg);
  });
  currentTurn.card.append(bar, legend);
}

// ------------------------------------------------------------------------------------------------ workspace
function renderWorkspace(state) {
  const before = lastState ? new Set(Object.values(lastState).flat().map((r) => JSON.stringify(r))) : null;
  lastState = state;
  els.workspace.innerHTML = "";
  const section = (title, rows, render) => {
    const s = el("div", "ws-section");
    s.append(el("h3", "", `${title} (${rows.length})`));
    if (!rows.length) s.append(el("div", "none", "—"));
    rows.forEach((r) => {
      const row = render(r);
      if (before && !before.has(JSON.stringify(r))) row.classList.add("fresh");
      s.append(row);
    });
    els.workspace.append(s);
  };
  const row = (main, sub, badge) => {
    const r = el("div", "ws-row");
    const left = el("span", "", main);
    if (badge) { left.append(" "); left.append(badge); }
    r.append(left, el("span", "sub2", sub || ""));
    return r;
  };
  section("Tasks", state.tasks, (t) => {
    const r = row(t.title, t.due ? `due ${t.due}` : "", t.priority === "high" ? el("span", "badge high", "high") : null);
    if (t.done) r.classList.add("done");
    return r;
  });
  section("Calendar", state.events, (e) => row(e.title, `${e.date}${e.time ? " " + e.time : ""}`));
  section("Reminders", state.reminders, (r) => row(r.text, r.at));
  section("E-mails", state.drafts, (d) => row(`To ${d.recipient}: ${d.subject}`, "", el("span", `badge ${d.status}`, d.status)));
  section("Notes", state.notes, (n) => row(n.text, n.tags));
}

// ------------------------------------------------------------------------------------------------ wiring
els.mic.onclick = () => (recorder ? stopRecording() : startRecording());
els.typed.onsubmit = (e) => { e.preventDefault(); const t = els.text.value; els.text.value = ""; sendText(t); };
document.querySelectorAll(".tab").forEach((tab) => (tab.onclick = () => {
  document.querySelectorAll(".tab").forEach((t) => { t.classList.toggle("active", t === tab); t.setAttribute("aria-selected", t === tab); });
  document.querySelectorAll(".tabpane").forEach((p) => p.classList.toggle("active", p.id === tab.dataset.tab));
}));
// push-to-talk: hold Space (outside the text box)
document.addEventListener("keydown", (e) => {
  if (e.code === "Space" && !e.repeat && document.activeElement !== els.text) { e.preventDefault(); startRecording(); }
});
document.addEventListener("keyup", (e) => {
  if (e.code === "Space" && document.activeElement !== els.text) { e.preventDefault(); stopRecording(); }
});
init();
