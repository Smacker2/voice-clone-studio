(() => {
  const $ = (id) => document.getElementById(id);
  const cfg = { audio_exts: [".wav",".mp3",".m4a",".aac",".ogg",".oga",".opus",".flac",".webm",".weba",".wma"],
                video_exts: [".mp4",".webm",".mov",".avi"], max_sample_seconds: 30, max_text_chars: 1000 };
  let sample = null;          // the ACTIVE voice from the catalog (or null)
  let modelReady = false, busy = false, generating = false, preloading = false;

  // ------------------------------------------------------------------ status
  function setPill(el, textEl, cls, text) { el.className = "pill " + cls; textEl.textContent = text; }
  let statusTimer = 0;
  function pollStatusSoon() { clearTimeout(statusTimer); statusTimer = setTimeout(pollStatus, 300); }
  async function pollStatus() {
    try {
      const s = await (await fetch("/api/status")).json();
      Object.assign(cfg, { audio_exts: s.audio_exts, video_exts: s.video_exts,
                           max_sample_seconds: s.max_sample_seconds, max_text_chars: s.max_text_chars });
      if (!$("lang").options.length) {
        for (const [code, name] of Object.entries(s.languages)) $("lang").add(new Option(name, code));
        $("lang").value = "en";
        $("audioExtList").textContent = cfg.audio_exts.map(e => e.slice(1)).slice(0, 6).join(", ") + ", …";
      }
      if (!s.ffmpeg) showBanner(s.ffmpeg_message); 
      else if (s.status === "error") showBanner("The voice model failed to load: " + s.error);
      else hideBanner();
      if (!s.youtube) { $("ytBtn").disabled = true; $("ytBtn").title = "yt-dlp is not installed"; }
      const pre = s.preload || {};
      preloading = pre.state === "waiting" || pre.state === "loading";
      $("modelPill").title = pre.state === "error" ? "Preload problem: " + (pre.error || "") : "";
      if (preloading && !generating) setPill($("modelPill"), $("modelPillText"), "loading", pre.message || "Loading models…");
      else if (!generating && s.load && s.load.waiting > 0) setPill($("modelPill"), $("modelPillText"), "loading", "Waiting for another model to finish loading…");
      else if (!generating && pre.state === "ready" && pre.models_loaded && s.status !== "error") setPill($("modelPill"), $("modelPillText"), "ready", "Ready");
      else if (generating && s.status === "loading") setPill($("modelPill"), $("modelPillText"), "loading", s.message || "Loading the model…");
      else if (generating) setPill($("modelPill"), $("modelPillText"), "generating", "Generating…");
      else if (s.status === "ready") setPill($("modelPill"), $("modelPillText"), "ready", "Model ready");
      else if (s.status === "idle") setPill($("modelPill"), $("modelPillText"), "ready", "Model ready (loads on use)");
      else if (s.status === "error") setPill($("modelPill"), $("modelPillText"), "error", "Error");
      else setPill($("modelPill"), $("modelPillText"), "loading", s.message || "Model loading…");
      if (s.device) { $("devicePill").hidden = false; $("devicePill").textContent = s.device === "cuda" ? "GPU" : "CPU (slower)"; }
      modelReady = s.status === "ready" || s.status === "idle";  // idle = not in memory yet; the first generate loads it
    } catch (e) {
      setPill($("modelPill"), $("modelPillText"), "error", "Server unreachable");
    }
    updateGen();
    clearTimeout(statusTimer);
    statusTimer = setTimeout(pollStatus, modelReady && !preloading ? 8000 : 1500);
  }
  function showBanner(t) { $("banner").textContent = t; $("banner").hidden = false; }
  function hideBanner() { $("banner").hidden = true; }

  // -------------------------------------------------------------------- tabs
  document.querySelectorAll(".tab").forEach(t => t.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(x => { x.classList.toggle("active", x === t); x.setAttribute("aria-selected", x === t); });
    document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === "panel-" + t.dataset.tab));
  }));

  // ------------------------------------------------------------- sample flow
  const STEPS = {
    audio:   ["Uploading…", "Preparing sample…"],
    video:   ["Uploading…", "Extracting audio…"],
    youtube: ["Downloading audio…", "Extracting audio…"],
  };
  function showSteps(kind, idx) {            // idx: active step; >= length means all done
    const ol = $("steps"); ol.hidden = false; ol.innerHTML = "";
    STEPS[kind].forEach((txt, i) => {
      const li = document.createElement("li");
      li.className = i < idx ? "done" : i === idx ? "active" : "";
      li.innerHTML = '<span class="s"></span><span></span>';
      li.lastChild.textContent = i < idx ? txt.replace("…", "") + " ✓" : txt;
      ol.appendChild(li);
    });
  }
  function sampleError(msg) {
    $("steps").hidden = true; $("sampleError").textContent = msg; $("sampleError").hidden = false;
    busy = false; updateGen();
  }
  function sampleOk(r) {
    busy = false;
    $("steps").hidden = true; $("sampleError").hidden = true;
    $("sampleBox").hidden = false;
    $("sampleTitle").textContent = "Saved as “" + r.voice.name + "” · " + r.duration.toFixed(1) + " s";
    const fmt = (t) => { t = Math.max(0, Math.round(t)); const h = Math.floor(t/3600), m = Math.floor(t%3600/60), sec = t%60;
      return (h?h+":":"") + String(m).padStart(h?2:1,"0") + ":" + String(sec).padStart(2,"0"); };
    const src = r.extracted_from_video ? "Audio extracted from video" : r.from_youtube ? (r.clip_start != null ? `Audio from YouTube (${fmt(r.clip_start)}–${fmt(r.clip_end)})` : "Audio from YouTube") : "Audio sample";
    $("sampleSub").textContent = src + (r.trimmed ? ` · trimmed to the first ${cfg.max_sample_seconds} s of ${r.source_duration.toFixed(0)} s` : "") +
      (r.duration < 6 ? " · short sample: 6–30 s gives a better clone" : "") + " · now the active voice";
    $("samplePlayer").src = r.url + "?t=" + Date.now();
    refreshCatalog();
  }
  function clearSample() { $("sampleBox").hidden = true; $("samplePlayer").removeAttribute("src"); }
  $("clearSample").onclick = clearSample;

  function extOf(name) { const m = /\.[^.]+$/.exec(name || ""); return m ? m[0].toLowerCase() : ""; }
  function startSample() { clearSample(); $("sampleError").hidden = true; busy = true; updateGen(); }

  function uploadFile(file, kind) {
    const allowed = kind === "video" ? cfg.video_exts : cfg.audio_exts;
    const ext = extOf(file.name);
    if (!allowed.includes(ext)) {
      return sampleError(`Unsupported ${kind} file type "${ext || "none"}". Allowed: ${allowed.join(", ")}.`);
    }
    startSample(); showSteps(kind, 0);
    const fd = new FormData(); fd.append("file", file, file.name); fd.append("kind", kind);
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/sample");
    xhr.upload.onload = () => showSteps(kind, 1);
    xhr.onerror = () => sampleError("Could not reach the local server.");
    xhr.onload = () => {
      let j = {}; try { j = JSON.parse(xhr.responseText); } catch (e) {}
      if (xhr.status === 200) { showSteps(kind, 2); sampleOk(j); }
      else sampleError(j.detail || "Upload failed (" + xhr.status + ").");
    };
    xhr.send(fd);
  }

  function setupDrop(kind) {
    const zone = $("drop-" + kind), input = $("file-" + kind);
    zone.addEventListener("click", () => input.click());
    zone.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
    ["dragenter", "dragover"].forEach(ev => zone.addEventListener(ev, e => { e.preventDefault(); zone.classList.add("over"); }));
    ["dragleave", "drop"].forEach(ev => zone.addEventListener(ev, e => { e.preventDefault(); zone.classList.remove("over"); }));
    zone.addEventListener("drop", e => { const f = e.dataTransfer.files[0]; if (f) uploadFile(f, kind); });
    input.addEventListener("change", () => { if (input.files[0]) uploadFile(input.files[0], kind); input.value = ""; });
  }
  setupDrop("audio"); setupDrop("video");
  $("file-audio").accept = "audio/*,.wav,.mp3,.m4a,.aac,.ogg,.opus,.flac,.webm,.wma";
  $("file-video").accept = "video/*,.mp4,.webm,.mov,.avi";

  // ---------------------------------------------------------------- YouTube
  const YT_RE = /^(https?:\/\/)?((www|m|music)\.)?(youtube\.com|youtu\.be)\//i;
  function parseTimestamp(s) {
    s = (s || "").trim();
    if (!s) return null;
    if (/^\d+(\.\d+)?$/.test(s)) {
      const n = Number(s);
      if (n < 0 || !isFinite(n)) throw new Error("Times cannot be negative.");
      return n;
    }
    const hms = /^(\d+):([0-5]?\d):([0-5]?\d(?:\.\d+)?)$/.exec(s);
    if (hms) return (+hms[1]) * 3600 + (+hms[2]) * 60 + Number(hms[3]);
    const ms = /^(\d+):([0-5]?\d(?:\.\d+)?)$/.exec(s);
    if (ms) return (+ms[1]) * 60 + Number(ms[2]);
    throw new Error("Enter a time as mm:ss or h:mm:ss (for example 0:30 or 1:02:00).");
  }
  function youtubeRange() {
    const start = parseTimestamp($("ytStart").value) ?? 0;
    const end = parseTimestamp($("ytEnd").value);
    if (start < 0) throw new Error("Start time cannot be negative.");
    if (end != null && end <= start) throw new Error("End time must be after the start time.");
    return { start, end };
  }
  async function fetchYoutube() {
    const url = $("ytUrl").value.trim();
    if (!url) return sampleError("Paste a YouTube link first.");
    if (!YT_RE.test(url)) return sampleError("Only youtube.com and youtu.be links are supported.");
    let start, end;
    try { ({ start, end } = youtubeRange()); }
    catch (e) { return sampleError(e.message); }
    startSample(); showSteps("youtube", 0);
    try {
      const r = await fetch("/api/sample-url", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ url, start, end }) });
      const j = await r.json();
      if (!r.ok) return sampleError(j.detail || "Request failed.");
      for (;;) {
        await new Promise(res => setTimeout(res, 700));
        const jr = await (await fetch("/api/job/" + j.job_id)).json();
        if (jr.step === "error") return sampleError(jr.error);
        if (jr.step === "done") { showSteps("youtube", 2); return sampleOk(jr.result); }
        showSteps("youtube", jr.step === "extracting" ? 1 : 0);
      }
    } catch (e) { sampleError("Could not reach the local server."); }
  }
  $("ytBtn").onclick = fetchYoutube;
  ["ytUrl", "ytStart", "ytEnd"].forEach(id => $(id).addEventListener("keydown", e => { if (e.key === "Enter") fetchYoutube(); }));

  // --------------------------------------------------------------- recording
  let rec = null, chunks = [], stream = null, actx = null, analyser = null, raf = 0, t0 = 0, timerId = 0;
  const canvas = $("meter"), g = canvas.getContext("2d");
  function drawIdle() {
    g.clearRect(0, 0, canvas.width, canvas.height); g.strokeStyle = "#2a3354"; g.lineWidth = 2;
    g.beginPath(); g.moveTo(0, canvas.height / 2); g.lineTo(canvas.width, canvas.height / 2); g.stroke();
  }
  drawIdle();
  function drawWave() {
    const buf = new Uint8Array(analyser.fftSize); analyser.getByteTimeDomainData(buf);
    g.clearRect(0, 0, canvas.width, canvas.height);
    const grad = g.createLinearGradient(0, 0, canvas.width, 0); grad.addColorStop(0, "#7c6cff"); grad.addColorStop(1, "#4cc9f0");
    g.strokeStyle = grad; g.lineWidth = 2.5; g.beginPath();
    for (let i = 0; i < buf.length; i++) {
      const x = i / (buf.length - 1) * canvas.width, y = buf[i] / 255 * canvas.height;
      i ? g.lineTo(x, y) : g.moveTo(x, y);
    }
    g.stroke(); raf = requestAnimationFrame(drawWave);
  }
  const fmt = (s) => Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0");
  // 1.4.5: the app never records from a virtual cable. While Live runs the cable is the Windows default microphone, so
  // the default cannot be trusted: pick a real microphone by id (saved choice, else the first non-virtual input).
  const MIC_KEY = "pvMicChoice";
  function savedMic() { try { return JSON.parse(localStorage.getItem(MIC_KEY) || "null") || {}; } catch (e) { return {}; } }
  async function listInputs() {
    let devs = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === "audioinput");
    if (!devs.some(d => d.label)) {            // names stay hidden until the page has had microphone permission once
      try { (await navigator.mediaDevices.getUserMedia({ audio: true })).getTracks().forEach(t => t.stop()); } catch (e) { return devs; }
      devs = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === "audioinput");
    }
    return devs;
  }
  async function pickRealMic() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices || !window.PVMic) return null;
    const devs = await listInputs();
    if (!devs.some(d => d.label)) return null;
    let hint = "";
    try { const info = await api("/api/discord-plugin/mic"); hint = (info && info.real_mic) || ""; } catch (e) { /* ignore */ }
    const sv = savedMic();
    const m = window.PVMic.chooseMic(devs, { savedId: sv.id, savedLabel: sv.label, hintLabel: hint });
    if (!m) throw new Error("Only virtual microphones were found. Connect your real microphone.");
    return m;
  }
  function micConstraints() {
    return {
      echoCancellation: vset.echo_cancellation !== false,
      noiseSuppression: vset.noise_suppression !== false,
      autoGainControl: vset.auto_gain_control !== false
    };
  }
  async function openMic(audio) {
    const m = await pickRealMic();
    const c = { ...micConstraints(), ...(audio || {}) };
    return navigator.mediaDevices.getUserMedia({ audio: m ? { ...c, deviceId: { exact: m.deviceId } } : c });
  }
  // Audio settings: which microphone the app listens to
  async function loadMicList() {
    const sel = $("micDevice"); if (!sel || !navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
    let devs = [];
    try { devs = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === "audioinput"); } catch (e) { /* ignore */ }
    const real = window.PVMic ? window.PVMic.realInputs(devs) : [];
    const sv = savedMic();
    sel.innerHTML = "";
    sel.add(new Option("Auto (first real microphone)", ""));
    real.forEach(d => sel.add(new Option(d.label, d.deviceId)));
    sel.value = real.some(d => d.deviceId === sv.id) ? sv.id : "";
    const hidden = devs.some(d => d.kind === "audioinput") && !devs.some(d => d.label);
    $("micHint").textContent = hidden
      ? "Microphone names appear after you record or start Live once and allow microphone access. Until then the app picks a real microphone for you."
      : "The app only ever listens to a real microphone, never to the virtual cable (virtual devices are hidden here).";
  }
  if ($("micDevice")) {
    $("micDevice").onchange = () => {
      const o = $("micDevice").selectedOptions[0];
      try { localStorage.setItem(MIC_KEY, JSON.stringify($("micDevice").value ? { id: $("micDevice").value, label: o.textContent } : {})); } catch (e) { /* ignore */ }
    };
    if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) navigator.mediaDevices.addEventListener("devicechange", loadMicList);
  }
  async function startRec() {
    if (!navigator.mediaDevices || !window.MediaRecorder) {
      return sampleError("Recording is not supported in this browser. Use Chrome, Edge, Firefox or Safari, or upload a file.");
    }
    try { stream = await openMic(); }
    catch (e) { return sampleError("Microphone access was blocked or no microphone was found. Allow mic access for this page, or upload a file."); }
    clearSample(); $("sampleError").hidden = true;
    actx = new (window.AudioContext || window.webkitAudioContext)();
    analyser = actx.createAnalyser(); analyser.fftSize = 1024;
    actx.createMediaStreamSource(stream).connect(analyser);
    chunks = []; rec = new MediaRecorder(stream);
    rec.ondataavailable = e => e.data.size && chunks.push(e.data);
    rec.onstop = onRecStop; rec.start();
    t0 = Date.now(); drawWave();
    timerId = setInterval(() => {
      const s = (Date.now() - t0) / 1000; $("recTimer").textContent = fmt(s);
      if (s >= cfg.max_sample_seconds + 15) stopRec();
    }, 200);
    $("recBtn").classList.add("on"); $("recLabel").textContent = "Stop";
    $("recHint").textContent = "Recording… speak naturally for 6–30 seconds.";
  }
  function stopRec() { if (rec && rec.state !== "inactive") rec.stop(); }
  function onRecStop() {
    clearInterval(timerId); cancelAnimationFrame(raf); drawIdle();
    stream.getTracks().forEach(t => t.stop()); actx.close();
    $("recBtn").classList.remove("on"); $("recLabel").textContent = "Record again";
    $("recHint").textContent = "Click Record, speak naturally, then click Stop.";
    const mime = rec.mimeType || "audio/webm";
    const ext = mime.includes("ogg") ? ".ogg" : mime.includes("mp4") ? ".m4a" : ".webm";
    uploadFile(new File(chunks, "recording" + ext, { type: mime }), "audio");
  }
  $("recBtn").onclick = () => (rec && rec.state === "recording") ? stopRec() : startRec();

  // ---------------------------------------------------------------- generate
  const text = $("text");
  function updateGen() {
    $("count").textContent = text.value.length + " / " + cfg.max_text_chars;
    const ok = modelReady && sample && text.value.trim() && !busy && !generating;
    $("genBtn").disabled = !ok;
    $("genHint").textContent = !modelReady ? "Waiting for the model to finish loading…" :
      !sample ? "Add a voice sample first." : !text.value.trim() ? "Type some text to speak." : "Ready when you are.";
  }
  text.addEventListener("input", updateGen);
  $("genBtn").onclick = async () => {
    generating = true; $("genError").hidden = true; $("result").hidden = true;
    $("genBtn").disabled = true; $("genBtn").querySelector(".spinner").hidden = false; $("genLabel").textContent = "Generating…";
    $("genProgress").hidden = false;
    setPill($("modelPill"), $("modelPillText"), "generating", "Generating…");
    try {
      const r = await fetch("/api/generate", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ voice_id: sample.id, text: text.value, language: $("lang").value }) });
      const j = await r.json();
      if (!r.ok) throw new Error(j.detail || "Generation failed.");
      $("resultPlayer").src = j.url; $("downloadBtn").href = j.url + "?download=1";
      $("resultMeta").textContent = `Done · ${j.duration.toFixed(1)} s of audio generated in ${j.seconds_taken} s`;
      $("result").hidden = false; $("resultPlayer").play().catch(() => {});
    } catch (e) {
      $("genError").textContent = e.message; $("genError").hidden = false;
    } finally {
      generating = false; $("genProgress").hidden = true; $("genBtn").querySelector(".spinner").hidden = true;
      $("genLabel").textContent = "Generate speech";
      setPill($("modelPill"), $("modelPillText"), "ready", "Model ready"); updateGen();
    }
  };

  // ------------------------------------------------------------ catalog
  const SRC_LABEL = { audio: "Audio", video: "Video", youtube: "YouTube" };
  let voices = [];
  // 1.4.6 voice pictures
  function avatarEl(v, cls) {
    const d = document.createElement("span"); d.className = "avatar " + (cls || "");
    if (v && v.avatar_url) { const im = document.createElement("img"); im.src = v.avatar_url; im.alt = ""; im.loading = "lazy"; im.onerror = () => { im.remove(); d.classList.add("ph"); d.textContent = initials(v.name); }; d.appendChild(im); }
    else { d.classList.add("ph"); d.textContent = initials(v ? v.name : ""); let h = 0; for (const c of (v ? v.name : "")) h = (h * 31 + c.charCodeAt(0)) % 360; d.style.setProperty("--ph-hue", h); }
    return d;
  }
  function initials(name) { const w = String(name || "?").trim().split(/\s+/).filter(Boolean); return ((w[0] || "?")[0] + (w[1] ? w[1][0] : "")).toUpperCase(); }
  function pickAvatar(v) {
    const inp = document.createElement("input"); inp.type = "file"; inp.accept = "image/jpeg,image/png,image/webp";
    inp.onchange = async () => {
      const f = inp.files && inp.files[0]; if (!f) return;
      if (f.size > 10 * 1024 * 1024) { alert("That picture is larger than 10 MB. Please pick a smaller one."); return; }
      const fd = new FormData(); fd.append("file", f);
      try { await api("/api/voices/" + v.id + "/avatar", { method: "POST", body: fd }); refreshCatalog(); }
      catch (e) { alert("Couldn't use that picture: " + e.message); }
    };
    inp.click();
  }
  async function removeAvatar(v) {
    try { await api("/api/voices/" + v.id + "/avatar", { method: "DELETE" }); refreshCatalog(); } catch (e) { alert(e.message); }
  }
  function renderActive() {
    document.querySelectorAll("[data-active-voice]").forEach(el => {
      el.textContent = "";
      if (sample) el.appendChild(avatarEl(sample, "xs"));
      el.appendChild(document.createTextNode("Active voice: " + (sample ? sample.name : "none")));
      el.classList.toggle("none", !sample);
    });
    if (sample) setPill($("samplePill"), $("samplePillText"), "ok", "Voice: " + sample.name);
    else setPill($("samplePill"), $("samplePillText"), "neutral", "No sample");
    updateGen(); updateLiveBtn();
  }
  async function api(path, opts) {
    const r = await fetch(path, opts); const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.detail || ("Request failed (" + r.status + ")"));
    return j;
  }
  async function refreshCatalog() {
    try {
      const j = await api("/api/voices");
      voices = j.voices; sample = voices.find(v => v.id === j.active) || null;
    } catch (e) { voices = []; sample = null; }
    renderCatalog(); renderActive();
    if ($("libPanel") && $("libPanel").open) loadLibrary();
  }
  let previewAudio = null;
  let previewBtn = null;
  function stopAllPlayback() {
    try { if (previewAudio) { previewAudio.pause(); previewAudio.currentTime = 0; } } catch (e) {}
    ["samplePlayer", "resultPlayer", "testPlayer", "testOrigPlayer"].forEach((id) => {
      const el = document.getElementById(id);
      if (el && !el.paused) { try { el.pause(); el.currentTime = 0; } catch (e) {} }
    });
    const sb = document.getElementById("testStopBtn"); if (sb) sb.hidden = true;
    try { libStop(); } catch (e) {}
  }
  function renderCatalog() {
    const box = $("voices"); box.innerHTML = "";
    $("voicesEmpty").hidden = voices.length > 0;
    [...voices].reverse().forEach(v => {
      const card = document.createElement("div");
      card.className = "vcard" + (sample && sample.id === v.id ? " active" : "");
      const nameRow = document.createElement("div"); nameRow.className = "vname";
      const av = avatarEl(v, "md"); av.title = v.avatar_url ? "Change picture" : "Add a picture";
      av.onclick = (e) => { e.stopPropagation(); pickAvatar(v); }; nameRow.appendChild(av);
      const nm = document.createElement("span"); nm.textContent = v.name; nameRow.appendChild(nm);
      if (sample && sample.id === v.id) { const b = document.createElement("span"); b.className = "badge"; b.textContent = "ACTIVE"; nameRow.appendChild(b); }
      const meta = document.createElement("div"); meta.className = "vmeta";
      meta.textContent = (SRC_LABEL[v.source] || v.source) + " · " + v.duration.toFixed(1) + " s · " + new Date(v.created).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
      const act = document.createElement("div"); act.className = "vactions";
      const mk = (label, fn, cls) => { const b = document.createElement("button"); b.className = "btn " + (cls || ""); b.textContent = label;
        b.onclick = (e) => { e.stopPropagation(); fn(b); }; act.appendChild(b); return b; };
      mk("▶ Preview", (b) => {
        if (previewAudio && previewBtn === b && !previewAudio.paused) { stopAllPlayback(); return; }
        stopAllPlayback();
        previewAudio = new Audio("/api/voices/" + v.id + "/preview");
        previewBtn = b; b.textContent = "■ Stop";
        const reset = () => { if (previewBtn === b) { b.textContent = "▶ Preview"; previewBtn = null; } };
        previewAudio.onended = reset; previewAudio.onpause = reset; previewAudio.onerror = reset;
        previewAudio.play().catch(reset);
      });
      if (!(sample && sample.id === v.id)) mk("Use this voice", async () => { await api("/api/voices/" + v.id + "/select", { method: "POST" }); refreshCatalog(); });
      mk("🎓 Train this voice", () => openTrain(v));
      mk("📦 Export voice", () => openBundle(v));
      mk("✎ Rename", () => startRename(v, nameRow, nm));
      mk(v.avatar_url ? "🖼 Change picture" : "🖼 Add picture", () => pickAvatar(v));
      if (v.avatar_url) mk("Remove picture", () => removeAvatar(v));
      mk("🗑 Delete", () => confirmDelete(v), "danger");
      card.onclick = async () => { if (!(sample && sample.id === v.id)) { await api("/api/voices/" + v.id + "/select", { method: "POST" }); refreshCatalog(); } };
      card.append(nameRow, meta);
      const tst = v.training || {};
      if (v.trained || ["preparing", "starting", "running"].includes(tst.status)) {
        const trow = document.createElement("div"); trow.className = "vmeta";
        if (v.trained) {
          const c = document.createElement("span"); c.className = "qchip trained";
          c.textContent = v.trained.use && v.trained.compatible ? "🎓 Trained" : "🎓 Trained (using base model)";
          c.title = "Fine-tuned for " + v.trained.steps + " steps on " + (v.trained.seconds || 0).toFixed(0) + " s of clean speech. Open Train this voice to switch or delete it.";
          trow.appendChild(c);
        }
        if (["preparing", "starting", "running"].includes(tst.status)) {
          const c = document.createElement("span"); c.className = "qchip training";
          c.textContent = "Training " + (tst.total ? Math.floor(100 * (tst.step || 0) / tst.total) : 0) + "%";
          trow.appendChild(c);
        }
        card.appendChild(trow);
      }
      const q = v.ref_quality;
      if (q) {
        const row = document.createElement("div"); row.className = "vmeta";
        const chip = document.createElement("span"); chip.className = "qchip " + (q.grade || "ok");
        const kind = q.mode === "single" ? "Clean single take" : q.mode === "stitched" ? "Stitched" : "Reference";
        chip.textContent = kind + " · " + (q.prepared_s || 0).toFixed(0) + " s";
        chip.title = "What the voice engine actually hears: " + (q.prepared_s || 0).toFixed(1) + " s prepared from " + (q.original_s || 0).toFixed(1) + " s recorded. Your original recording is never changed.";
        row.appendChild(chip); card.appendChild(row);
        if (q.warnings && q.warnings.length) {
          const ul = document.createElement("ul"); ul.className = "qwarn";
          q.warnings.forEach(w => { const li = document.createElement("li"); li.textContent = w.text; ul.appendChild(li); });
          card.appendChild(ul);
        }
        if (q.guidance && (q.grade !== "good" || (q.warnings && q.warnings.length))) {
          const g = document.createElement("p"); g.className = "qguide"; g.textContent = q.guidance; card.appendChild(g);
        }
      }
      card.appendChild(act); box.appendChild(card);
    });
  }
  function startRename(v, row, nm) {
    const inp = document.createElement("input"); inp.value = v.name; inp.maxLength = 60;
    nm.replaceWith(inp); inp.focus(); inp.select(); inp.onclick = e => e.stopPropagation();
    let done = false;
    const finish = async (save) => {
      if (done) return; done = true;
      if (save && inp.value.trim() && inp.value.trim() !== v.name) {
        try { await api("/api/voices/" + v.id, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: inp.value }) }); }
        catch (e) { alert(e.message); }
      }
      refreshCatalog();
    };
    inp.onkeydown = e => { if (e.key === "Enter") finish(true); if (e.key === "Escape") finish(false); };
    inp.onblur = () => finish(true);
  }
  async function confirmDelete(v) {
    const dlg = $("confirmDlg");
    $("confirmText").textContent = "“" + v.name + "” and its saved sample will be permanently deleted from this computer.";
    // 1.4.2: ask what to do with the voice's stored Library files (the full original and training clips)
    let mine = [];
    try { const l = await api("/api/library"); mine = l.items.filter(i => i.voice === v.id && !i.current_sample); } catch (e) {}
    const bytes = mine.reduce((a, i) => a + (i.disk_bytes || 0), 0);
    $("confirmLibRow").hidden = !mine.length; $("confirmLib").checked = false;
    $("confirmLibText").textContent = mine.length ? "Also delete its " + mine.length + " stored Library file(s) (" + fmtMB(bytes) + "). If unticked they stay in the Library and can be moved to another voice." : "";
    dlg.returnValue = ""; dlg.showModal();
    dlg.onclose = async () => {
      if (dlg.returnValue === "ok") {
        try { await api("/api/voices/" + v.id + (mine.length && $("confirmLib").checked ? "?delete_library=true" : ""), { method: "DELETE" }); } catch (e) { alert(e.message); }
        refreshCatalog(); refreshQueue(); if ($("libPanel").open) loadLibrary();
      }
    };
  }

  // ------------------------------------------------------------ modes
  const catalogCard = $("catalogCard");
  document.querySelectorAll(".mode").forEach(m => m.addEventListener("click", () => {
    document.querySelectorAll(".mode").forEach(x => x.classList.toggle("active", x === m));
    const live = m.dataset.mode === "live";
    $("view-studio").hidden = live; $("view-live").hidden = !live;
    if (live) { $("view-live").insertBefore(catalogCard, $("view-live").children[1]); loadAudio(); loadPlugin(); }
    else $("sampleCard").after(catalogCard);
  }));

  // ------------------------------------------------------------ outputs (monitor + virtual mic)
  let audioInfo = null;
  async function loadAudio() {
    try { audioInfo = await api("/api/audio"); } catch (e) { return; }
    const mon = $("monDevice"), vir = $("virtDevice");
    const c = audioInfo.config;
    mon.innerHTML = ""; vir.innerHTML = "";
    mon.add(new Option("Auto (your real speakers or headset)", "auto"));
    audioInfo.devices.forEach(d => {
      if (!d.virtual) mon.add(new Option(d.name, d.id));       // never offer a virtual cable as the monitor
      vir.add(new Option(d.name + (d.virtual ? "  (virtual)" : ""), d.id));
    });
    mon.add(new Option("This browser's default output (follows Windows' default)", "browser"));
    if (!audioInfo.devices.length) vir.add(new Option(audioInfo.available ? "No output devices found" : "No audio backend (see setup)", ""));
    mon.value = c.monitor_device; vir.value = c.virtual_device || "";
    $("monEnabled").checked = c.monitor_enabled; $("monVol").value = Math.round(c.monitor_volume * 100); $("monVolVal").textContent = $("monVol").value + "%";
    $("monStatus").textContent = audioInfo.monitor_status + (audioInfo.monitor_warning ? " — " + audioInfo.monitor_warning : "");
    loadMicList();
    const vs = $("virtStatus"); vs.textContent = audioInfo.virtual_status; vs.className = "vstatus " + (audioInfo.virtual_ready ? "ok" : "bad");
    $("virtHint").textContent = audioInfo.virtual_ready ? audioInfo.virtual_hint : "Install a virtual cable (see “Virtual microphone setup” below), restart the app, then pick it here.";
  }
  async function saveAudio() {
    const body = { monitor_enabled: $("monEnabled").checked, monitor_device: $("monDevice").value,
                   monitor_volume: $("monVol").value / 100, virtual_device: $("virtDevice").value };
    $("monVolVal").textContent = $("monVol").value + "%";
    try { audioInfo = await api("/api/audio", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }); } catch (e) {}
    if (audioInfo) {
      $("monStatus").textContent = audioInfo.monitor_status + (audioInfo.monitor_warning ? " — " + audioInfo.monitor_warning : "");
      const vs = $("virtStatus"); vs.textContent = audioInfo.virtual_status; vs.className = "vstatus " + (audioInfo.virtual_ready ? "ok" : "bad");
      $("virtHint").textContent = audioInfo.virtual_ready ? audioInfo.virtual_hint : "";
    }
    if (browserGain) browserGain.gain.value = $("monEnabled").checked && $("monDevice").value === "browser" ? $("monVol").value / 100 : 0;
  }
  ["monEnabled", "monDevice", "virtDevice"].forEach(id => $(id).addEventListener("change", saveAudio));
  $("monVol").addEventListener("input", saveAudio);
  $("toneBtn").onclick = async () => {
    try { const j = await api("/api/audio/test-tone", { method: "POST" }); const d = j.delivered;
      $("toneRes").textContent = " monitor: " + (d.monitor ? "sent" : "off/browser") + " · virtual mic: " + (d.virtual ? "sent" : "no device");
    } catch (e) { $("toneRes").textContent = " " + e.message; }
  };

  // ------------------------------------------------------------ Discord audio plugin
  const PLUGIN_STEPS = {
    windows: ["Checking for the virtual cable…", "Downloading the official driver…", "Extracting…", "Checking the signature…",
              "Installing the driver (approve the one Windows prompt)…", "Waiting for the CABLE devices…", "Setting up this app…"],
    macos:   ["Installing BlackHole…", "Checking for BlackHole 2ch…"],
    linux:   ["Checking for a virtual microphone…"],
  };
  let pluginInfo = null, pluginBusy = false;
  function pluginStepIndex(os, step) {
    if (os === "windows") {
      const order = { starting: 0, checking: 0, downloading: 1, extracting: 2, verifying: 3, launching: 4, installing: 4, detecting: 5, configuring: 6 };
      if (step in order) return order[step];
      if (["done", "need_reboot", "error"].includes(step)) return 7;
      return 0;
    }
    if (os === "macos") {
      if (step === "installing" || step === "starting") return 0;
      if (step === "detecting") return 1;
      if (["done", "need_reboot", "need_manual", "error"].includes(step)) return 2;
      return 0;
    }
    return ["done", "missing", "error"].includes(step) ? 1 : 0;
  }
  function renderPluginSteps(os, step, err) {
    const ol = $("pluginSteps");
    const labels = PLUGIN_STEPS[os] || PLUGIN_STEPS.linux;
    const idx = pluginStepIndex(os, step);
    if (!step || step === "idle") { ol.hidden = true; return; }
    ol.hidden = false; ol.innerHTML = "";
    labels.forEach((txt, i) => {
      const li = document.createElement("li");
      const finished = step === "done" || (step === "need_reboot" && i < idx);
      li.className = err && i === Math.min(idx, labels.length - 1) ? "active" : (i < idx || finished ? "done" : i === idx ? "active" : "");
      li.innerHTML = '<span class="s"></span><span></span>';
      li.lastChild.textContent = i < idx || finished ? txt.replace("…", "") + " ✓" : txt;
      ol.appendChild(li);
    });
  }
  function renderPluginBar(job) {
    const wrap = $("pluginBarWrap"), bar = $("pluginBar"), pct = $("pluginPct");
    const running = job && !["idle", "done", "error", "need_reboot", "need_manual", "missing"].includes(job.step);
    const v = job && typeof job.progress === "number" ? Math.max(0, Math.min(100, job.progress)) : null;
    const show = (running && v !== null) || (job && job.step === "done");
    wrap.hidden = !show; pct.hidden = !show;
    if (show) { const w = job.step === "done" ? 100 : v; bar.style.width = w + "%"; pct.textContent = w + "% · " + (job.message || ""); }
  }
  function applyPluginInfo(p) {
    pluginInfo = p;
    const det = $("pluginDetect");
    det.textContent = p.virtual_status;
    det.className = "vstatus " + (p.detected ? "ok" : "bad");
    $("pluginNote").textContent = p.install_note || "";
    $("discordBlurb").innerHTML = "";
    const b = document.createElement("div");
    b.textContent = p.blurb;
    $("discordBlurb").appendChild(b);
    if (p.os === "windows") {
      const extra = document.createElement("p");
      extra.style.margin = "8px 0 0";
      extra.innerHTML = 'VB-Audio Cable is <b>donationware</b>. Please support the author at <a href="https://vb-audio.com/Cable" target="_blank" rel="noopener">vb-audio.com/Cable</a>.';
      $("discordBlurb").appendChild(extra);
    }
    if (p.os === "macos" && !p.brew) {
      const extra = document.createElement("p");
      extra.style.margin = "8px 0 0";
      extra.innerHTML = 'No Homebrew found. You can download BlackHole 2ch from <a href="https://existential.audio/blackhole/" target="_blank" rel="noopener">existential.audio/blackhole</a>.';
      $("discordBlurb").appendChild(extra);
    }
    $("pluginBtn").textContent = p.install_label || "Set up Discord audio (one click)";
    $("pluginBtn").disabled = pluginBusy;
  }
  async function loadPlugin() {
    try {
      const p = await api("/api/discord-plugin");
      applyPluginInfo(p);
      const job = p.job;
      if (job && job.step && job.step !== "idle") applyPluginJob(job, p.os);
    } catch (e) {
      $("pluginDetect").textContent = "Virtual mic: could not check (is the local server running?)";
      $("pluginDetect").className = "vstatus bad";
    }
  }
  function applyPluginJob(job, os) {
    os = os || (pluginInfo && pluginInfo.os) || "linux";
    const err = job.step === "error";
    $("pluginError").hidden = !(err || job.error);
    $("pluginError").textContent = job.error || "";
    renderPluginSteps(os, job.step, err);
    renderPluginBar(job);
    if (job.message && !err) {
      $("pluginNote").textContent = job.message;
    }
    if (job.step === "done" || job.step === "need_reboot" || job.step === "need_manual" || job.step === "missing") {
      pluginBusy = false;
      $("pluginBtn").disabled = false;
      if (job.detected) {
        $("pluginDetect").textContent = "Virtual mic: " + (job.selected || "detected") + " - ready";
        $("pluginDetect").className = "vstatus ok";
      } else if (job.reboot_likely) {
        $("pluginDetect").textContent = "Virtual mic: not confirmed yet — restart your PC to finish";
        $("pluginDetect").className = "vstatus bad";
      }
      loadAudio();  // refresh device lists / auto-select
    } else if (job.step === "error") {
      pluginBusy = false;
      $("pluginBtn").disabled = false;
    }
  }
  async function pollPluginJob() {
    try {
      const job = await api("/api/discord-plugin/job");
      applyPluginJob(job);
      if (pluginBusy && !["done", "error", "need_reboot", "need_manual", "missing", "idle"].includes(job.step)) {
        setTimeout(pollPluginJob, 700);
      }
    } catch (e) {
      pluginBusy = false; $("pluginBtn").disabled = false;
      $("pluginError").hidden = false; $("pluginError").textContent = e.message;
    }
  }
  $("pluginBtn").onclick = async () => {
    $("pluginError").hidden = true;
    pluginBusy = true; $("pluginBtn").disabled = true;
    renderPluginSteps((pluginInfo && pluginInfo.os) || "linux", "starting");
    try {
      const r = await api("/api/discord-plugin/install", { method: "POST" });
      applyPluginJob(r.job || r);
      if (r.started !== false) pollPluginJob();
      else { pluginBusy = false; $("pluginBtn").disabled = false; }
    } catch (e) {
      pluginBusy = false; $("pluginBtn").disabled = false;
      $("pluginError").hidden = false; $("pluginError").textContent = e.message;
    }
  };
  $("pluginRefresh").onclick = () => { loadPlugin(); loadAudio(); };
  // Settings → Live & hotkey: automatic default microphone while Live runs
  async function loadDiscordMic() {
    try {
      const d = await api("/api/discord-plugin/mic");
      const t = $("dmEnabled"); if (!t) return;
      const row = t.closest("label"), note = $("dmNote"), head = row && row.previousElementSibling;
      [row, note, head].forEach(el => { if (el) el.hidden = !d.supported; });
      if (document.activeElement !== t) t.checked = d.enabled;
      if (d.platform === "macos" && note) note.textContent = "Uses SwitchAudioSource (brew install switchaudio-osx) to make BlackHole 2ch the input while Live runs, and puts your input back afterwards.";
    } catch (e) { /* ignore */ }
  }
  if ($("dmEnabled")) {
    $("dmEnabled").onchange = async () => {
      try { await api("/api/discord-plugin/mic", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ enabled: $("dmEnabled").checked }) }); }
      catch (e) { $("dmEnabled").checked = !$("dmEnabled").checked; }
      loadPlugin();
    };
    loadDiscordMic();
  }

  // ------------------------------------------------------------ live voice changer
  let ws = null, liveCtx = null, liveStream = null, node = null, playCtx = null, browserGain = null, nextPlay = 0;
  let sendBuf = [], lat = [], phrases = 0, running = false, liveEngine = "", packetMs = 100, liveMode = "phrase";
  function liveState(cls, text) { setPill($("liveState"), $("liveStateText"), cls, text); }
  function updateLiveBtn() { $("liveBtn").disabled = !running && !sample; }
  function liveErr(msg) { $("liveError").textContent = msg; $("liveError").hidden = !msg; }
  function resample16k(f32, inRate) {
    const ratio = inRate / 16000, n = Math.floor(f32.length / ratio), out = new Int16Array(n);
    for (let i = 0; i < n; i++) {
      const p = i * ratio, i0 = Math.floor(p), i1 = Math.min(i0 + 1, f32.length - 1), fr = p - i0;
      const v = f32[i0] * (1 - fr) + f32[i1] * fr; out[i] = Math.max(-1, Math.min(1, v)) * 32767;
    }
    return out;
  }
  async function startLive() {
    liveErr(""); if (!sample) return liveErr("Add or select a voice first.");
    if (!navigator.mediaDevices || !window.AudioWorklet) return liveErr("This browser does not support live audio. Use a recent Chrome, Edge or Firefox on http://127.0.0.1 or https.");
    try { liveStream = await openMic(); }
    catch (e) { return liveErr("Microphone access was blocked or no microphone was found. Allow mic access (works on localhost / https only)."); }
    running = true; $("liveBtnLabel").textContent = "■ Stop live"; $("liveBtn").classList.remove("primary");
    liveState("loading", "Connecting…"); lat = []; phrases = 0; $("phraseLog").innerHTML = "";
    $("phraseCount").textContent = "0"; $("latReadout").textContent = "Waiting for a phrase…"; $("suggestNote").hidden = true;
    ["latLast", "latAvg", "latConv", "stLat", "stRtf", "stKeep", "stPreset"].forEach(i => $(i).textContent = "—"); streamNote("");
    playCtx = new (window.AudioContext || window.webkitAudioContext)();
    browserGain = playCtx.createGain(); browserGain.connect(playCtx.destination); nextPlay = 0;
    await saveAudio();
    ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws/live");
    ws.binaryType = "arraybuffer"; let pending = null;
    ws.onopen = () => ws.send(JSON.stringify({ type: "start", voice_id: sample.id }));
    ws.onclose = () => { if (running) { liveErr("Connection to the local server closed."); stopLive(); } };
    ws.onmessage = async (ev) => {
      if (typeof ev.data !== "string") { if (pending) playChunk(ev.data, pending.sr); pending = null; return; }
      const m = JSON.parse(ev.data);
      if (m.type === "status") liveState("loading", m.message.length > 40 ? "Loading model…" : m.message);
      else if (m.type === "error") liveErr(m.message);
      else if (m.type === "notice") engineNotice(m.message);
      else if (m.type === "ready") { liveEngine = m.engine_label || ""; packetMs = m.packet_ms || 100; setLiveMode(m.live_mode || "phrase", m.stream); liveState("generating", "Live · listening" + (liveEngine ? " · " + liveEngine : "") + (liveMode === "stream" ? " · streaming" : "")); showDiscordMic(m.discord_mic); startMic(); refreshEngine(); }
      else if (m.type === "stream") showStream(m);
      else if (m.type === "block") { pending = m; }
      else if (m.type === "stepdown") { streamNote(m.message); }
      else if (m.type === "preset") { streamNote(""); if (m.stream) $("stPreset").textContent = m.stream.label; }
      else if (m.type === "suggest_mode") showModeSuggest(m);
      else if (m.type === "mode") { packetMs = m.packet_ms || 100; setLiveMode(m.mode, null); streamNote(m.message); }
      else if (m.type === "suggest") showSuggest(m);
      else if (m.type === "level") { setInputMeters(m.level, m.threshold); if (m.bypass) liveState("ready", "Live · effect OFF (clean mic)"); else if (m.speaking) liveState("generating", "Live · hearing you"); else liveState("ready", "Live · listening"); }
      else if (m.type === "fx") { try { renderFx(m); } catch (e) {} }
      else if (m.type === "bypassed") { /* converted while the effect was switched off: dropped */ }
      else if (m.type === "phrase") {
        pending = m; phrases++; lat.push(m.latency_ms);
        $("latLast").textContent = (m.latency_ms / 1000).toFixed(1) + " s"; $("latConv").textContent = (m.convert_ms / 1000).toFixed(1) + " s";
        $("latAvg").textContent = (lat.reduce((a, b) => a + b, 0) / lat.length / 1000).toFixed(1) + " s"; $("phraseCount").textContent = phrases;
        if (m.notice) engineNotice(m.notice);
        showLatency(m); showPitch(m.pitch);
        const li = document.createElement("li"); li.textContent = `#${m.seq}: ${m.input_s}s spoken → ${m.output_s}s converted${m.engine ? " (" + (m.engine === "seedvc" ? "Seed-VC" : "FreeVC") + ")" : ""} · monitor ${m.delivered.monitor ? "✓" : "–"} · virtual mic ${m.delivered.virtual ? "✓" : "–"}`;
        $("phraseLog").prepend(li);
      }
    };
  }
  async function startMic() {
    liveCtx = new (window.AudioContext || window.webkitAudioContext)();
    await liveCtx.audioWorklet.addModule("worklet.js");
    node = new AudioWorkletNode(liveCtx, "mic-tap");
    const src = liveCtx.createMediaStreamSource(liveStream); const mute = liveCtx.createGain(); mute.gain.value = 0;
    src.connect(node); node.connect(mute); mute.connect(liveCtx.destination);   // never routes the mic to speakers
    sendBuf = []; let n = 0;
    node.port.onmessage = (e) => {
      sendBuf.push(e.data); n += e.data.length;
      if (n >= liveCtx.sampleRate * packetMs / 1000 && ws && ws.readyState === 1) {   // 100 ms packets (40 ms when streaming)
        const all = new Float32Array(n); let o = 0; for (const b of sendBuf) { all.set(b, o); o += b.length; }
        sendBuf = []; n = 0; ws.send(resample16k(all, liveCtx.sampleRate).buffer);
      }
    };
  }
  function playChunk(buf, sr) {
    if ($("monDevice").value !== "browser" || !$("monEnabled").checked || !playCtx) return;
    const i16 = new Int16Array(buf), f = new Float32Array(i16.length);
    for (let i = 0; i < i16.length; i++) f[i] = i16[i] / 32768;
    const ab = playCtx.createBuffer(1, f.length, sr); ab.copyToChannel(f, 0);
    const s = playCtx.createBufferSource(); s.buffer = ab; s.connect(browserGain);
    browserGain.gain.value = $("monVol").value / 100;
    nextPlay = Math.max(nextPlay, playCtx.currentTime + 0.05); s.start(nextPlay); nextPlay += ab.duration;
  }
  // 1.4.6 streaming mode readouts
  function setLiveMode(mode, geom) {
    liveMode = mode === "stream" ? "stream" : "phrase";
    $("streamStats").hidden = liveMode !== "stream"; $("phraseStats").hidden = liveMode === "stream";
    if (liveMode === "stream") { $("latReadout").textContent = "Streaming" + (geom ? " · " + geom.label + " (" + geom.block_ms + " ms blocks, " + geom.steps + " steps)" : ""); if (geom) $("stPreset").textContent = geom.label; }
  }
  function streamNote(msg) { const el = $("streamNote"); if (!el) return; el.textContent = msg || ""; el.hidden = !msg; }
  function showStream(m) {
    const g = m.geometry || {};
    $("stPreset").textContent = (m.label || "—") + (m.preset !== m.chosen ? " (auto)" : "");
    $("stLat").textContent = m.latency_ms != null ? "≈ " + m.latency_ms + " ms" : (m.speaking ? "measuring…" : "—");
    $("stRtf").textContent = m.rtf != null ? m.rtf.toFixed(2) + "x" : "—";
    $("stKeep").textContent = m.keeping_up == null ? "waiting for speech" : (m.keeping_up ? "keeping up" : "falling behind");
    $("latReadout").textContent = "Streaming · " + (m.label || "") + " · " + (g.block_ms || "?") + " ms blocks · " + (g.steps || "?") + " steps"
      + (m.dropped ? " · " + m.dropped + " blocks skipped to catch up" : "") + (m.trained ? " · trained model" : "");
    const o = m.output || {}, und = Object.values(o).reduce((a, x) => a + (x.underruns || 0), 0);
    $("latStages").textContent = "Each block: " + g.block_ms + " ms of your voice + " + g.context_s + " s of context, " + g.crossfade_ms + " ms crossfade, "
      + g.jitter_ms + " ms output buffer" + (und ? " · output gaps so far: " + und : "");
    if (m.pitch) showPitch(m.pitch);
    if (m.speaking) liveState("generating", "Live · hearing you · streaming");
  }
  let modeSuggest = null;
  function showModeSuggest(m) { modeSuggest = m.mode; $("suggestText").textContent = m.message; $("suggestYes").textContent = "Switch to Phrase mode"; $("suggestNote").hidden = false; suggestQ = null; }
  function showDiscordMic(d) {
    const el = $("liveDiscordNote"); if (!el) return;
    el.textContent = d && d.message ? d.message : ""; el.hidden = !(d && d.message);
  }
  function stopLive() {
    showDiscordMic(null);
    running = false; $("liveBtnLabel").textContent = "▶ Start live"; $("liveBtn").classList.add("primary");
    try { ws && ws.close(); } catch (e) {} ws = null;
    try { node && node.disconnect(); } catch (e) {} node = null;
    liveStream && liveStream.getTracks().forEach(t => t.stop()); liveStream = null;
    liveCtx && liveCtx.close().catch(() => {}); liveCtx = null; playCtx && playCtx.close().catch(() => {}); playCtx = null;
    setInputMeters(0); liveState("neutral", "Stopped"); updateLiveBtn();
  }
  $("liveBtn").onclick = () => running ? stopLive() : startLive();

  // ------------------------------------------------------------ test clip (record, then play back in selected voice)
  let testRec = null, testChunks = [], testStream = null, testCtx = null, testAnalyser = null;
  let testRaf = 0, testT0 = 0, testTimerId = 0, testRecordingId = null, testDuration = 0, testBusy = false;
  const testCanvas = $("testMeter"), testG = testCanvas.getContext("2d");
  function testDrawIdle() {
    testG.clearRect(0, 0, testCanvas.width, testCanvas.height);
    testG.strokeStyle = "#2a3354"; testG.lineWidth = 2;
    testG.beginPath(); testG.moveTo(0, testCanvas.height / 2); testG.lineTo(testCanvas.width, testCanvas.height / 2); testG.stroke();
  }
  testDrawIdle();
  function testDrawWave() {
    const buf = new Uint8Array(testAnalyser.fftSize); testAnalyser.getByteTimeDomainData(buf);
    testG.clearRect(0, 0, testCanvas.width, testCanvas.height);
    const grad = testG.createLinearGradient(0, 0, testCanvas.width, 0);
    grad.addColorStop(0, "#7c6cff"); grad.addColorStop(1, "#4cc9f0");
    testG.strokeStyle = grad; testG.lineWidth = 2.5; testG.beginPath();
    for (let i = 0; i < buf.length; i++) {
      const x = i / (buf.length - 1) * testCanvas.width, y = buf[i] / 255 * testCanvas.height;
      i ? testG.lineTo(x, y) : testG.moveTo(x, y);
    }
    testG.stroke(); testRaf = requestAnimationFrame(testDrawWave);
  }
  function testErr(msg) { $("testError").textContent = msg || ""; $("testError").hidden = !msg; }
  function testFmt(s) { return Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0"); }
  function setTestPlayEnabled() {
    const ok = !!testRecordingId && !testBusy && !!sample;
    $("testPlayBtn").disabled = !ok;
    $("testOrigBtn").disabled = !testRecordingId;
  }
  // keep playback button in sync when the active voice changes
  const _renderActive = renderActive;
  renderActive = function() { _renderActive(); setTestPlayEnabled(); };

  async function startTestRec() {
    testErr("");
    if (running) return testErr("Stop the live voice changer first, then record a test clip.");
    if (!navigator.mediaDevices || !window.MediaRecorder) {
      return testErr("Recording is not supported in this window. Use Chrome, Edge, Firefox or Safari, or the desktop app.");
    }
    try {
      testStream = await openMic();
    } catch (e) {
      return testErr("Microphone access was blocked or no microphone was found. Allow mic access for this app, then try again.");
    }
    testCtx = new (window.AudioContext || window.webkitAudioContext)();
    testAnalyser = testCtx.createAnalyser(); testAnalyser.fftSize = 1024;
    testCtx.createMediaStreamSource(testStream).connect(testAnalyser);
    testChunks = [];
    testRec = new MediaRecorder(testStream);
    testRec.ondataavailable = e => e.data.size && testChunks.push(e.data);
    testRec.onstop = onTestRecStop;
    testRec.start();
    testT0 = Date.now(); testDrawWave();
    testTimerId = setInterval(() => {
      const s = (Date.now() - testT0) / 1000;
      $("testTimer").textContent = testFmt(s);
      if (s >= 30) stopTestRec();
    }, 200);
    $("testRecBtn").classList.add("on"); $("testRecLabel").textContent = "Stop";
    $("testRecStatus").textContent = "Recording… speak naturally, then click Stop (max 30 s).";
    $("testPlayBtn").disabled = true; $("testResult").hidden = true; $("testSaveBtn").hidden = true;
  }
  function stopTestRec() { if (testRec && testRec.state !== "inactive") testRec.stop(); }
  async function onTestRecStop() {
    clearInterval(testTimerId); cancelAnimationFrame(testRaf); testDrawIdle();
    if (testStream) testStream.getTracks().forEach(t => t.stop());
    if (testCtx) testCtx.close().catch(() => {});
    $("testRecBtn").classList.remove("on"); $("testRecLabel").textContent = "Record again";
    const elapsed = (Date.now() - testT0) / 1000;
    $("testTimer").textContent = testFmt(Math.min(30, elapsed));
    $("testRecStatus").textContent = "Uploading recording…";
    const mime = (testRec && testRec.mimeType) || "audio/webm";
    const ext = mime.includes("ogg") ? ".ogg" : mime.includes("mp4") ? ".m4a" : mime.includes("wav") ? ".wav" : ".webm";
    const file = new File(testChunks, "test-clip" + ext, { type: mime });
    const fd = new FormData(); fd.append("file", file, file.name);
    try {
      const j = await api("/api/live-test", { method: "POST", body: fd });
      testRecordingId = j.recording_id; testDuration = j.duration;
      $("testOrigPlayer").src = j.url + "?t=" + Date.now();
      $("testRecStatus").textContent = "Recorded " + j.duration.toFixed(1) + " s · ready to play back in the selected voice";
      setTestPlayEnabled();
    } catch (e) {
      testRecordingId = null; setTestPlayEnabled();
      $("testRecStatus").textContent = "No test recording yet · up to 30 seconds";
      testErr(e.message);
    }
  }
  $("testRecBtn").onclick = () => (testRec && testRec.state === "recording") ? stopTestRec() : startTestRec();

  $("testPlayBtn").onclick = async () => {
    testErr("");
    if (!testRecordingId) return testErr("Record a test clip first.");
    if (!sample) return testErr("No voice is selected. Add or select a voice in Your voices, then play the test back.");
    if (running) return testErr("Stop the live voice changer first, then play the test clip.");
    testBusy = true; setTestPlayEnabled();
    $("testProgress").hidden = false; $("testConvertState").hidden = false;
    $("testConvertState").textContent = "Converting in “" + sample.name + "”…";
    $("testResult").hidden = true;
    try {
      const j = await api("/api/live-test/" + testRecordingId + "/convert", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ voice_id: sample.id })
      });
      showPitch(j.pitch);
      $("testPlayer").src = j.url + "?t=" + Date.now();
      $("testSaveBtn").href = j.url + "?download=1"; $("testSaveBtn").hidden = false;
      $("testResultMeta").textContent = "“" + j.voice_name + "” · " + j.duration.toFixed(1) + " s, converted in " + j.seconds_taken + " s" + (j.engine_label ? " with " + j.engine_label : "")
        + (j.steps ? " · " + j.steps + " steps" : "")
        + (j.pitch && j.pitch.applied ? " · pitch " + fmtSt(j.pitch.shift) : "")
        + (j.trained ? " · trained model" : "");
      if (j.notice) engineNotice(j.notice);
      refreshEngine();
      $("testResult").hidden = false;
      $("testPlayer").play().catch(() => {});
    } catch (e) {
      testErr(e.message);
    } finally {
      testBusy = false; $("testProgress").hidden = true; $("testConvertState").hidden = true; setTestPlayEnabled();
    }
  };
  $("testOrigBtn").onclick = () => {
    const a = $("testOrigPlayer");
    if (a.paused) { stopAllPlayback(); a.play().catch(() => {}); }
    else a.pause();
  };
  $("testOrigPlayer").addEventListener("play", () => { $("testOrigBtn").textContent = "■ Stop original"; $("testStopBtn").hidden = false; });
  const origReset = () => { $("testOrigBtn").textContent = "Play original"; };
  $("testOrigPlayer").addEventListener("pause", origReset);
  $("testOrigPlayer").addEventListener("ended", origReset);
  $("testPlayer").addEventListener("play", () => { $("testStopBtn").hidden = false; });
  $("testStopBtn").onclick = () => { stopAllPlayback(); };
  const hideStopIfIdle = () => { if ($("testPlayer").paused && $("testOrigPlayer").paused) $("testStopBtn").hidden = true; };
  ["pause", "ended"].forEach((ev) => { $("testPlayer").addEventListener(ev, hideStopIfIdle); $("testOrigPlayer").addEventListener(ev, hideStopIfIdle); });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !["INPUT", "TEXTAREA"].includes((e.target.tagName || ""))) stopAllPlayback();
  });
  $("sampleError").addEventListener("x", () => {});

  // ------------------------------------------------------------ voice engine (Seed-VC / FreeVC)
  let engineTimer = 0, engineNoticeText = "", engineLogOpen = false;
  // ---- voice controls: live quality, latency readout, pitch matching ----
  const fmtSt = (x) => (x > 0 ? "+" : "") + Number(x).toFixed(1) + " st";
  let vset = { pitch_mode: "auto", pitch_manual: 0, live_quality: "balanced", test_quality: "max", input_gain_db: 0, vad_threshold: 0.008, noise_suppression: true, auto_gain_control: true, echo_cancellation: true, level_scale: 6 };
  let suggestQ = null;
  function paintSettings() {
    document.querySelectorAll("#qualitySeg button").forEach(b => b.classList.toggle("on", b.dataset.q === vset.live_quality));
    const lm = vset.live_mode || "stream";
    document.querySelectorAll("#modeSeg button").forEach(b => b.classList.toggle("on", b.dataset.mode === lm));
    document.querySelectorAll("#presetSeg button").forEach(b => b.classList.toggle("on", b.dataset.p === (vset.stream_preset || "balanced")));
    $("presetRow").hidden = lm !== "stream"; $("qualityRow").hidden = lm === "stream";
    if ($("micBoost") && vset.mic_boost_db != null && document.activeElement !== $("micBoost")) { $("micBoost").value = vset.mic_boost_db; $("micBoostVal").textContent = (vset.mic_boost_db > 0 ? "+" : "") + vset.mic_boost_db + " dB"; }
    if ($("vmNormalize") && document.activeElement !== $("vmNormalize")) $("vmNormalize").checked = vset.vmic_normalize !== false;
    if ($("comfortNoise") && document.activeElement !== $("comfortNoise")) $("comfortNoise").checked = !!vset.comfort_noise;
    paintMicSens();
    if ($("echoCancel") && document.activeElement !== $("echoCancel")) $("echoCancel").checked = vset.echo_cancellation !== false;
    if ($("noiseSuppr") && document.activeElement !== $("noiseSuppr")) $("noiseSuppr").checked = vset.noise_suppression !== false;
    if ($("autoGain") && document.activeElement !== $("autoGain")) $("autoGain").checked = vset.auto_gain_control !== false;
    document.querySelectorAll("#pitchSeg button").forEach(b => b.classList.toggle("on", b.dataset.m === vset.pitch_mode));
    $("pitchManualRow").hidden = vset.pitch_mode !== "manual";
    $("pitchSlider").value = vset.pitch_manual; $("pitchSliderVal").textContent = fmtSt(vset.pitch_manual);
    $("testQuality").value = vset.test_quality;
    if (vset.live_ref) $("liveRefSel").value = vset.live_ref;
  }
  async function saveSettings(patch) {
    Object.assign(vset, patch); paintSettings();
    try { vset = await api("/api/voice-settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(patch) }); paintSettings(); }
    catch (e) { liveErr(e.message); }
  }
  async function loadSettings() { try { vset = await api("/api/voice-settings"); paintSettings(); } catch (e) { /* keep defaults */ } }
  document.querySelectorAll("#qualitySeg button").forEach(b => b.onclick = () => { $("suggestNote").hidden = true; saveSettings({ live_quality: b.dataset.q }); });
  document.querySelectorAll("#pitchSeg button").forEach(b => b.onclick = () => saveSettings({ pitch_mode: b.dataset.m }));
  document.querySelectorAll("#modeSeg button").forEach(b => b.onclick = () => { saveSettings({ live_mode: b.dataset.mode }); if (running) streamNote("Restart Live to switch to " + (b.dataset.mode === "stream" ? "Streaming" : "Phrase") + " mode."); });
  document.querySelectorAll("#presetSeg button").forEach(b => b.onclick = () => { saveSettings({ stream_preset: b.dataset.p }); if (running && liveMode === "stream" && ws && ws.readyState === 1) ws.send(JSON.stringify({ type: "preset", preset: b.dataset.p })); });
  if ($("micBoost")) {
    let boostT = null;
    $("micBoost").oninput = () => { const v = parseFloat($("micBoost").value); $("micBoostVal").textContent = (v > 0 ? "+" : "") + v + " dB"; clearTimeout(boostT); boostT = setTimeout(() => saveSettings({ mic_boost_db: v }), 250); };
    $("vmNormalize").onchange = () => saveSettings({ vmic_normalize: $("vmNormalize").checked });
    $("comfortNoise").onchange = () => saveSettings({ comfort_noise: $("comfortNoise").checked });
  }

  // ---- 1.4.7 mic sensitivity (input gain, voice-detection threshold, auto-calibrate, capture toggles)
  function levelScale() { return Number(vset.level_scale) || 6; }
  function threshToSlider(rms) { return (Number(rms) || 0) * levelScale() * 100; }
  function sliderToThresh(v) { return (parseFloat(v) / 100) / levelScale(); }
  function fmtGain(db) { const n = Number(db) || 0; return (n > 0 ? "+" : "") + n + " dB"; }
  function fmtThresh(rms) {
    const pct = threshToSlider(rms);
    if (pct <= 2.5) return "Very sensitive";
    if (pct <= 7) return "More sensitive";
    if (pct <= 16) return "Medium";
    return "Less sensitive";
  }
  function setThreshMarks(level01) {
    const pct = Math.max(0, Math.min(100, (Number(level01) || 0) * 100));
    document.querySelectorAll("#liveThresh, .micThresh").forEach(el => { el.style.left = pct + "%"; });
  }
  function setInputMeters(level, thresh) {
    const pct = Math.round(Math.max(0, Math.min(1, Number(level) || 0)) * 100) + "%";
    document.querySelectorAll("#liveLevel, .micLevel").forEach(el => { el.style.width = pct; });
    if (thresh != null) setThreshMarks(thresh);
  }
  function paintMicSens() {
    const gain = vset.input_gain_db != null ? vset.input_gain_db : 0;
    const thr = vset.vad_threshold != null ? vset.vad_threshold : 0.008;
    const tLevel = vset.threshold_level != null ? vset.threshold_level : (thr * levelScale());
    document.querySelectorAll(".inputGain").forEach(el => { if (document.activeElement !== el) el.value = gain; });
    document.querySelectorAll(".inputGainVal").forEach(el => { el.textContent = fmtGain(gain); });
    document.querySelectorAll(".vadThresh").forEach(el => { if (document.activeElement !== el) el.value = String(Math.round(threshToSlider(thr) * 10) / 10); });
    document.querySelectorAll(".vadThreshVal").forEach(el => { el.textContent = fmtThresh(thr); });
    setThreshMarks(tLevel);
  }
  let gainT = null, threshT = null, calibBusy = false, calibAbort = false;
  document.querySelectorAll(".inputGain").forEach(el => {
    el.oninput = () => {
      const v = parseFloat(el.value);
      document.querySelectorAll(".inputGain").forEach(o => { if (o !== el) o.value = el.value; });
      document.querySelectorAll(".inputGainVal").forEach(o => { o.textContent = fmtGain(v); });
      clearTimeout(gainT); gainT = setTimeout(() => saveSettings({ input_gain_db: v }), 250);
    };
  });
  document.querySelectorAll(".vadThresh").forEach(el => {
    el.oninput = () => {
      const rms = sliderToThresh(el.value);
      document.querySelectorAll(".vadThresh").forEach(o => { if (o !== el) o.value = el.value; });
      document.querySelectorAll(".vadThreshVal").forEach(o => { o.textContent = fmtThresh(rms); });
      setThreshMarks(parseFloat(el.value) / 100);
      clearTimeout(threshT); threshT = setTimeout(() => saveSettings({ vad_threshold: rms }), 250);
    };
  });
  async function captureChanged(patch) {
    await saveSettings(patch);
    if (running) await restartLiveMic();
  }
  if ($("echoCancel")) $("echoCancel").onchange = () => captureChanged({ echo_cancellation: $("echoCancel").checked });
  if ($("noiseSuppr")) $("noiseSuppr").onchange = () => captureChanged({ noise_suppression: $("noiseSuppr").checked });
  if ($("autoGain")) $("autoGain").onchange = () => captureChanged({ auto_gain_control: $("autoGain").checked });

  function resampleFloat16k(f32, inRate) {
    if (!f32 || !f32.length) return new Float32Array(0);
    if (inRate === 16000) return f32;
    const ratio = inRate / 16000, n = Math.floor(f32.length / ratio), out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const p = i * ratio, i0 = Math.floor(p), i1 = Math.min(i0 + 1, f32.length - 1), fr = p - i0;
      out[i] = f32[i0] * (1 - fr) + f32[i1] * fr;
    }
    return out;
  }
  function f32ToB64I16(f32) {
    const i16 = new Int16Array(f32.length);
    for (let i = 0; i < f32.length; i++) i16[i] = Math.max(-1, Math.min(1, f32[i])) * 32767;
    const bytes = new Uint8Array(i16.buffer);
    let s = "";
    const chunk = 0x8000;
    for (let i = 0; i < bytes.length; i += chunk) s += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
    return btoa(s);
  }
  function setCalibStatus(msg) { document.querySelectorAll(".calibStatus").forEach(el => { el.textContent = msg || ""; }); }
  function setCalibBusy(on) { document.querySelectorAll(".calibBtn").forEach(b => { b.disabled = !!on; }); }

  async function collectRawMic(seconds, onTick) {
    const stream = await openMic({ echoCancellation: false, noiseSuppression: false, autoGainControl: false });
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    await ctx.audioWorklet.addModule("worklet.js");
    const node = new AudioWorkletNode(ctx, "mic-tap");
    const src = ctx.createMediaStreamSource(stream);
    const mute = ctx.createGain(); mute.gain.value = 0;
    src.connect(node); node.connect(mute); mute.connect(ctx.destination);
    const chunks = []; let n = 0;
    const sr = ctx.sampleRate || 48000;
    const need = Math.ceil(sr * seconds);
    const t0 = Date.now();
    try {
      await new Promise((resolve, reject) => {
        const timer = setInterval(() => {
          if (calibAbort) { clearInterval(timer); reject(new Error("cancelled")); return; }
          if (onTick) onTick((Date.now() - t0) / 1000, seconds);
        }, 100);
        node.port.onmessage = (e) => {
          chunks.push(e.data); n += e.data.length;
          const last = e.data;
          let sum = 0; for (let i = 0; i < last.length; i++) sum += last[i] * last[i];
          setInputMeters(Math.min(1, Math.sqrt(sum / Math.max(1, last.length)) * levelScale()));
          if (n >= need) { clearInterval(timer); resolve(); }
        };
        setTimeout(() => { clearInterval(timer); if (n < ctx.sampleRate * 0.5) reject(new Error("No microphone audio was received.")); else resolve(); }, (seconds + 1.5) * 1000);
      });
    } finally {
      try { stream.getTracks().forEach(tr => tr.stop()); } catch (e) {}
      try { node.disconnect(); } catch (e) {}
      try { await ctx.close(); } catch (e) {}
    }
    const all = new Float32Array(n); let o = 0; for (const b of chunks) { all.set(b, o); o += b.length; }
    return resampleFloat16k(all, sr).slice(0, 16000 * seconds);
  }

  async function runCalibrate() {
    if (calibBusy) return;
    if (!navigator.mediaDevices || !window.AudioWorklet) {
      setCalibStatus("Calibration needs a recent Chrome, Edge or Firefox, or the desktop app.");
      return;
    }
    calibBusy = true; calibAbort = false; setCalibBusy(true);
    try {
      setCalibStatus("Stay quiet for 3 seconds…");
      const silence = await collectRawMic(3, (s, tot) => setCalibStatus("Stay quiet… " + Math.max(0, Math.ceil(tot - s)) + " s"));
      setCalibStatus("Now talk naturally for 3 seconds…");
      const speech = await collectRawMic(3, (s, tot) => setCalibStatus("Keep talking… " + Math.max(0, Math.ceil(tot - s)) + " s"));
      setCalibStatus("Working out your levels…");
      const j = await api("/api/mic-calibrate", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ silence: f32ToB64I16(silence), speech: f32ToB64I16(speech), sr: 16000 })
      });
      if (j && j.ok) {
        Object.assign(vset, j);
        paintSettings();
        setCalibStatus(j.message || "Calibration saved.");
      } else {
        setCalibStatus((j && j.message) || "Calibration could not measure your voice. Try again in a quieter room.");
      }
    } catch (e) {
      setCalibStatus(e && e.message === "cancelled" ? "" : ((e && e.message) || "Calibration failed."));
    } finally {
      calibBusy = false; setCalibBusy(false); if (!running) setInputMeters(0);
    }
  }
  document.querySelectorAll(".calibBtn").forEach(b => { b.onclick = runCalibrate; });

  async function restartLiveMic() {
    if (!running) return;
    try {
      const s = await openMic();
      if (liveStream) liveStream.getTracks().forEach(tr => tr.stop());
      liveStream = s;
      try { node && node.disconnect(); } catch (e) {}
      node = null;
      if (liveCtx) { try { await liveCtx.close(); } catch (e) {} liveCtx = null; }
      await startMic();
    } catch (e) {
      liveErr("Could not re-open the microphone with the new settings. " + (e && e.message ? e.message : "Allow microphone access and try again."));
    }
  }
  let sliderT = null;
  $("pitchSlider").oninput = () => { const v = parseFloat($("pitchSlider").value); $("pitchSliderVal").textContent = fmtSt(v); clearTimeout(sliderT); sliderT = setTimeout(() => saveSettings({ pitch_manual: v }), 250); };
  $("testQuality").onchange = () => saveSettings({ test_quality: $("testQuality").value });
  $("liveRefSel").onchange = () => saveSettings({ live_ref: $("liveRefSel").value });
  function showLatency(m) {
    if (!m.phrase_s || m.convert_s == null) return;
    const r = m.convert_s / Math.max(0.3, m.phrase_s);
    const keeps = r <= 1.0;
    $("latReadout").textContent = "Converted " + m.phrase_s.toFixed(1) + " s of speech in " + m.convert_s.toFixed(1) + " s (" + r.toFixed(1) + "x) · " + (keeps ? "keeping up" : "falling behind")
      + (m.steps ? " · " + m.steps + " steps" : "") + (m.trained ? " · trained model" : "");
    const t = m.timings;
    if (t) {
      const f = (x) => (x || 0).toFixed(2) + " s";
      const other = Math.max(0, m.convert_s - (t.weights || 0) - (t.reference || 0) - (t.features || 0) - (t.diffusion || 0) - (t.vocoder || 0));
      $("latStages").textContent = "Where the time went: features " + f(t.features) + " · diffusion " + f(t.diffusion) + " · vocoder " + f(t.vocoder)
        + ((t.reference || 0) > 0.01 ? " · voice reference " + f(t.reference) : "") + ((t.weights || 0) > 0.01 ? " · loading model " + f(t.weights) : "")
        + " · other " + f(other);
    } else $("latStages").textContent = "";
    const low = m.vram_free_mb != null && m.vram_free_mb < 600;
    $("vramNote").hidden = !low;
    if (low) $("vramNote").textContent = "Your graphics card is almost out of memory (" + m.vram_free_mb + " MB free of " + m.vram_total_mb + " MB). Windows then moves GPU memory into normal RAM, which makes conversion many times slower. Close games or other apps that use the GPU, or pick a smaller GPU preset.";
  }
  function showSuggest(m) { modeSuggest = null; suggestQ = m.quality; $("suggestText").textContent = m.message; $("suggestYes").textContent = "Switch to " + m.label; $("suggestNote").hidden = false; }
  $("suggestYes").onclick = async () => {
    $("suggestNote").hidden = true;
    if (modeSuggest) { const mode = modeSuggest; modeSuggest = null; await saveSettings({ live_mode: mode }); if (running) { stopLive(); setTimeout(startLive, 300); } return; }
    if (suggestQ) saveSettings({ live_quality: suggestQ });
  };
  $("suggestNo").onclick = () => { $("suggestNote").hidden = true; };
  function showPitch(p) {
    if (!p) return;
    $("pitchSrc").textContent = p.src_hz ? Math.round(p.src_hz) + " Hz" : "—";
    $("pitchTgt").textContent = p.tgt_hz ? Math.round(p.tgt_hz) + " Hz" : "—";
    $("pitchApplied").textContent = p.applied ? fmtSt(p.shift) : (p.mode === "off" ? "off" : "0 st");
    $("pitchNote").textContent = p.note || (p.mode === "auto" && p.measured_shift != null && p.applied
      ? "Measured gap " + fmtSt(p.measured_shift) + "; Auto applies half of it, because the voice engine already moves your voice toward the target." : "");
  }
  loadSettings();

  function engineNotice(msg) { engineNoticeText = msg || ""; $("engineNotice").textContent = engineNoticeText; $("engineNotice").hidden = !engineNoticeText; }
  function renderEngine(e) {
    const inst = e.install || {}, w = e.worker || {};
    if (document.activeElement !== $("engineSelect")) $("engineSelect").value = e.preference;
    let active = e.active_label || e.active;
    if (e.active === "seedvc" && w.status === "ready" && w.device) active += " · " + (w.gpu || w.device) + " (warm)";
    else if (e.active === "seedvc" && w.status === "starting") active += " · loading…";
    $("engineActive").textContent = active;
    $("engineReason").textContent = e.reason ? "(" + e.reason + ")" : "";
    if (!engineNoticeText && e.notice) { $("engineNotice").textContent = e.notice; $("engineNotice").hidden = false; }
    else if (!engineNoticeText) $("engineNotice").hidden = true;
    const installing = inst.status === "running";
    $("engineInstall").hidden = !installing;
    if (installing) {
      $("engineStep").textContent = "Step " + inst.step_index + " of " + inst.total_steps + ": " + (inst.message || "");
      $("engineBar").style.width = Math.round(((inst.step_index || 1) - 0.5) / inst.total_steps * 100) + "%";
      $("engineDetail").textContent = inst.detail || "";
    }
    let err = "";
    if (inst.status === "error" || inst.status === "unsupported") err = inst.message || inst.error || "";
    else if (e.fails >= 2 && e.last_error) err = "Seed-VC stopped working: " + e.last_error;
    $("engineError").textContent = err; $("engineError").hidden = !err;
    const gpu = e.gpu && e.gpu.present;
    const canInstall = gpu && !e.frozen && e.preference !== "freevc" && !installing && (!inst.installed || e.fails >= 2);
    $("engineInstallBtn").hidden = !canInstall;
    $("engineInstallBtn").textContent = inst.installed ? "Retry Seed-VC" : (inst.status === "error" || inst.status === "unsupported" ? "Retry install" : "Install Seed-VC now");
    $("engineLogBtn").hidden = !(inst.started || inst.installed || w.status === "error" || inst.status === "error");
    clearTimeout(engineTimer);
    engineTimer = setTimeout(refreshEngine, installing || w.status === "starting" ? 1500 : 8000);
    if (engineLogOpen) loadEngineLog();
  }
  async function refreshEngine() {
    try { renderEngine(await api("/api/engine")); }
    catch (e) { clearTimeout(engineTimer); engineTimer = setTimeout(refreshEngine, 8000); }
  }
  async function loadEngineLog() {
    try {
      const inst = await api("/api/engine/log?which=install"), wk = await api("/api/engine/log?which=worker");
      $("engineLog").textContent = "Install log: " + inst.path + "\n" + (inst.text || "(empty)") +
        "\n\nWorker log: " + wk.path + "\n" + (wk.text || "(empty)");
      $("engineLog").scrollTop = $("engineLog").scrollHeight;
    } catch (e) { $("engineLog").textContent = e.message; }
  }
  $("engineSelect").onchange = async () => {
    engineNotice("");
    try {
      renderEngine(await api("/api/engine/settings", { method: "POST", headers: { "Content-Type": "application/json" },
                                                      body: JSON.stringify({ engine: $("engineSelect").value }) }));
      if (running) engineNotice("The new engine is used the next time you press Start live.");
    } catch (e) { engineNotice(e.message); }
  };
  $("engineInstallBtn").onclick = async () => {
    engineNotice("");
    try { renderEngine(await api("/api/engine/install", { method: "POST" })); } catch (e) { engineNotice(e.message); }
  };
  $("engineLogBtn").onclick = () => {
    engineLogOpen = !engineLogOpen; $("engineLog").hidden = !engineLogOpen;
    $("engineLogBtn").textContent = engineLogOpen ? "Hide log" : "Show log";
    if (engineLogOpen) loadEngineLog();
  };
  refreshEngine();

  // ------------------------------------------------------------ updates
  let updateBusy = false;
  function renderUpdate(s) {
    if ($("versionLabel") && s.version) $("versionLabel").textContent = "Version " + s.version;
    if ($("autoUpdateToggle") && typeof s.auto_install === "boolean" && document.activeElement !== $("autoUpdateToggle")) {
      $("autoUpdateToggle").checked = s.auto_install;
    }
    const banner = $("updateBanner"), title = $("updateTitle"), notes = $("updateNotes"), files = $("updateFiles");
    const nowBtn = $("updateNowBtn"), laterBtn = $("updateLaterBtn"), dismissBtn = $("updateDismissBtn");
    if (s.busy && s.message) {
      banner.hidden = false; banner.className = "banner update";
      title.textContent = s.message;
      notes.textContent = ""; files.textContent = "";
      nowBtn.hidden = laterBtn.hidden = true; dismissBtn.hidden = true;
      return;
    }
    if (s.last && s.last.to) {
      banner.hidden = false; banner.className = "banner update";
      title.textContent = "Updated to " + s.last.to;
      notes.textContent = s.last.notes || ("Installed over " + (s.last.from || "the previous version") + ".");
      files.textContent = (s.last.files && s.last.files.length) ? ("Installed: " + s.last.files.join(", ")) : "";
      nowBtn.hidden = laterBtn.hidden = true; dismissBtn.hidden = false; dismissBtn.textContent = "Dismiss";
      return;
    }
    if (s.available && s.available.version) {
      banner.hidden = false; banner.className = "banner update";
      title.textContent = "Update " + s.available.version + " available";
      notes.textContent = s.available.notes || "";
      files.textContent = (s.available.files && s.available.files.length) ? ("Files: " + s.available.files.join(", ")) : "";
      nowBtn.hidden = false; laterBtn.hidden = false; dismissBtn.hidden = true;
      return;
    }
    if (s.error) {
      banner.hidden = false; banner.className = "banner error";
      title.textContent = "Update failed";
      notes.textContent = s.error; files.textContent = "";
      nowBtn.hidden = laterBtn.hidden = true; dismissBtn.hidden = false; dismissBtn.textContent = "Dismiss";
      return;
    }
    banner.hidden = true;
  }
  async function refreshUpdate() {
    try { renderUpdate(await api("/api/update/status")); }
    catch (e) { /* server still starting */ }
  }
  $("checkUpdateBtn").onclick = async () => {
    if (updateBusy) return;
    updateBusy = true;
    $("checkUpdateBtn").disabled = true;
    $("checkUpdateBtn").textContent = "Checking…";
    try {
      const r = await api("/api/update/check", { method: "POST" });
      if (r.error && !r.available) {
        $("updateBanner").hidden = false; $("updateBanner").className = "banner error";
        $("updateTitle").textContent = "Could not check for updates";
        $("updateNotes").textContent = r.error;
        $("updateFiles").textContent = "";
        $("updateNowBtn").hidden = $("updateLaterBtn").hidden = true;
        $("updateDismissBtn").hidden = false; $("updateDismissBtn").textContent = "Dismiss";
      } else if (!r.available) {
        $("updateBanner").hidden = false; $("updateBanner").className = "banner update";
        $("updateTitle").textContent = "You're on the latest version";
        $("updateNotes").textContent = "This is " + (r.current || $("versionLabel").textContent) + ".";
        $("updateFiles").textContent = "";
        $("updateNowBtn").hidden = $("updateLaterBtn").hidden = true;
        $("updateDismissBtn").hidden = false; $("updateDismissBtn").textContent = "Dismiss";
      } else {
        renderUpdate({ ...r, auto_install: $("autoUpdateToggle").checked, version: r.current, last: null, busy: false });
      }
    } catch (e) {
      $("updateBanner").hidden = false; $("updateBanner").className = "banner error";
      $("updateTitle").textContent = "Could not check for updates";
      $("updateNotes").textContent = e.message || "The update server could not be reached.";
      $("updateFiles").textContent = "";
      $("updateNowBtn").hidden = $("updateLaterBtn").hidden = true;
      $("updateDismissBtn").hidden = false; $("updateDismissBtn").textContent = "Dismiss";
    } finally {
      updateBusy = false; $("checkUpdateBtn").disabled = false; $("checkUpdateBtn").textContent = "Check for updates";
    }
  };
  $("updateNowBtn").onclick = async () => {
    $("updateNowBtn").disabled = true;
    $("updateTitle").textContent = "Installing update…";
    try {
      const r = await api("/api/update/apply", { method: "POST" });
      $("updateTitle").textContent = "Restarting…";
      $("updateNotes").textContent = "Installed " + (r.to || "the update") + ". The app will reopen in a moment.";
      $("updateNowBtn").hidden = $("updateLaterBtn").hidden = true;
      // poll until the new server is up, then reload
      const start = Date.now();
      (function waitUp() {
        fetch("/api/version").then(r => r.json()).then(j => {
          if (j && j.version && r.to && j.version === r.to) location.reload();
          else if (Date.now() - start < 20000) setTimeout(waitUp, 400);
          else location.reload();
        }).catch(() => { if (Date.now() - start < 20000) setTimeout(waitUp, 400); else location.reload(); });
      })();
    } catch (e) {
      $("updateBanner").className = "banner error";
      $("updateTitle").textContent = "Update failed";
      $("updateNotes").textContent = e.message;
      $("updateNowBtn").disabled = false;
    }
  };
  $("updateLaterBtn").onclick = () => { api("/api/update/later", { method: "POST" }).catch(() => {}); $("updateBanner").hidden = true; };
  $("updateDismissBtn").onclick = () => {
    api("/api/update/dismiss-last", { method: "POST" }).catch(() => {});
    $("updateBanner").hidden = true;
  };
  $("autoUpdateToggle").onchange = async () => {
    try { await api("/api/update/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ auto_install: $("autoUpdateToggle").checked }) }); }
    catch (e) { /* ignore */ }
  };
  refreshUpdate();
  setInterval(refreshUpdate, 4000);

  // ------------------------------------------------------------ 1.4.0: processing device + GPU preset
  async function loadDevices() {
    try {
      const d = await api("/api/devices");
      const sel = $("deviceSel"); sel.innerHTML = "";
      d.devices.forEach(x => { const o = document.createElement("option"); o.value = x.id; o.textContent = x.label; if (x.disabled) o.disabled = true; sel.appendChild(o); });
      const an = d.amd_notice;   // 1.4.3: AMD card present, no CUDA: say so (no AMD backend yet)
      ["amdNote", "amdNote2"].forEach(id => { const el = $(id); if (!el) return; el.hidden = !an; if (an) el.textContent = an.text; });
      if (d.amd === null) setTimeout(loadDevices, 5000);
      sel.value = d.selected;
      const p = d.pick || {};
      $("deviceNote").textContent = (p.note ? p.note + " " : "") + (d.detect_error && !(d.devices.length > 2) ? "GPU detection: " + d.detect_error : "")
        + (p.device === "cuda" && p.name ? "Using " + p.name + "." : p.device === "cpu" ? "Using the CPU (very slow)." : "");
      const ts = $("tierSel"); ts.innerHTML = "";
      const auto = document.createElement("option"); auto.value = "auto"; auto.textContent = "Auto (" + d.tiers[d.tier.auto].label + ")"; ts.appendChild(auto);
      Object.entries(d.tiers).forEach(([k, t]) => { const o = document.createElement("option"); o.value = k; o.textContent = t.label; ts.appendChild(o); });
      ts.value = d.tier.override ? d.tier.key : "auto";
      const t = d.tier;
      $("tierNote").textContent = t.note + " Recommended live: " + (vset.labels ? vset.labels[t.live_quality] : t.live_quality) + ", reference " + t.live_ref
        + ". Precision: " + t.precision + " (training " + t.train_precision + ")" + (t.train_batch ? ", training batch " + t.train_batch + " x " + t.train_accum : "") + ".";
    } catch (e) { $("deviceNote").textContent = "Could not read the devices: " + e.message; }
  }
  $("deviceSel").onchange = async () => { await saveSettings({ device: $("deviceSel").value }); loadDevices(); refreshEngine(); };
  $("tierSel").onchange = async () => { await saveSettings({ tier: $("tierSel").value }); loadDevices(); };
  $("tierApply").onclick = async () => {
    try { vset = await api("/api/devices/apply-tier", { method: "POST" }); paintSettings(); } catch (e) { liveErr(e.message); }
  };
  loadDevices();

  // ------------------------------------------------------------ 1.4.1: memory (usage, free when idle, free now)
  const fmtMb = (mb) => mb == null ? "n/a" : mb >= 1024 ? (mb / 1024).toFixed(1) + " GB" : Math.round(mb) + " MB";
  const fmtIdle = (s) => s == null ? "" : s < 90 ? Math.round(s) + " s" : Math.round(s / 60) + " min";
  let memTimer = 0, memMsg = "";
  function paintMemory(m) {
    const set = m.settings;
    $("memTotal").textContent = "Using " + fmtMb(m.total_mb) + " of memory (app " + fmtMb(m.app_mb) + ")";
    const ul = $("memParts"); ul.innerHTML = "";
    m.parts.forEach(p => {
      const li = document.createElement("li");
      li.textContent = p.label + ": " + (p.loaded ? (p.in_app ? "loaded (inside the app)" : fmtMb(p.mb)) +
        (p.busy ? " — in use (" + p.busy + ")" : p.idle_s != null ? " — idle " + fmtIdle(p.idle_s) : "") : "not loaded");
      ul.appendChild(li);
    });
    const g = m.gpu || {};
    $("memGpu").textContent = g.available
      ? "GPU memory: " + fmtMb(g.used_mb) + " of " + fmtMb(g.total_mb) + " in use by all programs" +
        (g.per_process ? "; this app " + fmtMb(g.app_mb) : "; this app's share is not reported by the Windows driver")
      : "No NVIDIA GPU memory reading available.";
    $("preloadToggle").checked = !!set.preload_at_startup;
    const sel = $("memIdleMin");
    if (!sel.options.length) {
      sel.add(new Option("Off", "0"));
      [15, 30, 60].forEach(c => sel.add(new Option(c + " minutes", c)));
    }
    // a value saved by an older version (1, 2, 5, 10 min) is still shown
    if (set.free_when_idle && ![...sel.options].some(o => o.value === String(set.idle_minutes))) sel.add(new Option(set.idle_minutes + (set.idle_minutes === 1 ? " minute" : " minutes"), set.idle_minutes));
    sel.value = set.free_when_idle ? String(set.idle_minutes) : "0";
    const dr = m.drive || {};
    $("hddTip").hidden = !dr.tip;
    if (dr.hdd) $("hddLetter").textContent = dr.hdd;
    const ev = (m.events || []).slice(-1)[0];
    $("memNote").textContent = memMsg || (ev ? "Last freed: " + ev.resource + " (" + ev.why + ", " + fmtIdle(ev.ago_s) + " ago)." : "");
  }
  async function pollMemory() {
    clearTimeout(memTimer);
    if (!document.hidden) {
      try { paintMemory(await api("/api/memory")); } catch (e) { $("memTotal").textContent = "Memory usage unavailable: " + e.message; }
    }
    memTimer = setTimeout(pollMemory, 6000);
  }
  async function saveMemory(changes) {
    try { memMsg = ""; paintMemory(await api("/api/memory/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(changes) })); }
    catch (e) { memMsg = e.message; pollMemory(); }
  }
  $("hddTipOk").onclick = async () => { $("hddTip").hidden = true; try { await api("/api/drive/dismiss", { method: "POST" }); } catch (e) { /* shown again next time */ } };
  $("preloadToggle").onchange = () => saveMemory({ preload_at_startup: $("preloadToggle").checked });
  $("memIdleMin").onchange = () => {
    const m = parseInt($("memIdleMin").value, 10);
    saveMemory(m > 0 ? { free_when_idle: true, idle_minutes: m } : { free_when_idle: false });
  };
  $("preloadNow").onclick = async () => {
    $("preloadNow").disabled = true;
    try { await api("/api/preload/run", { method: "POST" }); memMsg = ""; } catch (e) { memMsg = e.message; }
    setTimeout(() => { $("preloadNow").disabled = false; }, 1500);
    pollStatusSoon();
  };
  $("memFree").onclick = async () => {
    $("memFree").disabled = true;
    try {
      const r = await api("/api/memory/free", { method: "POST" });
      const names = { xtts: "text-to-speech model", vc: "FreeVC", seedvc: "Seed-VC" };
      const sk = Object.entries(r.skipped).map(([k, v]) => (names[k] || k) + " (" + v + ")");
      memMsg = (r.freed.length ? "Freed: " + r.freed.map(k => names[k] || k).join(", ") + ". " : "Nothing was loaded that could be freed. ") +
        (sk.length ? "Kept: " + sk.join(", ") + "." : "");
      paintMemory(r.memory);
      setTimeout(() => { memMsg = ""; }, 8000);
    } catch (e) { memMsg = e.message; }
    $("memFree").disabled = false;
  };
  pollMemory();

  // ------------------------------------------------------------ 1.4.0: Train this voice
  let trVoice = null, trTimer = 0, trSummary = null;
  const fmtDur = (s) => s >= 60 ? Math.floor(s / 60) + " min " + String(Math.round(s % 60)).padStart(2, "0") + " s" : Math.round(s) + " s";
  function openTrain(v) {
    trVoice = v; $("trName").textContent = v.name; $("trError").hidden = true; $("trClipMsg").dataset.err = "";
    $("trainDlg").showModal(); refreshTrain();
  }
  $("trClose").onclick = () => { $("trainDlg").close(); };
  $("trainDlg").addEventListener("close", () => { clearTimeout(trTimer); trVoice = null; refreshCatalog(); });
  async function trApi(path, opts) { return api("/api/voices/" + trVoice.id + path, opts); }
  async function refreshTrain() {
    clearTimeout(trTimer);
    if (!trVoice) return;
    let j;
    try { j = await trApi("/training"); } catch (e) { $("trError").textContent = e.message; $("trError").hidden = false; return; }
    trSummary = j; renderTrain(j);
    if (["preparing", "starting", "running"].includes(j.status) || j.active || j.queued) trTimer = setTimeout(refreshTrain, 2000);
  }
  function renderTrain(j) {
    const av = j.availability || {};
    $("trUnavailable").hidden = !!av.ok; $("trUnavailable").textContent = av.reason || "";
    const ps = $("trPreset");
    if (!ps.options.length) Object.entries(j.preset_labels).forEach(([k, l]) => { const o = document.createElement("option"); o.value = k; o.textContent = l; ps.appendChild(o); });
    ps.value = j.preset || j.default_preset;
    // data summary
    const box = $("trData"); box.innerHTML = "";
    const head = document.createElement("div"); head.className = "small";
    const audio = j.audio || [];
    const usedS = audio.reduce((a, e) => a + (e.used_s != null ? e.used_s : e.seconds || 0), 0);
    const src = audio.find(e => e.role === "source");
    head.textContent = "Training audio: " + (src ? "the full original of this voice's sample (" + fmtDur(src.seconds) + ", from the Library)" : "this voice's sample (" + (trVoice.duration || 0).toFixed(0) + " s)")
      + (j.clips.length ? " + " + j.clips.length + " extra clip(s)" : "") + " · " + fmtDur(usedS) + " in total.";
    box.appendChild(head);
    const total = audio.length ? usedS : (trVoice.duration || 0) + (j.clips || []).reduce((a, c) => a + c.seconds, 0);
    const capped = audio.some(e => e.used_s != null && e.seconds - e.used_s > 1);
    if (capped) { const w = document.createElement("div"); w.className = "note warn"; w.textContent = "Only the first 15 minutes of audio are used for one training run."; box.appendChild(w); }
    if (src) {
      const ul0 = document.createElement("ul"); const li0 = document.createElement("li");
      const lab0 = document.createElement("label"); const cb0 = document.createElement("input"); cb0.type = "checkbox"; cb0.checked = true; cb0.disabled = j.active;
      cb0.onchange = async () => { try { const r = await trApi("/training/audio/" + src.id, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ train: cb0.checked }) }); trSummary = r; renderTrain(r); } catch (e) { $("trClipMsg").textContent = e.message; cb0.checked = !cb0.checked; } };
      lab0.append(cb0, document.createTextNode(" " + src.name + " · " + fmtDur(src.seconds) + " · full original (linked)")); li0.appendChild(lab0); ul0.appendChild(li0); box.appendChild(ul0);
    }
    if (total < j.warn_total_s) {
      const w = document.createElement("div"); w.className = "note warn";
      w.textContent = "That's under 1 minute of audio. Training still works, but 1-10 minutes of clean speech of this character gives a much closer match. Add more clips if you have them.";
      box.appendChild(w);
    }
    if (j.clips.length) {
      const ul = document.createElement("ul");
      j.clips.forEach(c => {
        const li = document.createElement("li");
        const lab = document.createElement("label"); const cb = document.createElement("input"); cb.type = "checkbox"; cb.checked = c.train !== false; cb.disabled = j.active; cb.title = "Include this clip in training";
        cb.onchange = async () => { try { const r = await trApi("/training/audio/" + c.id, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ train: cb.checked }) }); trSummary = r; renderTrain(r); } catch (e) { $("trClipMsg").textContent = e.message; cb.checked = !cb.checked; } };
        lab.append(cb, document.createTextNode(" " + c.name + " · " + fmtDur(c.seconds))); li.appendChild(lab);
        const b = document.createElement("button"); b.className = "btn small ghost"; b.textContent = "Remove"; b.type = "button";
        b.disabled = j.active;
        b.onclick = async () => { try { renderTrain(await trApi("/training/clips/" + c.id, { method: "DELETE" })); } catch (e) { $("trClipMsg").textContent = e.message; } };
        li.appendChild(b); ul.appendChild(li);
      });
      box.appendChild(ul);
    }
    if (j.dataset) {
      const d = document.createElement("div"); d.className = "muted small";
      d.textContent = "Last prepared: " + j.dataset.utterances + " clean pieces, " + fmtDur(j.dataset.seconds) + " of speech." + (j.dataset.warnings || []).map(w => " " + w.text).join("");
      box.appendChild(d);
    }
    // progress
    const runningish = ["preparing", "starting", "running"].includes(j.status);
    $("trProgressBox").hidden = !(runningish || ["cancelled", "interrupted", "error", "done"].includes(j.status));
    const pct = j.total ? Math.min(100, 100 * (j.step || 0) / j.total) : 0;
    $("trBar").style.width = (j.status === "done" ? 100 : pct) + "%";
    let st = j.message || "";
    if (j.status === "running") st = "Step " + j.step + " of " + j.total + (j.eta_s != null ? " · about " + fmtDur(j.eta_s) + " left" : "") + (j.loss != null ? " · loss " + Number(j.loss).toFixed(3) : "")
      + (j.batch_size ? " · batch " + j.batch_size + " x " + j.accum : "") + (j.precision ? " · " + j.precision : "") + (j.vram_peak_mb ? " · GPU memory " + (j.vram_peak_mb / 1024).toFixed(1) + " GB" : "")
      + (j.message && j.message.startsWith("Stopping") ? " · " + j.message : "");
    $("trStatus").textContent = st;
    $("trError").hidden = j.status !== "error"; $("trError").textContent = j.status === "error" ? (j.message || j.error || "Training failed.") : "";
    // buttons
    const other = trSummary && trSummary.busy && trSummary.busy !== trVoice.id;
    $("trStart").hidden = runningish;
    $("trStart").disabled = !av.ok || other;
    const resumable = j.resumable && ["cancelled", "interrupted", "error"].includes(j.status);
    $("trStart").textContent = resumable ? "Resume training now" : (j.model ? "Train again now" : "Start training now");
    $("trStart").title = other ? "Another voice is training right now." : "";
    $("trQueue").textContent = resumable ? "Add resume to queue" : "Add to queue";
    $("trQueue").hidden = runningish || !!j.queued;
    $("trQueue").disabled = !(av.ok || av.transient);
    $("trStart").hidden = runningish || !!j.queued;
    $("trQueuedText").textContent = j.queued ? (j.queued.status === "running" ? "This voice is training from the queue." : "In the training queue (position " + j.queued.position + ").") : "";
    $("trUnqueue").hidden = !j.queued || j.queued.status === "running";
    $("trQueued").hidden = !j.queued;
    $("trCancel").hidden = !runningish && !(j.queued && j.queued.status === "running");
    $("trDiscard").hidden = runningish || !j.resumable;
    $("trClipInput").disabled = runningish;
    // trained model
    const mbox = $("trModel"); mbox.innerHTML = "";
    if (j.model) {
      const m = j.model;
      const row = document.createElement("div"); row.className = "vc-row";
      const lab = document.createElement("label");
      const cb = document.createElement("input"); cb.type = "checkbox"; cb.checked = !!m.use; cb.disabled = !m.compatible;
      cb.onchange = async () => { try { renderTrain(await trApi("/trained", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ use: cb.checked }) })); } catch (e) { $("trClipMsg").textContent = e.message; } };
      lab.append(cb, document.createTextNode(" Use trained voice (off = base model)"));
      const del = document.createElement("button"); del.type = "button"; del.className = "btn small danger"; del.textContent = "Delete trained model";
      del.onclick = async () => {
        if (!confirm("Delete the trained model for " + trVoice.name + "? The voice itself stays and goes back to the base model.")) return;
        try { renderTrain(await trApi("/trained", { method: "DELETE" })); } catch (e) { $("trClipMsg").textContent = e.message; }
      };
      row.append(lab, del); mbox.appendChild(row);
      const info = document.createElement("p"); info.className = "muted small";
      info.textContent = "Trained " + new Date(m.created * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) + " · " + m.steps + " steps on " + fmtDur(m.seconds || 0) + " of speech · " + m.size_mb + " MB"
        + (m.compatible ? "" : " · made for a different Seed-VC version, so the base model is used. Train again to update it.");
      mbox.appendChild(info);
    }
  }
  $("trStart").onclick = async () => {
    $("trError").hidden = true;
    const resume = $("trStart").textContent.startsWith("Resume");
    try { renderTrain(await trApi("/training/start", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ preset: $("trPreset").value, resume }) })); refreshTrain(); }
    catch (e) { $("trError").textContent = e.message; $("trError").hidden = false; }
  };
  function renderTrainQueueBits() { /* the queue panel changed: re-read this voice's queue state */ if (trVoice && !trBusyRefresh) { trBusyRefresh = true; refreshTrain().finally(() => { trBusyRefresh = false; }); } }
  let trBusyRefresh = false;
  $("trQueue").onclick = async () => {
    $("trError").hidden = true;
    const resume = $("trQueue").textContent.startsWith("Add resume");
    try { await api("/api/training/queue/add", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ voice: trVoice.id, preset: $("trPreset").value, resume }) }); refreshQueue(); refreshTrain(); }
    catch (e) { $("trError").textContent = e.message; $("trError").hidden = false; }
  };
  $("trUnqueue").onclick = async () => {
    const q = trSummary && trSummary.queued; if (!q) return;
    try { await api("/api/training/queue/" + encodeURIComponent(q.id), { method: "DELETE" }); refreshQueue(); refreshTrain(); }
    catch (e) { $("trError").textContent = e.message; $("trError").hidden = false; }
  };
  $("trCancel").onclick = async () => { try { renderTrain(await trApi("/training/cancel", { method: "POST" })); refreshTrain(); } catch (e) { $("trError").textContent = e.message; $("trError").hidden = false; } };
  $("trDiscard").onclick = async () => {
    if (!confirm("Discard the saved training progress for " + trVoice.name + "?")) return;
    try { renderTrain(await trApi("/training/discard", { method: "POST" })); } catch (e) { $("trError").textContent = e.message; $("trError").hidden = false; }
  };
  $("trClipInput").onchange = async () => {
    const files = [...$("trClipInput").files]; $("trClipInput").value = "";
    for (const f of files) {
      $("trClipMsg").textContent = "Adding " + f.name + "…";
      const fd = new FormData(); fd.append("file", f);
      try { const j = await trApi("/training/clips", { method: "POST", body: fd }); renderTrain(j); $("trClipMsg").textContent = "Added " + f.name + "."; }
      catch (e) { $("trClipMsg").textContent = f.name + ": " + e.message; }
    }
  };
  // ------------------------------------------------------------ 1.4.0: Export voice
  let exVoice = null, exFolderDefault = "";
  async function openExport(v) {
    exVoice = v; $("exName").textContent = v.name; $("exError").hidden = true; $("exResult").textContent = "";
    $("exDownload").hidden = true; $("exReveal").hidden = true; $("exGo").disabled = false;
    const t = v.trained;
    $("exModel").checked = false; $("exModel").disabled = !t;
    $("exModelNote").textContent = t ? "(about " + t.size_mb + " MB; works in Seed-VC only, not in Chatterbox)" : "(train this voice first)";
    if (!exFolderDefault) { try { exFolderDefault = (await api("/api/export/folder")).folder; } catch (e) { exFolderDefault = ""; } }
    if (!$("exFolder").value) $("exFolder").value = exFolderDefault;
    $("exportDlg").showModal();
  }
  $("exClose").onclick = () => $("exportDlg").close();
  $("exGo").onclick = async () => {
    $("exError").hidden = true; $("exGo").disabled = true; $("exResult").textContent = "Exporting…";
    try {
      const j = await api("/api/voices/" + exVoice.id + "/export", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ include_model: $("exModel").checked, folder: $("exFolder").value }) });
      $("exResult").textContent = "Saved " + j.name + " (" + (j.bytes / 1e6).toFixed(1) + " MB) to " + j.folder + ". Reference: " + j.ref.seconds.toFixed(1) + " s." + (j.ref.notes || []).map(n => " " + n).join("");
      $("exDownload").href = j.url; $("exDownload").hidden = false; $("exReveal").hidden = false; $("exReveal").dataset.name = j.name;
    } catch (e) { $("exResult").textContent = ""; $("exError").textContent = e.message; $("exError").hidden = false; }
    $("exGo").disabled = false;
  };
  $("exReveal").onclick = async () => { try { await api("/api/exports/" + encodeURIComponent($("exReveal").dataset.name) + "/reveal", { method: "POST" }); } catch (e) { $("exError").textContent = e.message; $("exError").hidden = false; } };

  // ------------------------------------------------------------ 1.4.2: training queue
  const ACTIVE_ST = ["preparing", "starting", "running"];
  const mmss = (s) => { s = Math.max(0, Math.round(s || 0)); return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0"); };
  const fmtMB = (b) => b >= 1e9 ? (b / 1e9).toFixed(2) + " GB" : (b / 1e6).toFixed(1) + " MB";
  let qData = null, qTimer = 0;
  const QSTATUS = { queued: "Queued", running: "Running", done: "Done", failed: "Failed", cancelled: "Cancelled", interrupted: "Interrupted" };
  async function qCall(path, method, body) {
    $("qError").hidden = true;
    try {
      const j = await api("/api/training/queue" + path, { method: method || "GET", headers: body ? { "Content-Type": "application/json" } : undefined, body: body ? JSON.stringify(body) : undefined });
      qData = j; renderQueue(); return j;
    } catch (e) { $("qError").textContent = e.message; $("qError").hidden = false; throw e; }
  }
  async function refreshQueue() {
    clearTimeout(qTimer);
    try { qData = await api("/api/training/queue"); renderQueue(); } catch (e) { /* server restarting */ }
    const live = qData && (qData.counts.running || qData.counts.queued || qData.manual);
    qTimer = setTimeout(refreshQueue, live ? 3000 : 15000);
  }
  function renderQueue() {
    const j = qData; if (!j) return;
    const jobs = j.jobs, open = jobs.filter(x => x.status === "queued" || x.status === "running").length;
    $("queueBadge").hidden = !jobs.length; $("queueBadge").textContent = open ? open + " waiting / running" : jobs.length + " finished";
    $("qEmpty").hidden = jobs.length > 0 || !!j.manual;
    $("qWait").hidden = !(j.waiting && j.counts.queued); $("qWait").textContent = j.waiting || "";
    $("qManual").hidden = !j.manual;
    if (j.manual) $("qManual").textContent = "Training now (started from the Train dialog): " + j.manual.voice_name + (j.manual.total ? " · step " + (j.manual.step || 0) + " of " + j.manual.total : "") + ". The queue continues when it finishes.";
    const ul = $("qList"); ul.innerHTML = "";
    const queued = jobs.filter(x => x.status === "queued");
    jobs.forEach(x => {
      const li = document.createElement("li"); li.className = "qitem " + x.status;
      const top = document.createElement("div"); top.className = "qtop";
      const nm = document.createElement("b"); nm.textContent = x.voice_name; top.appendChild(nm);
      const st = document.createElement("span"); st.className = "qst " + x.status; st.textContent = QSTATUS[x.status] || x.status; top.appendChild(st);
      const info = document.createElement("span"); info.className = "muted small";
      info.textContent = (j.preset_labels[x.preset] || x.preset) + " · " + fmtDur(x.audio_s) + " of training audio";
      top.appendChild(info); li.appendChild(top);
      if (x.status === "running" || x.status === "done" || (x.percent > 0 && x.status !== "queued")) {
        const bar = document.createElement("div"); bar.className = "eprog"; const b = document.createElement("div"); b.className = "ebar"; b.style.width = (x.percent || 0) + "%"; bar.appendChild(b); li.appendChild(bar);
      }
      const det = document.createElement("div"); det.className = "muted small";
      if (x.status === "running") det.textContent = (x.train_status === "running" ? "Step " + (x.step || 0) + " of " + x.total + (x.eta_s != null ? " · about " + fmtDur(x.eta_s) + " left" : "") + (x.loss != null ? " · loss " + Number(x.loss).toFixed(3) : "") : (x.message || "Starting…"));
      else if (x.status === "queued") det.textContent = "Position " + (queued.indexOf(x) + 1) + " of " + queued.length + (x.resume ? " · resumes from its last checkpoint" : "");
      else det.textContent = x.message || "";
      li.appendChild(det);
      const act = document.createElement("div"); act.className = "vactions";
      const mk = (label, fn, cls, dis) => { const bt = document.createElement("button"); bt.type = "button"; bt.className = "btn small " + (cls || ""); bt.textContent = label; bt.disabled = !!dis; bt.onclick = () => fn().catch(() => {}); act.appendChild(bt); };
      const id = encodeURIComponent(x.id);
      if (x.status === "queued") {
        const qi = queued.indexOf(x);
        mk("▲", () => qCall("/" + id + "/move", "POST", { direction: "up" }), "ghost", qi === 0);
        mk("▼", () => qCall("/" + id + "/move", "POST", { direction: "down" }), "ghost", qi === queued.length - 1);
        mk("Remove", () => qCall("/" + id, "DELETE"), "danger");
      } else if (x.status === "running") {
        mk("Cancel", async () => { if (confirm("Cancel the training of " + x.voice_name + "? Its progress is saved and it can be resumed later.")) await qCall("/" + id + "/cancel", "POST"); }, "danger");
      } else if (x.status === "interrupted") {
        mk("Resume", () => qCall("/" + id + "/requeue", "POST", { resume: true }));
        mk("Start again", () => qCall("/" + id + "/requeue", "POST", { resume: false }), "ghost");
        mk("Remove", () => qCall("/" + id, "DELETE"), "ghost");
      } else {
        mk("Queue again", () => qCall("/" + id + "/requeue", "POST", { resume: null }), "ghost", x.status === "done");
        mk("Remove", () => qCall("/" + id, "DELETE"), "ghost");
      }
      li.appendChild(act); ul.appendChild(li);
    });
    $("qPause").textContent = j.paused ? "Resume queue" : "Pause queue";
    $("qPause").disabled = !j.counts.queued && !j.paused;
    $("qClear").disabled = !(j.counts.done + j.counts.failed + j.counts.cancelled);
    $("qAutoRun").checked = !!j.settings.auto_run; $("qPauseLive").checked = !!j.settings.pause_when_live;
    if (j.counts.running || j.counts.queued) $("queuePanel").open = true;
    if (trVoice && $("trainDlg").open) renderTrainQueueBits();
  }
  $("qPause").onclick = () => qCall(qData && qData.paused ? "/resume" : "/pause", "POST").catch(() => {});
  $("qClear").onclick = () => qCall("/clear-finished", "POST").catch(() => {});
  $("qAutoRun").onchange = () => qCall("/settings", "POST", { auto_run: $("qAutoRun").checked }).catch(() => {});
  $("qPauseLive").onchange = () => qCall("/settings", "POST", { pause_when_live: $("qPauseLive").checked }).catch(() => {});
  $("qAll").onclick = async () => {
    let u; try { u = await api("/api/training/queue/untrained"); } catch (e) { $("qError").textContent = e.message; $("qError").hidden = false; return; }
    if (!u.voices.length) { $("qError").textContent = "Every voice is already trained or already in the queue."; $("qError").hidden = false; return; }
    const ul = $("qaList"); ul.innerHTML = ""; u.voices.forEach(v => { const li = document.createElement("li"); li.textContent = v.name; ul.appendChild(li); });
    const ps = $("qaPreset"); if (!ps.options.length && qData) Object.entries(qData.preset_labels).forEach(([k, l]) => ps.add(new Option(l, k)));
    ps.value = qData ? qData.default_preset : "standard";
    $("queueAllDlg").dataset.ids = JSON.stringify(u.voices.map(v => v.id)); $("queueAllDlg").showModal();
  };
  $("qaCancel").onclick = () => $("queueAllDlg").close();
  $("qaOk").onclick = async () => {
    const ids = JSON.parse($("queueAllDlg").dataset.ids || "[]"); $("queueAllDlg").close();
    try { const j = await qCall("/add-untrained", "POST", { preset: $("qaPreset").value, voices: ids });
      if (j.skipped && j.skipped.length) { $("qError").textContent = "Skipped: " + j.skipped.map(s => s.name + " (" + s.reason + ")").join("; "); $("qError").hidden = false; } } catch (e) {}
  };

  // ------------------------------------------------------------ 1.4.2: Library
  let libData = null, libAudio = null, libPlayBtn = null;
  const LIB_KIND = { upload: "Uploaded file", video: "Video file", youtube: "YouTube", recording: "Recording", clip: "Training clip", sample: "Voice sample", audio: "Uploaded file" };
  const LIB_ROLE = { source: "Full source", clip: "Training clip", sample: "Voice sample" };
  function libStop() { try { if (libAudio) { libAudio.pause(); libAudio = null; } } catch (e) {} if (libPlayBtn) { libPlayBtn.textContent = "▶"; libPlayBtn = null; } }
  async function loadLibrary() {
    try { libData = await api("/api/library"); } catch (e) { return; }
    renderLibrary();
  }
  function libErr(m) { $("libError").textContent = m; $("libError").hidden = !m; }
  function renderLibrary() {
    const j = libData; if (!j) return;
    const u = j.usage;
    $("libBadge").hidden = !j.items.length; $("libBadge").textContent = j.items.length + " item" + (j.items.length === 1 ? "" : "s") + " · " + fmtMB(u.bytes);
    $("libEmpty").hidden = j.items.length > 0;
    $("libUsage").textContent = j.items.length ? "Total: " + j.items.length + " item(s), " + fmtDur(u.seconds) + " of audio, " + fmtMB(u.bytes) + " on disk" + (u.disk_free != null ? " (" + fmtMB(u.disk_free) + " free on this drive)." : ".") : "";
    $("libFolder").textContent = "Stored in " + j.folder;
    const box = $("libList"); box.innerHTML = "";
    const groups = new Map();
    j.voices.slice().reverse().forEach(v => groups.set(v.id, { name: v.name, items: [], gone: false, voice: v }));
    j.items.forEach(it => { if (!groups.has(it.voice)) groups.set(it.voice, { name: it.voice_name + " (voice deleted)", items: [], gone: true }); groups.get(it.voice).items.push(it); });
    groups.forEach((g, vid) => {
      if (!g.items.length) return;
      const h = document.createElement("div"); h.className = "libgroup";
      const bytes = (u.by_voice[vid] || {}).bytes || 0;
      h.appendChild(avatarEl(g.voice || { name: g.name }, "xs"));
      h.appendChild(document.createTextNode(g.name + " · " + g.items.length + " item(s) · " + fmtMB(bytes))); box.appendChild(h);
      g.items.forEach(it => box.appendChild(libRow(it, g.gone)));
    });
  }
  function libRow(it, gone, pick) {
    const row = document.createElement("div"); row.className = "libitem" + (it.exists ? "" : " missing");
    const top = document.createElement("div"); top.className = "libtop";
    const play = document.createElement("button"); play.type = "button"; play.className = "btn small"; play.textContent = "▶"; play.title = "Play / stop"; play.disabled = !it.exists;
    play.onclick = () => {
      if (libPlayBtn === play) { libStop(); return; }
      libStop(); stopAllPlayback();
      libAudio = new Audio("/api/library/" + it.id + "/audio"); libPlayBtn = play; play.textContent = "■";
      const reset = () => { if (libPlayBtn === play) { play.textContent = "▶"; libPlayBtn = null; } };
      libAudio.onended = reset; libAudio.onerror = reset; libAudio.play().catch(reset);
    };
    const nm = document.createElement("b"); nm.className = "libname"; nm.textContent = it.name;
    const role = document.createElement("span"); role.className = "qchip"; role.textContent = LIB_ROLE[it.role] || it.role;
    top.append(play, nm, role);
    if (it.linked_sample) { const c = document.createElement("span"); c.className = "qchip trained"; c.textContent = "linked to sample"; c.title = "The voice's " + libData.sample_seconds + " s sample was cut from this file."; top.appendChild(c); }
    if (it.in_queue) { const c = document.createElement("span"); c.className = "qchip training"; c.textContent = "in queue"; top.appendChild(c); }
    if (!it.exists) { const c = document.createElement("span"); c.className = "qchip poor"; c.textContent = "file missing"; top.appendChild(c); }
    row.appendChild(top);
    const meta = document.createElement("div"); meta.className = "vmeta";
    let m = (LIB_KIND[it.kind] || it.kind) + " · " + fmtDur(it.duration || 0) + " · " + new Date(it.added).toLocaleDateString([], { dateStyle: "medium" }) + " · " + (it.role === "sample" ? "uses no extra space" : fmtMB(it.disk_bytes));
    if (it.original && it.original !== it.name) m += " · from " + it.original;
    if (it.window) m += " · sample window " + mmss(it.window.start) + "–" + mmss(it.window.end);
    meta.textContent = m; row.appendChild(meta);
    if (it.url) { const a = document.createElement("div"); a.className = "vmeta"; a.textContent = it.url; row.appendChild(a); }
    if (pick) return row;
    const note = document.createElement("input"); note.type = "text"; note.className = "libnote"; note.placeholder = "Add a note…"; note.value = it.note || ""; note.maxLength = 1000;
    note.onchange = async () => { try { await api("/api/library/" + it.id, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ note: note.value }) }); libErr(""); } catch (e) { libErr(e.message); } };
    row.appendChild(note);
    const act = document.createElement("div"); act.className = "vactions";
    const mk = (label, fn, cls, dis) => { const b = document.createElement("button"); b.type = "button"; b.className = "btn " + (cls || ""); b.textContent = label; b.disabled = !!dis; b.onclick = () => fn(b); act.appendChild(b); return b; };
    if (it.role !== "sample") {
      const lab = document.createElement("label"); lab.className = "ex-opt libtrain";
      const cb = document.createElement("input"); cb.type = "checkbox"; cb.checked = !!it.train;
      cb.onchange = async () => { try { await api("/api/library/" + it.id, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ train: cb.checked }) }); loadLibrary(); } catch (e) { libErr(e.message); cb.checked = !cb.checked; } };
      lab.append(cb, document.createTextNode(" Use in training")); act.appendChild(lab);
    }
    mk("✎ Rename", () => {
      const inp = document.createElement("input"); inp.type = "text"; inp.className = "libname-edit"; inp.value = it.name; inp.maxLength = 100;
      nm.replaceWith(inp); inp.focus(); inp.select();
      let done = false;
      const fin = async (save) => { if (done) return; done = true;
        if (save && inp.value.trim() && inp.value.trim() !== it.name) { try { await api("/api/library/" + it.id, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: inp.value.trim() }) }); } catch (e) { libErr(e.message); } }
        loadLibrary(); };
      inp.onkeydown = e => { if (e.key === "Enter") fin(true); if (e.key === "Escape") fin(false); };
      inp.onblur = () => fin(true);
    }, "", it.role === "sample" && false);
    if (it.role !== "sample" && it.voice_exists) mk("✂ Use this window as the sample…", (b) => libWindowEditor(it, row, b), "", !it.exists);
    if (it.role !== "sample") mk("➜ Move to another voice…", (b) => libMoveEditor(it, row, b), "", false);
    mk("⬇ Export", async (b) => {
      try { const r = await api("/api/library/" + it.id + "/export", { method: "POST" }); libErr("");
        b.textContent = "Saved ✓"; b.title = r.path; const ex = document.createElement("span"); ex.className = "muted small"; ex.textContent = "Saved to " + r.path + " ";
        const rv = document.createElement("button"); rv.type = "button"; rv.className = "btn small ghost"; rv.textContent = "Show in folder";
        rv.onclick = async () => { try { await api("/api/exports/" + encodeURIComponent(r.name) + "/reveal", { method: "POST" }); } catch (e) { libErr(e.message); } };
        ex.appendChild(rv); row.appendChild(ex);
      } catch (e) { libErr(e.message); }
    }, "", !it.exists);
    if (it.role === "sample") { const n = document.createElement("span"); n.className = "muted small"; n.textContent = "This is the voice's own sample. Delete the voice to remove it."; act.appendChild(n); }
    else mk("🗑 Delete", () => {
      let msg = "Delete “" + it.name + "” (" + fmtMB(it.disk_bytes) + ") from the Library?";
      if (it.linked_sample) msg += "\n\nThe voice's 30 s sample stays. Only the link to this full original is removed, so training will use the 30 s sample alone.";
      if (it.in_queue) msg += "\n\nIt is used by a job in the training queue; that job will fail when its turn comes.";
      if (!confirm(msg)) return;
      api("/api/library/" + it.id, { method: "DELETE" }).then(j => { libData = j; renderLibrary(); refreshCatalog(); libErr(""); }).catch(e => libErr(e.message));
    }, "danger");
    row.appendChild(act);
    return row;
  }
  function libWindowEditor(it, row, btn) {
    if (row.querySelector(".libedit")) { row.querySelector(".libedit").remove(); return; }
    const ed = document.createElement("div"); ed.className = "libedit";
    const max = Math.max(0, Math.floor((it.duration || 0) - 2));
    const cur = it.window ? it.window.start : 0;
    const rng = document.createElement("input"); rng.type = "range"; rng.min = 0; rng.max = max; rng.step = 0.5; rng.value = Math.min(cur, max);
    const lab = document.createElement("span"); lab.className = "small";
    const upd = () => { lab.textContent = "Start " + mmss(+rng.value) + " · window " + mmss(+rng.value) + "–" + mmss(Math.min(it.duration, +rng.value + libData.sample_seconds)); };
    rng.oninput = upd; upd();
    const pv = document.createElement("button"); pv.type = "button"; pv.className = "btn small"; pv.textContent = "▶ Hear from here";
    pv.onclick = () => { libStop(); stopAllPlayback(); libAudio = new Audio("/api/library/" + it.id + "/audio#t=" + rng.value + "," + (+rng.value + libData.sample_seconds)); libAudio.currentTime = +rng.value; libAudio.play().catch(() => {}); setTimeout(() => { if (libAudio) libAudio.pause(); }, libData.sample_seconds * 1000); };
    const go = document.createElement("button"); go.type = "button"; go.className = "btn small primary"; go.textContent = "Use as the sample";
    go.onclick = async () => {
      if (!confirm("Replace " + it.voice_name + "'s sample with this " + libData.sample_seconds + " s window? The previous sample is kept as ref.previous.wav in the voice's folder.")) return;
      go.disabled = true;
      try { const r = await api("/api/library/" + it.id + "/use-window", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ start: +rng.value }) });
        libData = r; renderLibrary(); refreshCatalog(); libErr(""); }
      catch (e) { libErr(e.message); go.disabled = false; }
    };
    ed.append(rng, lab, pv, go); row.appendChild(ed);
  }
  function libMoveEditor(it, row) {
    if (row.querySelector(".libedit")) { row.querySelector(".libedit").remove(); return; }
    const ed = document.createElement("div"); ed.className = "libedit";
    const sel = document.createElement("select"); sel.className = "libsel";
    libData.voices.filter(v => v.id !== it.voice).forEach(v => sel.add(new Option(v.name, v.id)));
    const go = document.createElement("button"); go.type = "button"; go.className = "btn small primary"; go.textContent = "Move";
    go.disabled = !sel.options.length;
    go.onclick = async () => { try { libData = await api("/api/library/" + it.id + "/move", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ voice: sel.value }) }); renderLibrary(); refreshCatalog(); libErr(""); } catch (e) { libErr(e.message); } };
    ed.append(document.createTextNode("Move to "), sel, go);
    if (it.role === "source") { const n = document.createElement("span"); n.className = "muted small"; n.textContent = "It becomes a training clip of the other voice."; ed.appendChild(n); }
    row.appendChild(ed);
  }
  $("libPanel").addEventListener("toggle", () => { if ($("libPanel").open) loadLibrary(); else libStop(); });
  $("queuePanel").addEventListener("toggle", () => { if ($("queuePanel").open) refreshQueue(); });

  // Train dialog: pick from the Library
  $("trPick").onclick = async () => {
    await loadLibrary(); if (!libData || !trVoice) return;
    $("lpName").textContent = trVoice.name;
    const box = $("lpList"); box.innerHTML = "";
    const have = new Set((trSummary && trSummary.audio ? trSummary.audio : []).map(a => a.id));
    const cand = libData.items.filter(it => it.exists && it.role !== "sample" && !(it.voice === trVoice.id && have.has(it.id)));
    $("lpEmpty").hidden = cand.length > 0;
    cand.forEach(it => {
      const r = libRow(it, false, true);
      const add = document.createElement("button"); add.type = "button"; add.className = "btn small primary"; add.textContent = "Add to training";
      add.onclick = async () => { try { const j = await trApi("/training/clips/from-library", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ item_id: it.id }) }); renderTrain(j); trSummary = j; add.textContent = j.clip && j.clip.duplicate ? "Already included" : "Added ✓"; add.disabled = true; loadLibrary(); } catch (e) { $("trClipMsg").textContent = e.message; } };
      r.querySelector(".libtop").appendChild(add); box.appendChild(r);
    });
    $("libPickDlg").showModal();
  };
  $("lpClose").onclick = () => { libStop(); $("libPickDlg").close(); };

  // ------------------------------------------------------------ 1.4.2: window frame (custom title bar)
  (function frame() {
    const qs = new URLSearchParams(location.search);
    if (qs.get("shell") === "custom") sessionStorage.setItem("pvShell", "custom");
    const custom = sessionStorage.getItem("pvShell") === "custom";
    const root = document.documentElement;
    const apiReady = () => window.pywebview && window.pywebview.api;
    if (custom) {
      root.classList.add("custom-frame");
      $("titlebar").hidden = false; $("edges").hidden = false; $("frameBorder").hidden = false;
      fetch("/api/version").then(r => r.json()).then(v => { $("tbVer").textContent = "v" + v.version; }).catch(() => {});
      let maxed = false;
      const setMax = (m) => { maxed = !!m; root.classList.toggle("is-maximized", maxed); $("tbMax").title = maxed ? "Restore" : "Maximize"; $("tbMax").setAttribute("aria-label", $("tbMax").title);
        $("tbMax").firstElementChild.innerHTML = maxed ? '<path d="M3 1.5h5.5V7M1.5 3H7v5.5H1.5z" stroke="currentColor" stroke-width="1.1" fill="none"/>' : '<rect x="1.5" y="1.5" width="7" height="7" rx="1" stroke="currentColor" stroke-width="1.2" fill="none"/>'; };
      const call = async (name, ...a) => { try { return apiReady() ? await window.pywebview.api[name](...a) : null; } catch (e) { return null; } };
      $("tbMin").onclick = () => call("minimize");
      $("tbClose").onclick = () => call("close");
      const toggleMax = async () => { const r = await call("toggle_maximize"); if (r !== null) setMax(r); };
      $("tbMax").onclick = toggleMax;
      $("tbDrag").addEventListener("dblclick", toggleMax);
      // resize handles: frameless windows have no native border, so drag the edges and tell the window the new size
      let drag = null, pending = null, inflight = false;
      const MINW = 820, MINH = 600;
      const push = async () => {
        if (inflight || !pending) return; inflight = true; const g = pending; pending = null;
        await call("set_geometry", g.x, g.y, g.w, g.h); inflight = false; if (pending) push();
      };
      document.querySelectorAll(".edge").forEach(el => {
        el.addEventListener("pointerdown", (e) => {
          if (maxed || e.button !== 0) return; e.preventDefault(); el.setPointerCapture(e.pointerId);
          drag = { edge: el.dataset.edge, sx: e.screenX, sy: e.screenY, x: window.screenX, y: window.screenY, w: window.outerWidth, h: window.outerHeight };
        });
        el.addEventListener("pointermove", (e) => {
          if (!drag) return; const d = drag, dx = e.screenX - d.sx, dy = e.screenY - d.sy;
          let x = d.x, y = d.y, w = d.w, h = d.h;
          if (d.edge.includes("e")) w = d.w + dx;
          if (d.edge.includes("s")) h = d.h + dy;
          if (d.edge.includes("w")) { w = d.w - dx; x = d.x + dx; if (w < MINW) { x = d.x + d.w - MINW; w = MINW; } }
          if (d.edge.includes("n")) { h = d.h - dy; y = d.y + dy; if (h < MINH) { y = d.y + d.h - MINH; h = MINH; } }
          pending = { x: Math.round(x), y: Math.round(y), w: Math.max(MINW, Math.round(w)), h: Math.max(MINH, Math.round(h)) }; push();
        });
        const end = (e) => { drag = null; try { el.releasePointerCapture(e.pointerId); } catch (x) {} };
        el.addEventListener("pointerup", end); el.addEventListener("pointercancel", end);
      });
      window.addEventListener("pywebviewready", async () => { const r = await call("is_maximized"); if (r !== null) setMax(r); });
    }
    // Settings: custom frame toggle
    fetch("/api/window").then(r => r.json()).then(w => {
      $("winFrameToggle").checked = !!w.custom_frame;
      $("winFrameToggle").disabled = !w.supported;
      const bits = [];
      if (!w.supported) bits.push("Only available in the Windows desktop app.");
      else if (w.mode === "browser") bits.push("You are using the app in a browser, so the browser's own window is shown.");
      if (w.fallback_reason) bits.push(w.fallback_reason);
      if (bits.length) $("winFrameNote").textContent = bits.join(" ");
    }).catch(() => {});
    $("winFrameToggle").onchange = async () => {
      try { await api("/api/window", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ custom_frame: $("winFrameToggle").checked }) });
        $("winFrameNote").textContent = "Saved. Close and start the app again to see the " + ($("winFrameToggle").checked ? "custom" : "standard Windows") + " frame."; }
      catch (e) { $("winFrameNote").textContent = e.message; $("winFrameToggle").checked = !$("winFrameToggle").checked; }
    };
  })();

  // ------------------------------------------------------------ 1.4.3: Settings menu (title bar / header)
  const smMenu = $("settingsMenu"), smScrim = $("settingsScrim");
  function smShow(sec) {
    document.querySelectorAll("#smNav button").forEach(b => b.classList.toggle("on", b.dataset.sec === sec));
    document.querySelectorAll(".sm-sec").forEach(x => { x.hidden = x.dataset.sec !== sec; });
    try { sessionStorage.setItem("pvSmSec", sec); } catch (e) {}
    if (sec === "uninstall") return;
  }
  function openSettings(sec) {
    smMenu.hidden = false; smScrim.hidden = false; $("tbSettings").setAttribute("aria-expanded", "true");
    smShow(sec || sessionStorage.getItem("pvSmSec") || "appearance");
    loadSyncSettings(); loadHotkey(); loadAbout();
  }
  function closeSettings() { smMenu.hidden = true; smScrim.hidden = true; $("tbSettings").setAttribute("aria-expanded", "false"); hkStopCapture(); }
  window.pvOpenSettings = openSettings;
  $("tbSettings").onclick = () => smMenu.hidden ? openSettings() : closeSettings();
  $("hdrSettings").onclick = () => openSettings();
  $("smClose").onclick = closeSettings; smScrim.onclick = closeSettings;
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !smMenu.hidden && !hkCapturing) closeSettings(); });
  document.querySelectorAll("#smNav button").forEach(b => b.onclick = () => smShow(b.dataset.sec));
  document.addEventListener("click", (e) => { const a = e.target.closest("[data-open-settings]"); if (a) { e.preventDefault(); openSettings(a.dataset.openSettings); } });
  async function loadAbout() {
    try { const u = await api("/api/uninstall"); $("aboutData").textContent = "Data folder: " + u.data_dir + " · Program folder: " + u.install_dir; } catch (e) {}
    try { const v = await api("/api/version"); $("aboutVer").textContent = "Phantom Voices " + v.version; $("smVer").textContent = "v" + v.version; } catch (e) {}
  }

  // ------------------------------------------------------------ 1.4.3: themes
  let themeList = [], themeCur = document.documentElement.dataset.theme || "phantom";
  function applyTheme(t) {
    themeCur = t || "phantom";
    if (themeCur === "phantom") delete document.documentElement.dataset.theme; else document.documentElement.dataset.theme = themeCur;
    try { localStorage.setItem("pvTheme", themeCur === "phantom" ? "" : themeCur); } catch (e) {}
    document.querySelectorAll(".theme-card").forEach(c => c.classList.toggle("on", c.dataset.theme === themeCur));
    const t0 = themeList.find(x => x.id === themeCur); if (t0) $("themeNote").textContent = "Current: " + t0.label;
  }
  function renderThemes() {
    const g = $("themeGrid"); g.innerHTML = "";
    themeList.forEach(t => {
      const b = document.createElement("button"); b.type = "button"; b.className = "theme-card"; b.dataset.theme = t.id;
      b.innerHTML = '<span class="sw"><i></i><i></i><i></i></span><span></span>';
      const sw = b.querySelectorAll(".sw i"); sw[0].style.background = t.caption; sw[1].style.background = t.accent; sw[2].style.background = t.dark ? "#ffffff22" : "#00000018";
      b.lastChild.textContent = t.label; b.onclick = () => setTheme({ theme: t.id }); g.appendChild(b);
    });
    applyTheme(themeCur);
  }
  async function setTheme(body) {
    try { const w = await api("/api/appearance", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }); applyTheme(w.theme); }
    catch (e) { $("themeNote").textContent = e.message; }
  }
  $("themeNext").onclick = () => setTheme({ action: "next" });
  $("themeRandom").onclick = () => setTheme({ action: "random" });
  fetch("/api/window").then(r => r.json()).then(w => { themeList = w.themes || []; renderThemes(); applyTheme(w.theme); }).catch(() => {});

  // ------------------------------------------------------------ 1.4.3: live effect on/off + hotkey
  let fxState = { enabled: true }, hkState = null, hkCapturing = false, hkLastToggles = null;
  function beep(on) {
    try { const c = new (window.AudioContext || window.webkitAudioContext)(); const o = c.createOscillator(), g = c.createGain();
      o.connect(g); g.connect(c.destination); g.gain.value = 0.06; o.frequency.setValueAtTime(on ? 660 : 990, c.currentTime); o.frequency.setValueAtTime(on ? 990 : 520, c.currentTime + 0.07);
      o.start(); o.stop(c.currentTime + 0.15); o.onended = () => c.close(); } catch (e) {}
  }
  function renderFx(fx) {
    if (fx) fxState = fx;
    const on = fxState.enabled !== false;
    const key = (hkState && hkState.binding) || "";
    ["fxSwitch", "smFxSwitch"].forEach(id => $(id).setAttribute("aria-checked", on ? "true" : "false"));
    $("fxLabel").textContent = on ? "Effect ON · converting your voice" : "Effect OFF · clean mic (bypass)";
    $("smFxLabel").textContent = on ? "ON · converting your voice" : "OFF · clean mic passed through";
    [["tbFx", "tbFxText", "tbFxKey"], ["hdrFx", "hdrFxText", "hdrFxKey"]].forEach(([b, t, k]) => {
      $(b).classList.toggle("fx-off", !on); $(t).textContent = on ? "FX ON" : "FX OFF"; $(k).textContent = key;
      $(b).title = (on ? "Live effect ON" : "Live effect OFF (bypass)") + (key ? " · hotkey " + key : "") + ". Click to switch.";
    });
    $("fxKey").textContent = key || "none";
    $("fxKeyNote").textContent = hkState ? (hkState.registered ? "(works in the background)" : hkState.global ? (hkState.error ? "(not active: " + hkState.error + ")" : "(off)") : "(while this window is focused)") : "";
  }
  async function fxToggle(fromKey) {
    try { const j = await api("/api/livefx", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ toggle: true }) });
      hkState = j; hkLastToggles = j.fx.toggles; renderFx(j.fx); renderHk(); if (j.beep) beep(j.fx.enabled); } catch (e) {}
  }
  ["fxSwitch", "smFxSwitch", "tbFx", "hdrFx"].forEach(id => $(id).onclick = () => fxToggle(false));
  function renderHk() {
    if (!hkState) return;
    if (!hkCapturing) $("hkField").textContent = hkState.binding || "Not set";
    $("hkEnabled").checked = !!hkState.enabled; $("hkBeep").checked = !!hkState.beep;
    const st = $("hkStatus");
    if (!hkState.binding) { st.textContent = "No hotkey. Click the field and press a combination."; st.className = "small muted"; }
    else if (hkState.rejected) { st.textContent = "Couldn't use " + hkState.rejected.binding + ": " + hkState.rejected.error + " Kept " + hkState.binding + "."; st.className = "small un-bad"; }
    else if (!hkState.global) { st.textContent = hkState.note; st.className = "small muted"; }
    else if (!hkState.enabled) { st.textContent = "Global hotkey is off."; st.className = "small muted"; }
    else if (hkState.registered) { st.textContent = "✓ " + hkState.binding + " works anywhere, even when the app is minimized."; st.className = "small un-ok"; }
    else { st.textContent = "Not active: " + (hkState.error || "unknown problem"); st.className = "small un-bad"; }
    renderFx(hkState.fx);
  }
  async function loadHotkey() { try { hkState = await api("/api/livefx"); if (hkLastToggles !== null && hkState.fx.toggles !== hkLastToggles && hkState.fx.source === "hotkey" && !hkState.global && hkState.beep) beep(hkState.fx.enabled); hkLastToggles = hkState.fx.toggles; renderHk(); } catch (e) {} }
  async function hkSave(body) {
    try { hkState = await api("/api/hotkey", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }); renderHk(); }
    catch (e) { $("hkStatus").textContent = e.message; $("hkStatus").className = "small un-bad"; }
  }
  const CODE_KEYS = { Space: "Space", Enter: "Enter", Tab: "Tab", Backspace: "Backspace", Insert: "Insert", Delete: "Delete", Home: "Home", End: "End", PageUp: "PageUp", PageDown: "PageDown",
    ArrowLeft: "Left", ArrowUp: "Up", ArrowRight: "Right", ArrowDown: "Down", Pause: "Pause", ScrollLock: "ScrollLock", PrintScreen: "PrintScreen", NumpadAdd: "NumAdd", NumpadSubtract: "NumSubtract",
    NumpadMultiply: "NumMultiply", NumpadDivide: "NumDivide", NumpadDecimal: "NumDecimal", Minus: "Minus", Equal: "Equal", Comma: "Comma", Period: "Period", Slash: "Slash", Semicolon: "Semicolon",
    Quote: "Quote", BracketLeft: "BracketLeft", BracketRight: "BracketRight", Backslash: "Backslash", Backquote: "Backquote" };
  function comboFromEvent(e) {
    let k = null; const c = e.code || "";
    if (/^Key[A-Z]$/.test(c)) k = c.slice(3); else if (/^Digit\d$/.test(c)) k = c.slice(5); else if (/^F\d{1,2}$/.test(c)) k = c;
    else if (/^Numpad\d$/.test(c)) k = "Num" + c.slice(6); else k = CODE_KEYS[c] || null;
    if (!k) return null;
    const mods = []; if (e.ctrlKey) mods.push("Ctrl"); if (e.altKey) mods.push("Alt"); if (e.shiftKey) mods.push("Shift"); if (e.metaKey) mods.push("Win");
    return mods.concat([k]).join("+");
  }
  window.pvComboFromEvent = comboFromEvent;
  function hkStopCapture() { hkCapturing = false; $("hkField").classList.remove("capturing"); renderHk(); }
  $("hkField").onclick = () => { hkCapturing = true; $("hkField").classList.add("capturing"); $("hkField").textContent = "Press keys… (Esc cancels)"; $("hkField").focus(); };
  $("hkField").addEventListener("blur", () => { if (hkCapturing) hkStopCapture(); });
  document.addEventListener("keydown", (e) => {
    if (hkCapturing) {
      e.preventDefault(); e.stopPropagation();
      if (e.key === "Escape") { hkStopCapture(); return; }
      if (["Control", "Alt", "Shift", "Meta", "OS"].includes(e.key)) { $("hkField").textContent = [e.ctrlKey && "Ctrl", e.altKey && "Alt", e.shiftKey && "Shift", e.metaKey && "Win"].filter(Boolean).join("+") + "+…"; return; }
      const combo = comboFromEvent(e); hkCapturing = false; $("hkField").classList.remove("capturing");
      if (!combo) { $("hkStatus").textContent = "That key can't be used. Try another."; return; }
      $("hkField").textContent = combo; hkSave({ binding: combo }); return;
    }
    // in-window fallback (always on; the global hotkey also covers the focused window on Windows, so skip then)
    if (hkState && hkState.binding && !(hkState.registered) && hkState.enabled) {
      const combo = comboFromEvent(e);
      if (combo && combo === hkState.binding) { e.preventDefault(); fxToggle(true); }
    }
  }, true);
  $("hkClear").onclick = () => hkSave({ clear: true });
  $("hkDefault").onclick = () => hkSave({ binding: "Ctrl+Alt+V" });
  $("hkEnabled").onchange = () => hkSave({ enabled: $("hkEnabled").checked });
  $("hkBeep").onchange = () => hkSave({ beep: $("hkBeep").checked });
  loadHotkey();
  setInterval(loadHotkey, 1500);   // the hotkey can flip the effect while the window is in the background

  // ------------------------------------------------------------ 1.4.3: Export voice (.pvoice)
  let bxVoice = null, bxFolderDefault = "";
  async function openBundle(v) {
    bxVoice = v; $("bxName").textContent = v.name; $("bxError").hidden = true; $("bxResult").textContent = "";
    $("bxDownload").hidden = true; $("bxReveal").hidden = true; $("bxGo").disabled = false; $("bxSync").disabled = false;
    const t = v.trained;
    $("bxModel").checked = !!t; $("bxModel").disabled = !t;
    $("bxModelNote").textContent = t ? "(about " + t.size_mb + " MB, " + t.steps + " steps)" : "(not trained yet)";
    let libn = 0; try { if (!libData) libData = await api("/api/library"); libn = libData.items.filter(it => it.voice === v.id && it.role !== "sample").length; } catch (e) {}
    $("bxLib").checked = libn > 0; $("bxLib").disabled = libn === 0; $("bxLibNote").textContent = libn ? "(" + libn + " stored recording" + (libn === 1 ? "" : "s") + ")" : "(none)";
    const ul = $("bxContents"); ul.innerHTML = "";
    ["Voice sample and the prepared reference", "Voice name and settings", t ? "Trained Seed-VC model" : null, libn ? "Library: " + libn + " recording(s), linked to this voice" : null].filter(Boolean).forEach(x => { const li = document.createElement("li"); li.textContent = x; ul.appendChild(li); });
    if (!bxFolderDefault) { try { bxFolderDefault = (await api("/api/export/folder")).folder; } catch (e) { bxFolderDefault = ""; } }
    if (!$("bxFolder").value) $("bxFolder").value = bxFolderDefault;
    let sync = null; try { sync = await api("/api/sync"); } catch (e) {}
    $("bxSync").disabled = !(sync && sync.folder); $("bxSync").title = sync && sync.folder ? "Save to " + sync.folder : "Choose a sync folder in Settings → Voices & sync first";
    $("bundleDlg").showModal();
  }
  async function bxRun(target) {
    $("bxError").hidden = true; $("bxGo").disabled = true; $("bxSync").disabled = true; $("bxResult").textContent = "Exporting…";
    try {
      const j = await api("/api/voices/" + bxVoice.id + "/bundle", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target, folder: $("bxFolder").value, include_model: $("bxModel").checked, include_library: $("bxLib").checked }) });
      $("bxResult").textContent = "✓ Saved " + j.name + " (" + fmtMB(j.bytes) + ", " + j.files + " files) to " + j.folder + (target === "sync" ? ". Your other computers will show it under Available to import." : ".");
      $("bxDownload").href = j.url; $("bxDownload").hidden = false; $("bxReveal").hidden = false; $("bxReveal").dataset.name = j.name;
      if (target === "sync") refreshSync();
    } catch (e) { $("bxResult").textContent = ""; $("bxError").textContent = e.message; $("bxError").hidden = false; }
    $("bxGo").disabled = false; $("bxSync").disabled = false;
  }
  $("bxGo").onclick = () => bxRun("folder");
  $("bxSync").onclick = () => bxRun("sync");
  $("bxClose").onclick = () => $("bundleDlg").close();
  $("bxChatterbox").onclick = () => { $("bundleDlg").close(); openExport(bxVoice); };
  $("bxReveal").onclick = async () => { try { await api("/api/bundles/" + encodeURIComponent($("bxReveal").dataset.name) + "/reveal", { method: "POST" }); } catch (e) { $("bxError").textContent = e.message; $("bxError").hidden = false; } };
  window.pvOpenBundle = openBundle;

  // ------------------------------------------------------------ 1.4.3: Import voice + name clashes
  let clashResolve = null;
  function askClash(res) {
    const c = res.clash, m = res.manifest || {};
    $("clashTitle").textContent = c.kind === "same_voice" ? "“" + c.name + "” is already on this computer" : "You already have a voice named “" + c.name + "”";
    $("clashText").textContent = (c.kind === "same_voice" ? "This file is the same voice" : "This file holds a different voice with that name") +
      (m.exported_from ? ", exported on " + m.exported_from : "") + (m.exported_at ? " (" + new Date(m.exported_at).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) + ")" : "") +
      ". Keep both (the imported one gets a new name) or replace the existing voice (a backup of it is saved in the data folder under import-backups).";
    $("clashDlg").showModal();
    return new Promise(r => { clashResolve = r; });
  }
  ["clashCancel", "clashRename", "clashReplace"].forEach(id => $(id).onclick = () => { $("clashDlg").close(); const r = clashResolve; clashResolve = null; if (r) r({ clashCancel: "cancel", clashRename: "rename", clashReplace: "overwrite" }[id]); });
  function importDone(j, msgEl) {
    const v = j.voice;
    msgEl.textContent = "✓ Imported “" + v.name + "”" + (j.trained ? " with its trained model" : "") + (j.library_items ? " and " + j.library_items + " Library recording(s)" : "") + (j.renamed ? " (renamed)" : "") + (j.replaced ? " (replaced the old copy)" : "") + ". It is now the active voice.";
    refreshCatalog(); loadLibrary(); refreshSync();
  }
  async function importFile(f) {
    const msg = $("importMsg"); msg.textContent = "Checking " + f.name + "…";
    const fd = new FormData(); fd.append("file", f); fd.append("on_clash", "ask");
    try {
      let j = await api("/api/bundles/import", { method: "POST", body: fd });
      if (j.status === "clash") {
        const ans = await askClash(j);
        j = await api("/api/bundles/import/" + j.token, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ on_clash: ans }) });
        if (j.status === "cancelled") { msg.textContent = "Import cancelled."; return; }
      }
      importDone(j, msg);
    } catch (e) { msg.textContent = "Couldn't import " + f.name + ": " + e.message; }
  }
  $("importBtn").onclick = () => $("importFile").click();
  $("smImport").onclick = () => { closeSettings(); $("importFile").click(); };
  $("importFile").onchange = () => { const f = $("importFile").files[0]; $("importFile").value = ""; if (f) importFile(f); };
  $("catalogCard").addEventListener("dragover", (e) => { if ([...(e.dataTransfer.items || [])].some(i => i.kind === "file")) e.preventDefault(); });
  $("catalogCard").addEventListener("drop", (e) => { const f = [...(e.dataTransfer.files || [])].find(x => x.name.toLowerCase().endsWith(".pvoice")); if (f) { e.preventDefault(); importFile(f); } });

  // ------------------------------------------------------------ 1.4.3: sync folder
  let syncCfg = null, syncTimer = 0;
  const SST = { new: "New", newer: "Newer than yours", same: "Up to date", older: "Yours is newer", invalid: "Can't be used" };
  function renderSync(scan) {
    const ul = $("syncList"); ul.innerHTML = ""; $("syncError").hidden = true;
    if (!scan || !scan.folder) { $("syncInfo").hidden = false; $("syncBadge").hidden = true; $("syncWhen").textContent = ""; return; }
    $("syncInfo").hidden = false; $("syncInfo").innerHTML = ""; $("syncInfo").textContent = "Watching " + scan.folder + ". Voices exported there from your other computers show up below.";
    if (scan.error) { $("syncError").textContent = scan.error; $("syncError").hidden = false; }
    const items = [...(scan.items || [])].sort((a, b) => ({ new: 0, newer: 1, invalid: 2, older: 3, same: 4 }[a.status] - { new: 0, newer: 1, invalid: 2, older: 3, same: 4 }[b.status]));
    if (!items.length) { const li = document.createElement("li"); li.className = "muted small"; li.textContent = "No .pvoice files in the sync folder yet."; ul.appendChild(li); }
    items.forEach(it => {
      const li = document.createElement("li");
      const nm = document.createElement("span"); nm.className = "sname"; nm.textContent = it.name || it.file;
      const st = document.createElement("span"); st.className = "sst " + it.status; st.textContent = SST[it.status] || it.status;
      const meta = document.createElement("span"); meta.className = "smeta";
      meta.textContent = it.status === "invalid" ? it.error : [it.trained ? "🎓 trained" : "not trained", it.library_items ? it.library_items + " Library clip(s)" : null, fmtMB(it.bytes),
        it.exported_from ? "from " + it.exported_from : null, it.exported_at ? new Date(it.exported_at).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : null].filter(Boolean).join(" · ");
      li.append(nm, st, meta);
      if (it.status === "new" || it.status === "newer") {
        const b = document.createElement("button"); b.type = "button"; b.className = "btn small primary"; b.textContent = it.status === "new" ? "Import" : "Update";
        b.onclick = async () => {
          b.disabled = true; b.textContent = "Importing…";
          try {
            let j = await api("/api/sync/import", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ file: it.file, on_clash: it.status === "newer" ? "overwrite" : "ask" }) });
            if (j.status === "clash") { const ans = await askClash(j); if (ans === "cancel") { b.disabled = false; b.textContent = "Import"; return; }
              j = await api("/api/sync/import", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ file: it.file, on_clash: ans }) }); }
            importDone(j, $("importMsg")); if (j.scan) renderSync(j.scan);
          } catch (e) { $("syncError").textContent = e.message; $("syncError").hidden = false; b.disabled = false; b.textContent = "Retry"; }
        };
        li.appendChild(b);
      }
      ul.appendChild(li);
    });
    const n = scan.available || 0; $("syncBadge").hidden = !n; $("syncBadge").textContent = n + " available to import";
    if (n && !$("syncPanel").dataset.autoOpened) { $("syncPanel").open = true; $("syncPanel").dataset.autoOpened = "1"; }
    $("syncWhen").textContent = "Checked " + new Date((scan.at || Date.now() / 1000) * 1000).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  }
  async function refreshSync() { try { renderSync(await api("/api/sync/scan")); } catch (e) {} }
  async function loadSyncSettings() {
    try { syncCfg = await api("/api/sync"); } catch (e) { return; }
    if (document.activeElement !== $("syncFolder")) $("syncFolder").value = syncCfg.folder || "";
    $("syncInclModel").checked = syncCfg.include_model; $("syncInclLib").checked = syncCfg.include_library; $("syncAuto").checked = syncCfg.auto_scan;
    $("syncExportAll").disabled = !syncCfg.folder;
    $("syncBrowse").hidden = !(window.pywebview && window.pywebview.api && window.pywebview.api.pick_folder);
    clearInterval(syncTimer);
    if (syncCfg.folder && syncCfg.auto_scan) syncTimer = setInterval(refreshSync, Math.max(1, syncCfg.scan_minutes || 5) * 60000);
  }
  async function syncSave(body, okMsg) {
    $("syncMsg").className = "small"; $("syncMsg").textContent = "Saving…";
    try { const j = await api("/api/sync", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      $("syncMsg").textContent = okMsg || (j.folder ? "✓ Sync folder set: " + j.folder : "Sync folder cleared."); $("syncMsg").className = "small un-ok"; if (j.scan) renderSync(j.scan); loadSyncSettings(); }
    catch (e) { $("syncMsg").textContent = e.message; $("syncMsg").className = "small un-bad"; }
  }
  $("syncSave").onclick = () => syncSave({ folder: $("syncFolder").value });
  $("syncClear").onclick = () => { $("syncFolder").value = ""; syncSave({ folder: "" }); };
  $("syncInclModel").onchange = () => syncSave({ include_model: $("syncInclModel").checked }, "Saved.");
  $("syncInclLib").onchange = () => syncSave({ include_library: $("syncInclLib").checked }, "Saved.");
  $("syncAuto").onchange = () => syncSave({ auto_scan: $("syncAuto").checked }, "Saved.");
  $("syncBrowse").onclick = async () => { try { const f = await window.pywebview.api.pick_folder(); if (f) { $("syncFolder").value = f; syncSave({ folder: f }); } } catch (e) {} };
  $("syncRefresh").onclick = refreshSync; $("syncRefresh2").onclick = () => { refreshSync(); $("syncMsg").textContent = "Checked."; };
  $("syncExportAll").onclick = async () => {
    $("syncMsg").className = "small"; $("syncMsg").textContent = "Exporting all voices…";
    try { const j = await api("/api/sync/export-all", { method: "POST" }); $("syncMsg").textContent = "✓ Exported " + j.exported.length + " voice(s)" + (j.errors.length ? ". Problems: " + j.errors.join("; ") : "."); $("syncMsg").className = j.errors.length ? "small un-bad" : "small un-ok"; renderSync(j.scan); }
    catch (e) { $("syncMsg").textContent = e.message; $("syncMsg").className = "small un-bad"; }
  };
  loadSyncSettings().then(refreshSync);

  // ------------------------------------------------------------ 1.4.3: Clean Uninstall
  let unInfo = null, unMode = null, unArchive = null;
  function unStep(n) { $("unStep1").hidden = n !== 1; $("unStepArchive").hidden = n !== 2; $("unStepConfirm").hidden = n !== 3; }
  $("unOpen").onclick = async () => {
    closeSettings(); unMode = null; unArchive = null; $("unConfirm").value = ""; $("unRun").disabled = true; $("unError").hidden = true; $("unArchiveResult").innerHTML = ""; $("unAlsoData").checked = false;
    document.querySelectorAll("input[name=unMode]").forEach(r => r.checked = false); $("unNext").disabled = true;
    try { unInfo = await api("/api/uninstall"); $("unFolder").value = unInfo.default_archive; } catch (e) {}
    unStep(1); $("unDlg").showModal();
  };
  document.querySelectorAll("input[name=unMode]").forEach(r => r.onchange = () => { unMode = r.value; $("unNext").disabled = false; });
  ["unCancel1", "unCancel2"].forEach(id => $(id).onclick = () => $("unDlg").close());
  $("unBack1").onclick = () => unStep(1);
  async function unShowConfirm() {
    $("unError").hidden = true;
    const body = { mode: unMode, archive_dir: unArchive ? unArchive.folder : null, remove_data: unMode === "remove_all" ? true : $("unAlsoData").checked };
    let p; try { p = await api("/api/uninstall/plan", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }); }
    catch (e) { $("unError").textContent = e.message; $("unError").hidden = false; unStep(3); return; }
    $("unSummary").textContent = unMode === "remove_all"
      ? "Remove everything: the program and ALL of its data (" + (unInfo ? unInfo.voices + " voice(s), " + unInfo.trained + " trained" : "your voices") + ") will be deleted. This can't be undone."
      : "Your " + unArchive.count + " archived voice file(s) are safe in " + unArchive.folder + ". The program will be uninstalled" + (p.remove_data ? " and its data folder deleted." : "; its data folder is kept.");
    const ul = $("unPlan"); ul.innerHTML = "";
    p.delete.forEach(d => { const li = document.createElement("li"); li.textContent = "delete  " + d; ul.appendChild(li); });
    p.keep.forEach(d => { const li = document.createElement("li"); li.textContent = "keep    " + d; ul.appendChild(li); });
    (p.notes || []).forEach(d => { const li = document.createElement("li"); li.textContent = d; ul.appendChild(li); });
    const li = document.createElement("li"); li.textContent = p.method === "uninstaller" ? "runs " + p.uninstaller : "runs a helper script after the app closes (folder install)"; ul.appendChild(li);
    $("unAlsoDataRow").hidden = unMode !== "archive";
    unStep(3);
  }
  $("unNext").onclick = () => { if (unMode === "archive") unStep(2); else unShowConfirm(); };
  $("unAlsoData").onchange = unShowConfirm;
  $("unArchiveGo").onclick = async () => {
    const box = $("unArchiveResult"); box.textContent = "Exporting and checking every voice…"; $("unArchiveGo").disabled = true;
    try {
      const j = await api("/api/uninstall/archive", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ folder: $("unFolder").value, include_untrained: $("unUntrained").checked }) });
      box.innerHTML = "";
      const h = document.createElement("p"); h.className = "small"; h.textContent = j.count ? "Saved to " + j.folder + ":" : "No trained voices to archive (tick the box to include untrained voices)."; box.appendChild(h);
      const ul = document.createElement("ul"); ul.className = "un-plan";
      j.items.forEach(it => { const li = document.createElement("li"); li.className = it.verified ? "un-ok" : "un-bad"; li.textContent = (it.verified ? "✓ verified  " : "✗ " + it.error + "  ") + (it.path || it.name) + (it.bytes ? "  (" + fmtMB(it.bytes) + ")" : ""); ul.appendChild(li); });
      box.appendChild(ul);
      if (j.ok && j.count) { unArchive = { ...j }; const b = document.createElement("button"); b.type = "button"; b.className = "btn primary"; b.textContent = "Continue to uninstall"; b.onclick = unShowConfirm; box.appendChild(b); }
      else if (!j.ok) { const p = document.createElement("p"); p.className = "note error"; p.textContent = "Not every voice could be archived and verified, so uninstalling is blocked. Fix the problem or pick another folder."; box.appendChild(p); }
    } catch (e) { box.textContent = e.message; }
    $("unArchiveGo").disabled = false;
  };
  $("unConfirm").oninput = () => { $("unRun").disabled = $("unConfirm").value.trim() !== "UNINSTALL"; };
  async function unGo(dry) {
    $("unError").hidden = true;
    const body = { mode: unMode, confirm: $("unConfirm").value.trim(), dry_run: dry, archive_token: unArchive ? unArchive.token : null,
                   archive_dir: unArchive ? unArchive.folder : null, remove_data: unMode === "remove_all" ? true : $("unAlsoData").checked };
    if (dry && body.confirm !== "UNINSTALL") body.confirm = "UNINSTALL";   // a preview never deletes anything
    try { const j = await api("/api/uninstall/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      if (j.dry_run) { $("unError").className = "note info"; $("unError").textContent = (j.note ? j.note + " " : "Preview only, nothing was deleted. ") + (j.launched ? "Would run " + j.launched.join(" ") + "." : "Would run the helper script.") + " Would delete: " + j.plan.delete.join(", "); $("unError").hidden = false; }
      else { $("unError").className = "note info"; $("unError").textContent = "Uninstalling… Phantom Voices will close now."; $("unError").hidden = false; }
    } catch (e) { $("unError").className = "note error"; $("unError").textContent = e.message; $("unError").hidden = false; }
  }
  $("unRun").onclick = () => unGo(false);
  $("unDry").onclick = () => unGo(true);

  // ------------------------------------------------------------ 1.4.3: page errors -> log, crash notice, Report a bug
  (function errorsToLog() {
    let n = 0;
    const send = (body) => { if (++n > 20) return; try { fetch("/api/log/client", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }); } catch (e) {} };
    window.addEventListener("error", (e) => send({ kind: "error", message: String(e.message || e.error || "error"), source: e.filename || "", line: e.lineno || 0, col: e.colno || 0, stack: e.error && e.error.stack ? String(e.error.stack) : null }));
    window.addEventListener("unhandledrejection", (e) => { const r = e.reason || {}; send({ kind: "unhandledrejection", message: String(r.message || r), stack: r.stack ? String(r.stack) : null }); });
  })();
  async function checkCrashes() {
    try { const j = await api("/api/report/crashes"); if (j.crashes && j.crashes.length) { $("crashText").textContent = "(" + j.crashes[j.crashes.length - 1].summary + ")"; $("crashBanner").hidden = false; } } catch (e) {}
  }
  $("crashDismiss").onclick = async () => { $("crashBanner").hidden = true; try { await api("/api/report/crashes/dismiss", { method: "POST" }); } catch (e) {} };
  $("crashReport").onclick = () => { openSettings("about"); $("rpDesc").value = $("rpDesc").value || "The app closed unexpectedly. "; $("rpDesc").focus(); };
  $("rpGo").onclick = async () => {
    const d = $("rpDesc").value.trim(); if (!d) { $("rpMsg").textContent = "Describe what happened first."; $("rpMsg").className = "small un-bad"; return; }
    $("rpGo").disabled = true; $("rpMsg").className = "small"; $("rpMsg").textContent = "Building the report…";
    try {
      const j = await api("/api/report", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ description: d, steps: $("rpSteps").value }) });
      $("rpMsg").className = "small un-ok"; $("rpMsg").innerHTML = "";
      $("rpMsg").append("✓ Report saved: " + j.zip + ". " + (j.opened ? "Your browser opened a prefilled GitHub issue; drag the zip into it to attach the full report. " : ""));
      const a = document.createElement("a"); a.href = j.url; a.target = "_blank"; a.rel = "noopener"; a.textContent = j.opened ? "Open the issue page again" : "Open the GitHub issue page"; $("rpMsg").appendChild(a);
      $("crashBanner").hidden = true;
    } catch (e) { $("rpMsg").className = "small un-bad"; $("rpMsg").textContent = e.message; }
    $("rpGo").disabled = false;
  };
  $("rpLogs").onclick = async () => { try { const j = await api("/api/logs/reveal", { method: "POST" }); $("rpMsg").className = "small"; $("rpMsg").textContent = "Logs: " + j.path; } catch (e) { $("rpMsg").textContent = e.message; } };
  checkCrashes();

  // keep the cards' training chips fresh while a job runs
  setInterval(() => { if (voices.some(v => v.training && ["preparing", "starting", "running"].includes(v.training.status))) refreshCatalog(); }, 5000);

  refreshCatalog();
  refreshQueue();
  loadLibrary();

  pollStatus();
})();
