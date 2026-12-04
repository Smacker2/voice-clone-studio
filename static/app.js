(() => {
  const $ = (id) => document.getElementById(id);
  const cfg = { audio_exts: [".wav",".mp3",".m4a",".aac",".ogg",".oga",".opus",".flac",".webm",".weba",".wma"],
                video_exts: [".mp4",".webm",".mov",".avi"], max_sample_seconds: 30, max_text_chars: 1000 };
  let sample = null;          // the ACTIVE voice from the catalog (or null)
  let modelReady = false, busy = false, generating = false;

  // ------------------------------------------------------------------ status
  function setPill(el, textEl, cls, text) { el.className = "pill " + cls; textEl.textContent = text; }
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
      if (generating && s.status === "loading") setPill($("modelPill"), $("modelPillText"), "loading", s.message || "Loading the model…");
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
    setTimeout(pollStatus, modelReady ? 8000 : 1500);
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
  async function startRec() {
    if (!navigator.mediaDevices || !window.MediaRecorder) {
      return sampleError("Recording is not supported in this browser. Use Chrome, Edge, Firefox or Safari, or upload a file.");
    }
    try { stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: true } }); }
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
  function renderActive() {
    document.querySelectorAll("[data-active-voice]").forEach(el => {
      el.textContent = "Active voice: " + (sample ? sample.name : "none");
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
  }
  function renderCatalog() {
    const box = $("voices"); box.innerHTML = "";
    $("voicesEmpty").hidden = voices.length > 0;
    [...voices].reverse().forEach(v => {
      const card = document.createElement("div");
      card.className = "vcard" + (sample && sample.id === v.id ? " active" : "");
      const nameRow = document.createElement("div"); nameRow.className = "vname";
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
      mk("⬇ Export", () => openExport(v));
      mk("✎ Rename", () => startRename(v, nameRow, nm));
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
  function confirmDelete(v) {
    const dlg = $("confirmDlg");
    $("confirmText").textContent = "“" + v.name + "” and its saved sample will be permanently deleted from this computer.";
    dlg.returnValue = ""; dlg.showModal();
    dlg.onclose = async () => {
      if (dlg.returnValue === "ok") {
        try { await api("/api/voices/" + v.id, { method: "DELETE" }); } catch (e) { alert(e.message); }
        refreshCatalog();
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
    mon.add(new Option("This browser's default output", "browser"));
    audioInfo.devices.forEach(d => {
      mon.add(new Option(d.name + (d.virtual ? "  (virtual)" : ""), d.id));
      vir.add(new Option(d.name + (d.virtual ? "  (virtual)" : ""), d.id));
    });
    if (!audioInfo.devices.length) vir.add(new Option(audioInfo.available ? "No output devices found" : "No audio backend (see setup)", ""));
    mon.value = c.monitor_device; vir.value = c.virtual_device || "";
    $("monEnabled").checked = c.monitor_enabled; $("monVol").value = Math.round(c.monitor_volume * 100); $("monVolVal").textContent = $("monVol").value + "%";
    $("monStatus").textContent = audioInfo.monitor_status;
    const vs = $("virtStatus"); vs.textContent = audioInfo.virtual_status; vs.className = "vstatus " + (audioInfo.virtual_ready ? "ok" : "bad");
    $("virtHint").textContent = audioInfo.virtual_ready ? audioInfo.virtual_hint : "Install a virtual cable (see “Virtual microphone setup” below), restart the app, then pick it here.";
  }
  async function saveAudio() {
    const body = { monitor_enabled: $("monEnabled").checked, monitor_device: $("monDevice").value,
                   monitor_volume: $("monVol").value / 100, virtual_device: $("virtDevice").value };
    $("monVolVal").textContent = $("monVol").value + "%";
    try { audioInfo = await api("/api/audio", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }); } catch (e) {}
    if (audioInfo) {
      $("monStatus").textContent = audioInfo.monitor_status;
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
    windows: ["Downloading official driver…", "Extracting…", "Waiting for the installer (UAC)…", "Checking for CABLE Input…"],
    macos:   ["Installing BlackHole…", "Checking for BlackHole 2ch…"],
    linux:   ["Checking for a virtual microphone…"],
  };
  let pluginInfo = null, pluginBusy = false;
  function pluginStepIndex(os, step) {
    if (os === "windows") {
      if (step === "downloading") return 0;
      if (step === "extracting") return 1;
      if (step === "launching" || step === "starting") return 2;
      if (step === "detecting") return 3;
      if (["done", "need_reboot", "error"].includes(step)) return 4;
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
      li.className = err && i === Math.min(idx, labels.length - 1) ? "active" : (i < idx ? "done" : i === idx ? "active" : "");
      li.innerHTML = '<span class="s"></span><span></span>';
      li.lastChild.textContent = i < idx ? txt.replace("…", "") + " ✓" : txt;
      ol.appendChild(li);
    });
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
    $("pluginBtn").textContent = p.install_label || "Install Discord audio plugin";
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
    if (job.message && !err) {
      $("pluginNote").textContent = job.message + (job.progress != null && job.step === "downloading" ? " (" + job.progress + "%)" : "");
    }
    if (job.step === "done" || job.step === "need_reboot" || job.step === "need_manual" || job.step === "missing") {
      pluginBusy = false;
      $("pluginBtn").disabled = false;
      if (job.detected) {
        $("pluginDetect").textContent = "Virtual mic: " + (job.selected || "detected") + " - ready";
        $("pluginDetect").className = "vstatus ok";
      } else if (job.reboot_likely) {
        $("pluginDetect").textContent = "Virtual mic: not confirmed yet — a reboot may be needed";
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

  // ------------------------------------------------------------ live voice changer
  let ws = null, liveCtx = null, liveStream = null, node = null, playCtx = null, browserGain = null, nextPlay = 0;
  let sendBuf = [], lat = [], phrases = 0, running = false, liveEngine = "";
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
    try { liveStream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: false } }); }
    catch (e) { return liveErr("Microphone access was blocked or no microphone was found. Allow mic access (works on localhost / https only)."); }
    running = true; $("liveBtnLabel").textContent = "■ Stop live"; $("liveBtn").classList.remove("primary");
    liveState("loading", "Connecting…"); lat = []; phrases = 0; $("phraseLog").innerHTML = "";
    $("phraseCount").textContent = "0"; $("latReadout").textContent = "Waiting for a phrase…"; $("suggestNote").hidden = true;
    ["latLast", "latAvg", "latConv"].forEach(i => $(i).textContent = "—");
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
      else if (m.type === "ready") { liveEngine = m.engine_label || ""; liveState("generating", "Live · listening" + (liveEngine ? " · " + liveEngine : "")); startMic(); refreshEngine(); }
      else if (m.type === "suggest") showSuggest(m);
      else if (m.type === "level") { $("liveLevel").style.width = Math.round(m.level * 100) + "%"; if (m.speaking) liveState("generating", "Live · hearing you"); else liveState("ready", "Live · listening"); }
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
      if (n >= liveCtx.sampleRate * 0.1 && ws && ws.readyState === 1) {          // ~100 ms packets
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
  function stopLive() {
    running = false; $("liveBtnLabel").textContent = "▶ Start live"; $("liveBtn").classList.add("primary");
    try { ws && ws.close(); } catch (e) {} ws = null;
    try { node && node.disconnect(); } catch (e) {} node = null;
    liveStream && liveStream.getTracks().forEach(t => t.stop()); liveStream = null;
    liveCtx && liveCtx.close().catch(() => {}); liveCtx = null; playCtx && playCtx.close().catch(() => {}); playCtx = null;
    $("liveLevel").style.width = "0"; liveState("neutral", "Stopped"); updateLiveBtn();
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
      testStream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: true } });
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
  let vset = { pitch_mode: "auto", pitch_manual: 0, live_quality: "balanced", test_quality: "max" };
  let suggestQ = null;
  function paintSettings() {
    document.querySelectorAll("#qualitySeg button").forEach(b => b.classList.toggle("on", b.dataset.q === vset.live_quality));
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
  function showSuggest(m) { suggestQ = m.quality; $("suggestText").textContent = m.message; $("suggestYes").textContent = "Switch to " + m.label; $("suggestNote").hidden = false; }
  $("suggestYes").onclick = () => { if (suggestQ) saveSettings({ live_quality: suggestQ }); $("suggestNote").hidden = true; };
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
      d.devices.forEach(x => { const o = document.createElement("option"); o.value = x.id; o.textContent = x.label; sel.appendChild(o); });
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
    $("memIdleToggle").checked = !!set.free_when_idle;
    const sel = $("memIdleMin");
    if (!sel.options.length) set.idle_choices.forEach(c => sel.add(new Option(c + (c === 1 ? " minute" : " minutes"), c)));
    sel.value = String(set.idle_minutes); sel.disabled = !set.free_when_idle;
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
  $("memIdleToggle").onchange = () => saveMemory({ free_when_idle: $("memIdleToggle").checked });
  $("memIdleMin").onchange = () => saveMemory({ idle_minutes: parseInt($("memIdleMin").value, 10) });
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
    if (["preparing", "starting", "running"].includes(j.status) || j.active) trTimer = setTimeout(refreshTrain, 2000);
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
    const clipS = (j.clips || []).reduce((a, c) => a + c.seconds, 0);
    head.textContent = "Training audio: this voice's sample (" + (trVoice.duration || 0).toFixed(0) + " s)" + (j.clips.length ? " + " + j.clips.length + " extra clip(s) (" + fmtDur(clipS) + ")" : "") + ".";
    box.appendChild(head);
    const total = (trVoice.duration || 0) + clipS;
    if (total < j.warn_total_s) {
      const w = document.createElement("div"); w.className = "note warn";
      w.textContent = "That's under 1 minute of audio. Training still works, but 1-10 minutes of clean speech of this character gives a much closer match. Add more clips if you have them.";
      box.appendChild(w);
    }
    if (j.clips.length) {
      const ul = document.createElement("ul");
      j.clips.forEach(c => {
        const li = document.createElement("li"); li.textContent = c.name + " · " + fmtDur(c.seconds);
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
    $("trStart").textContent = (j.resumable && ["cancelled", "interrupted", "error"].includes(j.status)) ? "Resume training" : (j.model ? "Train again" : "Start training");
    $("trStart").title = other ? "Another voice is training right now." : "";
    $("trCancel").hidden = !runningish;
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

  // keep the cards' training chips fresh while a job runs
  setInterval(() => { if (voices.some(v => v.training && ["preparing", "starting", "running"].includes(v.training.status))) refreshCatalog(); }, 5000);

  refreshCatalog();

  pollStatus();
})();
