# Phantom Voices

A local, private voice-cloning app. Give it a few seconds of a voice (record it, upload audio or video, or paste a
YouTube link), then:

* **Studio** – type text and hear it in the cloned voice (Coqui **XTTS-v2**, 17 languages).
* **Live voice changer** – speak into your microphone and hear yourself converted to the cloned voice
  (**FreeVC** voice conversion), with a headphone monitor and a virtual microphone for Discord.
* **Voice catalog** – every sample you add is saved as a named voice you can preview, rename, delete and switch between.

Everything runs on your computer. No cloud accounts, no paid APIs. (Internet is used for the one-time model
download, optional YouTube audio download, and optional GitHub update checks.)

> **Ethics:** only clone voices you have permission to use (your own, or with the owner's clear consent). Do not use
> cloned voices to deceive, impersonate or harass anyone. The XTTS-v2 model is released under the
> **Coqui Public Model License (CPML) – non-commercial use**; the launchers set `COQUI_TOS_AGREED=1`, which accepts that
> license non-interactively, so by running the app you agree to it (https://coqui.ai/cpml).

## Quick start (one command)

| OS | Command |
|----|---------|
| Windows | double-click `run.bat` — opens a **native desktop window** (no browser tab, no address bar) |
| macOS / Linux | `./run.sh` — same idea when pywebview is available; otherwise your browser |

Each launcher creates a virtual environment (`venv/`), installs `requirements.txt` (plus PyTorch: a small CPU build, or
CUDA if an NVIDIA GPU is found), starts the local server on **http://127.0.0.1:7860**, and opens **Phantom Voices**
in its own window. First start takes a few minutes for the install. Needs **Python 3.10 – 3.14** and **ffmpeg** (with
`ffprobe`) on your PATH:

* macOS `brew install ffmpeg` · Ubuntu/Debian `sudo apt install ffmpeg` · Windows `winget install Gyan.FFmpeg`

On Windows `run.bat` still auto-installs ffmpeg and Python 3.12 with winget if they are missing. It also installs the
**Edge WebView2** runtime with winget if needed (Windows 10/11 usually already have it) and installs **pywebview**
into the venv — including an *existing* venv from an earlier zip (`venv\Scripts\python -m pip install pywebview`).
If the desktop window cannot start, the app falls back to your default browser and tells you why.

Optional: `create-shortcut.bat` (or say yes when `run.bat` asks once) puts a **Phantom Voices** shortcut on your
Desktop that launches with no console window. To force the browser: `venv\Scripts\python launcher.py --browser`.

### First-run downloads
* **XTTS-v2 model ≈ 1.9 GB**, downloaded automatically on first start (the status pill shows progress). Cached afterwards.
* **FreeVC voice-conversion model ≈ 0.9 GB**, downloaded the first time you press *Start* in the Live tab.
* PyTorch CPU wheels ≈ 0.2–0.8 GB depending on the OS.

### Speed (CPU vs GPU)
* **CPU only (works everywhere):** typed text is generated at roughly real time to 2x slower than real time on a modern
  8-core CPU (measured here: about 3–6 s to speak a 2–5 second sentence). Slower CPUs take longer.
* **NVIDIA GPU (CUDA):** several times faster than real time; the launcher installs CUDA PyTorch automatically.
* **Live changer on CPU (measured here, 8 cores):** about 1.8 s to convert a 5-second phrase.
  Total delay after you stop speaking ≈ 0.45 s pause detection + conversion time ≈ **2–3 s**.

## Using it

### 1. Voice sample (three ways, tabs)
* **Audio** – click *Record* (live waveform meter) and speak, or drop/browse an audio file
  (wav, mp3, m4a, aac, ogg, opus, flac, webm, wma).
* **Video** – drop mp4, webm, mov or avi. *Audio is pulled out of the video first* with ffmpeg (mono, 22.05 kHz wav).
  A video without an audio track gives a clear error.
* **YouTube link** – paste a youtube.com / youtu.be link. Optional **Start** and **End** times (mm:ss or h:mm:ss;
  both optional, Start defaults to 0:00, End must be after Start) select the clip; it is still capped at 30 seconds.
  Only the audio of that clip is downloaded with `yt-dlp` ("Downloading audio…" then "Extracting audio…").
  Tip: pick a clip with one speaker and no music or sound effects, about 10 to 30 seconds.
  Clear errors for private, age-restricted, unavailable, live, failed/offline downloads, or a start time past the end
  of the video. **Only use this for content you are allowed to clone.**
  YouTube changes often, so update the downloader now and then: `venv/bin/pip install -U yt-dlp`
  (Windows: `venv\Scripts\pip install -U yt-dlp`).

Samples longer than **30 s are trimmed to the first 30 s** (the UI tells you). Anything under 2 s is rejected.

### 2. Voice catalog
Every sample is saved automatically as "Voice 1", "Voice 2", … in `data/voices/<id>/` (reference wav + `meta.json`
with name, source, duration, date). Click a card to make it the **active voice**; use *Preview* (plays the stored sample),
*Rename* (inline), *Delete* (asks to confirm). The active voice is used for **both** typed text and the live changer and is
shown as "Active voice" in both tabs. Voices persist across restarts. (Generated results are not added to the catalog –
it only holds cloned voices.)

REST: `GET/POST /api/voices`, `PATCH/DELETE /api/voices/{id}`, `POST /api/voices/{id}/select`,
`GET /api/voices/{id}/preview`. Ids are 12 hex characters only; names are sanitized.

### 3. Typed text
Pick the language, type up to 1000 characters, press *Generate*. Play it in the page or download the WAV.

### 4. Live voice changer (near-live)
Open the **Live voice changer** tab, press *Start live* and talk. It is **near-live, not instant**: audio is cut into
phrases at short pauses, each phrase is converted to the active voice and played back, so expect ~2–4 s delay with FreeVC on a CPU (Seed-VC on a GPU: depends on the card)
(mic level meter and a latency readout are shown). Mic access works on `http://127.0.0.1` / `localhost` or https only.

**Try a test clip.** Before going live, use *Record test* under the Live tab (up to 30 seconds). Then press
*Play back in selected voice* to hear that recording converted with the same voice engine as live mode. Change the
active voice and play again to compare, or *Play original* / *Save clip* the converted audio. The first conversion
may download the model if you have not used live mode yet.

#### Voice engine: Seed-VC (NVIDIA GPU) or FreeVC
The live changer and the test clip use one of two voice-conversion engines. The footer has a **Voice engine**
selector: *Auto* (default), *Seed-VC (NVIDIA GPU)* or *FreeVC*. The Live tab shows which engine is active and why.

* **Seed-VC** ([Plachtaa/seed-vc](https://github.com/Plachtaa/seed-vc), v1 speech model
  `seed-uvit-whisper-small-wavenet`, zero-shot, pitch conditioning off) is a much stronger model and is used
  automatically when an NVIDIA graphics card is found. It is installed **once, on first use** (or when you press
  *Install Seed-VC now*), in the background with a progress bar. About 4.5 GB download and about 8 GB of disk:
  * a separate Python environment in `data/engines/seed-vc-venv` (so it can never break the main app),
  * PyTorch 2.7.1 with CUDA 12.6 (CUDA 12.8 for RTX 50-series) from `download.pytorch.org`,
  * pinned libraries from PyPI (`requirements-seedvc.txt`),
  * the Seed-VC source at a pinned commit from GitHub (`data/engines/seed-vc`, checked against a checksum),
  * the model files at pinned revisions from Hugging Face (`data/engines/seed-vc-hf`, sha256-checked).
  The install log is `data/engines/seed-vc-install.log`; the engine's own log is `data/engines/seed-vc-worker.log`
  (*Show log* in the Live tab). Seed-VC runs in its own background process that stays loaded while the app is open.
  Live phrases use 12 diffusion steps by default (8 / 12 / 25 selectable) and up to 15 s of the reference; test clips use 30 steps and up to 25 s.
  Needs an NVIDIA driver 527.41+ (570+ for RTX 50-series), Python 3.10–3.13 and about 12 GB free disk.
* **FreeVC** (Coqui) is the lighter fallback. It is used when there is no NVIDIA GPU, while Seed-VC is installing,
  if the install fails, if Seed-VC stops working, or when you pick it. The app tells you in plain words when it
  falls back; nothing fails silently. *Retry install* / *Retry Seed-VC* tries again.

Seed-VC is licensed **GPL-3.0**. It is not bundled with this app; it is downloaded from the official repository on
your computer when you choose to use it.

**Reference clean-up (1.3.0).** For both engines the app prepares each voice's reference once (cached as
`ref_prepared.wav` + `ref_prepared.json` next to `ref.wav`, which is never changed). The cache is keyed on the
file *and* on an algorithm version, so a new release re-prepares references automatically. Preparation now:
* prefers **one clean, contiguous take** of 15-25 s (best speech-to-noise, no clipping, steady level) over stitched
  snippets, and only stitches when no single take is long enough (takes are separated by digital-silence joins
  or pauses over 2.5 s); pauses over 1 s inside a take are shortened to 0.6 s;
* otherwise stitches the best snippets with short natural gaps, trims silence and normalises loudness.
Each voice card shows a **quality chip** ("Clean single take 20 s" / "Stitched 25 s"), warnings and a hint:
too short (under 8 s), clipping, noisy, music or a steady tone behind the voice, very quiet, uneven volume.
The warnings are simple heuristics (energy gate, spectral peak check), not a guarantee either way.

**Pitch matching (1.3.0, Seed-VC only).** The app measures the median pitch (F0, a small numpy YIN detector, no
extra model) of the prepared reference and of your speech: live uses a running estimate over your voiced phrases
(smoothed, at most 1 semitone of change per phrase), a test clip uses the whole recording. The shift (-12..+12
semitones) is applied to your audio before conversion, by resampling (cleaner than a phase vocoder; Seed-VC then
restores the duration). Seed-VC's own `semi-tone-shift` only exists for its f0-conditioned singing model, so it
cannot be used with the speech model. In the Live tab: **Auto** (default), **Manual** slider or **Off**, with a
readout of your pitch, the voice's pitch and the applied shift.
*Honest note:* Seed-VC already pulls the output pitch toward the reference. In the box CPU experiments (5 pairs,
WavLM speaker-similarity) a source shift made **no measurable difference** (mean 0.906 without vs 0.893-0.901 with),
so **Auto applies half of the measured gap** and you can turn it off. If you prefer Off by default, change
`pitch_mode` in `VOICE_SETTINGS_DEFAULTS` in `seedvc_engine.py`. FreeVC is not pitch-shifted: the same experiment
gave no consistent gain there (mean 0.772 without, 0.786 half shift, 0.758 full; mixed per pair).

**Live quality (1.3.0).** *Fast / Balanced / Best* = 8 / 12 / 25 diffusion steps per live phrase (Balanced is the
old behaviour). The Live tab shows how long each phrase took to convert versus how long it lasted; if converting is
slower than speaking for several phrases in a row, it suggests the next faster preset (you decide). The test clip
keeps 30 steps by default, selectable (12 / 25 / 30). Settings are saved in `data/voice-settings.json`.

**Speed and device (1.4.0).** Seed-VC now runs under `torch.inference_mode()` with fp16 autocast on cards with
compute capability 7.0+ (Turing, Ampere, Ada, Blackwell; older cards use fp32). The BigVGAN vocoder also runs in fp16
and switches back to fp32 for good if it ever returns non-finite audio. The model loads once and runs a short warm-up
conversion. The voice reference is cached per voice. Without a pitch shift, your 16 kHz audio goes straight to
Whisper, with no 16 → 22.05 → 16 kHz round trip. The Live tab shows how long each stage took
(reference / features / diffusion / vocoder), and so does `data/engines/seed-vc-worker.log`. It warns when the GPU has
under 600 MB of memory free: Windows then moves graphics memory into system RAM, which is very slow. Close games or
other GPU apps if you see that warning.
**Voice reference** in the Live tab: *Full 15 s* (default, best likeness), *Medium 10 s* or *Short 6 s*. The reference
is most of what the model processes, so a shorter one converts a lot faster (about 2x for 15 s → 8 s on the CPU test),
with slightly less likeness.
**Settings → Device**: *Auto (best)* (default, the NVIDIA card with the most memory), any CUDA card (name, VRAM,
compute capability) or *CPU*. The choice is saved in `data/voice-settings.json`, passed to the engine and the training
job through `CUDA_VISIBLE_DEVICES`, and the engine restarts when it changes. If detection fails, the app falls back to
Auto or CPU and says so. **GPU tier** (from VRAM): *≤6 GB* Fast + Medium reference, train batch 1 × 4;
*8 GB* Balanced + Medium reference, batch 1 × 2 (for example an RTX 2070 Super); *12 GB+* Best + Full reference,
batch 2 × 1. *Apply* sets the Live presets; the tier can be overridden. Training uses fp16 with a GradScaler, and bf16
only on Ampere or newer.

**Train this voice (1.4.0, Seed-VC, NVIDIA GPU).** The **🎓 Train this voice** button on a voice card fine-tunes
Seed-VC on that character's audio, so it sounds more like them than zero-shot does. Training uses:
* the voice's `ref.wav`,
* plus any extra clean clips you add in the dialog (up to 10 min, uploaded as audio or video),
* cut into 3-10 s utterances at pauses. Clipped, noisy, music-backed or silent pieces are dropped.

The dialog shows how much usable audio there is: 1-10 min is accepted, and under 1 min trains but with a warning.
*Quick* (300 steps), *Standard* (600, default) or *Thorough* (1000).
* **Job**: it runs in the background in the Seed-VC environment, with a progress bar, step, ETA, loss, batch and
  precision. It uses fp16 with a GradScaler and gradient accumulation. When it runs out of GPU memory, it retries with
  half the batch.
* **During training**: the Seed-VC engine is unloaded and Live / test clips use FreeVC, because an 8 GB card cannot
  hold both.
* **Cancel and resume**: *Cancel* stops cleanly. A checkpoint is written every 100 steps, so after a cancel, crash or
  app restart the job shows as *interrupted* and **Resume** continues from the last checkpoint. *Discard* deletes that
  progress.
* **Result**: the trained model goes to `data/models/finetuned/<voice>/` (about 410 MB). Live and test clips use it
  automatically, and the voice card shows a **🎓 Trained** chip. **Use trained voice** switches back to the base
  model, and *Delete trained model* removes it.
* **Fallback**: if a trained model is missing or does not load, the base model is used and the app says so.
* **First training**: downloads about 234 MB of extra pinned, sha256-checked files from Hugging Face (the OpenVoice
  tone-colour converter and the Seed-VC speaker bank that upstream `train.py` uses).
* **Disk and data**: the resume checkpoint (about 1.2 GB) and the cut dataset are deleted once training finishes.
  Training data lives in `data/training/<voice>/`. Deleting a voice also deletes its training data and trained model.

**Export voice for Chatterbox (1.4.0).** **⬇ Export** on a voice card writes `PhantomVoices-<Voice>-<date>.zip` to your
Downloads folder or a folder you choose, then offers *Download* and *Show in folder*. The zip contains:
* `ref.wav`: the cleanest 10-20 s of the prepared reference, mono, 24 kHz, 16-bit, peak -1 dBFS, no clipping.
* `reference_prepared.wav`: the full prepared reference.
* `README.md`: how to use it with
  [Chatterbox](https://github.com/resemble-ai/chatterbox), with `ChatterboxTTS.generate(text, audio_prompt_path="ref.wav")`
  and voice conversion with `ChatterboxVC.generate(audio=..., target_voice_path="ref.wav")`, plus tips:
  * use 10 s or more;
  * `exaggeration` / `cfg_weight` default 0.5;
  * for dramatic speech, try exaggeration 0.7 with cfg_weight 0.3.
* `voice.json`: name, source and quality notes.
* Optionally, with *Include trained Seed-VC model* (off by default), `seedvc/`: the fine-tuned checkpoint and its
  config. It works **only in Seed-VC**, not in Chatterbox.

**Fixed (1.4.0):** game audio with a noise gate (digital silence between words, as in many game voice files) is no
longer reported as "Stitched". A file counts as gated when most of its pauses longer than 0.3 s contain digital
silence. Those gaps are then treated as pauses inside one take.

**Training queue, Library and window frame (1.4.2).**
* **Training queue.** In *Train this voice* there are now two buttons: **Start training now** and **Add to queue**.
  Queued voices train one at a time (training needs the whole GPU); the next one starts by itself when the one before
  it finishes, fails, is cancelled or is interrupted, so a failed job never blocks the queue. The **Training queue**
  panel (under *Your voices*) shows each job (voice, length, status: queued / running / done / failed / cancelled /
  interrupted, progress and time left for the running one) and lets you reorder (up / down), remove queued jobs, cancel
  the running job, queue a failed / cancelled job again and **Clear finished**. **Queue all voices that aren't
  trained** lists them for confirmation first. The queue is saved in `data/training/queue.json`: after a restart a job
  that was running shows as *interrupted* with **Resume** / **Start again**, and queued jobs start by themselves again
  when **Auto-run queue after restart** is on (default). **Pause queue while Live is open** (default on) makes the next
  job wait while a Live session is open; a job that is already running is never stopped. Each job keeps the length and
  the list of training audio from when it was queued; if the voice was deleted or its audio is missing when its turn
  comes, it is marked *failed* with the reason and the queue moves on. Live and test clips still use FreeVC while a job
  trains, and nothing is unloaded from memory during a job.
* **Library.** A longer file used as a voice sample (upload, recording, video or a YouTube range of more than 30 s)
  is no longer thrown away after the 30 s cut: the full original is stored as a mono 22.05 kHz WAV in
  `data/library/<voice-name>/` (up to 1 hour per file) with a record in `data/library/index.json` (original file name,
  kind, link, length, date, size, the window used as the sample, a note). The voice's sample record points at it and
  **training uses the stored original automatically** (15 minutes of audio per training run at most; identical audio
  added twice counts once). Clips added with **+ Add clips** are filed in the same Library, linked to the voice, each
  with a *Use in training* checkbox, and **Pick from Library...** adds stored audio from any voice. The **Library**
  panel (under *Your voices*) lists everything grouped by voice with length, date, source and size, a play / stop
  button, rename, a note, **Use this window as the sample** (re-cut the 30 s sample from a start time you choose; the
  old sample is kept as `ref.previous.wav`), move to another voice, export and delete, and shows the disk used. Deleting
  a voice asks whether to delete its Library files too (otherwise they stay and can be moved to another voice).
  Voices made before 1.4.2 keep working: their sample is shown as its own item and old extra clips are moved into the
  Library on first start. `data/` is never touched by updates.
* **Window frame.** The desktop window now has a themed title bar (icon, name, version, minimize / maximize / close,
  double-click to maximize), an accent border and resizable edges. Frameless windows are fragile, so **Settings >
  Custom window frame** (on by default, Windows desktop app only) switches back to the standard frame (applied the next
  time you start the app); the app also falls back by itself if the custom frame fails to start, and on Windows 11 it
  colours the standard frame (dark title bar, accent border) through DwmSetWindowAttribute. Cards, buttons, tabs,
  scrollbars and keyboard focus rings were polished too.

**Memory (1.4.1).** Before 1.4.1 the app loaded the text-to-speech model (XTTS-v2) at start-up and kept it, which
cost around 1 GB or more of RAM even when idle. Now the models load only when you use them and are freed again after
a quiet spell:
* **XTTS** (typing text) and **FreeVC** (the Live fallback) each run in their own helper process
  (`tts_worker.py`). The first *Generate* after start-up (or after the models were freed) takes the model-load time
  extra (about 10-25 s); later ones are as fast as before. When the helper ends, *all* of its memory (RAM, the CUDA
  context and VRAM) goes back to Windows.
* The **Seed-VC worker** (and its GPU memory) is stopped after the idle time too and restarts by itself on the next
  Live start or test clip (about 10-60 s on a GPU).
* Nothing is freed while **Live** is running, a voice is **training**, or a request is in progress.
* **Settings (Live tab, Memory):** **Free memory when idle** (on by default; 1, 2, 5, 10 or 30 minutes, default 5),
  the current RAM of the app and of each helper, GPU memory, and a **Free memory now** button. Turn the setting off to
  get the old behaviour (XTTS loaded at start-up and kept).
* The idle app (window + server, nothing loaded) is now roughly 80-150 MB; while a model is loaded the usage is the
  same as before. The Windows WebView2 window is a separate Edge process outside these numbers.

**Headphones warning:** if the monitor plays through speakers your mic picks it up and you get a loud feedback squeal.
Wear headphones, or switch the monitor off.

**Outputs.** The same converted audio is sent at the same time to
* the **Self-monitor (testing toggle)**: play the converted voice back to you so you can check how it sounds.
  On/off switch, volume slider, output-device dropdown (default = this browser's output; or any device the app can see).
  Wear headphones, or turn it off, to avoid feedback.
* a **virtual microphone** output device (dropdown; likely virtual devices are auto-detected, status shows
  "Virtual mic: CABLE Input - ready" or "not found, see setup").

In **Discord → Voice & Video → Input Device** choose the virtual device's microphone side.

#### Set up Discord audio (one click, in the app)
The Live tab has a **Set up Discord audio (one click)** button with a progress bar and step list, and a status line that
shows whether a virtual mic is already detected (`Virtual mic: … - ready` or `not found`).

* **Windows** – one click does everything (1.4.5): it checks whether VB-Audio Cable is already installed (then nothing is
  downloaded), otherwise downloads the official **VB-Audio Cable** pack from `download.vb-audio.com`, checks the zip and the
  installer's Authenticode signature (must be valid and signed by VB-Audio), extracts it and runs
  `VBCABLE_Setup_x64.exe` (or the 32-bit setup) elevated with VB-Audio's own silent switches `-i -h`. You approve **one
  Windows security (UAC) prompt**, because installing a driver cannot be done without it. (Some PCs also show Windows' own
  "Install this device software?" dialog; no installer can suppress that one. Choose Install.) The app then waits up to
  about 30 s for the CABLE devices, refreshes its audio device list, and selects `CABLE Input` as the virtual-mic output.
  If the device still does not appear it says plainly that **a restart is needed** and does not claim success.
  **Discord hears it automatically**: while Live runs, the app makes `CABLE Output` the Windows default microphone (both the
  Console and the Communications default) and puts your own microphone back when Live stops, when the app closes, or (if
  the app was killed) the next time it starts. Discord follows the Windows default as long as its Input Device is
  **Default**, which is Discord's own default. If your Discord is pinned to a specific microphone, choose **Default** (or
  `CABLE Output`) once in Discord → Settings → Voice & Video. Discord's own files are never touched. Turn this off in
  Settings → Live & hotkey → Discord microphone. No extra Python package is needed (Windows COM through `ctypes`).
  The app itself only ever records from a real microphone (pick it under Outputs → *Your microphone*; by default the
  first non-virtual input) and never plays its monitor into a virtual cable (*Auto* picks a USB headset or other real
  output first). Sound devices are remembered by name (full WASAPI name when there is one), never by a number, because
  Windows reorders its device list when the default changes; old numbered settings are migrated when the app starts.
  VB-Audio Cable is **donationware** — please support the author at https://vb-audio.com/Cable/.
* **macOS** – the button runs `brew install blackhole-2ch` if Homebrew is installed; otherwise it shows the official
  download link https://existential.audio/blackhole/. In Discord, set Input Device to **BlackHole 2ch**.
* **Linux** – no extra plugin is downloaded. The button just reports whether the PulseAudio / PipeWire virtual mic
  (`Voice_Clone_Mic`) is already set up. `./run.sh` can create it.

#### Virtual microphone setup (manual, if you prefer)
* **Windows** – install the free **VB-Audio Virtual Cable** (https://vb-audio.com/Cable/; separate driver, not bundled),
  restart the app. App: *Virtual mic output* = `CABLE Input`. Discord: Input Device = `CABLE Output (VB-Audio Virtual Cable)`.
* **macOS** – `brew install blackhole-2ch`, restart the app. App: `BlackHole 2ch`. Discord: Input Device = `BlackHole 2ch`.
* **Linux (PulseAudio / PipeWire)** – `./run.sh` offers to create it. Manually:
  `pactl load-module module-null-sink sink_name=voice_clone_mic sink_properties=device.description=Voice_Clone_Mic`
  then (optional, makes a normal-looking mic) `pactl load-module module-remap-source master=voice_clone_mic.monitor source_name=voice_clone_mic_src source_properties=device.description=Voice_Clone_Mic_Input`.
  App: `Voice_Clone_Mic`. Discord: Input Device = `Monitor of Voice_Clone_Mic` (or `Voice_Clone_Mic_Input`).

Output devices are driven by `python-sounddevice` (Windows/macOS; PortAudio is bundled in the wheel). On Linux without
PortAudio the app streams to PulseAudio/PipeWire with `pacat` instead. Env var `VCS_AUDIO_BACKEND=sounddevice|pulse|mock`
forces a backend.

## Tips for a good sample
* 6–30 seconds of **one** person speaking, natural pace and tone, full sentences.
* Quiet room, mic close, no music, echo, background chatter or other voices. Avoid clipping (too loud).
* Speak in the style you want to hear (calm → calm). Re-record if the first clone sounds off; results vary by voice.


## New in 1.4.8

### Models preload in the background
Loading the voice models onto the graphics card is the slow part of starting Live. From 1.4.8 the app starts that
work by itself, about two seconds after it opens, in a background thread, so the window and the rest of the app are
usable straight away:

* It loads what Live would use: Seed-VC (or FreeVC when Seed-VC is not set up) and prepares your **last-used voice**.
  It uses the same loaders as normal use, so the graphics memory used is the same (Seed-VC streaming is about 1.5 GB).
  The text-to-speech model still loads the first time you generate speech.
* The header pill shows **Loading models…** and then **Ready**. If you press Live, or convert a test clip, while the
  preload is still running, it waits for that same load: nothing is loaded twice.
* If it cannot preload (no NVIDIA card, less than about 1.8 GB of free graphics memory because a game is running,
  out of memory, Live or training already running), it logs the reason and carries on. The models then load on first
  use exactly as before. Startup never fails because of it.
* **Settings → Live & hotkey → Memory:** **Preload models at startup** (on by default; takes effect at the next start),
  **Load models now**, and **Unload models after idle** (Off by default, or 15 / 30 / 60 minutes). With an idle time
  set, unused models are freed after that long and load again on demand. This replaces the old "Free memory when
  idle" checkbox (which was on, at 5 minutes, by default). A choice saved by an older version is kept.

### Load safety: one heavy load at a time, never into a full PC
Loading models is the heaviest thing the app does: several GB pass through system RAM and the graphics card. Two loads
at once, or a load on a PC that is already short of RAM, makes Windows swap to the pagefile (very slow on a spinning
hard disk) and can freeze the whole PC. 1.4.8 puts every heavy load behind one gate (`loadguard.py`):

* **One at a time.** Text-to-speech (XTTS), FreeVC, Seed-VC and training's model load share one lock. Preload and your
  own actions queue behind it (the header pill says "Waiting for another model to finish loading…").
* **Memory check first.** Before a load the app checks free system RAM and free graphics memory against what that model
  needs plus headroom. If short, it first unloads another engine that is **idle** (never one in use: Live running, a
  conversion, text-to-speech mid-generation, training). If it is still short, it **refuses with a clear message**
  (shown in Live / Generate / the test clip) instead of loading anyway.
* **One big engine at a time on a small card.** On an 8 GB card the text-to-speech model and the voice engines are not
  kept loaded together: loading one unloads the other if it is idle. Training takes the whole GPU, so it unloads every
  idle engine first.
* **Preload is polite.** It skips (never waits) when free RAM is under about 4 GB or another model is loading.
* **Below-normal priority while loading**, so the desktop stays responsive; back to normal when the model is ready.
* **Hard disk tip.** On Windows the app asks once (PowerShell, Get-PhysicalDisk MediaType) whether it is installed on a
  spinning disk. If so, Settings shows a one-time tip suggesting an SSD (with a **Got it** button). It fails quietly.

## New in 1.4.7

### Mic sensitivity
A **Mic sensitivity** section (Settings → Live & hotkey, the Live panel, and next to **Try a test clip**) lets you
raise a quiet microphone and tell the app when you are talking:

* **Input gain** (0 to +24 dB) boosts your microphone *before* voice detection and conversion, with a soft limiter
  so it does not clip. This is separate from the virtual-mic **Mic boost** (the Discord feed, after conversion).
* **Voice detection** is a threshold slider: lower is more sensitive. The threshold is drawn as a line on the live
  input meter so you can see where your voice sits.
* **Auto-calibrate** listens to about 3 seconds of silence, then about 3 seconds of talking, and sets the gain and
  the threshold from your noise floor and speaking level.
* Optional toggles for the browser’s **echo cancellation**, **noise suppression** and **automatic gain control**.
  AGC is on by default (it helps a quiet mic). Noise suppression can duck or thin a quiet voice; turn it off if the
  app is missing you.

The default detection threshold is a little more sensitive than in 1.4.6. Settings apply immediately to streaming
mode, phrase mode and test-clip conversion, without restarting Live. Streaming also keeps a 200 ms pre-roll and a
300 ms hangover so word starts and endings are not cut off.

## New in 1.4.6

### Streaming live mode (default)
Live now converts your voice in short blocks **while you talk**, instead of waiting for each pause. It follows
Seed-VC's own real-time GUI: every block is converted with about 2.5 s of left context, a few diffusion steps and
the voice reference cached once per session, and blocks are joined with SOLA + a 40 ms crossfade, so there are
no clicks. Output goes through the same monitor / virtual-mic routing, with a small jitter buffer per device.

| Latency preset | Block | Steps | GPU time per block (RTX 2070 Super) | Real-time factor | Delay, end to end (approx.) |
|---|---|---|---|---|---|
| Low | 240 ms | 3 | ~200 ms | ~0.85 | ~0.65 s |
| Balanced (default) | 300 ms | 4 | ~235 ms | ~0.8 | ~0.75 s |
| Smooth | 500 ms | 8 | ~365 ms (measured) | ~0.73 | ~1.1 s |

Settings → Live: **Mode** (Streaming / Phrase) and **Latency** (Low / Balanced / Smooth). The Live panel shows
the estimated delay, the real-time factor and whether the GPU is keeping up. If it falls behind for a few seconds
Live steps down a preset by itself (and at Smooth suggests Phrase mode). Streaming needs Seed-VC on an NVIDIA GPU;
otherwise Live uses Phrase mode, as before. Streaming uses about 1.5 GB of VRAM.

Trade-offs: streaming sounds a little rougher than Phrase mode (fewer diffusion steps, less context), while the
voice match is about the same. Phrase mode is still there and unchanged.

### Virtual mic loudness (Discord)
Audio going to the virtual cable (never your monitor) is loudness-normalised to about −16 LUFS and limited to
−1 dBFS peaks, with a **Mic boost** slider; the cable is written at its native rate on every channel (the
16-channel CABLE In too). An optional, very quiet comfort-noise floor is off by default. Tip: in Discord turn off
Krisp, Echo Cancellation and Automatic Gain Control, and set input sensitivity by hand or use Push to Talk.

### Voice pictures
Each voice can have a picture (JPEG, PNG or WebP, up to 10 MB; stored as a 512 px square). It shows in the voice
list, the active-voice chip and the Library, and travels inside .pvoice exports (older files still import).

## New in 1.4.3

### Settings menu
All settings now live in one **Settings** menu: the **⚙ Settings ▾** button in the custom title bar, or the
**⚙ Settings** button at the top right of the page when the standard Windows frame (or a browser) is used. Sections:
**Appearance** (themes, custom window frame), **Live & hotkey** (effect on/off, global hotkey, beep),
**Performance** (voice engine, processing device, GPU preset, voice reference length, memory / free when idle),
**Training** (queue options), **Voices & sync** (sync folder, export all, import), **Updates** (check now,
auto-install) and **Help & About** (report a bug, open logs folder, Clean Uninstall). Live quality and pitch
matching stay in the Live panel so you can change them while talking.

### Export voice / Import voice (.pvoice)
**📦 Export voice** on a voice card writes one `<Name>-<id>.pvoice` file: the trained Seed-VC model (if any), the
voice sample and prepared reference, the voice's Library recordings with their records, and its name and settings.
It is a zip with a `manifest.json` (format version, app version, export time, computer name, and the size and
sha256 of every file). Paths inside are relative; nothing refers to the computer it was made on. The older
Chatterbox export is still there ("Chatterbox / other tools…" in the dialog).

**⬆ Import voice…** (under Your voices, or drop a `.pvoice` file on that card) checks the file before writing
anything: format version, every path (no absolute paths, no `..`, nothing outside `voice/ model/ library/
training/`), no unlisted files, sizes, size limits and every sha256. If you already have that voice (or one with the
same name) it asks: **Keep both** (the copy gets a new name) or **Replace existing** (the old one is first saved as a
`.pvoice` in `data/import-backups/`). The imported voice gets its Library items re-filed and becomes active; caches
keyed by file location rebuild on first use.

### Sync folder
In **Settings → Voices & sync** pick a folder that OneDrive, Dropbox, iCloud Drive or Syncthing already syncs.
**Export to sync folder** (in the Export dialog) and **Export all voices to sync folder** save there (written to a
temporary file and renamed, so sync tools never see half a file). The **☁ Sync folder** panel under Your voices lists
the files there: **New** and **Newer than yours** get a one-click **Import** / **Update**; up-to-date ones are
greyed. It is checked at start, every few minutes (only each file's small manifest is read) and with **Refresh**.
The sync folder is never used as the live data folder (a folder inside, or containing, the data folder is refused).

### Global hotkey: live effect on/off
**Ctrl+Alt+V** (change it in **Settings → Live & hotkey**: click the field and press the keys; **Clear** removes it)
switches the live effect between **ON** (your voice is converted) and **OFF / bypass** (your clean microphone goes
straight to your headphones and the virtual mic, so Discord hears your real voice). On Windows it works while the
app is minimized or in the background (RegisterHotKey, no admin rights). If another program already uses the
combination, the menu says so and keeps your previous one. A short beep (optional) confirms each switch. The state
and the binding show in the title bar (**FX ON · Ctrl+Alt+V**) and next to the Live button. Live must be running for
the bypass to carry your mic.

### Themes
Six built-in themes: **Phantom** (violet, the default), **Neon night**, **Amber terminal**, **Steel blue**,
**Forest** and **Daylight** (light). Pick one in **Settings → Appearance**, or use **Next theme** / **Randomize**.
The title bar, borders, buttons, cards, tabs and inputs follow the theme, and on Windows 11 so does the standard
window frame (DwmSetWindowAttribute). The choice is saved.

### Report a bug
Everything the app prints, plus errors from the page, goes to `data/logs/app.log` (1 MB, 5 old copies kept). A crash
writes `data/logs/crash-<time>.txt`, and at the next start the app offers to send a report. **Settings → Help &
About → Report a bug** builds `data/reports/report-<time>.zip` (your description, the last 500 log lines, the helper
programs' logs, crash files, app / Windows / Python / torch versions, GPU, driver and VRAM, and settings), with
**no voices, audio, Library or model files**, and with your user name, user folders and e-mail addresses blanked
out. Then your browser opens a prefilled GitHub issue (kept under ~7000 characters); drag the zip into it.
**Open logs folder** shows the logs.

## AMD GPUs
There is no AMD acceleration yet: AMD support (ROCm on supported cards) is planned for **1.5.0**. Until then, when an
AMD card is found and no NVIDIA card is available, the Live panel and **Settings → Performance** say:
"AMD GPU detected (<name>). AMD acceleration is coming in 1.5.0; running on CPU for now." The device list shows the
card as **not yet supported** instead of hiding it.

Planned for 1.5.0: Radeon **RX 7000** and **RX 9000** series, **Radeon Pro W7000** series and **Ryzen AI** integrated
graphics (Radeon 880M / 890M, 8060S and similar). Other AMD cards (for example RX 6000 and older) are not on AMD's
official ROCm list, so they will use a slower fallback (DirectML or CPU), and the app says so.

## Clean Uninstall
**Settings → Help & About → Clean Uninstall…** asks you to choose one of two paths, then to type **UNINSTALL**:

1. **Remove everything**: uninstalls the program and deletes all of its data (voices, trained models, Library,
   downloaded models, the Seed-VC environment, caches, update backups, settings).
2. **Archive my voices, then uninstall**: exports every trained voice (model, settings and sample; optionally the
   untrained ones too) as `.pvoice` files to a folder you pick, re-reads every file and checks its hashes, shows
   exactly where they were saved, and only then uninstalls the program. The data folder is kept unless you also tick
   "delete the app's data folder".

**Preview (dry run)** shows exactly what would be removed without touching anything. Nothing outside the program
folder and the data folder is ever deleted, and suspicious folders (drive roots, your home folder, Program Files...)
are refused.

How it runs: the app writes `uninstall_mode.json` into the program folder, e.g.
`{"version": 1, "mode": "remove_all", "remove_data": true, "data_dir": "C:\\Users\\...\\AppData\\Roaming\\VoiceCloneStudio", ...}`,
starts `unins000.exe` (Inno Setup) and closes. For the folder / zip version (no uninstaller) a small helper script in
the temp folder waits for the app to close, then deletes the program folder (and the data folder only for
"Remove everything"; with the folder version the data lives in `data\` inside the program folder and is kept for
path 2).

For `installer.iss` (maintainers): the uninstaller must read the marker and delete the data folder only when
`remove_data` is true, for example:

```
[Code]
function PVRemoveData(): Boolean;
var S: AnsiString;
begin
  Result := False;
  if LoadStringFromFile(ExpandConstant('{app}\uninstall_mode.json'), S) then
    Result := Pos('"remove_data": true', S) > 0;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then
    if PVRemoveData() then
      DelTree(ExpandConstant('{userappdata}\VoiceCloneStudio'), True, True, True);
  if CurUninstallStep = usPostUninstall then
    DeleteFile(ExpandConstant('{app}\uninstall_mode.json'));
end;
```

(`[UninstallDelete] Type: filesandordirs; Name: "{app}"` already removes the program folder, including the marker.
Read the marker at `usUninstall`, before the files are removed. Without a marker, a normal uninstall from Windows
Settings keeps the data folder, as before.)

## Updates
The app can check a public GitHub repository for patches at start (in the background; if you are offline it
just continues). The repo is **https://github.com/Smacker2/voice-clone-studio** (`update_config.json`; change
the owner/name there if you fork). A `manifest.json` at the repo root lists the version, release notes, and
the sha256 of each shippable file.

On a newer version you see **Update X available** with the notes, **Update now** and **Later**. **Auto-install
updates** (Settings → Updates; **on by default**) applies the patch and restarts without waiting for a click, then
shows what was installed. Apply downloads each changed file over HTTPS from `raw.githubusercontent.com` only
(other hosts and redirects are refused), verifies sha256, backs up replaced files to `updates-backup/<old-version>/`,
replaces them, and rolls back if anything fails. It never writes to `venv/`, `data/`, `models/`, `update_config.json`,
or your saved voices. Allowed file types: `.py .js .css .html .png .ico .txt .md .bat .sh .vbs .json .spec .iss`.
If `requirements.txt` changed, `pip install -r` runs inside the existing venv first. Use **Check for updates**
in Settings → Updates any time; the current version is shown there.

The packaged Windows installer / `PhantomVoices.exe` does not use this updater (it has no source tree to patch).

### Publishing a release (maintainers)
From this folder (the GitHub repo root is the project itself — do not commit `venv/`, `data/`, or `models/`):

```
python release.py --notes "What changed."
```

That bumps `version.txt` (patch by default; `--minor` / `--major` / `--set 1.2.0` / `--no-bump`) and writes
`manifest.json`. Commit and push to `main`. First time, create the empty GitHub repo (public, so the app needs
no token) and push this tree. `python release.py --owner NAME --repo REPO` updates `update_config.json`.

## Windows desktop build (installer / portable)
`app.spec`, `installer.iss`, `build.bat` and `.github/workflows/windows-build.yml` still match this desktop-window
design. On a Windows machine (or the GitHub Actions `windows-latest` runner) they produce a **real installed
application**: `PhantomVoices-Setup.exe` and a portable `PhantomVoices.exe`. That exe needs no Python — it is a
**PyInstaller onedir** app (`launcher.py` starts the server and shows the UI in an Edge-WebView2 window, not a browser
tab, falling back to the default browser only if the window cannot open), ffmpeg bundled, user data in
`%APPDATA%\VoiceCloneStudio` (same folder as earlier versions, so existing voices are kept), models downloaded on first run (not inside the installer). The virtual cable driver is
**not** bundled. This Linux build environment cannot compile or run-test the `.exe`.
* On Windows: double-click **`build.bat`** (needs Python 3.10–3.12; installs Inno Setup via `winget install JRSoftware.InnoSetup` if you want the installer) →
  `installer-out\PhantomVoices-Setup.exe` and `PhantomVoices-portable.zip`.
* No Windows machine: push the project to GitHub and run the **"Build Windows installer"** workflow (Actions tab); download the
  artifacts. (This build could not be run on the Linux machine the app was developed on, so it is untested.)

## Project layout
```
server.py        FastAPI backend: catalog, upload/ffmpeg, YouTube, XTTS, live WebSocket (Seed-VC / FreeVC), audio routing API
seedvc_engine.py Seed-VC: GPU check, one-time installer, warm worker client, engine choice (Auto / Seed-VC / FreeVC)
seedvc_worker.py Seed-VC inference process (runs in data/engines/seed-vc-venv)   requirements-seedvc.txt  its pins
refprep.py       reference preparation + quality report (best single take 15-25 s or stitched; loudness) for both engines
tts_worker.py    XTTS-v2 / FreeVC model process (loads on first use; ended after the idle time to free RAM and VRAM)
model_host.py    starts, talks to and stops those model processes (lazy start, idle checks, in-process mode for the exe)
memory_manager.py  preload / "Unload models after idle" settings, idle reaper, Live guard, RAM / GPU memory readouts
preload.py         1.4.8 background model preloading (one run at a time, never crashes startup)
loadguard.py       1.4.8 global model-load gate: one load at a time, RAM / VRAM checks, unload idle engines, low priority while loading
driveinfo.py       1.4.8 detects a spinning-disk install (one-time SSD tip)
pitch.py         median-F0 (YIN, numpy) + semitone shift / live smoothing for pitch matching
voice_trainer.py Train this voice: dataset prep, background job (state, resume, cancel), trained-model selection
train_queue.py   Training queue: one job at a time, auto-start, persistence in data/training/queue.json
library.py       Library of stored sources and clips (data/library/), linked to voices, migration of older data
windowframe.py   custom title bar support: settings, js_api, DWM colouring, safe fallback to the native frame
seedvc_train.py  Seed-VC fine-tune process (runs in data/engines/seed-vc-venv; fp16 + GradScaler, checkpoints)
portability.py   1.4.3 Export / Import voice (.pvoice: manifest, hashes, safe unpacking) and the sync-folder scan
hotkey.py        1.4.3 live effect on/off (bypass) and the global hotkey (Windows RegisterHotKey)
mic_sens.py      1.4.7 input gain, soft limiter, voice-detection threshold and auto-calibration
uninstall.py     1.4.3 Clean Uninstall: plan (with safety checks), uninstall_mode.json marker, archive + verify, helper script
amd_gpu.py       1.4.3 AMD GPU detection and "coming in 1.5.0" notice (no AMD backend yet)
bugreport.py     1.4.3 data/logs (rotating app.log, crash files), Report a bug zip and the prefilled GitHub issue link
exporter.py      Export voice for Chatterbox (zip: ref.wav, README, voice.json, optional Seed-VC model)
audio_out.py     monitor + virtual-mic output router (sounddevice / PulseAudio / mock backends)
discord_plugin.py  Live-tab button: one-click VB-Audio (Windows) / BlackHole / Linux detection
mic_default.py   while Live runs: virtual mic = system default microphone, then restore (Windows, macOS optional)
winaudio.py      Windows default audio device control through IPolicyConfig (ctypes)
static/micpick.js  which real microphone the app records from (never a virtual cable)
launcher.py      native desktop window (WebView2 / pywebview) + server; used by run.bat and the Windows exe
launch-hidden.vbs  no-console start used by the Desktop shortcut
create-shortcut.bat  puts “Phantom Voices” on your Desktop
static/          single-page UI (HTML/CSS/JS, no CDN, works offline) + AudioWorklet
run.sh run.bat   one-command launchers      requirements.txt
updater.py release.py version.txt update_config.json manifest.json
app.spec installer.iss build.bat windows/    Windows packaging kit
data/            created at runtime: voices/, outputs/, tmp/, engines/ (Seed-VC), training/, models/finetuned/, exports/, logs/, reports/, import-backups/ (not in the zip).
                 On the Windows exe, user data stays in %APPDATA%\VoiceCloneStudio
```

## Troubleshooting
* **"ffmpeg not found"** – install it (see above) and restart. Windows: open a *new* terminal after installing.
* **Mic blocked** – in the desktop window, allow the microphone if WebView2 prompts (localhost is auto-granted when possible). If you fell back to a browser, allow the microphone for http://127.0.0.1:7860 in the address bar.
* **App opened in a browser tab** – the desktop window could not start. On Windows, run `run.bat` again after it installs pywebview and WebView2, or run `venv\Scripts\python -m pip install pywebview` yourself.
* **YouTube download fails** – `pip install -U yt-dlp`, check your connection, or download the video yourself and use the Video tab.
* **Change dependencies** – delete the `venv` folder and run the launcher again.
* **Port busy** – set `PORT=7870` (`set PORT=7870` on Windows) before launching.
