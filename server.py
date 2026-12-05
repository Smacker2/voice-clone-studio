"""Phantom Voices - local voice cloning (Coqui XTTS-v2) + live voice changer (Seed-VC on NVIDIA GPUs, FreeVC fallback) with a web UI."""
import os
os.environ.setdefault("COQUI_TOS_AGREED", "1")  # accept the XTTS (CPML) license non-interactively

import asyncio
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import hmac
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import atexit
import audio_out
import discord_plugin
import mic_default
import pitch
import refprep
import exporter
import memory_manager as mm
import preload as preload_mod
import loadguard
import driveinfo
import model_host
import seedvc_engine
import live_stream
import mic_sens
import avatar as avatar_mod
import voice_trainer as trainer
import library as library_mod
import train_queue
import windowframe
import updater
import portability
import hotkey as hotkey_mod
import uninstall as uninstall_mod
import amd_gpu
import bugreport

FROZEN = bool(getattr(sys, "frozen", False))
APP_ROOT = Path(__file__).resolve().parent  # source tree (updates apply here, not in _MEIPASS)
BASE = Path(getattr(sys, "_MEIPASS", Path(__file__).parent)).resolve()      # bundled read-only resources
if os.environ.get("VCS_DATA"):
    DATA = Path(os.environ["VCS_DATA"])
elif FROZEN:  # installed Windows app: keep user data out of the install folder
    DATA = Path(os.environ.get("APPDATA") or Path.home()) / "VoiceCloneStudio"
else:
    DATA = Path(__file__).parent.resolve() / "data"
VOICES, OUTPUTS, TMP = DATA / "voices", DATA / "outputs", DATA / "tmp"
for d in (VOICES, OUTPUTS, TMP):
    d.mkdir(parents=True, exist_ok=True)
if FROZEN:  # model files live in the user's data folder, downloaded on first run
    os.environ.setdefault("HF_HOME", str(DATA / "models" / "hf"))
    os.environ.setdefault("TTS_HOME", str(DATA / "models" / "tts"))
# use a bundled ffmpeg (next to the exe) if there is one
for _cand in (BASE / "bin", Path(sys.executable).parent / "bin", Path(sys.executable).parent):
    if (_cand / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")).exists():
        os.environ["PATH"] = str(_cand) + os.pathsep + os.environ.get("PATH", "")
        break

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "7860"))
MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
VC_MODEL_NAME = "voice_conversion_models/multilingual/vctk/freevc24"
SAMPLE_RATE = 22050
MAX_SAMPLE_SECONDS = 30
LIB_MAX_SECONDS = 3600          # the longest stored source (1 hour of audio is about 160 MB as a 22.05 kHz mono WAV)
YT_RANGE_MAX_SECONDS = 15 * 60  # an explicit YouTube range longer than 30 s is stored in full, up to 15 minutes
MIN_SAMPLE_SECONDS = 2.0
MAX_UPLOAD_MB = 500
MAX_TEXT_CHARS = 1000
MAX_YT_VIDEO_SECONDS = 3 * 3600
YT_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be", "www.youtu.be"}

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".flac", ".webm", ".weba", ".wma"}
VIDEO_EXTS = {".mp4", ".webm", ".mov", ".avi"}
LANGUAGES = {
    "en": "English", "es": "Spanish", "fr": "French", "de": "German", "it": "Italian",
    "pt": "Portuguese", "pl": "Polish", "tr": "Turkish", "ru": "Russian", "nl": "Dutch",
    "cs": "Czech", "ar": "Arabic", "zh-cn": "Chinese", "ja": "Japanese", "hu": "Hungarian",
    "ko": "Korean", "hi": "Hindi",
}
FFMPEG_MISSING = (
    "ffmpeg was not found on this computer. Install it and restart: "
    "macOS `brew install ffmpeg`, Ubuntu/Debian `sudo apt install ffmpeg`, "
    "Windows `winget install Gyan.FFmpeg` (or https://ffmpeg.org/download.html), "
    "then make sure `ffmpeg` and `ffprobe` are on your PATH."
)


def ffmpeg_ok() -> bool:
    return bool(shutil.which("ffmpeg")) and bool(shutil.which("ffprobe"))


router = audio_out.Router(config_path=str(DATA / "audio_config.json"))
discord_plugin.set_router(router)
# 1.4.8: every heavy model load (XTTS, FreeVC, Seed-VC, training) goes through this one gate: one load at a time,
# free RAM / VRAM checked first (idle engines are unloaded to make room, otherwise the load is refused), and the model
# process runs at below-normal priority while it loads. It prevents the "PC locks up while two models load" case.
GATE = loadguard.LoadGate()
ENGINES = seedvc_engine.EngineManager(seedvc_engine.Paths(DATA, BASE if FROZEN else APP_ROOT), gate=GATE)
LIB = library_mod.Library(DATA)      # 1.4.2: every long source and training clip is filed here, linked to its voice
TRAINER = trainer.TrainingManager(DATA, ENGINES, VOICES, library=LIB, gate=GATE)
atexit.register(lambda: ENGINES.worker.stop())
if FROZEN:  # the packaged .exe has no Python to build the Seed-VC environment with
    ENGINES.installer.state.update(status="unsupported", error="Seed-VC needs the folder version of the app (run.bat).",
                                   message="Seed-VC needs the folder version of the app (run.bat).")

# ------------------------------------------------------------------ model state
# 1.4.1: XTTS-v2 and FreeVC each run in their own short-lived child process (tts_worker.py). They are started on
# first use and ended again after the idle time (Settings: "Free memory when idle"), which returns all of their RAM
# and VRAM. The packaged .exe has no separate Python, so there they stay in-process and are freed with gc.
MEMSET = mm.MemorySettings(DATA / "memory-settings.json")
ACTIVITY = mm.Activity()
QUEUE = train_queue.TrainingQueue(DATA, TRAINER, live_active=lambda: ACTIVITY.live_active())
atexit.register(QUEUE.stop)
XTTS = model_host.ModelProc("xtts", script=APP_ROOT / "tts_worker.py", log_path=DATA / "tts-worker.log", inproc=FROZEN, gate=GATE)
VC = model_host.ModelProc("vc", script=APP_ROOT / "tts_worker.py", log_path=DATA / "tts-worker.log", inproc=FROZEN, gate=GATE)
atexit.register(XTTS.stop)
atexit.register(VC.stop)
# 1.4.3: the live effect switch (ON = converted voice, OFF = clean mic passed through) and its global hotkey
LIVEFX = hotkey_mod.LiveFx(beeper=hotkey_mod.default_beeper)
HOTKEY = hotkey_mod.HotkeyManager(DATA, LIVEFX)
atexit.register(HOTKEY.stop)
SYNC = portability.SyncScanner()
# 1.4.5: while Live runs, the virtual cable's output is the system default microphone (so Discord, which follows the
# default, hears the converted voice); the user's own default is remembered in data/ and put back afterwards
MIC = mic_default.DefaultMic(DATA)
discord_plugin.set_default_mic(MIC)
discord_plugin.set_live_probe(lambda: ACTIVITY.live_active())
atexit.register(lambda: MIC.restore("app quit"))
def _mic_restore_if_idle():
    if not ACTIVITY.live_active():          # a new Live session may have started meanwhile
        MIC.restore("Live stopped")


if not os.environ.get("VCS_SKIP_MIC"):
    threading.Thread(target=MIC.recover_on_start, daemon=True, name="mic-recover").start()  # app was killed last time?

# 1.4.7: real-mic input gain + voice-detection threshold, applied before VAD / conversion (live and test clips)
MICIN = mic_sens.MicSettings()

_LAZY_XTTS_MSG = "Loads the first time you generate speech (frees its memory again when idle)"
_LAZY_VC_MSG = "Not loaded yet (loads the first time you use Live)"
# 1.4.8: the text-to-speech model always loads on first use; at startup only the Live models are preloaded (PRELOAD)
state = {"status": "idle", "message": _LAZY_XTTS_MSG, "device": None, "error": None, "generating": False}
vc_state = {"status": "idle", "message": _LAZY_VC_MSG, "error": None}
_vc_lock = threading.Lock()
_xtts_lock = threading.Lock()
_gen_lock = threading.Lock()


def _on_model_freed(role: str) -> None:
    if role == "xtts" and state["status"] == "ready":
        state.update(status="idle", message="Memory freed (loads again when you next generate speech)")
    elif role == "vc" and vc_state["status"] == "ready":
        vc_state.update(status="idle", message="Memory freed (loads again when you next use Live)")


XTTS.on_stop = _on_model_freed
VC.on_stop = _on_model_freed


def _err_text(e: BaseException) -> str:
    return str(e) if isinstance(e, (model_host.ModelError, loadguard.LoadRefused)) else f"{type(e).__name__}: {e}"


def load_model():
    """Load XTTS-v2 now (first use, or first use after an idle unload). Concurrent callers wait on the same load."""
    with _xtts_lock:
        if XTTS.loaded and state["status"] == "ready":
            return
        try:
            state.update(status="loading", message="Importing libraries...", error=None)
            hf = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "hub"
            first = not any(hf.glob("models--coqui--XTTS-v2*")) and not any(hf.glob("models--tts-hub--XTTS-v2*"))
            state["message"] = ("Downloading XTTS-v2 model (~1.9 GB, first run only)..." if first else "Loading XTTS-v2 model...")
            res = XTTS.request("load")
            state["device"] = res.get("device") or state["device"]
            state.update(status="ready", message="Model ready", error=None)
        except loadguard.LoadRefused as e:        # not enough free memory: nothing was loaded, nothing is broken
            state.update(status="idle", message=_LAZY_XTTS_MSG, error=None)
            raise
        except Exception as e:  # noqa: BLE001
            state.update(status="error", message="Model failed to load", error=_err_text(e))
            raise


def ensure_vc():
    """Load the FreeVC voice-conversion model on first use (~0.9 GB download the first time)."""
    with _vc_lock:
        if VC.loaded and vc_state["status"] == "ready":
            return VC
        try:
            vc_state.update(status="loading", message="Loading voice-conversion model (first time downloads ~0.9 GB)...", error=None)
            VC.request("load")
            vc_state.update(status="ready", message="Voice changer ready", error=None)
        except loadguard.LoadRefused:
            vc_state.update(status="idle", message=_LAZY_VC_MSG, error=None)
            raise
        except Exception as e:  # noqa: BLE001
            vc_state.update(status="error", message="Voice-conversion model failed to load", error=_err_text(e))
            raise
        return VC


# ------------------------------------------------------------------ voice catalog
ID_RE = re.compile(r"^[0-9a-f]{12}$")
_cat_lock = threading.RLock()


def valid_id(vid: str) -> str:
    if not isinstance(vid, str) or not ID_RE.match(vid):
        raise HTTPException(400, "Invalid voice id.")
    return vid


def clean_name(name: str) -> str:
    name = re.sub(r"[\x00-\x1f\x7f<>]", "", name or "")
    name = re.sub(r"\s+", " ", name).strip()[:60]
    if not name:
        raise HTTPException(400, "Voice name cannot be empty.")
    return name


def _vdir(vid: str) -> Path:
    return VOICES / valid_id(vid)


def _read_meta(vid: str):
    try:
        return json.loads((VOICES / vid / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def list_voices():
    with _cat_lock:
        out = []
        for p in VOICES.iterdir():
            if p.is_dir() and ID_RE.match(p.name) and (p / "ref.wav").exists():
                m = _read_meta(p.name)
                if m:
                    out.append(m)
        out.sort(key=lambda m: m.get("created", ""))
        return out


def get_active():
    try:
        vid = json.loads((VOICES / "active.json").read_text())["id"]
        if ID_RE.match(vid) and (VOICES / vid / "ref.wav").exists():
            return vid
    except (OSError, ValueError, KeyError):
        pass
    return None


def set_active(vid):
    with _cat_lock:
        _write_json(VOICES / "active.json", {"id": vid})


def _public(m):
    pub = {**m, "url": f"/api/voices/{m['id']}/preview"}
    av = m.get("avatar") if isinstance(m.get("avatar"), dict) else None
    pub["avatar_url"] = (f"/api/voices/{m['id']}/avatar?v={av.get('updated', 0)}"
                         if av and (VOICES / m["id"] / str(av.get("file", ""))).is_file() else None)
    return pub


def create_voice(wav: Path, source: str, duration: float, source_duration: float, trimmed: bool,
                 name=None, detail=None, full: Path | None = None, lib_extra: dict | None = None) -> dict:
    with _cat_lock:
        existing = list_voices()
        if name:
            name = clean_name(name)
        else:
            nums = [int(m.group(1)) for v in existing if (m := re.fullmatch(r"Voice (\d+)", v["name"]))]
            name = f"Voice {max(nums, default=0) + 1}"
        vid = uuid.uuid4().hex[:12]
        d = VOICES / vid
        d.mkdir(parents=True)
        shutil.move(str(wav), str(d / "ref.wav"))
        meta = {"id": vid, "name": name, "created": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
                "source": source, "source_detail": detail, "duration": round(duration, 2),
                "source_duration": round(source_duration, 2), "trimmed": trimmed}
        _write_json(d / "meta.json", meta)
        set_active(vid)
        # 1.4.2: a longer file that the 30 s cap trimmed is kept in full in the Library and linked to this voice
        try:
            if full is not None and Path(full).exists():
                x = lib_extra or {}
                it, _ = LIB.add_file(Path(full), voice=vid, voice_name=name, role="source", kind=x.get("kind") or source,
                                     original=x.get("original") or "", url=x.get("url"), name=x.get("name"),
                                     window={"start": 0.0, "end": round(duration, 2)}, train=True, dedupe=False,
                                     extra={"offset": x.get("offset")} if x.get("offset") is not None else None)
                meta["source_item"] = it["id"]
                meta["source_window"] = {"start": 0.0, "end": round(duration, 2)}
                _write_json(d / "meta.json", meta)
            else:
                LIB.add_external_sample(vid, name, d / "ref.wav", meta)
        except Exception as e:  # noqa: BLE001
            print("Library: could not file the sample:", e)
        return meta


def voice_ref(vid: str) -> Path:
    p = _vdir(vid) / "ref.wav"
    if not p.exists():
        raise HTTPException(404, "Voice not found (it may have been deleted).")
    return p


# ------------------------------------------------------------------ audio helpers
def probe(path: Path) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type:format=duration",
                        "-of", "json", str(path)], capture_output=True, text=True)
    if r.returncode != 0:
        raise ValueError("This file could not be read as audio/video. It may be corrupt or an unsupported format.")
    info = json.loads(r.stdout or "{}")
    kinds = [s.get("codec_type") for s in info.get("streams", [])]
    try:
        dur = float(info.get("format", {}).get("duration") or 0)
    except ValueError:
        dur = 0.0
    return {"has_audio": "audio" in kinds, "has_video": "video" in kinds, "duration": dur}


def wav_duration(path: Path) -> float:
    import soundfile as sf
    return float(sf.info(str(path)).duration)


def cleanup_old(folder: Path, max_age=3600):
    now = time.time()
    for f in folder.glob("*"):
        try:
            if f.is_file() and now - f.stat().st_mtime > max_age:
                f.unlink()
        except OSError:
            pass


app = FastAPI(title="Phantom Voices")


@app.middleware("http")
async def _no_stale_ui(request, call_next):
    # 1.4.4: the desktop window keeps a disk cache; without this an update can leave old app.js/style.css in use
    resp = await call_next(request)
    p = request.url.path
    if not p.startswith("/api/") and (p == "/" or p.endswith((".html", ".js", ".css"))):
        resp.headers["Cache-Control"] = "no-cache, must-revalidate"
    return resp

update_state = {
    "checking": False, "busy": False, "available": None, "error": None,
    "message": None, "dismissed": False,
}
_uvicorn_server = None
_shutdown_token = None


def _version_root() -> Path:
    return BASE if FROZEN else APP_ROOT



@app.get("/api/status")
def status():
    st = dict(state)
    if st["status"] == "ready" and not XTTS.loaded:   # the process went away (idle unload or crash)
        st.update(status="idle", message=_LAZY_XTTS_MSG)
    return {
        **st, "vc": vc_state,
        "ffmpeg": ffmpeg_ok(), "ffmpeg_message": None if ffmpeg_ok() else FFMPEG_MISSING,
        "languages": LANGUAGES, "audio_exts": sorted(AUDIO_EXTS), "video_exts": sorted(VIDEO_EXTS),
        "max_sample_seconds": MAX_SAMPLE_SECONDS, "youtube": yt_available(),
        "max_text_chars": MAX_TEXT_CHARS, "active_voice": get_active(), "frozen": FROZEN,
        "version": updater.read_version(_version_root()), "app_name": "Phantom Voices",
        "engine": _engine_summary(), "preload": _preload_public(),
        "load": {"loading": GATE.loading(), "waiting": GATE.waiting()},
        "fx": LIVEFX.public(), "hotkey": {"binding": HOTKEY.settings()["binding"], "registered": HOTKEY.state["registered"]},
    }


def _engine_summary() -> dict:
    try:
        inst = ENGINES.installer.state
        r = ENGINES.resolve(start_install=False)
        return {"preference": ENGINES.preference(), "active": r["engine"], "install_status": inst.get("status"),
                "worker_status": ENGINES.worker.status}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


# ------------------------------------------------------------------ sample -> voice
@app.post("/api/sample")
@app.post("/api/voices")
async def upload_sample(file: UploadFile = File(...), kind: str = Form("audio"), name: str = Form("")):
    """Accept an audio file/recording or a video file; normalize to mono 22.05 kHz wav and SAVE it as a catalog voice."""
    if kind not in ("audio", "video"):
        raise HTTPException(400, "kind must be 'audio' or 'video'.")
    if not ffmpeg_ok():
        raise HTTPException(500, FFMPEG_MISSING)
    ext = Path(file.filename or "").suffix.lower()
    allowed = VIDEO_EXTS if kind == "video" else AUDIO_EXTS
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported {kind} file type '{ext or '(none)'}'. Allowed: {', '.join(sorted(allowed))}.")
    cleanup_old(TMP)
    sid = uuid.uuid4().hex[:12]
    src = TMP / f"{sid}_src{ext}"
    size = 0
    with src.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_MB * 1024 * 1024:
                out.close(); src.unlink(missing_ok=True)
                raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB.")
            out.write(chunk)
    try:
        return await run_in_threadpool(_make_sample, sid, src, kind, 0, name or None, file.filename)
    finally:
        src.unlink(missing_ok=True)


def _convert_full(src: Path, sid: str) -> Path | None:
    """The whole file as mono 22.05 kHz WAV (up to LIB_MAX_SECONDS) for the Library. None if it can't be made."""
    dest = TMP / f"{sid}_full.wav"
    try:
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-map", "0:a:0", "-t", str(LIB_MAX_SECONDS),
                            "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(dest)], capture_output=True, text=True)
    except OSError:
        return None
    if r.returncode != 0 or not dest.exists():
        dest.unlink(missing_ok=True)
        return None
    return dest


def _make_sample(sid: str, src: Path, kind: str, source_duration: float = 0, name=None, detail=None, lib_extra=None) -> dict:
    try:
        info = probe(src)
        if source_duration:
            info["duration"] = source_duration
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not info["has_audio"]:
        if kind == "video" or info["has_video"]:
            raise HTTPException(400, "This video has no audio track, so there is no voice to clone. Choose a video with speech in it.")
        raise HTTPException(400, "No audio was found in this file.")
    dest = TMP / f"{sid}.wav"
    # cap at 30 s; for a chosen YouTube clip shorter than that, also stop at the clip length
    limit = MAX_SAMPLE_SECONDS
    if kind == "youtube" and source_duration and source_duration < MAX_SAMPLE_SECONDS:
        limit = source_duration + 0.25
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-map", "0:a:0", "-t", str(limit),
                        "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(dest)], capture_output=True, text=True)
    if r.returncode != 0 or not dest.exists():
        raise HTTPException(400, "Audio extraction failed: " + (r.stderr.strip().splitlines() or ["unknown ffmpeg error"])[-1])
    dur = wav_duration(dest)
    if dur < MIN_SAMPLE_SECONDS:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, f"The sample is only {dur:.1f} s long. Please provide at least {MIN_SAMPLE_SECONDS:.0f} s (6-30 s of clear speech works best).")
    trimmed = info["duration"] > MAX_SAMPLE_SECONDS + 0.5
    full = _convert_full(src, sid) if trimmed else None
    x = dict(lib_extra or {})
    if "kind" not in x:
        stem = Path(detail or "").stem.lower() if kind == "audio" else ""
        x["kind"] = "recording" if stem.startswith("recording") else ("upload" if kind == "audio" else kind)
    x.setdefault("original", detail if kind != "youtube" else "")
    if kind == "youtube":
        x.setdefault("url", detail)
    x.setdefault("name", x.get("original") or ("YouTube clip" if kind == "youtube" else "Original recording"))
    try:
        meta = create_voice(dest, kind, dur, info["duration"], trimmed, name, detail, full=full, lib_extra=x)
    finally:
        if full is not None:
            full.unlink(missing_ok=True)
    return {"sample_id": meta["id"], "voice": _public(meta), "duration": meta["duration"], "library_item": meta.get("source_item"),
            "source_duration": meta["source_duration"], "trimmed": trimmed, "kind": kind,
            "extracted_from_video": kind == "video", "from_youtube": kind == "youtube",
            "url": f"/api/voices/{meta['id']}/preview"}


# ------------------------------------------------------------------ YouTube (audio only)
def yt_available() -> bool:
    try:
        import yt_dlp  # noqa: F401
        return True
    except ImportError:
        return False


def validate_youtube_url(url: str) -> str:
    url = (url or "").strip()
    if not url:
        raise ValueError("Paste a YouTube link first.")
    if not re.match(r"^https?://", url, re.I):
        url = "https://" + url
    try:
        u = urlparse(url)
    except ValueError:
        raise ValueError("That does not look like a valid link.")
    host = (u.hostname or "").lower()
    if host not in YT_HOSTS:
        raise ValueError("Only youtube.com and youtu.be links are supported.")
    if host.endswith("youtu.be"):
        ok = len(u.path.strip("/")) >= 6
    else:
        path = u.path.rstrip("/")
        ok = (path == "/watch" and bool(parse_qs(u.query).get("v"))) or bool(re.match(r"^/(shorts|live|embed|v)/[\w-]{6,}$", path))
    if not ok:
        raise ValueError("That YouTube link does not point to a single video. Use a link like https://www.youtube.com/watch?v=... or https://youtu.be/...")
    return url


def parse_timestamp(value) -> float | None:
    """Parse mm:ss, h:mm:ss, or a number of seconds. Empty / None -> None."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("Enter a time as mm:ss or h:mm:ss (for example 0:30 or 1:02:00).")
    if isinstance(value, (int, float)):
        if value < 0 or value != value or value == float("inf"):
            raise ValueError("Times cannot be negative.")
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    if re.fullmatch(r"\d+:[0-5]?\d:[0-5]?\d(?:\.\d+)?", text):
        h, m, sec = text.split(":")
        return int(h) * 3600 + int(m) * 60 + float(sec)
    if re.fullmatch(r"\d+:[0-5]?\d(?:\.\d+)?", text):
        m, sec = text.split(":")
        return int(m) * 60 + float(sec)
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        return float(text)
    raise ValueError("Enter a time as mm:ss or h:mm:ss (for example 0:30 or 1:02:00).")


def resolve_youtube_range(start_raw, end_raw, video_duration: float = 0, max_len: float = MAX_SAMPLE_SECONDS):
    """Return (start, end, capped) in seconds for yt-dlp download_ranges. Start defaults to 0; the clip is capped at max_len."""
    try:
        start = parse_timestamp(start_raw)
        end = parse_timestamp(end_raw)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if start is None:
        start = 0.0
    if start < 0:
        raise HTTPException(400, "Start time cannot be negative.")
    if end is not None and end <= start:
        raise HTTPException(400, "End time must be after the start time.")
    if video_duration and start >= video_duration:
        raise HTTPException(400, "Start time is past the end of this video.")
    requested_end = end if end is not None else start + max_len
    if video_duration:
        requested_end = min(requested_end, float(video_duration))
    capped = requested_end - start > max_len + 0.05
    end = start + min(max_len, requested_end - start)
    if end <= start:
        raise HTTPException(400, "That range leaves no audio to download. Try an earlier start time.")
    return start, end, capped


def fmt_len(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 60}:{sec % 60:02d}" if sec >= 60 else f"{sec} s"


def _yt_error_message(e: Exception) -> str:
    m = str(e).lower()
    if "private video" in m or "video is private" in m:
        return "This video is private, so it can't be downloaded."
    if "confirm your age" in m or "age-restricted" in m or "age restricted" in m or "inappropriate for some users" in m:
        return "This video is age-restricted and needs a signed-in account, so it can't be downloaded here."
    if "members-only" in m or "members only" in m or "join this channel" in m:
        return "This video is for channel members only."
    if "in your country" in m or ("geo" in m and "block" in m):
        return "This video is not available in your country."
    if any(k in m for k in ("video unavailable", "is unavailable", "this video is not available", "has been removed",
                            "account associated with this video has been terminated", "does not exist", "no longer available")):
        return "This video is unavailable (removed, deleted or not public)."
    if "sign in to confirm you" in m or "not a bot" in m:
        return "YouTube asked for a sign-in / bot check, so the download was blocked. Try another video, or download it yourself and use the Video or Audio option."
    if "live event will begin" in m or "premieres in" in m or "is live" in m:
        return "Live streams and upcoming premieres can't be used. Pick a finished video."
    if any(k in m for k in ("unable to download", "getaddrinfo", "name or service", "network is unreachable", "connection",
                            "timed out", "temporary failure", "urlopen error", "resolve")):
        return "Could not reach YouTube. Check your internet connection and try again."
    if "unsupported url" in m:
        return "That link is not a supported YouTube video."
    return "The download failed: " + str(e).replace("ERROR: ", "").strip()[:300] + " (If this keeps happening, update yt-dlp: pip install -U yt-dlp)"


def _download_youtube(url: str, dest_stem: Path, start_raw=None, end_raw=None):
    if not yt_available():
        raise HTTPException(500, "yt-dlp is not installed. Run: pip install -U yt-dlp")
    import yt_dlp
    from yt_dlp.utils import download_range_func
    base = {"quiet": True, "no_warnings": True, "noplaylist": True, "socket_timeout": 20, "retries": 2}
    try:
        with yt_dlp.YoutubeDL({**base, "skip_download": True}) as ydl:
            info = ydl.extract_info(url, download=False)
        if info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming"):
            raise HTTPException(400, "Live streams and upcoming premieres can't be used. Pick a finished video.")
        dur = info.get("duration") or 0
        # an explicit end time longer than 30 s is downloaded in full (up to 15 min) and kept in the Library;
        # the first 30 s become the sample. Without an end time only 30 s are fetched, as before.
        has_end = parse_timestamp(end_raw) is not None if str(end_raw if end_raw is not None else "").strip() else False
        start, end, capped = resolve_youtube_range(start_raw, end_raw, dur,
                                                   max_len=YT_RANGE_MAX_SECONDS if has_end else MAX_SAMPLE_SECONDS)
        # force_keyframes_at_cuts is required for a tight start/end; without it the clip often starts early
        opts = {**base, "format": "bestaudio/best", "outtmpl": str(dest_stem) + ".%(ext)s",
                "download_ranges": download_range_func(None, [(start, end)]), "force_keyframes_at_cuts": True}
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, _yt_error_message(e))
    files = [f for f in dest_stem.parent.glob(dest_stem.name + ".*") if f.is_file()]
    if not files:
        raise HTTPException(400, "The download finished but no audio file was produced.")
    return files[0], float(end - start), info.get("title"), start, end, capped


class UrlRequest(BaseModel):
    url: str
    name: str = ""
    start: str | float | None = None
    end: str | float | None = None


_jobs: dict = {}


def _run_url_job(job_id: str, url: str, sid: str, name, start_raw=None, end_raw=None):
    job = _jobs[job_id]
    try:
        job["step"] = "downloading"
        src, vid_dur, title, start, end, capped = _download_youtube(url, TMP / f"{sid}_src", start_raw, end_raw)
        job["step"] = "extracting"
        try:
            result = _make_sample(sid, src, "youtube", vid_dur, name, url,
                                  lib_extra={"kind": "youtube", "url": url, "name": title or "YouTube clip", "original": title or "",
                                             "offset": round(start, 2)})
            result["clip_start"] = round(start, 2)
            result["clip_end"] = round(end, 2)
            if result.get("library_item"):
                result["trimmed"] = True
                result["note"] = (f"The first {int(MAX_SAMPLE_SECONDS)} s is the voice sample. The whole {fmt_len(end - start)} clip is saved "
                                  "in the Library and used for training.")
            elif capped:
                result["trimmed"] = True
                result["note"] = f"Only the first {int(MAX_SAMPLE_SECONDS)} s of the requested clip are used."
            job["result"] = result
        finally:
            for f in TMP.glob(f"{sid}_src*"):
                f.unlink(missing_ok=True)
        job["step"] = "done"
    except HTTPException as e:
        job.update(step="error", error=e.detail)
    except Exception as e:  # noqa: BLE001
        job.update(step="error", error=f"Unexpected error: {type(e).__name__}: {e}")


@app.post("/api/sample-url")
async def sample_from_url(req: UrlRequest):
    if not ffmpeg_ok():
        raise HTTPException(500, FFMPEG_MISSING)
    try:
        url = validate_youtube_url(req.url)
        # validate times now so a bad range fails immediately, before a job starts
        resolve_youtube_range(req.start, req.end)
    except ValueError as e:
        raise HTTPException(400, str(e))
    cleanup_old(TMP)
    for k in [k for k, j in _jobs.items() if time.time() - j["t"] > 3600]:
        _jobs.pop(k, None)
    sid, job_id = uuid.uuid4().hex[:12], uuid.uuid4().hex[:12]
    _jobs[job_id] = {"step": "queued", "t": time.time(), "result": None, "error": None}
    threading.Thread(target=_run_url_job, args=(job_id, url, sid, req.name or None, req.start, req.end), daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/job/{job_id}")
def job_status(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Unknown job.")
    return {"step": job["step"], "result": job["result"], "error": job["error"]}


# ------------------------------------------------------------------ catalog REST
class RenameReq(BaseModel):
    name: str


@app.get("/api/voices")
def voices_list():
    out = []
    for m in list_voices():
        pub = _public(m)
        try:
            pub["ref_quality"] = refprep.quality_info(VOICES / m["id"] / "ref.wav")
        except Exception:  # noqa: BLE001
            pub["ref_quality"] = None
        try:
            pub["trained"] = TRAINER.model_info(m["id"])
            st = TRAINER.state(m["id"])
            pub["training"] = {"status": st.get("status"), "step": st.get("step"), "total": st.get("total")}
        except Exception:  # noqa: BLE001
            pub["trained"], pub["training"] = None, None
        out.append(pub)
    return {"voices": out, "active": get_active()}


@app.patch("/api/voices/{vid}")
def voices_rename(vid: str, req: RenameReq):
    with _cat_lock:
        voice_ref(vid)
        m = _read_meta(vid)
        m["name"] = clean_name(req.name)
        _write_json(_vdir(vid) / "meta.json", m)
        try:
            LIB.voice_slug(vid, m["name"])   # keep the library's display name in step (its folder name stays)
        except Exception:  # noqa: BLE001
            pass
        return _public(m)


@app.delete("/api/voices/{vid}")
def voices_delete(vid: str, delete_library: bool = False):
    """Delete a voice. Its stored library files (the full source and training clips) are kept unless delete_library
    is true; kept items stay in the Library under 'deleted voices' and can be moved to another voice."""
    with _cat_lock:
        voice_ref(vid)
        try:
            QUEUE.on_voice_deleted(vid)
            TRAINER.forget(vid)  # its training working files and trained model go with it
        except Exception:  # noqa: BLE001
            pass
        try:
            if delete_library:
                LIB.delete_voice_items(vid)
            else:
                LIB.drop_external(vid)
        except Exception:  # noqa: BLE001
            pass
        shutil.rmtree(_vdir(vid))
        if get_active() is None:
            rest = list_voices()
            if rest:
                set_active(rest[-1]["id"])
            else:
                (VOICES / "active.json").unlink(missing_ok=True)
        return {"ok": True, "active": get_active()}


@app.post("/api/voices/{vid}/select")
def voices_select(vid: str):
    voice_ref(vid)
    set_active(vid)
    return {"active": vid}


@app.get("/api/voices/{vid}/preview")
def voices_preview(vid: str):
    return FileResponse(voice_ref(vid), media_type="audio/wav")


# ------------------------------------------------------------------ 1.4.6: voice pictures
@app.post("/api/voices/{vid}/avatar")
async def voices_avatar_set(vid: str, file: UploadFile = File(...)):
    """Upload a picture for a voice (JPEG / PNG / WebP, up to 10 MB); stored square, 512 px."""
    voice_ref(vid)
    data = await file.read(avatar_mod.MAX_UPLOAD_BYTES + 1)
    try:
        blob, kind = await run_in_threadpool(avatar_mod.process, data)
    except avatar_mod.AvatarError as e:
        raise HTTPException(400, str(e))
    with _cat_lock:
        m = _read_meta(vid)
        if m is None:
            raise HTTPException(404, "Voice not found (it may have been deleted).")
        m["avatar"] = avatar_mod.save(_vdir(vid), blob, kind)
        _write_json(_vdir(vid) / "meta.json", m)
        return _public(m)


@app.delete("/api/voices/{vid}/avatar")
def voices_avatar_delete(vid: str):
    voice_ref(vid)
    with _cat_lock:
        m = _read_meta(vid) or {}
        avatar_mod.remove(_vdir(vid))
        m.pop("avatar", None)
        _write_json(_vdir(vid) / "meta.json", m)
        return _public(m)


@app.get("/api/voices/{vid}/avatar")
def voices_avatar_get(vid: str):
    voice_ref(vid)
    p = avatar_mod.current(_vdir(vid))
    if p is None:
        raise HTTPException(404, "This voice has no picture.")
    return FileResponse(p, media_type=avatar_mod.media_type(p), headers={"Cache-Control": "no-cache"})


@app.get("/api/sample/{name}")      # legacy URL, kept for compatibility
def get_sample(name: str):
    return FileResponse(voice_ref(Path(name).stem), media_type="audio/wav")


# ------------------------------------------------------------------ text to speech
class GenRequest(BaseModel):
    text: str
    language: str = "en"
    voice_id: str = ""
    sample_id: str = ""     # alias of voice_id (older clients)


def _xtts_generate(text: str, sample: Path, language: str, out: Path) -> None:
    if not XTTS.loaded or state["status"] != "ready":
        load_model()          # first use (or first use after the idle unload)
    XTTS.request("tts", text=text, speaker_wav=str(sample), language=language, out=str(out))


@app.post("/api/generate")
async def generate(req: GenRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "Type some text to speak.")
    if len(text) > MAX_TEXT_CHARS:
        raise HTTPException(400, f"Text is too long ({len(text)} chars). Limit is {MAX_TEXT_CHARS}.")
    if req.language not in LANGUAGES:
        raise HTTPException(400, "Unsupported language.")
    vid = req.voice_id or req.sample_id or get_active()
    if not vid:
        raise HTTPException(400, "No active voice. Add a voice sample first.")
    sample = voice_ref(vid)
    if not _gen_lock.acquire(blocking=False):
        raise HTTPException(409, "Another generation is already running. Please wait for it to finish.")
    try:
        state["generating"] = True
        cleanup_old(OUTPUTS)
        out = OUTPUTS / f"{uuid.uuid4().hex[:12]}.wav"
        t0 = time.time()
        await run_in_threadpool(_xtts_generate, text, sample, req.language, out)
        return {"url": f"/api/output/{out.name}", "duration": round(wav_duration(out), 2),
                "seconds_taken": round(time.time() - t0, 1), "voice_id": vid}
    except HTTPException:
        raise
    except loadguard.LoadRefused as e:
        raise HTTPException(503, str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"Generation failed: {_err_text(e)}")
    finally:
        state["generating"] = False
        _gen_lock.release()


@app.get("/api/output/{name}")
def get_output(name: str, download: int = 0):
    p = OUTPUTS / Path(name).name
    if not p.exists():
        raise HTTPException(404, "Output not found.")
    return FileResponse(p, media_type="audio/wav", filename="cloned-voice.wav" if download else None)


# ------------------------------------------------------------------ audio output routing
class AudioCfg(BaseModel):
    monitor_enabled: bool | None = None
    monitor_device: str | None = None
    monitor_volume: float | None = None
    virtual_device: str | None = None


@app.get("/api/audio")
def audio_status():
    return router.status()


@app.post("/api/audio")
def audio_configure(cfg: AudioCfg):
    router.configure(**cfg.model_dump())
    return router.status()


@app.post("/api/audio/test-tone")
def audio_test_tone():
    return {"delivered": router.test_tone()}


@app.get("/api/discord-plugin")
def discord_plugin_status():
    """OS-specific Discord virtual-mic plugin status (detection + install instructions)."""
    return discord_plugin.status()


@app.post("/api/discord-plugin/install")
def discord_plugin_install():
    """Start the OS-specific install (Windows: official VB-Audio installer + UAC; macOS: brew; Linux: detect only)."""
    return discord_plugin.start_install()


@app.get("/api/discord-plugin/job")
def discord_plugin_job():
    return discord_plugin.job_public()


class DiscordMicReq(BaseModel):
    enabled: bool


@app.get("/api/discord-plugin/mic")
def discord_mic_get():
    """The automatic default-microphone switch: Settings toggle, whether it is active now, and the user's real mic name."""
    return MIC.public()


@app.post("/api/discord-plugin/mic")
def discord_mic_set(req: DiscordMicReq):
    return MIC.set_enabled(req.enabled)



# ------------------------------------------------------------------ live voice changer
LIVE_IN_SR = 16000
FRAME = 480            # 30 ms @ 16 kHz
SILENCE_END_MS = 450   # pause that ends a phrase
MIN_SPEECH_MS = 250
MAX_PHRASE_S = 8.0
PREROLL_FRAMES = 7     # ~210 ms of audio kept before the first voiced frame (word starts)


class PhraseSegmenter:
    """Energy-gate VAD: splits a continuous 16 kHz stream into phrases at pauses."""
    def __init__(self, threshold: float | None = None):
        self.buf = np.zeros(0, dtype=np.float32)
        self.noise = 0.004
        self.in_speech = False
        self.voiced_run = 0
        self.silence_frames = 0
        self.phrase = []
        self.preroll = []
        self.voiced_frames = 0
        self.last_voiced_ts = 0.0
        self.threshold_rms = mic_sens.clamp_threshold(
            mic_sens.DEFAULT_THRESHOLD if threshold is None else threshold)

    def set_threshold(self, rms: float) -> None:
        self.threshold_rms = mic_sens.clamp_threshold(rms)

    def threshold(self):
        return float(self.threshold_rms)

    def feed(self, x: np.ndarray):
        """Returns (list of finished phrases as float32 arrays with their end timestamps, current level 0..1)."""
        self.buf = np.concatenate([self.buf, x])
        done, level = [], 0.0
        while len(self.buf) >= FRAME:
            fr, self.buf = self.buf[:FRAME], self.buf[FRAME:]
            rms = float(np.sqrt(np.mean(fr * fr)))
            level = max(level, rms)
            voiced = rms > self.threshold()
            if not voiced and not self.in_speech:
                self.noise = 0.98 * self.noise + 0.02 * rms
            if not self.in_speech:
                self.preroll = (self.preroll + [fr])[-PREROLL_FRAMES:]
                self.voiced_run = self.voiced_run + 1 if voiced else 0
                if self.voiced_run >= 3:
                    self.in_speech, self.phrase = True, list(self.preroll)
                    self.voiced_frames, self.silence_frames, self.preroll = self.voiced_run, 0, []
                    self.last_voiced_ts = time.time()
            else:
                self.phrase.append(fr)
                if voiced:
                    self.voiced_frames += 1; self.silence_frames = 0; self.last_voiced_ts = time.time()
                else:
                    self.silence_frames += 1
                too_long = len(self.phrase) * FRAME / LIVE_IN_SR >= MAX_PHRASE_S
                if self.silence_frames * FRAME * 1000 / LIVE_IN_SR >= SILENCE_END_MS or too_long:
                    if self.voiced_frames * FRAME * 1000 / LIVE_IN_SR >= MIN_SPEECH_MS:
                        done.append((np.concatenate(self.phrase), self.last_voiced_ts))
                    self.in_speech, self.phrase, self.voiced_run, self.voiced_frames = False, [], 0, 0
        return done, mic_sens.display_level(level)


def convert_phrase(audio16k: np.ndarray, target_wav: Path):
    """FreeVC: speech in the user's own voice -> same words in the target (cloned) voice. Returns (int16 array, sr).
    Kept as the FreeVC engine; use convert_audio() to go through the engine selector."""
    import soundfile as sf
    ensure_vc()
    tag = uuid.uuid4().hex[:8]
    src = TMP / f"live_{tag}.wav"
    dst = TMP / f"live_{tag}_out.wav"
    try:
        sf.write(str(src), audio16k, LIVE_IN_SR, subtype="PCM_16")
        res = VC.request("vc", source=str(src), target=str(target_wav), out=str(dst))
        out, _sr = sf.read(str(dst), dtype="float32", always_2d=False)
    finally:
        src.unlink(missing_ok=True)
        dst.unlink(missing_ok=True)
    out = np.asarray(out, dtype=np.float32).squeeze()
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 1.0:
        out = out / peak
    sr = int(res.get("sr") or _sr or 24000)
    return (out * 32767).astype(np.int16), sr


def _seedvc_convert(audio16k: np.ndarray, target_wav: Path, purpose: str, steps: int | None = None,
                    semitones: float = 0.0, checkpoint: Path | None = None):
    import soundfile as sf
    tag = uuid.uuid4().hex[:8]
    src = TMP / f"svc_in_{tag}.wav"
    out = TMP / f"svc_out_{tag}.wav"
    try:
        sf.write(str(src), audio16k, LIVE_IN_SR, subtype="PCM_16")
        res = ENGINES.convert(str(src), str(target_wav), str(out), purpose=purpose, steps=steps, semitones=semitones,
                              checkpoint=str(checkpoint) if checkpoint else None)
        y, sr = sf.read(str(out), dtype="float32", always_2d=True)
    finally:
        src.unlink(missing_ok=True)
        out.unlink(missing_ok=True)
    y = y.mean(axis=1)
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 1.0:
        y = y / peak
    return (y * 32767).astype(np.int16), int(sr), res


FREEVC_PITCH = False   # set by the FreeVC pitch experiment (see README); Seed-VC only unless True


def _pitch_plan(audio16k: np.ndarray, target_f0: float | None, cfg: dict, tracker, engine: str) -> dict:
    """Measure the speaker's pitch and decide the semitone shift. Never raises; any failure means shift 0."""
    mode = cfg.get("pitch_mode", "auto")
    out = {"mode": mode, "src_hz": None, "tgt_hz": target_f0, "measured_shift": None, "shift": 0.0,
           "applied": False, "note": None}
    try:
        if tracker is not None:
            tracker.target_hz = target_f0
            cur = tracker.update(audio16k, LIVE_IN_SR)
            src_hz, smoothed = cur["src_hz"], cur["shift"] if cur["src_hz"] else None
        else:
            m = pitch.median_f0(audio16k, LIVE_IN_SR)
            src_hz = m.get("hz")
            smoothed = pitch.semitone_shift(src_hz, target_f0) if src_hz and target_f0 else None
        out["src_hz"] = src_hz
        out["measured_shift"] = None if smoothed is None else round(float(smoothed), 2)
        if mode == "off":
            out["note"] = "Pitch matching is off."
        elif mode == "manual":
            out["shift"] = pitch.clamp_shift(cfg.get("pitch_manual", 0.0))
        elif smoothed is None:
            out["note"] = ("Could not measure your pitch yet (needs a few seconds of voiced speech)." if not src_hz
                           else "No pitch could be measured for this voice's reference.")
        else:
            out["shift"] = pitch.auto_shift(smoothed)
    except Exception as e:  # noqa: BLE001
        out["note"] = f"Pitch measurement failed ({type(e).__name__})."
    if engine == "freevc" and not FREEVC_PITCH:
        out["applied"] = False
        if out["shift"]:
            out["note"] = "Pitch shifting is used with Seed-VC only."
    else:
        out["applied"] = abs(out["shift"]) >= 0.05
    out["shift"] = round(float(out["shift"]), 2)
    return out


def _shift_for_freevc(audio16k: np.ndarray, semitones: float) -> np.ndarray:
    import librosa
    return librosa.effects.pitch_shift(audio16k.astype(np.float32), sr=LIVE_IN_SR, n_steps=float(semitones)).astype(np.float32)


def convert_audio(audio16k: np.ndarray, target_wav: Path, purpose: str = "live", engine: str | None = None,
                  tracker=None):
    """Convert with the selected engine. Returns (int16 pcm, sr, info).

    info = {"engine": "seedvc"|"freevc", "engine_label", "notice": plain-language fallback message or None,
            "pitch": {...}, "steps": diffusion steps used, "convert_s", "phrase_s", "quality"}.
    engine: force an engine for this call (a live session keeps the one it started with).
    tracker: the live session's pitch tracker (None for a test clip)."""
    ref = refprep.prepared_ref(target_wav)
    notice = None
    if engine is None:
        r = ENGINES.resolve(start_install=True)
        engine, notice = r["engine"], r["notice"]
    vid = Path(target_wav).parent.name
    ckpt = None
    if engine == "seedvc":
        if TRAINER.busy():
            # training needs the whole GPU (8 GB cards cannot hold both), so Seed-VC waits until it finishes
            engine = "freevc"
            notice = "A voice is training on the GPU, so FreeVC is used until training finishes (or you cancel it)."
        else:
            try:
                ckpt = TRAINER.active_checkpoint(vid)
            except Exception:  # noqa: BLE001
                ckpt = None
    cfg = ENGINES.settings.get()
    quality = cfg["live_quality"] if purpose == "live" else cfg["test_quality"]
    steps = (seedvc_engine.LIVE_QUALITY_STEPS if purpose == "live" else seedvc_engine.TEST_QUALITY_STEPS)[quality]
    try:
        target_f0 = refprep.reference_f0(target_wav)
    except Exception:  # noqa: BLE001
        target_f0 = None
    plan = _pitch_plan(audio16k, target_f0, cfg, tracker, engine)
    phrase_s = len(audio16k) / LIVE_IN_SR
    t0 = time.time()
    if engine == "seedvc":
        try:
            pcm, sr, res = _seedvc_convert(audio16k, ref, purpose, steps, plan["shift"] if plan["applied"] else 0.0, ckpt)
            ENGINES.last_engine, ENGINES.last_notice = "seedvc", None
            note = None
            if res.get("checkpoint_error"):
                note = f"The trained model for this voice could not be loaded ({res['checkpoint_error']}), so the base model was used."
            return pcm, sr, {"engine": "seedvc", "engine_label": "Seed-VC", "notice": note,
                             "engine_seconds": res.get("seconds"), "pitch": plan, "steps": steps, "quality": quality,
                             "convert_s": round(time.time() - t0, 3), "phrase_s": round(phrase_s, 2),
                             "timings": res.get("timings"), "trained": bool(res.get("trained")),
                             "vram_free_mb": res.get("vram_free_mb"), "vram_total_mb": res.get("vram_total_mb")}
        except seedvc_engine.WorkerError as e:
            notice = f"Seed-VC failed ({e}). Used FreeVC for this clip."
            plan = _pitch_plan(audio16k, target_f0, cfg, None, "freevc") if plan["applied"] else plan
            if not FREEVC_PITCH:
                plan = dict(plan, applied=False)
    x = audio16k
    if plan["applied"] and FREEVC_PITCH and engine != "seedvc":
        try:
            x = _shift_for_freevc(audio16k, plan["shift"])
        except Exception as e:  # noqa: BLE001
            plan = dict(plan, applied=False, note=f"Pitch shift failed ({type(e).__name__}).")
    t0 = time.time()
    pcm, sr = convert_phrase(x, ref)
    ENGINES.last_engine, ENGINES.last_notice = "freevc", notice
    return pcm, sr, {"engine": "freevc", "engine_label": "FreeVC", "notice": notice, "pitch": plan, "steps": None,
                     "quality": None, "convert_s": round(time.time() - t0, 3), "phrase_s": round(phrase_s, 2)}


# ------------------------------------------------------------------ live test clip (record, then play back in the selected voice)
TEST_DIR = TMP / "live-tests"
TEST_DIR.mkdir(parents=True, exist_ok=True)
MIN_TEST_SECONDS = 1.0
MAX_TEST_SECONDS = 30


def _test_dir(rid: str) -> Path:
    return TEST_DIR / valid_id(rid)


def _load_mono(path: Path, target_sr: int = LIVE_IN_SR) -> np.ndarray:
    import soundfile as sf
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = data.mean(axis=1)
    if sr != target_sr and len(y) > 1:
        n_out = int(round(len(y) * target_sr / sr))
        y = np.interp(np.linspace(0, len(y) - 1, n_out), np.arange(len(y)), y).astype(np.float32)
    return y.astype(np.float32)


@app.post("/api/live-test")
async def live_test_upload(file: UploadFile = File(...)):
    """Accept a browser recording (webm/ogg/m4a/wav), transcode to 16 kHz mono wav, cache it for reconversion."""
    if not ffmpeg_ok():
        raise HTTPException(500, FFMPEG_MISSING)
    cleanup_old(TEST_DIR, max_age=6 * 3600)
    for stale in TEST_DIR.iterdir():
        # cleanup_old only deletes files; also drop old recording folders
        try:
            if stale.is_dir() and time.time() - stale.stat().st_mtime > 6 * 3600:
                shutil.rmtree(stale, ignore_errors=True)
        except OSError:
            pass
    rid = uuid.uuid4().hex[:12]
    ext = Path(file.filename or "recording.webm").suffix.lower() or ".webm"
    if ext not in AUDIO_EXTS | {".webm", ".weba", ".ogg", ".oga", ".m4a", ".mp4", ".wav"}:
        ext = ".webm"
    raw = TMP / f"test_{rid}_src{ext}"
    try:
        with raw.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                out.write(chunk)
        dest_dir = TEST_DIR / rid
        dest_dir.mkdir(parents=True)
        dest = dest_dir / "original.wav"
        r = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-vn", "-map", "0:a:0",
             "-t", str(MAX_TEST_SECONDS), "-ac", "1", "-ar", str(LIVE_IN_SR),
             "-c:a", "pcm_s16le", str(dest)],
            capture_output=True, text=True,
        )
        if r.returncode != 0 or not dest.exists():
            shutil.rmtree(dest_dir, ignore_errors=True)
            raise HTTPException(400, "Could not read that recording. Please try again, or use a different browser.")
        dur = wav_duration(dest)
        if dur < MIN_TEST_SECONDS:
            shutil.rmtree(dest_dir, ignore_errors=True)
            raise HTTPException(400, f"That recording is only {dur:.1f} s. Record at least a second of speech.")
        (dest_dir / "meta.json").write_text(json.dumps({"id": rid, "duration": round(dur, 2), "created": time.time()}), encoding="utf-8")
        return {"recording_id": rid, "duration": round(dur, 2), "url": f"/api/live-test/{rid}/original"}
    finally:
        raw.unlink(missing_ok=True)


class TestConvertReq(BaseModel):
    voice_id: str = ""


@app.post("/api/live-test/{rid}/convert")
async def live_test_convert(rid: str, req: TestConvertReq):
    """Convert a cached test recording with the selected catalog voice, using the same engine choice as live mode."""
    d = _test_dir(rid)
    src = d / "original.wav"
    if not src.exists():
        raise HTTPException(404, "Test recording not found (it may have expired). Please record again.")
    vid = req.voice_id or get_active()
    if not vid:
        raise HTTPException(400, "No voice is selected. Add or select a voice in Your voices, then play the test back.")
    target = voice_ref(vid)
    planned = ENGINES.resolve(start_install=False)["engine"]
    if planned == "freevc" and vc_state.get("status") == "error":
        raise HTTPException(503, "The voice-conversion model failed to load: " + (vc_state.get("error") or "unknown error"))
    # let the UI know if this is the first (slow) load
    if planned == "freevc" and not VC.loaded and vc_state.get("status") != "ready":
        vc_state.update(status="loading", message="Loading voice-conversion model (first time downloads ~0.9 GB)...")
    audio = MICIN.process(_load_mono(src))
    t0 = time.time()
    try:
        pcm, sr, info = await run_in_threadpool(convert_audio, audio, target, "test")
    except loadguard.LoadRefused as e:
        raise HTTPException(503, str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"Conversion failed: {type(e).__name__}: {e}")
    out = d / f"converted-{valid_id(vid)}.wav"
    import soundfile as sf
    sf.write(str(out), pcm, sr, subtype="PCM_16")
    meta = _read_meta(vid) or {}
    return {
        "url": f"/api/live-test/{rid}/converted/{vid}",
        "duration": round(len(pcm) / sr, 2),
        "seconds_taken": round(time.time() - t0, 1),
        "voice_id": vid,
        "voice_name": meta.get("name") or vid,
        "engine": info["engine"],
        "engine_label": info["engine_label"],
        "notice": info.get("notice"),
        "pitch": info.get("pitch"),
        "steps": info.get("steps"),
        "quality": info.get("quality"),
        "trained": info.get("trained"),
        "timings": info.get("timings"),
    }


@app.get("/api/live-test/{rid}/original")
def live_test_original(rid: str):
    p = _test_dir(rid) / "original.wav"
    if not p.exists():
        raise HTTPException(404, "Test recording not found. Please record again.")
    return FileResponse(p, media_type="audio/wav")


@app.get("/api/live-test/{rid}/converted/{vid}")
def live_test_converted(rid: str, vid: str, download: int = 0):
    p = _test_dir(rid) / f"converted-{valid_id(vid)}.wav"
    if not p.exists():
        raise HTTPException(404, "Converted clip not found. Press Play back in selected voice first.")
    return FileResponse(p, media_type="audio/wav", filename="cloned-test.wav" if download else None)


# ------------------------------------------------------------------ 1.4.6: streaming live mode
class LiveStreamRunner:
    """One streaming Live session: a converter thread that turns mic blocks into voice blocks while you talk.

    The receive loop pushes mic audio (push()); the thread converts each full block on the Seed-VC worker,
    plays it through the router (monitor + virtual mic, jitter-buffered) and posts events for the browser
    through `post` (thread-safe). Presets step down automatically when the GPU cannot keep up.
    infer_engine / router / clock are injectable for the tests."""

    STATS_EVERY_S = 0.5
    MAX_ERRORS = 3
    PITCH_EVERY_S = 1.5

    def __init__(self, post, preset: str, ref_path: Path, checkpoint: Path | None, cfg: dict, tracker,
                 engine=None, out=None, fx=None, target_f0: float | None = None, sr: int = 22050):
        self.post = post
        self.engine = engine or ENGINES
        self.out = out or router
        self.fx = fx or LIVEFX
        self.ref_path = ref_path
        self.checkpoint = checkpoint
        self.cfg = cfg
        self.tracker = tracker
        self.target_f0 = target_f0
        self.sr = sr
        self.chosen = preset if preset in live_stream.STREAM_PRESETS else "balanced"
        self.geom = live_stream.StreamGeometry(self.chosen, sr_out=sr)
        self.conv = live_stream.StreamConverter(self._infer, self.geom)
        self.mon = live_stream.RtfMonitor()
        self.down = live_stream.StepDown()
        self.stop_ev = threading.Event()
        self.thread: threading.Thread | None = None
        self.errors = 0
        self.failed = False
        self.blocks_out = 0
        self.lat_hist: list[float] = []
        self.last_stats = 0.0
        self.pitch_buf: list[np.ndarray] = []
        self.pitch_n = 0
        self.pitch_info = None
        self.ref_s = None
        self.speaking = False
        self.trained = False
        self.notice = None

    # ---- worker side
    def start_engine(self) -> dict:
        """stream_start on the worker: caches the reference for this preset's prompt length."""
        res = self.engine.stream_start(str(self.ref_path), self.geom.ref_s, str(self.checkpoint) if self.checkpoint else None)
        self.ref_s = self.geom.ref_s
        self.sr = int(res.get("sr") or self.sr)
        if self.sr != self.geom.sr:
            self.geom = live_stream.StreamGeometry(self.geom.preset, sr_out=self.sr)
            self.conv.set_geometry(self.geom)
        self.trained = bool(res.get("trained"))
        if res.get("checkpoint_error"):
            self.notice = f"The trained model for this voice could not be loaded ({res['checkpoint_error']}), so the base model is used."
        return res

    def _infer(self, window: np.ndarray, g, semitones: float):
        import base64
        pcm = (np.clip(window, -1.0, 1.0) * 32767).astype("<i2")
        res = self.engine.stream_infer(base64.b64encode(pcm.tobytes()).decode("ascii"),
                                       {"skip_head": g.skip_head, "skip_tail": g.skip_tail, "return_length": g.return_length,
                                        "ce_dit_frames": g.ce_dit_frames, "diffusion_steps": g.steps,
                                        "cfg_rate": g.cfg}, semitones)
        y = np.frombuffer(base64.b64decode(res["pcm16"]), dtype="<i2").astype(np.float32) / 32768.0
        return y, {"infer_s": res.get("infer_s"), "timings": res.get("timings")}

    # ---- input side
    def push(self, x: np.ndarray) -> None:
        self.conv.push(x, time.time())

    def flush(self) -> None:
        self.conv.flush_input()
        self.conv.reset_output()

    def set_voice(self, ref_path: Path, checkpoint: Path | None, target_f0: float | None) -> None:
        self.ref_path, self.checkpoint, self.target_f0 = ref_path, checkpoint, target_f0
        self.ref_s = None      # re-cached by the converter thread before the next block

    # ---- thread
    def start(self) -> None:
        self.thread = threading.Thread(target=self._loop, daemon=True, name="live-stream")
        self.thread.start()

    def stop(self) -> None:
        self.stop_ev.set()
        self.conv.close()

    def join(self, timeout: float = 2.0) -> None:
        if self.thread:
            self.thread.join(timeout)

    def apply_preset(self, name: str, reason: str | None = None) -> None:
        self.geom = live_stream.StreamGeometry(name, sr_out=self.sr)
        self.conv.set_geometry(self.geom)
        self.mon.clear()
        self.down.reset(time.time())
        if self.geom.ref_s != self.ref_s:
            self.ref_s = None

    def _loop(self) -> None:
        while not self.stop_ev.is_set():
            try:
                self.tick()
            except Exception as e:  # noqa: BLE001  (never let the thread die silently)
                self.post({"type": "error", "message": f"Streaming stopped: {type(e).__name__}: {e}"})
                self.failed = True
                self.post({"type": "_fallback", "reason": str(e)})
                return
            if self.failed:
                return

    def tick(self, wait_s: float = 0.2) -> dict | None:
        """Convert and play at most one block. Returns the step result (tests drive this directly)."""
        if not self.conv.wait_block(wait_s):
            return None
        if self.fx.bypass:
            self.conv.flush_input()
            self.conv.reset_output()
            return None
        if self.ref_s is None:
            try:
                self.start_engine()
            except Exception as e:  # noqa: BLE001
                return self._error(e)
        try:
            r = self.conv.step()
        except Exception as e:  # noqa: BLE001
            return self._error(e)
        if r is None:
            return None
        self.errors = 0
        now = time.time()
        if r["dropped"]:
            self.mon.add_drop(now, r["dropped"])
        if r["voiced"]:
            self.mon.add(now, r["infer_s"], r["block_s"])
            self._pitch(r["input"])
        self.speaking = r["voiced"]
        pcm = (np.clip(r["audio"], -1.0, 1.0) * 32767).astype(np.int16)
        if self.fx.bypass:      # switched off while this block converted: drop it
            return r
        delivered = self.out.play_stream(pcm, self.geom.sr, jitter_s=self.geom.jitter_s, chunk_id=("stream", self.blocks_out))
        self.blocks_out += 1
        wait = max(0.0, (r["t_start"] - r["t_complete"])) if r.get("t_complete") else 0.0
        lat = live_stream.latency_estimate_ms(self.geom, wait, r["infer_s"], self.out.stream_level_s())
        if r["voiced"]:
            self.lat_hist = (self.lat_hist + [lat])[-12:]
        r["latency_ms"] = lat
        r["delivered"] = delivered
        if self.out.monitor_in_browser():
            self.post({"type": "block", "sr": self.geom.sr, "seq": self.blocks_out})
            self.post(pcm.tobytes())
        decision = self.down.check(now, self.mon, self.geom.preset)
        if decision and decision["action"] == "preset":
            old = live_stream.STREAM_PRESETS[self.geom.preset]["label"]
            self.apply_preset(decision["to"])
            new = live_stream.STREAM_PRESETS[decision["to"]]["label"]
            self.post({"type": "stepdown", "preset": decision["to"], "label": new,
                       "message": (f"Your GPU could not keep up with the {old} preset, so Live switched to {new} "
                                   f"({self.geom.public()['block_ms']} ms blocks) for this session.")})
        elif decision and decision["action"] == "phrase":
            self.post({"type": "suggest_mode", "mode": "phrase",
                       "message": ("Even the Smooth preset is too slow on this computer right now (is a game or another "
                                   "app using the GPU?). Phrase mode waits for each pause but never falls behind. Switch to Phrase mode?")})
        if now - self.last_stats >= self.STATS_EVERY_S:
            self.last_stats = now
            self.post(self.stats())
        return r

    def stats(self) -> dict:
        rtf = self.mon.rtf()
        lat = (sum(self.lat_hist) / len(self.lat_hist)) if self.lat_hist else None
        keeping = self.mon.keeping_up()
        return {"type": "stream", "preset": self.geom.preset, "chosen": self.chosen,
                "label": live_stream.STREAM_PRESETS[self.geom.preset]["label"], "geometry": self.geom.public(),
                "rtf": None if rtf is None else round(rtf, 2), "keeping_up": keeping,
                "latency_ms": None if lat is None else round(lat), "speaking": self.speaking,
                "blocks": self.conv.blocks, "dropped": self.conv.dropped_blocks, "output": self.out.stream_stats(),
                "pitch": self.pitch_info, "trained": self.trained}

    def _pitch(self, blk: np.ndarray) -> None:
        self.pitch_buf.append(blk)
        self.pitch_n += len(blk)
        if self.pitch_n < self.PITCH_EVERY_S * live_stream.IN_SR:
            return
        audio = np.concatenate(self.pitch_buf)
        self.pitch_buf, self.pitch_n = [], 0
        plan = _pitch_plan(audio, self.target_f0, self.cfg, self.tracker, "seedvc")
        self.pitch_info = plan
        self.conv.semitones = plan["shift"] if plan["applied"] else 0.0

    def _error(self, e: Exception):
        self.errors += 1
        if getattr(e, "oom", False) and self.geom.preset != "smooth":
            nxt = live_stream.next_preset(self.geom.preset)
            self.apply_preset(nxt)
            self.post({"type": "stepdown", "preset": nxt, "label": live_stream.STREAM_PRESETS[nxt]["label"],
                       "message": "The graphics card ran out of memory, so Live switched to an easier streaming preset."})
            return None
        if self.errors >= self.MAX_ERRORS:
            self.failed = True
            self.post({"type": "_fallback", "reason": str(e)})
        return None


@app.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    """Client sends: JSON {"type":"start","voice_id":...} then binary int16 LE mono 16 kHz frames.
    Server replies: JSON status/phrase messages, each phrase followed by a binary int16 LE chunk (sr in the JSON).
    1.4.6 streaming mode: JSON "stream" stats twice a second, "stepdown" / "suggest_mode" notices, and (only when
    the monitor is this browser) "block" messages each followed by a binary int16 block."""
    await ws.accept()
    loop = asyncio.get_running_loop()
    seg = PhraseSegmenter()
    q: asyncio.Queue = asyncio.Queue()
    evq: asyncio.Queue = asyncio.Queue()
    voice_ref_path = None
    vid = None
    seq = 0
    session_engine = "freevc"
    live_mode = "phrase"
    streamer: LiveStreamRunner | None = None
    sender = None
    tracker = pitch.PitchTracker(None)
    ratios: list[float] = []
    last_suggest = [0.0]
    live_counted = False
    was_bypass = [False]
    last_level = [0.0]

    def post(item):   # thread-safe: the streaming thread hands events to the sender task
        loop.call_soon_threadsafe(evq.put_nowait, item)

    async def worker():
        nonlocal seq
        while True:
            item = await q.get()
            if item is None:
                return
            audio, t_end = item
            seq += 1
            t_conv = time.time()
            try:
                pcm, sr, info = await run_in_threadpool(convert_audio, audio, voice_ref_path, "live", session_engine, tracker)
            except loadguard.LoadRefused as e:
                await ws.send_json({"type": "error", "message": str(e)})
                continue
            except Exception as e:  # noqa: BLE001
                await ws.send_json({"type": "error", "message": f"Conversion failed: {type(e).__name__}: {e}"})
                continue
            conv_ms = (time.time() - t_conv) * 1000
            if LIVEFX.bypass:     # 1.4.3: the effect was switched off while this phrase converted: drop it
                await ws.send_json({"type": "bypassed", "seq": seq})
                continue
            delivered = router.play(pcm, sr, chunk_id=seq)
            latency_ms = (time.time() - t_end) * 1000 + SILENCE_END_MS * 0  # time since the last voiced audio arrived
            await ws.send_json({"type": "phrase", "seq": seq, "convert_ms": round(conv_ms), "latency_ms": round(latency_ms),
                                "input_s": round(len(audio) / LIVE_IN_SR, 2), "output_s": round(len(pcm) / sr, 2),
                                "sr": sr, "delivered": delivered, "bytes": int(pcm.nbytes),
                                "engine": info["engine"], "notice": info.get("notice"),
                                "pitch": info.get("pitch"), "steps": info.get("steps"), "quality": info.get("quality"),
                                "phrase_s": info.get("phrase_s"), "convert_s": info.get("convert_s"),
                                "timings": info.get("timings"), "trained": info.get("trained"),
                                "vram_free_mb": info.get("vram_free_mb"), "vram_total_mb": info.get("vram_total_mb")})
            await ws.send_bytes(pcm.tobytes())
            # latency watch: the first phrase is skipped (GPU warm-up); a sustained ratio above 1 means the
            # converter cannot keep up with speech, so suggest the next faster preset
            if seq > 1 and info["engine"] == "seedvc" and info.get("phrase_s"):
                ratios.append(float(info["convert_s"]) / max(0.3, float(info["phrase_s"])))
                del ratios[:-6]
                nxt = seedvc_engine.suggest_lower_quality(info.get("quality") or "", ratios)
                if nxt and time.time() - last_suggest[0] > 30:
                    last_suggest[0] = time.time()
                    await ws.send_json({"type": "suggest", "quality": nxt,
                                        "label": seedvc_engine.QUALITY_LABELS[nxt],
                                        "message": (f"Converting takes longer than you speak (about {sum(ratios[-3:]) / 3:.1f}x the length "
                                                    f"of your phrases), so the voice falls behind. Switch to {seedvc_engine.QUALITY_LABELS[nxt]}?")})

    async def stream_sender():
        """Forwards the streaming thread's events; on a fatal streaming error, falls back to phrase mode."""
        nonlocal live_mode, streamer, task
        while True:
            item = await evq.get()
            if item is None:
                return
            try:
                if isinstance(item, (bytes, bytearray)):
                    await ws.send_bytes(bytes(item))
                elif item.get("type") == "_fallback":
                    st, streamer = streamer, None
                    if st:
                        st.stop()
                    live_mode = "phrase"
                    if task is None or task.done():
                        task = asyncio.create_task(worker())
                    await ws.send_json({"type": "mode", "mode": "phrase", "packet_ms": 100,
                                        "message": f"Streaming stopped working ({item.get('reason')}), so Live switched to Phrase mode."})
                else:
                    await ws.send_json(item)
            except Exception:  # noqa: BLE001  (socket closed)
                return

    def _stream_unavailable(engine: str) -> str | None:
        if engine != "seedvc":
            return "Streaming needs the Seed-VC engine on an NVIDIA graphics card, so Live uses Phrase mode."
        dev = str((getattr(ENGINES.worker, "info", None) or {}).get("device") or "")
        if dev == "cpu":
            return "Seed-VC is running on the CPU, which is far too slow for streaming, so Live uses Phrase mode."
        return None

    async def _start_stream(cfg: dict) -> str | None:
        """Returns None when streaming started, else the reason it did not."""
        nonlocal streamer, sender
        why = _stream_unavailable(session_engine)
        if why:
            return why
        ckpt = None
        try:
            ckpt = TRAINER.active_checkpoint(vid)
        except Exception:  # noqa: BLE001
            ckpt = None
        ref = refprep.prepared_ref(voice_ref_path)
        try:
            tf0 = refprep.reference_f0(voice_ref_path)
        except Exception:  # noqa: BLE001
            tf0 = None
        st = LiveStreamRunner(post, cfg.get("stream_preset", "balanced"), ref, ckpt, cfg, tracker, target_f0=tf0)
        try:
            await run_in_threadpool(st.start_engine)
        except Exception as e:  # noqa: BLE001
            return f"Streaming could not start ({e}), so Live uses Phrase mode."
        if st.notice:
            await ws.send_json({"type": "notice", "message": st.notice})
        streamer = st
        if sender is None:
            sender = asyncio.create_task(stream_sender())
        st.start()
        return None

    task = None
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("text") is not None:
                data = json.loads(msg["text"])
                if data.get("type") == "start":
                    vid = data.get("voice_id") or get_active()
                    if not vid:
                        await ws.send_json({"type": "error", "message": "No active voice. Add or select a voice first."}); continue
                    try:
                        voice_ref_path = voice_ref(vid)
                    except HTTPException as e:
                        await ws.send_json({"type": "error", "message": e.detail}); continue
                    tracker = pitch.PitchTracker(None)
                    ratios.clear()
                    plan = ENGINES.resolve(start_install=True)
                    session_engine = plan["engine"]
                    if session_engine == "seedvc" and TRAINER.busy():
                        session_engine = "freevc"
                    if plan.get("notice"):
                        await ws.send_json({"type": "notice", "message": plan["notice"]})
                    if session_engine == "seedvc":
                        await ws.send_json({"type": "status", "state": "loading",
                                            "message": "Loading Seed-VC on your GPU (about 20-60 s the first time)..."})
                        try:
                            await run_in_threadpool(ENGINES.warm)
                        except loadguard.LoadRefused as e:      # 1.4.8: not enough free memory: say so, do not load anyway
                            await ws.send_json({"type": "error", "message": str(e)}); continue
                        except Exception as e:  # noqa: BLE001
                            session_engine = "freevc"
                            await ws.send_json({"type": "notice", "message": f"Seed-VC could not start ({e}). Using FreeVC instead."})
                    cfg = ENGINES.settings.get()
                    live_mode = "phrase"
                    if cfg.get("live_mode", "stream") == "stream" and streamer is None:
                        why = await _start_stream(cfg)
                        if why is None:
                            live_mode = "stream"
                        else:
                            await ws.send_json({"type": "notice", "message": why})
                    elif streamer is not None:
                        live_mode = "stream"
                    if live_mode == "phrase" and session_engine == "freevc":
                        await ws.send_json({"type": "status", "message": vc_state["message"] if vc_state["status"] != "ready" else "Voice changer ready", "state": "loading"})
                        try:
                            await run_in_threadpool(ensure_vc)
                        except loadguard.LoadRefused as e:
                            await ws.send_json({"type": "error", "message": str(e)}); continue
                        except Exception as e:  # noqa: BLE001
                            await ws.send_json({"type": "error", "message": f"Voice-conversion model failed to load: {e}"}); continue
                    if live_mode == "phrase" and (task is None or task.done()):
                        task = asyncio.create_task(worker())
                    if not live_counted:
                        live_counted = True
                        ACTIVITY.live_enter()      # nothing is freed from under a running Live session
                    dmic = await run_in_threadpool(MIC.apply)     # Discord follows the system default microphone
                    await ws.send_json({"type": "ready", "voice_id": vid, "backend": router.backend,
                                        "engine": session_engine, "engine_label": seedvc_engine.ENGINE_LABELS[session_engine],
                                        "live_mode": live_mode,
                                        "packet_ms": live_stream.CLIENT_PACKET_MS if live_mode == "stream" else 100,
                                        "stream": streamer.geom.public() if streamer else None,
                                        "mode": ("Live (streaming: converts while you talk)" if live_mode == "stream"
                                                 else "Live (voice conversion, near-live, phrase by phrase)"),
                                        "discord_mic": {"ok": dmic.get("ok"), "message": dmic.get("message", "")}})
                elif data.get("type") == "preset":     # 1.4.6: change the streaming latency preset mid-session
                    pname = data.get("preset")
                    if streamer is not None and pname in live_stream.STREAM_PRESETS:
                        streamer.chosen = pname
                        streamer.apply_preset(pname)
                        await ws.send_json({"type": "preset", "preset": pname, "stream": streamer.geom.public()})
                elif data.get("type") == "voice":      # switch voice mid-session
                    try:
                        voice_ref_path = voice_ref(data.get("voice_id"))
                        vid = data.get("voice_id")
                        tracker.shift = None          # a different target voice: start the shift smoothing over
                        if streamer is not None:
                            try:
                                ck = TRAINER.active_checkpoint(vid)
                            except Exception:  # noqa: BLE001
                                ck = None
                            try:
                                tf0 = refprep.reference_f0(voice_ref_path)
                            except Exception:  # noqa: BLE001
                                tf0 = None
                            streamer.set_voice(refprep.prepared_ref(voice_ref_path), ck, tf0)
                        await ws.send_json({"type": "voice", "voice_id": data["voice_id"]})
                    except HTTPException as e:
                        await ws.send_json({"type": "error", "message": e.detail})
            elif msg.get("bytes") is not None and (task is not None or streamer is not None):
                raw16 = np.frombuffer(msg["bytes"], dtype="<i2")
                x = raw16.astype(np.float32) / 32768.0
                if LIVEFX.bypass:
                    # 1.4.3 bypass: the clean mic goes straight to the monitor and the virtual mic
                    if not was_bypass[0]:
                        was_bypass[0] = True
                        seg = PhraseSegmenter()       # a half-spoken phrase is dropped, not converted later
                        if streamer is not None:
                            streamer.flush()
                        await ws.send_json({"type": "fx", **LIVEFX.public()})
                    if streamer is not None:
                        router.play_stream(raw16.copy(), LIVE_IN_SR, jitter_s=0.04, chunk_id="bypass")
                    else:
                        router.play(raw16.copy(), LIVE_IN_SR, chunk_id="bypass")
                    lvl = float(np.sqrt(np.mean(x * x))) if len(x) else 0.0
                    await ws.send_json({"type": "level", "level": round(mic_sens.display_level(lvl), 3),
                                        "threshold": round(mic_sens.threshold_display(MICIN.threshold), 3),
                                        "speaking": False, "bypass": True})
                    continue
                if was_bypass[0]:
                    was_bypass[0] = False
                    if streamer is not None:
                        streamer.flush()
                    await ws.send_json({"type": "fx", **LIVEFX.public()})
                # 1.4.7: input gain + limiter run before the gate and the converter; settings can change mid-session
                x = MICIN.process(x)
                if streamer is not None:
                    streamer.conv.gate.set_threshold(MICIN.threshold)
                    streamer.push(x)
                    now = time.time()
                    if now - last_level[0] >= 0.1:     # 40 ms packets: ten level updates a second are plenty
                        last_level[0] = now
                        lvl = float(np.sqrt(np.mean(x * x))) if len(x) else 0.0
                        await ws.send_json({"type": "level", "level": round(mic_sens.display_level(lvl), 3),
                                            "threshold": round(mic_sens.threshold_display(MICIN.threshold), 3),
                                            "speaking": streamer.speaking})
                    continue
                seg.set_threshold(MICIN.threshold)
                phrases, level = seg.feed(x)
                await ws.send_json({"type": "level", "level": round(level, 3),
                                    "threshold": round(mic_sens.threshold_display(MICIN.threshold), 3),
                                    "speaking": seg.in_speech})
                for p in phrases:
                    await q.put(p)
    except WebSocketDisconnect:
        pass
    finally:
        if streamer is not None:
            st = streamer
            st.stop()
            def _end_stream():
                st.join(3.0)
                ENGINES.stream_stop()
            threading.Thread(target=_end_stream, daemon=True).start()
        if sender is not None:
            evq.put_nowait(None)
        if live_counted:
            ACTIVITY.live_exit()
            if not ACTIVITY.live_active():     # last Live session ended: give the user's own microphone back
                threading.Thread(target=_mic_restore_if_idle, daemon=True).start()
        if task:
            await q.put(None)
            try:
                await asyncio.wait_for(task, timeout=0.5)
            except Exception:  # noqa: BLE001
                task.cancel()



# ------------------------------------------------------------------ memory (1.4.1): idle unload, usage, free now
def _seedvc_worker():
    return ENGINES.worker


def _seedvc_busy() -> str | None:
    w = _seedvc_worker()
    if getattr(w, "busy", False):
        return "it is converting right now"
    if ACTIVITY.live_active():
        return "Live is running"
    if TRAINER.busy() or QUEUE.busy():
        return "a voice is training"
    return None


def _res_seedvc() -> mm.Resource:
    return mm.Resource(
        "seedvc", "Seed-VC voice engine",
        loaded=lambda: bool(getattr(_seedvc_worker(), "alive", lambda: False)()),
        idle_s=lambda: float(getattr(_seedvc_worker(), "idle_for", lambda: 0.0)()),
        busy_reason=_seedvc_busy,
        unload=lambda: bool(getattr(_seedvc_worker(), "stop_if_idle", lambda *_: False)(0.0)))


def _res_proc(name: str, label: str, proc: model_host.ModelProc, live_guard: bool) -> mm.Resource:
    def busy():
        if proc.busy:
            return "it is working right now"
        if live_guard and ACTIVITY.live_active():
            return "Live is running"
        return None
    return mm.Resource(name, label, loaded=proc.alive, idle_s=proc.idle_for, busy_reason=busy,
                       unload=lambda: proc.stop_if_idle(0.0))


RESOURCES = [_res_proc("xtts", "Text-to-speech model (XTTS)", XTTS, False),
             _res_proc("vc", "FreeVC voice changer", VC, True),
             _res_seedvc()]
DRIVE = driveinfo.DriveInfo(DATA, [APP_ROOT, DATA])      # is the app on a spinning hard disk? (one-time Settings tip)
for _r in RESOURCES:      # 1.4.8: the load gate unloads these (only when idle) to make room for another load
    GATE.register(_r.name, _r.loaded, _r.busy_reason, _r.unload)
REAPER = mm.IdleReaper(MEMSET, RESOURCES, after_free=mm.release_process_memory)
atexit.register(REAPER.stop)


# ------------------------------------------------------------------ preload (1.4.8)
PRELOAD_DELAY_S = 2.0          # let the window and the server come up first
PRELOAD_MIN_FREE_VRAM_MB = 1800  # Seed-VC streaming needs about 1.5 GB; with less free (a game is running) do not try


def _preload_work(report) -> dict:
    """What the background preload loads: the engine Live would use (Seed-VC, or FreeVC when Seed-VC is not set up)
    and the last-used voice's prepared reference. Same loaders as normal use, so the VRAM use is identical and a
    Live / Convert that starts meanwhile waits on this very load (Worker._lock / _vc_lock) instead of loading twice."""
    if ACTIVITY.live_active():
        raise preload_mod.Skip("Live is already running.")
    if TRAINER.busy() or QUEUE.busy():
        raise preload_mod.Skip("A voice is training, so the models are not preloaded.")
    if not ENGINES.gpu().get("present"):
        raise preload_mod.Skip("No NVIDIA graphics card found, so nothing is preloaded (models load when you use them).")
    plan = ENGINES.resolve(start_install=False)        # never starts an install
    loaded: list[str] = []
    # 1.4.8: a preload never waits and never squeezes the PC: skip when another model is loading or RAM is low
    other = GATE.loading()
    if other:
        raise preload_mod.Skip("Another model is loading right now, so the models are not preloaded (they load when you use them).")
    ram = GATE.ram_probe()
    if ram is not None and ram < loadguard.PRELOAD_MIN_FREE_RAM_MB:
        raise preload_mod.Skip(f"Free memory is low ({ram / 1024:.1f} GB), so the models are not preloaded (they load when you use them).")
    try:
        with GATE.nowait():
            return _preload_load(plan, report, loaded)
    except loadguard.LoadRefused as e:
        raise preload_mod.Skip(str(e)) from e


def _preload_load(plan: dict, report, loaded: list) -> dict:
    if plan["engine"] == "seedvc":
        g = mm.gpu_usage([os.getpid()])
        if g.get("available") and g.get("total_mb") is not None and g.get("used_mb") is not None \
                and g["total_mb"] - g["used_mb"] < PRELOAD_MIN_FREE_VRAM_MB:
            raise preload_mod.Skip("Not enough free graphics memory right now, so the models load when you start Live.")
        report("Loading Seed-VC on your GPU…")
        ENGINES.apply_device()
        ENGINES.worker.start()        # blocks on the worker lock if Live got there first; no failure counter is touched
        loaded.append("seedvc")
    else:
        report("Loading the voice changer…")
        ensure_vc()
        loaded.append("vc")
    vid = get_active()                 # the last voice the user picked
    if vid:
        report("Preparing your last voice…")
        try:
            ref = voice_ref(vid)
            refprep.prepared_ref(ref)
            refprep.reference_f0(ref)
        except Exception:  # noqa: BLE001  (the voice is prepared again when Live starts)
            pass
    return {"loaded": loaded, "voice": vid}


PRELOAD = preload_mod.Preloader(_preload_work, enabled=lambda: MEMSET.get()["preload_at_startup"])


def _preload_public() -> dict:
    d = PRELOAD.public()
    d["models_loaded"] = bool(any(r.loaded() for r in RESOURCES[1:]))   # Live models actually in memory right now
    return d


@app.get("/api/preload")
def preload_status():
    return _preload_public()


@app.post("/api/preload/run")
def preload_run():
    """'Load models now': preload again (also after an idle unload), even when startup preloading is switched off."""
    started = PRELOAD.start(force=True)
    return {"started": started, **_preload_public()}


def _memory_snapshot() -> dict:
    me = os.getpid()
    app = mm.process_memory(me, children=False)  # the model processes are listed (and counted) separately
    pids = list(app.get("pids") or [me])
    parts = []
    total = app["mb"] or 0.0
    w = _seedvc_worker()
    wpid = getattr(getattr(w, "proc", None), "pid", None)
    for r, proc_pid, inproc in ((RESOURCES[0], XTTS.pid, FROZEN), (RESOURCES[1], VC.pid, FROZEN), (RESOURCES[2], wpid, False)):
        loaded = bool(r.loaded())
        mb = None
        if loaded and proc_pid and not inproc:
            pm = mm.process_memory(proc_pid)
            mb = pm["mb"]
            pids += pm["pids"]
            total += mb or 0.0
        parts.append({"name": r.name, "label": r.label, "loaded": loaded, "mb": mb, "in_app": bool(inproc and loaded),
                      "idle_s": round(r.idle_s(), 1) if loaded else None, "busy": r.busy_reason() if loaded else None})
    gpu = mm.gpu_usage(pids)
    return {"settings": MEMSET.public(), "app_mb": app["mb"], "total_mb": round(total, 1), "parts": parts, "gpu": gpu,
            "live_sessions": ACTIVITY.live_sessions, "training": bool(TRAINER.busy()),
            "gate": GATE.public(), "drive": DRIVE.public(),
            "events": [{"resource": e["resource"], "why": e["why"], "ago_s": round(time.time() - e["t"])} for e in REAPER.events[-5:]]}


@app.get("/api/memory")
def memory_status():
    return _memory_snapshot()


class MemorySettingsReq(BaseModel):
    free_when_idle: bool | None = None
    idle_minutes: int | None = None
    preload_at_startup: bool | None = None


@app.post("/api/memory/settings")
def memory_settings(req: MemorySettingsReq):
    try:
        MEMSET.update(req.model_dump(exclude_none=True))
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return _memory_snapshot()


@app.post("/api/drive/dismiss")
def drive_tip_dismiss():
    return DRIVE.dismiss()


@app.post("/api/memory/free")
def memory_free():
    res = REAPER.free_now()
    return {**res, "memory": _memory_snapshot()}


# ------------------------------------------------------------------ voice engine (Seed-VC / FreeVC)
class EngineSettingsReq(BaseModel):
    engine: str


@app.get("/api/engine")
def engine_status():
    return {**ENGINES.public(), "frozen": FROZEN, "freevc": vc_state}


@app.post("/api/engine/settings")
def engine_settings(req: EngineSettingsReq):
    if req.engine not in seedvc_engine.ENGINE_CHOICES:
        raise HTTPException(400, "Engine must be auto, seedvc or freevc.")
    ENGINES.set_preference(req.engine)
    if req.engine == "seedvc":  # an explicit choice starts the one-time install right away
        ENGINES.resolve(start_install=True)
    return engine_status()


@app.post("/api/engine/install")
def engine_install():
    """Start (or retry) the one-time Seed-VC install, and clear a previous runtime failure."""
    if FROZEN:
        raise HTTPException(400, "Seed-VC needs the folder version of the app (run.bat).")
    if not ENGINES.gpu().get("present"):
        raise HTTPException(400, "Seed-VC needs an NVIDIA graphics card, and none was found.")
    ENGINES.retry()
    return engine_status()


class VoiceSettingsReq(BaseModel):
    pitch_mode: str | None = None
    pitch_manual: float | None = None
    live_quality: str | None = None
    test_quality: str | None = None
    live_ref: str | None = None
    device: str | None = None
    tier: str | None = None
    live_mode: str | None = None        # 1.4.6: "stream" | "phrase"
    stream_preset: str | None = None    # 1.4.6: "low" | "balanced" | "smooth"
    mic_boost_db: float | None = None   # 1.4.6: virtual-mic boost (dB)
    vmic_normalize: bool | None = None  # 1.4.6: loudness-normalise the virtual mic
    comfort_noise: bool | None = None   # 1.4.6: very quiet noise floor on the virtual mic (off by default)
    input_gain_db: float | None = None  # 1.4.7: real-mic gain before VAD / conversion (0..+24 dB)
    vad_threshold: float | None = None  # 1.4.7: energy-gate RMS; lower = more sensitive
    noise_suppression: bool | None = None
    auto_gain_control: bool | None = None
    echo_cancellation: bool | None = None


def _apply_vmic_settings() -> None:
    """Push the virtual-mic loudness settings (saved with the voice settings) to the audio router."""
    try:
        c = ENGINES.settings.get()
        router.set_vmic(boost_db=c.get("mic_boost_db", 0.0), normalize=c.get("vmic_normalize", True),
                        comfort_noise=c.get("comfort_noise", False))
    except Exception:  # noqa: BLE001
        pass


def _apply_mic_settings() -> None:
    """Push input gain / voice-detection threshold so a running Live session picks them up on the next packet."""
    try:
        MICIN.apply_dict(ENGINES.settings.get())
    except Exception:  # noqa: BLE001
        pass


_apply_vmic_settings()
_apply_mic_settings()


class MicCalibrateReq(BaseModel):
    """Two 16 kHz recordings (quiet, then talking) as little-endian int16 PCM, base64-encoded."""
    silence: str
    speech: str
    sr: int = 16000


def _pcm16_from_b64(s: str, sr: int = 16000) -> np.ndarray:
    import base64
    try:
        raw = base64.b64decode(s)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, "Could not read the calibration recording.") from e
    if len(raw) < 2:
        raise HTTPException(400, "The calibration recording was empty.")
    return mic_sens.decode_int16(raw, sr)


@app.post("/api/mic-calibrate")
def mic_calibrate(req: MicCalibrateReq):
    """Listen to ~3 s of silence and ~3 s of talking, then save a matching input gain and detection threshold."""
    if req.sr <= 0 or req.sr > 96000:
        raise HTTPException(400, "Invalid sample rate.")
    result = mic_sens.calibrate(_pcm16_from_b64(req.silence, req.sr), _pcm16_from_b64(req.speech, req.sr))
    if result.get("ok"):
        try:
            ENGINES.settings.update({"input_gain_db": result["input_gain_db"], "vad_threshold": result["vad_threshold"]})
        except ValueError as e:
            raise HTTPException(400, str(e))
        _apply_mic_settings()
        result = {**result, **ENGINES.settings.public()}
    return result


@app.get("/api/voice-settings")
def voice_settings_get():
    return ENGINES.settings.public()


@app.post("/api/voice-settings")
def voice_settings_post(req: VoiceSettingsReq):
    """Pitch, quality, streaming and mic-sensitivity settings. Gain and the voice-detection threshold take effect on the next live packet, without restarting Live."""
    try:
        ENGINES.settings.update(req.model_dump(exclude_none=True))
    except ValueError as e:
        raise HTTPException(400, str(e))
    _apply_vmic_settings()
    _apply_mic_settings()
    try:
        ENGINES.apply_device()  # a new device restarts the warm worker on the next phrase
    except Exception:  # noqa: BLE001
        pass
    return ENGINES.settings.public()


# ------------------------------------------------------------------ 1.4.0: Settings - device and GPU tier
@app.get("/api/devices")
def devices_get():
    try:
        g = ENGINES.gpu()
    except Exception as e:  # noqa: BLE001
        g = {"present": False, "gpus": [], "error": str(e)}
    amd = amd_gpu.cached() if amd_gpu._cache is not None else None
    if amd is None:   # 1.4.3: AMD detection runs once in the background (PowerShell can take a few seconds)
        threading.Thread(target=amd_gpu.cached, daemon=True, name="pv-amd-detect").start()
    devs = seedvc_engine.device_choices(g)
    devs = devs[:-1] + amd_gpu.device_entries(amd) + devs[-1:]
    return {"devices": devs, "amd": amd, "amd_notice": amd_gpu.notice(amd, bool(g.get("present"))),
            "selected": ENGINES.settings.get().get("device", "auto"),
            "pick": ENGINES._pub_pick(), "tier": ENGINES.tier(),
            "tiers": {k: dict(seedvc_engine.TIERS[k]) for k in seedvc_engine.TIER_ORDER},
            "detect_error": g.get("error"), "worker": ENGINES.worker.public()}


@app.post("/api/devices/apply-tier")
def devices_apply_tier():
    """Apply the tier's recommended live quality and reference length."""
    t = ENGINES.tier()
    ch = {"live_quality": t["live_quality"], "live_ref": t["live_ref"]}
    if t.get("stream_preset"):
        ch["stream_preset"] = t["stream_preset"]
    ENGINES.settings.update(ch)
    return ENGINES.settings.public()


# ------------------------------------------------------------------ 1.4.0: Export voice (Chatterbox and others)
EXPORTS: dict[str, Path] = {}   # zips made this session (the only ones the download endpoint serves)


def default_export_folder() -> Path:
    d = Path.home() / "Downloads"
    if d.is_dir():
        return d
    d = DATA / "exports"
    d.mkdir(parents=True, exist_ok=True)
    return d


class ExportReq(BaseModel):
    include_model: bool = False
    folder: str | None = None


@app.get("/api/export/folder")
def export_folder():
    return {"folder": str(default_export_folder())}


@app.post("/api/voices/{vid}/export")
def voice_export(vid: str, req: ExportReq):
    ref = voice_ref(vid)
    meta = _read_meta(vid) or {"id": vid, "name": vid}
    folder = Path(req.folder).expanduser() if req.folder and req.folder.strip() else default_export_folder()
    if not folder.is_absolute() or not folder.is_dir():
        raise HTTPException(400, "That folder doesn't exist. Choose an existing folder (for example your Downloads folder).")
    model_dir = TRAINER.mdir(vid)
    if req.include_model and TRAINER.model_info(vid) is None:
        raise HTTPException(400, "This voice has no trained Seed-VC model to include.")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = folder / f"PhantomVoices-{exporter.safe_name(meta.get('name'))}-{stamp}.zip"
    try:
        res = exporter.build_export(meta, ref.parent, out, updater.read_version(_version_root()), model_dir=model_dir,
                                    include_model=req.include_model, hf_cache=ENGINES.p.hf, commit=seedvc_engine.SEEDVC_COMMIT)
    except OSError as e:
        raise HTTPException(500, f"Could not write the export: {e}")
    EXPORTS[res["name"]] = Path(res["path"])
    return {**res, "url": f"/api/exports/{res['name']}", "folder": str(folder)}


@app.get("/api/exports/{name}")
def export_download(name: str):
    p = EXPORTS.get(name)
    if not p or not p.is_file():
        raise HTTPException(404, "Export not found. Export the voice again.")
    return FileResponse(p, media_type="application/zip", filename=name)


@app.post("/api/exports/{name}/reveal")
def export_reveal(name: str, request: Request):
    p = EXPORTS.get(name)
    if not p or not p.is_file():
        raise HTTPException(404, "Export not found.")
    if not _client_is_local(request):
        raise HTTPException(403, "Only from this computer.")
    try:
        if os.name == "nt":
            subprocess.Popen(["explorer", "/select,", str(p)], **seedvc_engine._popen_kw())
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p.parent)])
    except OSError as e:
        raise HTTPException(500, f"Could not open the folder: {e}")
    return {"ok": True}


# ------------------------------------------------------------------ 1.4.0: Train this voice
MAX_TRAIN_CLIP_S = 10 * 60


class TrainStartReq(BaseModel):
    preset: str = trainer.DEFAULT_PRESET
    resume: bool = False


class TrainedUseReq(BaseModel):
    use: bool


@app.get("/api/training")
def training_summary():
    return {**TRAINER.summary(), "voices": {m["id"]: TRAINER.public(m["id"]) for m in list_voices()}}


@app.get("/api/voices/{vid}/training")
def training_get(vid: str):
    voice_ref(vid)
    j = QUEUE._active_for(vid)
    pos = None
    if j and j["status"] == "queued":
        pos = [x["id"] for x in QUEUE._jobs if x["status"] == "queued"].index(j["id"]) + 1
    return {**TRAINER.public(vid), **TRAINER.summary(), "queued": ({"id": j["id"], "status": j["status"], "position": pos} if j else None),
            "queue_size": sum(1 for x in QUEUE._jobs if x["status"] in ("queued", "running"))}


@app.post("/api/voices/{vid}/training/start")
def training_start(vid: str, req: TrainStartReq):
    voice_ref(vid)
    if QUEUE._active_for(vid):
        raise HTTPException(409, "This voice is already in the training queue. Remove it from the queue first, or wait for its turn.")
    try:
        TRAINER.start(vid, req.preset, resume=req.resume)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return training_get(vid)


@app.post("/api/voices/{vid}/training/cancel")
def training_cancel(vid: str):
    voice_ref(vid)
    TRAINER.cancel(vid)
    return training_get(vid)


@app.post("/api/voices/{vid}/training/discard")
def training_discard(vid: str):
    voice_ref(vid)
    try:
        TRAINER.discard_progress(vid)
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return training_get(vid)


@app.post("/api/voices/{vid}/training/clips")
async def training_clip_add(vid: str, file: UploadFile = File(...)):
    """Add an extra audio (or video) clip of this character for training: mono 22.05 kHz, up to 10 minutes."""
    voice_ref(vid)
    if not ffmpeg_ok():
        raise HTTPException(500, FFMPEG_MISSING)
    ext = Path(file.filename or "").suffix.lower()
    if ext not in AUDIO_EXTS | VIDEO_EXTS:
        raise HTTPException(400, f"Unsupported file type '{ext or '(none)'}'.")
    cleanup_old(TMP)
    tag = uuid.uuid4().hex[:12]
    src = TMP / f"{tag}_trainsrc{ext}"
    dest = TMP / f"{tag}_train.wav"
    size = 0
    with src.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_MB * 1024 * 1024:
                out.close(); src.unlink(missing_ok=True)
                raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB.")
            out.write(chunk)

    def work():
        try:
            info = probe(src)
            if not info["has_audio"]:
                raise HTTPException(400, "No audio was found in this file.")
            r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-map", "0:a:0", "-t", str(MAX_TRAIN_CLIP_S),
                                "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(dest)], capture_output=True, text=True)
            if r.returncode != 0 or not dest.exists():
                raise HTTPException(400, "Audio extraction failed: " + (r.stderr.strip().splitlines() or ["unknown ffmpeg error"])[-1])
            if wav_duration(dest) < 1.0:
                raise HTTPException(400, "That clip is shorter than 1 second.")
            try:
                return TRAINER.add_clip(vid, dest, file.filename)
            except ValueError as e:
                raise HTTPException(400, str(e))
        finally:
            src.unlink(missing_ok=True)
            dest.unlink(missing_ok=True)
    clip = await run_in_threadpool(work)
    return {"clip": clip, **training_get(vid)}


@app.delete("/api/voices/{vid}/training/clips/{cid}")
def training_clip_delete(vid: str, cid: str):
    voice_ref(vid)
    if not TRAINER.delete_clip(vid, cid):
        raise HTTPException(404, "Clip not found.")
    return training_get(vid)


@app.post("/api/voices/{vid}/trained")
def trained_use(vid: str, req: TrainedUseReq):
    voice_ref(vid)
    if TRAINER.set_use(vid, req.use) is None:
        raise HTTPException(404, "This voice has no trained model.")
    return training_get(vid)


@app.delete("/api/voices/{vid}/trained")
def trained_delete(vid: str):
    voice_ref(vid)
    if not TRAINER.delete_model(vid):
        raise HTTPException(404, "This voice has no trained model.")
    return training_get(vid)


# ------------------------------------------------------------------ 1.4.2: training queue
class QueueAddReq(BaseModel):
    voice: str
    preset: str = trainer.DEFAULT_PRESET
    resume: bool = False


class QueueAllReq(BaseModel):
    preset: str = trainer.DEFAULT_PRESET
    voices: list[str] | None = None


class QueueMoveReq(BaseModel):
    direction: str


class QueueRequeueReq(BaseModel):
    resume: bool | None = None


class QueueSettingsReq(BaseModel):
    auto_run: bool | None = None
    pause_when_live: bool | None = None


def _queue_view() -> dict:
    return QUEUE.public()


@app.get("/api/training/queue")
def queue_get():
    return _queue_view()


@app.get("/api/training/queue/untrained")
def queue_untrained():
    """The voices 'Queue all voices that aren't trained' would add (for the confirmation)."""
    return {"voices": QUEUE.untrained_voices([m["id"] for m in list_voices()])}


@app.post("/api/training/queue/add")
def queue_add(req: QueueAddReq):
    voice_ref(req.voice)
    try:
        QUEUE.add(req.voice, req.preset, resume=req.resume)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(409 if "already" in str(e) else 400, str(e))
    return _queue_view()


@app.post("/api/training/queue/add-untrained")
def queue_add_untrained(req: QueueAllReq):
    ids = [m["id"] for m in list_voices()]
    if req.voices is not None:
        ids = [v for v in ids if v in set(req.voices)]
    try:
        res = QUEUE.add_untrained(ids, req.preset)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {**_queue_view(), "added": len(res["added"]), "skipped": res["skipped"]}


@app.post("/api/training/queue/{jid}/move")
def queue_move(jid: str, req: QueueMoveReq):
    try:
        moved = QUEUE.move(jid, req.direction)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if QUEUE._job(jid) is None:
        raise HTTPException(404, "That job is not in the queue.")
    return {**_queue_view(), "moved": moved}


@app.post("/api/training/queue/{jid}/cancel")
def queue_cancel(jid: str):
    if QUEUE.cancel(jid) is None:
        raise HTTPException(404, "That job is not in the queue.")
    return _queue_view()


@app.post("/api/training/queue/{jid}/requeue")
def queue_requeue(jid: str, req: QueueRequeueReq):
    try:
        j = QUEUE.requeue(jid, req.resume)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(409, str(e))
    if j is None:
        raise HTTPException(404, "That job is not in the queue.")
    return _queue_view()


@app.delete("/api/training/queue/{jid}")
def queue_remove(jid: str):
    try:
        if not QUEUE.remove(jid):
            raise HTTPException(404, "That job is not in the queue.")
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return _queue_view()


@app.post("/api/training/queue/clear-finished")
def queue_clear_finished():
    n = QUEUE.clear_finished()
    return {**_queue_view(), "cleared": n}


@app.post("/api/training/queue/settings")
def queue_settings(req: QueueSettingsReq):
    try:
        QUEUE.update_settings(req.model_dump(exclude_none=True))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return _queue_view()


@app.post("/api/training/queue/pause")
def queue_pause():
    QUEUE.pause()
    return _queue_view()


@app.post("/api/training/queue/resume")
def queue_resume():
    QUEUE.resume()
    return _queue_view()


# ------------------------------------------------------------------ 1.4.2: Library (stored sources and clips, per voice)
class LibPatchReq(BaseModel):
    name: str | None = None
    note: str | None = None
    train: bool | None = None


class LibMoveReq(BaseModel):
    voice: str


class LibWindowReq(BaseModel):
    start: float = 0.0


class ClipFromLibReq(BaseModel):
    item_id: str


class AudioTrainReq(BaseModel):
    train: bool


def _lib_item_view(it: dict, voices: dict[str, dict], queued: dict[str, int]) -> dict:
    out = LIB._public(it)
    v = voices.get(it["voice"])
    out.pop("sha1", None)
    out["voice_name"] = v["name"] if v else (LIB.voice_name(it["voice"]) or "Deleted voice")
    out["voice_exists"] = v is not None
    out["current_sample"] = bool(it.get("external"))
    out["linked_sample"] = bool(v and v.get("source_item") == it["id"])
    out["in_queue"] = queued.get(it["id"], 0)
    out["url"] = it.get("url")
    return out


@app.get("/api/library")
def library_list():
    voices = {m["id"]: m for m in list_voices()}
    queued: dict[str, int] = {}
    for j in QUEUE._jobs:
        if j["status"] in ("queued", "running"):
            for e in j.get("plan") or []:
                queued[e.get("id")] = queued.get(e.get("id"), 0) + 1
    items = [_lib_item_view(i, voices, queued) for i in LIB.items()]
    usage = LIB.usage()
    return {"items": items, "voices": [{"id": m["id"], "name": m["name"], "source_item": m.get("source_item"),
                        "avatar_url": _public(m).get("avatar_url")} for m in voices.values()],
            "usage": usage, "folder": str(LIB.root), "sample_seconds": MAX_SAMPLE_SECONDS}


def _lib_item(iid: str) -> dict:
    it = LIB.get(iid) if isinstance(iid, str) and iid.isalnum() else None
    if not it:
        raise HTTPException(404, "That library item was not found.")
    return it


@app.patch("/api/library/{iid}")
def library_patch(iid: str, req: LibPatchReq):
    it = _lib_item(iid)
    if req.name is not None and not req.name.strip():
        raise HTTPException(400, "The name cannot be empty.")
    LIB.update(iid, name=req.name, note=req.note, train=req.train if it.get("role") != "sample" else None)
    return library_list()


@app.get("/api/library/{iid}/audio")
def library_audio(iid: str):
    it = _lib_item(iid)
    p = LIB.abs_path(it)
    if not p.is_file():
        raise HTTPException(404, "The audio file for this item is missing.")
    return FileResponse(p, media_type="audio/wav")


@app.post("/api/library/{iid}/move")
def library_move(iid: str, req: LibMoveReq):
    it = _lib_item(iid)
    meta = _read_meta(valid_id(req.voice))
    if not meta or not (VOICES / req.voice / "ref.wav").exists():
        raise HTTPException(404, "That voice was not found.")
    try:
        old = _read_meta(it["voice"]) if it.get("voice") else None
        LIB.move(iid, req.voice, meta["name"])
        if old and old.get("source_item") == iid:      # it is no longer the source behind the old voice's sample
            old.pop("source_item", None); old.pop("source_window", None)
            _write_json(VOICES / it["voice"] / "meta.json", old)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return library_list()


@app.post("/api/library/{iid}/use-window")
def library_use_window(iid: str, req: LibWindowReq):
    """Re-cut the voice's 30 s sample from a chosen start time of the stored file. The old sample is kept once as
    ref.previous.wav next to it."""
    import soundfile as sf
    it = _lib_item(iid)
    vid = it["voice"]
    if it.get("external"):
        raise HTTPException(400, "This is already the voice's own sample.")
    if not (VOICES / vid / "ref.wav").exists():
        raise HTTPException(404, "This item's voice no longer exists. Move the item to another voice first.")
    if TRAINER.busy() == vid or QUEUE.busy() == vid:
        raise HTTPException(409, "This voice is training. Wait for it to finish or cancel it first.")
    if not LIB.abs_path(it).is_file():
        raise HTTPException(404, "The audio file for this item is missing.")
    try:
        y, sr, s, e = LIB.cut_window(iid, req.start, MAX_SAMPLE_SECONDS)
    except Exception as ex:  # noqa: BLE001
        raise HTTPException(400, f"Could not read that part of the file: {ex}")
    if e - s < MIN_SAMPLE_SECONDS:
        raise HTTPException(400, f"That window is only {e - s:.1f} s long. Choose an earlier start time.")
    d = VOICES / vid
    tmp = d / "ref.new.wav"
    sf.write(str(tmp), y, sr, subtype="PCM_16")
    with _cat_lock:
        try:
            shutil.copy2(d / "ref.wav", d / "ref.previous.wav")
        except OSError:
            pass
        os.replace(tmp, d / "ref.wav")
        for f in ("ref_prepared.wav", "ref_prepared.json"):
            (d / f).unlink(missing_ok=True)
        m = _read_meta(vid) or {"id": vid}
        m.update({"duration": round(e - s, 2), "source_item": iid, "source_window": {"start": round(s, 2), "end": round(e, 2)},
                  "source_duration": round(float(it.get("duration") or 0), 2),
                  "trimmed": float(it.get("duration") or 0) > MAX_SAMPLE_SECONDS + 0.5})
        _write_json(d / "meta.json", m)
    for other in LIB.items(voice=vid):
        if other["id"] != iid and other.get("role") == "source" and other.get("window"):
            LIB.update(other["id"], window=None)
    LIB.update(iid, window={"start": round(s, 2), "end": round(e, 2)})
    return {**library_list(), "start": round(s, 2), "end": round(e, 2)}


@app.post("/api/library/{iid}/export")
def library_export(iid: str):
    it = _lib_item(iid)
    p = LIB.abs_path(it)
    if not p.is_file():
        raise HTTPException(404, "The audio file for this item is missing.")
    folder = default_export_folder()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"PhantomVoices-{library_mod.safe_filename(LIB.voice_name(it['voice']) or 'voice')}-{library_mod.safe_filename(it.get('name') or 'clip')}-{stamp}.wav"
    out = folder / name
    try:
        shutil.copy2(p, out)
    except OSError as e:
        raise HTTPException(500, f"Could not write the export: {e}")
    EXPORTS[name] = out
    return {"name": name, "path": str(out), "folder": str(folder), "size": out.stat().st_size}


@app.delete("/api/library/{iid}")
def library_delete(iid: str):
    it = _lib_item(iid)
    if it.get("external"):
        raise HTTPException(400, "This is the voice's current sample, so it can't be deleted here. Delete the voice if you want it gone.")
    vid = it["voice"]
    m = _read_meta(vid) if (VOICES / vid).exists() else None
    LIB.delete(iid)
    if m and m.get("source_item") == iid:     # the voice's own 30 s sample stays; only the link to the full source goes
        m.pop("source_item", None); m.pop("source_window", None)
        _write_json(VOICES / vid / "meta.json", m)
    return library_list()


@app.post("/api/voices/{vid}/training/clips/from-library")
def training_clip_from_library(vid: str, req: ClipFromLibReq):
    """'Pick from the Library': add an existing library item as extra training audio for this voice."""
    voice_ref(vid)
    try:
        clip = TRAINER.add_library_clip(vid, req.item_id)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"clip": clip, **training_get(vid)}


@app.post("/api/voices/{vid}/training/audio/{cid}")
def training_audio_toggle(vid: str, cid: str, req: AudioTrainReq):
    """Include or leave out one stored clip (or the linked source) in this voice's training."""
    voice_ref(vid)
    if not TRAINER.set_clip_train(vid, cid, req.train):
        raise HTTPException(404, "That clip was not found.")
    return training_get(vid)


# ------------------------------------------------------------------ 1.4.2: window frame
class WindowReq(BaseModel):
    custom_frame: bool


@app.get("/api/window")
def window_get():
    return windowframe.public(DATA)


@app.post("/api/window")
def window_set(req: WindowReq):
    windowframe.save_settings(DATA, {"custom_frame": bool(req.custom_frame), "pending": None})
    return {**windowframe.public(DATA), "restart_needed": True}


@app.get("/api/engine/log")
def engine_log(which: str = "install"):
    p = ENGINES.p.worker_log if which == "worker" else ENGINES.p.install_log
    return {"path": str(p), "text": seedvc_engine.tail(p, 300)}


def _engine_bg_detect():
    try:
        ENGINES.gpu()
    except Exception:  # noqa: BLE001
        pass
    try:
        amd_gpu.cached()
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------------ 1.4.3: portable voices (.pvoice) and the sync folder
BUNDLES: dict[str, Path] = {}          # .pvoice files made this session (the only ones the download endpoint serves)
IMPORTS: dict[str, dict] = {}          # uploaded bundles waiting for a clash answer: token -> {"path", "at"}
_import_lock = threading.Lock()


def _voices_for_portability() -> list[dict]:
    out = []
    for m in list_voices():
        try:
            info = TRAINER.model_info(m["id"])
        except Exception:  # noqa: BLE001
            info = None
        out.append({**m, "trained": bool(info)})
    return out


def _app_version() -> str:
    return updater.read_version(_version_root())


def _export_bundle(vid: str, folder: Path, include_model: bool = True, include_library: bool = True) -> dict:
    meta = _read_meta(vid) or {"id": vid, "name": vid}
    out = Path(folder) / portability.bundle_filename(meta.get("name") or vid, vid)
    res = portability.export_voice(DATA, vid, out, _app_version(), library=LIB, include_model=include_model,
                                   include_library=include_library)
    BUNDLES[res["name"]] = Path(res["path"])
    return res


def _set_aside_voice(vid: str) -> None:
    """Before an import replaces a voice, keep a complete copy of the old one in data/import-backups/."""
    with _cat_lock:
        if _read_meta(vid) is None:
            return
        bdir = DATA / "import-backups"
        bdir.mkdir(parents=True, exist_ok=True)
        meta = _read_meta(vid) or {}
        out = bdir / f"{portability.safe_name(meta.get('name') or vid)}-{vid[:6]}-{datetime.now().strftime('%Y%m%d-%H%M%S')}{portability.EXT}"
        portability.export_voice(DATA, vid, out, _app_version(), library=LIB)
        voices_delete(vid, delete_library=True)


class BundleExportReq(BaseModel):
    target: str = "folder"            # "folder" | "sync"
    folder: str | None = None
    include_model: bool = True
    include_library: bool = True


@app.post("/api/voices/{vid}/bundle")
def voice_bundle_export(vid: str, req: BundleExportReq):
    """Export voice: one .pvoice file with the trained model, sample, Library clips and settings."""
    voice_ref(vid)
    if req.target == "sync":
        s = portability.load_sync(DATA)
        if not s["folder"]:
            raise HTTPException(400, "Choose a sync folder in Settings first (Voices & sync).")
        try:
            folder = portability.check_sync_folder(s["folder"], DATA)
        except ValueError as e:
            raise HTTPException(400, str(e))
    else:
        folder = Path(req.folder).expanduser() if req.folder and req.folder.strip() else default_export_folder()
        if not folder.is_absolute() or not folder.is_dir():
            raise HTTPException(400, "That folder doesn't exist. Choose an existing folder (for example your Downloads folder).")
    try:
        res = _export_bundle(vid, folder, req.include_model, req.include_library)
    except portability.BundleError as e:
        raise HTTPException(400, str(e))
    except OSError as e:
        raise HTTPException(500, f"Could not write the voice file: {e}")
    return {**res, "folder": str(folder), "url": f"/api/bundles/{res['name']}", "target": req.target}


@app.get("/api/bundles/{name}")
def bundle_download(name: str):
    p = BUNDLES.get(name)
    if not p or not p.is_file():
        raise HTTPException(404, "Voice file not found. Export the voice again.")
    return FileResponse(p, media_type="application/octet-stream", filename=name)


@app.post("/api/bundles/{name}/reveal")
def bundle_reveal(name: str, request: Request):
    p = BUNDLES.get(name)
    if not p or not p.is_file():
        raise HTTPException(404, "Voice file not found.")
    EXPORTS[name] = p
    return export_reveal(name, request)


def _do_import(path: Path, on_clash: str, new_name: str | None = None) -> dict:
    with _import_lock, _cat_lock:
        try:
            man = portability.validate(path)
            res = portability.import_voice(path, DATA, library=LIB, existing=list_voices(), on_clash=on_clash,
                                           new_name=new_name, remove_voice=_set_aside_voice, validated=man)
        except portability.BundleError as e:
            raise HTTPException(400, str(e))
        if res["status"] == "imported":
            LIB.reload()
            set_active(res["voice"]["id"])
            res["voice"] = _public(res["voice"])
        return res


def _cleanup_imports(max_age: float = 3600) -> None:
    now = time.time()
    for tok, rec in list(IMPORTS.items()):
        if now - rec["at"] > max_age:
            IMPORTS.pop(tok, None)
            try:
                Path(rec["path"]).unlink()
            except OSError:
                pass


@app.post("/api/bundles/import")
async def bundle_import_upload(file: UploadFile = File(...), on_clash: str = Form("ask")):
    """Import voice from an uploaded .pvoice file. A name/voice clash returns status 'clash' and a token to answer with."""
    _cleanup_imports()
    if on_clash not in ("ask", "rename", "overwrite"):
        raise HTTPException(400, "on_clash must be ask, rename or overwrite.")
    tok = uuid.uuid4().hex[:16]
    dest = TMP / f"import-{tok}{portability.EXT}"
    size = 0
    with open(dest, "wb") as out:
        while True:
            chunk = await file.read(1 << 20)
            if not chunk:
                break
            size += len(chunk)
            if size > portability.MAX_TOTAL_BYTES:
                out.close(); dest.unlink(missing_ok=True)
                raise HTTPException(413, "That file is too large to be a voice file.")
            out.write(chunk)
    try:
        res = await run_in_threadpool(_do_import, dest, on_clash)
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise
    if res["status"] == "clash":
        IMPORTS[tok] = {"path": str(dest), "at": time.time()}
        res["token"] = tok
    else:
        dest.unlink(missing_ok=True)
    return res


class ImportAnswerReq(BaseModel):
    on_clash: str
    name: str | None = None


@app.post("/api/bundles/import/{token}")
def bundle_import_answer(token: str, req: ImportAnswerReq):
    rec = IMPORTS.get(token)
    if not rec or not Path(rec["path"]).is_file():
        raise HTTPException(404, "That import has expired. Choose the file again.")
    if req.on_clash not in ("rename", "overwrite", "cancel"):
        raise HTTPException(400, "Choose Keep both or Replace.")
    if req.on_clash == "cancel":
        IMPORTS.pop(token, None)
        Path(rec["path"]).unlink(missing_ok=True)
        return {"status": "cancelled"}
    res = _do_import(Path(rec["path"]), req.on_clash, clean_name(req.name) if req.name else None)
    IMPORTS.pop(token, None)
    Path(rec["path"]).unlink(missing_ok=True)
    return res


class SyncSettingsReq(BaseModel):
    folder: str | None = None
    auto_scan: bool | None = None
    scan_minutes: int | None = None
    include_model: bool | None = None
    include_library: bool | None = None


@app.get("/api/sync")
def sync_get():
    return {**portability.load_sync(DATA), "last": SYNC.last}


@app.post("/api/sync")
def sync_set(req: SyncSettingsReq):
    try:
        s = portability.save_sync(DATA, req.model_dump(exclude_none=True))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {**s, "scan": sync_scan()}


@app.get("/api/sync/scan")
def sync_scan():
    s = portability.load_sync(DATA)
    return SYNC.scan(s["folder"], DATA, list_voices(), library=LIB)


class SyncImportReq(BaseModel):
    file: str
    on_clash: str = "ask"


def _sync_file(name: str) -> Path:
    s = portability.load_sync(DATA)
    if not s["folder"]:
        raise HTTPException(400, "No sync folder is set.")
    if not isinstance(name, str) or "/" in name or "\\" in name or name.startswith(".") or not name.lower().endswith(portability.EXT):
        raise HTTPException(400, "Invalid file name.")
    p = Path(s["folder"]) / name
    if not p.is_file():
        raise HTTPException(404, "That file is no longer in the sync folder.")
    return p


@app.post("/api/sync/import")
def sync_import(req: SyncImportReq):
    p = _sync_file(req.file)
    if req.on_clash not in ("ask", "rename", "overwrite"):
        raise HTTPException(400, "on_clash must be ask, rename or overwrite.")
    # copy out of the sync folder first, so a sync client rewriting the file mid-import can't mix two versions
    tmp = TMP / f"sync-{uuid.uuid4().hex[:8]}{portability.EXT}"
    shutil.copy2(p, tmp)
    try:
        res = _do_import(tmp, req.on_clash)
    finally:
        tmp.unlink(missing_ok=True)
    res["scan"] = sync_scan()
    return res


@app.post("/api/sync/export-all")
def sync_export_all():
    s = portability.load_sync(DATA)
    try:
        folder = portability.check_sync_folder(s["folder"], DATA)
    except ValueError as e:
        raise HTTPException(400, str(e))
    done, errors = [], []
    for m in list_voices():
        try:
            done.append(_export_bundle(m["id"], folder, s["include_model"], s["include_library"])["name"])
        except Exception as e:  # noqa: BLE001
            errors.append(f"{m.get('name')}: {e}")
    return {"exported": done, "errors": errors, "scan": sync_scan()}


# ------------------------------------------------------------------ 1.4.3: live effect on/off + global hotkey
class FxReq(BaseModel):
    enabled: bool | None = None
    toggle: bool = False


@app.get("/api/livefx")
def livefx_get():
    return HOTKEY.public()


@app.post("/api/livefx")
def livefx_set(req: FxReq):
    if req.toggle:
        LIVEFX.toggle(source="app", beep=False)
    elif req.enabled is not None:
        LIVEFX.set(req.enabled, source="app", beep=False)
    return HOTKEY.public()


class HotkeyReq(BaseModel):
    binding: str | None = None
    clear: bool = False
    enabled: bool | None = None
    beep: bool | None = None


@app.post("/api/hotkey")
def hotkey_set(req: HotkeyReq):
    ch: dict = {}
    if req.clear:
        ch["binding"] = ""
    elif req.binding is not None:
        ch["binding"] = req.binding
    if req.enabled is not None:
        ch["enabled"] = req.enabled
    if req.beep is not None:
        ch["beep"] = req.beep
    prev = HOTKEY.settings()
    try:
        res = HOTKEY.update(ch)
    except hotkey_mod.BindingError as e:
        raise HTTPException(400, str(e))
    if res.get("error") and "binding" in ch and ch["binding"]:
        # Windows refused it (taken by another program): go back to the previous binding and say why
        err = res["error"]
        hotkey_mod.save_settings(DATA, {"binding": prev["binding"]})
        res = HOTKEY.apply()
        res["rejected"] = {"binding": ch["binding"], "error": err}
    return res


# ------------------------------------------------------------------ 1.4.3: appearance (themes)
class ThemeReq(BaseModel):
    theme: str | None = None
    action: str | None = None        # "next" | "random"


@app.post("/api/appearance")
def appearance_set(req: ThemeReq):
    cur = windowframe.load_settings(DATA)["theme"]
    if req.action == "next":
        new = windowframe.next_theme(cur)
    elif req.action == "random":
        new = windowframe.random_theme(cur)
    elif req.theme in windowframe.THEMES:
        new = req.theme
    else:
        raise HTTPException(400, "Unknown theme.")
    windowframe.save_settings(DATA, {"theme": new})
    if windowframe.STATE.get("mode") in ("custom", "native") and sys.platform.startswith("win"):
        windowframe.apply_dwm_later("Phantom Voices", theme=new, attempts=2)   # recolour the native frame now
    return windowframe.public(DATA)


# ------------------------------------------------------------------ 1.4.3: Clean Uninstall
def _install_dir() -> Path:
    return Path(sys.executable).resolve().parent if FROZEN else APP_ROOT


class UninstallPlanReq(BaseModel):
    mode: str
    archive_dir: str | None = None
    remove_data: bool | None = None


class UninstallArchiveReq(BaseModel):
    folder: str
    include_untrained: bool = False


class UninstallRunReq(UninstallPlanReq):
    confirm: str = ""
    dry_run: bool = True
    archive_token: str | None = None


ARCHIVES: dict[str, dict] = {}


def _uninstall_plan(req: UninstallPlanReq) -> dict:
    try:
        return uninstall_mod.plan(req.mode, _install_dir(), DATA, remove_data=req.remove_data, archive_dir=req.archive_dir, frozen=FROZEN)
    except uninstall_mod.UninstallError as e:
        raise HTTPException(400, str(e))


@app.get("/api/uninstall")
def uninstall_info():
    vs = _voices_for_portability()
    return {"install_dir": str(_install_dir()), "data_dir": str(DATA), "frozen": FROZEN,
            "uninstaller": str(uninstall_mod.find_uninstaller(_install_dir()) or "") or None,
            "voices": len(vs), "trained": sum(1 for v in vs if v["trained"]), "confirm_word": uninstall_mod.CONFIRM_WORD,
            "can_run": sys.platform.startswith("win"), "default_archive": str(default_export_folder() / "Phantom Voices archive")}


@app.post("/api/uninstall/plan")
def uninstall_plan(req: UninstallPlanReq):
    return _uninstall_plan(req)


@app.post("/api/uninstall/archive")
def uninstall_archive(req: UninstallArchiveReq):
    """Path 2, step 1: export every trained voice to the chosen folder and verify each file's hashes."""
    try:
        uninstall_mod.plan("archive", _install_dir(), DATA, archive_dir=req.folder, frozen=FROZEN)
        res = uninstall_mod.archive_voices(_voices_for_portability(), req.folder,
                                           lambda vid, f: _export_bundle(vid, f, True, False),
                                           portability.validate, trained_only=not req.include_untrained)
    except uninstall_mod.UninstallError as e:
        raise HTTPException(400, str(e))
    tok = uuid.uuid4().hex[:12]
    if res["ok"]:
        ARCHIVES[tok] = res
    return {**res, "token": tok if res["ok"] else None}


@app.post("/api/uninstall/run")
def uninstall_run(req: UninstallRunReq, request: Request):
    if not _client_is_local(request):
        raise HTTPException(403, "Only from this computer.")
    if req.confirm.strip() != uninstall_mod.CONFIRM_WORD:
        raise HTTPException(400, f"Type {uninstall_mod.CONFIRM_WORD} to confirm.")
    if req.mode == "archive":
        arc = ARCHIVES.get(req.archive_token or "")
        if not arc or not arc.get("ok"):
            raise HTTPException(400, "Archive your voices first (every file must be verified) before uninstalling.")
        if req.archive_dir is None:
            req.archive_dir = arc["folder"]
    p = _uninstall_plan(req)
    dry = bool(req.dry_run) or not sys.platform.startswith("win") or os.environ.get("PV_UNINSTALL_DRY_RUN") == "1"
    res = uninstall_mod.run(p, dry_run=dry, pid=os.getpid())
    if not dry:
        def _exit_soon():
            time.sleep(1.5)
            os._exit(0)
        threading.Thread(target=_exit_soon, daemon=True).start()
    elif not req.dry_run:
        res["note"] = "Dry run only: uninstalling runs in the Windows app."
    return res


# ------------------------------------------------------------------ 1.4.3: logs, crash notice, Report a bug
_client_log_times: list[float] = []


class ClientLogReq(BaseModel):
    message: str = ""
    source: str | None = None
    line: int | None = None
    col: int | None = None
    stack: str | None = None
    kind: str = "error"


@app.post("/api/log/client")
def client_log(req: ClientLogReq):
    """Errors from the page (window.onerror / unhandledrejection), rate-limited."""
    now = time.time()
    _client_log_times[:] = [t for t in _client_log_times if now - t < 60]
    if len(_client_log_times) >= 30:
        return {"ok": False, "limited": True}
    _client_log_times.append(now)
    bugreport.log.error("UI %s: %s (%s:%s:%s)%s", req.kind[:20], req.message[:500], (req.source or "")[-120:], req.line, req.col,
                        ("\n" + req.stack[:2000]) if req.stack else "")
    return {"ok": True}


@app.get("/api/report/crashes")
def report_crashes():
    return {"crashes": bugreport.pending_crashes(DATA)}


@app.post("/api/report/crashes/dismiss")
def report_crashes_dismiss():
    bugreport.dismiss_crashes(DATA)
    return {"ok": True}


class ReportReq(BaseModel):
    description: str
    steps: str = ""
    title: str | None = None
    open_browser: bool = True


def _report_settings() -> dict:
    out: dict = {}
    for key, fn in (("voice_settings", lambda: ENGINES.settings.public()), ("memory", lambda: MEMSET.get()),
                    ("window", lambda: windowframe.load_settings(DATA)), ("hotkey", lambda: HOTKEY.settings()),
                    ("sync", lambda: {**portability.load_sync(DATA), "folder": "(set)" if portability.load_sync(DATA)["folder"] else ""}),
                    ("engine", lambda: _engine_summary()), ("queue", lambda: QUEUE.public().get("settings")),
                    ("audio", lambda: {k: v for k, v in router.status().items() if k in ("backend", "monitor", "virtual", "monitor_volume")}),
                    ("voices", lambda: {"count": len(list_voices()), "trained": sum(1 for v in _voices_for_portability() if v["trained"])})):
        try:
            out[key] = fn()
        except Exception as e:  # noqa: BLE001
            out[key] = f"(unavailable: {type(e).__name__})"
    return out


def _report_sysinfo() -> dict:
    info: dict = {}
    try:
        g = ENGINES.gpu()
        gp = (g.get("gpus") or [{}])[0]
        info.update(gpu=gp.get("name"), gpu_driver=gp.get("driver"), vram_mb=gp.get("memory_mb"), gpus=g.get("gpus"))
    except Exception:  # noqa: BLE001
        pass
    try:
        amd = amd_gpu._cache
        if amd and amd.get("cards"):
            info["amd"] = [c["name"] for c in amd["cards"]]
    except Exception:  # noqa: BLE001
        pass
    try:
        info["engine"] = _engine_summary().get("active")
        info["device"] = (ENGINES._pub_pick() or {}).get("id")
        info["seedvc_torch"] = getattr(seedvc_engine, "TORCH_VERSION", None)
    except Exception:  # noqa: BLE001
        pass
    return info


def _report_extra_logs() -> dict:
    logs = {"seed-vc-worker": ENGINES.p.worker_log, "seed-vc-install": ENGINES.p.install_log, "tts-worker": DATA / "tts-worker.log",
            "launcher": DATA / "app.log"}
    try:
        tl = sorted((DATA / "training").glob("*/train.log"), key=lambda p: p.stat().st_mtime)[-2:]
        for i, p in enumerate(tl):
            logs[f"train-{i}"] = p
    except OSError:
        pass
    return logs


@app.post("/api/report")
def report_bug(req: ReportReq, request: Request):
    if not req.description.strip():
        raise HTTPException(400, "Describe what happened first.")
    paths = bugreport.default_paths(DATA, APP_ROOT)
    res = bugreport.build_report(DATA, req.description[:5000], req.steps[:5000], app_version=_app_version(), info=_report_sysinfo(),
                                 settings=_report_settings(), extra_logs=_report_extra_logs(), paths=paths)
    cfg = updater.load_config(_version_root())
    title = req.title or ("Bug: " + re.sub(r"\s+", " ", req.description.strip())[:80])
    url = bugreport.issue_url(title, req.description, req.steps, res["summary"], res["log_tail"], res["path"],
                              owner=cfg.get("owner") or None, repo=cfg.get("repo") or None, paths=paths)
    opened = False
    if req.open_browser and _client_is_local(request) and os.environ.get("PV_NO_BROWSER_OPEN") != "1":
        try:
            opened = bool(webbrowser.open(url))
        except Exception:  # noqa: BLE001
            opened = False
    try:
        bugreport.dismiss_crashes(DATA)
    except OSError:
        pass
    return {"zip": res["path"], "name": res["name"], "bytes": res["bytes"], "files": res["files"], "url": url, "url_length": len(url), "opened": opened}


def _reveal_folder(p: Path, request: Request):
    if not _client_is_local(request):
        raise HTTPException(403, "Only from this computer.")
    p.mkdir(parents=True, exist_ok=True)
    try:
        if os.name == "nt":
            subprocess.Popen(["explorer", str(p)], **seedvc_engine._popen_kw())
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p)])
    except OSError as e:
        raise HTTPException(500, f"Could not open the folder: {e}")
    return {"ok": True, "path": str(p)}


@app.post("/api/logs/reveal")
def logs_reveal(request: Request):
    return _reveal_folder(bugreport.logs_dir(DATA), request)


@app.post("/api/reports/reveal")
def reports_reveal(request: Request):
    return _reveal_folder(DATA / "reports", request)


# ------------------------------------------------------------------ version, updates, stale-server shutdown
@app.get("/api/version")
def api_version():
    return {"version": updater.read_version(_version_root()), "name": "Phantom Voices"}


def _client_is_local(request: Request) -> bool:
    host = (request.client.host if request.client else "") or ""
    return host in ("127.0.0.1", "::1", "localhost", "testclient")


def _tokens_match(got: str | None, expected: str | None) -> bool:
    if not got or not expected:
        return False
    a, b = str(got).encode("utf-8"), str(expected).encode("utf-8")
    if len(a) != len(b):
        return False
    return hmac.compare_digest(a, b)


@app.post("/api/shutdown")
async def api_shutdown(request: Request, x_shutdown_token: str | None = Header(default=None, alias="X-Shutdown-Token")):
    """Stop this process. Localhost + token from the data dir only (used by a newer launcher)."""
    if not _client_is_local(request):
        raise HTTPException(403, "Shutdown is only allowed from this computer.")
    token = x_shutdown_token
    if not token:
        try:
            body = await request.json()
            if isinstance(body, dict):
                token = body.get("token")
        except Exception:  # noqa: BLE001
            token = None
    expected = _shutdown_token or updater.read_shutdown_token(DATA)
    if not _tokens_match(token, expected):
        raise HTTPException(403, "Invalid shutdown token.")
    updater.request_process_exit(_uvicorn_server, delay=0.2)
    return {"ok": True, "message": "Shutting down."}


@app.get("/api/update/status")
def update_status():
    return {
        "version": updater.read_version(_version_root()),
        "auto_install": updater.read_settings(DATA)["auto_install"],
        "configured": (not FROZEN) and updater.is_configured(_version_root()),
        "frozen": FROZEN,
        "checking": update_state["checking"],
        "busy": update_state["busy"],
        "available": update_state["available"],
        "error": update_state["error"],
        "message": update_state["message"],
        "last": updater.read_last_update(DATA),
    }


class UpdateSettingsReq(BaseModel):
    auto_install: bool


@app.post("/api/update/settings")
def post_update_settings(req: UpdateSettingsReq):
    updater.write_settings(DATA, req.auto_install)
    return updater.read_settings(DATA)


@app.post("/api/update/check")
def post_update_check():
    if FROZEN:
        return {
            "ok": True, "configured": False, "current": updater.read_version(_version_root()),
            "available": None,
            "error": "This installed copy does not use GitHub auto-updates. Download a new installer when one is published.",
        }
    update_state["checking"] = True
    try:
        result = updater.check_for_update(_version_root(), silent=False)
        update_state["available"] = result.get("available")
        update_state["error"] = result.get("error")
        return {
            "ok": result.get("ok", True),
            "configured": result.get("configured"),
            "current": result.get("current"),
            "available": result.get("available"),
            "error": result.get("error"),
            "files": [e.get("path") for e in (result.get("files") or [])],
        }
    finally:
        update_state["checking"] = False


@app.post("/api/update/later")
def post_update_later():
    update_state["available"] = None
    update_state["dismissed"] = True
    return {"ok": True}


@app.post("/api/update/dismiss-last")
def post_dismiss_last():
    updater.clear_last_update(DATA)
    return {"ok": True}


@app.post("/api/update/apply")
def post_update_apply():
    if FROZEN:
        raise HTTPException(400, "This installed copy cannot apply source updates.")
    if update_state["busy"]:
        raise HTTPException(409, "An update is already being applied.")
    update_state["busy"] = True
    update_state["error"] = None
    update_state["message"] = "Installing update…"
    try:
        result = updater.check_for_update(_version_root(), silent=False)
        if not result.get("available"):
            update_state["busy"] = False
            update_state["message"] = None
            raise HTTPException(400, result.get("error") or "No update is available.")
        applied = updater.apply_update(
            _version_root(), result.get("manifest"),
            pip_python=sys.executable, data=DATA, restart=False,
        )
        if not applied.get("ok"):
            update_state["error"] = applied.get("error")
            update_state["busy"] = False
            update_state["message"] = None
            raise HTTPException(500, applied.get("error") or "Update failed.")
        update_state["message"] = "Restarting…"
        updater.schedule_relaunch(_version_root(), sys.executable)
        updater.request_process_exit(_uvicorn_server, delay=0.6)
        return {
            "ok": True, "restarting": True,
            "from": applied["from"], "to": applied["to"],
            "files": applied["files"], "notes": applied.get("notes") or "",
        }
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        update_state["busy"] = False
        update_state["message"] = None
        update_state["error"] = f"{type(e).__name__}: {e}"
        raise HTTPException(500, update_state["error"]) from e


def _bg_update_check():
    """Launch-time check: never block startup, fail silently when offline."""
    time.sleep(2.5)
    if FROZEN or update_state.get("dismissed"):
        return
    try:
        result = updater.check_for_update(_version_root(), silent=True)
        if update_state.get("dismissed"):
            return
        update_state["available"] = result.get("available")
        if not result.get("available"):
            return
        if not updater.read_settings(DATA)["auto_install"]:
            return
        if update_state["busy"]:
            return
        update_state["busy"] = True
        update_state["message"] = f"Installing update {result['available']['version']}…"
        applied = updater.apply_update(
            _version_root(), result.get("manifest"),
            pip_python=sys.executable, data=DATA, restart=False,
        )
        if applied.get("ok"):
            update_state["message"] = "Restarting…"
            updater.schedule_relaunch(_version_root(), sys.executable)
            updater.request_process_exit(_uvicorn_server, delay=0.6)
        else:
            update_state["error"] = applied.get("error")
            update_state["busy"] = False
            update_state["message"] = None
            update_state["available"] = result.get("available")
    except Exception:  # noqa: BLE001
        update_state["busy"] = False
        update_state["message"] = None


app.mount("/", StaticFiles(directory=BASE / "static", html=True), name="static")


def _open_browser():
    time.sleep(1.5)
    try:
        webbrowser.open(f"http://{HOST}:{PORT}")
    except Exception:  # noqa: BLE001
        pass


def serve(open_browser=True, block=True):
    import uvicorn
    try:   # 1.4.3: rotating data/logs/app.log and crash files
        bugreport.setup_logging(DATA, tee=os.environ.get("PV_LOG_TEE", "1") == "1")
        bugreport.install_crash_hooks(DATA)
    except Exception as _e:  # noqa: BLE001
        print("Logging setup failed:", _e)
    if not ffmpeg_ok():
        print("\n" + "=" * 70 + "\nERROR: " + FFMPEG_MISSING + "\n" + "=" * 70 + "\n")
    REAPER.start()
    if not os.environ.get("VCS_SKIP_DRIVECHECK"):
        DRIVE.start()                             # 1.4.8: HDD or SSD? (Windows only, background, fails quietly)
    if not os.environ.get("VCS_SKIP_PRELOAD"):   # 1.4.8: load the Live models in the background (never blocks startup)
        PRELOAD.start(delay=PRELOAD_DELAY_S)
    QUEUE.start()
    threading.Thread(target=HOTKEY.apply, daemon=True, name="pv-hotkey-apply").start()
    threading.Thread(target=_engine_bg_detect, daemon=True, name="pv-gpu-detect").start()
    if open_browser and os.environ.get("NO_BROWSER") != "1":
        threading.Thread(target=_open_browser, daemon=True).start()
    print(f"Phantom Voices on http://{HOST}:{PORT}")
    global _uvicorn_server, _shutdown_token
    _shutdown_token = updater.write_shutdown_token(DATA)
    cfg = uvicorn.Config(app, host=HOST, port=PORT, log_level="warning")
    server = uvicorn.Server(cfg)
    _uvicorn_server = server
    if not FROZEN and os.environ.get("VCS_SKIP_UPDATE") != "1":
        threading.Thread(target=_bg_update_check, daemon=True, name="pv-update").start()
    if block:
        server.run()
    return server


try:    # 1.4.2: voices made before the Library existed keep working; their sample / clips are filed on first start
    LIB.migrate(list_voices(), VOICES, TRAINER.root)
except Exception as _e:  # noqa: BLE001
    print("Library migration skipped:", _e)

if __name__ == "__main__":
    serve()
