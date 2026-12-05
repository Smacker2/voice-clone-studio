"""Seed-VC engine for Phantom Voices: GPU detection, one-time installer, warm worker client, engine choice.

This module imports only the standard library at the top level, because the
Seed-VC worker (running in its own venv) also imports it for the pinned
versions below.

Layout under the app's data folder (never touched by the auto-updater):
  data/engines/seed-vc/            Seed-VC source at a pinned commit (from codeload.github.com)
  data/engines/seed-vc-venv/       separate Python venv: CUDA torch + Seed-VC deps
  data/engines/seed-vc-hf/         Hugging Face cache with the pinned checkpoints
  data/engines/seed-vc-install.log installer log
  data/engines/seed-vc-worker.log  worker log
  data/engines/seed-vc-installed.json  written only after every step succeeded
  data/engine-settings.json        {"engine": "auto" | "seedvc" | "freevc"}

Seed-VC (https://github.com/Plachtaa/seed-vc) is licensed GPL-3.0. Phantom
Voices downloads it on the user's computer at first use; it is not bundled.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlparse

# --------------------------------------------------------------------------- pins
INSTALL_VERSION = 1  # bump when any pin below changes; forces a re-install
SEEDVC_COMMIT = "51383efd921027683c89e5348211d93ff12ac2a8"  # last commit before the repo was archived (2025-04-20)
SEEDVC_ZIP_URL = f"https://codeload.github.com/Plachtaa/seed-vc/zip/{SEEDVC_COMMIT}"
SEEDVC_LICENSE = "GPL-3.0"
# sha256 over every .py/.yml/.yaml/.json file of the extracted tree (see tree_digest); independent of zip compression
SEEDVC_TREE_DIGEST = "d587a08c0659d730c935ba1b83f45873902f36bc76971cf918b990a6d12e848d"

TORCH_VERSION = "2.7.1"
TORCHAUDIO_VERSION = "2.7.1"
TORCH_INDEX = {  # official PyTorch wheel index
    "cu126": "https://download.pytorch.org/whl/cu126",
    "cu128": "https://download.pytorch.org/whl/cu128",
}
PYPI_INDEX = "https://pypi.org/simple"
MIN_DRIVER = (527, 41)          # CUDA 12.x minor-version compatibility (Windows)
MIN_DRIVER_BLACKWELL = (570, 0)  # RTX 50-series needs CUDA 12.8 + driver 570+
SUPPORTED_PY = ((3, 10), (3, 11), (3, 12), (3, 13))
MIN_FREE_GB = 12  # ~4.5 GB download, ~8 GB installed, plus room for unpacking

HF_FILES = [
    {"key": "dit_config", "repo": "Plachta/Seed-VC", "revision": "257283f9f41585055e8f858fba4fd044e5caed6e",
     "file": "config_dit_mel_seed_uvit_whisper_small_wavenet.yml", "size": 2289, "sha256": None},
    {"key": "campplus", "repo": "funasr/campplus", "revision": "e4b6ede7ce16997aff4ae69fbca1f0175e2afede",
     "file": "campplus_cn_common.bin", "size": 28036335,
     "sha256": "3388cf5fd3493c9ac9c69851d8e7a8badcfb4f3dc631020c4961371646d5ada8"},
    {"key": "bigvgan_config", "repo": "nvidia/bigvgan_v2_22khz_80band_256x", "revision": "633ff708ed5b74903e86ff1298cf4a98e921c513",
     "file": "config.json", "size": 1405, "sha256": None},
    {"key": "whisper_config", "repo": "openai/whisper-small", "revision": "973afd24965f72e36ca33b3055d56a652f456b4d",
     "file": "config.json", "size": 1967, "sha256": None},
    {"key": "whisper_pre", "repo": "openai/whisper-small", "revision": "973afd24965f72e36ca33b3055d56a652f456b4d",
     "file": "preprocessor_config.json", "size": 184990, "sha256": None},
    {"key": "dit", "repo": "Plachta/Seed-VC", "revision": "257283f9f41585055e8f858fba4fd044e5caed6e",
     "file": "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth", "size": 440312082,
     "sha256": "8ec8841b20bb46df9f7e8e570a6946a4b87b940133c7f0e778487ff33841f720"},
    {"key": "bigvgan", "repo": "nvidia/bigvgan_v2_22khz_80band_256x", "revision": "633ff708ed5b74903e86ff1298cf4a98e921c513",
     "file": "bigvgan_generator.pt", "size": 449228171,
     "sha256": "e95ba25972d3de0628d99cd156e9315a9c018899bf739988959ebe3544080ced"},
    {"key": "whisper", "repo": "openai/whisper-small", "revision": "973afd24965f72e36ca33b3055d56a652f456b4d",
     "file": "model.safetensors", "size": 966995080,
     "sha256": "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b"},
]

# Extra files for "Train this voice" (1.4.0), fetched on the first training run (~234 MB). Same files and
# repos as Seed-VC's own train.py: the OpenVoice V2 tone-colour converter and Seed-VC's speaker database.
TRAIN_HF_FILES = [
    {"key": "openvoice_ckpt", "repo": "myshell-ai/OpenVoiceV2", "revision": "f36e7edfe1684461a8343844af60babc2efbb727",
     "file": "converter/checkpoint.pth", "size": 131320490,
     "sha256": "9652c27e92b6b2a91632590ac9962ef7ae2b712e5c5b7f4c34ec55ee2b37ab9e"},
    {"key": "openvoice_config", "repo": "myshell-ai/OpenVoiceV2", "revision": "f36e7edfe1684461a8343844af60babc2efbb727",
     "file": "converter/config.json", "size": 838, "sha256": None},
    {"key": "se_db", "repo": "Plachta/Seed-VC", "revision": "257283f9f41585055e8f858fba4fd044e5caed6e",
     "file": "se_db.pt", "size": 102405286,
     "sha256": "a76e1ad4fac609cfa1a5198bf789427c5e7822d656fab1ffed6cd80fc0d381b7"},
]

ALLOWED_HOSTS = {"github.com", "codeload.github.com", "huggingface.co", "download.pytorch.org",
                 "pypi.org", "files.pythonhosted.org"}

# Quality / speed presets. Speech VC: f0 conditioning OFF, cfg 0.7 (upstream default).
LIVE_PARAMS = {"diffusion_steps": 12, "cfg_rate": 0.7, "length_adjust": 1.0, "max_ref_s": 15}
TEST_PARAMS = {"diffusion_steps": 30, "cfg_rate": 0.7, "length_adjust": 1.0, "max_ref_s": 25}

# Live quality presets -> diffusion steps (balanced = LIVE_PARAMS). Test clips are rendered offline, so they
# can afford more steps; the default there stays at the higher setting (30).
LIVE_QUALITY_STEPS = {"fast": 8, "balanced": 12, "best": 25}
TEST_QUALITY_STEPS = {"balanced": 12, "best": 25, "max": 30}
QUALITY_LABELS = {"fast": "Fast", "balanced": "Balanced", "best": "Best", "max": "Maximum"}
SHIFT_METHOD = "resample"
MAX_PITCH_SHIFT = 12.0

# Live reference length (1.4.0). The reference is fed to the model as a prompt in front of every phrase, so
# it is most of the work per diffusion step: on CPU, 15 s -> 8 s nearly halved the diffusion time. "full" is
# the pre-1.4.0 behaviour and stays the default; shorter is faster but can match the voice a little less.
LIVE_REF_S = {"full": 15.0, "medium": 10.0, "short": 6.0}
LIVE_REF_LABELS = {"full": "Full (15 s)", "medium": "Medium (10 s)", "short": "Short (6 s, fastest)"}

VOICE_SETTINGS_DEFAULTS = {"pitch_mode": "auto", "pitch_manual": 0.0, "live_quality": "balanced", "test_quality": "max",
                           "live_ref": "full", "device": "auto", "tier": "auto",
                           "live_mode": "stream", "stream_preset": "balanced",
                           "mic_boost_db": 0.0, "vmic_normalize": True, "comfort_noise": False,
                           "input_gain_db": 0.0, "vad_threshold": 0.008,
                           "noise_suppression": True, "auto_gain_control": True, "echo_cancellation": True}
MIC_BOOST_RANGE = (-12.0, 18.0)   # dB, virtual-mic "Mic boost" slider (1.4.6)
INPUT_GAIN_RANGE = (0.0, 24.0)    # dB, real-mic input gain before VAD / conversion (1.4.7)
VAD_THRESHOLD_RANGE = (0.002, 0.08)  # RMS; lower = more sensitive. Default 0.008 was 0.012 before 1.4.7.
LEVEL_SCALE = 6.0                 # meter position = min(1, rms * LEVEL_SCALE)

# Streaming live mode (1.4.6): block-by-block conversion while you talk. Presets live in live_stream.py (main app);
# the names are repeated here because this module must stay importable by the worker without numpy.
LIVE_MODES = ("stream", "phrase")
STREAM_PRESET_NAMES = ("low", "balanced", "smooth")

# GPU tiers (1.4.0): picked from the card's memory, shown in Settings, can be overridden.
# live_quality / live_ref are only applied when the user presses "Apply" (they are recommendations);
# train_batch / train_accum are what "Train this voice" uses (effective batch = batch x accumulation).
TIERS = {
    "cpu":    {"label": "CPU only", "live_quality": "fast", "live_ref": "short", "stream_preset": "smooth", "train_batch": 0, "train_accum": 0,
               "note": "No usable NVIDIA GPU: Seed-VC is far slower than real time and training is not available."},
    "small":  {"label": "Up to 6 GB", "live_quality": "fast", "live_ref": "medium", "stream_preset": "smooth", "train_batch": 1, "train_accum": 4,
               "note": "Small card: Fast live preset, training with batch 1 x 4 accumulation."},
    "medium": {"label": "8 GB class", "live_quality": "balanced", "live_ref": "medium", "stream_preset": "balanced", "train_batch": 1, "train_accum": 2,
               "note": "8 GB card (e.g. RTX 2070 Super / 3060 Ti / 4060): Balanced live, 10 s reference, training batch 1 x 2."},
    "large":  {"label": "12 GB or more", "live_quality": "best", "live_ref": "full", "stream_preset": "low", "train_batch": 2, "train_accum": 1,
               "note": "12 GB or more: Best live preset, full reference, training batch 2."},
}
TIER_ORDER = ("cpu", "small", "medium", "large")

ENGINE_CHOICES = ("auto", "seedvc", "freevc")
ENGINE_LABELS = {"seedvc": "Seed-VC", "freevc": "FreeVC"}

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _popen_kw() -> dict:
    return {"creationflags": CREATE_NO_WINDOW} if os.name == "nt" else {}


# --------------------------------------------------------------------------- paths
class Paths:
    def __init__(self, data: Path, app_root: Path):
        self.data = Path(data)
        self.app_root = Path(app_root)
        self.engines = self.data / "engines"
        self.src = self.engines / "seed-vc"
        self.venv = self.engines / "seed-vc-venv"
        self.hf = self.engines / "seed-vc-hf"
        self.install_log = self.engines / "seed-vc-install.log"
        self.worker_log = self.engines / "seed-vc-worker.log"
        self.marker = self.engines / "seed-vc-installed.json"
        self.settings = self.data / "engine-settings.json"
        self.voice_settings = self.data / "voice-settings.json"
        self.requirements = self.app_root / "requirements-seedvc.txt"
        self.worker_script = self.app_root / "seedvc_worker.py"

    @property
    def venv_python(self) -> Path:
        if os.name == "nt":
            return self.venv / "Scripts" / "python.exe"
        return self.venv / "bin" / "python"


# --------------------------------------------------------------------------- GPU detection
def parse_nvidia_smi(text: str) -> list[dict]:
    """Parse `nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader,nounits`."""
    gpus = []
    for line in (text or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2 or not parts[0]:
            continue
        g = {"name": parts[0], "driver": parts[1], "memory_mb": None, "compute_cap": None}
        if len(parts) > 2:
            try:
                g["memory_mb"] = int(float(parts[2]))
            except ValueError:
                pass
        if len(parts) > 3:
            try:
                g["compute_cap"] = float(parts[3])
            except ValueError:
                pass
        gpus.append(g)
    return gpus


def _version_tuple(v: str) -> tuple:
    try:
        return tuple(int(x) for x in re.findall(r"\d+", v or "")[:2])
    except ValueError:
        return ()


def detect_nvidia(runner=None) -> dict:
    """Returns {"present": bool, "gpus": [...], "error": str|None}. Never raises."""
    run = runner or (lambda cmd: subprocess.run(cmd, capture_output=True, text=True, timeout=15, **_popen_kw()))
    exe = shutil.which("nvidia-smi") if runner is None else "nvidia-smi"
    if not exe and os.name == "nt":
        cand = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        exe = str(cand) if cand.exists() else None
    if not exe:
        return {"present": False, "gpus": [], "error": "nvidia-smi not found (no NVIDIA driver installed)"}
    q = "--query-gpu=name,driver_version,memory.total,compute_cap"
    try:
        r = run([exe, q, "--format=csv,noheader,nounits"])
        if r.returncode != 0:  # very old drivers do not know compute_cap
            r = run([exe, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"])
        if r.returncode != 0:
            return {"present": False, "gpus": [], "error": (r.stderr or r.stdout or "nvidia-smi failed").strip()[:300]}
        gpus = parse_nvidia_smi(r.stdout)
        return {"present": bool(gpus), "gpus": gpus, "error": None if gpus else "nvidia-smi listed no GPUs"}
    except Exception as e:  # noqa: BLE001
        return {"present": False, "gpus": [], "error": f"{type(e).__name__}: {e}"}


def gpu_tier(g: dict | None) -> str:
    """Tier key for one GPU entry from parse_nvidia_smi (None = no GPU)."""
    if not g:
        return "cpu"
    mem = g.get("memory_mb")
    cap = g.get("compute_cap")
    if cap is not None and cap < 5.0:
        return "cpu"
    if not mem:
        return "medium"
    if mem <= 6500:
        return "small"
    if mem < 11000:
        return "medium"
    return "large"


def precision_for(g: dict | None, purpose: str = "infer") -> str:
    """fp16 on Turing (7.x) and newer for inference; bf16 only for training on Ampere (8.0) and newer;
    fp32 on Pascal and older (no fp16 tensor cores) and on the CPU."""
    if not g:
        return "fp32"
    cap = g.get("compute_cap")
    if cap is None:
        return "fp16"
    if cap < 7.0:
        return "fp32"
    if purpose == "train" and cap >= 8.0:
        return "bf16"
    return "fp16"


def device_choices(gpu: dict | None) -> list[dict]:
    """Choices for the Settings device menu: Auto, every NVIDIA GPU (nvidia-smi / PCI order), CPU."""
    out = [{"id": "auto", "label": "Auto (best)"}]
    for i, g in enumerate((gpu or {}).get("gpus") or []):
        mem = g.get("memory_mb")
        cap = g.get("compute_cap")
        bits = [f"GPU {i}: {g.get('name') or 'NVIDIA GPU'}"]
        if mem:
            bits.append(f"{mem / 1024:.0f} GB")
        if cap is not None:
            bits.append(f"compute {cap:g}")
        out.append({"id": f"cuda:{i}", "label": " - ".join(bits), "index": i, "name": g.get("name"),
                    "memory_mb": mem, "compute_cap": cap, "tier": gpu_tier(g), "precision": precision_for(g)})
    out.append({"id": "cpu", "label": "CPU (very slow)"})
    return out


def pick_device(pref: str, gpu: dict | None) -> dict:
    """Resolve the device setting. Returns {"device": "cuda"|"cpu"|"auto", "index", "gpu", "id", "note"}.
    Never raises; if detection failed, "auto" leaves the choice to PyTorch inside the worker."""
    gpus = list((gpu or {}).get("gpus") or [])
    note = None
    if pref == "cpu":
        return {"device": "cpu", "index": None, "gpu": None, "id": "cpu", "note": None}
    if isinstance(pref, str) and pref.startswith("cuda:"):
        try:
            i = int(pref.split(":", 1)[1])
        except ValueError:
            i = -1
        if 0 <= i < len(gpus):
            return {"device": "cuda", "index": i, "gpu": gpus[i], "id": pref, "note": None}
        note = f"The chosen GPU ({pref}) was not found, so the best available device is used."
    if not gpus:
        return {"device": "auto", "index": None, "gpu": None, "id": "auto",
                "note": note or ("No NVIDIA GPU was detected." if gpu is not None else None)}
    best = max(range(len(gpus)), key=lambda k: ((gpus[k].get("memory_mb") or 0), -k))
    return {"device": "cuda", "index": best, "gpu": gpus[best], "id": f"cuda:{best}", "note": note}


def launch_env(pick: dict) -> tuple[dict, str]:
    """Environment overrides and --device value for a Seed-VC child process (worker or trainer).
    The chosen card is the only one the child sees, numbered like nvidia-smi (PCI order)."""
    env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    if pick.get("device") == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
        return env, "cpu"
    if pick.get("device") == "cuda" and pick.get("index") is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(int(pick["index"]))
        return env, "cuda"
    return env, "auto"


def choose_torch(gpu: dict) -> dict:
    """Pick the CUDA torch build for the first GPU. {"ok", "variant", "index_url", "reason"}."""
    if not gpu or not gpu.get("present") or not gpu.get("gpus"):
        return {"ok": False, "reason": "No NVIDIA graphics card was found, so Seed-VC can't run here."}
    g = gpu["gpus"][0]
    cap = g.get("compute_cap")
    drv = _version_tuple(g.get("driver", ""))
    if cap is not None and cap < 5.0:
        return {"ok": False, "reason": f"{g['name']} is too old for current PyTorch (compute capability {cap})."}
    blackwell = cap is not None and cap >= 10.0
    if not blackwell and re.search(r"RTX\s*50\d\d", g.get("name", ""), re.I):
        blackwell = True
    need = MIN_DRIVER_BLACKWELL if blackwell else MIN_DRIVER
    if drv and drv < need:
        return {"ok": False, "reason": (f"Your NVIDIA driver ({g.get('driver')}) is too old. Update it to "
                                        f"{need[0]}.{need[1]:02d} or newer from nvidia.com, then try again.")}
    mem = g.get("memory_mb")
    variant = "cu128" if blackwell else "cu126"
    return {"ok": True, "variant": variant, "index_url": TORCH_INDEX[variant], "gpu": g["name"],
            "low_vram": bool(mem and mem < 4000),
            "reason": f"{g['name']} (driver {g.get('driver')}) -> PyTorch {TORCH_VERSION}+{variant}"}


# --------------------------------------------------------------------------- source download
def assert_allowed(url: str) -> None:
    u = urlparse(url)
    if u.scheme != "https" or (u.hostname or "").lower() not in ALLOWED_HOSTS:
        raise RuntimeError(f"Refusing to download from {url} (only https from official hosts is allowed)")


def tree_digest(root: Path) -> str:
    root = Path(root)
    lines = []
    # Sort by the case-sensitive path parts. Sorting Path objects directly is case-insensitive
    # on Windows, which changed the order (and so the digest) for names like BigVGAN vs bigvgan.
    for p in sorted(root.rglob("*"), key=lambda q: q.relative_to(root).parts):
        if p.is_file() and p.suffix.lower() in {".py", ".yml", ".yaml", ".json"}:
            rel = p.relative_to(root).as_posix()
            if "__pycache__" in rel:
                continue
            lines.append(f"{rel}\0{hashlib.sha256(p.read_bytes()).hexdigest()}\n")
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def download_url(url: str, timeout: float = 120.0, progress=None, max_bytes: int = 300 * 1024 * 1024) -> bytes:
    assert_allowed(url)

    class _Redir(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            assert_allowed(newurl)
            return super().redirect_request(req, fp, code, msg, headers, newurl)

    opener = urllib.request.build_opener(_Redir)
    req = urllib.request.Request(url, headers={"User-Agent": "PhantomVoices-SeedVC-Installer"})
    buf = io.BytesIO()
    with opener.open(req, timeout=timeout) as r:
        total = int(r.headers.get("Content-Length") or 0)
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            buf.write(chunk)
            if buf.tell() > max_bytes:
                raise RuntimeError("Download is larger than expected; stopped.")
            if progress:
                progress(buf.tell(), total)
    return buf.getvalue()


def extract_source(blob: bytes, dest: Path, expect_digest: str | None = None) -> str:
    """Extract the codeload zip into dest (replacing it), verify the tree digest. Returns the digest."""
    dest = Path(dest)
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        names = z.namelist()
        top = names[0].split("/")[0] + "/" if names else ""
        for info in z.infolist():
            name = info.filename
            if not name.startswith(top):
                continue
            rel = name[len(top):]
            if not rel or rel.endswith("/"):
                continue
            target = (tmp / rel).resolve()
            if not str(target).startswith(str(tmp.resolve())):
                raise RuntimeError(f"Unsafe path in archive: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)
    digest = tree_digest(tmp)
    if expect_digest and digest != expect_digest:
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError("The Seed-VC source download did not match the pinned version (checksum mismatch).")
    shutil.rmtree(dest, ignore_errors=True)
    os.replace(tmp, dest)
    return digest


# --------------------------------------------------------------------------- python discovery
def find_base_python(runner=None) -> tuple[list[str] | None, str]:
    """Find a Python 3.10-3.13 to build the Seed-VC venv. Returns (command list, description)."""
    run = runner or (lambda cmd: subprocess.run(cmd, capture_output=True, text=True, timeout=30, **_popen_kw()))
    cands: list[list[str]] = []
    base = getattr(sys, "_base_executable", None) or sys.executable
    cands.append([base])
    if os.name == "nt" and shutil.which("py"):
        for v in ("3.12", "3.11", "3.13", "3.10"):
            cands.append(["py", f"-{v}"])
    for name in ("python3.12", "python3.11", "python3.13", "python3.10"):
        w = shutil.which(name)
        if w:
            cands.append([w])
    for c in cands:
        ver = _py_version_cmd(c, run)
        if ver and ver in SUPPORTED_PY:
            return c, f"Python {ver[0]}.{ver[1]}"
    return None, "No Python 3.10-3.13 found (Seed-VC's PyTorch build needs one of those)."


def _py_version_cmd(cmd: list[str], run) -> tuple | None:
    try:
        r = run(cmd + ["-c", "import sys;print('%d.%d' % sys.version_info[:2])"])
        if r.returncode == 0:
            m = re.match(r"(\d+)\.(\d+)", (r.stdout or "").strip())
            if m:
                return (int(m.group(1)), int(m.group(2)))
    except Exception:  # noqa: BLE001
        pass
    return None


# --------------------------------------------------------------------------- installer
STEPS = [
    ("gpu", "Checking your NVIDIA graphics card"),
    ("venv", "Creating a separate Python environment for Seed-VC"),
    ("torch", "Installing PyTorch with CUDA (about 2.5 GB download)"),
    ("deps", "Installing Seed-VC libraries"),
    ("source", "Downloading Seed-VC (pinned version from GitHub)"),
    ("models", "Downloading Seed-VC models (about 1.9 GB from Hugging Face)"),
    ("verify", "Checking that the GPU works with Seed-VC"),
]


class Installer:
    """One-time installer. State machine: idle -> running(step...) -> ready | error | unsupported.

    All external effects go through self.run_cmd / self.fetch / self.detect so tests can mock them.
    """

    def __init__(self, paths: Paths, run_cmd=None, fetch=None, detect=None, find_python=None, free_gb=None):
        self.p = paths
        self.free_gb = free_gb or (lambda path: shutil.disk_usage(path).free / 1e9)
        self.run_cmd = run_cmd or self._run_cmd
        self.fetch = fetch or download_url
        self.detect = detect or detect_nvidia
        self.find_python = find_python or find_base_python
        self._lock = threading.Lock()
        self._thread = None
        self.state = {"status": "idle", "step": None, "step_index": 0, "total_steps": len(STEPS),
                      "message": None, "detail": None, "error": None, "progress": 0.0,
                      "started": None, "finished": None, "gpu": None, "torch_variant": None}
        if self.is_installed():
            self.state.update(status="ready", message="Seed-VC is installed.", progress=1.0)

    # ---- marker
    def read_marker(self) -> dict | None:
        try:
            m = json.loads(self.p.marker.read_text(encoding="utf-8"))
            return m if isinstance(m, dict) else None
        except (OSError, ValueError):
            return None

    def is_installed(self) -> bool:
        m = self.read_marker()
        return bool(m and m.get("install_version") == INSTALL_VERSION and m.get("commit") == SEEDVC_COMMIT
                    and self.p.venv_python.exists() and (self.p.src / "modules").is_dir())

    # ---- logging
    def log(self, msg: str) -> None:
        self.p.engines.mkdir(parents=True, exist_ok=True)
        with open(self.p.install_log, "a", encoding="utf-8", errors="replace") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg.rstrip() + "\n")

    def _run_cmd(self, cmd: list[str], on_line=None, timeout: float = 3600) -> int:
        self.log("$ " + " ".join(cmd))
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", **_popen_kw())
        t0 = time.time()
        assert proc.stdout is not None
        for line in proc.stdout:
            self.log("  " + line.rstrip())
            if on_line:
                on_line(line.rstrip())
            if time.time() - t0 > timeout:
                proc.kill()
                self.log("  (timed out)")
                return 124
        return proc.wait()

    # ---- control
    def start(self) -> bool:
        with self._lock:
            if self.state["status"] == "running":
                return False
            self.state.update(status="running", step=None, step_index=0, error=None, progress=0.0,
                              message="Starting the Seed-VC install...", detail=None,
                              started=time.time(), finished=None)
            self._thread = threading.Thread(target=self._run, daemon=True, name="seedvc-install")
            self._thread.start()
            return True

    def join(self, timeout=None):
        if self._thread:
            self._thread.join(timeout)

    def public(self) -> dict:
        s = dict(self.state)
        s["installed"] = self.is_installed()
        s["log_path"] = str(self.p.install_log)
        s["steps"] = [{"id": k, "label": v} for k, v in STEPS]
        return s

    def _set_step(self, i: int):
        key, label = STEPS[i]
        self.state.update(step=key, step_index=i + 1, message=label + "...", detail=None,
                          progress=round(i / len(STEPS), 3))
        self.log(f"== Step {i + 1}/{len(STEPS)}: {label}")

    def _fail(self, msg: str, status="error"):
        self.log("ERROR: " + msg)
        self.state.update(status=status, error=msg, finished=time.time(),
                          message=("Seed-VC isn't available on this computer: " if status == "unsupported"
                                   else "Seed-VC install failed: ") + msg)

    def _run(self):
        try:
            self.log(f"===== Seed-VC install (commit {SEEDVC_COMMIT[:10]}, torch {TORCH_VERSION}) =====")
            self.p.engines.mkdir(parents=True, exist_ok=True)
            try:
                self.p.marker.unlink()
            except OSError:
                pass

            # 1. GPU
            self._set_step(0)
            gpu = self.detect()
            self.state["gpu"] = gpu
            self.log("GPU: " + json.dumps(gpu))
            pick = choose_torch(gpu)
            if not pick["ok"]:
                return self._fail(pick["reason"], status="unsupported")
            self.state["torch_variant"] = pick["variant"]
            self.log(pick["reason"])
            if not self.is_installed():
                free = self.free_gb(self.p.engines)
                self.log(f"Free disk space: {free:.1f} GB")
                if free < MIN_FREE_GB:
                    return self._fail(f"Seed-VC needs about {MIN_FREE_GB} GB of free disk space on the drive with the app "
                                      f"folder, and only {free:.1f} GB is free. Free some space, then press Retry install.")

            # 2. venv
            self._set_step(1)
            py = self.p.venv_python
            if not py.exists():
                base, desc = self.find_python()
                if not base:
                    return self._fail(desc, status="unsupported")
                self.log("Base interpreter: " + " ".join(base) + f" ({desc})")
                if self.run_cmd(base + ["-m", "venv", str(self.p.venv)]) != 0 or not py.exists():
                    return self._fail("Could not create the Python environment. See the install log.")
            pip = [str(py), "-m", "pip", "--disable-pip-version-check", "--no-input"]
            self.run_cmd(pip + ["install", "--upgrade", "pip", "--index-url", PYPI_INDEX])  # best effort

            # 3. torch (CUDA build from the official PyTorch index)
            self._set_step(2)
            self.state["message"] = f"Installing PyTorch {TORCH_VERSION} ({pick['variant']}, about 2.5 GB)..."

            def pip_line(line):
                m = re.search(r"(Downloading|Collecting|Installing collected packages|Successfully installed)\s*(.*)", line)
                if m:
                    self.state["detail"] = (m.group(1) + " " + m.group(2))[:140]
            rc = self.run_cmd(pip + ["install", "--no-cache-dir", f"torch=={TORCH_VERSION}", f"torchaudio=={TORCHAUDIO_VERSION}",
                                     "--index-url", pick["index_url"]], pip_line)
            if rc != 0:
                return self._fail("Installing PyTorch failed (network or disk space?). See the install log.")

            # 4. deps from PyPI
            self._set_step(3)
            if not self.p.requirements.exists():
                return self._fail("requirements-seedvc.txt is missing from the app folder.")
            rc = self.run_cmd(pip + ["install", "-r", str(self.p.requirements), "--index-url", PYPI_INDEX,
                                     "--only-binary", ":all:"], pip_line)
            if rc != 0:
                return self._fail("Installing the Seed-VC libraries failed. See the install log.")

            # 5. source
            self._set_step(4)

            def dl_prog(done, total):
                self.state["detail"] = f"{done / 1e6:.0f} MB" + (f" of {total / 1e6:.0f} MB" if total else "")
            blob = self.fetch(SEEDVC_ZIP_URL, progress=dl_prog)
            self.log(f"Downloaded {len(blob)} bytes, sha256 {hashlib.sha256(blob).hexdigest()}")
            digest = extract_source(blob, self.p.src, SEEDVC_TREE_DIGEST)
            self.log("Source tree digest OK: " + digest)

            # 6. models
            self._set_step(5)
            fatal = {}

            def model_line(line):
                try:
                    ev = json.loads(line)
                except ValueError:
                    return
                if ev.get("event") == "progress" and ev.get("file"):
                    self.state["detail"] = f"{ev['done'] + 1}/{ev['total']}: {ev['repo']}/{ev['file']} ({ev.get('size_mb', 0)} MB)"
                elif ev.get("event") == "fatal":
                    fatal["error"] = ev.get("error")
            rc = self.run_cmd([str(py), str(self.p.worker_script), "--download-only", "--src", str(self.p.src),
                               "--hf-cache", str(self.p.hf)], model_line, timeout=6 * 3600)
            if rc != 0:
                return self._fail("Downloading the Seed-VC models failed: " + (fatal.get("error") or "see the install log."))

            # 7. verify CUDA inside the new environment
            self._set_step(6)
            out = {}

            def cuda_line(line):
                if line.startswith("CUDA "):
                    out["line"] = line
            rc = self.run_cmd([str(py), "-c", "import torch;print('CUDA', torch.cuda.is_available(), torch.__version__)"], cuda_line)
            if rc != 0 or "True" not in out.get("line", ""):
                return self._fail("PyTorch was installed but can't use your GPU (" + out.get("line", "no output")
                                  + "). Updating the NVIDIA driver usually fixes this.")

            marker = {"install_version": INSTALL_VERSION, "commit": SEEDVC_COMMIT, "torch": TORCH_VERSION,
                      "variant": pick["variant"], "gpu": pick.get("gpu"), "installed": time.time()}
            self.p.marker.write_text(json.dumps(marker, indent=2), encoding="utf-8")
            self.log("Install complete.")
            self.state.update(status="ready", message="Seed-VC is installed and ready.", progress=1.0,
                              finished=time.time(), step="done", detail=None)
        except Exception as e:  # noqa: BLE001
            import traceback
            self.log(traceback.format_exc())
            self._fail(f"{type(e).__name__}: {e}")


# --------------------------------------------------------------------------- worker client
class WorkerError(Exception):
    pass


class Worker:
    """Keeps one Seed-VC worker process warm and sends it convert requests (serialised)."""

    def __init__(self, paths: Paths, popen=None, start_timeout: float = 600.0, gate=None):
        self.p = paths
        self.gate = gate      # loadguard.LoadGate (1.4.8): one heavy load at a time, memory checked first
        self.popen = popen or subprocess.Popen
        self.start_timeout = start_timeout
        self.proc = None
        self.info: dict = {}
        self.status = "stopped"   # stopped | starting | ready | error
        self.error = None
        self._lock = threading.Lock()
        self._lines: "queue.Queue[str | None]" = queue.Queue()
        self._next_id = 0
        self.last_used = time.time()   # idle tracking: the server frees the worker (and its VRAM) after a quiet spell
        self._busy = 0
        self._meta = threading.Lock()
        self.launch = {"env": {}, "device": "auto", "precision": "fp16"}  # set by EngineManager.apply_device()

    def public(self) -> dict:
        return {"status": self.status, "error": self.error, **{k: v for k, v in self.info.items() if k != "event"}}

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _reader(self, stream):
        for line in stream:
            self._lines.put(line)
        self._lines.put(None)

    def _read_json(self, timeout: float) -> dict:
        end = time.time() + timeout
        while True:
            left = end - time.time()
            if left <= 0:
                raise WorkerError("The Seed-VC worker did not answer in time.")
            try:
                line = self._lines.get(timeout=left)
            except queue.Empty:
                raise WorkerError("The Seed-VC worker did not answer in time.") from None
            if line is None:
                raise WorkerError("The Seed-VC worker stopped unexpectedly. See data/engines/seed-vc-worker.log.")
            line = line.strip()
            if not line:
                continue
            try:
                return json.loads(line)
            except ValueError:
                continue

    def start(self) -> dict:
        self._enter()
        try:
            with self._lock:
                return self._start_locked()
        finally:
            self._leave()

    def _enter(self):
        with self._meta:
            self._busy += 1
        self.last_used = time.time()

    def _leave(self):
        with self._meta:
            self._busy -= 1
        self.last_used = time.time()

    @property
    def busy(self) -> bool:
        return self._busy > 0

    def idle_for(self) -> float:
        return max(0.0, time.time() - self.last_used)

    def stop_if_idle(self, min_idle_s: float = 0.0) -> bool:
        """Stop the worker process (freeing its RAM and VRAM) only if nothing is starting, converting or waiting
        for it and it has been unused for min_idle_s. Never blocks. The next request restarts it automatically.
        Returns True if a process was stopped."""
        if self._busy > 0 or self.idle_for() < min_idle_s or not self.alive():
            return False
        if not self._lock.acquire(blocking=False):
            return False
        try:
            if self._busy > 0:
                return False
            self._kill()
            self.status = "stopped"
            return True
        finally:
            self._lock.release()

    def _start_locked(self) -> dict:
        if self.alive() and self.status == "ready":
            return self.info
        self._kill()
        import loadguard
        try:
            with (self.gate.load("seedvc") if self.gate is not None else loadguard.no_gate()) as ticket:
                return self._spawn_and_wait(ticket)
        except loadguard.LoadRefused:
            self.status, self.error = "stopped", None     # not a failure of the engine: nothing was started
            raise

    def _spawn_and_wait(self, ticket) -> dict:
        self.status, self.error = "starting", None
        self.p.engines.mkdir(parents=True, exist_ok=True)
        logf = open(self.p.worker_log, "a", encoding="utf-8", errors="replace")
        logf.write(time.strftime("\n===== %Y-%m-%d %H:%M:%S worker start\n"))
        logf.flush()
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        env["HF_HUB_DISABLE_TELEMETRY"] = "1"
        env["TQDM_DISABLE"] = "1"
        env.update(self.launch.get("env") or {})
        cmd = [str(self.p.venv_python), str(self.p.worker_script), "--src", str(self.p.src), "--hf-cache", str(self.p.hf),
               "--device", str(self.launch.get("device") or "auto")]
        if self.launch.get("precision") == "fp32":
            cmd.append("--no-fp16")
        try:
            self.proc = self.popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=logf, text=True,
                                   encoding="utf-8", errors="replace", bufsize=1, env=env, **_popen_kw())
        except Exception as e:  # noqa: BLE001
            self.status, self.error = "error", f"Could not start the Seed-VC worker: {e}"
            raise WorkerError(self.error) from e
        self._lines = queue.Queue()
        threading.Thread(target=self._reader, args=(self.proc.stdout,), daemon=True, name="seedvc-reader").start()
        ticket.attach(getattr(self.proc, "pid", None))      # below-normal priority while it loads
        try:
            ev = self._read_json(self.start_timeout)
        except WorkerError as e:
            self._kill()
            self.status, self.error = "error", str(e)
            raise
        if ev.get("event") != "ready":
            self._kill()
            self.status, self.error = "error", "Seed-VC failed to load: " + str(ev.get("error") or ev)
            raise WorkerError(self.error)
        self.info = ev
        self.status = "ready"
        return ev

    def convert(self, source: str, target: str, out: str, params: dict, timeout: float = 180.0) -> dict:
        self._enter()
        try:
            return self._convert(source, target, out, params, timeout)
        finally:
            self._leave()

    def _convert(self, source: str, target: str, out: str, params: dict, timeout: float = 180.0) -> dict:
        with self._lock:
            if not (self.alive() and self.status == "ready"):
                self._start_locked()
            self._next_id += 1
            rid = self._next_id
            req = {"id": rid, "cmd": "convert", "source": str(source), "target": str(target), "out": str(out), **params}
            try:
                self.proc.stdin.write(json.dumps(req) + "\n")
                self.proc.stdin.flush()
            except (OSError, ValueError) as e:
                self._kill()
                self.status, self.error = "error", "The Seed-VC worker stopped unexpectedly."
                raise WorkerError(self.error) from e
            while True:
                try:
                    res = self._read_json(timeout)
                except WorkerError as e:
                    self._kill()
                    self.status, self.error = "error", str(e)
                    raise
                if res.get("id") == rid:
                    break
            if not res.get("ok"):
                raise WorkerError(res.get("error") or "Seed-VC conversion failed")
            return res

    def call(self, cmd: str, params: dict, timeout: float = 30.0) -> dict:
        """Any other worker command (1.4.6 streaming: stream_start / stream_infer / stream_stop)."""
        self._enter()
        try:
            with self._lock:
                if not (self.alive() and self.status == "ready"):
                    self._start_locked()
                self._next_id += 1
                rid = self._next_id
                try:
                    self.proc.stdin.write(json.dumps({"id": rid, "cmd": cmd, **params}) + "\n")
                    self.proc.stdin.flush()
                except (OSError, ValueError) as e:
                    self._kill()
                    self.status, self.error = "error", "The Seed-VC worker stopped unexpectedly."
                    raise WorkerError(self.error) from e
                while True:
                    try:
                        res = self._read_json(timeout)
                    except WorkerError as e:
                        self._kill()
                        self.status, self.error = "error", str(e)
                        raise
                    if res.get("id") == rid:
                        break
                if not res.get("ok"):
                    err = WorkerError(res.get("error") or f"Seed-VC {cmd} failed")
                    err.oom = bool(res.get("oom"))
                    raise err
                return res
        finally:
            self._leave()

    def _kill(self):
        p, self.proc = self.proc, None
        if p is None:
            return
        try:
            if p.poll() is None:
                try:
                    p.stdin.write(json.dumps({"id": 0, "cmd": "shutdown"}) + "\n")
                    p.stdin.flush()
                    p.wait(timeout=2)
                except Exception:  # noqa: BLE001
                    from model_host import kill_tree  # ends the whole tree (a Windows venv python.exe is a launcher)
                    kill_tree(p)
        except Exception:  # noqa: BLE001
            pass

    def stop(self):
        with self._lock:
            self._kill()
            self.status = "stopped"


# --------------------------------------------------------------------------- pitch / quality settings
class VoiceSettings:
    """Pitch mode (auto / manual semitones) and quality presets for live and test clips. Saved to
    data/voice-settings.json; every value is validated, so a hand-edited or corrupt file falls back to defaults."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._cache: dict | None = None

    @staticmethod
    def sanitize(d: dict | None) -> dict:
        d = d if isinstance(d, dict) else {}
        out = dict(VOICE_SETTINGS_DEFAULTS)
        if d.get("pitch_mode") in ("auto", "manual", "off"):
            out["pitch_mode"] = d["pitch_mode"]
        try:
            v = float(d.get("pitch_manual", 0.0))
            if v == v:
                out["pitch_manual"] = round(max(-MAX_PITCH_SHIFT, min(MAX_PITCH_SHIFT, v)), 1)
        except (TypeError, ValueError):
            pass
        if d.get("live_quality") in LIVE_QUALITY_STEPS:
            out["live_quality"] = d["live_quality"]
        if d.get("test_quality") in TEST_QUALITY_STEPS:
            out["test_quality"] = d["test_quality"]
        if d.get("live_ref") in LIVE_REF_S:
            out["live_ref"] = d["live_ref"]
        if valid_device_pref(d.get("device")):
            out["device"] = d["device"]
        if d.get("tier") == "auto" or d.get("tier") in TIERS:
            out["tier"] = d["tier"]
        if d.get("live_mode") in LIVE_MODES:
            out["live_mode"] = d["live_mode"]
        if d.get("stream_preset") in STREAM_PRESET_NAMES:
            out["stream_preset"] = d["stream_preset"]
        try:
            b = float(d.get("mic_boost_db", 0.0))
            if b == b:
                out["mic_boost_db"] = round(max(MIC_BOOST_RANGE[0], min(MIC_BOOST_RANGE[1], b)), 1)
        except (TypeError, ValueError):
            pass
        try:
            g = float(d.get("input_gain_db", 0.0))
            if g == g:
                out["input_gain_db"] = round(max(INPUT_GAIN_RANGE[0], min(INPUT_GAIN_RANGE[1], g)), 1)
        except (TypeError, ValueError):
            pass
        try:
            th = float(d.get("vad_threshold", out["vad_threshold"]))
            if th == th and th > 0:
                out["vad_threshold"] = float(max(VAD_THRESHOLD_RANGE[0], min(VAD_THRESHOLD_RANGE[1], th)))
        except (TypeError, ValueError):
            pass
        for k in ("vmic_normalize", "comfort_noise", "noise_suppression", "auto_gain_control", "echo_cancellation"):
            if isinstance(d.get(k), bool):
                out[k] = d[k]
        return out

    def get(self) -> dict:
        with self._lock:
            if self._cache is None:
                try:
                    raw = json.loads(self.path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    raw = {}
                self._cache = self.sanitize(raw)
            return dict(self._cache)

    def update(self, changes: dict) -> dict:
        cur = self.get()
        for k, v in (changes or {}).items():
            if k not in VOICE_SETTINGS_DEFAULTS or v is None:
                continue
            if k == "pitch_mode" and v not in ("auto", "manual", "off"):
                raise ValueError("pitch_mode must be auto, manual or off")
            if k == "live_quality" and v not in LIVE_QUALITY_STEPS:
                raise ValueError("live_quality must be fast, balanced or best")
            if k == "test_quality" and v not in TEST_QUALITY_STEPS:
                raise ValueError("test_quality must be balanced, best or max")
            if k == "live_ref" and v not in LIVE_REF_S:
                raise ValueError("live_ref must be full, medium or short")
            if k == "device" and not valid_device_pref(v):
                raise ValueError("device must be auto, cpu or cuda:<number>")
            if k == "tier" and v != "auto" and v not in TIERS:
                raise ValueError("tier must be auto, cpu, small, medium or large")
            if k == "live_mode" and v not in LIVE_MODES:
                raise ValueError("live_mode must be stream or phrase")
            if k == "stream_preset" and v not in STREAM_PRESET_NAMES:
                raise ValueError("stream_preset must be low, balanced or smooth")
            if k in ("vmic_normalize", "comfort_noise", "noise_suppression", "auto_gain_control", "echo_cancellation") and not isinstance(v, bool):
                raise ValueError(f"{k} must be true or false")
            if k == "mic_boost_db":
                try:
                    f = float(v)
                except (TypeError, ValueError):
                    raise ValueError("mic_boost_db must be a number") from None
                if f != f:
                    raise ValueError("mic_boost_db must be a number")
            if k == "input_gain_db":
                try:
                    f = float(v)
                except (TypeError, ValueError):
                    raise ValueError("input_gain_db must be a number") from None
                if f != f:
                    raise ValueError("input_gain_db must be a number")
            if k == "vad_threshold":
                try:
                    f = float(v)
                except (TypeError, ValueError):
                    raise ValueError("vad_threshold must be a number") from None
                if f != f or f <= 0:
                    raise ValueError("vad_threshold must be a number")
            if k == "pitch_manual":
                try:
                    f = float(v)
                except (TypeError, ValueError):
                    raise ValueError("pitch_manual must be a number") from None
                if f != f:
                    raise ValueError("pitch_manual must be a number")
            cur[k] = v
        cur = self.sanitize(cur)
        with self._lock:
            self._cache = cur
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(cur), encoding="utf-8")
                os.replace(tmp, self.path)
            except OSError:
                pass
        return dict(cur)

    def public(self) -> dict:
        return {**self.get(), "live_steps": dict(LIVE_QUALITY_STEPS), "test_steps": dict(TEST_QUALITY_STEPS),
                "labels": dict(QUALITY_LABELS), "max_shift": MAX_PITCH_SHIFT,
                "live_ref_s": dict(LIVE_REF_S), "live_ref_labels": dict(LIVE_REF_LABELS),
                "live_modes": list(LIVE_MODES), "stream_presets": list(STREAM_PRESET_NAMES),
                "mic_boost_range": list(MIC_BOOST_RANGE),
                "input_gain_range": list(INPUT_GAIN_RANGE),
                "vad_threshold_range": list(VAD_THRESHOLD_RANGE),
                "level_scale": LEVEL_SCALE,
                "threshold_level": min(1.0, max(0.0, float(self.get()["vad_threshold"]) * LEVEL_SCALE))}


def valid_device_pref(v) -> bool:
    return isinstance(v, str) and (v in ("auto", "cpu") or bool(re.fullmatch(r"cuda:\d{1,2}", v)))


def suggest_lower_quality(current: str, recent_ratios: list[float], min_phrases: int = 3, limit: float = 1.0):
    """Live auto-suggestion: if the last `min_phrases` phrases each took longer to convert than they lasted
    (ratio = convert seconds / phrase seconds > limit) and a faster preset exists, return that preset."""
    order = ["best", "balanced", "fast"]
    if current not in order or current == "fast" or len(recent_ratios) < min_phrases:
        return None
    if all(r > limit for r in recent_ratios[-min_phrases:]):
        return order[order.index(current) + 1]
    return None


# --------------------------------------------------------------------------- engine choice
def read_preference(paths: Paths) -> str:
    try:
        v = json.loads(paths.settings.read_text(encoding="utf-8")).get("engine", "auto")
    except (OSError, ValueError, AttributeError):
        v = "auto"
    return v if v in ENGINE_CHOICES else "auto"


def write_preference(paths: Paths, engine: str) -> str:
    if engine not in ENGINE_CHOICES:
        raise ValueError(f"engine must be one of {ENGINE_CHOICES}")
    paths.data.mkdir(parents=True, exist_ok=True)
    paths.settings.write_text(json.dumps({"engine": engine}), encoding="utf-8")
    return engine


def resolve_engine(pref: str, gpu_present: bool, installed: bool, install_status: str,
                   runtime_failed: bool = False) -> dict:
    """Pure decision function. Returns {"engine", "reason", "want_install", "notice"}.

    engine        which engine converts right now ("seedvc" or "freevc")
    want_install  True when the app should start the one-time Seed-VC install
    notice        plain-language message when we fall back to FreeVC (None if not)
    """
    if pref == "freevc":
        return {"engine": "freevc", "reason": "You chose FreeVC.", "want_install": False, "notice": None}
    if not gpu_present:
        notice = ("Seed-VC needs an NVIDIA graphics card, and none was found. Using FreeVC."
                  if pref == "seedvc" else None)
        return {"engine": "freevc", "reason": "No NVIDIA GPU found.", "want_install": False, "notice": notice}
    if install_status == "unsupported":
        return {"engine": "freevc", "reason": "Seed-VC can't run on this computer.", "want_install": False,
                "notice": "Seed-VC can't run on this computer, so FreeVC is used. Open Voice engine for details."}
    if not installed:
        if install_status == "running":
            return {"engine": "freevc", "reason": "Seed-VC is still installing.", "want_install": False,
                    "notice": "Seed-VC is still installing, so FreeVC is used for now."}
        if install_status == "error":
            return {"engine": "freevc", "reason": "The Seed-VC install failed.", "want_install": False,
                    "notice": "The Seed-VC install failed, so FreeVC is used. Open Voice engine to retry."}
        return {"engine": "freevc", "reason": "Seed-VC isn't installed yet.", "want_install": True,
                "notice": "Installing Seed-VC in the background (one time, about 4.5 GB). FreeVC is used until it's ready."}
    if runtime_failed:
        return {"engine": "freevc", "reason": "Seed-VC failed to run.", "want_install": False,
                "notice": "Seed-VC stopped working, so FreeVC is used. Open Voice engine to retry."}
    return {"engine": "seedvc", "reason": "NVIDIA GPU found and Seed-VC is installed.", "want_install": False,
            "notice": None}


class EngineManager:
    """Glue between the server, the installer and the worker."""

    MAX_FAILS = 2

    def __init__(self, paths: Paths, installer: Installer | None = None, worker: Worker | None = None,
                 detect=None, gate=None):
        self.p = paths
        self.installer = installer or Installer(paths)
        self.worker = worker or Worker(paths, gate=gate)
        self.settings = VoiceSettings(paths.voice_settings)
        self._detect = detect or detect_nvidia
        self._gpu = None
        self._gpu_lock = threading.Lock()
        self.fails = 0
        self.last_error = None
        self.last_engine = None
        self.last_notice = None

    def gpu(self) -> dict:
        with self._gpu_lock:
            if self._gpu is None:
                self._gpu = self._detect()
            return self._gpu

    def preference(self) -> str:
        return read_preference(self.p)

    def set_preference(self, engine: str) -> dict:
        write_preference(self.p, engine)
        if engine == "freevc":
            self.worker.stop()  # free the GPU memory
        return self.resolve(start_install=False)

    def resolve(self, start_install: bool = False) -> dict:
        inst = self.installer
        r = resolve_engine(self.preference(), bool(self.gpu().get("present")), inst.is_installed(),
                           inst.state.get("status"), runtime_failed=self.fails >= self.MAX_FAILS)
        if r["want_install"] and start_install:
            inst.start()
        return r

    def retry(self) -> dict:
        self.fails, self.last_error = 0, None
        self.worker.status, self.worker.error = "stopped", None
        if not self.installer.is_installed() and self.installer.state.get("status") != "running":
            self.installer.start()
        return self.resolve()

    # ---- device / tier (1.4.0)
    def device_pick(self) -> dict:
        try:
            return pick_device(self.settings.get().get("device", "auto"), self.gpu())
        except Exception as e:  # noqa: BLE001  (detection must never break conversion)
            return {"device": "auto", "index": None, "gpu": None, "id": "auto", "note": f"Device detection failed ({e})."}

    def tier(self) -> dict:
        pick = self.device_pick()
        auto = "cpu" if pick["device"] == "cpu" else gpu_tier(pick.get("gpu")) if pick.get("gpu") else (
            "medium" if pick["device"] == "auto" and self.gpu().get("present") else "cpu")
        chosen = self.settings.get().get("tier", "auto")
        key = auto if chosen == "auto" else chosen
        g = pick.get("gpu")
        return {"key": key, "auto": auto, "override": chosen != "auto", **TIERS[key],
                "precision": "fp32" if pick["device"] == "cpu" else precision_for(g) if g else "fp16",
                "train_precision": "fp32" if pick["device"] == "cpu" else precision_for(g, "train") if g else "fp16"}

    def apply_device(self) -> dict:
        """Point the worker at the chosen device; restarts it (on the next request) if the choice changed."""
        pick = self.device_pick()
        env, dev = launch_env(pick)
        prec = "fp32" if dev == "cpu" else (precision_for(pick["gpu"]) if pick.get("gpu") else "fp16")
        launch = {"env": env, "device": dev, "precision": prec}
        w = self.worker
        if getattr(w, "launch", None) != launch:
            changed = getattr(w, "launch", None) is not None and getattr(w, "status", "stopped") != "stopped"
            w.launch = launch
            if changed:
                w.stop()
        return pick

    def warm(self) -> dict:
        """Start (or reuse) the worker. Raises WorkerError on failure."""
        self.apply_device()
        try:
            info = self.worker.start()
            return info
        except WorkerError as e:
            self.fails = self.MAX_FAILS
            self.last_error = str(e)
            raise

    def convert(self, source: str, target: str, out: str, purpose: str = "live", steps: int | None = None,
                semitones: float = 0.0, checkpoint: str | None = None) -> dict:
        self.apply_device()
        params = dict(LIVE_PARAMS if purpose == "live" else TEST_PARAMS)
        if purpose == "live":
            params["max_ref_s"] = LIVE_REF_S.get(self.settings.get().get("live_ref", "full"), LIVE_PARAMS["max_ref_s"])
        if checkpoint:
            params["checkpoint"] = str(checkpoint)
        if steps:
            params["diffusion_steps"] = int(steps)
        if semitones and abs(semitones) >= 0.05:
            params["semitones"] = round(max(-MAX_PITCH_SHIFT, min(MAX_PITCH_SHIFT, float(semitones))), 2)
            params["shift_method"] = SHIFT_METHOD
        try:
            res = self.worker.convert(source, target, out, params)
            self.fails = 0
            return res
        except WorkerError as e:
            self.fails += 1
            self.last_error = str(e)
            raise

    # ---------------------------------------------------------------- streaming (1.4.6)
    def stream_start(self, target: str, ref_s: float, checkpoint: str | None = None) -> dict:
        self.apply_device()
        params = {"target": str(target), "max_ref_s": float(ref_s)}
        if checkpoint:
            params["checkpoint"] = str(checkpoint)
        try:
            res = self.worker.call("stream_start", params, timeout=120.0)
            self.fails = 0
            return res
        except WorkerError as e:
            self.fails += 1
            self.last_error = str(e)
            raise

    def stream_infer(self, pcm16_b64: str, geom: dict, semitones: float = 0.0, timeout: float = 10.0) -> dict:
        """One streaming block. geom: skip_head, skip_tail, return_length, ce_dit_frames, diffusion_steps, cfg_rate."""
        params = {"pcm16": pcm16_b64, **geom}
        if semitones and abs(semitones) >= 0.05:
            params["semitones"] = round(max(-MAX_PITCH_SHIFT, min(MAX_PITCH_SHIFT, float(semitones))), 2)
        return self.worker.call("stream_infer", params, timeout=timeout)

    def stream_stop(self) -> None:
        try:
            if self.worker.alive():
                self.worker.call("stream_stop", {}, timeout=5.0)
        except WorkerError:
            pass

    def _pub_pick(self) -> dict:
        return _pub_pick_impl(self.device_pick())

    def public(self) -> dict:
        r = self.resolve(start_install=False)
        g = self.gpu()
        return {
            "preference": self.preference(), "choices": list(ENGINE_CHOICES), "labels": ENGINE_LABELS,
            "active": r["engine"], "active_label": ENGINE_LABELS[r["engine"]], "reason": r["reason"],
            "notice": r["notice"], "will_install": r["want_install"],
            "gpu": {"present": bool(g.get("present")), "name": (g.get("gpus") or [{}])[0].get("name"),
                    "error": g.get("error")},
            "install": self.installer.public(), "worker": self.worker.public(),
            "last_error": self.last_error, "fails": self.fails,
            "settings": self.settings.public(),
            "devices": device_choices(g), "device": self._pub_pick(), "tier": self.tier(),
            "tiers": {k: dict(TIERS[k]) for k in TIER_ORDER},
            "seedvc": {"commit": SEEDVC_COMMIT, "license": SEEDVC_LICENSE, "torch": TORCH_VERSION,
                       "live": LIVE_PARAMS, "test": TEST_PARAMS},
        }


def _pub_pick_impl(pick: dict) -> dict:
    g = pick.get("gpu") or {}
    return {"id": pick.get("id"), "device": pick.get("device"), "index": pick.get("index"), "name": g.get("name"),
            "memory_mb": g.get("memory_mb"), "compute_cap": g.get("compute_cap"), "note": pick.get("note")}


def tail(path: Path, lines: int = 200) -> str:
    try:
        data = Path(path).read_bytes()[-200_000:]
    except OSError:
        return ""
    return "\n".join(data.decode("utf-8", "replace").splitlines()[-lines:])
