"""Model backend for XTTS-v2 (text to speech) and FreeVC (voice conversion).

Phantom Voices 1.4.1 runs each of these in its own short-lived child process (python tts_worker.py --role xtts|vc)
so that closing the process hands ALL of its memory (RAM, the CUDA context and VRAM) back to the system when it is
idle. The same Backend class is also used in-process by the packaged .exe, which has no separate Python.

Child protocol: one JSON object per line on stdin, one reply per line on the real stdout:
  <- {"event": "ready", "device": "cuda"|"cpu", "torch": "..."}          (once, after torch is imported)
  -> {"id": 1, "cmd": "load"}                                              <- {"id": 1, "ok": true, "device": ...}
  -> {"id": 2, "cmd": "tts", "text": ..., "speaker_wav": ..., "language": "en", "out": "x.wav"}
  -> {"id": 3, "cmd": "vc", "source": "a.wav", "target": "b.wav", "out": "c.wav"}   <- {..., "sr": 24000}
  -> {"id": 4, "cmd": "unload"}   (free the model but keep the process; the parent normally just ends the process)
  -> {"id": 5, "cmd": "stats"}    <- {"loaded": bool, "device": ..., "cuda_allocated_mb": .., "cuda_reserved_mb": ..}
  -> {"id": 6, "cmd": "shutdown"}
This module imports only the standard library at load time; torch / TTS are imported inside the functions.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback

MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
VC_MODEL_NAME = "voice_conversion_models/multilingual/vctk/freevc24"
ROLES = ("xtts", "vc")


def patch_torchaudio() -> None:
    """torchaudio >= 2.9 needs torchcodec + ffmpeg libs to load wavs; soundfile is enough for our files."""
    import soundfile as sf
    import torch
    import torchaudio

    def _sf_load(path, *a, **k):
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), sr
    torchaudio.load = _sf_load


def torch_device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def release_memory() -> None:
    """gc + hand freed memory back to the OS and the GPU driver (best effort, never raises)."""
    gc.collect()
    try:
        import sys as _s
        if "torch" in _s.modules:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                try:
                    torch.cuda.ipc_collect()
                except Exception:  # noqa: BLE001
                    pass
    except Exception:  # noqa: BLE001
        pass
    trim_process_memory()


def trim_process_memory() -> None:
    """Return freed heap pages to the OS: malloc_trim on glibc, EmptyWorkingSet on Windows."""
    try:
        if sys.platform.startswith("linux"):
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        elif os.name == "nt":
            import ctypes
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = ctypes.c_void_p
            ctypes.windll.psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
            ctypes.windll.psapi.EmptyWorkingSet(k.GetCurrentProcess())
    except Exception:  # noqa: BLE001
        pass


class Backend:
    """Holds one model (role 'xtts' or 'vc'), loads it on first use and frees it on request."""

    def __init__(self, role: str):
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        self.role = role
        self.model = None
        self.device = None
        self.load_s = None

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self):
        if self.model is not None:
            return self.model
        t0 = time.time()
        patch_torchaudio()
        from TTS.api import TTS
        self.device = torch_device()
        name = MODEL_NAME if self.role == "xtts" else VC_MODEL_NAME
        self.model = TTS(name).to(self.device)
        self.load_s = round(time.time() - t0, 1)
        return self.model

    def unload(self) -> bool:
        had = self.model is not None
        self.model = None
        release_memory()
        return had

    def stats(self) -> dict:
        out = {"role": self.role, "loaded": self.loaded, "device": self.device, "load_s": self.load_s}
        try:
            if "torch" in sys.modules:
                import torch
                if torch.cuda.is_available():
                    out["cuda_allocated_mb"] = int(torch.cuda.memory_allocated() / 2**20)
                    out["cuda_reserved_mb"] = int(torch.cuda.memory_reserved() / 2**20)
        except Exception:  # noqa: BLE001
            pass
        return out

    def handle(self, req: dict) -> dict:
        cmd = req.get("cmd")
        if cmd == "ping":
            return {"ok": True}
        if cmd == "stats":
            return {"ok": True, **self.stats()}
        if cmd == "unload":
            return {"ok": True, "was_loaded": self.unload()}
        if cmd == "load":
            self.load()
            return {"ok": True, "device": self.device, "load_s": self.load_s}
        if cmd == "tts" and self.role == "xtts":
            m = self.load()
            m.tts_to_file(text=req["text"], speaker_wav=str(req["speaker_wav"]), language=req.get("language", "en"),
                          file_path=str(req["out"]))
            return {"ok": True}
        if cmd == "vc" and self.role == "vc":
            import numpy as np
            import soundfile as sf
            m = self.load()
            out = m.voice_conversion(source_wav=str(req["source"]), target_wav=str(req["target"]))
            out = np.asarray(out, dtype=np.float32).squeeze()
            sr = int(getattr(getattr(m, "synthesizer", None), "output_sample_rate", 0) or 24000)
            sf.write(str(req["out"]), out, sr, subtype="FLOAT")
            return {"ok": True, "sr": sr}
        return {"ok": False, "error": f"unknown command {cmd!r} for role {self.role}"}


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--role", required=True, choices=ROLES)
    args = p.parse_args(argv)
    proto = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)               # whatever a library prints goes to the log, never into the protocol stream
    sys.stdout = sys.stderr
    os.environ.setdefault("COQUI_TOS_AGREED", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    def emit(obj: dict) -> None:
        proto.write(json.dumps(obj) + "\n")
        proto.flush()

    b = Backend(args.role)
    try:
        import torch
        emit({"event": "ready", "device": "cuda" if torch.cuda.is_available() else "cpu", "torch": torch.__version__})
    except Exception as e:  # noqa: BLE001
        sys.stderr.write(traceback.format_exc())
        emit({"event": "fatal", "error": f"{type(e).__name__}: {e}"})
        return 2
    stdin = open(0, "r", encoding="utf-8", errors="replace", closefd=False)
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            continue
        rid = req.get("id")
        if req.get("cmd") == "shutdown":
            emit({"id": rid, "ok": True})
            break
        try:
            emit({"id": rid, **b.handle(req)})
        except Exception as e:  # noqa: BLE001
            sys.stderr.write(traceback.format_exc())
            emit({"id": rid, "ok": False, "error": f"{type(e).__name__}: {e}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
