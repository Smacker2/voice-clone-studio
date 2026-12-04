"""Audio output router: sends the SAME converted audio to a monitor output (headphones) and a
virtual-microphone output (VB-Audio Cable / BlackHole / PulseAudio null sink) at the same time.

Backends (picked automatically, override with VCS_AUDIO_BACKEND=sounddevice|pulse|mock):
  * sounddevice - Windows / macOS (PortAudio is bundled in the wheels) and Linux if libportaudio is installed
  * pulse       - Linux without PortAudio: streams raw PCM to `pacat` (PulseAudio / PipeWire-pulse)
  * mock        - in-memory sinks used by the automated tests
"""
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

VIRTUAL_RE = re.compile(r"cable|vb-audio|blackhole|voicemeeter|virtual|loopback|voice_clone_mic|null|soundflower", re.I)


# ----------------------------------------------------------------------------- helpers
def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out or len(x) == 0:
        return x
    n_out = int(round(len(x) * sr_out / sr_in))
    return np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x).astype(x.dtype)


def _to_float(pcm16: np.ndarray, volume: float) -> np.ndarray:
    return np.clip(pcm16.astype(np.float32) / 32768.0 * volume, -1.0, 1.0)


# -------------------------------------------------------------------------------- sinks
class Sink:
    """One output device with its own writer thread, so several sinks are fed in parallel."""
    def __init__(self, role: str, device_id: str, label: str):
        self.role, self.device_id, self.label = role, device_id, label
        self.q: "queue.Queue" = queue.Queue(maxsize=64)
        self.stats = {"chunks": 0, "samples": 0, "errors": 0, "last_error": None,
                      "first_write_ts": None, "last_write_ts": None, "write_log": []}
        self._stop = False
        self.thread = threading.Thread(target=self._run, daemon=True, name=f"sink-{role}")
        self.thread.start()

    def submit(self, pcm16: np.ndarray, sr: int, volume: float, chunk_id=None):
        try:
            self.q.put_nowait((pcm16, sr, volume, chunk_id, time.time()))
        except queue.Full:
            self.stats["errors"] += 1
            self.stats["last_error"] = "output buffer full (device too slow); chunk dropped"

    def _run(self):
        while not self._stop:
            item = self.q.get()
            if item is None:
                break
            pcm16, sr, vol, chunk_id, t_sub = item
            t0 = time.time()
            try:
                self.write(pcm16, sr, vol)
            except Exception as e:  # noqa: BLE001
                self.stats["errors"] += 1
                self.stats["last_error"] = f"{type(e).__name__}: {e}"
                continue
            t1 = time.time()
            s = self.stats
            s["chunks"] += 1
            s["samples"] += int(len(pcm16))
            s["first_write_ts"] = s["first_write_ts"] or t0
            s["last_write_ts"] = t1
            s["write_log"] = (s["write_log"] + [{"chunk": chunk_id, "submitted": t_sub, "write_start": t0, "write_end": t1}])[-50:]

    def write(self, pcm16, sr, vol):  # pragma: no cover - overridden
        raise NotImplementedError

    def close(self):
        self._stop = True
        self.q.put(None)


class PulseSink(Sink):
    def __init__(self, role, device_id, label):
        self.proc = None
        self._rate = None
        super().__init__(role, device_id, label)

    def _open(self, sr):
        self._close_proc()
        sink = self.device_id.split(":", 1)[1]
        cmd = ["pacat", "--playback", f"--device={sink}", "--format=s16le", f"--rate={sr}", "--channels=1",
               "--latency-msec=100", f"--client-name=PhantomVoices-{self.role}", f"--stream-name={self.role}"]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self._rate = sr

    def _close_proc(self):
        if self.proc:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=2)
            except Exception:  # noqa: BLE001
                self.proc.kill()
            self.proc = None

    def write(self, pcm16, sr, vol):
        if self.proc is None or self.proc.poll() is not None or self._rate != sr:
            self._open(sr)
        data = np.clip(pcm16.astype(np.float32) * vol, -32768, 32767).astype("<i2").tobytes()
        self.proc.stdin.write(data)
        self.proc.stdin.flush()

    def close(self):
        super().close()
        self._close_proc()


class SoundDeviceSink(Sink):
    def __init__(self, role, device_id, label):
        self.stream = None
        self._dev_sr = None
        super().__init__(role, device_id, label)

    def _open(self):
        import sounddevice as sd
        idx = int(self.device_id.split(":", 1)[1])
        info = sd.query_devices(idx)
        self._dev_sr = int(info["default_samplerate"])
        self._ch = 2 if info["max_output_channels"] >= 2 else 1
        self.stream = sd.OutputStream(device=idx, samplerate=self._dev_sr, channels=self._ch, dtype="float32")
        self.stream.start()

    def write(self, pcm16, sr, vol):
        if self.stream is None:
            self._open()
        x = _resample(_to_float(pcm16, vol), sr, self._dev_sr)
        if self._ch == 2:
            x = np.stack([x, x], axis=1)
        else:
            x = x.reshape(-1, 1)
        self.stream.write(np.ascontiguousarray(x))

    def close(self):
        super().close()
        try:
            if self.stream:
                self.stream.stop(); self.stream.close()
        except Exception:  # noqa: BLE001
            pass


class MockSink(Sink):
    """Collects what it would have played (used by tests and when no audio hardware exists)."""
    def __init__(self, role, device_id, label):
        self.received = []
        super().__init__(role, device_id, label)

    def write(self, pcm16, sr, vol):
        self.received.append((time.time(), sr, np.clip(pcm16.astype(np.float32) * vol, -32768, 32767).astype("<i2")))
        time.sleep(0.01)


# ---------------------------------------------------------------------------- backends
def _backend_name() -> str:
    forced = os.environ.get("VCS_AUDIO_BACKEND")
    if forced:
        return forced
    try:
        import sounddevice  # noqa: F401
        return "sounddevice"
    except Exception:  # noqa: BLE001  (OSError when PortAudio is missing)
        pass
    if sys.platform.startswith("linux") and shutil.which("pacat") and shutil.which("pactl"):
        return "pulse"
    return "none"


def _pulse_devices():
    out = subprocess.run(["pactl", "list", "sinks"], capture_output=True, text=True, timeout=5).stdout
    devs, cur = [], {}
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("Name:"):
            if cur.get("name"):
                devs.append(cur)
            cur = {"name": line.split(":", 1)[1].strip()}
        elif line.startswith("Description:"):
            cur["desc"] = line.split(":", 1)[1].strip()
    if cur.get("name"):
        devs.append(cur)
    default = ""
    try:
        default = subprocess.run(["pactl", "get-default-sink"], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    return [{"id": "pa:" + d["name"], "name": d.get("desc") or d["name"], "raw": d["name"],
             "default": d["name"] == default} for d in devs]


def _sd_devices():
    import sounddevice as sd
    devs = sd.query_devices()
    try:
        host = devs[sd.default.device[1]]["hostapi"]
    except Exception:  # noqa: BLE001
        host = None
    out = []
    default_out = sd.default.device[1]
    for i, d in enumerate(devs):
        if d["max_output_channels"] < 1 or (host is not None and d["hostapi"] != host):
            continue
        out.append({"id": f"sd:{i}", "name": d["name"], "raw": d["name"], "default": i == default_out})
    return out


class Router:
    def __init__(self, config_path=None):
        self.backend = _backend_name()
        self.config_path = config_path
        self.cfg = {"monitor_enabled": True, "monitor_device": "browser", "monitor_volume": 0.8, "virtual_device": ""}
        if config_path and os.path.exists(config_path):
            try:
                self.cfg.update(json.load(open(config_path)))
            except Exception:  # noqa: BLE001
                pass
        self.sinks: dict = {}
        self.mock_devices = None
        self.lock = threading.Lock()
        self._autodetected = False

    # ---- devices
    def devices(self):
        try:
            if self.backend == "pulse":
                devs = _pulse_devices()
            elif self.backend == "sounddevice":
                devs = _sd_devices()
            elif self.backend == "mock":
                devs = self.mock_devices or [{"id": "mock:headphones", "name": "Mock Headphones", "raw": "headphones", "default": True},
                                              {"id": "mock:cable", "name": "CABLE Input (VB-Audio Virtual Cable)", "raw": "cable", "default": False}]
            else:
                devs = []
        except Exception:  # noqa: BLE001
            devs = []
        for d in devs:
            d["virtual"] = bool(VIRTUAL_RE.search(d["name"] + " " + d.get("raw", "")))
        return devs

    def _recommend(self, devs):
        virt = [d for d in devs if d["virtual"]]
        for pat in ("cable input", "blackhole", "voice_clone_mic", "voicemeeter input"):
            for d in virt:
                if pat in (d["name"] + d["raw"]).lower():
                    return d["id"]
        return virt[0]["id"] if virt else ""

    def status(self):
        devs = self.devices()
        if not self._autodetected:
            self._autodetected = True
            if not self.cfg.get("virtual_device"):
                self.cfg["virtual_device"] = self._recommend(devs)
        by_id = {d["id"]: d for d in devs}
        v = by_id.get(self.cfg.get("virtual_device"))
        hint = ""
        if v:
            low = (v["name"] + v["raw"]).lower()
            if "cable input" in low:
                hint = "In Discord set Input Device to 'CABLE Output (VB-Audio Virtual Cable)'."
            elif "blackhole" in low:
                hint = "In Discord set Input Device to the same BlackHole device."
            elif "voice_clone_mic" in low:
                hint = "In Discord set Input Device to 'Voice_Clone_Mic' (monitor / remapped source)."
            else:
                hint = "In Discord select the matching input side of this virtual device as your microphone."
        mon = by_id.get(self.cfg.get("monitor_device"))
        return {
            "backend": self.backend,
            "available": self.backend != "none",
            "devices": devs,
            "config": dict(self.cfg),
            "virtual_ready": bool(v),
            "virtual_status": (f"Virtual mic: {v['name']} - ready" if v else "Virtual mic: not found, see setup"),
            "virtual_hint": hint,
            "monitor_status": ("Monitor: this browser's output" if self.cfg.get("monitor_device") == "browser"
                               else f"Monitor: {mon['name']}" if mon else "Monitor: device not found"),
            "recommended_virtual": self._recommend(devs),
            "stats": {r: {"chunks": s.stats["chunks"], "errors": s.stats["errors"], "last_error": s.stats["last_error"]}
                      for r, s in self.sinks.items()},
        }

    def configure(self, **kw):
        with self.lock:
            for k in ("monitor_enabled", "monitor_device", "monitor_volume", "virtual_device"):
                if k in kw and kw[k] is not None:
                    self.cfg[k] = kw[k]
            self.cfg["monitor_volume"] = float(min(1.0, max(0.0, self.cfg["monitor_volume"])))
            for role in list(self.sinks):
                want = self._wanted(role)
                if self.sinks[role].device_id != want:
                    self.sinks.pop(role).close()
            if self.config_path:
                try:
                    json.dump(self.cfg, open(self.config_path, "w"))
                except OSError:
                    pass

    def _wanted(self, role):
        if role == "monitor":
            if not self.cfg["monitor_enabled"] or self.cfg["monitor_device"] in ("", "browser"):
                return None
            return self.cfg["monitor_device"]
        return self.cfg.get("virtual_device") or None

    def _sink(self, role):
        dev = self._wanted(role)
        if not dev:
            return None
        s = self.sinks.get(role)
        if s and s.device_id == dev:
            return s
        if s:
            s.close()
        kind = dev.split(":", 1)[0]
        cls = {"pa": PulseSink, "sd": SoundDeviceSink, "mock": MockSink}.get(kind)
        if cls is None:
            return None
        s = cls(role, dev, dev)
        self.sinks[role] = s
        return s

    # ---- playing: the same chunk goes to every active sink
    def play(self, pcm16: np.ndarray, sr: int, chunk_id=None) -> dict:
        delivered = {"monitor": False, "virtual": False}
        with self.lock:
            mon = self._sink("monitor")
            vir = self._sink("virtual")
            if mon and vir and mon.device_id == vir.device_id:
                mon = None  # same device selected twice: play once, never double up
            vol = self.cfg["monitor_volume"]
            if mon:
                mon.submit(pcm16, sr, vol, chunk_id); delivered["monitor"] = True
            if vir:
                vir.submit(pcm16, sr, 1.0, chunk_id); delivered["virtual"] = True   # virtual mic always full level
        return delivered

    def test_tone(self):
        sr = 24000
        t = np.arange(sr) / sr
        tone = (np.sin(2 * np.pi * 440 * t) * 0.3 * 32767 * np.minimum(1, np.minimum(t, 1 - t) * 20)).astype(np.int16)
        return self.play(tone, sr, chunk_id="test-tone")

    def close(self):
        for s in self.sinks.values():
            s.close()
        self.sinks.clear()
