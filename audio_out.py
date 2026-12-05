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

from loudness import VmicProcessor, comfort_noise_block

VIRTUAL_RE = re.compile(r"cable|vb-audio|blackhole|voicemeeter|virtual|loopback|voice_clone_mic|null|soundflower", re.I)


# ----------------------------------------------------------------------------- helpers
def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out or len(x) == 0:
        return x
    n_out = int(round(len(x) * sr_out / sr_in))
    return np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x).astype(x.dtype)


def _to_float(pcm16: np.ndarray, volume: float) -> np.ndarray:
    return np.clip(pcm16.astype(np.float32) / 32768.0 * volume, -1.0, 1.0)


def channel_candidates(role: str, max_out: int) -> list[int]:
    """Channel counts to try when opening a device (1.4.6). The virtual cable gets the same audio on EVERY
    channel it has (VB-Cable's 16-channel "CABLE In 16ch", or a renamed "Speakers (VB-Audio Virtual Cable)" with
    a multi-channel mix format, otherwise left Discord with silence on all but channel 1). A monitor gets stereo."""
    m = max(1, int(max_out or 1))
    if role == "virtual":
        cands = [min(m, 32), 8, 2, 1]
    else:
        cands = [2, 1]
    out = []
    for c in cands:
        if 1 <= c <= m and c not in out:
            out.append(c)
    return out or [1]


def fill_channels(y: np.ndarray, ch: int) -> np.ndarray:
    """Mono -> (n, ch), the same signal on every channel."""
    y = np.asarray(y, dtype=np.float32).reshape(-1, 1)
    return np.ascontiguousarray(np.repeat(y, ch, axis=1)) if ch > 1 else np.ascontiguousarray(y)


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

    def submit(self, pcm16: np.ndarray, sr: int, volume: float, chunk_id=None, stream: dict | None = None):
        try:
            self.q.put_nowait((pcm16, sr, volume, chunk_id, time.time(), stream))
        except queue.Full:
            self.stats["errors"] += 1
            self.stats["last_error"] = "output buffer full (device too slow); chunk dropped"

    def _run(self):
        while not self._stop:
            item = self.q.get()
            if item is None:
                break
            pcm16, sr, vol, chunk_id, t_sub, stream = item
            t0 = time.time()
            try:
                if stream is not None:
                    self.write_stream(pcm16, sr, vol, stream)
                else:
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

    def write_stream(self, pcm16, sr, vol, opts: dict):
        """1.4.6 streaming blocks. Default: same as write(); the sound-device sink overrides it with a
        callback stream fed from a jitter buffer, so blocks join without gaps."""
        self.write(pcm16, sr, vol)

    def stream_level_s(self) -> float:
        return 0.0

    def stream_stats(self) -> dict | None:
        return None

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
        self._counted = False
        self.cb_stream = None
        self.jbuf = None
        self._rs = None
        self._ch = 1
        self.comfort_noise = False
        self._rng = np.random.default_rng()
        super().__init__(role, device_id, label)

    def _open(self):
        global _SD_OPEN
        import sounddevice as sd
        with _SD_LOCK:
            # 1.4.5: re-scan first (Windows reorders devices when the default changes), then turn the stable
            # identity into a PortAudio index. Never trust an index remembered from an earlier scan.
            _sd_refresh(force=True)
            idx = resolve_sd_index(self.device_id)
            info = sd.query_devices(idx)
            self._dev_sr = int(info["default_samplerate"])   # the device's native rate: no rate change in the driver
            err = None
            for ch in channel_candidates(self.role, info["max_output_channels"]):
                try:
                    self.stream = sd.OutputStream(device=idx, samplerate=self._dev_sr, channels=ch, dtype="float32")
                    self._ch = ch
                    break
                except Exception as e:  # noqa: BLE001  (some drivers refuse a channel count; try the next)
                    err = e
                    self.stream = None
            if self.stream is None:
                raise err or RuntimeError("could not open the output device")
            self.stream.start()
            _SD_OPEN += 1
            self._counted = True

    def write(self, pcm16, sr, vol):
        if getattr(self, "cb_stream", None) is not None:   # back to phrase mode: let the stream drain, then switch
            t_end = time.time() + min(1.0, self.stream_level_s() + 0.05)
            while self.stream_level_s() > 0 and time.time() < t_end:
                time.sleep(0.01)
            self._close_cb()
        if self.stream is None:
            self._open()
        x = _resample(_to_float(pcm16, vol), sr, self._dev_sr)
        self.stream.write(fill_channels(x, self._ch))

    # ---- 1.4.6 streaming: callback output stream + jitter buffer (no gaps or clicks between blocks)
    def _close_blocking(self):
        global _SD_OPEN
        try:
            if self.stream:
                self.stream.stop(); self.stream.close()
        except Exception:  # noqa: BLE001
            pass
        self.stream = None
        with _SD_LOCK:
            if self._counted:
                self._counted = False
                _SD_OPEN = max(0, _SD_OPEN - 1)

    def _close_cb(self):
        global _SD_OPEN
        cb = getattr(self, "cb_stream", None)
        self.cb_stream = None
        if cb is not None:
            try:
                cb.stop(); cb.close()
            except Exception:  # noqa: BLE001
                pass
            with _SD_LOCK:
                _SD_OPEN = max(0, _SD_OPEN - 1)

    def _open_cb(self, target_s: float):
        global _SD_OPEN
        import sounddevice as sd
        from live_stream import JitterBuffer
        with _SD_LOCK:
            _sd_refresh(force=True)
            idx = resolve_sd_index(self.device_id)
            info = sd.query_devices(idx)
            self._dev_sr = int(info["default_samplerate"])
            self.jbuf = JitterBuffer(self._dev_sr, target_s=target_s)
            jb = self.jbuf
            sink = self

            def callback(outdata, frames, _time, _status):
                y = jb.pull(frames)
                if sink.comfort_noise:      # optional noise floor (virtual mic only), also fills gaps
                    y = y + comfort_noise_block(frames, sink._rng)
                outdata[:] = y.reshape(-1, 1)   # every channel gets the same audio
            err = None
            self.cb_stream = None
            for ch in channel_candidates(self.role, info["max_output_channels"]):
                try:
                    self.cb_stream = sd.OutputStream(device=idx, samplerate=self._dev_sr, channels=ch, dtype="float32",
                                                     latency="low", callback=callback)
                    self._ch = ch
                    break
                except Exception as e:  # noqa: BLE001
                    err = e
            if self.cb_stream is None:
                raise err or RuntimeError("could not open the output device")
            self.cb_stream.start()
            _SD_OPEN += 1
        self._rs = None

    def write_stream(self, pcm16, sr, vol, opts):
        from live_stream import StreamResampler
        if self.stream is not None:          # a phrase-mode stream is open on this device: switch over
            self._close_blocking()
        target = float(opts.get("jitter_s", 0.07))
        if getattr(self, "cb_stream", None) is None:
            self._open_cb(target)
        elif abs(self.jbuf.target / self.jbuf.sr - target) > 0.001:
            self.jbuf.set_target(target)
        if self._rs is None or self._rs.sr_in != sr:
            self._rs = StreamResampler(sr, self._dev_sr)
        self.jbuf.push(self._rs.process(_to_float(pcm16, vol)))

    def stream_level_s(self) -> float:
        jb = getattr(self, "jbuf", None)
        return jb.level_s() if jb is not None and getattr(self, "cb_stream", None) is not None else 0.0

    def stream_stats(self) -> dict | None:
        jb = getattr(self, "jbuf", None)
        return jb.stats() if jb is not None else None

    def close(self):
        global _SD_OPEN
        super().close()
        self._close_cb()
        try:
            if self.stream:
                self.stream.stop(); self.stream.close()
        except Exception:  # noqa: BLE001
            pass
        with _SD_LOCK:
            if self._counted:
                self._counted = False
                _SD_OPEN = max(0, _SD_OPEN - 1)
        self.stream = None


class MockSink(Sink):
    """Collects what it would have played (used by tests and when no audio hardware exists)."""
    def __init__(self, role, device_id, label):
        self.received = []
        self.stream_blocks = 0
        super().__init__(role, device_id, label)

    def write_stream(self, pcm16, sr, vol, opts):
        self.stream_blocks += 1
        self.write(pcm16, sr, vol)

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


# 1.4.5: output devices are remembered by a STABLE identity, never by PortAudio index. On Windows the index order
# shifts whenever the default device changes (or a driver is added), so "sd:8" could silently become another device.
# The id is "sdn:" + the device's full name; MME cuts names at 31 characters, so the full WASAPI name of the same
# device is used when there is one. The index is looked up again every time a stream is opened.
_SD_LOCK = threading.RLock()
_SD_OPEN = 0            # streams currently open: PortAudio cannot be re-scanned while any of them is running
_SD_LAST = 0.0


def _sd_refresh(force: bool = False) -> bool:
    """Re-scan the devices (sd._terminate/_initialize). Skipped while a stream is open; throttled unless forced."""
    global _SD_LAST
    import sounddevice as sd
    with _SD_LOCK:
        if _SD_OPEN > 0:
            return False
        if not force and time.monotonic() - _SD_LAST < 2.0:
            return False
        try:
            sd._terminate()
            sd._initialize()
        except Exception:  # noqa: BLE001
            return False
        _SD_LAST = time.monotonic()
        return True


def _sd_outputs() -> list[dict]:
    import sounddevice as sd
    devs = sd.query_devices()
    try:
        hostapis = sd.query_hostapis()
    except Exception:  # noqa: BLE001
        hostapis = []

    def is_wasapi(d):
        try:
            return "wasapi" in hostapis[d["hostapi"]]["name"].lower()
        except Exception:  # noqa: BLE001
            return False
    try:
        host = devs[sd.default.device[1]]["hostapi"]
    except Exception:  # noqa: BLE001
        host = None
    full_names = [d["name"] for d in devs if d["max_output_channels"] >= 1 and is_wasapi(d)]
    default_out = sd.default.device[1]
    out, seen = [], {}
    for i, d in enumerate(devs):
        if d["max_output_channels"] < 1 or (host is not None and d["hostapi"] != host):
            continue
        name = d["name"]
        if not is_wasapi(d) and len(name) >= 30:      # MME truncates at 31 characters
            cands = sorted({f for f in full_names if f.startswith(name) and f != name})
            if len(cands) == 1:
                name = cands[0]
        n = seen[name] = seen.get(name, 0) + 1
        key = name if n == 1 else f"{name} #{n}"       # two identical names: keep them apart in list order
        out.append({"id": "sdn:" + key, "name": name, "raw": name, "default": i == default_out, "index": i})
    return out


def _sd_devices():
    _sd_refresh()          # throttled; never while a stream is open
    return _sd_outputs()


def resolve_sd_index(device_id: str) -> int:
    """Current PortAudio index of a remembered output device. Raises if it is not connected."""
    outs = _sd_outputs()
    for d in outs:
        if d["id"] == device_id:
            return d["index"]
    if device_id.startswith("sdn:"):
        key = device_id[4:]
        near = [d for d in outs if d["name"].startswith(key) or key.startswith(d["name"])]
        if len(near) == 1:
            return near[0]["index"]
        raise RuntimeError(f"The output device “{key}” is not connected right now.")
    m = re.fullmatch(r"sd:(\d+)", device_id)       # legacy numbered id that was never migrated
    if m:
        return int(m.group(1))
    raise RuntimeError(f"Unknown output device {device_id!r}")


# 1.4.5: the self-monitor must never play into a virtual cable (it would loop the voice back into the cable, and on a
# PC where the cable is the Windows default output it used to). "Auto" picks the best REAL output: a USB headset or
# other external device first, a plain headphone/speaker jack next, digital / HDMI / monitor outputs last.
_EXTERNAL_RE = re.compile(r"usb|headset|razer|logitech|steelseries|corsair|hyperx|jabra|plantronics|arctis|airpods|bluetooth|wireless|dac\b|focusrite|scarlett", re.I)
_JACK_RE = re.compile(r"headphone|headset|speaker|realtek|high definition audio", re.I)
_DIGITAL_RE = re.compile(r"s/pdif|spdif|digital|hdmi|displayport|nvidia|display|optical|monitor", re.I)


def monitor_score(d: dict) -> int:
    name = (d.get("name") or "") + " " + (d.get("raw") or "")
    score = 20
    if _DIGITAL_RE.search(name):
        score = 5
    elif _EXTERNAL_RE.search(name):
        score = 100
    elif re.search(r"headphone", name, re.I):
        score = 60
    elif _JACK_RE.search(name):
        score = 40
    return score + (1 if d.get("default") else 0)


def pick_monitor(devs):
    """Best real (non-virtual) output device, or None when only virtual ones exist."""
    real = [d for d in devs if not d.get("virtual")]
    return max(real, key=monitor_score) if real else None


class Router:
    def __init__(self, config_path=None):
        self.backend = _backend_name()
        self.config_path = config_path
        self.cfg = {"monitor_enabled": True, "monitor_device": "auto", "monitor_volume": 0.8, "virtual_device": "",
                    "monitor_chosen": False}
        if config_path and os.path.exists(config_path):
            try:
                self.cfg.update(json.load(open(config_path)))
            except Exception:  # noqa: BLE001
                pass
        if self.cfg.get("monitor_device") in ("", "browser") and not self.cfg.get("monitor_chosen"):
            self.cfg["monitor_device"] = "auto"   # the old default "browser" played on the Windows default output (maybe a cable)
        self._mon = None
        self.sinks: dict = {}
        self.vmic = VmicProcessor()      # 1.4.6: loudness + limiter on the virtual-mic path only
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
        if self.backend == "sounddevice" and any(self._LEGACY.fullmatch(self.cfg.get(k) or "") for k in ("monitor_device", "virtual_device")):
            self._migrate_legacy_ids(devs)
        return devs

    def refresh_devices(self):
        """Re-scan the sound devices (PortAudio only lists devices that existed when it started, so a
        just-installed driver is invisible until it is restarted). Open sinks are closed first and reopen on demand.
        Devices are remembered by name, so nothing needs re-mapping afterwards."""
        if self.backend != "sounddevice":
            return
        with self.lock:
            self._mon = None
            for role in list(self.sinks):
                try:
                    self.sinks.pop(role).close()
                except Exception:  # noqa: BLE001
                    pass
            _sd_refresh(force=True)

    _LEGACY = re.compile(r"sd:\d+")

    def _migrate_legacy_ids(self, devs):
        """Old configs stored 'sd:N' indexes, which are not trustworthy (the order shifts). The monitor goes back to Auto;
        the virtual-mic output keeps the device only if the number still points at a virtual cable."""
        changed = False
        for k in ("monitor_device", "virtual_device"):
            v = self.cfg.get(k) or ""
            if not self._LEGACY.fullmatch(v):
                continue
            changed = True
            if k == "monitor_device":
                self.cfg[k], self.cfg["monitor_chosen"] = "auto", False
            else:
                d = next((x for x in devs if x.get("index") == int(v[3:])), None)
                self.cfg[k] = d["id"] if d and d.get("virtual") else ""
                if not self.cfg[k]:
                    self._autodetected = False       # let the recommender pick the cable again
        if changed:
            self._mon = None
            self._save()

    def _save(self):
        if self.config_path:
            try:
                json.dump(self.cfg, open(self.config_path, "w"))
            except OSError:
                pass

    def _recommend(self, devs):
        virt = [d for d in devs if d["virtual"]]
        for pat in ("cable input",):
            for d in virt:
                if pat in (d["name"] + d["raw"]).lower():
                    return d["id"]
        # 1.4.5: a renamed VB-Cable input ("Speakers (VB-Audio Virtual Cable)") beats the separate 16-channel cable
        for d in virt:
            low = (d["name"] + d["raw"]).lower()
            if "virtual cable" in low and "16 ch" not in low:
                return d["id"]
        for pat in ("blackhole", "voice_clone_mic", "voicemeeter input"):
            for d in virt:
                if pat in (d["name"] + d["raw"]).lower():
                    return d["id"]
        plain = [d for d in virt if "16 ch" not in (d["name"] + d["raw"]).lower()]
        return (plain or virt)[0]["id"] if virt else ""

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
        mdev = self.cfg.get("monitor_device")
        mon = by_id.get(mdev)
        if mdev in ("", "auto"):
            mon = pick_monitor(devs)
        elif mon and mon.get("virtual"):
            mon = pick_monitor(devs)
        default_out = next((d for d in devs if d.get("default")), None)
        warn = ""
        if mdev == "browser" and default_out and default_out.get("virtual"):
            warn = ("The browser plays on the Windows default output, which is a virtual cable (" + default_out["name"] +
                    "). Pick your real speakers or headset instead.")
        return {
            "backend": self.backend,
            "available": self.backend != "none",
            "devices": devs,
            "config": dict(self.cfg),
            "virtual_ready": bool(v),
            "virtual_status": (f"Virtual mic: {v['name']} - ready" if v else "Virtual mic: not found, see setup"),
            "virtual_hint": hint,
            "monitor_status": ("Monitor: this browser's output" if mdev == "browser"
                               else (f"Monitor: {mon['name']}" + (" (auto)" if mdev in ("", "auto") else "")) if mon
                               else "Monitor: no real speakers or headset found" if mdev in ("", "auto") else "Monitor: device not found"),
            "monitor_resolved": (mon or {}).get("id"),
            "monitor_warning": warn,
            "recommended_virtual": self._recommend(devs),
            "stats": {r: {"chunks": s.stats["chunks"], "errors": s.stats["errors"], "last_error": s.stats["last_error"]}
                      for r, s in self.sinks.items()},
        }

    def configure(self, **kw):
        with self.lock:
            for k in ("monitor_enabled", "monitor_device", "monitor_volume", "virtual_device"):
                if k in kw and kw[k] is not None:
                    self.cfg[k] = kw[k]
            md = self.cfg.get("monitor_device")
            if md in ("", "auto"):
                self.cfg["monitor_device"] = "auto"
            elif "monitor_device" in kw and kw["monitor_device"] is not None:
                self.cfg["monitor_chosen"] = True
                if md != "browser":
                    chosen = next((d for d in self.devices() if d["id"] == md), None)
                    if chosen and chosen.get("virtual"):
                        self.cfg["monitor_device"] = "auto"      # never monitor into a virtual cable
                        self.cfg["monitor_chosen"] = False
            self._mon = None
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
            if not self.cfg["monitor_enabled"] or self.cfg["monitor_device"] == "browser":
                return None
            if self._mon is None:
                md = self.cfg["monitor_device"]
                devs = self.devices()
                if md in ("", "auto"):
                    pick = pick_monitor(devs)
                    self._mon = pick["id"] if pick else ""
                else:
                    d = next((x for x in devs if x["id"] == md), None)
                    pick = pick_monitor(devs) if d and d.get("virtual") else None   # never monitor into a virtual cable
                    self._mon = pick["id"] if pick else ("" if d and d.get("virtual") else md)
            return self._mon or None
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
        cls = {"pa": PulseSink, "sd": SoundDeviceSink, "sdn": SoundDeviceSink, "mock": MockSink}.get(kind)
        if cls is None:
            return None
        s = cls(role, dev, dev)
        self.sinks[role] = s
        return s

    # ---- playing: the same chunk goes to every active sink
    def set_vmic(self, boost_db=None, normalize=None, comfort_noise=None) -> dict:
        """Mic boost (dB), loudness normalisation and the comfort-noise floor for the virtual mic."""
        with self.lock:
            self.vmic.configure(boost_db=boost_db, normalize=normalize, comfort_noise=comfort_noise)
            s = self.sinks.get("virtual")
            if s is not None and hasattr(s, "comfort_noise"):
                s.comfort_noise = self.vmic.comfort_noise
            return self.vmic.public()

    def _vmic_pcm(self, pcm16: np.ndarray, sr: int) -> np.ndarray:
        y = self.vmic.process(pcm16.astype(np.float32) / 32768.0, sr)
        return np.round(y * 32767).astype(np.int16)

    def _virtual_sink(self):
        vir = self._sink("virtual")
        if vir is not None and hasattr(vir, "comfort_noise"):
            vir.comfort_noise = self.vmic.comfort_noise
        return vir

    def play(self, pcm16: np.ndarray, sr: int, chunk_id=None) -> dict:
        delivered = {"monitor": False, "virtual": False}
        with self.lock:
            mon = self._sink("monitor")
            vir = self._virtual_sink()
            if mon and vir and mon.device_id == vir.device_id:
                mon = None  # same device selected twice: play once, never double up
            vol = self.cfg["monitor_volume"]
            if mon:
                mon.submit(pcm16, sr, vol, chunk_id); delivered["monitor"] = True
            if vir:   # virtual mic always full level, loudness-normalised and limited (1.4.6)
                vir.submit(self._vmic_pcm(pcm16, sr), sr, 1.0, chunk_id); delivered["virtual"] = True
        return delivered

    def play_stream(self, pcm16: np.ndarray, sr: int, jitter_s: float = 0.07, chunk_id=None) -> dict:
        """1.4.6 streaming blocks: same routing as play() (monitor never a cable, virtual mic at full level),
        but each sound card plays from a jitter buffer so consecutive blocks join seamlessly."""
        delivered = {"monitor": False, "virtual": False}
        opts = {"jitter_s": float(jitter_s)}
        with self.lock:
            mon = self._sink("monitor")
            vir = self._virtual_sink()
            if mon and vir and mon.device_id == vir.device_id:
                mon = None
            vol = self.cfg["monitor_volume"]
            if mon:
                mon.submit(pcm16, sr, vol, chunk_id, stream=opts); delivered["monitor"] = True
            if vir:
                vir.submit(self._vmic_pcm(pcm16, sr), sr, 1.0, chunk_id, stream=opts); delivered["virtual"] = True
        return delivered

    def stream_level_s(self) -> float:
        """Audio queued in the output jitter buffers (the largest of monitor / virtual mic)."""
        with self.lock:
            sinks = list(self.sinks.values())
        return max([s.stream_level_s() for s in sinks] or [0.0])

    def stream_stats(self) -> dict:
        with self.lock:
            items = list(self.sinks.items())
        return {role: st for role, s in items if (st := s.stream_stats())}

    def monitor_in_browser(self) -> bool:
        return bool(self.cfg.get("monitor_enabled")) and self.cfg.get("monitor_device") == "browser"

    def test_tone(self):
        sr = 24000
        t = np.arange(sr) / sr
        tone = (np.sin(2 * np.pi * 440 * t) * 0.3 * 32767 * np.minimum(1, np.minimum(t, 1 - t) * 20)).astype(np.int16)
        return self.play(tone, sr, chunk_id="test-tone")

    def close(self):
        for s in self.sinks.values():
            s.close()
        self.sinks.clear()
