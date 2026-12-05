"""Make the virtual microphone the system default recording device while Live runs, then put things back.

Discord's Input Device is "Default" out of the box, and "Default" follows the operating system's default recording
device. So the app does not touch Discord at all: while Live is running it points the OS default at the virtual
cable's output side (Windows: CABLE Output, both the Console and the Communications default; macOS: BlackHole 2ch
via SwitchAudioSource when that tool is installed), and it puts your own default microphone back when Live stops,
when the toggle is turned off, when the app quits, and (if the app was killed) the next time it starts.

The previous defaults are written to data/discord_mic_state.json BEFORE anything is changed, so a crash cannot lose them.
A default is only restored when it still points at the cable (if you changed it yourself in the meantime, your choice wins).
The OS calls are behind a small backend object so tests run anywhere without touching real devices.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

SETTINGS_NAME = "discord_settings.json"
STATE_NAME = "discord_mic_state.json"
VIRTUAL_RE = re.compile(r"cable|vb-audio|blackhole|voicemeeter|virtual|loopback|voice_clone|soundflower|\bnull\b", re.I)


def is_virtual_name(name: str) -> bool:
    return bool(VIRTUAL_RE.search(name or ""))


# ------------------------------------------------------------------ backends
class WindowsBackend:
    """Windows: IPolicyConfig through ctypes (winaudio.py). Two roles: console and communications."""
    name = "windows"
    roles = ("console", "communications")
    target_hint = "cable output"
    target_label = "CABLE Output"

    def __init__(self):
        import winaudio
        self.w = winaudio

    def available(self) -> bool:
        return bool(self.w.IS_WINDOWS)

    def list_inputs(self):
        return self.w.list_endpoints(self.w.E_CAPTURE)

    def get_default(self, role: str):
        return self.w.get_default(self.w.ROLES[role], self.w.E_CAPTURE)

    def set_default(self, device_id: str, role: str):
        self.w.set_default(device_id, self.w.ROLES[role])


class MacBackend:
    """macOS: SwitchAudioSource (brew install switchaudio-osx), optional. One default input, so one role."""
    name = "macos"
    roles = ("console",)
    target_hint = "blackhole"
    target_label = "BlackHole 2ch"

    def __init__(self, run=None, which=None):
        self._run = run or self._real_run
        self._which = which or shutil.which

    @staticmethod
    def _real_run(args):
        r = subprocess.run(args, capture_output=True, text=True, timeout=10)
        return r.returncode, (r.stdout or "").strip()

    def available(self) -> bool:
        return bool(self._which("SwitchAudioSource"))

    def list_inputs(self):
        code, out = self._run(["SwitchAudioSource", "-a", "-t", "input"])
        if code != 0:
            return []
        return [{"id": ln.strip(), "name": ln.strip()} for ln in out.splitlines() if ln.strip()]

    def get_default(self, role: str):
        code, out = self._run(["SwitchAudioSource", "-c", "-t", "input"])
        return out or None if code == 0 else None

    def set_default(self, device_id: str, role: str):
        code, out = self._run(["SwitchAudioSource", "-t", "input", "-s", device_id])
        if code != 0:
            raise OSError(out or "SwitchAudioSource failed")


def default_backend():
    if sys.platform.startswith("win"):
        return WindowsBackend()
    if sys.platform == "darwin":
        return MacBackend()
    return None


# ------------------------------------------------------------------ manager
class DefaultMic:
    def __init__(self, data_dir, backend="auto"):
        self.dir = Path(data_dir)
        self.backend = default_backend() if backend == "auto" else backend
        self.lock = threading.RLock()
        self.last = {"ok": None, "message": ""}

    # ---- settings (Settings toggle, default on)
    def enabled(self) -> bool:
        try:
            return bool(json.loads((self.dir / SETTINGS_NAME).read_text(encoding="utf-8")).get("set_default_mic", True))
        except Exception:  # noqa: BLE001
            return True

    def set_enabled(self, on: bool) -> dict:
        with self.lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            (self.dir / SETTINGS_NAME).write_text(json.dumps({"set_default_mic": bool(on)}), encoding="utf-8")
            if not on:
                self.restore("turned off in Settings")
            return self.public()

    # ---- state file
    def _load(self):
        try:
            d = json.loads((self.dir / STATE_NAME).read_text(encoding="utf-8"))
            return d if isinstance(d, dict) and d.get("applied") else None
        except Exception:  # noqa: BLE001
            return None

    def _save(self, st):
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / (STATE_NAME + ".tmp")
        tmp.write_text(json.dumps(st, indent=1), encoding="utf-8")
        tmp.replace(self.dir / STATE_NAME)

    def _clear(self):
        try:
            (self.dir / STATE_NAME).unlink()
        except OSError:
            pass

    def available(self) -> bool:
        try:
            return bool(self.backend and self.backend.available())
        except Exception:  # noqa: BLE001
            return False

    def _find_target(self):
        for d in self.backend.list_inputs():
            if self.backend.target_hint in (d.get("name") or "").lower():
                return d
        return None

    # ---- apply / restore
    def apply(self) -> dict:
        """Point the default recording device(s) at the virtual cable. Remembers the previous ones. Never raises."""
        with self.lock:
            try:
                return self._apply()
            except Exception as e:  # noqa: BLE001
                return self._result(False, f"Could not change the default microphone ({e}). Pick the virtual mic in Discord once instead.")

    def _result(self, ok, message, **kw):
        self.last = {"ok": ok, "message": message}
        return {"ok": ok, "message": message, **kw}

    def _apply(self) -> dict:
        if not self.enabled():
            return self._result(None, "Automatic default microphone is turned off in Settings.", skipped=True)
        if not self.available():
            if self.backend is None:
                return self._result(None, "", skipped=True)
            return self._result(None, "SwitchAudioSource is not installed, so the macOS default input was not changed "
                                      "(brew install switchaudio-osx). Pick BlackHole 2ch in Discord instead.", skipped=True)
        be = self.backend
        target = self._find_target()
        if not target:
            return self._result(False, f"“{be.target_label}” was not found among the recording devices, so the default microphone was not changed.")
        st = self._load()
        if st and st.get("target") == target["id"]:
            prev = st.get("previous") or {}
        else:
            if st:  # applied earlier against a device that is gone: put the old defaults back first
                self._restore_locked("target changed")
            prev = {}
            for role in be.roles:
                cur = be.get_default(role)
                prev[role] = None if cur == target["id"] else cur
            st = {"applied": True, "target": target["id"], "target_name": target["name"], "backend": be.name,
                  "previous": prev, "previous_names": {}, "t": time.time()}
            names = {d["id"]: d["name"] for d in be.list_inputs()}
            st["previous_names"] = {r: names.get(i) for r, i in prev.items() if i}
            self._save(st)   # before changing anything: a crash can never lose the old defaults
        errors = []
        for role in be.roles:
            try:
                if be.get_default(role) != target["id"]:
                    be.set_default(target["id"], role)
            except Exception as e:  # noqa: BLE001
                errors.append(f"{role}: {e}")
        # read back
        good = [r for r in be.roles if self._safe_get(r) == target["id"]]
        if not good:
            self._clear()
            return self._result(False, "Windows would not change the default microphone (" + "; ".join(errors)[:200] + "). "
                                       "Pick CABLE Output in Discord once instead.")
        msg = (f"Windows now uses “{target['name']}” as the default microphone while Live runs, so Discord hears the converted voice "
               "(Discord follows the Windows default when its Input Device is set to Default). "
               "Your own microphone comes back when Live stops or the app closes.")
        if be.name == "macos":
            msg = (f"The macOS input is now “{target['name']}” while Live runs. Your own input comes back when Live stops or the app closes.")
        if errors:
            msg += " (Some roles could not be set: " + "; ".join(errors)[:160] + ")"
        return self._result(True, msg, target=target["name"], roles=good)

    def _safe_get(self, role):
        try:
            return self.backend.get_default(role)
        except Exception:  # noqa: BLE001
            return None

    def restore(self, reason: str = "") -> dict:
        with self.lock:
            try:
                return self._restore_locked(reason)
            except Exception as e:  # noqa: BLE001
                return self._result(False, f"Could not restore the previous default microphone ({e}).")

    def _restore_locked(self, reason: str, keep_on_error: bool = True) -> dict:
        st = self._load()
        if not st or not self.available():
            return {"ok": None, "message": "", "restored": []}
        be = self.backend
        target = st.get("target")
        existing = {d["id"] for d in be.list_inputs()}
        restored, left, errors = [], [], []
        for role, prev in (st.get("previous") or {}).items():
            if role not in be.roles or not prev:
                continue
            cur = self._safe_get(role)
            if cur != target:
                left.append(role)            # you changed it yourself: leave your choice alone
                continue
            if prev not in existing:
                left.append(role)            # that device is gone (unplugged): nothing sensible to restore
                continue
            try:
                be.set_default(prev, role)
                restored.append(role)
            except Exception as e:  # noqa: BLE001
                errors.append(f"{role}: {e}")
        if errors and keep_on_error:
            # retry next start; but never forever (see recover_on_start)
            return self._result(False, "Could not put your microphone back (" + "; ".join(errors)[:200] + ").", restored=restored)
        self._clear()
        return self._result(True, "Your microphone is back as the default." if restored else "", restored=restored, left=left)

    def recover_on_start(self) -> dict:
        """The app was killed while the cable was the default: put the old defaults back now."""
        with self.lock:
            try:
                r = self._restore_locked("recover", keep_on_error=False)
            except Exception:  # noqa: BLE001
                self._clear()
                return {"ok": False, "message": "", "restored": []}
            return r

    # ---- status for the UI
    def public(self) -> dict:
        st = self._load()
        real = None
        if st:
            for role in ("communications", "console"):
                n = (st.get("previous_names") or {}).get(role)
                if n and not is_virtual_name(n):
                    real = n
                    break
        return {
            "supported": self.available(),
            "platform": getattr(self.backend, "name", None),
            "enabled": self.enabled(),
            "applied": bool(st),
            "target": (st or {}).get("target_name"),
            "real_mic": real,
            "message": self.last.get("message", ""),
        }
