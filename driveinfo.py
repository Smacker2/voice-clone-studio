"""Is the app installed on a spinning hard disk? (1.4.8)

Loading multi-GB models from a hard disk is slow, and when RAM runs short Windows swaps to the pagefile on the same disk,
which can freeze the whole PC. On Windows the app asks PowerShell (Get-Partition / Get-PhysicalDisk MediaType) once per
drive letter, in the background, and remembers the answer in data/drive-info.json. Everything fails quietly: no answer
just means no tip. The Settings page shows a one-time tip (with a "Got it" button) when the install or data drive is a HDD.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
from pathlib import Path

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

PS_SCRIPT = ("$ErrorActionPreference='Stop'; $p = Get-Partition -DriveLetter '{letter}'; "
             "$d = Get-PhysicalDisk | Where-Object {{ [string]$_.DeviceId -eq [string]$p.DiskNumber }} | Select-Object -First 1; "
             "[Console]::Out.Write($d.MediaType)")


def drive_letter(path) -> str | None:
    """'D' for D:\\Voice Modulator\\..., None when the path has no drive letter (Linux, UNC paths)."""
    try:
        d = Path(path).resolve().drive
    except Exception:  # noqa: BLE001
        d = ""
    if len(d) == 2 and d[1] == ":" and d[0].isalpha():
        return d[0].upper()
    return None


def _run_powershell(script: str) -> str | None:
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script],
                           capture_output=True, text=True, timeout=25, creationflags=CREATE_NO_WINDOW)
        if r.returncode == 0:
            return (r.stdout or "").strip()
    except Exception:  # noqa: BLE001
        pass
    return None


def media_type(letter: str, runner=None) -> str | None:
    """'HDD', 'SSD', 'Unspecified' or None (unknown). Never raises."""
    if not letter or not letter.isalpha() or len(letter) != 1:
        return None
    try:
        out = (runner or _run_powershell)(PS_SCRIPT.format(letter=letter.upper()))
    except Exception:  # noqa: BLE001
        return None
    out = (out or "").strip()
    return out if out in ("HDD", "SSD", "SCM", "Unspecified") else None


class DriveInfo:
    def __init__(self, data: Path, paths, runner=None, windows: bool | None = None):
        self.file = Path(data) / "drive-info.json"
        self.letters: list[str] = []
        for p in paths:
            l = drive_letter(p)
            if l and l not in self.letters:
                self.letters.append(l)
        self.runner = runner
        self.windows = (os.name == "nt") if windows is None else windows
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._d = self._load()

    def _load(self) -> dict:
        try:
            d = json.loads(self.file.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return {"drives": dict(d.get("drives") or {}), "tip_dismissed": bool(d.get("tip_dismissed"))}
        except (OSError, ValueError, AttributeError, TypeError):
            pass
        return {"drives": {}, "tip_dismissed": False}

    def _save(self) -> None:
        try:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.file.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._d), encoding="utf-8")
            os.replace(tmp, self.file)
        except OSError:
            pass

    def detect(self) -> None:
        """Ask once for every drive letter that is not remembered yet (runs in the background thread)."""
        if not self.windows:
            return
        for l in self.letters:
            if l in self._d["drives"]:
                continue
            m = media_type(l, self.runner)
            if m:
                with self._lock:
                    self._d["drives"][l] = m
                    self._save()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._safe_detect, daemon=True, name="pv-drive-type")
        self._thread.start()

    def _safe_detect(self) -> None:
        try:
            self.detect()
        except Exception:  # noqa: BLE001
            pass

    def hdd_letters(self) -> list[str]:
        return [l for l in self.letters if self._d["drives"].get(l) == "HDD"]

    def public(self) -> dict:
        h = self.hdd_letters()
        return {"hdd": h[0] if h else None, "tip": bool(h) and not self._d["tip_dismissed"]}

    def dismiss(self) -> dict:
        with self._lock:
            self._d["tip_dismissed"] = True
            self._save()
        return self.public()
