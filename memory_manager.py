"""Idle memory management for Phantom Voices (1.4.1, preload switch 1.4.8).

* MemorySettings: 'Preload models at startup' (default on), 'Unload models after idle' (default off) and the idle time,
  saved to data/memory-settings.json.
* IdleReaper: a small background thread that frees models that have not been used for the idle time. Resources
  are free-able things (the XTTS process, the FreeVC process, the Seed-VC worker); each one says whether it is
  loaded, how long it has been idle and whether it is busy right now (a Live session, a training job, a request).
* Activity: counts open Live sessions so nothing is freed from under a running conversion.
* process_memory() / gpu_usage(): what the Settings page shows, without extra dependencies (psutil when present).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
IDLE_CHOICES = (1, 2, 5, 10, 15, 30, 60)      # the Settings page offers 15 / 30 / 60; the shorter ones stay valid for saved files
# 1.4.8: models are preloaded at startup and kept; "free when idle" is now opt-in (Off by default, 15 / 30 / 60 min)
DEFAULTS = {"free_when_idle": False, "idle_minutes": 15, "preload_at_startup": True}


class MemorySettings:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._cache: dict | None = None

    @staticmethod
    def sanitize(d: dict | None) -> dict:
        d = d if isinstance(d, dict) else {}
        out = dict(DEFAULTS)
        for key in ("free_when_idle", "preload_at_startup"):
            if isinstance(d.get(key), bool):
                out[key] = d[key]
        try:
            m = int(d.get("idle_minutes", DEFAULTS["idle_minutes"]))
            if m in IDLE_CHOICES:
                out["idle_minutes"] = m
        except (TypeError, ValueError):
            pass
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
            if k not in DEFAULTS or v is None:
                continue
            if k in ("free_when_idle", "preload_at_startup") and not isinstance(v, bool):
                raise ValueError(f"{k} must be true or false")
            if k == "idle_minutes" and (isinstance(v, bool) or v not in IDLE_CHOICES):
                raise ValueError("idle_minutes must be one of " + ", ".join(str(c) for c in IDLE_CHOICES))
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
        return {**self.get(), "idle_choices": list(IDLE_CHOICES)}


class Activity:
    """Things that must never be interrupted by freeing memory (open Live sessions)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._live = 0

    def live_enter(self) -> None:
        with self._lock:
            self._live += 1

    def live_exit(self) -> None:
        with self._lock:
            self._live = max(0, self._live - 1)

    @property
    def live_sessions(self) -> int:
        return self._live

    def live_active(self) -> bool:
        return self._live > 0


class Resource:
    """Something that holds memory and can be freed. All callables are cheap and must not raise."""

    def __init__(self, name: str, label: str, loaded, idle_s, busy_reason, unload, pid=None):
        self.name, self.label = name, label
        self.loaded, self.idle_s, self.busy_reason, self.unload, self.pid = loaded, idle_s, busy_reason, unload, pid


class IdleReaper:
    def __init__(self, settings: MemorySettings, resources: list[Resource], clock=time.time, interval: float = 15.0,
                 after_free=None):
        self.settings = settings
        self.resources = resources
        self.clock = clock
        self.interval = interval
        self.after_free = after_free     # called after anything was freed (gc + trim of this process)
        self.events: list[dict] = []     # newest last; shown in Settings
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _event(self, name: str, why: str) -> None:
        self.events.append({"t": self.clock(), "resource": name, "why": why})
        del self.events[:-20]

    def tick(self) -> list[str]:
        """Free every loaded resource that is idle past the timeout and not busy. Returns the names freed."""
        cfg = self.settings.get()
        if not cfg["free_when_idle"]:
            return []
        limit = cfg["idle_minutes"] * 60.0
        freed = []
        for r in self.resources:
            try:
                if not r.loaded() or r.idle_s() < limit or r.busy_reason():
                    continue
                if r.unload():
                    freed.append(r.name)
                    self._event(r.name, f"idle for {cfg['idle_minutes']} min")
            except Exception:  # noqa: BLE001
                continue
        if freed and self.after_free:
            try:
                self.after_free()
            except Exception:  # noqa: BLE001
                pass
        return freed

    def free_now(self) -> dict:
        """'Free memory now': free everything that is not in use. Returns what was freed / skipped and why."""
        freed, skipped, empty = [], {}, []
        for r in self.resources:
            try:
                if not r.loaded():
                    empty.append(r.name)
                    continue
                why = r.busy_reason()
                if why:
                    skipped[r.name] = why
                elif r.unload():
                    freed.append(r.name)
                    self._event(r.name, "freed on request")
                else:
                    skipped[r.name] = "in use right now"
            except Exception as e:  # noqa: BLE001
                skipped[r.name] = f"{type(e).__name__}: {e}"
        if self.after_free:
            try:
                self.after_free()
            except Exception:  # noqa: BLE001
                pass
        return {"freed": freed, "skipped": skipped, "not_loaded": empty}

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()

        def run():
            while not self._stop.wait(self.interval):
                try:
                    self.tick()
                except Exception:  # noqa: BLE001
                    pass
        self._thread = threading.Thread(target=run, daemon=True, name="pv-idle-reaper")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()


# ---------------------------------------------------------------------------- measuring
def _rss_proc_linux(pid: int) -> float | None:
    try:
        with open(f"/proc/{pid}/status", encoding="ascii", errors="replace") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except (OSError, ValueError, IndexError):
        pass
    return None


def _rss_windows(pid: int) -> float | None:
    """Working set of one process, via GetProcessMemoryInfo (no psutil needed)."""
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        k32, ps = ctypes.windll.kernel32, ctypes.windll.psapi
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        ps.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        h = k32.OpenProcess(0x1000 | 0x0010, False, int(pid))  # QUERY_LIMITED_INFORMATION | VM_READ
        if not h:
            h = k32.OpenProcess(0x0400 | 0x0010, False, int(pid))
        if not h:
            return None
        try:
            c = PMC()
            c.cb = ctypes.sizeof(PMC)
            if ps.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb):
                return c.WorkingSetSize / 1048576.0
        finally:
            k32.CloseHandle(h)
    except Exception:  # noqa: BLE001
        pass
    return None


def process_memory(pid: int, children: bool = True) -> dict:
    """Resident memory (MB) of a process (and, by default, its children): {"mb": float|None, "pids": [...]}."""
    try:
        import psutil
        p = psutil.Process(pid)
        pids, total = [pid], p.memory_info().rss
        for c in (p.children(recursive=True) if children else []):
            try:
                total += c.memory_info().rss
                pids.append(c.pid)
            except Exception:  # noqa: BLE001
                continue
        return {"mb": round(total / 1048576.0, 1), "pids": pids}
    except ImportError:
        pass
    except Exception:  # noqa: BLE001
        return {"mb": None, "pids": [pid]}
    mb = _rss_windows(pid) if os.name == "nt" else _rss_proc_linux(pid)
    return {"mb": None if mb is None else round(mb, 1), "pids": [pid]}


_gpu_cache: dict = {"t": 0.0, "key": None, "val": None}


def gpu_usage(pids: list[int], runner=None, ttl: float = 2.0, clock=time.time) -> dict:
    """Total / used GPU memory from nvidia-smi, and (when the driver reports it) what this app's processes use.
    On Windows the default driver mode usually reports no per-process figure; then only the totals are shown."""
    key = tuple(sorted(pids))
    now = clock()
    if runner is None and _gpu_cache["val"] is not None and _gpu_cache["key"] == key and now - _gpu_cache["t"] < ttl:
        return _gpu_cache["val"]
    out = {"available": False, "used_mb": None, "total_mb": None, "app_mb": None, "per_process": False, "name": None}
    exe = "nvidia-smi" if runner else shutil.which("nvidia-smi")
    if not exe and os.name == "nt":
        cand = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        exe = str(cand) if cand.exists() else None
    if exe:
        run = runner or (lambda cmd: subprocess.run(cmd, capture_output=True, text=True, timeout=6,
                                                    creationflags=CREATE_NO_WINDOW))
        try:
            r = run([exe, "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"])
            if r.returncode == 0 and r.stdout.strip():
                name, used, total = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")[:3]]
                out.update(available=True, name=name, used_mb=int(float(used)), total_mb=int(float(total)))
                r2 = run([exe, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
                if r2.returncode == 0:
                    mine, seen_number = 0, False
                    for line in r2.stdout.strip().splitlines():
                        parts = [x.strip() for x in line.split(",")]
                        if len(parts) < 2:
                            continue
                        try:
                            pid, mb = int(parts[0]), int(float(parts[1]))
                        except ValueError:
                            continue  # "[N/A]" under the Windows WDDM driver model
                        seen_number = True
                        if pid in pids:
                            mine += mb
                    out["per_process"] = seen_number
                    out["app_mb"] = mine if seen_number else None
        except Exception:  # noqa: BLE001
            pass
    if runner is None:
        _gpu_cache.update(t=now, key=key, val=out)
    return out


def release_process_memory() -> None:
    """gc + hand free heap pages back to the OS for THIS process (malloc_trim / EmptyWorkingSet)."""
    import gc
    gc.collect()
    try:
        import tts_worker
        tts_worker.trim_process_memory()
    except Exception:  # noqa: BLE001
        pass
