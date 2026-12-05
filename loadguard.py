"""Load safety for Phantom Voices (1.4.8): one heavy model load at a time, and never load into memory that is not there.

Why: loading a model (XTTS, Seed-VC, FreeVC, or training's models) pulls several GB through system RAM and the
graphics card. Two loads at once, or a load on a PC that is already short of RAM, makes Windows swap to the pagefile
(painfully slow on a spinning disk) and can lock the whole PC. This module is the one gate every heavy load goes through:

* LoadGate.load(engine): a context manager around a load. Only one load runs at a time across ALL engines and worker
  processes; preload and the user's actions queue behind it (a preload can ask not to wait: nowait()).
* Before loading, it checks free system RAM and free VRAM against the estimated need plus headroom. If short it
  first unloads other engines that are idle (never one in use: Live running, a conversion, TTS mid-generation, training),
  and if there is still not enough it refuses with a plain message (LoadRefused) instead of loading anyway.
* On a small graphics card the text-to-speech model and the voice-changing engines are never kept resident together:
  an idle one is unloaded first (training needs the whole GPU, so it unloads everything idle).
* While a model process is loading it runs at below-normal priority, so the desktop stays responsive.

Nothing here talks to the models directly: the server registers each engine's loaded() / busy_reason() / unload()
callbacks, and the Worker / ModelProc / trainer wrap their own start-up in `with gate.load(name) as ticket`.
"""
from __future__ import annotations

import contextlib
import logging
import os
import sys
import threading
import time

log = logging.getLogger("phantom.loadguard")

# Estimated cost of loading each engine (MB). Deliberately generous: the point is to avoid a crash, not to pack tightly.
ENGINE_INFO = {
    "xtts":   {"label": "text-to-speech model (XTTS)", "ram": 3500, "vram": 2500, "family": "tts"},
    "seedvc": {"label": "Seed-VC voice engine", "ram": 3000, "vram": 2000, "family": "vc"},
    "vc":     {"label": "FreeVC voice changer", "ram": 2000, "vram": 1200, "family": "vc"},
    "train":  {"label": "voice training", "ram": 5000, "vram": 5500, "family": "train"},
}
RAM_HEADROOM_MB = 1500          # always leave this much for Windows and the other programs
VRAM_HEADROOM_MB = 400
SMALL_GPU_MB = 12 * 1024        # on a card this small (or unknown) XTTS and the voice engines are not kept together
PRELOAD_MIN_FREE_RAM_MB = 4096  # a background preload never starts with less free RAM than this


class LoadRefused(Exception):
    """A load was refused because the PC does not have the memory for it right now. The text is shown to the user."""


class LoadBusy(LoadRefused):
    """A nowait() caller found another load running."""


# ------------------------------------------------------------------ measuring (no required dependencies)
def available_ram_mb() -> float | None:
    """Free system RAM that programs can use without swapping (MB), or None if it cannot be read."""
    try:
        import psutil
        return psutil.virtual_memory().available / 1048576.0
    except ImportError:
        pass
    except Exception:  # noqa: BLE001
        return None
    try:
        if os.name == "nt":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.ullAvailPhys / 1048576.0
            return None
        with open("/proc/meminfo", encoding="ascii", errors="replace") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:  # noqa: BLE001
        pass
    return None


def gpu_free_mb() -> tuple[float, float] | None:
    """(free MB, total MB) on the first NVIDIA card, or None when there is no reading."""
    try:
        import memory_manager as mm
        g = mm.gpu_usage([], ttl=0.0)
        if g.get("available") and g.get("total_mb") is not None and g.get("used_mb") is not None:
            return float(g["total_mb"] - g["used_mb"]), float(g["total_mb"])
    except Exception:  # noqa: BLE001
        pass
    return None


# ------------------------------------------------------------------ process priority
def _set_priority(pid: int, low: bool) -> bool:
    """Below-normal (low=True) or normal priority for a process and its children. Never raises."""
    try:
        import psutil
        if os.name == "nt":
            cls = psutil.BELOW_NORMAL_PRIORITY_CLASS if low else psutil.NORMAL_PRIORITY_CLASS
        else:
            cls = 10 if low else 0
        p = psutil.Process(pid)
        done = False
        for q in [p] + p.children(recursive=True):
            try:
                q.nice(cls)
                done = True
            except Exception:  # noqa: BLE001  (raising priority back on Linux needs privileges)
                continue
        return done
    except ImportError:
        pass
    except Exception:  # noqa: BLE001
        return False
    try:
        if os.name == "nt":
            import ctypes
            k32 = ctypes.windll.kernel32
            h = k32.OpenProcess(0x0200, False, int(pid))   # PROCESS_SET_INFORMATION
            if not h:
                return False
            try:
                return bool(k32.SetPriorityClass(h, 0x4000 if low else 0x20))   # BELOW_NORMAL / NORMAL
            finally:
                k32.CloseHandle(h)
        os.setpriority(os.PRIO_PROCESS, int(pid), 10 if low else 0)
        return True
    except Exception:  # noqa: BLE001
        return False


class Ticket:
    """Handed out by `with gate.load(name) as ticket`. attach(pid) lowers a model process' priority until the load ends."""

    def __init__(self, name: str, priority=_set_priority):
        self.name = name
        self._prio = priority
        self.pids: list[int] = []

    def attach(self, pid) -> None:
        if not pid:
            return
        try:
            if self._prio(int(pid), True):
                self.pids.append(int(pid))
        except Exception:  # noqa: BLE001
            pass

    def close(self) -> None:
        for pid in self.pids:
            try:
                self._prio(pid, False)
            except Exception:  # noqa: BLE001
                pass
        self.pids = []


class _NoTicket:
    def attach(self, pid) -> None:
        pass

    def close(self) -> None:
        pass


@contextlib.contextmanager
def no_gate():
    """What a Worker / ModelProc without a gate uses (unit tests, tools): no lock, no checks."""
    yield _NoTicket()


# ------------------------------------------------------------------ the gate
class _Engine:
    def __init__(self, name, loaded, busy_reason, unload):
        self.name, self.loaded, self.busy_reason, self.unload = name, loaded, busy_reason, unload


class LoadGate:
    def __init__(self, ram_probe=available_ram_mb, gpu_probe=gpu_free_mb, sleep=time.sleep, clock=time.time,
                 priority=_set_priority, settle_s: float = 1.0):
        self.ram_probe, self.gpu_probe, self.sleep, self.clock = ram_probe, gpu_probe, sleep, clock
        self.priority = priority
        self.settle_s = settle_s
        self.enabled = True              # memory checks on/off (the one-at-a-time lock is always on)
        self._lock = threading.Lock()
        self._meta = threading.Lock()
        self._engines: dict[str, _Engine] = {}
        self._current: dict | None = None
        self._waiting = 0
        self._tl = threading.local()
        self.events: list[dict] = []     # newest last: what was unloaded to make room / refused (shown in the log)
        self.refusals = 0

    # ---- registration
    def register(self, name: str, loaded, busy_reason, unload) -> None:
        self._engines[name] = _Engine(name, loaded, busy_reason, unload)

    # ---- state for the UI / preload
    def loading(self) -> str | None:
        """Name of the engine being loaded right now, or None."""
        cur = self._current
        return cur["engine"] if cur else None

    def waiting(self) -> int:
        return self._waiting

    def public(self) -> dict:
        cur = self._current
        return {"loading": cur["engine"] if cur else None, "waiting": self._waiting, "refusals": self.refusals,
                "events": list(self.events[-5:]), "ram_free_mb": self._ram()}

    def _event(self, what: str, **kw) -> None:
        self.events.append({"t": self.clock(), "what": what, **kw})
        del self.events[:-20]
        log.info("loadguard: %s %s", what, kw)

    # ---- nowait (a background preload must never queue behind another load)
    @contextlib.contextmanager
    def nowait(self):
        prev = getattr(self._tl, "nowait", False)
        self._tl.nowait = True
        try:
            yield
        finally:
            self._tl.nowait = prev

    # ---- probes (never raise)
    def _ram(self):
        try:
            return self.ram_probe()
        except Exception:  # noqa: BLE001
            return None

    def _gpu(self):
        try:
            return self.gpu_probe()
        except Exception:  # noqa: BLE001
            return None

    # ---- the load
    @contextlib.contextmanager
    def load(self, name: str):
        info = ENGINE_INFO.get(name)
        depth = getattr(self._tl, "depth", 0)
        if depth:                       # a nested load on the same thread (already holding the gate): pass through
            self._tl.depth = depth + 1
            try:
                yield Ticket(name, self.priority)
            finally:
                self._tl.depth = depth
            return
        nowait = getattr(self._tl, "nowait", False)
        if nowait:
            if not self._lock.acquire(blocking=False):
                raise LoadBusy(f"Another model is loading right now, so the {info['label'] if info else name} "
                               "was not preloaded (it loads when you use it).")
        else:
            with self._meta:
                self._waiting += 1
            try:
                self._lock.acquire()
            finally:
                with self._meta:
                    self._waiting -= 1
        ticket = Ticket(name, self.priority)
        try:
            self._tl.depth = 1
            if self.enabled and info:
                if nowait:
                    ram = self._ram()
                    if ram is not None and ram < PRELOAD_MIN_FREE_RAM_MB:
                        raise LoadBusy(f"Free memory is low ({ram / 1024:.1f} GB), so the {info['label']} was not preloaded "
                                       "(it loads when you use it).")
                self.make_room(name)
            self._current = {"engine": name, "since": self.clock()}
            try:
                yield ticket
            finally:
                ticket.close()
        finally:
            self._current = None
            self._tl.depth = 0
            self._lock.release()

    # ---- making room
    def _need(self, name: str):
        info = ENGINE_INFO[name]
        return info["ram"] + RAM_HEADROOM_MB, info["vram"] + VRAM_HEADROOM_MB

    def _short(self, name: str):
        """(ram_short_mb, vram_short_mb): how much is missing (0 = fine or unknown)."""
        need_ram, need_vram = self._need(name)
        ram = self._ram()
        gpu = self._gpu()
        rs = max(0.0, need_ram - ram) if ram is not None else 0.0
        vs = max(0.0, need_vram - gpu[0]) if gpu is not None else 0.0
        return rs, vs

    def _try_unload(self, e: _Engine, why: str) -> bool:
        try:
            if not e.loaded():
                return False
            if e.busy_reason():
                return False
            if e.unload():
                self._event("unloaded", engine=e.name, why=why)
                return True
        except Exception:  # noqa: BLE001
            pass
        return False

    def make_room(self, name: str) -> None:
        """Unload idle engines as needed, then refuse (LoadRefused) if memory is still short. Called with the gate held."""
        info = ENGINE_INFO[name]
        others = [e for n, e in self._engines.items() if n != name]
        unloaded = False
        # 1. keep only one big engine family on a small card (training takes the whole GPU)
        gpu = self._gpu()
        small = gpu is None or gpu[1] < SMALL_GPU_MB
        for e in others:
            other_fam = ENGINE_INFO.get(e.name, {}).get("family")
            if info["family"] == "train" or (small and other_fam != info["family"]):
                if self._try_unload(e, f"to make room for the {info['label']}"):
                    unloaded = True
        if unloaded:
            self.sleep(self.settle_s)      # let Windows hand the memory back before measuring
        # 2. still short of RAM or VRAM -> free any other idle engine, one at a time
        for e in others:
            rs, vs = self._short(name)
            if not (rs or vs):
                break
            if self._try_unload(e, f"memory was short for the {info['label']}"):
                self.sleep(self.settle_s)
        rs, vs = self._short(name)
        if rs or vs:
            self._refuse(name, rs, vs, others)

    def _refuse(self, name: str, rs: float, vs: float, others) -> None:
        info = ENGINE_INFO[name]
        need_ram, need_vram = self._need(name)
        ram = self._ram()
        gpu = self._gpu()
        parts = []
        if rs:
            parts.append(f"{need_ram / 1024:.1f} GB of free memory (about {0 if ram is None else ram / 1024:.1f} GB is free)")
        if vs:
            parts.append(f"{need_vram / 1024:.1f} GB of free graphics memory (about {0 if gpu is None else gpu[0] / 1024:.1f} GB is free)")
        in_use = []
        for e in others:
            try:
                if e.loaded() and e.busy_reason():
                    in_use.append(f"the {ENGINE_INFO.get(e.name, {}).get('label', e.name)} is in use ({e.busy_reason()})")
            except Exception:  # noqa: BLE001
                pass
        msg = f"Not enough free memory to load the {info['label']} right now: it needs {' and '.join(parts)}."
        if in_use:
            msg += " " + "; ".join(in_use).capitalize() + ", so it was not unloaded."
        msg += " Close other programs (browsers, games) or wait a moment, then try again."
        self.refusals += 1
        self._event("refused", engine=name, ram_free_mb=ram, vram_free_mb=None if gpu is None else gpu[0])
        raise LoadRefused(msg)
