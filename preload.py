"""Background model preloading (1.4.8).

Loading the voice models (Seed-VC / FreeVC onto the graphics card) takes a while, so the app starts doing it in a
background thread shortly after the server is up: the models for the default mode (Live) and the last-used voice.
Nothing here blocks startup or the UI, and nothing here can crash the app: a failed preload (no GPU, out of memory,
a missing engine) is logged and shown in the status pill, and the models then simply load on first use as before.

The Preloader only runs ONE preload at a time and reports progress. It does not load anything itself: it calls
`work(report)`, which uses the same locked loaders as normal use (Worker._lock for Seed-VC, the FreeVC lock), so a
Live session or a Convert that starts while the preload is running waits on that same load and never starts a second.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable

log = logging.getLogger("phantom.preload")

# states: off (switched off) | idle (not run yet) | waiting (about to start) | loading | ready | skipped | error
STATES = ("off", "idle", "waiting", "loading", "ready", "skipped", "error")


class Skip(Exception):
    """Raised by `work` when there is nothing to preload (no GPU, Live running, ...). The message is shown to the user."""


class Preloader:
    def __init__(self, work: Callable[[Callable[[str], None]], dict], enabled: Callable[[], bool] = lambda: True,
                 clock: Callable[[], float] = time.time):
        self.work = work
        self.enabled = enabled
        self.clock = clock
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._done = threading.Event()
        self._done.set()
        self.state = "idle"
        self.message = ""
        self.error: str | None = None
        self.loaded: list[str] = []
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.runs = 0

    # ------------------------------------------------------------------ control
    def running(self) -> bool:
        return self.state in ("waiting", "loading")

    def start(self, delay: float = 0.0, force: bool = False) -> bool:
        """Start a preload in the background. Returns False if one is already running, or it is switched off
        (unless force=True, the 'Load models now' button)."""
        with self._lock:
            if self.running():
                return False
            if not force and not self._enabled():
                self.state, self.message, self.error = "off", "Preloading is switched off (models load when you use them).", None
                return False
            self.state, self.message, self.error = "waiting", "Loading models…", None
            self.loaded = []
            self.started_at, self.finished_at = self.clock(), None
            self.runs += 1
            self._done.clear()
            self._thread = threading.Thread(target=self._run, args=(max(0.0, float(delay)),), daemon=True, name="pv-preload")
            self._thread.start()
            return True

    def wait(self, timeout: float | None = None) -> bool:
        """Block until the current preload (if any) has finished. True if it is finished."""
        return self._done.wait(timeout)

    def _enabled(self) -> bool:
        try:
            return bool(self.enabled())
        except Exception:  # noqa: BLE001
            return True

    def _report(self, msg: str) -> None:
        self.message = str(msg)

    def _run(self, delay: float) -> None:
        try:
            if delay:
                time.sleep(delay)
            self.state, self.message = "loading", "Loading models…"
            res = self.work(self._report) or {}
            self.loaded = list(res.get("loaded") or [])
            self.state, self.message, self.error = "ready", "Models ready", None
        except Skip as e:
            self.state, self.message, self.error = "skipped", str(e) or "Nothing to preload.", None
            log.info("preload skipped: %s", e)
        except BaseException as e:  # noqa: BLE001  (a preload must never take the app down)
            self.state = "error"
            self.error = f"{type(e).__name__}: {e}"
            self.message = "Preload did not finish (the models will load when you use them)."
            log.warning("preload failed: %s", self.error, exc_info=True)
        finally:
            self.finished_at = self.clock()
            self._done.set()

    # ------------------------------------------------------------------ for the UI
    def public(self) -> dict:
        state = self.state
        if state in ("idle", "off") and not self._enabled():
            state = "off"
        took = None
        if self.started_at is not None and self.finished_at is not None:
            took = round(self.finished_at - self.started_at, 1)
        return {"state": state, "message": self.message, "error": self.error, "loaded": list(self.loaded),
                "seconds": took, "runs": self.runs, "enabled": self._enabled()}
