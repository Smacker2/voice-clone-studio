"""Runs a model backend (tts_worker.Backend) either in a child process or in this process.

The child-process mode is what keeps the idle app small: the child imports torch, loads XTTS or FreeVC on the
first request, and is ended again after an idle timeout, which returns ALL of its memory (RAM, CUDA context, VRAM).
Starting it again later is automatic on the next request (it just takes the model load time again).
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


class ModelError(Exception):
    pass


def console_python() -> str:
    """The interpreter for child processes: python.exe, never pythonw.exe (which has no usable stdio)."""
    exe = sys.executable
    if os.name == "nt" and exe.lower().endswith("pythonw.exe"):
        cand = exe[: -len("pythonw.exe")] + "python.exe"
        if os.path.exists(cand):
            return cand
    return exe


def kill_tree(proc) -> None:
    """End a child and anything it started (on Windows a venv's python.exe is a launcher for the real one)."""
    try:
        if proc.poll() is not None:
            return
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True,
                           creationflags=CREATE_NO_WINDOW, timeout=10)
        else:
            proc.kill()
    except Exception:  # noqa: BLE001
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass


class ModelProc:
    """One lazily started model process (role 'xtts' or 'vc'). Requests are serialised.

    inproc=True keeps the model in this process instead (the packaged .exe has no separate Python); unloading
    then frees the model with gc + OS trim rather than ending a process.
    """

    def __init__(self, role: str, script: Path | str | None = None, log_path: Path | str | None = None,
                 python: str | None = None, popen=None, inproc: bool = False, clock=time.time,
                 start_timeout: float = 600.0, backend=None, gate=None):
        self.role = role
        self.gate = gate               # loadguard.LoadGate (1.4.8)
        self.script = str(script) if script else str(Path(__file__).resolve().parent / "tts_worker.py")
        self.log_path = Path(log_path) if log_path else None
        self.python = python
        self.popen = popen or subprocess.Popen
        self.inproc = inproc
        self.clock = clock
        self.start_timeout = start_timeout
        self.proc = None
        self.info: dict = {}
        self.state = "stopped"          # stopped | starting | ready | error
        self.error: str | None = None
        self.last_used = clock()
        self.started_at: float | None = None
        self.starts = 0
        self.on_stop = None             # optional callback(role) after the model has been released
        self._lock = threading.Lock()   # one request (or start/stop) at a time
        self._meta = threading.Lock()
        self._busy = 0
        self._next_id = 0
        self._lines: "queue.Queue[str | None]" = queue.Queue()
        self._backend = backend
        self._loaded_flag = False

    # ------------------------------------------------------------------ introspection
    @property
    def busy(self) -> int:
        return self._busy

    @property
    def pid(self) -> int | None:
        if self.inproc:
            return os.getpid()
        return self.proc.pid if self.proc is not None else None

    def alive(self) -> bool:
        if self.inproc:
            return bool(self._backend is not None and self._backend.loaded)
        return self.proc is not None and self.proc.poll() is None

    @property
    def loaded(self) -> bool:
        """True while the model (or its process) is occupying memory."""
        return self.alive()

    def idle_for(self) -> float:
        return max(0.0, self.clock() - self.last_used)

    def public(self) -> dict:
        return {"role": self.role, "state": self.state if self.alive() or self.state == "error" else "stopped",
                "loaded": self.alive(), "pid": self.pid if self.alive() else None, "busy": self._busy > 0,
                "idle_s": round(self.idle_for(), 1) if self.alive() else None, "error": self.error,
                "in_process": self.inproc, "starts": self.starts, **{k: v for k, v in self.info.items() if k != "event"}}

    # ------------------------------------------------------------------ child process plumbing
    def _reader(self, stream, q):
        try:
            for line in stream:
                q.put(line)
        except Exception:  # noqa: BLE001
            pass
        q.put(None)

    def _read_json(self, timeout: float) -> dict:
        end = time.time() + timeout
        while True:
            left = end - time.time()
            if left <= 0:
                raise ModelError(f"The {self.role} model process did not answer in time.")
            try:
                line = self._lines.get(timeout=left)
            except queue.Empty:
                raise ModelError(f"The {self.role} model process did not answer in time.") from None
            if line is None:
                raise ModelError(f"The {self.role} model process stopped unexpectedly. See data/tts-worker.log.")
            line = line.strip()
            if not line:
                continue
            try:
                return json.loads(line)
            except ValueError:
                continue

    def _gate(self):
        import loadguard
        return self.gate.load(self.role) if self.gate is not None else loadguard.no_gate()

    def _spawn_locked(self) -> None:
        if self.alive():
            return
        self._terminate_locked(wait=False)
        with self._gate() as ticket:        # 1.4.8: one heavy load at a time, memory checked first
            self._spawn_gated(ticket)

    def _spawn_gated(self, ticket) -> None:
        self.state, self.error = "starting", None
        logf = None
        if self.log_path:
            try:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                logf = open(self.log_path, "a", encoding="utf-8", errors="replace")
                logf.write(time.strftime(f"\n===== %Y-%m-%d %H:%M:%S {self.role} start\n"))
                logf.flush()
            except OSError:
                logf = None
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env.setdefault("COQUI_TOS_AGREED", "1")
        cmd = [self.python or console_python(), self.script, "--role", self.role]
        kw = {"creationflags": CREATE_NO_WINDOW} if os.name == "nt" else {}
        try:
            self.proc = self.popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=logf if logf else subprocess.DEVNULL, text=True, encoding="utf-8",
                                   errors="replace", bufsize=1, env=env, cwd=str(Path(self.script).resolve().parent), **kw)
        except Exception as e:  # noqa: BLE001
            self.state, self.error = "error", f"Could not start the {self.role} model process: {e}"
            raise ModelError(self.error) from e
        finally:
            if logf:
                logf.close()  # the child keeps its own handle
        self._lines = queue.Queue()
        threading.Thread(target=self._reader, args=(self.proc.stdout, self._lines), daemon=True,
                         name=f"pv-{self.role}-reader").start()
        ticket.attach(getattr(self.proc, "pid", None))      # below-normal priority while it loads
        try:
            ev = self._read_json(self.start_timeout)
        except ModelError as e:
            self._terminate_locked(wait=False)
            self.state, self.error = "error", str(e)
            raise
        if ev.get("event") != "ready":
            self._terminate_locked(wait=False)
            self.state, self.error = "error", f"The {self.role} model process failed to start: {ev.get('error') or ev}"
            raise ModelError(self.error)
        self.info = ev
        self.state = "ready"
        self.started_at = self.clock()
        self.starts += 1

    def _terminate_locked(self, wait: bool = True) -> None:
        p, self.proc = self.proc, None
        if p is None:
            return
        try:
            if p.poll() is None:
                try:
                    p.stdin.write(json.dumps({"id": 0, "cmd": "shutdown"}) + "\n")
                    p.stdin.flush()
                    p.wait(timeout=3 if wait else 0.5)
                except Exception:  # noqa: BLE001
                    pass
                kill_tree(p)
                try:
                    p.wait(timeout=5)
                except Exception:  # noqa: BLE001
                    pass
        except Exception:  # noqa: BLE001
            pass
        for s in (getattr(p, "stdin", None), getattr(p, "stdout", None)):
            try:
                if s:
                    s.close()
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------ requests
    def request(self, cmd: str, timeout: float = 3600.0, **kw) -> dict:
        """Send one command, starting the model process first if it is not running. Raises ModelError."""
        with self._meta:
            self._busy += 1
        try:
            with self._lock:
                self.last_used = self.clock()
                if self.inproc:
                    return self._request_inproc(cmd, kw)
                self._spawn_locked()
                self._next_id += 1
                rid = self._next_id
                try:
                    self.proc.stdin.write(json.dumps({"id": rid, "cmd": cmd, **kw}) + "\n")
                    self.proc.stdin.flush()
                except (OSError, ValueError, AttributeError) as e:
                    self._terminate_locked(wait=False)
                    self.state, self.error = "error", f"The {self.role} model process stopped unexpectedly."
                    raise ModelError(self.error) from e
                while True:
                    try:
                        res = self._read_json(timeout)
                    except ModelError as e:
                        self._terminate_locked(wait=False)
                        self.state, self.error = "error", str(e)
                        raise
                    if res.get("id") == rid:
                        break
                if not res.get("ok"):
                    raise ModelError(res.get("error") or f"{cmd} failed")
                self.error = None
                return res
        finally:
            with self._meta:
                self._busy -= 1
            self.last_used = self.clock()

    def _request_inproc(self, cmd: str, kw: dict) -> dict:
        if self._backend is None:
            import tts_worker
            self._backend = tts_worker.Backend(self.role)
        import loadguard
        needs_load = cmd in ("load", "tts", "vc") and not self._backend.loaded
        try:
            if needs_load:      # 1.4.8: the in-process load goes through the same one-at-a-time, memory-checked gate
                with self._gate():
                    res = self._backend.handle({"cmd": cmd, **kw})
            else:
                res = self._backend.handle({"cmd": cmd, **kw})
        except loadguard.LoadRefused:
            raise
        except Exception as e:  # noqa: BLE001
            raise ModelError(f"{type(e).__name__}: {e}") from e
        if not res.get("ok"):
            raise ModelError(res.get("error") or f"{cmd} failed")
        self.state = "ready" if self._backend.loaded else "stopped"
        return res

    # ------------------------------------------------------------------ freeing
    def stop(self) -> bool:
        """Unconditionally free the model (waits for a request in flight). Returns True if something was freed."""
        with self._lock:
            return self._free_locked()

    def stop_if_idle(self, min_idle_s: float = 0.0) -> bool:
        """Free the model only if no request is running or queued and it has been unused for min_idle_s.
        Never blocks: returns False when it is busy. Returns True if something was freed."""
        with self._meta:
            if self._busy > 0:
                return False
        if self.idle_for() < min_idle_s:
            return False
        if not self._lock.acquire(blocking=False):
            return False
        try:
            with self._meta:
                if self._busy > 0:
                    return False
            return self._free_locked()
        finally:
            self._lock.release()

    def _free_locked(self) -> bool:
        was = self.alive()
        if self.inproc:
            if self._backend is not None:
                self._backend.unload()
            self.state = "stopped"
        else:
            self._terminate_locked()
            self.state = "stopped"
        self.info = {}
        if was and self.on_stop:
            try:
                self.on_stop(self.role)
            except Exception:  # noqa: BLE001
                pass
        return was
