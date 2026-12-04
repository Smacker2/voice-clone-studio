"""Training queue (1.4.2): line up several voices; they train one at a time, each starting by itself when the
one before it finishes, fails, is cancelled or is interrupted. A failed job never blocks the queue.

The queue is saved to data/training/queue.json (the auto-updater never touches data/), so it survives restarts:
a job that was running becomes "interrupted" (offered Resume / re-queue); queued jobs start again by themselves
after a restart only when "Auto-run queue after restart" is on (default on).

Each job snapshots its settings (length preset and the training audio plan) when it is queued. The actual
training is done by voice_trainer.TrainingManager (one GPU job at a time); this class only decides what runs next.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path

import voice_trainer as vt

STATUSES = ("queued", "running", "done", "failed", "cancelled", "interrupted")
FINISHED = ("done", "failed", "cancelled")
SETTING_DEFAULTS = {"auto_run": True, "pause_when_live": True}


class TrainingQueue:
    def __init__(self, data: Path, trainer: vt.TrainingManager, live_active=None, clock=time.time, interval: float = 2.0):
        self.data = Path(data)
        self.trainer = trainer
        self.path = self.data / "training" / "queue.json"
        self.live_active = live_active or (lambda: False)
        self.clock = clock
        self.interval = interval
        self._lock = threading.RLock()
        self._jobs: list[dict] = []
        self.settings = dict(SETTING_DEFAULTS)
        self.paused = False          # set by Pause queue, or after a restart when auto-run is off
        self.waiting: str | None = None   # why the next job is not starting (shown in the panel)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._load()

    # ------------------------------------------------------------------ persistence
    def _load(self) -> None:
        raw = {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        if not isinstance(raw, dict):
            raw = {}
        st = raw.get("settings") if isinstance(raw.get("settings"), dict) else {}
        for k, d in SETTING_DEFAULTS.items():
            if isinstance(st.get(k), bool):
                self.settings[k] = st[k]
        jobs = raw.get("jobs") if isinstance(raw.get("jobs"), list) else []
        self._jobs = [j for j in jobs if isinstance(j, dict) and j.get("id") and j.get("voice") and j.get("status") in STATUSES]
        changed = False
        for j in self._jobs:
            if j["status"] == "running":
                has_ck = False
                try:
                    run = self.trainer.tdir(j["voice"]) / "run"
                    has_ck = run.is_dir() and any(run.glob("ckpt_step_*.pth"))
                except Exception:  # noqa: BLE001
                    pass
                j.update(status="interrupted", finished=self.clock(), resumable=has_ck,
                         message="The app closed while this was training. "
                                 + ("Press Resume to continue from the last checkpoint." if has_ck else "Press Resume to start it again."))
                changed = True
        if any(j["status"] == "queued" for j in self._jobs) and not self.settings["auto_run"]:
            self.paused = True
        if changed:
            self._save()

    def _save(self) -> None:
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps({"version": 1, "settings": self.settings, "jobs": self._jobs}, indent=1), encoding="utf-8")
                os.replace(tmp, self.path)
            except OSError:
                pass

    # ------------------------------------------------------------------ helpers
    def _job(self, jid: str) -> dict | None:
        for j in self._jobs:
            if j["id"] == jid:
                return j
        return None

    def _voice_exists(self, vid: str) -> bool:
        return (self.trainer.voices / vid / "ref.wav").exists()

    def _active_for(self, vid: str) -> dict | None:
        for j in self._jobs:
            if j["voice"] == vid and j["status"] in ("queued", "running"):
                return j
        return None

    # ------------------------------------------------------------------ adding
    def add(self, vid: str, preset: str = vt.DEFAULT_PRESET, resume: bool = False) -> dict:
        if preset not in vt.STEP_PRESETS:
            raise ValueError("Unknown training length.")
        with self._lock:
            if not self._voice_exists(vid):
                raise FileNotFoundError("Voice not found.")
            if self._active_for(vid):
                raise ValueError("This voice is already in the queue.")
            plan = self.trainer.plan(vid)
            if not plan:
                raise FileNotFoundError("This voice has no training audio.")
            if resume:
                st = self.trainer.state(vid)
                run = self.trainer.tdir(vid) / "run"
                if not (run.is_dir() and any(run.glob("ckpt_step_*.pth"))):
                    resume = False
                elif st.get("total"):
                    preset = st.get("preset") or preset
            job = {"id": uuid.uuid4().hex[:10], "voice": vid, "voice_name": self.trainer._voice_name(vid), "preset": preset,
                   "steps": vt.STEP_PRESETS[preset], "plan": plan, "resume": bool(resume), "status": "queued",
                   "added": self.clock(), "started": None, "finished": None, "message": None, "error": None,
                   "step": 0, "total": vt.STEP_PRESETS[preset]}
            self._jobs.append(job)
            self._save()
        self.kick()
        return job

    def untrained_voices(self, voice_ids: list[str]) -> list[dict]:
        """Voices (from voice_ids) with no trained model and not already waiting or running: for 'Queue all voices that
        aren't trained'."""
        out = []
        for vid in voice_ids:
            if self.trainer.model_info(vid) is None and not self._active_for(vid) and self._voice_exists(vid):
                out.append({"id": vid, "name": self.trainer._voice_name(vid)})
        return out

    def add_untrained(self, voice_ids: list[str], preset: str = vt.DEFAULT_PRESET) -> dict:
        added, skipped = [], []
        for v in self.untrained_voices(voice_ids):
            try:
                added.append(self.add(v["id"], preset))
            except (ValueError, FileNotFoundError) as e:
                skipped.append({**v, "reason": str(e)})
        return {"added": added, "skipped": skipped}

    # ------------------------------------------------------------------ managing
    def remove(self, jid: str) -> bool:
        with self._lock:
            j = self._job(jid)
            if not j:
                return False
            if j["status"] == "running":
                raise RuntimeError("This job is training right now. Cancel it first.")
            self._jobs.remove(j)
            self._save()
        return True

    def move(self, jid: str, direction: str) -> bool:
        """Move a queued job up or down among the queued jobs."""
        if direction not in ("up", "down"):
            raise ValueError("direction must be up or down")
        with self._lock:
            j = self._job(jid)
            if not j or j["status"] != "queued":
                return False
            q = [x for x in self._jobs if x["status"] == "queued"]
            i = q.index(j)
            k = i - 1 if direction == "up" else i + 1
            if k < 0 or k >= len(q):
                return False
            a, b = self._jobs.index(j), self._jobs.index(q[k])
            self._jobs[a], self._jobs[b] = self._jobs[b], self._jobs[a]
            self._save()
        return True

    def cancel(self, jid: str) -> dict | None:
        """Cancel a job: a running one stops after its current step (progress is saved), a queued one is removed."""
        with self._lock:
            j = self._job(jid)
            if not j:
                return None
            if j["status"] == "running":
                self.trainer.cancel(j["voice"])
                j["message"] = "Stopping after the current step (saving progress)..."
                self._save()
            elif j["status"] == "queued":
                self._jobs.remove(j)
                self._save()
            return j

    def clear_finished(self) -> int:
        with self._lock:
            n = len(self._jobs)
            self._jobs = [j for j in self._jobs if j["status"] not in FINISHED]
            self._save()
            return n - len(self._jobs)

    def requeue(self, jid: str, resume: bool | None = None) -> dict | None:
        """Put a failed, cancelled or interrupted job back in the queue (Resume continues from the last checkpoint)."""
        with self._lock:
            j = self._job(jid)
            if not j:
                return None
            if j["status"] not in ("failed", "cancelled", "interrupted"):
                raise ValueError("Only a failed, cancelled or interrupted job can be queued again.")
            if self._active_for(j["voice"]):
                raise ValueError("This voice is already in the queue.")
            if not self._voice_exists(j["voice"]):
                raise FileNotFoundError("Voice not found.")
            run = self.trainer.tdir(j["voice"]) / "run"
            has_ck = run.is_dir() and any(run.glob("ckpt_step_*.pth"))
            want = has_ck if resume is None else (bool(resume) and has_ck)
            if not want:  # a fresh run uses the voice's training audio as it is now
                j["plan"] = self.trainer.plan(j["voice"]) or j["plan"]
            j.update(status="queued", resume=bool(want), error=None, message=None, finished=None, started=None,
                     step=0 if not want else j.get("step", 0))
            self._save()
        self.kick()
        return j

    def update_settings(self, changes: dict) -> dict:
        with self._lock:
            for k, v in (changes or {}).items():
                if k in SETTING_DEFAULTS and v is not None:
                    if not isinstance(v, bool):
                        raise ValueError(f"{k} must be true or false")
                    self.settings[k] = v
            self._save()
        return dict(self.settings)

    def pause(self) -> None:
        self.paused = True

    def resume(self) -> None:
        self.paused = False
        self.kick()

    # ------------------------------------------------------------------ scheduling
    def running_job(self) -> dict | None:
        for j in self._jobs:
            if j["status"] == "running":
                return j
        return None

    def busy(self) -> str | None:
        """Voice id being trained by the queue (also true in the brief moment between two jobs' bookkeeping)."""
        j = self.running_job()
        return j["voice"] if j else None

    def _finish_running(self, j: dict) -> None:
        vid = j["voice"]
        st = self.trainer.state(vid)
        s = st.get("status")
        now = self.clock()
        if s == "done":
            j.update(status="done", finished=now, step=st.get("total") or j.get("total"), message="Training finished.", error=None)
        elif s == "cancelled":
            j.update(status="cancelled", finished=now, step=st.get("step") or 0, message=st.get("message") or "Cancelled.")
        elif s == "error":
            j.update(status="failed", finished=now, error=st.get("error") or "error", message=st.get("message") or "Training failed.")
        else:
            j.update(status="failed", finished=now, error="stopped", message="The training stopped without a result.")
        j["total"] = st.get("total") or j.get("total")
        self._save()

    def tick(self) -> str:
        """One scheduling step: settle a finished job, then start the next queued one if allowed. Returns what happened
        ('idle', 'running', 'started:<job id>', 'waiting:<why>', 'failed:<job id>', 'settled:<job id>')."""
        with self._lock:
            result = "idle"
            run = self.running_job()
            if run is not None:
                if self.trainer.busy() == run["voice"]:
                    return "running"
                self._finish_running(run)
                result = f"settled:{run['id']}"
            if self.trainer.busy():
                self.waiting = "Another voice is training (started by hand). The queue continues when it finishes."
                return "waiting:manual"
            nxt = next((j for j in self._jobs if j["status"] == "queued"), None)
            if nxt is None:
                self.waiting = None
                return result
            if self.paused:
                self.waiting = "The queue is paused."
                return "waiting:paused"
            if self.settings["pause_when_live"] and self.live_active():
                self.waiting = "Live is open, so the next job waits. It starts when Live is closed."
                return "waiting:live"
            if not self._voice_exists(nxt["voice"]):
                nxt.update(status="failed", finished=self.clock(), error="voice deleted",
                           message=f"{nxt.get('voice_name') or 'This voice'} was deleted, so its training was skipped.")
                self._save()
                return f"failed:{nxt['id']}"
            av = self.trainer.availability()
            if not av.get("ok"):
                self.waiting = av.get("reason") or "Training is not available right now."
                return "waiting:unavailable"
            try:
                self.trainer.start(nxt["voice"], nxt["preset"], resume=bool(nxt.get("resume")), sources=nxt.get("plan"))
            except RuntimeError as e:
                if "Another voice is training" in str(e):
                    self.waiting = str(e)
                    return "waiting:manual"
                nxt.update(status="failed", finished=self.clock(), error=str(e), message=str(e))
                self._save()
                return f"failed:{nxt['id']}"
            except (FileNotFoundError, ValueError) as e:
                msg = str(e)
                if not self._voice_exists(nxt["voice"]):
                    msg = f"{nxt.get('voice_name') or 'This voice'} was deleted, so its training was skipped."
                nxt.update(status="failed", finished=self.clock(), error=msg, message=msg)
                self._save()
                return f"failed:{nxt['id']}"
            except Exception as e:  # noqa: BLE001
                nxt.update(status="failed", finished=self.clock(), error=f"{type(e).__name__}: {e}", message=f"Could not start: {e}")
                self._save()
                return f"failed:{nxt['id']}"
            nxt.update(status="running", started=self.clock(), finished=None, error=None, message="Starting...")
            self.waiting = None
            self._save()
            return f"started:{nxt['id']}"

    def drain(self, max_steps: int = 50) -> str:
        """Tick until nothing more happens right now (used after a failed start, so the next job begins at once)."""
        last = "idle"
        for _ in range(max_steps):
            last = self.tick()
            if not (last.startswith("failed:") or last.startswith("settled:")):
                break
        return last

    def kick(self) -> None:
        """Try to start something now (called after add/resume) without waiting for the next poll."""
        try:
            if self._thread is None or not self._thread.is_alive():
                return  # tests and tools call tick() themselves
            self.drain()
        except Exception:  # noqa: BLE001
            pass

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self.drain()
            except Exception:  # noqa: BLE001
                import traceback
                traceback.print_exc()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="train-queue")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    # ------------------------------------------------------------------ voices
    def on_voice_deleted(self, vid: str) -> None:
        with self._lock:
            for j in self._jobs:
                if j["voice"] == vid and j["status"] == "queued":
                    j.update(status="failed", finished=self.clock(), error="voice deleted",
                             message=f"{j.get('voice_name') or 'This voice'} was deleted, so its training was skipped.")
                elif j["voice"] == vid and j["status"] == "running":
                    j["message"] = "The voice was deleted; stopping."
            self._save()

    # ------------------------------------------------------------------ view
    def public(self) -> dict:
        with self._lock:
            jobs = []
            for j in self._jobs:
                o = {k: v for k, v in j.items() if k != "plan"}
                o["audio_s"] = round(sum(float(e.get("used_s") or e.get("seconds") or 0) for e in (j.get("plan") or [])), 1)
                o["audio_items"] = len(j.get("plan") or [])
                if j["status"] == "running":
                    try:
                        st = self.trainer.public(j["voice"])
                        o.update(step=st.get("step"), total=st.get("total"), eta_s=st.get("eta_s"), loss=st.get("loss"),
                                 message=st.get("message"), train_status=st.get("status"),
                                 percent=round(100 * (st.get("step") or 0) / st["total"], 1) if st.get("total") else 0)
                    except Exception:  # noqa: BLE001
                        pass
                elif j["status"] == "done":
                    o["percent"] = 100
                else:
                    o["percent"] = round(100 * (j.get("step") or 0) / j["total"], 1) if j.get("total") else 0
                jobs.append(o)
            manual = None
            b = self.trainer.busy()
            if b and not (self.running_job() and self.running_job()["voice"] == b):
                st = self.trainer.state(b)
                manual = {"voice": b, "voice_name": self.trainer._voice_name(b), "step": st.get("step"), "total": st.get("total"),
                          "message": st.get("message")}
            counts = {s: sum(1 for j in self._jobs if j["status"] == s) for s in STATUSES}
            return {"jobs": jobs, "settings": dict(self.settings), "paused": self.paused, "waiting": self.waiting,
                    "manual": manual, "counts": counts, "presets": dict(vt.STEP_PRESETS), "preset_labels": dict(vt.STEP_LABELS),
                    "default_preset": vt.DEFAULT_PRESET}
