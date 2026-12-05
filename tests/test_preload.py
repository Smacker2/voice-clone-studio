"""Tests for 1.4.8 background model preloading: the Preloader (non-blocking, one run at a time, graceful failures),
the settings (preload on by default, unload-after-idle off by default), what the server preloads (engine choice, GPU /
VRAM / Live / training guards, last voice), the status endpoints, the UI wiring, and that a Live / Convert that starts
during a preload waits on the same load instead of loading twice. Runs on Linux without a GPU."""
from __future__ import annotations

import io
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import test_training as TT  # noqa: E402  (sets VCS_DATA / VCS_SKIP_UPDATE, gives ok())
os.environ["VCS_SKIP_PRELOAD"] = "1"

import memory_manager as mm  # noqa: E402
import preload as pl  # noqa: E402
import seedvc_engine as se  # noqa: E402
import server  # noqa: E402

ok, results = TT.ok, TT.results
TMPROOT = TT.TMPROOT


def wait_until(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return bool(cond())


# ------------------------------------------------------------------ the Preloader
def test_preloader():
    gate, started, seen = threading.Event(), threading.Event(), []

    def slow(report):
        started.set()
        report("Loading Seed-VC on your GPU…")
        gate.wait(5)
        return {"loaded": ["seedvc"]}
    p = pl.Preloader(slow)
    ok("preloader: nothing happens until start()", p.public()["state"] == "idle" and p.runs == 0)
    t0 = time.time()
    ok("preloader: start() returns at once (does not block the caller)", p.start() is True and time.time() - t0 < 0.5)
    ok("preloader: work runs in a background thread", started.wait(2) and p._thread is not threading.current_thread())
    ok("preloader: state is loading with the progress message", p.public()["state"] == "loading" and "Seed-VC" in p.public()["message"], p.public())
    ok("preloader: a second start while running is refused (one load at a time)", p.start() is False and p.runs == 1)
    ok("preloader: wait() times out while still loading", p.wait(0.05) is False)
    gate.set()
    ok("preloader: wait() returns when finished", p.wait(3) is True)
    pub = p.public()
    ok("preloader: ready, with what was loaded and how long it took", pub["state"] == "ready" and pub["loaded"] == ["seedvc"] and pub["seconds"] is not None and pub["error"] is None, pub)
    ok("preloader: can run again after finishing", p.start() is True and p.wait(3) and p.runs == 2)

    # switched off
    on = {"v": False}
    q = pl.Preloader(lambda r: seen.append("ran") or {}, enabled=lambda: on["v"])
    ok("preloader: switched off -> start() does nothing, state off", q.start() is False and q.public()["state"] == "off" and not seen)
    ok("preloader: 'Load models now' (force) works even when switched off", q.start(force=True) is True and q.wait(3) and seen == ["ran"])
    on["v"] = True
    ok("preloader: switched on -> normal start", q.start() is True and q.wait(3) and q.runs == 2)
    boom = pl.Preloader(lambda r: {}, enabled=lambda: 1 / 0)
    ok("preloader: a failing enabled() check counts as on and never raises", boom.start() is True and boom.wait(3))

    # nothing to preload
    def skip(report):
        raise pl.Skip("No NVIDIA graphics card found.")
    s = pl.Preloader(skip)
    s.start(); s.wait(3)
    ok("preloader: Skip -> state skipped with the reason, no error", s.public()["state"] == "skipped" and "No NVIDIA" in s.public()["message"] and s.public()["error"] is None)

    # failures never escape
    for exc in (RuntimeError("CUDA out of memory"), MemoryError("oom"), ImportError("no torch"), SystemExit(3), KeyboardInterrupt()):
        def bad(report, exc=exc):
            raise exc
        f = pl.Preloader(bad)
        try:
            f.start(); done = f.wait(3); crashed = False
        except BaseException:  # noqa: BLE001
            done, crashed = False, True
        ok(f"preloader: {type(exc).__name__} is caught, logged and shown", done and not crashed and f.public()["state"] == "error"
           and type(exc).__name__ in (f.public()["error"] or ""), f.public())
    ok("preloader: error message tells the user it loads on first use", "load when you use them" in f.public()["message"])
    f2 = pl.Preloader(lambda r: {"loaded": ["vc"]})
    f2.state = "error"
    ok("preloader: can start again after an error", f2.start() is True and f2.wait(3) and f2.public()["state"] == "ready")

    # the delay lets the server come up first
    d = pl.Preloader(lambda r: {})
    t0 = time.time()
    d.start(delay=0.3); d.wait(3)
    ok("preloader: start(delay) waits before loading", time.time() - t0 >= 0.28 and d.public()["state"] == "ready")


# ------------------------------------------------------------------ settings
def test_settings():
    p = TMPROOT / "pre-set" / "memory-settings.json"
    s = mm.MemorySettings(p)
    ok("settings: preload at startup is ON by default", s.get()["preload_at_startup"] is True)
    ok("settings: unload after idle is OFF by default", s.get()["free_when_idle"] is False)
    ok("settings: default idle time once switched on is 15 min", s.get()["idle_minutes"] == 15)
    ok("settings: 15 / 30 / 60 are valid idle choices", all(c in mm.IDLE_CHOICES for c in (15, 30, 60)))
    s.update({"preload_at_startup": False, "free_when_idle": True, "idle_minutes": 30})
    s2 = mm.MemorySettings(p)
    ok("settings: saved with the other settings and re-read", s2.get() == {"free_when_idle": True, "idle_minutes": 30, "preload_at_startup": False}, s2.get())
    ok("settings: stored in the same memory-settings.json file", json.loads(p.read_text())["preload_at_startup"] is False)
    try:
        s.update({"preload_at_startup": "yes"}); raised = False
    except ValueError:
        raised = True
    ok("settings: a non-boolean preload value is rejected", raised)
    p.write_text(json.dumps({"free_when_idle": True, "idle_minutes": 5}))
    old = mm.MemorySettings(p).get()
    ok("settings: a file saved by 1.4.7 keeps its choices and gains preload ON", old == {"free_when_idle": True, "idle_minutes": 5, "preload_at_startup": True}, old)
    p.write_text(json.dumps({"preload_at_startup": 1}))
    ok("settings: junk preload value falls back to the default", mm.MemorySettings(p).get()["preload_at_startup"] is True)
    p.write_text("{not json")
    ok("settings: a corrupt file gives defaults", mm.MemorySettings(p).get() == mm.DEFAULTS)


# ------------------------------------------------------------------ what the server preloads
class Fakes:
    """Swap the server's engine / trainer / activity pieces for fakes, restore afterwards."""

    def __init__(self, gpu=True, engine="seedvc", vram=(8192, 500), training=False, live=False, voice=None):
        self.gpu, self.engine, self.vram, self.training, self.live, self.voice = gpu, engine, vram, training, live, voice
        self.log = []

    def __enter__(self):
        S = server
        self.saved = (S.ENGINES.gpu, S.ENGINES.resolve, S.ENGINES.apply_device, S.ENGINES.worker, S.TRAINER.busy, S.QUEUE.busy,
                      S.ACTIVITY.live_active, S.mm.gpu_usage, S.ensure_vc, S.get_active, S.voice_ref, S.refprep.prepared_ref,
                      S.refprep.reference_f0)
        log = self.log
        S.ENGINES.gpu = lambda: {"present": self.gpu}
        S.ENGINES.resolve = lambda start_install=False: log.append(("resolve", start_install)) or {"engine": self.engine}
        S.ENGINES.apply_device = lambda: log.append("apply_device")
        S.ENGINES.worker = SimpleNamespace(start=lambda: log.append("worker.start") or {}, alive=lambda: False)
        S.TRAINER.busy = lambda: self.training
        S.QUEUE.busy = lambda: False
        S.ACTIVITY.live_active = lambda: self.live
        S.mm.gpu_usage = lambda pids, **k: {"available": self.vram is not None, "total_mb": self.vram[0] if self.vram else None,
                                             "used_mb": self.vram[1] if self.vram else None}
        S.ensure_vc = lambda: log.append("ensure_vc")
        S.get_active = lambda: self.voice
        S.voice_ref = lambda vid: Path("/x") / vid / "ref.wav"
        S.refprep.prepared_ref = lambda ref, *a, **k: log.append(("prepared_ref", str(ref)))
        S.refprep.reference_f0 = lambda ref: log.append(("f0", str(ref)))
        return self

    def __exit__(self, *a):
        S = server
        (S.ENGINES.gpu, S.ENGINES.resolve, S.ENGINES.apply_device, S.ENGINES.worker, S.TRAINER.busy, S.QUEUE.busy,
         S.ACTIVITY.live_active, S.mm.gpu_usage, S.ensure_vc, S.get_active, S.voice_ref, S.refprep.prepared_ref,
         S.refprep.reference_f0) = self.saved


def run_work(**kw):
    msgs = []
    with Fakes(**kw) as f:
        try:
            res = server._preload_work(msgs.append)
            err = None
        except pl.Skip as e:
            res, err = None, str(e)
    return res, err, f.log, msgs


def test_server_work():
    res, err, log, msgs = run_work(voice="abc123")
    ok("work: Seed-VC engine -> device applied, worker started once, voice prepared",
       res == {"loaded": ["seedvc"], "voice": "abc123"} and log.count("worker.start") == 1 and "apply_device" in log
       and ("prepared_ref", "/x/abc123/ref.wav") in log and ("f0", "/x/abc123/ref.wav") in log, log)
    ok("work: never starts an install (resolve(start_install=False))", ("resolve", False) in log and ("resolve", True) not in log)
    ok("work: progress messages are plain", any("Seed-VC" in m for m in msgs) and any("last voice" in m for m in msgs), msgs)
    res, err, log, _ = run_work(engine="freevc", voice=None)
    ok("work: FreeVC engine -> FreeVC loaded, Seed-VC untouched, no voice step when there is no active voice",
       res == {"loaded": ["vc"], "voice": None} and log.count("ensure_vc") == 1 and "worker.start" not in log, log)
    res, err, log, _ = run_work(gpu=False)
    ok("work: no GPU -> skipped with a plain reason, nothing loaded", res is None and "No NVIDIA" in err and "worker.start" not in log and "ensure_vc" not in log, err)
    res, err, log, _ = run_work(vram=(8192, 7000))
    ok("work: not enough free VRAM (a game is running) -> skipped, nothing loaded", res is None and "free graphics memory" in err and "worker.start" not in log, err)
    res, err, log, _ = run_work(vram=(8192, 6300))
    ok("work: 1.8 GB free is enough", res is not None and "worker.start" in log, err)
    res, err, log, _ = run_work(vram=None)
    ok("work: no nvidia-smi reading -> still tries (the guard only blocks on a real number)", res is not None and "worker.start" in log, err)
    res, err, log, _ = run_work(live=True)
    ok("work: Live already running -> skipped", res is None and "Live" in err and "worker.start" not in log, err)
    res, err, log, _ = run_work(training=True)
    ok("work: a voice is training -> skipped", res is None and "training" in err and "worker.start" not in log, err)

    # a failing voice-prepare step does not fail the preload
    with Fakes(voice="abc123") as f:
        def boom(*a, **k):
            raise RuntimeError("bad wav")
        server.refprep.prepared_ref = boom
        res = server._preload_work(lambda m: None)
    ok("work: a voice that cannot be prepared does not fail the preload", res and res["loaded"] == ["seedvc"])

    # a worker that fails to start (OOM) -> the Preloader shows an error, the fail counter is untouched
    with Fakes() as f:
        def oom():
            raise se.WorkerError("CUDA out of memory")
        server.ENGINES.worker = SimpleNamespace(start=oom, alive=lambda: False)
        fails = server.ENGINES.fails
        p = pl.Preloader(server._preload_work)
        p.start(); p.wait(3)
        ok("work: OOM while loading -> error state, logged, no crash", p.public()["state"] == "error" and "out of memory" in p.public()["error"], p.public())
        ok("work: a failed preload does not push Live onto FreeVC (failure counter untouched)", server.ENGINES.fails == fails)


# ------------------------------------------------------------------ same load, no double-load
class FakePopen:
    """Stands in for the Seed-VC worker process: takes a while to 'load', then reports ready."""
    spawned = 0
    lock = threading.Lock()

    def __init__(self, cmd, **kw):
        with FakePopen.lock:
            FakePopen.spawned += 1
        self.stdin = io.StringIO()
        self._alive = True

        def lines():
            time.sleep(0.6)
            yield json.dumps({"event": "ready", "device": "cuda", "load_s": 0.6}) + "\n"
        self.stdout = lines()

    def poll(self):
        return None if self._alive else 0

    def wait(self, timeout=None):
        self._alive = False

    def kill(self):
        self._alive = False


def test_no_double_load():
    d = TMPROOT / "dbl"
    p = se.Paths(d, ROOT)
    p.worker_script = d / "w.py"
    (d / "engines").mkdir(parents=True, exist_ok=True)
    p.venv_python.parent.mkdir(parents=True, exist_ok=True)
    p.venv_python.write_text("#fake")
    FakePopen.spawned = 0
    w = se.Worker(p, popen=FakePopen, start_timeout=10)
    em = se.EngineManager(p, worker=w, detect=lambda: {"present": True, "gpus": [{"name": "RTX 2070 SUPER", "index": 0, "memory_mb": 8192}]})
    pre = pl.Preloader(lambda report: (em.apply_device(), w.start(), {"loaded": ["seedvc"]})[2])
    pre.start()
    ok("same-load: preload is loading", wait_until(lambda: pre.public()["state"] == "loading" and w.status == "starting"))
    got = []
    t0 = time.time()
    live = threading.Thread(target=lambda: got.append(em.warm()), name="live-start")   # what Live does on Start
    live.start()
    ok("same-load: Live start waits while the preload is loading (not already finished)", live.is_alive() and not got)
    live.join(5)
    ok("same-load: Live gets the already-loaded worker", got and got[0].get("event") == "ready" and time.time() - t0 < 3)
    pre.wait(3)
    ok("same-load: exactly one worker process was started", FakePopen.spawned == 1 and pre.public()["state"] == "ready", FakePopen.spawned)
    # many callers at once
    FakePopen.spawned = 0
    w.stop()
    threads = [threading.Thread(target=em.warm) for _ in range(5)]
    pre2 = pl.Preloader(lambda report: (w.start(), {"loaded": ["seedvc"]})[1])
    pre2.start()
    for t in threads: t.start()
    for t in threads: t.join(8)
    pre2.wait(8)
    ok("same-load: preload + 5 simultaneous Live starts -> still one process", FakePopen.spawned == 1, FakePopen.spawned)
    w.stop()
    ok("same-load: the idle unload frees it again and the next use loads it on demand",
       not w.alive() and em.warm().get("event") == "ready" and FakePopen.spawned == 2)
    w.stop()


def test_idle_unload_waits_for_preload():
    """The idle reaper must not free a model that is being loaded right now."""
    d = TMPROOT / "reap"
    p = se.Paths(d, ROOT)
    p.worker_script = d / "w.py"
    (d / "engines").mkdir(parents=True, exist_ok=True)
    p.venv_python.parent.mkdir(parents=True, exist_ok=True)
    p.venv_python.write_text("#fake")
    w = se.Worker(p, popen=FakePopen, start_timeout=10)
    t = threading.Thread(target=w.start)
    t.start()
    wait_until(lambda: w.status == "starting")
    ok("reaper: a worker that is still loading is never freed", w.stop_if_idle(0.0) is False)
    t.join(5)
    ok("reaper: once loaded and idle it can be freed", w.alive() and w.stop_if_idle(0.0) is True and not w.alive())


# ------------------------------------------------------------------ endpoints + UI wiring
def test_endpoints_and_ui():
    from fastapi.testclient import TestClient
    c = TestClient(server.app)
    st = c.get("/api/status").json()
    ok("api: /api/status carries the preload block", "preload" in st and {"state", "message", "models_loaded", "enabled"} <= set(st["preload"]), st.get("preload"))
    ok("api: the XTTS model is lazy (not loaded at startup, not 'loading')", st["status"] == "idle")
    pr = c.get("/api/preload").json()
    ok("api: /api/preload reports state", pr["state"] in pl.STATES and pr["enabled"] is True, pr)
    m = c.get("/api/memory").json()
    ok("api: /api/memory settings include preload_at_startup (default on) and unload after idle (default off)",
       m["settings"]["preload_at_startup"] is True and m["settings"]["free_when_idle"] is False, m["settings"])
    r = c.post("/api/memory/settings", json={"preload_at_startup": False})
    ok("api: preload can be switched off and is saved", r.status_code == 200 and r.json()["settings"]["preload_at_startup"] is False)
    ok("api: switched off is reflected in /api/preload", c.get("/api/preload").json()["enabled"] is False)
    r = c.post("/api/memory/settings", json={"preload_at_startup": True, "free_when_idle": True, "idle_minutes": 60})
    ok("api: unload after idle 60 min accepted", r.status_code == 200 and r.json()["settings"]["idle_minutes"] == 60 and r.json()["settings"]["free_when_idle"] is True)
    r = c.post("/api/memory/settings", json={"idle_minutes": 7})
    ok("api: invalid idle time still rejected", r.status_code == 400)
    c.post("/api/memory/settings", json={"free_when_idle": False, "idle_minutes": 15, "preload_at_startup": True})

    # 'Load models now' runs the preload (with fakes) and reports it
    with Fakes(voice=None) as f:
        r = c.post("/api/preload/run").json()
        server.PRELOAD.wait(5)
        after = c.get("/api/preload").json()
    ok("api: POST /api/preload/run starts a preload and it finishes ready", r["started"] is True and after["state"] == "ready" and after["loaded"] == ["seedvc"], after)

    # a failing preload must not break /api/status
    with Fakes() as f:
        server.ENGINES.worker = SimpleNamespace(start=lambda: (_ for _ in ()).throw(RuntimeError("no cuda")), alive=lambda: False)
        c.post("/api/preload/run"); server.PRELOAD.wait(5)
        st = c.get("/api/status")
    ok("api: a failed preload shows as error and the app keeps answering", st.status_code == 200 and st.json()["preload"]["state"] == "error")
    server.PRELOAD.state = "idle"

    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    ok("ui: Settings has 'Preload models at startup' and 'Load models now'", "Preload models at startup" in html and 'id="preloadToggle"' in html and 'id="preloadNow"' in html)
    ok("ui: Settings has 'Unload models after idle' (Off / 15 / 30 / 60)", "Unload models after idle" in html and 'new Option("Off", "0")' in js and "[15, 30, 60]" in js)
    ok("ui: the old 'Free memory when idle' checkbox is gone", "memIdleToggle" not in html and "memIdleToggle" not in js)
    ok("ui: the header pill shows Loading models… / Ready from /api/status preload", "s.preload" in js and "Loading models…" in js and '"Ready"' in js)
    ok("ui: status polling speeds up while preloading", "preloading" in js and "pollStatusSoon" in js)
    ok("ui: assets are versioned for 1.4.8", "style.css?v=1.4.8" in html and "app.js?v=1.4.8" in html)


def test_startup_wiring():
    src = (ROOT / "server.py").read_text(encoding="utf-8")
    ok("startup: serve() starts the preload in the background after a short delay", "PRELOAD.start(delay=PRELOAD_DELAY_S)" in src and "PRELOAD_DELAY_S = 2.0" in src)
    ok("startup: preload is started from a thread inside the Preloader (serve() never waits)", "PRELOAD.wait" not in src)
    ok("startup: the old 'load XTTS at startup' path is gone", "_load_model_bg" not in src)
    ok("startup: the preload honours the saved switch", 'enabled=lambda: MEMSET.get()["preload_at_startup"]' in src)
    ok("startup: XTTS stays lazy (preload does not load text-to-speech)", "XTTS.request(\"load\")" in src and "ensure_vc()" in src and "load_model()" not in src.split("def _preload_work")[1].split("PRELOAD = ")[0])
    # serve(block=False) really returns promptly with the preload running in the background
    os.environ["VCS_SKIP_PRELOAD"] = ""
    os.environ["NO_BROWSER"] = "1"
    os.environ["VCS_SKIP_MIC"] = "1"
    server.PRELOAD_DELAY_S, old_delay = 0.0, server.PRELOAD_DELAY_S
    ran = threading.Event()
    old_work = server.PRELOAD.work
    server.PRELOAD.work = lambda report: (time.sleep(0.8), ran.set(), {"loaded": []})[2]
    server.PRELOAD.state = "idle"
    try:
        t0 = time.time()
        srv = server.serve(open_browser=False, block=False)
        took = time.time() - t0
        ok("startup: serve() returns without waiting for the preload", took < 0.7 and server.PRELOAD.public()["state"] in ("waiting", "loading"), (took, server.PRELOAD.public()))
        ok("startup: the preload then runs by itself", ran.wait(3) and server.PRELOAD.wait(3) and server.PRELOAD.public()["state"] == "ready")
    finally:
        server.PRELOAD.work = old_work
        server.PRELOAD_DELAY_S = old_delay
        server.REAPER.stop()
        os.environ["VCS_SKIP_PRELOAD"] = "1"
    server.PRELOAD.state = "idle"


def main() -> int:
    tests = [test_preloader, test_settings, test_server_work, test_no_double_load, test_idle_unload_waits_for_preload,
             test_endpoints_and_ui, test_startup_wiring]
    for t in tests:
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback; traceback.print_exc()
            ok(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
    passed = sum(1 for r in results if r[0])
    print(f"\n{passed}/{len(results)} preload/1.4.8 tests passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
