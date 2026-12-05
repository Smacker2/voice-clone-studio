"""Tests for 1.4.8 load safety: the global model-load gate (one heavy load at a time across XTTS / FreeVC / Seed-VC /
training), RAM + VRAM checks with unloading of idle engines, refusal instead of loading into a full PC, low priority
while loading, preload skipping, the HDD tip, and the server wiring. Runs on Linux without a GPU."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import test_training as TT  # noqa: E402  (sets VCS_DATA / VCS_SKIP_UPDATE, gives ok())
os.environ["VCS_SKIP_PRELOAD"] = "1"
os.environ["VCS_SKIP_DRIVECHECK"] = "1"

import driveinfo  # noqa: E402
import loadguard as lg  # noqa: E402
import model_host as mh  # noqa: E402
import seedvc_engine as se  # noqa: E402
import server  # noqa: E402
import voice_trainer as vt  # noqa: E402

ok, results = TT.ok, TT.results
TMPROOT = TT.TMPROOT
GB = 1024


def wait_until(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return bool(cond())


class World:
    """Fake PC: free RAM / VRAM that rise when an engine is unloaded, plus fake engines the gate can unload."""

    def __init__(self, ram=16 * GB, vram=8 * GB, vram_total=8 * GB, **loaded_mb):
        self.ram, self.vram, self.vram_total = ram, vram, vram_total
        self.engines = {}
        self.unloaded = []
        self.priority = []
        self.gate = lg.LoadGate(ram_probe=lambda: self.ram, gpu_probe=self._gpu, sleep=lambda s: None,
                                priority=lambda pid, low: self.priority.append((pid, low)) or True)

    def _gpu(self):
        return None if self.vram is None else (self.vram, self.vram_total)

    def add(self, name, loaded=True, busy=None, ram=0, vram=0):
        st = {"loaded": loaded, "busy": busy, "ram": ram, "vram": vram}
        self.engines[name] = st

        def unload():
            if not st["loaded"]:
                return False
            st["loaded"] = False
            self.ram += st["ram"]
            if self.vram is not None:
                self.vram += st["vram"]
            self.unloaded.append(name)
            return True
        self.gate.register(name, lambda: st["loaded"], lambda: st["busy"], unload)
        return st


# ------------------------------------------------------------------ the lock
def test_one_at_a_time():
    w = World()
    order, inside, peak = [], [0], [0]
    lockp = threading.Lock()

    def job(name, hold):
        with w.gate.load(name):
            with lockp:
                inside[0] += 1; peak[0] = max(peak[0], inside[0])
            order.append(("in", name))
            time.sleep(hold)
            order.append(("out", name))
            with lockp:
                inside[0] -= 1
    ts = [threading.Thread(target=job, args=(n, 0.15)) for n in ("xtts", "seedvc", "vc", "train")]
    for t in ts: t.start()
    ok("gate: a load is shown as running", wait_until(lambda: w.gate.loading() is not None))
    ok("gate: the others are counted as waiting", wait_until(lambda: w.gate.waiting() >= 1), w.gate.waiting())
    for t in ts: t.join(10)
    ok("gate: four engines loading at once -> never more than one inside", peak[0] == 1, peak)
    ok("gate: each load finishes before the next starts", all(order[i][0] == "in" and order[i + 1][0] == "out" and order[i][1] == order[i + 1][1] for i in range(0, 8, 2)), order)
    ok("gate: nothing left loading or waiting afterwards", w.gate.loading() is None and w.gate.waiting() == 0)

    with w.gate.load("xtts"):
        with w.gate.load("xtts"):
            inner = w.gate.loading()
    ok("gate: a nested load on the same thread passes through (no deadlock)", inner == "xtts" and w.gate.loading() is None)
    try:
        with w.gate.load("xtts"):
            raise RuntimeError("load crashed")
    except RuntimeError:
        pass
    got = []
    t = threading.Thread(target=lambda: (w.gate.load("vc").__enter__(), got.append(1)))
    t.start(); t.join(2)
    ok("gate: a load that crashes still releases the gate", got == [1])


# ------------------------------------------------------------------ memory checks and making room
def test_make_room():
    # plenty of everything on a big card: nothing is unloaded
    w = World(vram=20 * GB, vram_total=24 * GB)
    w.add("xtts", ram=3 * GB, vram=2 * GB); w.add("vc"); w.add("seedvc")
    with w.gate.load("seedvc"):
        pass
    ok("room: lots of RAM and a big GPU -> nothing is unloaded", w.unloaded == [])

    # 8 GB card: XTTS and the voice engines are never resident together
    w = World()
    w.add("xtts", ram=3 * GB, vram=2 * GB); w.add("vc"); w.add("seedvc", loaded=False)
    with w.gate.load("seedvc"):
        pass
    ok("room: 8 GB card, loading Seed-VC for Live -> idle XTTS is unloaded first, even with free memory", w.unloaded == ["xtts"], w.unloaded)
    w = World()
    w.add("xtts", loaded=False); w.add("seedvc", ram=3 * GB, vram=2 * GB); w.add("vc", ram=2 * GB, vram=GB)
    with w.gate.load("xtts"):
        pass
    ok("room: ...and the reverse: loading XTTS unloads the idle voice engines", sorted(w.unloaded) == ["seedvc", "vc"], w.unloaded)
    w = World(vram=None)
    w.add("xtts", ram=3 * GB); w.add("seedvc", loaded=False)
    with w.gate.load("seedvc"):
        pass
    ok("room: an unknown GPU size is treated as small", w.unloaded == ["xtts"], w.unloaded)

    # engines in use are never unloaded
    w = World()
    w.add("xtts", busy="it is working right now", ram=3 * GB, vram=2 * GB); w.add("seedvc", loaded=False)
    with w.gate.load("seedvc"):
        pass
    ok("room: XTTS mid-generation is never unloaded (memory is enough, so the load goes ahead)", w.unloaded == [] and w.engines["xtts"]["loaded"])
    w = World()
    w.add("seedvc", busy="Live is running", ram=3 * GB, vram=2 * GB); w.add("xtts", loaded=False)
    with w.gate.load("xtts"):
        pass
    ok("room: Live running -> Seed-VC is never unloaded", w.unloaded == [] and w.engines["seedvc"]["loaded"])

    # RAM short -> unload another idle engine (same family, so only the shortage rule applies), then continue
    w = World(ram=3 * GB, vram=20 * GB, vram_total=24 * GB)
    w.add("vc", ram=3 * GB, vram=GB); w.add("seedvc", loaded=False); w.add("xtts", loaded=False)
    with w.gate.load("seedvc"):
        pass
    ok("room: short of RAM -> the idle FreeVC is unloaded, then Seed-VC loads", w.unloaded == ["vc"], w.unloaded)
    # unloads only as many as needed
    w = World(ram=3 * GB, vram=20 * GB, vram_total=24 * GB)
    a = w.add("vc", ram=2 * GB); b = w.add("xtts", ram=3 * GB); w.add("seedvc", loaded=False)
    with w.gate.load("seedvc"):
        pass
    ok("room: stops unloading as soon as there is enough", w.unloaded == ["vc"] or w.unloaded == ["xtts"] or len(w.unloaded) < 2, w.unloaded)

    # still short -> refuse, nothing loaded, gate released, plain message
    w = World(ram=2 * GB)
    w.add("xtts", busy="it is working right now", ram=3 * GB, vram=2 * GB); w.add("seedvc", loaded=False)
    entered = []
    try:
        with w.gate.load("seedvc"):
            entered.append(1)
        msg = None
    except lg.LoadRefused as e:
        msg = str(e)
    ok("refuse: short of RAM and nothing can be freed -> LoadRefused, the load body never runs", msg and not entered, msg)
    ok("refuse: the message is plain and says what is short", "Not enough free memory" in msg and "Seed-VC" in msg and "GB" in msg and "Close other programs" in msg, msg)
    ok("refuse: the message says what is in use and why it was kept", "text-to-speech" in msg and "in use" in msg and "not unloaded" in msg, msg)
    ok("refuse: counted and logged", w.gate.refusals == 1 and w.gate.events[-1]["what"] == "refused")
    ok("refuse: the gate is free again afterwards", w.gate.loading() is None and w.gate._lock.acquire(blocking=False) and (w.gate._lock.release() or True))

    w = World(vram=800)
    w.add("vc", loaded=False)
    try:
        with w.gate.load("seedvc"):
            pass
        msg = None
    except lg.LoadRefused as e:
        msg = str(e)
    ok("refuse: short of graphics memory -> refused, message mentions graphics memory", msg and "graphics memory" in msg, msg)

    w = World(ram=2 * GB)
    w.add("xtts", ram=3 * GB, vram=2 * GB); w.add("seedvc", loaded=False)
    w.gate.enabled = False
    with w.gate.load("seedvc"):
        pass
    ok("room: checks switched off -> no unloading, no refusal (the lock still applies)", w.unloaded == [])

    w = World(ram=None, vram=None)
    w.add("seedvc", loaded=False)
    with w.gate.load("seedvc"):
        pass
    ok("refuse: no memory reading at all -> never refuses", True)

    # training takes the whole GPU: everything idle is unloaded, busy ones stay
    w = World(vram=20 * GB, vram_total=24 * GB)
    w.add("xtts", ram=3 * GB, vram=2 * GB); w.add("vc", ram=GB, vram=GB); w.add("seedvc", busy="Live is running", ram=GB, vram=GB)
    with w.gate.load("train"):
        pass
    ok("room: training unloads every idle engine but not one in use", sorted(w.unloaded) == ["vc", "xtts"] and w.engines["seedvc"]["loaded"], w.unloaded)

    # same family not touched on a big card with plenty of room
    w = World(vram=20 * GB, vram_total=24 * GB)
    w.add("vc", ram=GB, vram=GB); w.add("seedvc", loaded=False)
    with w.gate.load("seedvc"):
        pass
    ok("room: FreeVC and Seed-VC may stay together when memory allows", w.unloaded == [])


# ------------------------------------------------------------------ preload never waits
def test_nowait():
    w = World()
    w.add("seedvc", loaded=False)
    started, release = threading.Event(), threading.Event()

    def holder():
        with w.gate.load("xtts"):
            started.set(); release.wait(5)
    t = threading.Thread(target=holder); t.start(); started.wait(2)
    t0 = time.time()
    try:
        with w.gate.nowait():
            with w.gate.load("seedvc"):
                pass
        err = None
    except lg.LoadBusy as e:
        err = str(e)
    ok("nowait: another load is running -> skipped at once, not queued", err and "Another model is loading" in err and time.time() - t0 < 0.5, err)
    ok("nowait: LoadBusy is a LoadRefused (callers handle both)", issubclass(lg.LoadBusy, lg.LoadRefused))
    release.set(); t.join(3)
    low = World(ram=3.8 * GB)
    low.add("vc", loaded=False)
    try:
        with low.gate.nowait():
            with low.gate.load("vc"):
                pass
        err = None
    except lg.LoadBusy as e:
        err = str(e)
    ok("nowait: under 4 GB free RAM -> a preload is skipped", err and "Free memory is low" in err, err)
    with low.gate.load("vc"):
        pass
    ok("nowait: the 4 GB rule is for preloads only: the user's own FreeVC load at 3.8 GB free still goes ahead", low.gate.loading() is None)
    okw = World(ram=8 * GB)
    okw.add("seedvc", loaded=False)
    with okw.gate.nowait():
        with okw.gate.load("seedvc"):
            pass
    ok("nowait: enough RAM and no other load -> a preload goes ahead", okw.gate.loading() is None)
    ok("nowait: the flag is cleared afterwards (normal loads wait their turn again)", getattr(okw.gate._tl, "nowait", False) is False)


# ------------------------------------------------------------------ priority
def test_priority():
    w = World()
    with w.gate.load("seedvc") as t:
        t.attach(1234)
        t.attach(None)
        inside = list(w.priority)
    ok("priority: a loading model process is set below normal", inside == [(1234, True)], inside)
    ok("priority: and put back to normal when the load ends", w.priority == [(1234, True), (1234, False)], w.priority)
    try:
        with w.gate.load("seedvc") as t:
            t.attach(77)
            raise RuntimeError("x")
    except RuntimeError:
        pass
    ok("priority: also restored when the load fails", w.priority[-1] == (77, False))
    tk = lg.Ticket("x", priority=lambda pid, low: 1 / 0)
    tk.attach(5); tk.close()
    ok("priority: a failing priority call is ignored", True)
    # the real thing on Linux (below-normal = nice 10)
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        did = lg._set_priority(p.pid, True)
        import psutil
        low = psutil.Process(p.pid).nice() if did else None
        ok("priority: real process is lowered", did and low == (psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10), low)
    except ImportError:
        ok("priority: real process is lowered (psutil missing here)", True)
    finally:
        p.kill(); p.wait()
    ok("priority: a pid that does not exist is handled", lg._set_priority(2 ** 22 - 3, True) in (True, False))


# ------------------------------------------------------------------ probes
def test_probes():
    r = lg.available_ram_mb()
    ok("probe: free RAM is readable and sensible", r and 50 < r < 4_000_000, r)
    saved = sys.modules.get("psutil")
    sys.modules["psutil"] = None          # make `import psutil` fail
    try:
        r2 = lg.available_ram_mb()
    finally:
        if saved is None:
            sys.modules.pop("psutil", None)
        else:
            sys.modules["psutil"] = saved
    ok("probe: without psutil it still reads free RAM (Windows API / /proc)", r2 and r2 > 50, r2)
    ok("probe: GPU reading is None or (free, total) without an NVIDIA card", lg.gpu_free_mb() in (None,) or len(lg.gpu_free_mb()) == 2)
    ok("probe: a probe that raises counts as 'unknown'", lg.LoadGate(ram_probe=lambda: 1 / 0, gpu_probe=lambda: 1 / 0)._ram() is None)


# ------------------------------------------------------------------ real wrappers
FAKE_MODEL = textwrap.dedent('''
    import json, os, sys, time
    role = sys.argv[sys.argv.index("--role") + 1]
    log = os.environ["FAKE_LOADLOG"]
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    with open(log, "a") as f: f.write(f"{role} start {time.time()}\\n")
    time.sleep(float(os.environ.get("FAKE_DELAY", "0.5")))
    with open(log, "a") as f: f.write(f"{role} ready {time.time()}\\n")
    print(json.dumps({"event": "ready", "device": "cpu"}), file=proto, flush=True)
    loaded = False
    for line in sys.stdin:
        req = json.loads(line)
        if req["cmd"] == "shutdown":
            print(json.dumps({"id": req["id"], "ok": True}), file=proto, flush=True); break
        print(json.dumps({"id": req["id"], "ok": True, "role": role, "pid": os.getpid(), "loaded": True}), file=proto, flush=True)
''')


def fake_modelproc(name, role, gate):
    d = TMPROOT / name
    d.mkdir(parents=True, exist_ok=True)
    script = d / "fake_model.py"
    script.write_text(FAKE_MODEL)
    return mh.ModelProc(role, script=script, log_path=d / "log.txt", start_timeout=20, gate=gate)


def test_modelproc_serialised():
    log = TMPROOT / "loadlog.txt"
    os.environ["FAKE_LOADLOG"] = str(log)
    os.environ["FAKE_DELAY"] = "0.6"
    w = World()
    a, b = fake_modelproc("mpa", "xtts", w.gate), fake_modelproc("mpb", "vc", w.gate)
    ts = [threading.Thread(target=lambda m=m: m.request("load")) for m in (a, b)]
    t0 = time.time()
    for t in ts: t.start()
    for t in ts: t.join(30)
    took = time.time() - t0
    ev = [l.split() for l in log.read_text().splitlines()]
    times = {(r, k): float(t) for r, k, t in ev}
    first, second = ("xtts", "vc") if times[("xtts", "start")] < times[("vc", "start")] else ("vc", "xtts")
    ok("modelproc: XTTS and FreeVC asked to load together -> the second starts only after the first is ready",
       times[(second, "start")] >= times[(first, "ready")] - 0.01, times)
    ok("modelproc: both end up loaded", a.loaded and b.loaded and took >= 1.1, took)
    ok("modelproc: the child process was set below normal while loading and back after",
       [x for x in w.priority if x[1]] and [x for x in w.priority if not x[1]], w.priority)
    a.stop(); b.stop()

    # refusal: nothing is started, state not broken
    low = World(ram=2 * GB)
    c = fake_modelproc("mpc", "xtts", low.gate)
    try:
        c.request("load"); err = None
    except lg.LoadRefused as e:
        err = str(e)
    ok("modelproc: low RAM -> LoadRefused, no process started", err and c.proc is None and not c.loaded and c.state != "error", (err, c.state))
    ok("modelproc: refusal is not recorded as an error of the model", c.error is None)
    low.ram = 16 * GB
    ok("modelproc: after memory frees up the same call works", c.request("load")["ok"] and c.loaded)
    c.stop()


class FakeBackend:
    def __init__(self):
        self.loaded = False
        self.loads = 0

    def handle(self, req):
        if req["cmd"] in ("load", "tts", "vc"):
            self.loaded, self.loads = True, self.loads + 1
        return {"ok": True}

    def unload(self):
        self.loaded = False


def test_inproc_gated():
    low = World(ram=2 * GB)
    mp = mh.ModelProc("xtts", inproc=True, backend=FakeBackend(), gate=low.gate)
    try:
        mp.request("load"); err = None
    except lg.LoadRefused as e:
        err = str(e)
    ok("inproc: the packaged app's in-process load is gated too (refused on low RAM)", err and not mp._backend.loaded, err)
    low.ram = 16 * GB
    mp.request("load")
    ok("inproc: loads once memory is there, and a second request does not need the gate", mp._backend.loaded and mp.request("tts")["ok"] and mp._backend.loads == 2)


class FakeWorkerProc:
    spawned = 0

    def __init__(self, cmd, **kw):
        FakeWorkerProc.spawned += 1
        self.pid = 4242
        self.stdin = open(os.devnull, "w")
        self.stdout = iter([json.dumps({"event": "ready", "device": "cuda"}) + "\n"])
        self._alive = True

    def poll(self):
        return None if self._alive else 0

    def wait(self, timeout=None):
        self._alive = False

    def kill(self):
        self._alive = False


def test_worker_gated():
    d = TMPROOT / "wk"
    p = se.Paths(d, ROOT)
    p.worker_script = d / "w.py"
    (d / "engines").mkdir(parents=True, exist_ok=True)
    p.venv_python.parent.mkdir(parents=True, exist_ok=True)
    p.venv_python.write_text("#fake")
    FakeWorkerProc.spawned = 0
    low = World(ram=2 * GB)
    em = se.EngineManager(p, gate=low.gate, detect=lambda: {"present": True, "gpus": [{"name": "RTX", "index": 0, "memory_mb": 8192}]})
    em.worker.popen = FakeWorkerProc
    ok("worker: EngineManager hands its gate to the Seed-VC worker", em.worker.gate is low.gate)
    fails = em.fails
    try:
        em.warm(); err = None
    except lg.LoadRefused as e:
        err = str(e)
    ok("worker: low RAM -> refused with a plain message, nothing spawned", err and "Seed-VC" in err and FakeWorkerProc.spawned == 0, err)
    ok("worker: a refusal is not an engine failure (status stopped, fail counter untouched, no FreeVC fallback)",
       em.worker.status == "stopped" and em.worker.error is None and em.fails == fails and em.last_error is None)
    low.ram = 16 * GB
    info = em.warm()
    ok("worker: loads once there is memory, below-normal priority during the load and normal after",
       info.get("event") == "ready" and FakeWorkerProc.spawned == 1 and low.priority == [(4242, True), (4242, False)], low.priority)
    em.worker.stop()


class FakeTrainProc:
    def __init__(self, gate, log):
        self.pid = 999
        self._done = False
        self.gate, self.log = gate, log
        self.stdout = self._lines()

    def _lines(self):
        yield json.dumps({"event": "loading", "what": "Seed-VC model"}) + "\n"
        self.log.append(("while loading", self.gate.loading()))
        yield json.dumps({"event": "ready", "device": "cuda", "precision": "fp16", "utterances": 5, "resume_step": 0,
                          "batch_size": 2, "accum": 1}) + "\n"
        self.log.append(("after ready", self.gate.loading()))
        yield json.dumps({"event": "done", "out": "x", "steps": 1}) + "\n"
        self._done = True

    def poll(self):
        return 0 if self._done else None

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self._done = True


def test_training_gated():
    w = World()
    seen = []
    base = TMPROOT / "train"
    em = SimpleNamespace(p=None)
    tm = vt.TrainingManager(base / "data", em, base / "voices", popen=lambda *a, **k: FakeTrainProc(w.gate, seen), gate=w.gate)
    tm._cmd = lambda vid, batch, accum: (["fake"], {})
    vid = "0123456789ab"
    tm.tdir(vid).mkdir(parents=True, exist_ok=True)
    rc, last = tm._run_process(vid, 2, 1)
    ok("training: the trainer's model load holds the gate, and releases it as soon as it is ready",
       seen == [("while loading", "train"), ("after ready", None)] and rc == 0 and last.get("event") == "done", seen)
    ok("training: below-normal while loading, normal again at ready", w.priority == [(999, True), (999, False)], w.priority)

    low = World(ram=2 * GB)
    spawned = []
    tm2 = vt.TrainingManager(base / "data2", em, base / "voices", popen=lambda *a, **k: spawned.append(1), gate=low.gate)
    tm2._cmd = lambda vid, batch, accum: (["fake"], {})
    tm2.tdir(vid).mkdir(parents=True, exist_ok=True)
    rc, last = tm2._run_process(vid, 2, 1)
    ok("training: not enough memory -> refused with the reason, trainer not started", rc == 5 and "Not enough free memory" in last["error"] and not spawned, last)
    ok("training: the gate is free after a refusal", low.gate.loading() is None)

    w2 = World()
    holder_in, release = threading.Event(), threading.Event()
    th = threading.Thread(target=lambda: (lambda cm: (cm.__enter__(), holder_in.set(), release.wait(5), cm.__exit__(None, None, None)))(w2.gate.load("xtts")))
    th.start(); holder_in.wait(2)
    seen2 = []
    tm3 = vt.TrainingManager(base / "data3", em, base / "voices", popen=lambda *a, **k: FakeTrainProc(w2.gate, seen2), gate=w2.gate)
    tm3._cmd = lambda vid, batch, accum: (["fake"], {})
    tm3.tdir(vid).mkdir(parents=True, exist_ok=True)
    res = []
    t3 = threading.Thread(target=lambda: res.append(tm3._run_process(vid, 2, 1)))
    t3.start(); time.sleep(0.3)
    ok("training: waits while another engine is loading", t3.is_alive() and not seen2)
    release.set(); th.join(3); t3.join(5)
    ok("training: runs after the other load finished", res and res[0][0] == 0 and seen2, res)


# ------------------------------------------------------------------ preload skips
def test_preload_skips():
    import preload as pl
    S = server
    saved = (S.GATE.ram_probe, S.ENGINES.gpu, S.ENGINES.resolve, S.TRAINER.busy, S.QUEUE.busy, S.ACTIVITY.live_active,
             S.ENGINES.worker, S.ENGINES.apply_device, S.mm.gpu_usage, S.get_active)
    S.ENGINES.gpu = lambda: {"present": True}
    S.ENGINES.resolve = lambda start_install=False: {"engine": "seedvc"}
    S.TRAINER.busy = lambda: False
    S.QUEUE.busy = lambda: False
    S.ACTIVITY.live_active = lambda: False
    S.ENGINES.apply_device = lambda: None
    S.mm.gpu_usage = lambda pids, **k: {"available": False}
    S.get_active = lambda: None
    started = []
    S.ENGINES.worker = SimpleNamespace(start=lambda: started.append(1) or {}, alive=lambda: False)
    try:
        S.GATE.ram_probe = lambda: 3 * GB
        try:
            S._preload_work(lambda m: None); err = None
        except pl.Skip as e:
            err = str(e)
        ok("preload: under about 4 GB of free RAM -> skipped (not waited), nothing loaded", err and "Free memory is low" in err and not started, err)
        S.GATE.ram_probe = lambda: 8 * GB
        hold_in, rel = threading.Event(), threading.Event()
        th = threading.Thread(target=lambda: (lambda cm: (cm.__enter__(), hold_in.set(), rel.wait(5), cm.__exit__(None, None, None)))(S.GATE.load("xtts")))
        th.start(); hold_in.wait(2)
        t0 = time.time()
        try:
            S._preload_work(lambda m: None); err = None
        except pl.Skip as e:
            err = str(e)
        ok("preload: another engine is loading -> skipped at once, not queued behind it", err and "Another model is loading" in err and time.time() - t0 < 0.5 and not started, err)
        rel.set(); th.join(3)
        res = S._preload_work(lambda m: None)
        ok("preload: with RAM and no other load it goes ahead", res["loaded"] == ["seedvc"] and started == [1], res)
        # a LoadBusy that appears mid-way (race) becomes a skip, not an error
        S.ENGINES.worker = SimpleNamespace(start=lambda: (_ for _ in ()).throw(lg.LoadBusy("Another model is loading right now.")), alive=lambda: False)
        p = pl.Preloader(S._preload_work)
        p.start(); p.wait(3)
        ok("preload: a load that loses a race for the gate is shown as skipped, not as an error", p.public()["state"] == "skipped", p.public())
    finally:
        (S.GATE.ram_probe, S.ENGINES.gpu, S.ENGINES.resolve, S.TRAINER.busy, S.QUEUE.busy, S.ACTIVITY.live_active,
         S.ENGINES.worker, S.ENGINES.apply_device, S.mm.gpu_usage, S.get_active) = saved


# ------------------------------------------------------------------ server wiring
def test_server_wiring():
    from fastapi.testclient import TestClient
    c = TestClient(server.app)
    ok("server: one shared gate is given to XTTS, FreeVC, Seed-VC and training",
       server.XTTS.gate is server.GATE and server.VC.gate is server.GATE and server.ENGINES.worker.gate is server.GATE and server.TRAINER.gate is server.GATE)
    ok("server: all three engines are registered with the gate", sorted(server.GATE._engines) == ["seedvc", "vc", "xtts"])
    st = c.get("/api/status").json()
    ok("server: /api/status reports the load queue", st["load"] == {"loading": None, "waiting": 0}, st.get("load"))
    m = c.get("/api/memory").json()
    ok("server: /api/memory reports the gate and the drive tip", "gate" in m and "drive" in m and m["drive"] == {"hdd": None, "tip": False}, m.get("gate"))

    # a refused XTTS generation -> 503 with the plain message, XTTS state stays idle (not an error)
    saved_ram = server.GATE.ram_probe
    server.GATE.ram_probe = lambda: 1 * GB
    try:
        import soundfile as sf
        import numpy as np
        vid = "a" * 12
        vd = server.VOICES / vid
        vd.mkdir(parents=True, exist_ok=True)
        sf.write(str(vd / "ref.wav"), np.zeros(24000, np.float32), 24000)
        (vd / "meta.json").write_text(json.dumps({"id": vid, "name": "T", "created": "2026"}))
        r = c.post("/api/generate", json={"text": "hello there", "voice_id": vid})
        ok("server: Generate with no free memory -> 503 and the plain explanation", r.status_code == 503 and "Not enough free memory" in r.text, r.text[:200])
        ok("server: a refused load leaves the model state idle, not 'error'", server.state["status"] == "idle" and server.state["error"] is None, server.state)
        try:
            server.ensure_vc(); err = None
        except lg.LoadRefused as e:
            err = str(e)
        ok("server: FreeVC refused -> state idle, not error", err and server.vc_state["status"] == "idle" and server.vc_state["error"] is None, server.vc_state)
    finally:
        server.GATE.ram_probe = saved_ram

    src = (ROOT / "server.py").read_text(encoding="utf-8")
    ok("server: Live start says so when Seed-VC cannot load for lack of memory (no silent fallback)", "except loadguard.LoadRefused as e:      # 1.4.8" in src)
    ok("server: converting a test clip with no memory -> 503", src.count("raise HTTPException(503, str(e))") >= 2)


# ------------------------------------------------------------------ HDD tip
def test_driveinfo():
    ok("drive: letter of a Windows path", driveinfo.drive_letter("D:\\Voice Modulator\\voice-clone-studio") == "D" or os.name != "nt")
    ok("drive: no letter on a path without one", driveinfo.drive_letter("/home/x") is None or os.name == "nt")
    ok("drive: HDD answer parsed", driveinfo.media_type("D", runner=lambda s: "HDD\r\n") == "HDD")
    ok("drive: SSD answer parsed", driveinfo.media_type("c", runner=lambda s: "SSD") == "SSD")
    ok("drive: junk or empty answers mean unknown", driveinfo.media_type("D", runner=lambda s: "Cannot find drive") is None and driveinfo.media_type("D", runner=lambda s: None) is None)
    ok("drive: a runner that raises means unknown (fails quietly)", driveinfo.media_type("D", runner=lambda s: 1 / 0) is None)
    ok("drive: bad letters are refused", driveinfo.media_type("1", runner=lambda s: "HDD") is None and driveinfo.media_type("DD", runner=lambda s: "HDD") is None)
    scripts = []
    driveinfo.media_type("D", runner=lambda s: scripts.append(s) or "HDD")
    ok("drive: the PowerShell asks for Get-Partition / Get-PhysicalDisk MediaType of that letter", "Get-Partition -DriveLetter 'D'" in scripts[0] and "Get-PhysicalDisk" in scripts[0] and "MediaType" in scripts[0], scripts[0])

    d = TMPROOT / "drv"
    asked = []
    di = driveinfo.DriveInfo(d, [Path("D:/Voice Modulator/app"), Path("D:/data"), Path("C:/x")], runner=lambda s: asked.append(s) or ("HDD" if "'D'" in s else "SSD"), windows=True)
    if os.name != "nt":   # Path("D:/..") has no drive on Linux: feed the letters directly
        di.letters = ["D", "C"]
    di.detect()
    ok("drive: each drive letter is asked once", len(asked) == 2, asked)
    pub = di.public()
    ok("drive: an HDD install shows the tip", pub == {"hdd": "D", "tip": True}, pub)
    ok("drive: the answer is remembered on disk", json.loads((d / "drive-info.json").read_text())["drives"] == {"D": "HDD", "C": "SSD"})
    di2 = driveinfo.DriveInfo(d, [], runner=lambda s: asked.append(s) or "HDD", windows=True)
    di2.letters = ["D", "C"]
    di2.detect()
    ok("drive: a restart does not ask PowerShell again", len(asked) == 2)
    ok("drive: Got it hides the tip for good", di2.dismiss() == {"hdd": "D", "tip": False} and driveinfo.DriveInfo(d, []).public()["tip"] is False)
    ok("drive: an SSD install never shows the tip", driveinfo.DriveInfo(TMPROOT / "drv2", [], runner=lambda s: "SSD", windows=True).public() == {"hdd": None, "tip": False})
    di3 = driveinfo.DriveInfo(TMPROOT / "drv3", [], runner=lambda s: asked.append("linux") or "HDD", windows=False)
    di3.letters = ["D"]
    di3.detect()
    ok("drive: off Windows nothing is run", "linux" not in asked and di3.public()["tip"] is False)
    (TMPROOT / "drv4").mkdir(exist_ok=True)
    (TMPROOT / "drv4" / "drive-info.json").write_text("{broken")
    ok("drive: a corrupt file is ignored", driveinfo.DriveInfo(TMPROOT / "drv4", []).public()["tip"] is False)

    from fastapi.testclient import TestClient
    c = TestClient(server.app)
    server.DRIVE.letters = ["D"]
    server.DRIVE._d = {"drives": {"D": "HDD"}, "tip_dismissed": False}
    m = c.get("/api/memory").json()
    ok("api: /api/memory carries the HDD tip", m["drive"] == {"hdd": "D", "tip": True}, m["drive"])
    r = c.post("/api/drive/dismiss")
    ok("api: dismissing the tip is saved", r.status_code == 200 and r.json()["tip"] is False and c.get("/api/memory").json()["drive"]["tip"] is False)
    server.DRIVE._d = {"drives": {}, "tip_dismissed": False}
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    ok("ui: Settings has the one-time SSD tip with a Got it button", 'id="hddTip"' in html and "SSD" in html and 'id="hddTipOk"' in html and "api/drive/dismiss" in js and "m.drive" in js)
    ok("ui: the header pill says when it is waiting for another model to load", "Waiting for another model to finish loading" in js)
    ok("ui: psutil is listed in requirements", "psutil" in (ROOT / "requirements.txt").read_text())


def main() -> int:
    tests = [test_one_at_a_time, test_make_room, test_nowait, test_priority, test_probes, test_modelproc_serialised,
             test_inproc_gated, test_worker_gated, test_training_gated, test_preload_skips, test_server_wiring, test_driveinfo]
    for t in tests:
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback; traceback.print_exc()
            ok(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
    passed = sum(1 for r in results if r[0])
    print(f"\n{passed}/{len(results)} loadguard/1.4.8 tests passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
