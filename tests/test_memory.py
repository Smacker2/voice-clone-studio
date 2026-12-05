"""Tests for 1.4.1: lazy model loading, idle unload (settings, reaper, guards), model processes, Seed-VC worker idle
stop, memory readouts and the /api/memory endpoints. Runs on Linux without a GPU (child processes are tiny fakes)."""
from __future__ import annotations

import json
import os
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
TMPROOT = Path(tempfile.mkdtemp(prefix="pv-mem-test-"))
os.environ["VCS_DATA"] = str(TMPROOT / "appdata")
os.environ["VCS_SKIP_UPDATE"] = "1"

import numpy as np  # noqa: E402
import memory_manager as mm  # noqa: E402
import model_host as mh  # noqa: E402
import seedvc_engine as se  # noqa: E402
import tts_worker  # noqa: E402
import updater  # noqa: E402

results: list[tuple[bool, str, str]] = []


def ok(name, cond, detail=""):
    results.append((bool(cond), name, str(detail)[:300]))
    print(("OK  " if cond else "FAIL"), name, "-", str(detail)[:300])
    return bool(cond)


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


FAKE_MODEL = textwrap.dedent('''
    import json, os, sys, time
    mode = os.environ.get("FAKE_MODE", "ok")
    role = sys.argv[sys.argv.index("--role") + 1]
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    print("lib noise on stdout", flush=True)
    if mode == "fatal":
        print(json.dumps({"event": "fatal", "error": "ImportError: no torch"}), file=proto, flush=True); sys.exit(2)
    print(json.dumps({"event": "ready", "device": "cpu", "torch": "fake"}), file=proto, flush=True)
    loaded = False
    for line in sys.stdin:
        req = json.loads(line)
        c = req["cmd"]
        if c == "shutdown":
            print(json.dumps({"id": req["id"], "ok": True}), file=proto, flush=True); break
        if c == "die":
            os._exit(3)
        if c == "slow":
            time.sleep(float(req.get("s", 1.0)))
        if c in ("load", "tts", "vc", "slow"):
            loaded = True
        if c == "unload":
            loaded = False
        if c == "bad":
            print(json.dumps({"id": req["id"], "ok": False, "error": "RuntimeError: boom"}), file=proto, flush=True); continue
        print(json.dumps({"id": req["id"], "ok": True, "role": role, "pid": os.getpid(), "loaded": loaded, "device": "cpu"}), file=proto, flush=True)
''')


def fake_proc(name, clock=None, **kw):
    d = TMPROOT / name
    d.mkdir(parents=True, exist_ok=True)
    script = d / "fake_model.py"
    script.write_text(FAKE_MODEL)
    return mh.ModelProc("xtts", script=script, log_path=d / "log.txt", clock=clock or time.time, start_timeout=15, **kw)


# ------------------------------------------------------------------ settings
def test_settings():
    p = TMPROOT / "ms" / "memory-settings.json"
    s = mm.MemorySettings(p)
    ok("settings: default is preload ON, unload after idle OFF (15 min when switched on)", s.get() == {"free_when_idle": False, "idle_minutes": 15, "preload_at_startup": True}, s.get())
    s.update({"idle_minutes": 10, "free_when_idle": False})
    s2 = mm.MemorySettings(p)
    ok("settings: saved and re-read by a new instance", s2.get() == {"free_when_idle": False, "idle_minutes": 10, "preload_at_startup": True}, s2.get())
    for bad in ({"idle_minutes": 7}, {"idle_minutes": True}, {"free_when_idle": "yes"}):
        try:
            s.update(bad); raised = False
        except ValueError:
            raised = True
        ok(f"settings: rejects {bad}", raised)
    p.write_text("{not json")
    ok("settings: corrupt file falls back to defaults", mm.MemorySettings(p).get() == mm.DEFAULTS)
    p.write_text(json.dumps({"free_when_idle": 1, "idle_minutes": 999}))
    ok("settings: hand-edited junk is sanitised", mm.MemorySettings(p).get() == mm.DEFAULTS)
    ok("settings: public lists the idle choices", mm.MemorySettings(p).public()["idle_choices"] == [1, 2, 5, 10, 15, 30, 60])


# ------------------------------------------------------------------ reaper (fake clock)
def mk_resource(name, st):
    freed = []

    def unload():
        if not st["loaded"]:
            return False
        st["loaded"] = False
        freed.append(name)
        return True
    r = mm.Resource(name, name, loaded=lambda: st["loaded"], idle_s=lambda: st["idle"], busy_reason=lambda: st.get("busy"), unload=unload)
    return r, freed


def test_reaper():
    cfg = mm.MemorySettings(TMPROOT / "rs" / "s.json")
    cfg.update({"free_when_idle": True, "idle_minutes": 5})     # 1.4.8: off by default, so switch it on here
    a = {"loaded": True, "idle": 0.0}
    b = {"loaded": True, "idle": 0.0}
    c = {"loaded": False, "idle": 999.0}
    ra, fa = mk_resource("a", a); rb, fb = mk_resource("b", b); rc, fc = mk_resource("c", c)
    after = []
    rp = mm.IdleReaper(cfg, [ra, rb, rc], after_free=lambda: after.append(1))
    ok("reaper: nothing freed while recently used", rp.tick() == [] and a["loaded"])
    a["idle"] = 299.0
    ok("reaper: not freed just under the timeout (5 min)", rp.tick() == [] and a["loaded"])
    a["idle"], b["idle"] = 300.0, 100.0
    ok("reaper: frees only the resource idle past the timeout", rp.tick() == ["a"] and not a["loaded"] and b["loaded"], fa)
    ok("reaper: gc/trim hook runs after a free", after == [1])
    ok("reaper: an unloaded resource is not freed again", rp.tick() == [] and fa == ["a"])
    b["idle"], b["busy"] = 9999.0, "Live is running"
    ok("reaper: never frees a busy resource, however idle", rp.tick() == [] and b["loaded"])
    b["busy"] = None
    cfg.update({"idle_minutes": 1}); b["idle"] = 61.0
    ok("reaper: honours the chosen idle time (1 min)", rp.tick() == ["b"])
    cfg.update({"free_when_idle": False}); a["loaded"] = b["loaded"] = True; a["idle"] = b["idle"] = 9999.0
    ok("reaper: setting off -> never frees", rp.tick() == [] and a["loaded"] and b["loaded"])
    ok("reaper: events are recorded", [e["resource"] for e in rp.events] == ["a", "b"], rp.events)
    # raising callbacks never stop the loop
    bad = mm.Resource("bad", "bad", loaded=lambda: 1 / 0, idle_s=lambda: 0, busy_reason=lambda: None, unload=lambda: True)
    cfg.update({"free_when_idle": True}); a["loaded"] = True
    rp2 = mm.IdleReaper(cfg, [bad, ra])
    ok("reaper: a failing resource does not block the others", rp2.tick() == ["a"])

    # free now: skips busy ones and says why
    a["loaded"] = b["loaded"] = True; a["busy"] = None; b["busy"] = "a voice is training"
    res = rp.free_now()
    ok("free_now: frees what is idle, skips busy with the reason", res["freed"] == ["a"] and res["skipped"] == {"b": "a voice is training"} and res["not_loaded"] == ["c"], res)
    ok("free_now: busy resource still loaded", b["loaded"])

    # background thread
    st = {"loaded": True, "idle": 9999.0}
    r, fr = mk_resource("t", st)
    rp3 = mm.IdleReaper(cfg, [r], interval=0.05)
    rp3.start(); time.sleep(0.4); rp3.stop()
    ok("reaper: background thread frees idle resources", fr == ["t"])


def test_activity():
    a = mm.Activity()
    ok("activity: starts with no Live session", not a.live_active())
    a.live_enter(); a.live_enter(); a.live_exit()
    ok("activity: counts overlapping sessions", a.live_active() and a.live_sessions == 1)
    a.live_exit(); a.live_exit()
    ok("activity: never goes negative", not a.live_active() and a.live_sessions == 0)


# ------------------------------------------------------------------ model process
def test_model_proc():
    clk = Clock()
    mp = fake_proc("mp1", clk)
    stopped = []
    mp.on_stop = stopped.append
    ok("proc: nothing is started until first use (lazy)", mp.proc is None and not mp.loaded and mp.pid is None)
    r = mp.request("load")
    pid = r["pid"]
    ok("proc: first request starts the child and loads", mp.loaded and r["ok"] and mp.state == "ready" and mp.starts == 1, r)
    ok("proc: stdout noise from libraries does not break the protocol", mp.public()["device"] == "cpu")
    r2 = mp.request("tts", text="x", speaker_wav="a", language="en", out="o")
    ok("proc: stays warm (same process)", r2["pid"] == pid and mp.starts == 1)
    clk.t += 100
    ok("proc: idle_for follows the clock", 99 < mp.idle_for() < 101, mp.idle_for())
    ok("proc: stop_if_idle respects the minimum idle time", mp.stop_if_idle(300) is False and mp.loaded)
    clk.t += 300
    child = mp.proc
    ok("proc: stop_if_idle ends the child once idle long enough", mp.stop_if_idle(300) is True and not mp.loaded and child.poll() is not None)
    ok("proc: on_stop callback fired", stopped == ["xtts"], stopped)
    ok("proc: state back to stopped, no pid", mp.public()["state"] == "stopped" and mp.public()["pid"] is None)
    r3 = mp.request("tts", text="x", speaker_wav="a", language="en", out="o")
    ok("proc: next use starts a fresh child automatically", r3["ok"] and r3["pid"] != pid and mp.starts == 2)
    try:
        mp.request("bad"); raised = None
    except mh.ModelError as e:
        raised = str(e)
    ok("proc: model error -> ModelError with the reason, child kept", raised and "boom" in raised and mp.loaded, raised)
    child = mp.proc
    try:
        mp.request("die"); raised = None
    except mh.ModelError as e:
        raised = str(e)
    ok("proc: crash -> ModelError, state error", raised and "stopped unexpectedly" in raised and mp.state == "error" and not mp.loaded, raised)
    r4 = mp.request("load")
    ok("proc: restarts after a crash", r4["ok"] and mp.loaded and mp.error is None)
    ok("proc: stop() frees unconditionally", mp.stop() is True and not mp.loaded and mp.stop() is False)
    ok("proc: log file holds the child's start marker", "xtts start" in (TMPROOT / "mp1" / "log.txt").read_text())

    # busy protection: a long request must never be killed by the idle logic
    mp2 = fake_proc("mp2")
    mp2.request("load")
    th = threading.Thread(target=lambda: mp2.request("slow", s=1.2))
    th.start(); time.sleep(0.3)
    ok("proc: busy while a request runs", mp2.busy == 1)
    ok("proc: stop_if_idle never frees a busy process", mp2.stop_if_idle(0) is False and mp2.loaded)
    th.join()
    ok("proc: free again after the request ends", mp2.busy == 0 and mp2.stop_if_idle(0) is True)

    # queued request counts as busy too (cannot be freed between queueing and running)
    mp3 = fake_proc("mp3")
    mp3.request("load")
    t1 = threading.Thread(target=lambda: mp3.request("slow", s=0.8)); t1.start(); time.sleep(0.2)
    t2 = threading.Thread(target=lambda: mp3.request("tts", text="q", speaker_wav="a", language="en", out="o")); t2.start(); time.sleep(0.2)
    ok("proc: queued request is counted as busy", mp3.busy == 2)
    t1.join(); t2.join()
    mp3.stop()

    # fatal start
    os.environ["FAKE_MODE"] = "fatal"
    mp4 = fake_proc("mp4")
    try:
        mp4.request("load"); raised = None
    except mh.ModelError as e:
        raised = str(e)
    os.environ["FAKE_MODE"] = "ok"
    ok("proc: failure to start is reported in plain text", raised and "no torch" in raised and mp4.state == "error", raised)

    # python for children: never pythonw
    ok("proc: console_python never returns pythonw", not mh.console_python().lower().endswith("pythonw.exe"))

    # in-process mode (packaged exe)
    class FakeBackend:
        def __init__(self): self.loaded = False; self.unloads = 0
        def handle(self, req):
            if req["cmd"] in ("load", "tts"): self.loaded = True
            return {"ok": True, "device": "cpu"}
        def unload(self): self.loaded = False; self.unloads += 1
    fb = FakeBackend()
    ip = mh.ModelProc("xtts", inproc=True, backend=fb)
    ok("inproc: not loaded until used", not ip.loaded)
    ip.request("load")
    ok("inproc: loaded after use", ip.loaded and ip.pid == os.getpid())
    ok("inproc: stop_if_idle unloads the model in place", ip.stop_if_idle(0) is True and fb.unloads == 1 and not ip.loaded)


# ------------------------------------------------------------------ tts_worker backend (no torch needed)
def test_backend():
    b = tts_worker.Backend("vc")
    ok("backend: starts empty", not b.loaded)
    ok("backend: wrong-role command is refused", b.handle({"cmd": "tts"})["ok"] is False)
    ok("backend: unload when empty is harmless", b.handle({"cmd": "unload"}) == {"ok": True, "was_loaded": False})
    ok("backend: stats work without torch", b.handle({"cmd": "stats"})["loaded"] is False)
    try:
        tts_worker.Backend("nope"); raised = False
    except ValueError:
        raised = True
    ok("backend: unknown role rejected", raised)
    ok("backend: module imports no heavy libraries at load time", all(m not in tts_worker.__dict__ for m in ("torch", "TTS", "numpy")))


# ------------------------------------------------------------------ Seed-VC worker idle stop
def test_seedvc_worker_idle():
    import test_engine as te
    p = te.fake_worker_paths("w-idle")
    os.environ["FAKE_MODE"] = "ok"
    w = se.Worker(p, start_timeout=10)
    ok("seedvc worker: no process before first use", not w.alive() and not w.busy)
    ok("seedvc worker: stop_if_idle on a stopped worker is a no-op", w.stop_if_idle(0) is False)
    w.start()
    w.convert("in.wav", "ref.wav", str(TMPROOT / "o1.wav"), se.LIVE_PARAMS, timeout=10)
    ok("seedvc worker: last_used refreshed by a conversion", w.idle_for() < 2)
    w.last_used -= 400
    ok("seedvc worker: idle_for grows", w.idle_for() >= 399)
    ok("seedvc worker: not stopped before the minimum idle time", w.stop_if_idle(500) is False and w.alive())
    proc = w.proc
    ok("seedvc worker: stopped after the idle time (RAM/VRAM released)", w.stop_if_idle(300) is True and not w.alive() and w.status == "stopped" and proc.poll() is not None)
    r = w.convert("in.wav", "ref.wav", str(TMPROOT / "o2.wav"), se.LIVE_PARAMS, timeout=10)
    ok("seedvc worker: next conversion warm-restarts it automatically", r["ok"] and w.alive() and w.status == "ready")
    # never while converting: hold the lock like a conversion in flight
    w._enter()
    ok("seedvc worker: never stopped while a request is in flight", w.stop_if_idle(0) is False and w.alive() and w.busy)
    w._leave()
    w._lock.acquire()
    try:
        ok("seedvc worker: never stopped while starting/converting (lock held)", w.stop_if_idle(0) is False and w.alive())
    finally:
        w._lock.release()
    w.stop()


# ------------------------------------------------------------------ measuring
def test_measuring():
    me = mm.process_memory(os.getpid())
    ok("measure: own RSS is readable", me["mb"] and me["mb"] > 5, me)
    ok("measure: own RSS without children", mm.process_memory(os.getpid(), children=False)["mb"] > 5)

    def runner(out_gpu, out_apps):
        def run(cmd):
            if "--query-gpu=name,memory.used,memory.total" in cmd:
                return SimpleNamespace(returncode=0, stdout=out_gpu, stderr="")
            return SimpleNamespace(returncode=0, stdout=out_apps, stderr="")
        return run
    g = mm.gpu_usage([100, 101], runner=runner("NVIDIA GeForce RTX 2070 SUPER, 1500, 8192\n", "100, 700\n101, 300\n999, 50\n"))
    ok("gpu: totals and this app's share (summed over its processes)", g["available"] and g["used_mb"] == 1500 and g["total_mb"] == 8192 and g["app_mb"] == 1000 and g["per_process"], g)
    g = mm.gpu_usage([100], runner=runner("RTX, 900, 8192\n", "100, [N/A]\n"))
    ok("gpu: Windows driver without per-process figures -> totals only", g["available"] and g["app_mb"] is None and not g["per_process"], g)
    g = mm.gpu_usage([100], runner=runner("", ""))
    ok("gpu: nvidia-smi giving nothing -> unavailable, no error", g["available"] is False)


# ------------------------------------------------------------------ server
def test_server():
    import soundfile as sf
    from fastapi.testclient import TestClient
    import server
    c = TestClient(server.app)
    ok("server: lazy by default - no model process at startup", not server.XTTS.loaded and not server.VC.loaded and server.state["status"] == "idle", server.state)
    st = c.get("/api/status").json()
    ok("server: /api/status says idle (loads on first use), not loading", st["status"] == "idle" and "Loads the first time" in st["message"], st["status"])
    m = c.get("/api/memory").json()
    ok("server: /api/memory shape", {"settings", "app_mb", "total_mb", "parts", "gpu"} <= set(m) and [p["name"] for p in m["parts"]] == ["xtts", "vc", "seedvc"], list(m))
    ok("server: nothing loaded at idle", not any(p["loaded"] for p in m["parts"]) and m["app_mb"] > 5)
    ok("server: default settings reported", m["settings"]["free_when_idle"] is False and m["settings"]["idle_minutes"] == 15 and m["settings"]["preload_at_startup"] is True)
    r = c.post("/api/memory/settings", json={"idle_minutes": 10, "free_when_idle": False})
    ok("server: settings saved", r.status_code == 200 and r.json()["settings"]["idle_minutes"] == 10 and r.json()["settings"]["free_when_idle"] is False)
    r = c.post("/api/memory/settings", json={"idle_minutes": 7})
    ok("server: invalid idle time -> 400", r.status_code == 400)
    c.post("/api/memory/settings", json={"idle_minutes": 5, "free_when_idle": True})

    # fake the XTTS child: generation must load first, then run; freeing must flip the status back to idle
    calls = []

    fx = server.XTTS

    def fake_request(cmd, timeout=0, **kw):
        calls.append(cmd)
        fx._backend = SimpleNamespace(loaded=True, unload=lambda: None, handle=lambda r: {"ok": True})
        if cmd == "tts":
            sf.write(kw["out"], np.zeros(2205, np.float32), 22050)
        return {"ok": True, "device": "cpu"}
    real_request = fx.request
    fx.request = fake_request
    fx.inproc = True
    vd = server.VOICES / "0123456789ab"
    vd.mkdir(parents=True, exist_ok=True)
    t = np.arange(22050 * 8) / 22050
    sf.write(str(vd / "ref.wav"), (0.3 * np.sin(2 * np.pi * 160 * t)).astype(np.float32), 22050, subtype="PCM_16")
    (vd / "meta.json").write_text(json.dumps({"id": "0123456789ab", "name": "Test voice", "created": "x"}))
    r = c.post("/api/generate", json={"text": "hello", "language": "en", "voice_id": "0123456789ab"})
    ok("server: first generate loads the model then speaks", r.status_code == 200 and calls == ["load", "tts"], (r.status_code, r.text[:200], calls))
    ok("server: status ready while loaded", c.get("/api/status").json()["status"] == "ready" and server.state["device"] == "cpu")
    r = c.post("/api/generate", json={"text": "again", "language": "en", "voice_id": "0123456789ab"})
    ok("server: warm generate does not reload", r.status_code == 200 and calls == ["load", "tts", "tts"], calls)
    res = c.post("/api/memory/free").json()
    ok("server: free now frees the text-to-speech model", "xtts" in res["freed"] or "xtts" in res["not_loaded"], res)
    fx._backend = SimpleNamespace(loaded=False, unload=lambda: None, handle=lambda r: {"ok": True})
    ok("server: status goes back to idle once the model is gone", c.get("/api/status").json()["status"] == "idle")
    server.state["status"] = "ready"
    r = c.post("/api/generate", json={"text": "after free", "language": "en", "voice_id": "0123456789ab"})
    ok("server: generate after the unload reloads automatically", r.status_code == 200 and calls[-2:] == ["load", "tts"], calls)
    fx.request = real_request

    # error from the model -> readable 500 (and the model can be retried)
    def boom(cmd, timeout=0, **kw):
        if cmd == "load":
            raise server.model_host.ModelError("CUDA error: out of memory")
        return {"ok": True}
    fx.request = boom
    fx._backend = SimpleNamespace(loaded=False, unload=lambda: None, handle=lambda r: {"ok": True})
    server.state.update(status="idle")
    r = c.post("/api/generate", json={"text": "hello", "language": "en", "voice_id": "0123456789ab"})
    ok("server: load failure -> 500 with the reason", r.status_code == 500 and "out of memory" in r.json()["detail"], r.text[:200])
    ok("server: status shows the error", c.get("/api/status").json()["status"] == "error")
    fx.request = fake_request
    r = c.post("/api/generate", json={"text": "retry", "language": "en", "voice_id": "0123456789ab"})
    ok("server: a later generate retries the load and works", r.status_code == 200 and server.state["status"] == "ready", r.text[:200])
    fx.request = real_request

    # guards: Live and training must keep the Seed-VC worker and FreeVC
    class W:
        def __init__(self): self.stopped = 0; self.status = "ready"; self.proc = SimpleNamespace(pid=os.getpid()); self.busy = False
        def alive(self): return True
        def idle_for(self): return 9999.0
        def stop_if_idle(self, m=0.0): self.stopped += 1; return True
        def public(self): return {"status": self.status}
        def stop(self): pass
    w = W()
    old_worker = server.ENGINES.worker
    server.ENGINES.worker = w
    server.ACTIVITY.live_enter()
    ok("server: reaper keeps Seed-VC while a Live session is open", server.REAPER.tick() == [] and w.stopped == 0)
    res = c.post("/api/memory/free").json()
    ok("server: free now skips Seed-VC during Live and says why", res["skipped"].get("seedvc") == "Live is running" and w.stopped == 0, res)
    server.ACTIVITY.live_exit()
    server.TRAINER.active = "0123456789ab"
    ok("server: reaper keeps Seed-VC while a voice is training", server.REAPER.tick() == [] and w.stopped == 0)
    server.TRAINER.active = None
    ok("server: reaper frees an idle Seed-VC worker otherwise", server.REAPER.tick() == ["seedvc"] and w.stopped == 1)
    w.busy = True
    ok("server: ...but not while it is converting", server.REAPER.tick() == [] and w.stopped == 1)
    server.ENGINES.worker = old_worker

    # live websocket counts as activity while it is open
    ok("server: no Live session counted at rest", server.ACTIVITY.live_sessions == 0)
    server.ENGINES.set_preference("freevc")
    real_ensure = server.ensure_vc
    server.ensure_vc = lambda: None
    seen = {}
    try:
        with c.websocket_connect("/ws/live") as ws:
            ws.send_text(json.dumps({"type": "start", "voice_id": "0123456789ab"}))
            for _ in range(10):
                m = ws.receive_json()
                if m.get("type") == "ready":
                    break
            seen["ready"] = m.get("type") == "ready"
            seen["during"] = server.ACTIVITY.live_sessions
            seen["keeps_vc"] = server.RESOURCES[1].busy_reason()
        time.sleep(0.3)
        seen["after"] = server.ACTIVITY.live_sessions
    finally:
        server.ensure_vc = real_ensure
        server.ENGINES.set_preference("auto")
    ok("server: an open Live session counts as activity, released on disconnect", seen.get("ready") and seen["during"] == 1 and seen["after"] == 0, seen)


def test_release():
    rels = [rel for _, rel in updater.iter_shippable(ROOT)]
    for f in ("tts_worker.py", "model_host.py", "memory_manager.py"):
        ok(f"release: {f} ships via the updater", f in rels)
    ok("release: no module named trainer.py (shadows the coqui Trainer package)", "trainer.py" not in rels)
    for f in ("run.bat", "create-shortcut.bat", "build.bat"):
        ok(f"release: {f} still ASCII-only", all(x < 128 for x in (ROOT / f).read_bytes()))
    src = (ROOT / "server.py").read_text()
    ok("release: server.py has no top-level torch/TTS import", not any(l.startswith(("import torch", "from TTS", "import TTS", "import librosa")) for l in src.splitlines()))
    spec = (ROOT / "app.spec").read_text()
    ok("release: PyInstaller spec lists the new modules", all(m in spec for m in ("tts_worker", "model_host", "memory_manager")))
    ok("release: version is 1.4.1 or newer", updater.parse_version((ROOT / "version.txt").read_text().strip()) >= (1, 4, 1))


def main():
    tests = [test_settings, test_reaper, test_activity, test_model_proc, test_backend, test_seedvc_worker_idle,
             test_measuring, test_server, test_release]
    for t in tests:
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            ok(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
    passed = sum(1 for r in results if r[0])
    print(f"\n{passed}/{len(results)} memory tests passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
