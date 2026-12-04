"""Tests for the Seed-VC engine: GPU detection, torch choice, engine selection/fallback,
installer state machine, worker protocol, reference prep, and the server endpoints.
Everything external (nvidia-smi, pip, downloads, the GPU) is mocked; runs on Linux without a GPU."""
from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TMPROOT = Path(tempfile.mkdtemp(prefix="pv-engine-test-"))
os.environ["VCS_DATA"] = str(TMPROOT / "appdata")
os.environ["VCS_SKIP_UPDATE"] = "1"

import numpy as np  # noqa: E402
import seedvc_engine as se  # noqa: E402
import refprep  # noqa: E402
import updater  # noqa: E402

results: list[tuple[bool, str, str]] = []


def ok(name, cond, detail=""):
    results.append((bool(cond), name, str(detail)[:300]))
    print(("OK  " if cond else "FAIL"), name, "-", str(detail)[:300])
    return bool(cond)


def R(rc=0, out="", err=""):
    return SimpleNamespace(returncode=rc, stdout=out, stderr=err)


GPU_3060 = {"present": True, "gpus": [{"name": "NVIDIA GeForce RTX 3060", "driver": "560.94", "memory_mb": 12288, "compute_cap": 8.6}], "error": None}
GPU_5080 = {"present": True, "gpus": [{"name": "NVIDIA GeForce RTX 5080", "driver": "576.02", "memory_mb": 16303, "compute_cap": 12.0}], "error": None}
NO_GPU = {"present": False, "gpus": [], "error": "nvidia-smi not found"}


# ------------------------------------------------------------------ detection / torch choice
def test_detect():
    g = se.detect_nvidia(lambda cmd: R(0, "NVIDIA GeForce RTX 3060, 560.94, 12288, 8.6\n"))
    ok("detect: parses name/driver/vram/cc", g["present"] and g["gpus"][0]["compute_cap"] == 8.6 and g["gpus"][0]["memory_mb"] == 12288, g)
    calls = []

    def old_driver(cmd):
        calls.append(cmd)
        return R(2, "", "Field compute_cap is not a valid field") if "compute_cap" in cmd[1] else R(0, "GeForce GTX 1080, 456.71, 8192\n")
    g = se.detect_nvidia(old_driver)
    ok("detect: retries without compute_cap on old drivers", g["present"] and len(calls) == 2 and g["gpus"][0]["compute_cap"] is None, g)
    g = se.detect_nvidia(lambda cmd: R(9, "", "NVIDIA-SMI has failed because it couldn't communicate with the driver"))
    ok("detect: failing nvidia-smi = no GPU with reason", not g["present"] and "communicate" in g["error"], g)

    def boom(cmd):
        raise FileNotFoundError("nvidia-smi")
    g = se.detect_nvidia(boom)
    ok("detect: exception never escapes", not g["present"] and g["error"], g)
    ok("detect: empty output = no GPU", not se.detect_nvidia(lambda c: R(0, ""))["present"])


def test_choose_torch():
    c = se.choose_torch(GPU_3060)
    ok("torch: RTX 3060 -> cu126", c["ok"] and c["variant"] == "cu126" and c["index_url"] == "https://download.pytorch.org/whl/cu126", c)
    c = se.choose_torch(GPU_5080)
    ok("torch: RTX 5080 (cc 12.0) -> cu128", c["ok"] and c["variant"] == "cu128", c)
    g = {"present": True, "gpus": [{"name": "NVIDIA GeForce RTX 5070", "driver": "576.02", "memory_mb": 12000, "compute_cap": None}]}
    ok("torch: RTX 50xx by name when cc unknown -> cu128", se.choose_torch(g)["variant"] == "cu128")
    g = {"present": True, "gpus": [{"name": "NVIDIA GeForce RTX 3060", "driver": "511.65", "memory_mb": 12288, "compute_cap": 8.6}]}
    c = se.choose_torch(g)
    ok("torch: old driver refused with update advice", not c["ok"] and "driver" in c["reason"].lower() and "527.41" in c["reason"], c)
    g = {"present": True, "gpus": [{"name": "NVIDIA GeForce RTX 5080", "driver": "566.36", "memory_mb": 16000, "compute_cap": 12.0}]}
    ok("torch: Blackwell needs driver 570+", not se.choose_torch(g)["ok"])
    g = {"present": True, "gpus": [{"name": "Quadro K2000", "driver": "560.00", "memory_mb": 2048, "compute_cap": 3.0}]}
    ok("torch: compute capability < 5 refused", not se.choose_torch(g)["ok"])
    ok("torch: no GPU refused", not se.choose_torch(NO_GPU)["ok"])
    g = {"present": True, "gpus": [{"name": "GTX 1050", "driver": "560.94", "memory_mb": 2048, "compute_cap": 6.1}]}
    ok("torch: low VRAM flagged", se.choose_torch(g).get("low_vram") is True)


# ------------------------------------------------------------------ engine decision
def test_resolve():
    r = se.resolve_engine
    ok("resolve: freevc preference always freevc", r("freevc", True, True, "ready")["engine"] == "freevc")
    x = r("auto", False, False, "idle")
    ok("resolve: auto without GPU -> freevc, no install, no nag", x["engine"] == "freevc" and not x["want_install"] and x["notice"] is None, x)
    x = r("seedvc", False, False, "idle")
    ok("resolve: seedvc without GPU -> freevc with plain notice", x["engine"] == "freevc" and "NVIDIA" in (x["notice"] or ""), x)
    x = r("auto", True, False, "idle")
    ok("resolve: auto + GPU + not installed -> freevc now, install wanted", x["engine"] == "freevc" and x["want_install"], x)
    x = r("auto", True, False, "running")
    ok("resolve: installing -> freevc, no second install", x["engine"] == "freevc" and not x["want_install"] and "installing" in x["notice"], x)
    x = r("auto", True, False, "error")
    ok("resolve: install failed -> freevc + retry hint", x["engine"] == "freevc" and not x["want_install"] and "retry" in x["notice"].lower(), x)
    x = r("auto", True, False, "unsupported")
    ok("resolve: unsupported -> freevc, never auto-retry", x["engine"] == "freevc" and not x["want_install"], x)
    ok("resolve: auto + GPU + installed -> seedvc", r("auto", True, True, "ready")["engine"] == "seedvc")
    ok("resolve: seedvc + GPU + installed -> seedvc", r("seedvc", True, True, "ready")["engine"] == "seedvc")
    x = r("auto", True, True, "ready", runtime_failed=True)
    ok("resolve: runtime failure -> freevc with notice", x["engine"] == "freevc" and x["notice"], x)


def test_preferences():
    d = TMPROOT / "pref"
    p = se.Paths(d, ROOT)
    ok("pref: default auto", se.read_preference(p) == "auto")
    se.write_preference(p, "seedvc")
    ok("pref: round trip", se.read_preference(p) == "seedvc")
    try:
        se.write_preference(p, "rvc")
        ok("pref: invalid rejected", False)
    except ValueError:
        ok("pref: invalid rejected", True)
    p.settings.write_text("{broken", encoding="utf-8")
    ok("pref: corrupt file -> auto", se.read_preference(p) == "auto")
    p.settings.write_text(json.dumps({"engine": "zzz"}), encoding="utf-8")
    ok("pref: unknown value -> auto", se.read_preference(p) == "auto")


# ------------------------------------------------------------------ downloads / source
def test_hosts_and_source():
    for url in ["https://codeload.github.com/Plachtaa/seed-vc/zip/x", "https://huggingface.co/x", "https://download.pytorch.org/whl/cu126",
                "https://pypi.org/simple", "https://files.pythonhosted.org/x"]:
        try:
            se.assert_allowed(url); good = True
        except RuntimeError:
            good = False
        ok(f"hosts: allowed {url.split('/')[2]}", good)
    for url in ["http://codeload.github.com/x", "https://evil.example.com/x", "https://github.com.evil.io/x", "ftp://pypi.org/x"]:
        try:
            se.assert_allowed(url); refused = False
        except RuntimeError:
            refused = True
        ok(f"hosts: refused {url}", refused)
    ok("pins: seed-vc zip URL is pinned to a full commit on codeload", se.SEEDVC_ZIP_URL.endswith(se.SEEDVC_COMMIT) and len(se.SEEDVC_COMMIT) == 40)
    ok("pins: every HF file has a 40-char revision", all(len(f["revision"]) == 40 for f in se.HF_FILES))
    ok("pins: big HF files carry sha256", all(f["sha256"] for f in se.HF_FILES if f["size"] > 1_000_000))
    ok("pins: torch indexes are official", all(u.startswith("https://download.pytorch.org/whl/") for u in se.TORCH_INDEX.values()))

    blob = make_zip({"modules/commons.py": "x=1\n", "configs/a.yml": "a: 1\n", "README.md": "hi"})
    dest = TMPROOT / "src1" / "seed-vc"
    d = se.extract_source(blob, dest)
    ok("source: extracts without the top folder", (dest / "modules" / "commons.py").exists() and not (dest / "seed-vc-abc").exists())
    ok("source: digest reproducible", d == se.tree_digest(dest))
    try:
        se.extract_source(blob, TMPROOT / "src2" / "seed-vc", "0" * 64); bad = False
    except RuntimeError:
        bad = True
    ok("source: digest mismatch refused and nothing installed", bad and not (TMPROOT / "src2" / "seed-vc").exists())
    evil = io.BytesIO()
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("seed-vc-abc/modules/x.py", "x")
        z.writestr("seed-vc-abc/../../escape.py", "x")
    try:
        se.extract_source(evil.getvalue(), TMPROOT / "src3" / "seed-vc"); refused = False
    except RuntimeError:
        refused = True
    ok("source: path traversal in zip refused", refused and not (TMPROOT / "escape.py").exists())


def make_zip(files: dict) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for rel, text in files.items():
            z.writestr("seed-vc-abc/" + rel, text)
    return b.getvalue()


# ------------------------------------------------------------------ installer state machine
class FakeEnv:
    """Mocks every external command the installer runs."""

    def __init__(self, paths: se.Paths, fail_at: str | None = None, cuda: bool = True, models_fatal=False):
        self.p, self.fail_at, self.cuda, self.models_fatal = paths, fail_at, cuda, models_fatal
        self.cmds: list[list[str]] = []
        self.steps_seen: list[str] = []

    def run(self, cmd, on_line=None, timeout=0):
        self.cmds.append(cmd)
        s = " ".join(cmd)
        if "-m venv" in s:
            if self.fail_at == "venv":
                return 1
            self.p.venv_python.parent.mkdir(parents=True, exist_ok=True)
            self.p.venv_python.write_text("#fake")
            return 0
        if "torch==" in s:
            if on_line:
                on_line("Downloading https://download.pytorch.org/whl/cu126/torch-2.7.1%2Bcu126-cp312-cp312-win_amd64.whl (2.5 GB)")
            return 1 if self.fail_at == "torch" else 0
        if "-r" in cmd:
            return 1 if self.fail_at == "deps" else 0
        if "--download-only" in cmd:
            if on_line:
                on_line(json.dumps({"event": "progress", "done": 0, "total": 8, "file": "model.safetensors", "repo": "openai/whisper-small", "size_mb": 967}))
                if self.models_fatal:
                    on_line(json.dumps({"event": "fatal", "error": "Checksum mismatch for x"}))
            return 2 if self.models_fatal else 0
        if "torch.cuda.is_available" in s:
            if on_line:
                on_line(f"CUDA {self.cuda} 2.7.1+cu126")
            return 0
        if "--upgrade" in cmd:
            return 0
        return 0

    def fetch(self, url, progress=None):
        se.assert_allowed(url)
        if progress:
            progress(10, 100)
        return make_zip({"modules/commons.py": "x=1\n", "inference.py": "print(1)\n"})


def new_installer(name, fail_at=None, gpu=GPU_3060, cuda=True, python=(["python3"], "Python 3.12"), models_fatal=False, free=100.0):
    d = TMPROOT / name
    p = se.Paths(d, ROOT)
    env = FakeEnv(p, fail_at, cuda, models_fatal)
    inst = se.Installer(p, run_cmd=env.run, fetch=env.fetch, detect=lambda: gpu, find_python=lambda: python,
                        free_gb=lambda path: free)
    return inst, env, p


def run_install(inst, timeout=10):
    seen = []
    assert inst.start()
    t0 = time.time()
    while inst.state["status"] == "running" and time.time() - t0 < timeout:
        if inst.state.get("step") and (not seen or seen[-1] != inst.state["step"]):
            seen.append(inst.state["step"])
        time.sleep(0.001)
    inst.join(5)
    return seen


def test_installer():
    # make the fake zip's digest the expected one for these runs
    tmp = TMPROOT / "digest-probe"
    real_digest = se.SEEDVC_TREE_DIGEST
    se.SEEDVC_TREE_DIGEST = se.extract_source(make_zip({"modules/commons.py": "x=1\n", "inference.py": "print(1)\n"}), tmp)
    try:
        inst, env, p = new_installer("inst-ok")
        ok("installer: starts idle when nothing installed", inst.state["status"] == "idle" and not inst.is_installed())
        run_install(inst)
        st = inst.public()
        ok("installer: success -> ready + marker", st["status"] == "ready" and st["installed"] and p.marker.exists(), st.get("error"))
        m = json.loads(p.marker.read_text())
        ok("installer: marker pins commit/torch/variant", m["commit"] == se.SEEDVC_COMMIT and m["torch"] == se.TORCH_VERSION and m["variant"] == "cu126", m)
        torch_cmd = next(c for c in env.cmds if any(a.startswith("torch==") for a in c))
        ok("installer: CUDA torch from the official index, pinned", "--index-url" in torch_cmd and torch_cmd[torch_cmd.index("--index-url") + 1] == se.TORCH_INDEX["cu126"]
           and f"torch=={se.TORCH_VERSION}" in torch_cmd, torch_cmd)
        ok("installer: pip runs in the separate venv, not the app venv", torch_cmd[0] == str(p.venv_python), torch_cmd[0])
        ok("installer: torch wheel not kept in pip cache", "--no-cache-dir" in torch_cmd)
        deps_cmd = next(c for c in env.cmds if "-r" in c)
        ok("installer: deps from PyPI, binary wheels only", PYPI_OK(deps_cmd) and "--only-binary" in deps_cmd, deps_cmd)
        ok("installer: models fetched by the worker in download-only mode", any("--download-only" in c for c in env.cmds))
        ok("installer: source extracted", (p.src / "modules" / "commons.py").exists())
        ok("installer: log written", p.install_log.exists() and "Install complete" in p.install_log.read_text())
        gate = threading.Event()
        inst_b, env_b, _ = new_installer("inst-busy")
        orig_run = env_b.run

        def slow_run(cmd, on_line=None, timeout=0):
            gate.wait(5)
            return orig_run(cmd, on_line, timeout)
        inst_b.run_cmd = slow_run
        first = inst_b.start()
        second = inst_b.start()
        gate.set(); inst_b.join(5)
        ok("installer: second start while running refused", first and not second and inst_b.state["status"] == "ready", inst_b.state["status"])
        inst2 = se.Installer(p, run_cmd=env.run, fetch=env.fetch, detect=lambda: GPU_3060, find_python=lambda: (["python3"], "x"))
        ok("installer: a new process sees it as installed", inst2.state["status"] == "ready" and inst2.is_installed())

        for step in ("venv", "torch", "deps"):
            inst, env, p = new_installer(f"inst-fail-{step}", fail_at=step)
            run_install(inst)
            ok(f"installer: failure at {step} -> error, no marker, plain message",
               inst.state["status"] == "error" and not p.marker.exists() and "install log" in (inst.state["error"] or "").lower(), inst.state["error"])

        inst, env, p = new_installer("inst-models", models_fatal=True)
        run_install(inst)
        ok("installer: model checksum failure surfaces the reason", inst.state["status"] == "error" and "Checksum" in inst.state["error"], inst.state["error"])

        inst, env, p = new_installer("inst-nocuda", cuda=False)
        run_install(inst)
        ok("installer: CUDA unusable -> error mentioning the driver", inst.state["status"] == "error" and "driver" in inst.state["error"].lower() and not p.marker.exists(), inst.state["error"])

        inst, env, p = new_installer("inst-nogpu", gpu=NO_GPU)
        run_install(inst)
        ok("installer: no GPU -> unsupported, nothing downloaded", inst.state["status"] == "unsupported" and not env.cmds, inst.state["message"])

        inst, env, p = new_installer("inst-nopy", python=(None, "No Python 3.10-3.13 found"))
        run_install(inst)
        ok("installer: no suitable Python -> unsupported with reason", inst.state["status"] == "unsupported" and "Python" in inst.state["error"])

        inst, env, p = new_installer("inst-disk", free=3.2)
        run_install(inst)
        ok("installer: low disk space -> error before any download", inst.state["status"] == "error" and "disk space" in inst.state["error"]
           and not any("torch==" in " ".join(c) for c in env.cmds), inst.state["error"])

        inst, env, p = new_installer("inst-badzip")
        se.SEEDVC_TREE_DIGEST = "f" * 64
        run_install(inst)
        ok("installer: tampered source -> error, no marker", inst.state["status"] == "error" and "checksum" in inst.state["error"].lower() and not p.marker.exists(), inst.state["error"])
        se.SEEDVC_TREE_DIGEST = se.extract_source(make_zip({"modules/commons.py": "x=1\n", "inference.py": "print(1)\n"}), tmp)

        inst, env, p = new_installer("inst-stale")
        run_install(inst)
        mk = json.loads(p.marker.read_text()); mk["install_version"] = -1; p.marker.write_text(json.dumps(mk))
        ok("installer: old install_version requires re-install", not inst.is_installed())

        inst, env, p = new_installer("inst-seq")
        seen = []
        orig = inst._set_step
        inst._set_step = lambda i: (seen.append(se.STEPS[i][0]), orig(i))
        run_install(inst)
        ok("installer: all 7 steps run in order", seen == [k for k, _ in se.STEPS], seen)
    finally:
        se.SEEDVC_TREE_DIGEST = real_digest


def PYPI_OK(cmd):
    return "--index-url" in cmd and cmd[cmd.index("--index-url") + 1] == "https://pypi.org/simple"


# ------------------------------------------------------------------ worker protocol (real subprocess, fake worker)
FAKE_WORKER = textwrap.dedent('''
    import json, os, sys, time
    mode = os.environ.get("FAKE_MODE", "ok")
    out = sys.stdout
    if mode == "fatal":
        print(json.dumps({"event": "fatal", "error": "CUDA error: no kernel image"}), flush=True); sys.exit(2)
    if mode == "hang":
        time.sleep(30)
    print("some library noise", file=sys.stderr)
    print(json.dumps({"event": "ready", "device": "cuda", "gpu": "Fake RTX", "fp16": True, "load_s": 0.1}), flush=True)
    n = 0
    for line in sys.stdin:
        req = json.loads(line)
        if req["cmd"] == "shutdown":
            print(json.dumps({"id": req["id"], "ok": True}), flush=True); break
        n += 1
        if mode == "crash" and n == 2:
            os._exit(3)
        if "bad" in req.get("source", ""):
            print(json.dumps({"id": req["id"], "ok": False, "error": "RuntimeError: boom"}), flush=True); continue
        open(req["out"], "wb").write(b"RIFF")
        print("noise line that is not json", flush=True)
        print(json.dumps({"id": req["id"], "ok": True, "sr": 22050, "seconds": 0.01, "out": req["out"],
                          "steps": req.get("diffusion_steps")}), flush=True)
''')


def fake_worker_paths(name):
    d = TMPROOT / name
    p = se.Paths(d, ROOT)
    script = d / "fake_worker.py"
    d.mkdir(parents=True, exist_ok=True)
    script.write_text(FAKE_WORKER)
    p.worker_script = script
    p.venv.mkdir(parents=True, exist_ok=True)
    vp = p.venv_python
    vp.parent.mkdir(parents=True, exist_ok=True)
    if not vp.exists():
        os.symlink(sys.executable, vp)
    return p


def test_worker():
    p = fake_worker_paths("worker-ok")
    os.environ["FAKE_MODE"] = "ok"
    w = se.Worker(p, start_timeout=10)
    info = w.start()
    ok("worker: ready handshake", w.status == "ready" and info.get("gpu") == "Fake RTX", info)
    out = p.data / "o.wav"
    r = w.convert("in.wav", "ref.wav", str(out), se.LIVE_PARAMS, timeout=10)
    ok("worker: convert round trip skips non-JSON noise", r["ok"] and out.exists() and r["steps"] == se.LIVE_PARAMS["diffusion_steps"], r)
    r2 = w.convert("in.wav", "ref.wav", str(out), se.TEST_PARAMS, timeout=10)
    ok("worker: stays warm (same process) and uses test params", r2["steps"] == se.TEST_PARAMS["diffusion_steps"] and w.alive())
    try:
        w.convert("bad.wav", "ref.wav", str(out), se.LIVE_PARAMS, timeout=10); raised = False
    except se.WorkerError as e:
        raised = "boom" in str(e)
    ok("worker: conversion error -> WorkerError, process kept", raised and w.alive())
    ok("worker: stderr goes to the log file", "some library noise" in p.worker_log.read_text())
    w.stop()
    ok("worker: stop ends the process", not w.alive() and w.status == "stopped")

    os.environ["FAKE_MODE"] = "crash"
    w = se.Worker(fake_worker_paths("worker-crash"), start_timeout=10)
    w.start()
    w.convert("in.wav", "ref.wav", str(TMPROOT / "c1.wav"), se.LIVE_PARAMS, timeout=10)
    try:
        w.convert("in.wav", "ref.wav", str(TMPROOT / "c2.wav"), se.LIVE_PARAMS, timeout=10); raised = False
    except se.WorkerError as e:
        raised = "stopped unexpectedly" in str(e)
    ok("worker: crash mid-request -> WorkerError", raised and w.status == "error")
    os.environ["FAKE_MODE"] = "ok"
    r = w.convert("in.wav", "ref.wav", str(TMPROOT / "c3.wav"), se.LIVE_PARAMS, timeout=10)
    ok("worker: restarts automatically on next request", r["ok"] and w.status == "ready")
    w.stop()

    os.environ["FAKE_MODE"] = "fatal"
    w = se.Worker(fake_worker_paths("worker-fatal"), start_timeout=10)
    try:
        w.start(); raised = False
    except se.WorkerError as e:
        raised = "no kernel image" in str(e)
    ok("worker: load failure reported in plain text", raised and w.status == "error", w.error)

    os.environ["FAKE_MODE"] = "hang"
    w = se.Worker(fake_worker_paths("worker-hang"), start_timeout=1.0)
    t0 = time.time()
    try:
        w.start(); raised = False
    except se.WorkerError:
        raised = True
    ok("worker: start timeout -> error, process killed", raised and not w.alive() and time.time() - t0 < 8)

    p = se.Paths(TMPROOT / "worker-missing", ROOT)
    w = se.Worker(p, start_timeout=2)
    try:
        w.start(); raised = False
    except se.WorkerError:
        raised = True
    ok("worker: missing venv python -> WorkerError (no crash)", raised)
    os.environ["FAKE_MODE"] = "ok"


def test_manager():
    class FakeWorker:
        def __init__(self):
            self.fail = False; self.status = "stopped"; self.error = None; self.calls = 0; self.stopped = 0
        def public(self): return {"status": self.status}
        def start(self):
            if self.fail: raise se.WorkerError("load failed")
            self.status = "ready"; return {"event": "ready"}
        def convert(self, s, t, o, params, timeout=0):
            self.calls += 1
            if self.fail: raise se.WorkerError("CUDA out of memory")
            return {"ok": True, "params": params}
        def stop(self): self.stopped += 1; self.status = "stopped"

    class FakeInst:
        def __init__(self, installed=True): self.installed = installed; self.state = {"status": "ready" if installed else "idle"}; self.starts = 0
        def is_installed(self): return self.installed
        def start(self): self.starts += 1; self.state["status"] = "running"; return True
        def public(self): return dict(self.state, installed=self.installed)

    p = se.Paths(TMPROOT / "mgr", ROOT)
    fw, fi = FakeWorker(), FakeInst(installed=False)
    m = se.EngineManager(p, installer=fi, worker=fw, detect=lambda: GPU_3060)
    r = m.resolve(start_install=True)
    ok("manager: first use on GPU starts install once and uses FreeVC", r["engine"] == "freevc" and fi.starts == 1)
    m.resolve(start_install=True)
    ok("manager: no duplicate install while running", fi.starts == 1)
    fi.installed = True; fi.state["status"] = "ready"
    ok("manager: once installed -> Seed-VC", m.resolve()["engine"] == "seedvc")
    res = m.convert("a", "b", "c", purpose="live")
    ok("manager: live uses live params", res["params"]["diffusion_steps"] == se.LIVE_PARAMS["diffusion_steps"])
    res = m.convert("a", "b", "c", purpose="test")
    ok("manager: test clip uses quality params", res["params"]["diffusion_steps"] == se.TEST_PARAMS["diffusion_steps"])
    fw.fail = True
    for _ in range(2):
        try:
            m.convert("a", "b", "c")
        except se.WorkerError:
            pass
    ok("manager: two failures -> fallback to FreeVC with notice", m.resolve()["engine"] == "freevc" and m.resolve()["notice"])
    fw.fail = False
    m.retry()
    ok("manager: retry clears the failure", m.resolve()["engine"] == "seedvc" and m.fails == 0)
    m.set_preference("freevc")
    ok("manager: choosing FreeVC stops the worker (frees GPU)", fw.stopped == 1 and m.resolve()["engine"] == "freevc")
    m.set_preference("auto")
    fw.fail = True
    try:
        m.warm(); raised = False
    except se.WorkerError:
        raised = True
    ok("manager: warm failure marks Seed-VC failed for the session", raised and m.resolve()["engine"] == "freevc")
    pub = m.public()
    ok("manager: public() has what the UI needs", all(k in pub for k in ("preference", "active", "notice", "gpu", "install", "worker", "seedvc")) and pub["seedvc"]["license"] == "GPL-3.0")
    m2 = se.EngineManager(p, installer=FakeInst(False), worker=FakeWorker(), detect=lambda: NO_GPU)
    ok("manager: no GPU never installs", m2.resolve(start_install=True)["engine"] == "freevc" and m2.installer.starts == 0)


# ------------------------------------------------------------------ reference preparation
def test_refprep():
    import soundfile as sf
    sr = 22050
    rng = np.random.default_rng(0)

    def burst(sec, f=180.0):
        t = np.arange(int(sec * sr)) / sr
        return (0.3 * np.sin(2 * np.pi * f * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)

    sil = lambda sec: (rng.normal(0, 0.0015, int(sec * sr))).astype(np.float32)
    # 2 s silence, then 15 x (2 s speech + 1.5 s pause) = 52.5 s of audio with 30 s of speech
    y = np.concatenate([sil(2.0)] + [np.concatenate([burst(2.0, 150 + 7 * i), sil(1.5)]) for i in range(15)])
    out, info = refprep.prepare_array(y, sr)
    ok("refprep: long clip trimmed to <= 25 s", len(out) / sr <= 25.01 and info["mode"] == "single", info)
    ok("refprep: mostly speech after squeezing long pauses (v2: 1.5 s pauses -> 0.6 s)", info["speech_s"] / info["prepared_s"] > 0.7, info)
    rms = float(np.sqrt(np.mean(out[np.abs(out) > 0.02] ** 2)))
    ok("refprep: loudness normalised near -20 dBFS speech, peak <= 0.95", 0.05 < rms < 0.2 and np.max(np.abs(out)) <= 0.951, (rms, float(np.max(np.abs(out)))))
    short = np.concatenate([sil(1.0), burst(6.0), sil(3.0)])
    out, info = refprep.prepare_array(short, sr)
    ok("refprep: short clip keeps all speech, trims silence", 5.5 < info["prepared_s"] < 6.6, info)
    quiet = sil(10.0)
    out, info = refprep.prepare_array(quiet, sr)
    ok("refprep: no detectable speech -> fallback, not empty", info["mode"] == "fallback" and len(out) > 0, info)
    clipped = np.concatenate([np.clip(burst(20.0) * 5, -1, 1), sil(1.0), burst(20.0, 220), sil(1.0)])
    out, info = refprep.prepare_array(clipped, sr)
    ok("refprep: prefers the unclipped stretch", info["prepared_s"] <= 25.01, info)

    vd = TMPROOT / "voice1"
    vd.mkdir(parents=True, exist_ok=True)
    ref = vd / "ref.wav"
    sf.write(str(ref), y, sr, subtype="PCM_16")
    p1 = refprep.prepared_ref(ref)
    ok("refprep: cached file written next to ref.wav", p1.name == "ref_prepared.wav" and p1.exists() and (vd / "ref_prepared.json").exists())
    m1 = p1.stat().st_mtime_ns
    time.sleep(0.02)
    p2 = refprep.prepared_ref(ref)
    ok("refprep: cache reused when ref.wav unchanged", p2 == p1 and p2.stat().st_mtime_ns == m1)
    sf.write(str(ref), short, sr, subtype="PCM_16")
    os.utime(ref, (time.time() + 5, time.time() + 5))
    p3 = refprep.prepared_ref(ref)
    ok("refprep: rebuilt when ref.wav changes", abs(sf.info(str(p3)).duration - 6.0) < 0.7, sf.info(str(p3)).duration)
    ok("refprep: original ref.wav untouched", abs(sf.info(str(ref)).duration - 10.0) < 0.01)
    bad = vd / "nope.wav"
    ok("refprep: unreadable ref falls back to the original path", refprep.prepared_ref(bad) == bad)


# ------------------------------------------------------------------ server endpoints (TestClient)
def test_server():
    import soundfile as sf
    from fastapi.testclient import TestClient
    import server
    c = TestClient(server.app)
    E = server.ENGINES

    class FakeInst:
        def __init__(self): self.installed = True; self.state = {"status": "ready"}; self.starts = 0
        def is_installed(self): return self.installed
        def start(self): self.starts += 1; self.state["status"] = "running"; return True
        def public(self): return dict(self.state, installed=self.installed)

    class FakeWorker:
        def __init__(self): self.status = "stopped"; self.error = None; self.fail = False; self.fail_start = False; self.calls = []
        def public(self): return {"status": self.status}
        def start(self):
            if self.fail_start: raise se.WorkerError("CUDA error: out of memory")
            self.status = "ready"; return {"event": "ready"}
        def convert(self, s, t, o, params, timeout=0):
            self.calls.append((s, t, o, params))
            if self.fail: raise se.WorkerError("CUDA out of memory")
            sf.write(o, np.zeros(22050, np.float32) + 0.1, 22050, subtype="PCM_16")
            return {"ok": True, "sr": 22050, "seconds": 0.5}
        def stop(self): self.status = "stopped"

    fi, fw = FakeInst(), FakeWorker()
    E.installer, E.worker = fi, fw
    E._gpu = GPU_3060
    E.fails = 0
    freevc_calls = []

    def fake_freevc(audio, target):
        freevc_calls.append(str(target))
        return (np.zeros(16000, np.int16), 16000)
    server.convert_phrase = fake_freevc

    r = c.get("/api/engine")
    j = r.json()
    ok("server: GET /api/engine", r.status_code == 200 and j["active"] == "seedvc" and j["gpu"]["present"], {k: j.get(k) for k in ("active", "preference", "reason")})
    ok("server: /api/status carries engine summary", c.get("/api/status").json()["engine"]["active"] == "seedvc")
    r = c.post("/api/engine/settings", json={"engine": "nope"})
    ok("server: invalid engine -> 400", r.status_code == 400)
    r = c.post("/api/engine/settings", json={"engine": "freevc"})
    ok("server: choose FreeVC", r.status_code == 200 and r.json()["active"] == "freevc" and r.json()["preference"] == "freevc")
    r = c.post("/api/engine/settings", json={"engine": "auto"})
    ok("server: back to Auto -> Seed-VC", r.json()["active"] == "seedvc")

    # a voice + a test recording
    vd = server.VOICES / "0123456789ab"
    vd.mkdir(parents=True, exist_ok=True)
    t = np.arange(22050 * 8) / 22050
    sf.write(str(vd / "ref.wav"), (0.3 * np.sin(2 * np.pi * 160 * t)).astype(np.float32), 22050, subtype="PCM_16")
    (vd / "meta.json").write_text(json.dumps({"id": "0123456789ab", "name": "Test voice", "created": "x"}))
    td = server.TEST_DIR / "aaaaaaaaaaaa"
    td.mkdir(parents=True, exist_ok=True)
    sf.write(str(td / "original.wav"), (0.2 * np.sin(2 * np.pi * 200 * np.arange(32000) / 16000)).astype(np.float32), 16000, subtype="PCM_16")

    r = c.post("/api/live-test/aaaaaaaaaaaa/convert", json={"voice_id": "0123456789ab"})
    j = r.json()
    ok("server: test clip converts with Seed-VC", r.status_code == 200 and j["engine"] == "seedvc" and j["engine_label"] == "Seed-VC" and not freevc_calls, j)
    ok("server: test clip uses quality params + prepared reference", fw.calls[-1][3]["diffusion_steps"] == se.TEST_PARAMS["diffusion_steps"] and fw.calls[-1][1].endswith("ref_prepared.wav"), fw.calls[-1])
    ok("server: converted file playable", c.get(j["url"]).status_code == 200)
    ok("server: temp files cleaned", not list(server.TMP.glob("svc_*")))

    fw.fail = True
    r = c.post("/api/live-test/aaaaaaaaaaaa/convert", json={"voice_id": "0123456789ab"})
    j = r.json()
    ok("server: Seed-VC error -> FreeVC result + plain notice", r.status_code == 200 and j["engine"] == "freevc" and "Seed-VC failed" in (j["notice"] or "") and freevc_calls, j)
    c.post("/api/live-test/aaaaaaaaaaaa/convert", json={"voice_id": "0123456789ab"})
    n = len(fw.calls)
    r = c.post("/api/live-test/aaaaaaaaaaaa/convert", json={"voice_id": "0123456789ab"})
    ok("server: after repeated failures Seed-VC is skipped (no more slow retries)", len(fw.calls) == n and r.json()["engine"] == "freevc", r.json().get("notice"))
    ok("server: engine status shows the failure", c.get("/api/engine").json()["fails"] >= 2)
    fw.fail = False
    r = c.post("/api/engine/install")
    ok("server: Retry clears the failure", r.status_code == 200 and r.json()["active"] == "seedvc" and fi.starts == 0, r.json().get("active"))

    fi.installed = False; fi.state = {"status": "idle"}
    r = c.post("/api/live-test/aaaaaaaaaaaa/convert", json={"voice_id": "0123456789ab"})
    j = r.json()
    ok("server: first use on GPU without Seed-VC -> FreeVC now, install starts", j["engine"] == "freevc" and fi.starts == 1 and "Installing Seed-VC" in (j["notice"] or ""), j.get("notice"))
    r = c.get("/api/engine")
    ok("server: install progress visible", r.json()["install"]["status"] == "running")
    fi.installed = True; fi.state = {"status": "ready"}

    E._gpu = NO_GPU
    r = c.post("/api/engine/install")
    ok("server: install without NVIDIA GPU -> 400 plain message", r.status_code == 400 and "NVIDIA" in r.json()["detail"])
    r = c.post("/api/live-test/aaaaaaaaaaaa/convert", json={"voice_id": "0123456789ab"})
    ok("server: no GPU -> FreeVC, no nagging notice on Auto", r.json()["engine"] == "freevc" and r.json()["notice"] is None)
    E._gpu = GPU_3060

    E.p.install_log.parent.mkdir(parents=True, exist_ok=True)
    E.p.install_log.write_text("line1\nline2\n")
    r = c.get("/api/engine/log?which=install")
    ok("server: install log endpoint", r.status_code == 200 and "line2" in r.json()["text"])
    ok("server: worker log endpoint", c.get("/api/engine/log?which=worker").status_code == 200)

    # live websocket: Seed-VC warm failure -> notice + FreeVC session
    loaded = []
    server.ensure_vc = lambda: loaded.append(1)
    fw.fail_start = True
    E.fails = 0
    with c.websocket_connect("/ws/live") as ws:
        ws.send_text(json.dumps({"type": "start", "voice_id": "0123456789ab"}))
        msgs = []
        for _ in range(6):
            m = ws.receive_json(); msgs.append(m)
            if m["type"] == "ready":
                break
    ok("server: live start falls back to FreeVC when Seed-VC can't load", msgs[-1]["type"] == "ready" and msgs[-1]["engine"] == "freevc" and loaded
       and any(m["type"] == "notice" and "Seed-VC could not start" in m["message"] for m in msgs), [m["type"] for m in msgs])
    fw.fail_start = False
    E.fails = 0
    with c.websocket_connect("/ws/live") as ws:
        ws.send_text(json.dumps({"type": "start", "voice_id": "0123456789ab"}))
        for _ in range(6):
            m = ws.receive_json()
            if m["type"] == "ready":
                break
        ready = m
        # one spoken phrase: 0.6 s tone then 0.6 s silence, in 100 ms packets
        tone = (0.3 * np.sin(2 * np.pi * 180 * np.arange(9600) / 16000) * 32767).astype("<i2")
        silence = np.zeros(9600, "<i2")
        for chunk in np.array_split(np.concatenate([tone, silence]), 12):
            ws.send_bytes(chunk.tobytes())
        phrase = None
        for _ in range(40):
            m = ws.receive_json()
            if m["type"] == "phrase":
                phrase = m; ws.receive_bytes(); break
    ok("server: live session on Seed-VC", ready.get("engine") == "seedvc" and ready.get("engine_label") == "Seed-VC", ready)
    ok("server: live phrase converted by Seed-VC with live params", phrase is not None and phrase["engine"] == "seedvc" and fw.calls[-1][3]["diffusion_steps"] == se.LIVE_PARAMS["diffusion_steps"], phrase)


# ------------------------------------------------------------------ 1.3.0: pitch matching
def _voiced(f0, sec=2.0, sr=16000, jitter=0.0):
    t = np.arange(int(sec * sr)) / sr
    ph = 2 * np.pi * np.cumsum(f0 * (1 + jitter * np.sin(2 * np.pi * 4 * t))) / sr
    y = sum(a * np.sin(k * ph) for k, a in ((1, 1.0), (2, 0.5), (3, 0.3), (4, 0.15)))
    return (0.25 * y / 2.0 * (0.7 + 0.3 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


def test_pitch():
    import pitch
    for f in (100.0, 140.0, 220.0, 300.0):
        m = pitch.median_f0(_voiced(f, 1.5, jitter=0.01), 16000)
        ok(f"pitch: median F0 of a {f:.0f} Hz voice", m["hz"] is not None and abs(m["hz"] - f) / f < 0.03, m.get("hz"))
    # same signal at other sample rates (anti-aliased resample before analysis)
    m = pitch.median_f0(_voiced(180.0, 1.5, sr=44100), 44100)
    ok("pitch: works from 44.1 kHz audio", m["hz"] is not None and abs(m["hz"] - 180) < 6, m.get("hz"))
    rng = np.random.default_rng(1)
    ok("pitch: noise / silence -> no pitch (None), no crash", pitch.median_f0(rng.normal(0, 0.1, 24000).astype(np.float32), 16000)["hz"] is None
       and pitch.median_f0(np.zeros(16000, np.float32), 16000)["hz"] is None)
    ok("pitch: too-short clip -> None", pitch.median_f0(_voiced(150, 0.1), 16000)["hz"] is None)
    ok("pitch: empty array -> None", pitch.median_f0(np.zeros(0, np.float32), 16000)["hz"] is None)
    ok("pitch: semitone math (octave up = +12)", abs(pitch.semitone_shift(100, 200) - 12) < 1e-9 and abs(pitch.semitone_shift(200, 100) + 12) < 1e-9)
    ok("pitch: semitone shift is clamped to +-12", pitch.semitone_shift(50, 800) == 12 and pitch.semitone_shift(800, 50) == -12)
    ok("pitch: missing pitch -> 0 shift", pitch.semitone_shift(None, 150) == 0 and pitch.semitone_shift(150, None) == 0 and pitch.semitone_shift(0, 150) == 0)
    ok("pitch: clamp handles NaN/garbage/huge", pitch.clamp_shift(float("nan")) == 0 and pitch.clamp_shift("x") == 0 and pitch.clamp_shift(99) == 12 and pitch.clamp_shift(-99) == -12)
    ok("pitch: Auto applies half the measured gap", abs(pitch.auto_shift(6.0) - 3.0) < 1e-9 and pitch.AUTO_STRENGTH == 0.5)
    # tracker: a male speaker (110 Hz) with a female target (220 Hz) -> positive, smoothed, running estimate
    tr = pitch.PitchTracker(220.0)
    r0 = tr.update(np.zeros(16000, np.float32))
    ok("pitch tracker: no speech yet -> shift 0, no source pitch", r0["src_hz"] is None and r0["shift"] == 0.0)
    r1 = tr.update(_voiced(110.0, 1.2, jitter=0.01))
    ok("pitch tracker: first phrase gives the measured gap (+12 st, clamped)", r1["src_hz"] and abs(r1["src_hz"] - 110) < 5 and r1["shift"] >= 11.0, r1)
    tr = pitch.PitchTracker(150.0)
    a = tr.update(_voiced(120.0, 1.2))["shift"]
    seq = [tr.update(_voiced(hz, 1.0))["shift"] for hz in (120.0, 121.0, 119.0, 120.0)]
    ok("pitch tracker: steady voice -> steady shift (deadband)", max(seq) - min(seq) < 0.5 and 3.0 < a < 5.0, (a, seq))
    tr = pitch.PitchTracker(150.0)
    tr.update(_voiced(120.0, 1.2))
    s_before = tr.current()["shift"]
    tr.frames = []; tr.src_hz = None
    tr.update(_voiced(240.0, 1.2))   # speaker suddenly an octave up: shift must move by at most MAX_STEP per phrase
    ok("pitch tracker: shift changes are rate-limited", abs(tr.current()["shift"] - s_before) <= pitch.PitchTracker.MAX_STEP * 2 + 1e-6, (s_before, tr.current()["shift"]))
    tr = pitch.PitchTracker(None)
    ok("pitch tracker: unknown target -> shift 0", tr.update(_voiced(120.0, 1.2))["shift"] == 0.0)


def test_voice_settings():
    p = TMPROOT / "vs1" / "voice-settings.json"
    vs = se.VoiceSettings(p)
    d = vs.get()
    ok("settings: defaults (auto pitch, balanced live, max test)", d == se.VOICE_SETTINGS_DEFAULTS and d["pitch_mode"] == "auto" and d["live_quality"] == "balanced" and d["test_quality"] == "max", d)
    ok("settings: quality presets map to 8/12/25 live steps", se.LIVE_QUALITY_STEPS == {"fast": 8, "balanced": 12, "best": 25})
    ok("settings: test clip still defaults to 30 steps", se.TEST_QUALITY_STEPS[d["test_quality"]] == 30 == se.TEST_PARAMS["diffusion_steps"])
    vs.update({"pitch_mode": "manual", "pitch_manual": 4.5, "live_quality": "best"})
    vs2 = se.VoiceSettings(p)
    ok("settings: saved to disk and reloaded", vs2.get()["pitch_mode"] == "manual" and vs2.get()["pitch_manual"] == 4.5 and vs2.get()["live_quality"] == "best")
    ok("settings: manual shift clamped to +-12", vs.update({"pitch_manual": 40})["pitch_manual"] == 12 and vs.update({"pitch_manual": -40})["pitch_manual"] == -12)
    for bad in ({"pitch_mode": "wild"}, {"live_quality": "ultra"}, {"test_quality": "fast"}, {"pitch_manual": "abc"}, {"pitch_manual": float("nan")}):
        try:
            vs.update(bad); raised = False
        except ValueError:
            raised = True
        ok(f"settings: rejects {bad}", raised)
    p.write_text("{not json")
    ok("settings: corrupt file -> defaults", se.VoiceSettings(p).get() == se.VOICE_SETTINGS_DEFAULTS)
    p.write_text(json.dumps({"pitch_mode": "zzz", "pitch_manual": 999, "live_quality": 5, "test_quality": "best"}))
    g = se.VoiceSettings(p).get()
    ok("settings: hand-edited values sanitised", g["pitch_mode"] == "auto" and g["pitch_manual"] == 12 and g["live_quality"] == "balanced" and g["test_quality"] == "best", g)
    ok("settings: tolerates None / unknown keys", vs.update({"pitch_mode": None, "bogus": 1})["pitch_mode"] in ("auto", "manual", "off"))
    ok("settings: suggest lower after 3 slow phrases", se.suggest_lower_quality("best", [1.4, 1.2, 1.1]) == "balanced" and se.suggest_lower_quality("balanced", [2, 2, 2]) == "fast")
    ok("settings: no suggestion when keeping up / too few / already Fast",
       se.suggest_lower_quality("best", [1.4, 0.6, 1.1]) is None and se.suggest_lower_quality("best", [2, 2]) is None and se.suggest_lower_quality("fast", [3, 3, 3]) is None
       and se.suggest_lower_quality("weird", [3, 3, 3]) is None)
    # manager passes steps / semitones through to the worker
    class W:
        def __init__(self): self.params = None; self.status = "ready"
        def public(self): return {"status": "ready"}
        def convert(self, s, t, o, params, timeout=0): self.params = params; return {"ok": True}
        def stop(self): pass
    w = W()
    m = se.EngineManager(se.Paths(TMPROOT / "vs2", ROOT), installer=SimpleNamespace(is_installed=lambda: True, public=lambda: {}, state={}), worker=w, detect=lambda: GPU_3060)
    m.convert("a", "b", "c", purpose="live", steps=8, semitones=3.0)
    ok("manager: steps override and semitones reach the worker", w.params["diffusion_steps"] == 8 and w.params["semitones"] == 3.0, w.params)
    m.convert("a", "b", "c", purpose="live")
    ok("manager: defaults unchanged when no steps/semitones", w.params["diffusion_steps"] == se.LIVE_PARAMS["diffusion_steps"] and "semitones" not in w.params, w.params)
    m.convert("a", "b", "c", purpose="live", semitones=40)
    ok("manager: semitones clamped to +-12 before the worker", w.params["semitones"] == 12.0, w.params)
    m.convert("a", "b", "c", purpose="live", semitones=0.01)
    ok("manager: negligible shift is not sent", "semitones" not in w.params)


def test_worker_shift():
    import seedvc_worker as sw
    calls = {}

    class T:      # minimal tensor stand-in
        def __init__(self, n=1): self.n = n
        def squeeze(self, *_): return self
        def cpu(self): return self
        def numpy(self): return np.zeros(100, np.float32)
        def unsqueeze(self, *_): return self
        def float(self): return self
        def to(self, *_): return self

    fake_tr = SimpleNamespace(tensor=lambda y: T())
    fake_ta = SimpleNamespace(functional=SimpleNamespace(resample=lambda x, orig_freq, new_freq: calls.setdefault("rs", (orig_freq, new_freq)) and T()))
    sys.modules["torchaudio"] = fake_ta
    try:
        w = SimpleNamespace(torch=fake_tr, sr=22050, device="cpu")
        src = T()
        out, f = sw.SeedVC.shift_source(w, src, 0.0, "resample")
        ok("worker: zero shift is a no-op", out is src and f == 1.0)
        out, f = sw.SeedVC.shift_source(w, src, 5.0, "none")
        ok("worker: method none is a no-op", out is src and f == 1.0)
        out, f = sw.SeedVC.shift_source(w, src, 12.0, "resample")
        ok("worker: +12 st resample = twice as fast, length factor ~2", abs(f - 2.0) < 0.01 and calls["rs"][1] == 5000, (f, calls))
        calls.clear()
        out, f = sw.SeedVC.shift_source(w, src, -12.0, "resample")
        ok("worker: -12 st resample = half speed, length factor ~0.5", abs(f - 0.5) < 0.01 and calls["rs"][1] == 20000, (f, calls))
        calls.clear()
        out, f = sw.SeedVC.shift_source(w, src, 3.0, "resample")
        ok("worker: +3 st length factor matches the 2^(3/12) ratio within 0.1%", abs(f / (2 ** 0.25) - 1) < 0.001, f)
    finally:
        sys.modules.pop("torchaudio", None)


# ------------------------------------------------------------------ 1.3.0: reference quality
def test_refprep_v2():
    import soundfile as sf
    sr = 22050
    rng = np.random.default_rng(3)

    def speech(sec, f=170.0):
        """Speech-like: 1.6 s voiced phrases with a gliding pitch and breath noise, 0.35 s pauses with room noise."""
        parts, tot = [], 0.0
        while tot < sec:
            n = min(1.6, sec - tot)
            tt = np.arange(int(n * sr)) / sr
            ph = 2 * np.pi * np.cumsum(f * (1 + 0.12 * np.sin(2 * np.pi * 0.9 * tt + f))) / sr
            v = (0.22 * np.sin(ph) + 0.1 * np.sin(2 * ph) + 0.05 * np.sin(3 * ph)) * (0.5 + 0.5 * np.abs(np.sin(2 * np.pi * 2.3 * tt)))
            parts += [(v + rng.normal(0, 0.004, len(tt))).astype(np.float32), sil(0.35)]
            tot += n + 0.35
        return np.concatenate(parts)[: int(sec * sr)]

    sil = lambda sec, a=0.001: rng.normal(0, a, int(sec * sr)).astype(np.float32)
    gap = lambda sec: np.zeros(int(sec * sr), np.float32)      # digital silence = a join between clips
    # (a) one continuous 20 s take -> clean single take, never stitched
    one = np.concatenate([sil(0.5), speech(20.0), sil(0.5)])
    out, info = refprep.prepare_array(one, sr)
    ok("refprep v2: one 20 s take -> single, 15-25 s, good grade", info["mode"] == "single" and 15 <= info["prepared_s"] <= 25.01 and info["grade"] == "good" and not info["warnings"], info)
    # (b) several short clips joined by digital silence -> stitched
    clips = [speech(4.0, 150 + 20 * i) for i in range(5)]
    st = np.concatenate(sum([[c, gap(0.5)] for c in clips], []))
    out, info = refprep.prepare_array(st, sr)
    ok("refprep v2: five 4 s snippets -> stitched", info["mode"] == "stitched" and info["takes"] >= 5, info)
    # (c) a long clean take among short snippets: the long take wins
    mixed = np.concatenate([speech(3.0, 200), gap(0.5), speech(18.0, 140), gap(0.5), speech(2.0, 260)])
    out, info = refprep.prepare_array(mixed, sr)
    ok("refprep v2: prefers the long clean take over stitching snippets", info["mode"] == "single" and info["takes"] == 3 and info["prepared_s"] >= 15, info)
    # (d) too short
    out, info = refprep.prepare_array(np.concatenate([sil(0.3), speech(4.0), sil(0.3)]), sr)
    codes = {w["code"] for w in info["warnings"]}
    ok("refprep v2: under 8 s -> 'too short' warning + guidance", "too_short" in codes and info["grade"] != "good" and "15" in info["guidance"], info)
    # (e) clipping
    loud = np.clip(speech(20.0) * 6, -1, 1)
    out, info = refprep.prepare_array(np.concatenate([sil(0.3), loud, sil(0.3)]), sr)
    ok("refprep v2: clipped recording -> clipping warning", "clipping" in {w["code"] for w in info["warnings"]} and info["clip_pct"] > 0.1, info)
    # (f) noisy
    t = np.arange(int(20 * sr)) / sr
    noisy = speech(20.0) + rng.normal(0, 0.05, int(20 * sr)).astype(np.float32)
    out, info = refprep.prepare_array(noisy, sr)
    ok("refprep v2: loud background noise -> noisy warning", "noisy" in {w["code"] for w in info["warnings"]}, info)
    # (g) music-like: steady chord under the voice
    chord = sum(0.025 * np.sin(2 * np.pi * f * t) for f in (261.6, 329.6, 392.0, 523.3)).astype(np.float32)
    musical = speech(20.0)[: len(chord)] + chord[: int(20 * sr)]
    out, info = refprep.prepare_array(musical, sr)
    ok("refprep v2: steady musical tones behind speech -> music warning", "music" in {w["code"] for w in info["warnings"]}, info)
    # (h) cache key includes the algorithm version; ref.wav never modified
    vd = TMPROOT / "voice-v2"
    vd.mkdir(parents=True, exist_ok=True)
    ref = vd / "ref.wav"
    sf.write(str(ref), one, sr, subtype="PCM_16")
    orig = ref.read_bytes()
    p = refprep.prepared_ref(ref)
    meta = json.loads((vd / "ref_prepared.json").read_text())
    ok("refprep v2: cache records the algorithm version", meta["v"] == refprep.PREP_VERSION >= 2 and meta["algo"] == refprep.PREP_VERSION, {k: meta.get(k) for k in ("v", "algo")})
    meta["v"] = 1
    meta.pop("f0_hz", None)
    (vd / "ref_prepared.json").write_text(json.dumps(meta))
    m_old = p.stat().st_mtime_ns
    time.sleep(0.02)
    refprep.prepared_ref(ref)
    meta2 = json.loads((vd / "ref_prepared.json").read_text())
    ok("refprep v2: an older cached version is re-prepared", meta2["v"] == refprep.PREP_VERSION and p.stat().st_mtime_ns != m_old)
    ok("refprep v2: user's ref.wav is byte-identical", ref.read_bytes() == orig)
    q = refprep.quality_info(ref)
    ok("refprep v2: quality_info has what the voice card shows", q and q["mode"] == "single" and q["grade"] and "guidance" in q and isinstance(q["warnings"], list), q)
    f0 = refprep.reference_f0(ref)
    ok("refprep v2: reference F0 measured and cached", f0 and abs(f0 - 170) < 15, f0)
    ok("refprep v2: unreadable ref -> no quality info, no crash", refprep.quality_info(vd / "missing.wav") is None and refprep.reference_f0(vd / "missing.wav") is None)
    # (j) 1.4.0: a noise-gated game voice file (one continuous take whose pauses between sentences drop to
    # digital silence) is NOT "stitched". Pattern of best_single_take_JoshuaGraham.wav: 25.3 s, 7 digital-silence
    # gaps of 0.17-1.05 s between sentences, no room noise anywhere else.
    def gated_speech(sentences, gaps, f=120.0):
        parts = [gap(0.32)]
        for k, (sec, g) in enumerate(zip(sentences, gaps)):
            # inside a sentence: short (0.2 s) quiet pauses that are not digitally silent (breaths / decay)
            s_, tot = [], 0.0
            while tot < sec:
                d = min(1.4, sec - tot)
                tt = np.arange(int(d * sr)) / sr
                ph = 2 * np.pi * np.cumsum(f * (1 + 0.1 * np.sin(2 * np.pi * 0.8 * tt))) / sr
                s_ += [(0.22 * np.sin(ph) + 0.08 * np.sin(2 * ph)) * (0.5 + 0.5 * np.abs(np.sin(2 * np.pi * 2.1 * tt))), sil(0.2, 0.0006)]
                tot += d + 0.2
            parts += [np.concatenate(s_)[: int(sec * sr)].astype(np.float32), gap(g)]
        return np.concatenate(parts)
    sent = [1.6, 3.4, 3.4, 3.6, 5.3, 3.9, 2.9, 1.0]
    gaps = [0.58, 0.17, 0.78, 0.68, 1.05, 0.52, 0.30, 0.0]
    game = gated_speech(sent, gaps)
    out, info = refprep.prepare_array(game, sr)
    ok("refprep 1.4: noise-gated game file (7 silent gaps) -> one single take, not stitched",
       info["mode"] == "single" and info["takes"] == 1 and info.get("gated") is True, info)
    ok("refprep 1.4: joined clips with room-noise pauses are still stitched", refprep.prepare_array(st, sr)[1]["mode"] == "stitched")
    real = Path("/workspace/joshua-graham-clips/best_single_take_JoshuaGraham.wav")
    if real.exists():
        yj, srj = sf.read(str(real), dtype="float32")
        _, ij = refprep.prepare_array(yj, srj)
        ok("refprep 1.4: real Joshua Graham game clip -> clean single take", ij["mode"] == "single" and ij["takes"] == 1, ij)
    # (i) digital pause sorting pitfall: gaps never leak into the output as long silence
    out, info = refprep.prepare_array(st, sr)
    ok("refprep v2: stitched output has no long dead gaps", info["speech_s"] / info["prepared_s"] > 0.75, info)


# ------------------------------------------------------------------ 1.3.0: server integration
def test_server_v130():
    import soundfile as sf
    from fastapi.testclient import TestClient
    import server
    c = TestClient(server.app)
    E = server.ENGINES

    class FakeInst:
        installed = True; state = {"status": "ready"}
        def is_installed(self): return True
        def start(self): return True
        def public(self): return {"status": "ready", "installed": True}

    class FW:
        def __init__(self): self.status = "ready"; self.error = None; self.calls = []; self.delay = 0.0
        def public(self): return {"status": "ready"}
        def start(self): return {"event": "ready"}
        def convert(self, s, t, o, params, timeout=0):
            self.calls.append((s, t, o, dict(params)))
            if self.delay: time.sleep(self.delay)
            sf.write(o, np.zeros(22050, np.float32) + 0.1, 22050, subtype="PCM_16")
            return {"ok": True, "sr": 22050, "seconds": 0.5}
        def stop(self): pass

    fw = FW()
    E.installer, E.worker = FakeInst(), fw
    E._gpu = GPU_3060
    E.fails = 0
    fv = []
    server.convert_phrase = lambda audio, target: (fv.append(len(audio)) or (np.zeros(16000, np.int16), 16000))
    server.ensure_vc = lambda: None

    r = c.get("/api/voice-settings")
    ok("server: GET /api/voice-settings", r.status_code == 200 and r.json()["pitch_mode"] in ("auto", "manual", "off") and r.json()["live_steps"]["fast"] == 8, r.json())
    c.post("/api/voice-settings", json={"pitch_mode": "auto", "live_quality": "balanced", "test_quality": "max"})
    r = c.post("/api/voice-settings", json={"pitch_mode": "wild"})
    ok("server: bad pitch mode -> 400", r.status_code == 400)
    r = c.post("/api/voice-settings", json={"live_quality": "ultra"})
    ok("server: bad quality -> 400", r.status_code == 400)
    r = c.post("/api/voice-settings", json={"pitch_manual": 3.5})
    ok("server: partial update keeps other settings", r.status_code == 200 and r.json()["pitch_manual"] == 3.5 and r.json()["live_quality"] == "balanced")
    c.post("/api/voice-settings", json={"pitch_manual": 0})

    vd = server.VOICES / "ba0123456789"
    vd.mkdir(parents=True, exist_ok=True)
    sr = 22050
    t = np.arange(sr * 20) / sr
    sf.write(str(vd / "ref.wav"), (0.3 * np.sin(2 * np.pi * 220 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 2 * t))).astype(np.float32), sr, subtype="PCM_16")
    (vd / "meta.json").write_text(json.dumps({"id": "ba0123456789", "name": "High voice", "created": "x", "source": "upload", "duration": 20.0}))
    j = [v for v in c.get("/api/voices").json()["voices"] if v["id"] == "ba0123456789"][0]
    ok("server: voice list carries reference quality", j.get("ref_quality") and j["ref_quality"]["mode"] in ("single", "stitched") and "warnings" in j["ref_quality"], j.get("ref_quality"))

    td = server.TEST_DIR / "bbbbbbbbbbbb"
    td.mkdir(parents=True, exist_ok=True)
    low = (0.3 * np.sin(2 * np.pi * 110 * np.arange(32000) / 16000) * (0.7 + 0.3 * np.sin(2 * np.pi * 3 * np.arange(32000) / 16000))).astype(np.float32)
    sf.write(str(td / "original.wav"), low, 16000, subtype="PCM_16")
    body = {"voice_id": "ba0123456789"}
    url = "/api/live-test/bbbbbbbbbbbb/convert"

    r = c.post(url, json=body); j = r.json()
    st = fw.calls[-1][3]["semitones"] if "semitones" in fw.calls[-1][3] else 0
    ok("server: Auto pitch on a 110 Hz speaker -> 220 Hz voice shifts UP (half of the +12 gap)", r.status_code == 200 and 4.0 <= st <= 7.0 and j["pitch"]["applied"] and j["pitch"]["src_hz"] and abs(j["pitch"]["src_hz"] - 110) < 6 and abs(j["pitch"]["tgt_hz"] - 220) < 10, (st, j["pitch"]))
    ok("server: test clip uses 30 steps by default and reports them", fw.calls[-1][3]["diffusion_steps"] == 30 and j["steps"] == 30)
    c.post("/api/voice-settings", json={"test_quality": "balanced"})
    c.post(url, json=body)
    ok("server: test clip quality select -> 12 steps", fw.calls[-1][3]["diffusion_steps"] == 12)
    c.post("/api/voice-settings", json={"test_quality": "max"})

    c.post("/api/voice-settings", json={"pitch_mode": "manual", "pitch_manual": -4})
    j = c.post(url, json=body).json()
    ok("server: Manual pitch applies exactly the slider value", fw.calls[-1][3]["semitones"] == -4 and j["pitch"]["shift"] == -4 and j["pitch"]["mode"] == "manual", (fw.calls[-1][3], j["pitch"]))
    c.post("/api/voice-settings", json={"pitch_mode": "manual", "pitch_manual": 12})
    c.post(url, json=body)
    ok("server: Manual +12 st reaches the worker unclamped-beyond-12", fw.calls[-1][3]["semitones"] == 12)
    c.post("/api/voice-settings", json={"pitch_mode": "off"})
    j = c.post(url, json=body).json()
    ok("server: pitch Off -> no semitones sent, readout still measured", "semitones" not in fw.calls[-1][3] and not j["pitch"]["applied"] and j["pitch"]["src_hz"], j["pitch"])
    c.post("/api/voice-settings", json={"pitch_mode": "auto"})
    sf.write(str(td / "original.wav"), np.zeros(32000, np.float32), 16000, subtype="PCM_16")
    r = c.post(url, json=body); j = r.json()
    ok("server: unmeasurable speech -> no shift, a note, conversion still works", r.status_code == 200 and "semitones" not in fw.calls[-1][3] and j["pitch"]["note"], j["pitch"])
    sf.write(str(td / "original.wav"), low, 16000, subtype="PCM_16")

    # FreeVC fallback: pitch is Seed-VC only (see README: no consistent gain measured on FreeVC)
    c.post("/api/engine/settings", json={"engine": "freevc"})
    fv.clear(); n = len(fw.calls)
    j = c.post(url, json=body).json()
    ok("server: FreeVC conversion is not pitch-shifted (Seed-VC only)", j["engine"] == "freevc" and not j["pitch"]["applied"] and len(fw.calls) == n and "Seed-VC only" in (j["pitch"]["note"] or ""), j["pitch"])
    c.post("/api/engine/settings", json={"engine": "auto"})

    # live session: quality steps, pitch readout, smoothing, suggest
    def phrase_session(n_phrases, hz=110.0, wait=40):
        out = []
        with c.websocket_connect("/ws/live") as ws:
            ws.send_text(json.dumps({"type": "start", "voice_id": "ba0123456789"}))
            for _ in range(8):
                if ws.receive_json()["type"] == "ready": break
            tone = (_voiced(hz, 0.7) * 32767 * 3).clip(-32767, 32767).astype("<i2")
            quiet = np.zeros(9600, "<i2")
            for _ in range(n_phrases):
                for ch in np.array_split(np.concatenate([tone, quiet]), 13):
                    ws.send_bytes(ch.tobytes())
                got = 0
                for _ in range(wait):
                    m = ws.receive_json()
                    if m["type"] == "phrase":
                        ws.receive_bytes(); out.append(m); break
                    if m["type"] == "suggest":
                        out.append(m)
            for _ in range(6):                      # a suggestion is sent right after the phrase's audio; drain it
                ws.send_bytes(quiet[:1600].tobytes())
            for _ in range(6):
                m = ws.receive_json()
                if m["type"] == "suggest":
                    out.append(m); break
        return out

    for q, steps in (("fast", 8), ("balanced", 12), ("best", 25)):
        c.post("/api/voice-settings", json={"live_quality": q, "pitch_mode": "auto"})
        ph = [m for m in phrase_session(1) if m["type"] == "phrase"][0]
        ok(f"server: live {q} -> {steps} diffusion steps", fw.calls[-1][3]["diffusion_steps"] == steps and ph["steps"] == steps and ph["quality"] == q, (fw.calls[-1][3], ph.get("steps")))
    ok("server: live phrase reports pitch, convert time and phrase length", ph["pitch"]["applied"] and ph["pitch"]["src_hz"] and ph["convert_s"] is not None and ph["phrase_s"] > 0.3, ph)
    ok("server: live Auto shifts a low speaker up toward the voice", fw.calls[-1][3].get("semitones", 0) > 3, fw.calls[-1][3])
    c.post("/api/voice-settings", json={"live_quality": "best", "pitch_mode": "off"})
    msgs = phrase_session(1)
    ok("server: live pitch Off -> no shift", "semitones" not in fw.calls[-1][3])

    # slow conversions -> one suggestion to go one preset lower; fast ones -> none
    fw.delay = 2.5
    c.post("/api/voice-settings", json={"live_quality": "best"})
    msgs = phrase_session(4, wait=60)
    sug = [m for m in msgs if m["type"] == "suggest"]
    ok("server: live suggests a lower preset when converting is slower than speaking", len(sug) == 1 and sug[0]["quality"] == "balanced" and "Balanced" in sug[0]["message"], sug)
    fw.delay = 0.0
    msgs = phrase_session(4)
    ok("server: no suggestion when conversion keeps up", not [m for m in msgs if m["type"] == "suggest"])
    c.post("/api/voice-settings", json={"live_quality": "balanced", "pitch_mode": "auto", "pitch_manual": 0, "test_quality": "max"})

    # static UI is wired to the new endpoints
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    ok("ui: quality + pitch controls present", all(k in html for k in ('id="qualitySeg"', 'id="pitchSeg"', 'id="pitchSlider"', 'min="-12"', 'max="12"', 'id="latReadout"', 'id="testQuality"', 'id="pitchSrc"', 'id="pitchTgt"', 'id="pitchApplied"')))
    ok("ui: script uses the settings API, suggestions and ref quality", all(k in js for k in ("/api/voice-settings", 'm.type === "suggest"', "ref_quality", "qchip")))


# ------------------------------------------------------------------ updater / release integration
def test_release_integration():
    rels = [rel for _, rel in updater.iter_shippable(ROOT)]
    for f in ("seedvc_engine.py", "seedvc_worker.py", "refprep.py", "requirements-seedvc.txt"):
        ok(f"release: {f} ships via the updater", f in rels)
    ok("release: nothing under data/ or venv/ ships", not any(r.split("/")[0] in ("data", "venv", "models") for r in rels))
    ok("release: data/engines is protected from the updater", "data" in updater.PROTECTED_TOP)
    txt = (ROOT / "requirements-seedvc.txt").read_text()
    ok("release: Seed-VC deps fully pinned", all("==" in ln for ln in txt.splitlines() if ln.strip() and not ln.strip().startswith("#")))
    main_req = (ROOT / "requirements.txt").read_text()
    ok("release: main requirements.txt unchanged by Seed-VC (no torch conflict)", "seed" not in main_req.lower() and "librosa==" not in main_req)
    for f in ("run.bat", "create-shortcut.bat", "build.bat"):
        b = (ROOT / f).read_bytes()
        ok(f"release: {f} still ASCII-only", all(x < 128 for x in b))


def main():
    tests = [test_detect, test_choose_torch, test_resolve, test_preferences, test_hosts_and_source, test_installer,
             test_worker, test_manager, test_refprep, test_server,
             test_pitch, test_voice_settings, test_worker_shift, test_refprep_v2, test_server_v130, test_release_integration]
    for t in tests:
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            ok(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
    passed = sum(1 for r in results if r[0])
    print(f"\n{passed}/{len(results)} engine tests passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
