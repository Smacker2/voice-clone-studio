"""Tests for 1.4.0: Train this voice (dataset prep, job state, OOM retry, cancel/resume, checkpoint choice),
device / GPU-tier settings, worker launch, trained-model routing in the server, and voice export.
The real training is mocked by a tiny fake trainer script; runs on Linux without a GPU."""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import textwrap
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TMPROOT = Path(tempfile.mkdtemp(prefix="pv-train-test-"))
os.environ["VCS_DATA"] = str(TMPROOT / "appdata")
os.environ["VCS_SKIP_UPDATE"] = "1"

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import seedvc_engine as se  # noqa: E402
import voice_trainer as trainer  # noqa: E402
import updater  # noqa: E402

results: list[tuple[bool, str, str]] = []
SR = 22050
rng = np.random.default_rng(7)


def ok(name, cond, detail=""):
    results.append((bool(cond), name, str(detail)[:300]))
    print(("OK  " if cond else "FAIL"), name, "-", str(detail)[:300])
    return bool(cond)


GPU_2070S = {"present": True, "gpus": [{"name": "NVIDIA GeForce RTX 2070 SUPER", "driver": "566.36", "memory_mb": 8192, "compute_cap": 7.5}], "error": None}
GPU_TWO = {"present": True, "gpus": [{"name": "NVIDIA GeForce GTX 1060", "driver": "566.36", "memory_mb": 6144, "compute_cap": 6.1},
                                     {"name": "NVIDIA GeForce RTX 3090", "driver": "566.36", "memory_mb": 24576, "compute_cap": 8.6}], "error": None}
NO_GPU = {"present": False, "gpus": [], "error": "nvidia-smi not found"}


def speech(sec, f=150.0, pause=0.35, noise=0.002):
    parts, tot = [], 0.0
    while tot < sec:
        n = min(1.8, sec - tot)
        tt = np.arange(int(n * SR)) / SR
        ph = 2 * np.pi * np.cumsum(f * (1 + 0.1 * np.sin(2 * np.pi * 0.9 * tt))) / SR
        v = (0.22 * np.sin(ph) + 0.08 * np.sin(2 * ph)) * (0.5 + 0.5 * np.abs(np.sin(2 * np.pi * 2.2 * tt)))
        parts += [(v + rng.normal(0, noise, len(tt))).astype(np.float32), rng.normal(0, noise / 2, int(pause * SR)).astype(np.float32)]
        tot += n + pause
    return np.concatenate(parts)[: int(sec * SR)]


def wav(path: Path, y, sr=SR):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y, sr, subtype="PCM_16")
    return path


# ------------------------------------------------------------------ dataset preparation
def test_dataset():
    y = speech(70.0)
    cuts = trainer.split_utterances(y)
    lens = [(b - a) / SR for a, b in cuts]
    ok("dataset: 70 s of speech -> 3-10 s utterances", cuts and all(2.99 <= d <= 10.01 for d in lens), lens)
    ok("dataset: utterances cover most of the speech", sum(lens) > 0.8 * 70 * (1.8 / 2.15), sum(lens))
    long_run = speech(25.0, pause=0.0)
    lens2 = [(b - a) / SR for a, b in trainer.split_utterances(long_run)]
    ok("dataset: speech without pauses is still cut to <= 10 s", lens2 and max(lens2) <= 10.01, lens2)

    d = TMPROOT / "ds1"
    src1 = wav(TMPROOT / "src" / "a.wav", y)
    clipped = np.clip(speech(12.0) * 8, -1, 1)
    src2 = wav(TMPROOT / "src" / "clip.wav", clipped)
    noisy = speech(12.0) + rng.normal(0, 0.06, int(12 * SR)).astype(np.float32)
    src3 = wav(TMPROOT / "src" / "noisy.wav", noisy)
    src44 = wav(TMPROOT / "src" / "hi.wav", speech(8.0)[:: 1], 44100)  # different rate -> resampled
    rpt = trainer.prepare_dataset([src1, src2, src3, src44, TMPROOT / "missing.wav"], d)
    files = sorted(d.glob("*.wav"))
    infos = [sf.info(str(p)) for p in files]
    ok("dataset: files written at 22.05 kHz mono", files and all(i.samplerate == 22050 and i.channels == 1 for i in infos), [(i.samplerate, i.channels) for i in infos][:3])
    ok("dataset: every file 3-10 s", all(2.99 <= i.duration <= 10.05 for i in infos), [round(i.duration, 2) for i in infos])
    ok("dataset: clipped pieces dropped", rpt["dropped"]["clipped"] >= 1, rpt["dropped"])
    ok("dataset: noisy pieces dropped", rpt["dropped"]["noisy"] >= 1, rpt["dropped"])
    ok("dataset: unreadable file reported, not fatal", any(w["code"] == "unreadable" for w in rpt["warnings"]) and rpt["ok"], rpt["warnings"])
    ok("dataset: over 1 minute -> no 'short' warning", not any(w["code"] == "short" for w in rpt["warnings"]) and rpt["seconds"] >= 60, rpt)
    peaks = [float(np.max(np.abs(sf.read(str(p))[0]))) for p in files]
    ok("dataset: normalised, never clipped", max(peaks) <= 0.96, max(peaks))
    rpt2 = trainer.prepare_dataset([wav(TMPROOT / "src" / "short.wav", speech(25.0))], TMPROOT / "ds2")
    ok("dataset: under 1 minute -> warning but still ok", rpt2["ok"] and any(w["code"] == "short" for w in rpt2["warnings"]), rpt2)
    rpt3 = trainer.prepare_dataset([wav(TMPROOT / "src" / "tiny.wav", speech(3.5))], TMPROOT / "ds3")
    ok("dataset: almost no speech -> not ok with a clear message", not rpt3["ok"] and rpt3["warnings"][0]["code"] == "too_little", rpt3)
    rpt4 = trainer.prepare_dataset([src1], TMPROOT / "ds4", max_total_s=20.0)
    ok("dataset: total capped (10 min in the app), rest left out", rpt4["seconds"] <= 20.0 and rpt4["dropped"]["over_limit"] >= 1, rpt4)
    (d / "stale.wav").write_bytes(b"x")
    trainer.prepare_dataset([src1], d)
    ok("dataset: folder rebuilt from scratch each run", not (d / "stale.wav").exists())
    real = Path("/workspace/joshua-graham-clips/best_single_take_JoshuaGraham.wav")
    if real.exists():
        r = trainer.prepare_dataset([real], TMPROOT / "ds-joshua")
        ok("dataset: real Joshua Graham clip -> clean pieces, short warning", r["ok"] and r["utterances"] >= 2 and any(w["code"] == "short" for w in r["warnings"]), r)


# ------------------------------------------------------------------ checkpoint selection
def write_model(d: Path, use=True, commit=None, base=None, size=4096):
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.pth").write_bytes(b"\0" * size)
    (d / "model.json").write_text(json.dumps({"use": use, "steps": 600, "created": time.time(), "seconds": 80,
                                              "commit": commit or se.SEEDVC_COMMIT, "base": base or trainer.base_model_name()}))


def test_checkpoint_selection():
    d = TMPROOT / "models" / "v1"
    ok("checkpoint: no model -> base", trainer.select_checkpoint(d) is None)
    write_model(d)
    ok("checkpoint: trained + toggle on -> fine-tuned file", trainer.select_checkpoint(d) == d / "model.pth")
    write_model(d, use=False)
    ok("checkpoint: toggle off -> base", trainer.select_checkpoint(d) is None)
    write_model(d, commit="0" * 40)
    ok("checkpoint: trained for another Seed-VC commit -> base", trainer.select_checkpoint(d) is None)
    write_model(d, base="other.pth")
    ok("checkpoint: trained from another base model -> base", trainer.select_checkpoint(d) is None)
    write_model(d, size=10)
    ok("checkpoint: truncated file -> base", trainer.select_checkpoint(d) is None)
    write_model(d)
    (d / "model.json").write_text("{broken")
    ok("checkpoint: corrupt model.json -> base", trainer.select_checkpoint(d) is None)
    ok("checkpoint: base model name is the installed DiT file", trainer.base_model_name() == "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth")


# ------------------------------------------------------------------ job manager with a fake trainer
FAKE_TRAINER = textwrap.dedent('''
    import argparse, json, os, sys, time
    p = argparse.ArgumentParser()
    for a in ["--src", "--hf-cache", "--dataset", "--run-dir", "--out", "--precision", "--device", "--stop-file"]:
        p.add_argument(a)
    for a in ["--steps", "--batch-size", "--accum", "--save-every"]:
        p.add_argument(a, type=int)
    p.add_argument("--allow-cpu", action="store_true")
    a = p.parse_args()
    mode = os.environ.get("FAKE_TRAIN_MODE", "ok")
    with open(os.path.join(os.path.dirname(a.run_dir), "calls.jsonl"), "a") as f:
        f.write(json.dumps({"batch": a.batch_size, "accum": a.accum, "device": a.device, "steps": a.steps,
                            "cvd": os.environ.get("CUDA_VISIBLE_DEVICES"), "precision": a.precision}) + "\\n")
    def emit(o):
        print(json.dumps(o), flush=True)
    print("library noise on stdout", flush=True)
    sys.stderr.write("stderr noise\\n")
    os.makedirs(a.run_dir, exist_ok=True)
    start = 0
    for n in os.listdir(a.run_dir):
        if n.startswith("ckpt_step_"):
            start = max(start, int(n.split("_")[-1].split(".")[0]))
    emit({"event": "loading", "what": "Seed-VC model"})
    if mode == "fatal":
        emit({"event": "fatal", "error": "RuntimeError: CUDA error: no kernel image"}); sys.exit(2)
    if mode == "crash":
        sys.exit(1)
    emit({"event": "ready", "device": "cuda:0", "gpu": "Fake RTX", "precision": "fp16", "utterances": 5,
          "resume_step": start, "batch_size": a.batch_size, "accum": a.accum})
    if mode == "oom" or (mode == "oom2" and a.batch_size > 1):
        emit({"event": "oom", "step": start, "error": "OutOfMemoryError: CUDA out of memory"}); sys.exit(3)
    step = start
    while step < a.steps:
        if a.stop_file and os.path.exists(a.stop_file):
            open(os.path.join(a.run_dir, "ckpt_step_%06d.pth" % step), "w").write("ck")
            emit({"event": "cancelled", "step": step}); sys.exit(4)
        step += 1
        emit({"event": "progress", "step": step, "total": a.steps, "loss": 0.5, "sec_per_step": 0.01, "vram_peak_mb": 3100})
        if a.save_every and step % a.save_every == 0:
            open(os.path.join(a.run_dir, "ckpt_step_%06d.pth" % step), "w").write("ck")
        time.sleep(float(os.environ.get("FAKE_STEP_S", "0")))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "wb").write(b"\\0" * 5000)
    emit({"event": "done", "out": a.out, "steps": step})
''')


class FakeInstaller:
    def __init__(self, installed=True, status="ready"):
        self.installed, self.state = installed, {"status": status}

    def is_installed(self):
        return self.installed


class FakeWorkerObj:
    def __init__(self):
        self.stopped = 0; self.status = "ready"; self.launch = None

    def stop(self):
        self.stopped += 1; self.status = "stopped"

    def public(self):
        return {"status": self.status}


class PyPaths(se.Paths):
    """Paths whose "Seed-VC venv" python is this Python (the fake trainer needs only the standard library)."""
    @property
    def venv_python(self) -> Path:
        return Path(sys.executable)


def make_engines(base: Path, gpu=GPU_2070S, installed=True):
    app = base / "app"
    app.mkdir(parents=True, exist_ok=True)
    (app / "seedvc_train.py").write_text(FAKE_TRAINER)
    p = PyPaths(base / "data", app)
    return se.EngineManager(p, installer=FakeInstaller(installed), worker=FakeWorkerObj(), detect=lambda: gpu)


def make_voice(voices: Path, vid: str, sec=70.0):
    d = voices / vid
    wav(d / "ref.wav", speech(sec))
    (d / "meta.json").write_text(json.dumps({"id": vid, "name": "Joshua", "created": "2026-12-03T00:00:00+00:00",
                                             "source": "upload", "duration": sec, "source_duration": sec, "trimmed": False}))
    return d


def wait_idle(tm, timeout=60):
    t0 = time.time()
    while tm.busy() and time.time() - t0 < timeout:
        time.sleep(0.05)
    tm.join(5)


def calls(tm, vid):
    p = tm.tdir(vid) / "calls.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def test_jobs():
    base = TMPROOT / "jobs"
    em = make_engines(base)
    voices = base / "data" / "voices"
    vid = "aaaaaaaaaaaa"
    make_voice(voices, vid)
    tm = trainer.TrainingManager(base / "data", em, voices)
    ok("jobs: available with an 8 GB NVIDIA GPU and Seed-VC installed", tm.availability()["ok"], tm.availability())
    t = em.tier()
    ok("jobs: RTX 2070 Super -> 8 GB tier, fp16 (no bf16), batch 1 x 2", t["key"] == "medium" and t["train_precision"] == "fp16" and t["precision"] == "fp16"
       and t["train_batch"] == 1 and t["train_accum"] == 2, t)

    os.environ["FAKE_TRAIN_MODE"] = "ok"
    tm.start(vid, "quick")
    wait_idle(tm)
    st = tm.public(vid)
    ok("jobs: finished -> done, step = total", st["status"] == "done" and st["step"] == 300 == st["total"], {k: st[k] for k in ("status", "step", "total", "message", "error")})
    m = tm.model_info(vid)
    ok("jobs: model saved under data/models/finetuned/<voice>/ with use = on", m and m["use"] and m["compatible"] and (base / "data" / "models" / "finetuned" / vid / "model.pth").exists(), m)
    ok("jobs: trained model is picked for the voice", tm.active_checkpoint(vid) == base / "data" / "models" / "finetuned" / vid / "model.pth")
    ok("jobs: resume checkpoints and dataset cleaned up after success", not (tm.tdir(vid) / "run").exists() and not (tm.tdir(vid) / "dataset").exists())
    ok("jobs: dataset report kept for the UI", st["dataset"] and st["dataset"]["utterances"] > 0, st["dataset"])
    c = calls(tm, vid)
    ok("jobs: trainer launched with tier batch/accum, fp16, chosen GPU only", c and c[-1]["batch"] == 1 and c[-1]["accum"] == 2 and c[-1]["precision"] == "fp16"
       and c[-1]["cvd"] == "0" and c[-1]["device"] == "cuda", c)
    ok("jobs: the warm worker is stopped to free VRAM before training", em.worker.stopped >= 1)
    ok("jobs: trainer stderr goes to train.log", "stderr noise" in (tm.tdir(vid) / "train.log").read_text())
    ok("jobs: state saved to disk", json.loads((tm.tdir(vid) / "state.json").read_text())["status"] == "done")

    # toggle / delete
    tm.set_use(vid, False)
    ok("jobs: toggle off -> base model", tm.active_checkpoint(vid) is None and tm.model_info(vid)["use"] is False)
    tm.set_use(vid, True)
    ok("jobs: toggle on again -> trained", tm.active_checkpoint(vid) is not None)

    # OOM: batch 2 fails -> retried with batch 1 (accumulation doubled) -> done
    em.settings.update({"tier": "large"})
    os.environ["FAKE_TRAIN_MODE"] = "oom2"
    tm.start(vid, "quick")
    wait_idle(tm)
    c = calls(tm, vid)[-2:]
    st = tm.public(vid)
    ok("jobs: out of memory -> retry with half the batch, same effective batch", st["status"] == "done" and c[0]["batch"] == 2 and c[1]["batch"] == 1
       and c[0]["batch"] * c[0]["accum"] == c[1]["batch"] * c[1]["accum"], (st["status"], c))
    em.settings.update({"tier": "auto"})
    os.environ["FAKE_TRAIN_MODE"] = "oom"
    tm.start(vid, "quick")
    wait_idle(tm)
    st = tm.public(vid)
    ok("jobs: out of memory at batch 1 -> clear error, base model kept", st["status"] == "error" and "memory" in st["message"].lower() and tm.model_info(vid), st["message"])

    os.environ["FAKE_TRAIN_MODE"] = "fatal"
    tm.start(vid, "quick")
    wait_idle(tm)
    st = tm.public(vid)
    ok("jobs: trainer failure -> error with the reason, base model still works", st["status"] == "error" and "no kernel image" in st["message"] and "base model" in st["message"], st["message"])
    os.environ["FAKE_TRAIN_MODE"] = "crash"
    tm.start(vid, "quick")
    wait_idle(tm)
    ok("jobs: trainer crash (no JSON) -> error, not stuck", tm.public(vid)["status"] == "error" and tm.busy() is None)

    # cancel + resume
    os.environ["FAKE_TRAIN_MODE"] = "ok"
    os.environ["FAKE_STEP_S"] = "0.02"
    tm.start(vid, "quick")
    t0 = time.time()
    while tm.public(vid)["status"] != "running" and time.time() - t0 < 20:
        time.sleep(0.05)
    while tm.public(vid)["step"] < 5 and time.time() - t0 < 20:
        time.sleep(0.02)
    try:
        tm.start("bbbbbbbbbbbb", "quick"); raised = False
    except RuntimeError as e:
        raised = "Another voice" in str(e)
    ok("jobs: only one job at a time", raised)
    tm.cancel(vid)
    wait_idle(tm)
    st = tm.public(vid)
    ok("jobs: cancel -> cancelled, progress saved (resumable)", st["status"] == "cancelled" and st["resumable"] and 0 < st["step"] < 300, {k: st[k] for k in ("status", "step", "resumable")})
    stopped_at = st["step"]
    os.environ["FAKE_STEP_S"] = "0"
    tm.start(vid, "quick", resume=True)
    wait_idle(tm)
    st = tm.public(vid)
    ok("jobs: resume continues from the checkpoint and finishes", st["status"] == "done", st["status"])
    # app restart while running
    tm._set(vid, status="running", step=120, total=300)
    (tm.tdir(vid) / "run").mkdir(parents=True, exist_ok=True)
    (tm.tdir(vid) / "run" / "ckpt_step_000100.pth").write_text("ck")
    tm2 = trainer.TrainingManager(base / "data", em, voices)
    st = tm2.public(vid)
    ok("jobs: after an app restart a running job shows as interrupted + resumable", st["status"] == "interrupted" and st["resumable"] and "Resume" in st["message"], st["message"])
    tm2.discard_progress(vid)
    ok("jobs: discard progress removes the resume checkpoint", not tm2.public(vid)["resumable"])
    ok("jobs: stopped-at step was mid-run", 0 < stopped_at < 300, stopped_at)

    # extra clips
    cpath = wav(TMPROOT / "clipup.wav", speech(30.0, 170))
    clip = tm2.add_clip(vid, cpath, "extra.wav")
    ok("jobs: extra clip stored under data/training/<voice>/clips", (tm2.clips_dir(vid) / f"{clip['id']}.wav").exists() and tm2.list_clips(vid)[0]["seconds"] == 30.0)
    ok("jobs: dataset sources = reference + clips", len(tm2.sources(vid)) == 2)
    ok("jobs: delete clip", tm2.delete_clip(vid, clip["id"]) and not tm2.list_clips(vid))
    ok("jobs: delete clip refuses odd ids", not tm2.delete_clip(vid, "../x"))

    # not enough speech
    v2 = "cccccccccccc"
    make_voice(voices, v2, sec=3.0)
    tm2.start(v2, "quick")
    wait_idle(tm2)
    st = tm2.public(v2)
    ok("jobs: too little clean speech -> error before any GPU work", st["status"] == "error" and "clean speech" in st["message"] and not calls(tm2, v2), st["message"])

    # forget (voice deleted)
    tm2.forget(vid)
    ok("jobs: deleting the voice removes its training data and trained model", not tm2.tdir(vid).exists() and not tm2.mdir(vid).exists())
    ok("jobs: delete trained model", (write_model(tm2.mdir(v2)) or True) and tm2.delete_model(v2) and tm2.model_info(v2) is None)

    # availability
    em_none = make_engines(TMPROOT / "jobs-nogpu", gpu=NO_GPU)
    ok("jobs: no NVIDIA GPU -> unavailable with a plain reason", "NVIDIA" in trainer.TrainingManager(TMPROOT / "jobs-nogpu" / "data", em_none, voices).availability()["reason"])
    em_ni = make_engines(TMPROOT / "jobs-noinst", installed=False)
    r = trainer.TrainingManager(TMPROOT / "jobs-noinst" / "data", em_ni, voices).availability()
    ok("jobs: Seed-VC not installed -> unavailable", not r["ok"] and "install" in r["reason"].lower(), r)
    em.settings.update({"device": "cpu"})
    r = tm2.availability()
    ok("jobs: device set to CPU -> training unavailable", not r["ok"] and "CPU" in r["reason"], r)
    em.settings.update({"device": "auto"})
    try:
        tm2.start(v2, "forever"); raised = False
    except ValueError:
        raised = True
    ok("jobs: unknown training length refused", raised)
    os.environ.pop("FAKE_TRAIN_MODE", None)


# ------------------------------------------------------------------ device + tiers
def test_devices():
    ch = se.device_choices(GPU_TWO)
    ok("devices: Auto + every GPU + CPU listed", [c["id"] for c in ch] == ["auto", "cuda:0", "cuda:1", "cpu"], [c["id"] for c in ch])
    ok("devices: label has name, VRAM and compute capability", "RTX 3090" in ch[2]["label"] and "24 GB" in ch[2]["label"] and "8.6" in ch[2]["label"], ch[2]["label"])
    ok("devices: auto picks the card with the most VRAM", se.pick_device("auto", GPU_TWO)["index"] == 1)
    ok("devices: explicit GPU index honoured", se.pick_device("cuda:0", GPU_TWO)["index"] == 0)
    p = se.pick_device("cuda:5", GPU_TWO)
    ok("devices: missing GPU index -> best GPU with a note", p["index"] == 1 and p["note"], p)
    ok("devices: CPU choice hides every GPU from the worker", se.launch_env(se.pick_device("cpu", GPU_TWO)) == ({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": ""}, "cpu"))
    env, dev = se.launch_env(se.pick_device("cuda:1", GPU_TWO))
    ok("devices: chosen GPU is the only one the worker sees (PCI order = nvidia-smi order)", env == {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "1"} and dev == "cuda")
    p = se.pick_device("auto", {"present": False, "gpus": [], "error": "boom"})
    ok("devices: detection failure -> auto, never raises", p["device"] == "auto" and se.launch_env(p)[1] == "auto")
    ok("devices: tiers by VRAM", [se.gpu_tier(g) for g in ({"memory_mb": 4096}, {"memory_mb": 6144}, {"memory_mb": 8192}, {"memory_mb": 12288}, None)]
       == ["small", "small", "medium", "large", "cpu"])
    ok("devices: precision fp16 on Turing, bf16 only for training on Ampere+, fp32 on Pascal",
       se.precision_for({"compute_cap": 7.5}) == "fp16" and se.precision_for({"compute_cap": 7.5}, "train") == "fp16"
       and se.precision_for({"compute_cap": 8.6}) == "fp16" and se.precision_for({"compute_cap": 8.6}, "train") == "bf16"
       and se.precision_for({"compute_cap": 6.1}) == "fp32")
    vs = se.VoiceSettings(TMPROOT / "vs" / "voice-settings.json")
    vs.update({"device": "cuda:1", "tier": "small", "live_ref": "medium"})
    ok("devices: device / tier / reference length persist in voice-settings.json",
       json.loads((TMPROOT / "vs" / "voice-settings.json").read_text())["device"] == "cuda:1" and vs.get()["tier"] == "small" and vs.get()["live_ref"] == "medium")
    for bad in ({"device": "gpu0"}, {"tier": "huge"}, {"live_ref": "long"}):
        try:
            vs.update(bad); raised = False
        except ValueError:
            raised = True
        ok(f"devices: invalid {list(bad)[0]} refused", raised)
    (TMPROOT / "vs" / "voice-settings.json").write_text(json.dumps({"device": "cuda:../x", "tier": 5}))
    ok("devices: corrupt settings fall back to defaults", se.VoiceSettings(TMPROOT / "vs" / "voice-settings.json").get()["device"] == "auto")

    # manager applies the device to the worker and restarts it on change
    class W:
        def __init__(self): self.status = "ready"; self.stops = 0; self.calls = []; self.launch = None
        def stop(self): self.stops += 1; self.status = "stopped"
        def start(self): self.status = "ready"; return {"event": "ready"}
        def convert(self, s, t, o, params, timeout=0): self.calls.append(dict(params)); return {"ok": True}
        def public(self): return {}
    w = W()
    em = se.EngineManager(se.Paths(TMPROOT / "em", ROOT), installer=FakeInstaller(), worker=w, detect=lambda: GPU_TWO)
    em.apply_device()
    ok("devices: worker launch env set from the setting", w.launch["env"]["CUDA_VISIBLE_DEVICES"] == "1" and w.launch["precision"] == "fp16" and w.stops == 0, w.launch)
    w.status = "ready"
    em.settings.update({"device": "cuda:0"})
    em.apply_device()
    ok("devices: changing the device restarts the worker, Pascal card -> fp32", w.stops == 1 and w.launch["env"]["CUDA_VISIBLE_DEVICES"] == "0" and w.launch["precision"] == "fp32", w.launch)
    em.apply_device()
    ok("devices: same device -> no restart", w.stops == 1)
    em.settings.update({"device": "auto", "live_ref": "short"})
    em.convert("a.wav", "r.wav", "o.wav", purpose="live", checkpoint="/x/model.pth")
    ok("devices: live uses the chosen reference length and passes the trained checkpoint", w.calls[-1]["max_ref_s"] == 6.0 and w.calls[-1]["checkpoint"] == "/x/model.pth", w.calls[-1])
    em.convert("a.wav", "r.wav", "o.wav", purpose="test")
    ok("devices: test clips keep the full reference, base model when no checkpoint", w.calls[-1]["max_ref_s"] == se.TEST_PARAMS["max_ref_s"] and "checkpoint" not in w.calls[-1], w.calls[-1])
    em.settings.update({"live_ref": "full"})
    em.convert("a.wav", "r.wav", "o.wav", purpose="live")
    ok("devices: default reference length unchanged from 1.3.0 (15 s)", w.calls[-1]["max_ref_s"] == 15.0)

    # real Worker command line (popen captured)
    seen = {}

    class P:
        def __init__(self, cmd, **kw):
            seen["cmd"], seen["env"] = cmd, kw.get("env")
            raise OSError("not starting a real process")
    wk = se.Worker(se.Paths(TMPROOT / "wk", ROOT), popen=P)
    wk.launch = {"env": {"CUDA_VISIBLE_DEVICES": "0", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}, "device": "cuda", "precision": "fp32"}
    try:
        wk.start()
    except se.WorkerError:
        pass
    ok("devices: worker started with --device and the chosen GPU", "--device" in seen["cmd"] and seen["cmd"][seen["cmd"].index("--device") + 1] == "cuda"
       and seen["env"]["CUDA_VISIBLE_DEVICES"] == "0", seen.get("cmd"))
    ok("devices: fp32 precision -> --no-fp16", "--no-fp16" in seen["cmd"])


# ------------------------------------------------------------------ server integration
def test_server():
    from fastapi.testclient import TestClient
    import server
    c = TestClient(server.app)
    E = server.ENGINES

    class FW:
        def __init__(self): self.status = "ready"; self.error = None; self.calls = []; self.launch = None
        def public(self): return {"status": "ready"}
        def start(self): return {"event": "ready"}
        def convert(self, s, t, o, params, timeout=0):
            self.calls.append(dict(params))
            sf.write(o, np.zeros(22050, np.float32) + 0.1, 22050, subtype="PCM_16")
            return {"ok": True, "sr": 22050, "seconds": 0.5, "trained": bool(params.get("checkpoint")),
                    "timings": {"features": 0.05, "diffusion": 0.3, "vocoder": 0.04, "reference": 0.0, "weights": 0.0}}
        def stop(self): self.status = "stopped"
    fw = FW()
    E.installer, E.worker = FakeInstaller(), fw
    E._gpu = GPU_2070S
    E.fails = 0
    server.convert_phrase = lambda audio, target: (np.zeros(16000, np.int16), 16000)
    server.ensure_vc = lambda: None
    vid = "dddddddddddd"
    make_voice(server.VOICES, vid, sec=20.0)
    T = server.TRAINER

    r = c.get("/api/training")
    ok("server: GET /api/training lists voices + availability + presets", r.status_code == 200 and vid in r.json()["voices"] and r.json()["presets"]["standard"] == 600, r.text[:200])
    r = c.get(f"/api/voices/{vid}/training")
    ok("server: GET voice training state", r.status_code == 200 and r.json()["status"] in ("idle", "done", "error"), r.text[:200])
    ok("server: unknown voice -> 404", c.get("/api/voices/eeeeeeeeeeee/training").status_code == 404)
    r = c.post(f"/api/voices/{vid}/training/start", json={"preset": "silly"})
    ok("server: bad preset -> 400", r.status_code == 400, r.text)

    # base model when not trained
    audio = (0.1 * np.sin(2 * np.pi * 150 * np.arange(16000) / 16000)).astype(np.float32)
    pcm, sr, info = server.convert_audio(audio, server.voice_ref(vid), "test", "seedvc")
    ok("server: untrained voice -> base model (no checkpoint sent)", "checkpoint" not in fw.calls[-1] and info["trained"] is False, fw.calls[-1])
    ok("server: per-stage timings reach the readout", info["timings"]["diffusion"] == 0.3, info.get("timings"))
    write_model(T.mdir(vid))
    pcm, sr, info = server.convert_audio(audio, server.voice_ref(vid), "live", "seedvc")
    ok("server: trained voice -> its checkpoint goes to the warm worker", fw.calls[-1].get("checkpoint") == str(T.mdir(vid) / "model.pth") and info["trained"], fw.calls[-1])
    r = c.post(f"/api/voices/{vid}/trained", json={"use": False})
    ok("server: toggle 'Use trained voice' off", r.status_code == 200 and r.json()["model"]["use"] is False)
    server.convert_audio(audio, server.voice_ref(vid), "live", "seedvc")
    ok("server: toggle off -> base model", "checkpoint" not in fw.calls[-1])
    c.post(f"/api/voices/{vid}/trained", json={"use": True})
    v = [x for x in c.get("/api/voices").json()["voices"] if x["id"] == vid][0]
    ok("server: voice list carries the trained chip info", v["trained"] and v["trained"]["use"] and v["training"] is not None, v.get("trained"))
    # busy training -> FreeVC with a notice, Seed-VC untouched
    T.active = vid
    n = len(fw.calls)
    pcm, sr, info = server.convert_audio(audio, server.voice_ref(vid), "live", "seedvc")
    ok("server: while a voice trains, conversion falls back to FreeVC with a plain notice", info["engine"] == "freevc" and "training" in (info["notice"] or "") and len(fw.calls) == n, info.get("notice"))
    T.active = None
    r = c.delete(f"/api/voices/{vid}/trained")
    ok("server: delete trained model", r.status_code == 200 and r.json()["model"] is None and not T.mdir(vid).exists())
    ok("server: delete again -> 404", c.delete(f"/api/voices/{vid}/trained").status_code == 404)

    # clip upload
    buf = io.BytesIO()
    sf.write(buf, speech(12.0), SR, format="WAV", subtype="PCM_16")
    if server.ffmpeg_ok():
        r = c.post(f"/api/voices/{vid}/training/clips", files={"file": ("extra.wav", buf.getvalue(), "audio/wav")})
        ok("server: add training clip", r.status_code == 200 and len(r.json()["clips"]) == 1 and abs(r.json()["clips"][0]["seconds"] - 12.0) < 0.2, r.text[:200])
        cid = r.json()["clips"][0]["id"]
        ok("server: remove training clip", c.delete(f"/api/voices/{vid}/training/clips/{cid}").status_code == 200)
    r = c.post(f"/api/voices/{vid}/training/clips", files={"file": ("x.exe", b"MZ", "application/octet-stream")})
    ok("server: non-audio clip refused", r.status_code in (400, 500), r.status_code)

    # devices endpoint + settings
    r = c.get("/api/devices")
    j = r.json()
    ok("server: GET /api/devices lists GPUs + CPU + tier", r.status_code == 200 and [d["id"] for d in j["devices"]] == ["auto", "cuda:0", "cpu"] and j["tier"]["key"] == "medium", j.get("tier"))
    fw.status = "ready"
    r = c.post("/api/voice-settings", json={"device": "cpu"})
    ok("server: device change saved and worker restarted", r.status_code == 200 and r.json()["device"] == "cpu" and fw.status == "stopped", r.json().get("device"))
    ok("server: bad device -> 400", c.post("/api/voice-settings", json={"device": "tpu"}).status_code == 400)
    c.post("/api/voice-settings", json={"device": "auto", "live_quality": "best", "live_ref": "full"})
    r = c.post("/api/devices/apply-tier")
    ok("server: apply recommended tier settings", r.status_code == 200 and r.json()["live_quality"] == "balanced" and r.json()["live_ref"] == "medium", r.json())

    # deleting a voice removes its training data
    T.add_clip(vid, wav(TMPROOT / "c2.wav", speech(5.0)), "c2")
    write_model(T.mdir(vid))
    r = c.delete(f"/api/voices/{vid}")
    ok("server: deleting a voice removes its clips and trained model", r.status_code == 200 and not T.tdir(vid).exists() and not T.mdir(vid).exists())
    return c, server


# ------------------------------------------------------------------ export voice
def test_export():
    import exporter
    vd = make_voice(TMPROOT / "exp" / "voices", "ffffffffffff", sec=28.0)
    meta = json.loads((vd / "meta.json").read_text())
    meta["name"] = "Joshua Graham / Burned Man"
    out = TMPROOT / "exp" / "out" / "x.zip"
    res = exporter.build_export(meta, vd, out, "1.4.0")
    z = zipfile.ZipFile(out)
    names = z.namelist()
    top = "Joshua_Graham_Burned_Man/"
    ok("export: zip has ref.wav, reference_prepared.wav, README.md, voice.json in one folder",
       sorted(names) == sorted(top + n for n in ("ref.wav", "reference_prepared.wav", "README.md", "voice.json")), names)
    y, sr = sf.read(io.BytesIO(z.read(top + "ref.wav")), dtype="float32")
    info = sf.info(io.BytesIO(z.read(top + "ref.wav")))
    ok("export: ref.wav is mono 24 kHz 16-bit", sr == 24000 and info.channels == 1 and info.subtype == "PCM_16", (sr, info.channels, info.subtype))
    ok("export: ref.wav is 10-20 s", 10.0 <= len(y) / sr <= 20.05, len(y) / sr)
    pk = float(np.max(np.abs(y)))
    ok("export: peak-normalised to about -1 dBFS, no clipping", 0.85 < pk <= 0.8913 + 1e-3 and float(np.mean(np.abs(y) >= 0.999)) == 0, pk)
    m, hop = __import__("refprep").speech_mask(y, sr)
    ok("export: starts on speech (Chatterbox uses the first 10 s)", m[: int(0.5 / 0.02)].any())
    rd = z.read(top + "README.md").decode()
    ok("export: README explains Chatterbox TTS + VC with a code example and tips",
       "audio_prompt_path=\"ref.wav\"" in rd and "target_voice_path=\"ref.wav\"" in rd and "exaggeration" in rd and "cfg_weight" in rd and "10 s" in rd)
    vj = json.loads(z.read(top + "voice.json"))
    ok("export: voice.json has name, source and quality notes", vj["name"] == meta["name"] and vj["source"] == "upload" and vj["quality"] and vj["quality"]["grade"]
       and vj["export"]["ref_wav"]["sample_rate"] == 24000 and vj["seedvc_model"] is None, vj.get("quality"))
    ok("export: no Seed-VC folder unless asked", not any("seedvc/" in n for n in names))
    ok("export: the voice's own files are untouched", (vd / "ref.wav").exists())
    # with a trained model
    mdir = TMPROOT / "exp" / "models" / "ffffffffffff"
    write_model(mdir, size=50000)
    hf = TMPROOT / "exp" / "hf" / "models--Plachta--Seed-VC" / "snapshots" / "x"
    hf.mkdir(parents=True)
    (hf / exporter.SEEDVC_CONFIG).write_text("model_params: {}\n")
    res = exporter.build_export(meta, vd, TMPROOT / "exp" / "out" / "y.zip", "1.4.0", model_dir=mdir, include_model=True,
                                hf_cache=TMPROOT / "exp" / "hf", commit=se.SEEDVC_COMMIT)
    z2 = zipfile.ZipFile(res["path"])
    n2 = z2.namelist()
    ok("export: trained model + model.json + config + README in seedvc/ when asked",
       all(top + "seedvc/" + f in n2 for f in ("model.pth", "model.json", exporter.SEEDVC_CONFIG, "README.md")) and res["included_model"], n2)
    ok("export: seedvc README says it only works in Seed-VC", "ONLY works with Seed-VC" in z2.read(top + "seedvc/README.md").decode())
    ok("export: model stored byte-identical", z2.read(top + "seedvc/model.pth") == (mdir / "model.pth").read_bytes())
    ok("export: voice.json notes the included model", json.loads(z2.read(top + "voice.json"))["export"]["includes_seedvc_model"] is True)
    # short reference -> note
    vs = make_voice(TMPROOT / "exp" / "voices", "eeeeeeeeeeee", sec=7.0)
    r = exporter.build_export({"id": "eeeeeeeeeeee", "name": "Short"}, vs, TMPROOT / "exp" / "out" / "s.zip", "1.4.0")
    ok("export: under 10 s of speech -> note in the result", r["ref"]["notes"] and r["ref"]["seconds"] < 10, r["ref"])
    ok("export: safe file names", exporter.safe_name("..\\a/b:c*?") == "abc" and exporter.safe_name("") == "voice")


def test_export_server(c, server):
    vid = "abcabcabcabc"
    make_voice(server.VOICES, vid, sec=22.0)
    folder = TMPROOT / "dl"
    folder.mkdir()
    r = c.post(f"/api/voices/{vid}/export", json={"folder": str(folder)})
    j = r.json()
    ok("export server: zip written to the chosen folder", r.status_code == 200 and Path(j["path"]).parent == folder and Path(j["path"]).exists(), r.text[:200])
    r2 = c.get(j["url"])
    ok("export server: offered as a download", r2.status_code == 200 and r2.headers["content-type"] == "application/zip" and "attachment" in r2.headers.get("content-disposition", ""), r2.headers)
    ok("export server: unknown export -> 404", c.get("/api/exports/evil.zip").status_code == 404)
    ok("export server: missing folder -> 400", c.post(f"/api/voices/{vid}/export", json={"folder": str(TMPROOT / "nope")}).status_code == 400)
    ok("export server: include model without a trained model -> 400", c.post(f"/api/voices/{vid}/export", json={"folder": str(folder), "include_model": True}).status_code == 400)
    ok("export server: default folder offered", c.get("/api/export/folder").json()["folder"])


# ------------------------------------------------------------------ release / updater safety
def test_release():
    rels = [rel for _, rel in updater.iter_shippable(ROOT)]
    for f in ("seedvc_train.py", "voice_trainer.py", "exporter.py", "seedvc_worker.py", "seedvc_engine.py"):
        ok(f"release: {f} ships via the updater", f in rels)
    ok("release: nothing under data/, models/ or venv/ ships", not any(r.split("/")[0] in ("data", "venv", "models") for r in rels))
    ok("release: tests are not shipped", not any(r.startswith("tests/") for r in rels))
    ok("release: every shipped file has an allowed extension", all(Path(r).suffix.lower() in updater.ALLOWED_EXTS for r in rels))
    for f in ("run.bat", "create-shortcut.bat", "build.bat"):
        ok(f"release: {f} ASCII-only", all(x < 128 for x in (ROOT / f).read_bytes()))
    src = (ROOT / "seedvc_train.py").read_text()
    ok("release: trainer never uses os.execv", "execv" not in src and "execv" not in (ROOT / "voice_trainer.py").read_text())
    ok("release: trainer launched with CREATE_NO_WINDOW", "_popen_kw()" in (ROOT / "voice_trainer.py").read_text())
    ok("release: training files pinned with sha256", all(f["revision"] and (f["sha256"] or f["size"] < 10000) for f in se.TRAIN_HF_FILES))
    ok("release: trained models loaded with weights_only=True", "weights_only=True" in (ROOT / "seedvc_worker.py").read_text())
    # Coqui TTS depends on the pip package "trainer"; an app module of that name would shadow it and break XTTS/FreeVC
    tops = {Path(r).stem for r in rels if "/" not in r and r.endswith(".py")}
    ok("release: no app module shadows a TTS dependency (trainer, coqpit, TTS)", not tops & {"trainer", "coqpit", "TTS", "torch"}, tops & {"trainer", "coqpit", "TTS", "torch"})
    import subprocess as _sp
    r = _sp.run([sys.executable, "-c", "import sys; sys.path.insert(0, '.'); import server, trainer, TTS.api; print(trainer.__file__)"],
                cwd=ROOT, capture_output=True, text=True, timeout=600, env={**os.environ, "VCS_DATA": str(TMPROOT / "imp-data")})
    ok("release: server imports alongside the real Coqui trainer package and TTS.api", r.returncode == 0 and "site-packages" in r.stdout, (r.stdout + r.stderr)[-400:])


def main():
    tests = [test_dataset, test_checkpoint_selection, test_jobs, test_devices, test_server, test_export, test_release]
    srv = None
    for t in tests:
        try:
            r = t()
            if t is test_server:
                srv = r
                test_export_server(*srv)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            ok(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
    passed = sum(1 for r in results if r[0])
    print(f"\n{passed}/{len(results)} training tests passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
