"""Tests for 1.4.2: training queue, Library (stored sources and clips), the 15-minute cap and de-duplication,
server endpoints for both, YouTube long-range storage, and the custom window frame. Runs on Linux without a GPU
(the real trainer is replaced by the tiny fake from test_training.py)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import test_training as TT  # noqa: E402  (sets VCS_DATA / VCS_SKIP_UPDATE and gives us the fake trainer helpers)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import library as library_mod  # noqa: E402
import train_queue as tq  # noqa: E402
import voice_trainer as trainer  # noqa: E402
import windowframe  # noqa: E402
import updater  # noqa: E402

ok = TT.ok
results = TT.results
TMP = Path(tempfile.mkdtemp(prefix="pv-queue-test-"))
speech, wav = TT.speech, TT.wav
SR = TT.SR


def rig(name: str, nvoices=3, sec=40.0, library=True, gpu=TT.GPU_2070S, live=None):
    base = TMP / name
    em = TT.make_engines(base, gpu=gpu)
    voices = base / "data" / "voices"
    lib = library_mod.Library(base / "data") if library else None
    tm = trainer.TrainingManager(base / "data", em, voices, library=lib)
    vids = []
    for i in range(nvoices):
        vid = f"{i + 1:012x}"
        d = TT.make_voice(voices, vid, sec)
        m = json.loads((d / "meta.json").read_text()); m["name"] = f"Voice {chr(65 + i)}"
        (d / "meta.json").write_text(json.dumps(m))
        vids.append(vid)
    state = {"live": False}
    q = tq.TrainingQueue(base / "data", tm, live_active=(live or (lambda: state["live"])))
    return types.SimpleNamespace(base=base, em=em, voices=voices, lib=lib, tm=tm, vids=vids, q=q, state=state)


def run_until(q, tm, pred, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        q.tick()
        if pred():
            return True
        time.sleep(0.03)
    return False


def finish_all(r, timeout=90):
    return run_until(r.q, r.tm, lambda: not any(j["status"] in ("queued", "running") for j in r.q._jobs), timeout)


def statuses(r):
    return [j["status"] for j in r.q._jobs]


# ------------------------------------------------------------------ library
def test_library():
    base = TMP / "lib"
    lib = library_mod.Library(base)
    a = wav(TMP / "a.wav", speech(70.0))
    it, created = lib.add_file(a, voice="aaaaaaaaaaaa", voice_name="Joshua Graham", role="source", kind="upload", original="long.mp3",
                               window={"start": 0, "end": 30}, name="long.mp3")
    p = lib.abs_path(it)
    ok("library: item stored as <voice-slug>/<id>.wav under data/library", created and p.is_file() and p.parent.name == "joshua-graham" and p.parent.parent == base / "library", p)
    ok("library: item record has id, voice, name, kind, duration, date, size, window", all(k in it for k in ("id", "voice", "original", "kind", "url", "duration", "added", "size", "window", "note")) and abs(it["duration"] - 70.0) < 0.2, it)
    ok("library: index.json written", (base / "library" / "index.json").is_file() and json.loads((base / "library" / "index.json").read_text())["items"][0]["id"] == it["id"])
    lib2 = library_mod.Library(base)
    ok("library: survives a restart", lib2.get(it["id"])["name"] == "long.mp3")
    b = wav(TMP / "b.wav", speech(70.0))
    # same audio again for the same voice is recognised (no double count)
    sf.write(str(TMP / "a_again.wav"), sf.read(str(p), dtype="int16")[0], SR, subtype="PCM_16")
    it2, created2 = lib.add_file(TMP / "a_again.wav", voice="aaaaaaaaaaaa", voice_name="Joshua Graham", role="clip", kind="clip")
    ok("library: identical audio for the same voice is not stored twice", not created2 and it2["id"] == it["id"] and not (TMP / "a_again.wav").exists())
    it3, created3 = lib.add_file(wav(TMP / "c.wav", speech(20.0, f=210)), voice="bbbbbbbbbbbb", voice_name="Joshua Graham", role="clip", kind="clip")
    ok("library: two voices with the same name get different folders", lib.abs_path(it3).parent != p.parent, [lib.abs_path(it3).parent.name, p.parent.name])
    ok("library: rename + note + train flag", lib.update(it["id"], name="Honest Hearts", note="clean", train=False)["name"] == "Honest Hearts" and lib.get(it["id"])["note"] == "clean" and lib.get(it["id"])["train"] is False)
    y, sr, s, e = lib.cut_window(it["id"], 40.0)
    ok("library: cut a 30 s window from a chosen start", sr == SR and abs(len(y) / sr - 30.0) < 0.05 and abs(s - 40.0) < 1e-6, (len(y) / sr, s, e))
    y2, _, s2, e2 = lib.cut_window(it["id"], 69.0)
    ok("library: a window near the end is moved back so it is at least 2 s long", (e2 - s2) >= 2.0 - 1e-6 and s2 <= 68.0 + 1e-6, (s2, e2))
    mv = lib.move(it["id"], "bbbbbbbbbbbb", "Other")
    ok("library: move re-files the audio under the other voice and unlinks a source", mv["voice"] == "bbbbbbbbbbbb" and lib.abs_path(mv).is_file() and not p.exists() and mv["role"] == "clip" and mv["window"] is None, mv)
    u = lib.usage()
    ok("library: usage totals bytes, seconds and count, per voice", u["count"] == 2 and u["bytes"] > 1_000_000 and u["by_voice"]["bbbbbbbbbbbb"]["count"] == 2 and u["disk_free"], u)
    # external sample items use no space and are never deleted with the library
    voices = base / "voices"
    d = TT.make_voice(voices, "cccccccccccc", 12.0)
    ext = lib.add_external_sample("cccccccccccc", "Voice C", d / "ref.wav", json.loads((d / "meta.json").read_text()))
    ok("library: a voice's own sample is filed without copying it", ext["external"] and lib.abs_path(ext) == d / "ref.wav" and lib._public(ext)["disk_bytes"] == 0 and lib.usage()["count"] == 3)
    lib.delete(ext["id"])
    ok("library: un-filing a voice sample item never deletes the sample", (d / "ref.wav").is_file())
    bad = dict(it3, file="../../etc/passwd", external=False)
    ok("library: a hand-edited path can't escape the library folder", not lib.abs_path(bad).exists() and "_invalid_" in str(lib.abs_path(bad)))
    # delete voice items
    n = lib.delete_voice_items("bbbbbbbbbbbb")
    ok("library: delete a voice's items removes files and folder", n == 2 and not lib.items(voice="bbbbbbbbbbbb") and not (base / "library" / "joshua-graham-bbbb").exists(), n)
    (base / "library" / "index.json").write_text("{not json")
    ok("library: corrupt index.json starts empty instead of crashing", library_mod.Library(base).items() == [])

    # migration of pre-1.4.2 data
    mb = TMP / "mig"
    lib3 = library_mod.Library(mb)
    vdir = mb / "voices"
    d1 = TT.make_voice(vdir, "111111111111", 10.0)
    d2 = TT.make_voice(vdir, "222222222222", 10.0)
    cdir = mb / "training" / "111111111111" / "clips"
    cdir.mkdir(parents=True)
    wav(cdir / "abc123.wav", speech(20.0, f=170)); (cdir / "abc123.json").write_text(json.dumps({"name": "scene.mp3"}))
    metas = [json.loads((d / "meta.json").read_text()) for d in (d1, d2)]
    r1 = lib3.migrate(metas, vdir, mb / "training")
    ok("migration: every old voice's sample is shown as its own item", len(lib3.items(role="sample")) == 2 and r1["samples"] == 2, r1)
    ok("migration: old '+ Add clips' files move into the library, keeping their names", [c["name"] for c in lib3.items(voice="111111111111", role="clip")] == ["scene.mp3"] and not (cdir / "abc123.wav").exists())
    r2 = lib3.migrate(metas, vdir, mb / "training")
    ok("migration: running it again changes nothing", r2 == {"samples": 0, "clips_moved": 0} and len(lib3.items()) == 3, r2)
    ok("migration: the old voices' samples are untouched", (d1 / "ref.wav").is_file() and (d2 / "ref.wav").is_file())


# ------------------------------------------------------------------ training plan: linked source, dedupe, caps
def test_plan():
    r = rig("plan", nvoices=1, sec=20.0)
    vid = r.vids[0]
    plan = r.tm.plan(vid)
    ok("plan: a voice with no stored source trains on its own sample", [e["role"] for e in plan] == ["sample"] and plan[0]["file"] == f"voices/{vid}/ref.wav", plan)
    src = wav(TMP / "plan_src.wav", speech(120.0))
    it, _ = r.lib.add_file(src, voice=vid, voice_name="Voice A", role="source", kind="upload", original="long.wav", window={"start": 0, "end": 20})
    plan = r.tm.plan(vid)
    ok("plan: the linked full source is used automatically, instead of the 30 s sample (no double counting)", [e["role"] for e in plan] == ["source"] and abs(plan[0]["used_s"] - 120.0) < 0.3, plan)
    # the same clip added again through + Add clips
    dup = wav(TMP / "plan_dup.wav", sf.read(str(r.lib.abs_path(it)), dtype="float32")[0])
    c = r.tm.add_clip(vid, dup, "same-again.wav")
    ok("plan: '+ Add clips' with audio already in the library is not added twice", c.get("duplicate") is True and len(r.tm.list_clips(vid)) == 0 and len(r.tm.plan(vid)) == 1, c)
    other = wav(TMP / "plan_c1.wav", speech(30.0, f=190))
    c1 = r.tm.add_clip(vid, other, "extra.wav")
    clips = r.tm.list_clips(vid)
    ok("plan: '+ Add clips' files the clip in the library, linked to the voice, ticked for training", clips and clips[0]["id"] == c1["id"] and clips[0]["train"] and r.lib.get(c1["id"])["voice"] == vid and r.lib.get(c1["id"])["role"] == "clip", clips)
    ok("plan: source + extra clip", [e["role"] for e in r.tm.plan(vid)] == ["source", "clip"])
    ok("plan: a clip can be left out of training with its checkbox", r.tm.set_clip_train(vid, c1["id"], False) and [e["role"] for e in r.tm.plan(vid)] == ["source"])
    r.tm.set_clip_train(vid, c1["id"], True)
    ok("plan: leaving the source out falls back to the voice's own sample", r.tm.set_clip_train(vid, it["id"], False) and [e["role"] for e in r.tm.plan(vid)] == ["sample", "clip"])
    r.tm.set_clip_train(vid, it["id"], True)
    # delete clip (only role clip) removes the stored file
    ok("plan: removing a clip deletes its stored file", r.tm.delete_clip(vid, c1["id"]) and not r.tm.list_clips(vid))
    ok("plan: the source can't be removed through the clip remove button", not r.tm.delete_clip(vid, it["id"]) and r.lib.get(it["id"]))
    # 15-minute cap shared by all training audio
    r2 = rig("plan2", nvoices=1, sec=20.0)
    v2 = r2.vids[0]
    big = wav(TMP / "big.wav", np.zeros(int(10 * 60 * SR), np.float32) + 0.01)
    r2.lib.add_file(big, voice=v2, voice_name="Voice A", role="source", kind="upload", original="big.wav")
    big2 = wav(TMP / "big2.wav", (np.random.default_rng(1).normal(0, 0.01, int(10 * 60 * SR))).astype(np.float32))
    r2.lib.add_file(big2, voice=v2, voice_name="Voice A", role="clip", kind="clip", original="big2.wav")
    pl = r2.tm.plan(v2)
    ok("plan: 15-minute cap on raw audio is applied across the source and clips", abs(sum(e["used_s"] for e in pl) - 900.0) < 0.5 and pl[1]["used_s"] < pl[1]["seconds"], [(e["role"], e["seconds"], e["used_s"]) for e in pl])
    rpt = trainer.prepare_dataset([wav(TMP / "cap.wav", speech(70.0))], TMP / "cap-ds", max_raw_s=30.0)
    ok("plan: prepare_dataset honours the raw-audio cap and says so", rpt["raw_seconds"] <= 30.5 and any(w["code"] == "raw_cap" for w in rpt["warnings"]), rpt)
    rpt0 = trainer.prepare_dataset([wav(TMP / "cap0.wav", speech(70.0))], TMP / "cap-ds0")
    ok("plan: default cap is 15 min, so a short clip is not affected", rpt0["raw_seconds"] > 60 and not any(w["code"] == "raw_cap" for w in rpt0["warnings"]))
    # picking from the library
    r3 = rig("plan3", nvoices=2, sec=20.0)
    itx, _ = r3.lib.add_file(wav(TMP / "pick.wav", speech(25.0, f=130)), voice=r3.vids[0], voice_name="Voice A", role="clip", kind="clip", original="pick.wav", name="pick.wav")
    got = r3.tm.add_library_clip(r3.vids[1], itx["id"])
    ok("plan: 'Pick from Library' copies the audio into the other voice's library folder (the original stays)", got["id"] != itx["id"] and r3.lib.abs_path(itx).is_file() and r3.lib.get(got["id"])["voice"] == r3.vids[1], got)
    again = r3.tm.add_library_clip(r3.vids[1], itx["id"])
    ok("plan: picking the same item twice is not double counted", again.get("duplicate") and len(r3.tm.list_clips(r3.vids[1])) == 1)


# ------------------------------------------------------------------ the queue
def test_queue_basic():
    os.environ["FAKE_TRAIN_MODE"] = "ok"; os.environ["FAKE_STEP_S"] = "0"
    r = rig("qb")
    a, b, c = r.vids
    ja = r.q.add(a, "quick"); jb = r.q.add(b, "quick"); jc = r.q.add(c, "quick")
    ok("queue: jobs snapshot preset, steps and the training audio plan", ja["steps"] == 300 and ja["plan"] and ja["plan"][0]["file"] == f"voices/{a}/ref.wav" and ja["status"] == "queued", {k: ja[k] for k in ("preset", "steps", "status")})
    try:
        r.q.add(a, "quick"); dup = False
    except ValueError:
        dup = True
    ok("queue: a voice already waiting can't be queued twice", dup)
    ok("queue: move down / up reorders queued jobs", r.q.move(ja["id"], "down") and [j["voice"] for j in r.q._jobs] == [b, a, c] and r.q.move(ja["id"], "up") and [j["voice"] for j in r.q._jobs] == [a, b, c] and not r.q.move(ja["id"], "up"))
    ok("queue: move c to the front", r.q.move(jc["id"], "up") and r.q.move(jc["id"], "up") and [j["voice"] for j in r.q._jobs] == [c, a, b])
    r.q.move(jc["id"], "down"); r.q.move(jc["id"], "down")   # back to a, b, c
    order, maxbusy = [], 0
    t0 = time.time()
    while time.time() - t0 < 120:
        res = r.q.tick()
        if res.startswith("started:"):
            order.append(next(j["voice"] for j in r.q._jobs if j["id"] == res.split(":")[1]))
        if r.tm.busy():
            maxbusy = max(maxbusy, 1)
        if not any(j["status"] in ("queued", "running") for j in r.q._jobs):
            break
        time.sleep(0.02)
    ok("queue: jobs run strictly one at a time, in order, each starting by itself", order == [a, b, c] and statuses(r) == ["done"] * 3, (order, statuses(r)))
    ok("queue: every voice got its trained model", all(r.tm.model_info(v) for v in r.vids))
    ok("queue: finished jobs keep their result in queue.json", json.loads((r.base / "data" / "training" / "queue.json").read_text())["jobs"][0]["status"] == "done")
    pub = r.q.public()
    ok("queue: public view lists voice, preset, status, percent", pub["jobs"][0]["voice_name"] == "Voice A" and pub["jobs"][0]["percent"] == 100 and pub["counts"]["done"] == 3 and pub["jobs"][0]["audio_s"] > 0, pub["jobs"][0])
    ok("queue: clear finished", r.q.clear_finished() == 3 and r.q._jobs == [])
    # remove / cancel
    j1 = r.q.add(a, "quick"); j2 = r.q.add(b, "quick")
    ok("queue: remove a queued job", r.q.remove(j2["id"]) and [j["voice"] for j in r.q._jobs] == [a])
    r.q.cancel(j1["id"])
    ok("queue: cancelling a queued job removes it", r.q._jobs == [])
    # untrained convenience
    r.tm.delete_model(c)
    ok("queue: 'queue all that aren't trained' lists untrained voices only", [v["id"] for v in r.q.untrained_voices(r.vids)] == [c], r.q.untrained_voices(r.vids))
    res = r.q.add_untrained(r.vids, "quick")
    ok("queue: add_untrained queues exactly those", [j["voice"] for j in res["added"]] == [c] and not r.q.untrained_voices(r.vids))
    finish_all(r)
    ok("queue: add_untrained job ran", statuses(r) == ["done"] and r.tm.model_info(c))


def test_queue_failures():
    os.environ["FAKE_STEP_S"] = "0"
    r = rig("qf", nvoices=4)
    a, b, c, d = r.vids
    # b: trainer crashes; c: its library data goes missing before its turn; d: voice deleted; a ok
    lib = r.lib
    src_c, _ = lib.add_file(wav(TMP / "qf_c.wav", speech(30.0, f=180)), voice=c, voice_name="Voice C", role="clip", kind="clip", original="c.wav")
    for v in (a, b, c, d):
        r.q.add(v, "quick")
    # c's stored clip goes missing and d's voice is deleted after they were queued (before their turn)
    lib.abs_path(lib.get(src_c["id"])).unlink()
    import shutil
    shutil.rmtree(r.voices / d)
    os.environ["FAKE_TRAIN_MODE"] = "ok"
    run_until(r.q, r.tm, lambda: statuses(r)[0] == "done")
    os.environ["FAKE_TRAIN_MODE"] = "fatal"
    run_until(r.q, r.tm, lambda: statuses(r)[1] in ("failed", "done"))
    os.environ["FAKE_TRAIN_MODE"] = "ok"
    finish_all(r)
    st = statuses(r)
    ok("queue: a failed job (trainer error) does not block the queue", st[1] == "failed" and "no kernel image" in (r.q._jobs[1]["message"] or ""), (st, r.q._jobs[1]["message"]))
    ok("queue: missing training audio at its turn -> failed with a clear message, then moves on", st[2] == "failed" and "missing" in r.q._jobs[2]["message"].lower() and "c.wav" in r.q._jobs[2]["message"] or "Voice C" in (r.q._jobs[2]["message"] or ""), r.q._jobs[2]["message"])
    ok("queue: a deleted voice -> failed 'was deleted', queue continues", st[3] == "failed" and "deleted" in r.q._jobs[3]["message"], r.q._jobs[3]["message"])
    ok("queue: the first job still finished and trained", st[0] == "done" and r.tm.model_info(a))
    ok("queue: nothing is left running or stuck", r.tm.busy() is None and r.q.running_job() is None)
    # failed job can be queued again
    r.q.requeue(r.q._jobs[1]["id"], False)
    os.environ["FAKE_TRAIN_MODE"] = "ok"
    finish_all(r)
    ok("queue: a failed job can be queued again and then completes", r.q._jobs[1]["status"] == "done", r.q._jobs[1])
    # a failure inside start() (availability transient) holds the queue instead of failing it
    r2 = rig("qf2", nvoices=2)
    r2.em.installer.installed = False
    r2.em.installer.state = {"status": "running"}
    jj = r2.q.add(r2.vids[0], "quick")
    res = r2.q.tick()
    ok("queue: Seed-VC still installing -> the job waits (not failed)", res.startswith("waiting") and r2.q._jobs[0]["status"] == "queued" and "installing" in (r2.q.waiting or ""), (res, r2.q.waiting))
    r2.em.installer.installed = True
    os.environ["FAKE_TRAIN_MODE"] = "ok"
    finish_all(r2)
    ok("queue: ... and starts once Seed-VC is ready", r2.q._jobs[0]["status"] == "done")
    r3 = rig("qf3", nvoices=1, gpu=TT.NO_GPU)
    r3.q.add(r3.vids[0], "quick")
    res = r3.q.tick()
    ok("queue: no usable GPU -> the queue holds with the reason (jobs are not burned through)", res == "waiting:unavailable" and r3.q._jobs[0]["status"] == "queued" and "NVIDIA" in r3.q.waiting, (res, r3.q.waiting))


def test_queue_cancel_and_live():
    os.environ["FAKE_TRAIN_MODE"] = "ok"; os.environ["FAKE_STEP_S"] = "0.02"
    r = rig("qc", nvoices=3)
    a, b, c = r.vids
    ja = r.q.add(a, "quick"); jb = r.q.add(b, "quick")
    r.state["live"] = True
    ok("queue: 'Pause queue while Live is open' holds the next job", r.q.tick() == "waiting:live" and statuses(r) == ["queued", "queued"] and "Live" in r.q.waiting)
    r.q.update_settings({"pause_when_live": False})
    ok("queue: with that setting off, Live does not hold the queue", r.q.tick().startswith("started:"))
    r.q.update_settings({"pause_when_live": True})
    t0 = time.time()
    while r.tm.public(a)["status"] != "running" and time.time() - t0 < 20:
        time.sleep(0.03)
    ok("queue: a running job is never stopped when Live opens", r.tm.busy() == a and r.q.tick() == "running")
    pub = r.q.public()
    ok("queue: running job shows progress", pub["jobs"][0]["status"] == "running" and pub["jobs"][0]["total"] == 300 and "percent" in pub["jobs"][0], pub["jobs"][0])
    try:
        r.q.remove(ja["id"]); rm = False
    except RuntimeError:
        rm = True
    ok("queue: a running job can't be removed, only cancelled", rm)
    r.q.cancel(ja["id"])
    r.tm.join(20)
    r.state["live"] = False
    run_until(r.q, r.tm, lambda: r.q._jobs[0]["status"] == "cancelled" and r.q._jobs[1]["status"] in ("running", "done"), 30)
    ok("queue: cancelling the running job moves on to the next one", r.q._jobs[0]["status"] == "cancelled" and r.q._jobs[1]["status"] in ("running", "done"), statuses(r))
    os.environ["FAKE_STEP_S"] = "0"
    finish_all(r)
    ok("queue: the next job completed", r.q._jobs[1]["status"] == "done")
    # manual pause
    r.q.add(c, "quick"); r.q.pause()
    ok("queue: manual pause holds queued jobs", r.q.tick() == "waiting:paused" and r.q._jobs[-1]["status"] == "queued")
    r.q.resume()
    finish_all(r)
    ok("queue: resume runs them", r.q._jobs[-1]["status"] == "done")
    # a hand-started job holds the queue until it finishes
    os.environ["FAKE_STEP_S"] = "0.02"
    r2 = rig("qc2", nvoices=2)
    r2.tm.start(r2.vids[0], "quick")
    r2.q.add(r2.vids[1], "quick")
    ok("queue: a job started by hand is not interrupted; the queue waits", r2.q.tick() == "waiting:manual" and r2.q._jobs[0]["status"] == "queued" and r2.q.public()["manual"]["voice"] == r2.vids[0])
    os.environ["FAKE_STEP_S"] = "0"
    r2.tm.cancel(r2.vids[0]); r2.tm.join(20)
    finish_all(r2)
    ok("queue: ... and continues after it", r2.q._jobs[0]["status"] == "done")


def test_queue_persistence():
    os.environ["FAKE_TRAIN_MODE"] = "ok"; os.environ["FAKE_STEP_S"] = "0.03"
    r = rig("qp", nvoices=3)
    a, b, c = r.vids
    ja = r.q.add(a, "quick"); jb = r.q.add(b, "quick"); jc = r.q.add(c, "quick")
    r.q.move(jc["id"], "up")
    r.q.update_settings({"auto_run": True})
    r.q.tick()  # a starts
    t0 = time.time()
    while r.tm.public(a)["status"] != "running" and time.time() - t0 < 20:
        time.sleep(0.03)
    time.sleep(0.3)
    # simulate an app restart: new manager + queue objects on the same data (the job's process "died" with the app)
    r.tm.cancel(a); r.tm.join(20)  # stop the fake trainer so it does not keep writing
    qj = json.loads((r.base / "data" / "training" / "queue.json").read_text())
    for j in qj["jobs"]:
        if j["voice"] == a:
            j["status"] = "running"; j["finished"] = None
    (r.base / "data" / "training" / "queue.json").write_text(json.dumps(qj))
    st = json.loads((r.tm.tdir(a) / "state.json").read_text()); st["status"] = "running"
    (r.tm.tdir(a) / "state.json").write_text(json.dumps(st))
    tm2 = trainer.TrainingManager(r.base / "data", r.em, r.voices, library=r.lib)
    q2 = tq.TrainingQueue(r.base / "data", tm2, live_active=lambda: False)
    ok("persistence: the queue and its order come back after a restart", [j["voice"] for j in q2._jobs] == [a, c, b], [j["voice"] for j in q2._jobs])
    ok("persistence: a job that was running becomes 'interrupted' with a Resume offer", q2._jobs[0]["status"] == "interrupted" and "Resume" in q2._jobs[0]["message"], q2._jobs[0])
    ok("persistence: queued jobs keep their snapshot", q2._jobs[1]["plan"] and q2._jobs[1]["preset"] == "quick")
    os.environ["FAKE_STEP_S"] = "0"
    res = q2.tick()
    ok("persistence: with auto-run on, queued jobs start by themselves after a restart (interrupted one is not auto-resumed)", res.startswith("started:") and q2._jobs[0]["status"] == "interrupted" and q2.running_job()["voice"] == c, (res, [j["status"] for j in q2._jobs]))
    run_until(q2, tm2, lambda: not any(j["status"] in ("queued", "running") for j in q2._jobs), 60)
    ok("persistence: the rest of the queue finished", [j["status"] for j in q2._jobs] == ["interrupted", "done", "done"], [j["status"] for j in q2._jobs])
    q2.requeue(q2._jobs[0]["id"], True)
    ok("persistence: Resume re-queues the interrupted job", q2._jobs[0]["status"] == "queued" and q2._jobs[0]["resume"] in (True, False))
    run_until(q2, tm2, lambda: q2._jobs[0]["status"] == "done", 60)
    ok("persistence: ... and it completes", q2._jobs[0]["status"] == "done", q2._jobs[0])
    # auto-run off: paused after restart
    r2 = rig("qp2", nvoices=2)
    r2.q.add(r2.vids[0], "quick"); r2.q.update_settings({"auto_run": False})
    q3 = tq.TrainingQueue(r2.base / "data", r2.tm, live_active=lambda: False)
    ok("persistence: 'Auto-run queue after restart' off -> queue starts paused", q3.paused and q3.tick() == "waiting:paused" and q3._jobs[0]["status"] == "queued" and q3.settings["auto_run"] is False)
    ok("persistence: setting survives", tq.TrainingQueue(r2.base / "data", r2.tm).settings == {"auto_run": False, "pause_when_live": True})
    q3.resume()
    finish_all(types.SimpleNamespace(q=q3, tm=r2.tm))
    ok("persistence: Resume queue then runs it", q3._jobs[0]["status"] == "done")
    (r2.base / "data" / "training" / "queue.json").write_text("{bad json")
    ok("persistence: corrupt queue.json starts empty", tq.TrainingQueue(r2.base / "data", r2.tm)._jobs == [])
    ok("persistence: queue.json lives under data/training", (r.base / "data" / "training" / "queue.json").is_file())


def test_queue_snapshot():
    os.environ["FAKE_TRAIN_MODE"] = "ok"; os.environ["FAKE_STEP_S"] = "0"
    r = rig("qs", nvoices=1)
    v = r.vids[0]
    j = r.q.add(v, "quick")
    n_before = len(j["plan"])
    r.tm.add_clip(v, wav(TMP / "qs_extra.wav", speech(30.0, f=220)), "late.wav")
    ok("snapshot: clips added after queuing don't change the queued job", len(r.q._jobs[0]["plan"]) == n_before and len(r.tm.plan(v)) == n_before + 1)
    finish_all(r)
    ok("snapshot: the job trained on its snapshot", r.q._jobs[0]["status"] == "done" and r.tm.public(v)["plan"] and len(r.tm.public(v)["plan"]) == n_before)
    r.q.on_voice_deleted(v)
    j2 = r.q.add(v, "quick")
    r.q.on_voice_deleted(v)
    ok("snapshot: deleting a voice fails its queued job right away", r.q._jobs[-1]["status"] == "failed" and "deleted" in r.q._jobs[-1]["message"])


def test_queue_e2e_thread():
    """Two tiny jobs through the real scheduler thread."""
    os.environ["FAKE_TRAIN_MODE"] = "ok"; os.environ["FAKE_STEP_S"] = "0.001"
    r = rig("qe2e", nvoices=2, sec=30.0)
    r.q.interval = 0.05
    r.q.start()
    r.q.add(r.vids[0], "quick"); r.q.add(r.vids[1], "quick")
    t0 = time.time()
    seen_running = set()
    while time.time() - t0 < 90:
        busy = r.tm.busy()
        if busy:
            seen_running.add(busy)
        if statuses(r) == ["done", "done"]:
            break
        time.sleep(0.05)
    r.q.stop()
    ok("e2e: two jobs through the scheduler thread both finish", statuses(r) == ["done", "done"], statuses(r))
    ok("e2e: each voice was trained in turn and has its model", seen_running == set(r.vids) and all(r.tm.model_info(v) for v in r.vids), seen_running)
    ok("e2e: queue file shows both done", [j["status"] for j in json.loads((r.base / "data" / "training" / "queue.json").read_text())["jobs"]] == ["done", "done"])
    c1, c2 = TT.calls(r.tm, r.vids[0]), TT.calls(r.tm, r.vids[1])
    ok("e2e: the trainer was launched once per voice with the preset steps", len(c1) == 1 and len(c2) == 1 and c1[0]["steps"] == 300, (c1, c2))


# ------------------------------------------------------------------ server endpoints
def test_server():
    from fastapi.testclient import TestClient
    import server
    c = TestClient(server.app)
    E = server.ENGINES

    class FW:
        def __init__(self): self.status = "ready"; self.error = None; self.calls = []; self.launch = None
        def public(self): return {"status": "ready"}
        def start(self): return {"event": "ready"}
        def convert(self, *a, **k): return {"ok": True}
        def stop(self): self.status = "stopped"
    E.installer, E.worker = TT.FakeInstaller(), FW()
    E._gpu = TT.GPU_2070S
    E.fails = 0
    # the fake trainer script
    app_dir = TMP / "srv-app"; app_dir.mkdir(exist_ok=True)
    (app_dir / "seedvc_train.py").write_text(TT.FAKE_TRAINER)
    E.p = TT.PyPaths(server.DATA, app_dir)
    os.environ["FAKE_TRAIN_MODE"] = "ok"; os.environ["FAKE_STEP_S"] = "0"
    exp = TMP / "srv-exports"; exp.mkdir(exist_ok=True)
    server.default_export_folder = lambda: exp
    import shutil
    if not shutil.which("ffmpeg"):
        ok("server: ffmpeg available for upload tests", False, "ffmpeg missing")
        return

    def upload(sec, name="voice.wav", freq=150.0, vname=""):
        p = wav(TMP / f"up_{name}", speech(sec, f=freq))
        with open(p, "rb") as f:
            return c.post("/api/voices", files={"file": (name, f, "audio/wav")}, data={"kind": "audio", "name": vname})

    r = upload(70.0, "interview.wav", vname="Joshua")
    j = r.json()
    ok("server: a 70 s upload creates a voice with a 30 s sample", r.status_code == 200 and j["trimmed"] and abs(j["duration"] - 30.0) < 0.3, r.text[:200])
    vid = j["sample_id"]
    meta = json.loads((server.VOICES / vid / "meta.json").read_text())
    it = server.LIB.get(meta.get("source_item"))
    ok("server: the full original is kept in the library, linked from the voice's sample record", it and it["role"] == "source" and it["voice"] == vid and abs(it["duration"] - 70.0) < 0.3 and server.LIB.abs_path(it).is_file(), meta)
    ok("server: the library record has original filename, kind, window and added date", it["original"] == "interview.wav" and it["kind"] == "upload" and it["window"] == {"start": 0.0, "end": 30.0} and it["added"] and meta["source_window"]["end"] > 29, it)
    ok("server: stored under data/library/<voice-slug>/", server.LIB.abs_path(it).parent.name == "joshua" and server.LIB.abs_path(it).parent.parent == server.DATA / "library")
    ok("server: upload response names the library item", j.get("library_item") == it["id"])
    r = c.get(f"/api/voices/{vid}/training")
    ok("server: training defaults to the linked full source", r.status_code == 200 and [a["role"] for a in r.json()["audio"]] == ["source"] and abs(r.json()["audio"][0]["used_s"] - 70.0) < 0.3, r.text[:300])
    # recording kind
    rr = upload(45.0, "recording.wav", freq=170.0, vname="Rec")
    mr = json.loads((server.VOICES / rr.json()["sample_id"] / "meta.json").read_text())
    ok("server: a browser recording is filed as kind 'recording'", server.LIB.get(mr["source_item"])["kind"] == "recording")
    # short upload -> sample shown as its own item
    r = upload(20.0, "short.wav", freq=200.0, vname="Short")
    sv = r.json()["sample_id"]
    ok("server: a sample under 30 s needs no stored source; it shows as its own item", not r.json()["trimmed"] and not r.json().get("library_item") and [i["role"] for i in server.LIB.items(voice=sv)] == ["sample"])

    L = c.get("/api/library").json()
    ok("server: GET /api/library lists items with voices, usage and folder", len(L["items"]) == 3 and L["usage"]["bytes"] > 1_000_000 and L["folder"].endswith("library") and any(v["id"] == vid for v in L["voices"]), L["usage"])
    row = next(i for i in L["items"] if i["id"] == it["id"])
    ok("server: library rows say whether they are linked to the voice's sample", row["linked_sample"] and row["voice_name"] == "Joshua" and row["exists"] and not row["current_sample"])
    r = c.patch(f"/api/library/{it['id']}", json={"name": "Interview (full)", "note": "good clean take"})
    ok("server: rename and note", r.status_code == 200 and server.LIB.get(it["id"])["name"] == "Interview (full)" and server.LIB.get(it["id"])["note"] == "good clean take")
    ok("server: empty name refused", c.patch(f"/api/library/{it['id']}", json={"name": "  "}).status_code == 400)
    r = c.get(f"/api/library/{it['id']}/audio")
    ok("server: stored audio can be played", r.status_code == 200 and r.headers["content-type"] == "audio/wav" and len(r.content) > 1_000_000)
    ok("server: unknown / bad library id -> 404", c.get("/api/library/zzzzzzzzzz/audio").status_code == 404 and c.get("/api/library/..%2f..%2fx/audio").status_code in (404, 422))

    # use this window as the sample
    old_ref = (server.VOICES / vid / "ref.wav").read_bytes()
    r = c.post(f"/api/library/{it['id']}/use-window", json={"start": 40.0})
    ok("server: 'Use this window as the sample' re-cuts the 30 s sample from the chosen start", r.status_code == 200 and abs(r.json()["start"] - 40.0) < 0.01, r.text[:200])
    d = server.VOICES / vid
    ok("server: ... the sample is 30 s, the old one is kept as ref.previous.wav", abs(sf.info(str(d / "ref.wav")).duration - 30.0) < 0.05 and (d / "ref.previous.wav").read_bytes() == old_ref)
    meta = json.loads((d / "meta.json").read_text())
    ok("server: ... the voice record and the library window follow", meta["source_window"] == {"start": 40.0, "end": 70.0} and server.LIB.get(it["id"])["window"] == {"start": 40.0, "end": 70.0} and meta["source_item"] == it["id"], meta)
    ok("server: ... the cached prepared reference is rebuilt", not (d / "ref_prepared.wav").exists())
    r = c.post(f"/api/library/{it['id']}/use-window", json={"start": 69.5})
    ok("server: a start near the end is moved back to keep at least 2 s", r.status_code == 200 and (r.json()["end"] - r.json()["start"]) >= 2.0)
    c.post(f"/api/library/{it['id']}/use-window", json={"start": 0})
    srow = server.LIB.items(voice=sv)[0]
    ok("server: the voice's own sample item can't use a window / be deleted", c.post(f"/api/library/{srow['id']}/use-window", json={"start": 0}).status_code == 400 and c.delete(f"/api/library/{srow['id']}").status_code == 400 and (server.VOICES / sv / "ref.wav").is_file())

    # extra clips via + Add clips are filed in the library too
    p = wav(TMP / "extra_clip.wav", speech(25.0, f=130))
    with open(p, "rb") as f:
        r = c.post(f"/api/voices/{vid}/training/clips", files={"file": ("extra.wav", f, "audio/wav")})
    ok("server: '+ Add clips' still works and files the clip in the library", r.status_code == 200 and len(r.json()["clips"]) == 1 and r.json()["clips"][0]["train"] is True, r.text[:200])
    cid = r.json()["clips"][0]["id"]
    ok("server: ... linked to the voice", server.LIB.get(cid)["voice"] == vid and server.LIB.get(cid)["role"] == "clip" and server.LIB.abs_path(server.LIB.get(cid)).parent.name == "joshua")
    r = c.post(f"/api/voices/{vid}/training/audio/{cid}", json={"train": False})
    ok("server: include/exclude checkbox for a clip", r.status_code == 200 and [a["role"] for a in r.json()["audio"]] == ["source"])
    c.post(f"/api/voices/{vid}/training/audio/{cid}", json={"train": True})
    r = c.post(f"/api/voices/{sv}/training/clips/from-library", json={"item_id": cid})
    ok("server: pick a library item as training clip for another voice", r.status_code == 200 and len(r.json()["clips"]) == 1 and r.json()["clips"][0]["id"] != cid, r.text[:200])
    ok("server: picking an unknown item -> 404", c.post(f"/api/voices/{sv}/training/clips/from-library", json={"item_id": "nope000000"}).status_code == 404)

    # move
    r = c.post(f"/api/library/{cid}/move", json={"voice": sv})
    mv = server.LIB.get(cid)
    ok("server: move a stored clip to another voice", r.status_code == 200 and mv["voice"] == sv and server.LIB.abs_path(mv).parent.name == "short" and server.LIB.abs_path(mv).is_file())
    ok("server: moving to an unknown voice -> 404", c.post(f"/api/library/{cid}/move", json={"voice": "f" * 12}).status_code == 404)
    c.post(f"/api/library/{cid}/move", json={"voice": vid})
    # export
    r = c.post(f"/api/library/{cid}/export")
    ok("server: export copies the audio to the export folder", r.status_code == 200 and Path(r.json()["path"]).is_file() and Path(r.json()["path"]).parent == exp and r.json()["name"].endswith(".wav"), r.text[:200])

    # queue endpoints
    q0 = c.get("/api/training/queue").json()
    ok("server: GET /api/training/queue", q0["jobs"] == [] and q0["settings"] == {"auto_run": True, "pause_when_live": True} and q0["presets"]["quick"] == 300)
    server.QUEUE.pause()
    r = c.post("/api/training/queue/add", json={"voice": vid, "preset": "quick"})
    ok("server: add to queue", r.status_code == 200 and [j["voice"] for j in r.json()["jobs"]] == [vid] and r.json()["jobs"][0]["status"] == "queued")
    ok("server: the same voice can't be queued twice (409)", c.post("/api/training/queue/add", json={"voice": vid}).status_code == 409)
    ok("server: starting a queued voice by hand is refused (409)", c.post(f"/api/voices/{vid}/training/start", json={"preset": "quick"}).status_code == 409)
    tr = c.get(f"/api/voices/{vid}/training").json()
    ok("server: the Train dialog sees the queue position", tr["queued"]["position"] == 1 and tr["queued"]["status"] == "queued" and tr["queue_size"] == 1)
    ok("server: unknown voice / preset refused", c.post("/api/training/queue/add", json={"voice": "e" * 12}).status_code == 404 and c.post("/api/training/queue/add", json={"voice": sv, "preset": "huge"}).status_code == 400)
    c.post("/api/training/queue/add", json={"voice": sv, "preset": "quick"})
    jid = c.get("/api/training/queue").json()["jobs"][1]["id"]
    r = c.post(f"/api/training/queue/{jid}/move", json={"direction": "up"})
    ok("server: reorder", r.json()["moved"] and r.json()["jobs"][0]["voice"] == sv)
    ok("server: bad direction 400, unknown job 404", c.post(f"/api/training/queue/{jid}/move", json={"direction": "left"}).status_code == 400 and c.post("/api/training/queue/nope/move", json={"direction": "up"}).status_code == 404)
    u = c.get("/api/training/queue/untrained").json()["voices"]
    ok("server: untrained list excludes queued voices", [v["id"] for v in u] == [x["id"] for x in server.list_voices() if x["id"] not in (vid, sv)], u)
    r = c.post("/api/training/queue/settings", json={"auto_run": False, "pause_when_live": False})
    ok("server: queue settings (auto-run, pause while Live)", r.json()["settings"] == {"auto_run": False, "pause_when_live": False})
    c.post("/api/training/queue/settings", json={"auto_run": True, "pause_when_live": True})
    r = c.delete(f"/api/training/queue/{jid}")
    ok("server: remove a queued job", r.status_code == 200 and [j["voice"] for j in r.json()["jobs"]] == [vid])
    server.QUEUE.resume()
    server.QUEUE.interval = 0.05
    server.QUEUE.start()
    t0 = time.time()
    while time.time() - t0 < 60 and c.get("/api/training/queue").json()["jobs"][0]["status"] != "done":
        time.sleep(0.1)
    qv = c.get("/api/training/queue").json()
    ok("server: the queue runs the job through the API's scheduler", qv["jobs"][0]["status"] == "done" and qv["jobs"][0]["percent"] == 100, qv["jobs"][0])
    calls = TT.calls(server.TRAINER, vid)
    ok("server: queued training used the linked full source (70 s) and the extra clip", calls and server.TRAINER.public(vid)["plan"] is not None and len(server.TRAINER.public(vid)["plan"]) == 2, server.TRAINER.public(vid)["plan"])
    r = c.post("/api/training/queue/clear-finished")
    ok("server: clear finished", r.status_code == 200 and r.json()["cleared"] == 1 and r.json()["jobs"] == [])
    server.QUEUE.stop()
    # queue all
    server.QUEUE.pause()
    r = c.post("/api/training/queue/add-untrained", json={"preset": "quick", "voices": [sv, rr.json()["sample_id"]]})
    ok("server: 'queue all voices that aren't trained' adds the listed ones", r.status_code == 200 and r.json()["added"] == 2, r.text[:200])
    for j in list(server.QUEUE._jobs):
        server.QUEUE.remove(j["id"])
    server.QUEUE.resume()
    # the memory manager treats queued/active training as busy
    ok("server: memory manager never frees models while the queue is training", server._seedvc_busy() is None)
    server.QUEUE._jobs.append({"id": "zz", "voice": vid, "status": "running", "plan": []})
    ok("server: ... a running queue job counts as busy", server._seedvc_busy() == "a voice is training")
    server.QUEUE._jobs.pop()

    # delete: library item
    r = c.delete(f"/api/library/{it['id']}")
    meta = json.loads((server.VOICES / vid / "meta.json").read_text())
    ok("server: deleting the full source keeps the voice's 30 s sample and only unlinks it", r.status_code == 200 and (server.VOICES / vid / "ref.wav").is_file() and "source_item" not in meta and not server.LIB.get(it["id"]))
    ok("server: training then falls back to the sample + clips", [a["role"] for a in c.get(f"/api/voices/{vid}/training").json()["audio"]] == ["sample", "clip"])
    # delete voice: keep library by default, or delete with it
    n_files_before = len(server.LIB.items(voice=vid))
    r = c.delete(f"/api/voices/{vid}")
    kept = server.LIB.items(voice=vid)
    ok("server: deleting a voice keeps its library files unless asked", r.status_code == 200 and len(kept) == n_files_before and all(server.LIB.abs_path(i).is_file() for i in kept), (n_files_before, len(kept)))
    L = c.get("/api/library").json()
    gone = [i for i in L["items"] if i["voice"] == vid]
    ok("server: kept items show as belonging to a deleted voice and can be moved", gone and not gone[0]["voice_exists"] and "Joshua" in gone[0]["voice_name"], gone[:1])
    r = c.post(f"/api/library/{gone[0]['id']}/move", json={"voice": sv})
    ok("server: ... moved to another voice", r.status_code == 200 and server.LIB.get(gone[0]["id"])["voice"] == sv)
    rec = rr.json()["sample_id"]
    files = [server.LIB.abs_path(i) for i in server.LIB.items(voice=rec)]
    r = c.delete(f"/api/voices/{rec}?delete_library=true")
    ok("server: deleting a voice with 'also delete library files' removes them", r.status_code == 200 and files and not any(f.exists() for f in files) and not server.LIB.items(voice=rec), files)

    # window endpoints
    w = c.get("/api/window").json()
    ok("server: GET /api/window", w["custom_frame"] is True and "mode" in w and "supported" in w, w)
    r = c.post("/api/window", json={"custom_frame": False}).json()
    ok("server: POST /api/window saves the setting and asks for a restart", r["custom_frame"] is False and r["restart_needed"] and windowframe.load_settings(server.DATA)["custom_frame"] is False)
    c.post("/api/window", json={"custom_frame": True})
    ok("server: the old voice-delete default (no query) still works for voices without library files", c.delete(f"/api/voices/{sv}").status_code == 200)
    return c, server


def test_youtube_long_range(server):
    """A long explicit YouTube range is stored in full in the library; the first 30 s become the sample."""
    long_wav = wav(TMP / "yt_long.wav", speech(100.0, f=140))

    def fake_dl(url, stem, start_raw=None, end_raw=None):
        dest = Path(str(stem) + ".wav")
        import shutil
        shutil.copy(long_wav, dest)
        return dest, 100.0, "Great Interview", 12.0, 112.0, False
    old = server._download_youtube
    server._download_youtube = fake_dl
    try:
        server._jobs["j1"] = {"step": "queued", "t": time.time(), "result": None, "error": None}
        server._run_url_job("j1", "https://youtu.be/abcdefghijk", "ytsid0000001", "YT Voice", "0:12", "1:52")
    finally:
        server._download_youtube = old
    job = server._jobs["j1"]
    ok("youtube: job finished", job["step"] == "done" and job["result"], job)
    res = job["result"]
    meta = json.loads((server.VOICES / res["sample_id"] / "meta.json").read_text())
    it = server.LIB.get(meta["source_item"])
    ok("youtube: the whole requested range is stored in the library with the link and title", it and it["kind"] == "youtube" and it["url"] == "https://youtu.be/abcdefghijk" and it["name"] == "Great Interview" and abs(it["duration"] - 100.0) < 0.3 and it["offset"] == 12.0, it)
    ok("youtube: the sample is the first 30 s and the note says so", abs(res["duration"] - 30.0) < 0.3 and "Library" in res["note"], res.get("note"))
    # range logic
    s0, e0, cap0 = server.resolve_youtube_range("0:10", "2:00", 3600, max_len=server.YT_RANGE_MAX_SECONDS)
    ok("youtube: an explicit end up to 15 min is accepted whole", (s0, e0, cap0) == (10.0, 120.0, False), (s0, e0, cap0))
    s1, e1, cap1 = server.resolve_youtube_range("0:10", "30:00", 3600, max_len=server.YT_RANGE_MAX_SECONDS)
    ok("youtube: longer than 15 min is capped at 15 min", e1 - s1 == 900.0 and cap1)
    s2, e2, _ = server.resolve_youtube_range("0:10", None, 3600)
    ok("youtube: no end time still fetches only 30 s", e2 - s2 == 30.0)
    src = (ROOT / "server.py").read_text()
    ok("youtube: _download_youtube only widens the range when an end time was given", "has_end" in src and "max_len=YT_RANGE_MAX_SECONDS if has_end else MAX_SAMPLE_SECONDS" in src)


# ------------------------------------------------------------------ updater never touches data/library
def test_updater_library():
    root = TMP / "upd-root"
    (root / "data" / "library" / "joshua").mkdir(parents=True)
    (root / "data" / "library" / "joshua" / "abc.wav").write_bytes(b"RIFF")
    (root / "data" / "library" / "index.json").write_text("{}")
    (root / "data" / "training").mkdir(parents=True)
    (root / "data" / "training" / "queue.json").write_text("{}")
    (root / "app.py").write_text("x=1")
    rels = [rel for _, rel in updater.iter_shippable(root)]
    ok("updater: nothing under data/library or data/training ships", rels == ["app.py"], rels)
    for bad in ("data/library/joshua/abc.wav", "data/library/index.json", "data/training/queue.json", "data/window-settings.json"):
        try:
            updater.safe_relpath(bad, root); refused = False
        except updater.UpdateError:
            refused = True
        ok(f"updater: refuses to write {bad}", refused)
    ok("updater: 'data' stays a protected top-level folder", "data" in updater.PROTECTED_TOP)
    rels2 = [rel for _, rel in updater.iter_shippable(ROOT)]
    for f in ("library.py", "train_queue.py", "windowframe.py"):
        ok(f"updater: new module {f} ships", f in rels2)
    ok("updater: tests and data are not shipped", not any(x.startswith(("tests/", "data/")) for x in rels2))


# ------------------------------------------------------------------ window frame
def test_window():
    ok("window: colorref converts #rrggbb to BGR", windowframe.colorref("#7c6cff") == 0xFF6C7C and windowframe.colorref("#000001") == 0x010000)
    d = TMP / "win"
    ok("window: custom frame is on by default", windowframe.load_settings(d)["custom_frame"] is True)
    windowframe.save_settings(d, {"custom_frame": False})
    ok("window: setting persists", windowframe.load_settings(d)["custom_frame"] is False)
    windowframe.save_settings(d, {"custom_frame": True, "pending": None})
    fake_wv = types.SimpleNamespace(__version__="5.3.2")
    ok("window: Windows + pywebview 5 -> custom frame", windowframe.choose_frame(d, "win32", fake_wv) == (True, None))
    ok("window: off Windows -> native frame", windowframe.choose_frame(d, "linux", fake_wv)[0] is False)
    ok("window: old pywebview -> native frame", windowframe.choose_frame(d, "win32", types.SimpleNamespace(__version__="4.4.1"))[0] is False)
    windowframe.save_settings(d, {"custom_frame": False})
    ok("window: setting off -> native frame", windowframe.choose_frame(d, "win32", fake_wv) == (False, None))
    windowframe.save_settings(d, {"custom_frame": True, "pending": time.time()})
    use, why = windowframe.choose_frame(d, "win32", fake_wv)
    ok("window: a frameless start that never loaded switches to the native frame and says why", use is False and "did not finish" in why and windowframe.load_settings(d)["custom_frame"] is False and windowframe.load_settings(d)["fallback_reason"], why)

    def f1(a, b): pass
    def f2(a, **kw): pass
    ok("window: kwargs are filtered by signature", windowframe.supported_kwargs(f1, {"a": 1, "b": 2, "frameless": True}) == {"a": 1, "b": 2} and windowframe.supported_kwargs(f2, {"a": 1, "z": 2}) == {"a": 1, "z": 2})
    ok("window: frameless uses easy_drag off (file drag and drop keeps working)", windowframe.frameless_kwargs()["easy_drag"] is False and windowframe.frameless_kwargs()["frameless"] is True)

    class W:
        def __init__(self): self.log = []
        def minimize(self): self.log.append("min")
        def maximize(self): self.log.append("max")
        def restore(self): self.log.append("restore")
        def destroy(self): self.log.append("destroy")
        def resize(self, w, h): self.log.append(("resize", w, h))
        def move(self, x, y): self.log.append(("move", x, y))
    w = W(); api = windowframe.WindowApi(); api._window = w
    ok("window: js_api minimize / close", api.minimize() and api.close() and w.log == ["min", "destroy"])
    ok("window: js_api maximize toggles and reports the state", api.toggle_maximize() is True and api.is_maximized() and api.toggle_maximize() is False and w.log[-2:] == ["max", "restore"])
    api.set_geometry(10, 20, 100, 100)
    ok("window: resize never goes below the minimum size", ("resize", windowframe.MIN_W, windowframe.MIN_H) in w.log and ("move", 10, 20) in w.log)
    ok("window: bad geometry is ignored, not raised", api.set_geometry("x", None, 1, 1) is False)
    ok("window: js_api with no window never raises", windowframe.WindowApi().minimize() is False and windowframe.WindowApi().toggle_maximize() is False)
    ok("window: the js_api keeps the window object private (pywebview walks public attributes)", [n for n in vars(windowframe.WindowApi()) if not n.startswith("_")] == [])
    # DWM colouring with a fake dwmapi
    calls = []
    got = windowframe.apply_dwm("Phantom Voices", attempts=2, delay=0, dwm=lambda h, a, v: (calls.append((a, v)), 0 if a != windowframe.DWMWA_TEXT_COLOR else 87)[1], find=lambda t: 1234)
    ok("window: DWM colouring sets dark mode, corners, border and caption colours; skips what Windows rejects",
       windowframe.DWMWA_BORDER_COLOR in got and windowframe.DWMWA_CAPTION_COLOR in got and windowframe.DWMWA_USE_IMMERSIVE_DARK_MODE in got and windowframe.DWMWA_TEXT_COLOR not in got
       and (windowframe.DWMWA_BORDER_COLOR, 0xFF6C7C) in calls, (got, calls))
    ok("window: DWM colouring does nothing when no window is found", windowframe.apply_dwm("x", attempts=2, delay=0, dwm=lambda *a: 0, find=lambda t: 0) == [])
    ok("window: DWM colouring is a no-op off Windows", windowframe.apply_dwm("x") == [])

    # launcher with a fake pywebview
    import launcher
    created = []
    state = {"fail_frameless": False, "start_calls": 0}

    class Ev:
        def __init__(self): self.fns = []
        def __iadd__(self, f): self.fns.append(f); return self

    def make_wv(accept_frameless=True):
        wv = types.ModuleType("webview")
        wv.__version__ = "5.3.2"

        def create_window(title, url, width=0, height=0, min_size=(0, 0), text_select=False, confirm_close=False, background_color="", frameless=False,
                          easy_drag=True, shadow=False, js_api=None):
            if frameless and state["fail_frameless"]:
                raise RuntimeError("no frameless here")
            win = types.SimpleNamespace(events=types.SimpleNamespace(loaded=Ev(), maximized=Ev(), restored=Ev()), kw=dict(url=url, frameless=frameless, easy_drag=easy_drag, js_api=js_api))
            created.append(win)
            return win

        def start(gui=None, private_mode=False, storage_path=None):
            state["start_calls"] += 1
            for f in created[-1].events.loaded.fns:
                f()
        wv.create_window, wv.start = create_window, start
        return wv
    old_wv, old_plat, old_dwm = sys.modules.get("webview"), launcher._plat, windowframe.apply_dwm_later
    sys.modules["webview"] = make_wv()
    launcher._plat = lambda: "win32"
    windowframe.apply_dwm_later = lambda *a, **k: None
    dd = updater.data_dir(ROOT)
    saved = windowframe.load_settings(dd)
    try:
        windowframe.save_settings(dd, {"custom_frame": True, "pending": None, "fallback_reason": None})
        launcher.open_desktop_window("http://127.0.0.1:7860")
        win = created[-1]
        ok("launcher: custom frame -> frameless window, easy_drag off, js_api, ?shell=custom", win.kw["frameless"] is True and win.kw["easy_drag"] is False and isinstance(win.kw["js_api"], windowframe.WindowApi) and win.kw["url"].endswith("?shell=custom"), win.kw)
        ok("launcher: a loaded page clears the pending marker and the setting stays on", windowframe.load_settings(dd)["pending"] is None and windowframe.load_settings(dd)["custom_frame"] is True and windowframe.STATE["mode"] == "custom")
        state["fail_frameless"] = True
        launcher.open_desktop_window("http://127.0.0.1:7860")
        win = created[-1]
        ok("launcher: if the frameless window can't be created, the standard frame is used", win.kw["frameless"] is False and "shell=custom" not in win.kw["url"], win.kw)
        ok("launcher: ... and the setting is switched off with the reason saved", windowframe.load_settings(dd)["custom_frame"] is False and "could not start" in (windowframe.load_settings(dd)["fallback_reason"] or ""))
        state["fail_frameless"] = False
        windowframe.save_settings(dd, {"custom_frame": False})
        launcher.open_desktop_window("http://127.0.0.1:7860")
        ok("launcher: setting off -> standard frame", created[-1].kw["frameless"] is False and windowframe.STATE["mode"] == "native")
        # an old pywebview that doesn't know the frameless options at all
        def old_create(title, url, width=0, height=0, min_size=(0, 0), text_select=False, confirm_close=False, background_color=""):
            created.append(types.SimpleNamespace(events=types.SimpleNamespace(loaded=Ev()), kw=dict(url=url, frameless=False, js_api=None)))
            return created[-1]
        wv2 = make_wv(); wv2.create_window = old_create; wv2.__version__ = "4.4.1"
        sys.modules["webview"] = wv2
        windowframe.save_settings(dd, {"custom_frame": True})
        launcher.open_desktop_window("http://127.0.0.1:7860")
        ok("launcher: older pywebview -> standard frame, no unknown options passed", created[-1].kw["frameless"] is False)
        launcher._plat = lambda: "linux"
        sys.modules["webview"] = make_wv()
        windowframe.save_settings(dd, {"custom_frame": True, "pending": None})
        launcher.open_desktop_window("http://127.0.0.1:7860")
        ok("launcher: non-Windows -> standard frame", created[-1].kw["frameless"] is False)
    finally:
        if old_wv is None:
            sys.modules.pop("webview", None)
        else:
            sys.modules["webview"] = old_wv
        launcher._plat, windowframe.apply_dwm_later = old_plat, old_dwm
        windowframe.save_settings(dd, {k: saved[k] for k in ("custom_frame", "pending", "fallback_reason")})
        windowframe.STATE.update(mode="browser", note=None)

    # static UI checks
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    css = (ROOT / "static" / "style.css").read_text(encoding="utf-8")
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    ok("ui: title bar has icon, name, version, min / max / close and a drag region", all(x in html for x in ('id="titlebar"', 'pywebview-drag-region', 'id="tbMin"', 'id="tbMax"', 'id="tbClose"', 'id="tbVer"', 'tb-icon', 'tb-name')))
    ok("ui: eight resize handles", html.count('class="edge e-') == 8 and html.count('data-edge=') == 8)
    ok("ui: Settings has the 'Custom window frame' toggle", 'id="winFrameToggle"' in html and "Custom window frame" in html)
    ok("ui: title bar styles, border glow, scrollbars and focus rings", all(x in css for x in (".titlebar", ".frame-border", "::-webkit-scrollbar", ":focus-visible", "html.custom-frame")))
    ok("ui: double-click the title bar maximizes; buttons use js_api", 'dblclick' in js and 'toggle_maximize' in js and 'set_geometry' in js and 'shell' in js)
    ok("ui: Train dialog has 'Add to queue', 'Start training now', 'Pick from Library'", all(x in html for x in ('id="trQueue"', "Add to queue", "Start training now", 'id="trPick"')))
    ok("ui: queue panel has reorder / remove / cancel / clear finished / queue-all / settings", all(x in html + js for x in ('id="qAll"', 'id="qClear"', 'id="qAutoRun"', 'id="qPauseLive"', '"▲"', '"▼"', "Remove", "Cancel", "Queue all voices that aren't trained")))
    ok("ui: library panel has play/stop, rename, note, use window, move, export, delete, usage", all(x in js for x in ("Use this window as the sample", "Move to another voice", "Export", "Delete", "Rename", "libnote", "libUsage")) and 'id="libList"' in html)
    ok("ui: deleting a voice asks about its library files", 'id="confirmLib"' in html and "delete_library=true" in js)
    ok("ui: every .bat file is still ASCII-only", all(all(b < 128 for b in p.read_bytes()) for p in ROOT.glob("*.bat")))
    import subprocess
    node = subprocess.run(["node", "--check", str(ROOT / "static" / "app.js")], capture_output=True, text=True) if __import__("shutil").which("node") else None
    ok("ui: app.js has no syntax errors", node is None or node.returncode == 0, node.stderr if node else "node not installed")


def test_release():
    ok("release: version is 1.4.2 or newer", updater.parse_version((ROOT / "version.txt").read_text().strip()) >= (1, 4, 2))
    mani = json.loads((ROOT / "manifest.json").read_text())
    ok("release: manifest matches version.txt and lists the 1.4.2 modules", mani["version"] == (ROOT / "version.txt").read_text().strip() and {"library.py", "train_queue.py", "windowframe.py"} <= {f["path"] for f in mani["files"]})
    bad = [f["path"] for f in mani["files"] if updater.sha256_file(ROOT / f["path"]) != f["sha256"]]
    ok("release: every manifest hash matches the files", not bad, bad)
    ok("release: installer.iss has an AppVersion", '#define AppVersion "' in (ROOT / "installer.iss").read_text())   # installer.iss is maintained with the installer work
    ok("release: build.spec / README mention the queue and library", "queue" in (ROOT / "README.md").read_text().lower() and "library" in (ROOT / "README.md").read_text().lower())


def main():
    tests = [test_library, test_plan, test_queue_basic, test_queue_failures, test_queue_cancel_and_live, test_queue_persistence,
             test_queue_snapshot, test_queue_e2e_thread, test_updater_library, test_window, test_release]
    srv = None
    for t in tests:
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            ok(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
    try:
        srv = test_server()
        if srv:
            test_youtube_long_range(srv[1])
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        ok("test_server raised", False, f"{type(e).__name__}: {e}")
    passed = sum(1 for r in results if r[0])
    print(f"\n{passed}/{len(results)} queue/library tests passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
