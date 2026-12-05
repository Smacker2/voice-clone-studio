"""Tests for 1.4.6: streaming live mode (block framing, SOLA joins, jitter buffer, resampling, presets, step-down,
the streaming session with a fake Seed-VC engine, the worker protocol) and the virtual-mic loudness path
(normaliser, limiter, comfort noise, all-channel output). Runs on Linux without a GPU or sound card."""
from __future__ import annotations

import base64
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import test_training as TT  # noqa: E402  (sets VCS_DATA / VCS_SKIP_UPDATE, gives ok())

import live_stream as LS  # noqa: E402
import loudness as LD  # noqa: E402
import audio_out  # noqa: E402
import seedvc_engine  # noqa: E402

ok, results = TT.ok, TT.results
SR = 22050


def tone(n, sr=SR, f=220.0, amp=0.3, phase0=0):
    t = (np.arange(n) + phase0) / sr
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def speechy(seconds, sr=16000, f=150.0, amp=0.2, seed=1):
    """Voiced-ish test signal: harmonics with a syllable envelope."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 3.0 * t)
    y = sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 6))
    return (amp * env * y / 2.3 + 0.002 * rng.standard_normal(len(t))).astype(np.float32)


class FakeEngine:
    """Stands in for the Seed-VC worker: returns, for every block, exactly what the real model would cover
    (the last return_length units before the right context), but as a continuous sine at the model rate, so a
    correct joiner must produce one seamless sine."""

    def __init__(self, delay_s=0.0, fail=None):
        self.calls = 0
        self.delay_s = delay_s
        self.fail = fail
        self.started = []
        self.semitones = []

    def infer(self, window, g, semitones):
        self.calls += 1
        self.semitones.append(semitones)
        if self.fail and self.calls in self.fail:
            raise RuntimeError("boom")
        if self.delay_s:
            time.sleep(self.delay_s)
        return np.zeros(g.return_length * g.zc, np.float32), {"infer_s": self.delay_s}


# ----------------------------------------------------------------------------- geometry / framing
def test_geometry():
    g = LS.StreamGeometry("balanced", sr_out=SR)
    ok("geometry: block is a whole number of 20 ms units", g.block_frame % g.zc == 0 and g.block_16k % 320 == 0, g.public())
    ok("geometry: balanced = 300 ms blocks, 4 steps", g.block_frame == 15 * 441 and g.steps == 4)
    ok("geometry: worker returns block + crossfade + search", g.return_length * g.zc == g.block_frame + g.sola_buffer_frame + g.sola_search_frame)
    ok("geometry: 16 kHz window = context + returned + right context", g.window_16k == 320 * (g.skip_head + g.return_length + g.skip_tail))
    ok("geometry: ~2.5 s left context, DiT sees 0.5 s (ce_dit 2.0 s = 100 frames)", g.skip_head == 125 and g.ce_dit_frames == 100)
    ok("geometry: right context >= 1 unit (worker slices [-out-tail:-tail])", g.skip_tail >= 1)
    lo, sm = LS.StreamGeometry("low"), LS.StreamGeometry("smooth")
    ok("geometry: presets order by block size and steps", lo.block_s < g.block_s < sm.block_s and lo.steps <= g.steps <= sm.steps)
    ok("geometry: unknown preset -> balanced", LS.StreamGeometry("nope").preset == "balanced")
    ok("geometry: algorithmic delay = block + right ctx + crossfade hold", abs(g.algo_delay_s - (0.30 + 0.02 + (g.sola_buffer_frame + g.sola_search_frame) / SR)) < 1e-9)
    ok("presets: step-down order low -> balanced -> smooth -> none",
       LS.next_preset("low") == "balanced" and LS.next_preset("balanced") == "smooth" and LS.next_preset("smooth") is None)


def test_chunking():
    eng = FakeEngine()
    g = LS.StreamGeometry("balanced", sr_out=SR)
    seen = []

    def infer(w, geom, st):
        seen.append(w.copy())
        return eng.infer(w, geom, st)
    conv = LS.StreamConverter(infer, g)
    conv.gate.voiced = lambda x, t: True
    x = (np.arange(16000 * 2, dtype=np.float32) % 1000) / 1000.0    # ramp: position can be read back
    # irregular packet sizes (browser packets are never block aligned)
    pos, sizes, outs = 0, [640, 1600, 333, 4800, 17, 3000], []
    i = 0
    while pos < len(x):
        n = sizes[i % len(sizes)]; i += 1
        conv.push(x[pos:pos + n], t_arrival=pos / 16000); pos += n
        while (r := conv.step()) is not None:
            outs.append(r)
    nblocks = len(x) // g.block_16k
    ok("chunking: one block per block_16k samples regardless of packet sizes", len(outs) == nblocks, (len(outs), nblocks))
    ok("chunking: every output block has block_frame samples", all(len(r["audio"]) == g.block_frame for r in outs))
    ok("chunking: every window has the full window length", all(len(w) == g.window_16k for w in seen))
    k = 3
    end = (k + 1) * g.block_16k
    ok("chunking: window ends with the newest input (block k)", np.allclose(seen[k][-g.block_16k:], x[end - g.block_16k:end]))
    ok("chunking: window starts zero-padded before enough history", np.all(seen[0][: g.window_16k - g.block_16k] == 0))
    ok("chunking: leftover input stays pending", conv.pending_blocks() == 0 and conv._pending_n == len(x) - nblocks * g.block_16k)
    r = outs[2]
    ok("chunking: arrival time of the block's last sample is tracked", r["t_complete"] is not None and abs(r["t_complete"] - (3 * g.block_16k) / 16000) < 0.35, r["t_complete"])


def test_backlog_drop():
    g = LS.StreamGeometry("low", sr_out=SR)
    conv = LS.StreamConverter(FakeEngine().infer, g, max_backlog_blocks=2)
    conv.gate.voiced = lambda x, t: True
    conv.push(np.zeros(g.block_16k * 7, np.float32))
    r = conv.step()
    ok("backlog: falling behind skips to the newest blocks", r["dropped"] == 4 and conv.pending_blocks() == 2, (r["dropped"], conv.pending_blocks()))
    ok("backlog: skipped audio still enters the context window", conv._taken == g.block_16k * 5)


# ----------------------------------------------------------------------------- SOLA
def test_sola():
    g = LS.StreamGeometry("balanced", sr_out=SR)
    j = LS.SolaJoiner(g.block_frame, g.sola_buffer_frame, g.sola_search_frame)
    sig = tone(SR * 4, f=233.0)
    # chunk k covers [k*block - jitter_k, ...) : the real model's chunk start wanders a few samples (phase)
    rng = np.random.default_rng(3)
    out = []
    for k in range(10):
        start = k * g.block_frame + int(rng.integers(0, g.sola_search_frame))
        chunk = sig[start: start + g.return_length * g.zc]
        out.append(j.join(chunk))
    y = np.concatenate(out)
    d = np.abs(np.diff(y[g.block_frame:]))
    max_step = float(np.max(np.abs(np.diff(sig))))
    ok("sola: joined phase-jittered chunks have no jumps (max step <= a clean sine's)", d.max() <= max_step * 1.05, (float(d.max()), max_step))
    # offset search finds a known shift
    buf = sig[1000:1000 + g.sola_buffer_frame]
    head = sig[1000 - 137: 1000 - 137 + g.sola_buffer_frame + g.sola_search_frame]
    ok("sola: offset search finds the matching position", LS.sola_offset(head, buf) == 137, LS.sola_offset(head, buf))
    ok("sola: silent previous tail -> offset 0", LS.sola_offset(head, np.zeros_like(buf)) == 0)
    fi, fo = LS.fade_windows(64)
    ok("sola: fade windows sum to one", np.allclose(fi + fo, 1.0) and fi[0] == 0 and abs(fi[-1] - 1) < 1e-6)
    # voice -> silence -> voice is faded, not cut
    j2 = LS.SolaJoiner(g.block_frame, g.sola_buffer_frame, g.sola_search_frame)
    a = j2.join(sig[: g.return_length * g.zc])
    b = j2.join(np.zeros(g.return_length * g.zc, np.float32))
    ok("sola: speech into silence fades out over the crossfade", abs(b[0]) <= abs(a[-1]) + 0.05 and np.all(b[g.sola_buffer_frame:] == 0))
    j2.reset()
    c = j2.join(sig[: g.return_length * g.zc] + 0)
    ok("sola: after reset the voice fades in from zero", abs(c[0]) < 1e-6)
    ok("sola: short chunk is padded, still block_frame out", len(j2.join(np.ones(10, np.float32))) == g.block_frame)


def test_preset_switch_seamless():
    sig = tone(SR * 6, f=180.0)
    pos = [0]

    def infer(w, g, st):
        # model output aligned to the stream: next block starts where the last one ended
        start = pos[0]
        pos[0] += g.block_frame
        return sig[start: start + g.return_length * g.zc].copy(), {"infer_s": 0.01}
    g1 = LS.StreamGeometry("low", sr_out=SR)
    conv = LS.StreamConverter(infer, g1)
    conv.gate.voiced = lambda x, t: True
    out = []
    conv.push(np.zeros(g1.block_16k * 4, np.float32))
    while (r := conv.step()) is not None:
        out.append(r["audio"])
    g2 = LS.StreamGeometry("smooth", sr_out=SR)
    conv.set_geometry(g2)
    conv.push(np.zeros(g2.block_16k * 3, np.float32))
    while (r := conv.step()) is not None:
        out.append(r["audio"])
    y = np.concatenate(out)
    lens = [len(o) for o in out]
    d = np.abs(np.diff(y[g1.block_frame:]))
    ok("preset switch: block size changes mid-stream", lens[:4] == [g1.block_frame] * 4 and lens[4:] == [g2.block_frame] * 3, lens)
    ok("preset switch: no click at the switch", d.max() <= float(np.max(np.abs(np.diff(sig)))) * 1.05, float(d.max()))
    ok("preset switch: history kept (window still full of past input)", conv.hist[-g2.window_16k:].shape[0] == g2.window_16k)


def test_gate():
    g = LS.StreamGeometry("balanced", sr_out=SR)
    eng = FakeEngine()
    conv = LS.StreamConverter(eng.infer, g)
    conv.push(np.zeros(g.block_16k * 3, np.float32) + 0.0005)
    while conv.step() is not None:
        pass
    ok("gate: silence is never sent to the GPU", eng.calls == 0)
    conv.push(speechy(g.block_s * 2))
    while conv.step() is not None:
        pass
    # 1.4.7 pre-roll: the silent block just before speech is also converted so a word start is not cut off
    ok("gate: speech is converted (plus the pre-roll block before it)", eng.calls == 3, eng.calls)
    conv.push(np.zeros(g.block_16k, np.float32))
    conv.step()
    ok("gate: hangover keeps the word ending", eng.calls == 4, eng.calls)


# ----------------------------------------------------------------------------- jitter buffer / resampler
def test_jitter_buffer():
    jb = LS.JitterBuffer(48000, target_s=0.05)
    ok("jitter: silent while empty", np.all(jb.pull(480) == 0) and not jb.playing)
    jb.push(np.ones(4000, np.float32))
    pre = np.concatenate([jb.pull(480) for _ in range(5)])
    ok("jitter: starts with target_s of silence in front (the jitter cushion)", jb.playing and np.all(pre[:2400] == 0), int(np.argmax(pre > 0)))
    a = jb.pull(480)
    ok("jitter: then fades in", a[0] == 0 and a[-1] == 1.0)
    # bursty producer (one 300 ms block every 300 ms, +-40 ms jitter) vs steady consumer: no underruns
    jb2 = LS.JitterBuffer(48000, target_s=0.08)
    rng = np.random.default_rng(5)
    blk = 14400
    t_prod = [0.3 * k + float(rng.uniform(-0.035, 0.035)) for k in range(1, 40)]
    t = 0.0
    nxt = 0
    pulled = []
    while t < 11.0:
        while nxt < len(t_prod) and t_prod[nxt] <= t:
            jb2.push(np.full(blk, 0.5, np.float32)); nxt += 1
        pulled.append(jb2.pull(480)); t += 0.01
    y = np.concatenate(pulled)
    first = int(np.argmax(y > 0))
    steady = y[first + 1000: int(10.5 * 48000)]
    ok("jitter: steady output under +-35 ms producer jitter (no gaps)", jb2.underruns == 0 and np.all(steady > 0.49), jb2.stats())
    # underrun: tail is faded out, refill fades in (no clicks)
    jb3 = LS.JitterBuffer(48000, target_s=0.01, fade_s=0.005)
    jb3.push(np.ones(600, np.float32))
    jb3.pull(480)                               # the 10 ms start-up cushion
    o = jb3.pull(1000)
    ok("jitter: underrun fades out instead of cutting", jb3.underruns == 1 and o[599] < 0.05 and o[300] > 0.9, (o[599], o[300]))
    # overflow: latency is capped
    jb4 = LS.JitterBuffer(48000, target_s=0.05, max_s=0.3)
    for _ in range(10):
        jb4.push(np.ones(4800, np.float32))
    ok("jitter: overflow drops the oldest audio, latency capped", jb4.level_s() <= 0.3 and jb4.dropped_samples > 0, jb4.stats())


def test_resampler():
    sig = tone(22050 * 2, sr=22050, f=440.0)
    rs = LS.StreamResampler(22050, 48000)
    parts, pos = [], 0
    for n in [5512, 100, 7000, 6615, 3, 20000]:
        parts.append(rs.process(sig[pos:pos + n])); pos += n
    y = np.concatenate(parts)
    t = np.arange(len(y)) / 48000
    ref = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    err = float(np.max(np.abs(y - ref)))
    ok("resampler: blockwise output equals one continuous resample (phase kept)", err < 0.01, err)
    ok("resampler: output length matches the rate ratio", abs(len(y) - pos * 48000 / 22050) <= 2, (len(y), pos * 48000 / 22050))


# ----------------------------------------------------------------------------- RTF / step-down
def test_stepdown():
    mon = LS.RtfMonitor(window_s=3.0)
    sd = LS.StepDown(sustain_s=3.0, cooldown_s=5.0)
    t = 100.0
    for _ in range(30):                      # fast enough: 0.15 s per 0.3 s block
        mon.add(t, 0.15, 0.3); t += 0.3
        ok_ = sd.check(t, mon, "balanced")
    ok("rtf: measured real-time factor", abs(mon.rtf() - 0.5) < 1e-6 and mon.keeping_up() is True)
    ok("stepdown: keeping up -> no change", ok_ is None)
    acts = []
    for _ in range(30):                      # too slow: 0.4 s per 0.3 s block
        mon.add(t, 0.4, 0.3); t += 0.3
        a = sd.check(t, mon, "balanced")
        if a:
            acts.append((round(t - 100, 1), a))
    ok("stepdown: sustained RTF > 1 steps down one preset after ~3 s", len(acts) == 1 and acts[0][1] == {"action": "preset", "to": "smooth"}, acts)
    ok("rtf: falling behind reported", mon.keeping_up() is False)
    # brief hiccup (< sustain) does not step down
    mon2, sd2 = LS.RtfMonitor(), LS.StepDown()
    t = 0.0
    hits = []
    for k in range(40):
        slow = 10 <= k < 15
        mon2.add(t, 0.45 if slow else 0.1, 0.3); t += 0.3
        if (a := sd2.check(t, mon2, "low")):
            hits.append(a)
    ok("stepdown: a short hiccup does not change the preset", hits == [], hits)
    # at Smooth: suggest phrase mode once
    mon3, sd3 = LS.RtfMonitor(), LS.StepDown(cooldown_s=0.5)
    t = 0.0
    acts3 = []
    for _ in range(80):
        mon3.add(t, 0.8, 0.5); t += 0.5
        if (a := sd3.check(t, mon3, "smooth")):
            acts3.append(a)
    ok("stepdown: at Smooth it suggests Phrase mode (once)", acts3 == [{"action": "phrase"}], acts3)
    mon4, sd4 = LS.RtfMonitor(), LS.StepDown()
    acts4 = []
    for k in range(30):
        mon4.add(k * 0.2, 0.05, 0.18)
        mon4.add_drop(k * 0.2)
        if (a := sd4.check(k * 0.2 + 0.01, mon4, "low")):
            acts4.append(a)
    ok("stepdown: dropped blocks count as falling behind", acts4[:1] == [{"action": "preset", "to": "balanced"}], acts4)


# ----------------------------------------------------------------------------- streaming session (server)
class FakeRouterOut:
    def __init__(self):
        self.blocks = []
        self.browser = False

    def play_stream(self, pcm16, sr, jitter_s=0.07, chunk_id=None):
        self.blocks.append((pcm16.copy(), sr, jitter_s))
        return {"monitor": True, "virtual": True}

    def stream_level_s(self):
        return 0.05

    def stream_stats(self):
        return {"virtual": {"underruns": 0}}

    def monitor_in_browser(self):
        return self.browser


class Fx:
    bypass = False


class FakeEngines:
    """EngineManager stand-in speaking the real base64 protocol."""

    def __init__(self, infer_s=0.02, fail_calls=(), oom_calls=()):
        self.infer_s = infer_s
        self.fail_calls = set(fail_calls)
        self.oom_calls = set(oom_calls)
        self.calls = 0
        self.starts = []

    def stream_start(self, target, ref_s, checkpoint=None):
        self.starts.append((target, ref_s, checkpoint))
        return {"sr": SR, "trained": False}

    def stream_infer(self, b64, geom, semitones=0.0):
        self.calls += 1
        if self.calls in self.oom_calls:
            e = seedvc_engine.WorkerError("CUDA out of memory"); e.oom = True
            raise e
        if self.calls in self.fail_calls:
            raise seedvc_engine.WorkerError("worker died")
        w = np.frombuffer(base64.b64decode(b64), dtype="<i2")
        n = geom["return_length"] * (SR // 50)
        assert len(w) == 320 * (geom["skip_head"] + geom["return_length"] + geom["skip_tail"])
        y = (np.sin(np.arange(n) / 7.0) * 8000).astype("<i2")
        return {"sr": SR, "pcm16": base64.b64encode(y.tobytes()).decode(), "infer_s": self.infer_s, "timings": {}}


def test_runner():
    import server
    events = []
    eng, out = FakeEngines(), FakeRouterOut()
    r = server.LiveStreamRunner(events.append, "balanced", Path("/tmp/ref.wav"), None,
                                {"pitch_mode": "off", "pitch_manual": 0.0}, None, engine=eng, out=out, fx=Fx())
    r.start_engine()
    ok("runner: stream_start caches the reference with the preset's prompt length", eng.starts == [("/tmp/ref.wav", 4.0, None)])
    g = r.geom
    r.push(speechy(g.block_s * 4))
    res = [r.tick(0.01) for _ in range(4)]
    ok("runner: one converted block per tick, played through the router", eng.calls == 4 and len(out.blocks) == 4, (eng.calls, len(out.blocks)))
    ok("runner: blocks go out at the model rate with the preset's jitter buffer", out.blocks[0][1] == SR and out.blocks[0][2] == g.jitter_s)
    ok("runner: block length = block_frame", all(len(b[0]) == g.block_frame for b in out.blocks))
    lat = res[-1]["latency_ms"]
    ok("runner: end-to-end latency estimate includes block, context, GPU and buffers", lat >= g.algo_delay_s * 1000 + 50, lat)
    st = [e for e in events if isinstance(e, dict) and e.get("type") == "stream"]
    ok("runner: stats posted (rtf, keeping_up, latency)", st and "rtf" in st[-1] and "keeping_up" in st[-1] and "latency_ms" in st[-1], st[-1] if st else events)
    ok("runner: no browser blocks when the monitor is a real device", not any(isinstance(e, bytes) for e in events))
    out.browser = True
    r.push(speechy(g.block_s))
    r.tick(0.01)
    ok("runner: browser monitor gets a block header + pcm bytes", any(isinstance(e, dict) and e.get("type") == "block" for e in events) and isinstance(events[-1], bytes))
    # bypass: input flushed, nothing converted
    fx = Fx(); fx.bypass = True
    r.fx = fx
    n0 = eng.calls
    r.push(speechy(g.block_s * 2))
    r.tick(0.01)
    ok("runner: bypass flushes the stream and skips conversion", eng.calls == n0 and r.conv.pending_blocks() == 0)
    r.fx = Fx()
    # preset switch re-caches the reference with the new prompt length
    r.apply_preset("smooth")
    r.push(speechy(r.geom.block_s))
    r.tick(0.01)
    ok("runner: preset change re-runs stream_start with the new prompt length", eng.starts[-1][1] == 5.0 and r.geom.preset == "smooth", eng.starts)


def test_runner_stepdown_and_fallback():
    import server
    events = []
    eng = FakeEngines(infer_s=0.6)          # 0.6 s of GPU per 0.18 s block: hopeless at Low
    r = server.LiveStreamRunner(events.append, "low", Path("/tmp/ref.wav"), None, {"pitch_mode": "off"}, None,
                                engine=eng, out=FakeRouterOut(), fx=Fx())
    r.start_engine()
    clock = [1000.0]
    real_time = time.time
    server.time.time = lambda: clock[0]
    try:
        for _ in range(40):
            r.push(speechy(r.geom.block_s))
            r.tick(0.0)
            clock[0] += r.geom.block_s
    finally:
        server.time.time = real_time
    sd = [e for e in events if isinstance(e, dict) and e.get("type") == "stepdown"]
    ok("fallback: GPU too slow -> automatic step down with a message", sd and sd[0]["preset"] == "balanced" and "could not keep up" in sd[0]["message"], sd[:1])
    ok("fallback: the session keeps running on the easier preset", r.geom.preset in ("balanced", "smooth") and r.chosen == "low")
    # worker errors: three in a row -> phrase-mode fallback event
    events2 = []
    eng2 = FakeEngines(fail_calls={2, 3, 4})
    r2 = server.LiveStreamRunner(events2.append, "balanced", Path("/tmp/ref.wav"), None, {"pitch_mode": "off"}, None,
                                 engine=eng2, out=FakeRouterOut(), fx=Fx())
    r2.start_engine()
    for _ in range(4):
        r2.push(speechy(r2.geom.block_s))
        r2.tick(0.0)
    ok("fallback: repeated worker errors -> switch to Phrase mode", r2.failed and any(isinstance(e, dict) and e.get("type") == "_fallback" for e in events2))
    events3 = []
    eng3 = FakeEngines(oom_calls={1})
    r3 = server.LiveStreamRunner(events3.append, "low", Path("/tmp/ref.wav"), None, {"pitch_mode": "off"}, None,
                                 engine=eng3, out=FakeRouterOut(), fx=Fx())
    r3.start_engine()
    r3.push(speechy(r3.geom.block_s))
    r3.tick(0.0)
    ok("fallback: GPU out of memory -> easier preset, not a crash", r3.geom.preset == "balanced" and not r3.failed)


def test_runner_thread():
    import server
    events = []
    lock = threading.Lock()

    def post(e):
        with lock:
            events.append(e)
    eng, out = FakeEngines(), FakeRouterOut()
    r = server.LiveStreamRunner(post, "balanced", Path("/tmp/ref.wav"), None, {"pitch_mode": "off"}, None, engine=eng, out=out, fx=Fx())
    r.start_engine()
    r.start()
    x = speechy(1.5)
    for i in range(0, len(x), 640):          # 40 ms packets, as the browser sends them (sped up 20x)
        r.push(x[i:i + 640]); time.sleep(0.002)
    t_end = time.time() + 3
    while time.time() < t_end and len(out.blocks) < 5:
        time.sleep(0.02)
    r.stop(); r.join(2)
    ok("thread: converter thread drains the input while packets arrive", len(out.blocks) == 5, len(out.blocks))
    ok("thread: stops cleanly", not r.thread.is_alive())


def test_settings_and_server():
    s = seedvc_engine.VoiceSettings(Path(TT.TMP if hasattr(TT, "TMP") else "/tmp") / f"vs-{os.getpid()}.json")
    d = s.get()
    ok("settings: defaults are Streaming / Balanced, boost 0 dB, normalise on, comfort noise off",
       d["live_mode"] == "stream" and d["stream_preset"] == "balanced" and d["mic_boost_db"] == 0.0 and d["vmic_normalize"] is True and d["comfort_noise"] is False, d)
    s.update({"live_mode": "phrase", "stream_preset": "low", "mic_boost_db": 40})
    d = s.get()
    ok("settings: mode / preset saved, boost clamped to +18 dB", d["live_mode"] == "phrase" and d["stream_preset"] == "low" and d["mic_boost_db"] == 18.0, d)
    for bad in ({"live_mode": "x"}, {"stream_preset": "fast"}, {"comfort_noise": "yes"}, {"mic_boost_db": "loud"}):
        try:
            s.update(bad); good = False
        except ValueError:
            good = True
        ok(f"settings: rejects {bad}", good)
    ok("settings: corrupt values fall back", seedvc_engine.VoiceSettings.sanitize({"live_mode": 5, "mic_boost_db": float("nan")})["live_mode"] == "stream")
    ok("tiers: 8 GB card recommends Balanced streaming", seedvc_engine.TIERS["medium"]["stream_preset"] == "balanced")
    from fastapi.testclient import TestClient
    import server
    c = TestClient(server.app)
    r = c.post("/api/voice-settings", json={"mic_boost_db": 6, "comfort_noise": True, "stream_preset": "smooth"})
    ok("server: voice settings accept the new keys", r.status_code == 200 and r.json()["stream_preset"] == "smooth", r.text[:200])
    ok("server: boost / comfort noise reach the router", server.router.vmic.boost_db == 6.0 and server.router.vmic.comfort_noise is True)
    r = c.post("/api/voice-settings", json={"live_mode": "turbo"})
    ok("server: invalid live mode -> 400", r.status_code == 400)
    c.post("/api/voice-settings", json={"mic_boost_db": 0, "comfort_noise": False, "live_mode": "stream", "stream_preset": "balanced"})
    # ws: no GPU here -> streaming is unavailable -> phrase mode with a notice, session still works
    vid = "5e5e5e5e5e5e"
    TT.make_voice(server.VOICES, vid, 8.0)
    orig_resolve, orig_mic = server.ENGINES.resolve, server.MIC.apply
    orig_ensure = server.ensure_vc
    server.ENGINES.resolve = lambda start_install=False: {"engine": "freevc", "notice": None}
    server.MIC.apply = lambda: {"ok": True, "message": ""}
    server.ensure_vc = lambda: None
    try:
        with c.websocket_connect("/ws/live") as ws:
            ws.send_text(json.dumps({"type": "start", "voice_id": vid}))
            msgs = []
            for _ in range(10):
                m = ws.receive_json(); msgs.append(m)
                if m["type"] == "ready":
                    break
        ready = msgs[-1]
        ok("ws: without Seed-VC on a GPU, Live falls back to Phrase mode with a notice",
           ready["type"] == "ready" and ready["live_mode"] == "phrase" and ready["packet_ms"] == 100
           and any(m["type"] == "notice" and "Phrase mode" in m["message"] for m in msgs), msgs)
    finally:
        server.ENGINES.resolve, server.MIC.apply, server.ensure_vc = orig_resolve, orig_mic, orig_ensure
        server.ACTIVITY.live_exit() if server.ACTIVITY.live_active() else None
        server.MIC.restore()
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    ok("ui: mode and latency preset controls", 'id="modeSeg"' in html and 'data-p="low"' in html and 'data-p="smooth"' in html)
    ok("ui: live latency / RTF / keeping-up readouts", all(f'id="{i}"' in html for i in ("stLat", "stRtf", "stKeep", "stPreset")) and "showStream" in js)
    ok("ui: step-down and phrase suggestion handled", '"stepdown"' in js and '"suggest_mode"' in js and "packetMs" in js)
    ok("ui: mic boost slider + normalise + comfort noise (off by default)", 'id="micBoost"' in html and 'id="vmNormalize"' in html and 'id="comfortNoise">' in html)
    ok("ui: Discord tip (Krisp, echo cancellation, AGC, sensitivity / push to talk)",
       all(w in html for w in ("Krisp", "Echo Cancellation", "Automatic Gain Control", "Push to Talk", "input sensitivity")))


def test_worker_protocol():
    """The worker's stream commands, with a stand-in engine (no torch needed)."""
    import seedvc_worker as W

    class E:
        sr = SR
        def stream_start(self, target, ref_s, ck):
            self.args = (target, ref_s, ck); return {"sr": SR, "prompt_frames": 100}
        def stream_infer(self, w, sh, st, rl, ce, steps, cfg, semis):
            self.inf = (len(w), sh, st, rl, ce, steps, cfg, semis)
            return np.full(rl * (SR // 50), 0.5, np.float32), {"diffusion": 0.01}
        def stream_stop(self):
            self.stopped = True
    e = E()
    r = W.handle_stream(e, "stream_start", {"target": "x.wav", "max_ref_s": 3})
    ok("worker: stream_start passes target and prompt length", e.args == ("x.wav", 3.0, None) and r["sr"] == SR)
    w = (np.zeros(320 * 143) + 0.25 * 32767).astype("<i2")
    r = W.handle_stream(e, "stream_infer", {"pcm16": base64.b64encode(w.tobytes()).decode(), "skip_head": 125, "skip_tail": 1,
                                            "return_length": 17, "ce_dit_frames": 100, "diffusion_steps": 6, "cfg_rate": 0.7})
    y = np.frombuffer(base64.b64decode(r["pcm16"]), dtype="<i2")
    ok("worker: stream_infer decodes the window and returns int16 audio", e.inf[:7] == (320 * 143, 125, 1, 17, 100, 6, 0.7) and len(y) == 17 * 441 and abs(int(y[0]) - 16383) <= 1, e.inf)
    W.handle_stream(e, "stream_stop", {})
    ok("worker: stream_stop", getattr(e, "stopped", False))
    src = (ROOT / "seedvc_worker.py").read_text(encoding="utf-8")
    ok("worker: streaming follows real-time-gui (prompt cached, ce/DiT split, tail slice)",
       "def stream_infer" in src and "ce_dit_frames" in src and "wave[-out_len - tail: -tail]" in src and "self._stream =" in src)


# ----------------------------------------------------------------------------- virtual-mic loudness
def test_loudness():
    sr = 48000
    t = np.arange(sr * 2) / sr
    x = 0.1 * np.sin(2 * np.pi * 1000 * t)
    l = LD.loudness_lufs(x, sr)
    ok("lufs: 1 kHz sine at -20 dBFS peak measures about -23 LUFS", abs(l - (-23.0)) < 0.6, l)
    ok("lufs: K-weighting boosts highs, cuts lows", LD.k_weight_gain(np.array([8000]))[0] > 2.0 and LD.k_weight_gain(np.array([30]))[0] < 0.3)
    p = LD.VmicProcessor(seed=1)
    quiet = speechy(8.0, sr=22050, amp=0.08, seed=2)
    out = []
    for i in range(0, len(quiet), 6615):              # 300 ms blocks, as streaming sends them
        out.append(p.process(quiet[i:i + 6615], 22050))
    y = np.concatenate(out)
    lt = LD.loudness_lufs(y[-22050 * 3:], 22050)
    ok("normaliser: quiet converted speech is raised to about -16 LUFS", abs(lt - LD.TARGET_LUFS) < 2.0, (round(LD.loudness_lufs(quiet, 22050), 1), round(lt, 1)))
    ok("limiter: peaks never above -1 dBFS", float(np.max(np.abs(y))) <= LD.db_to_lin(-1.0) + 1e-6, float(np.max(np.abs(y))))
    jumps = [abs(float(y[k * 6615]) - float(y[k * 6615 - 1])) for k in range(1, len(out))]
    inner = float(np.percentile(np.abs(np.diff(y)), 99.9))
    ok("normaliser: gain moves smoothly across blocks (no steps at block edges)", max(jumps) <= inner * 1.5 + 1e-3, (max(jumps), inner))
    loud = speechy(4.0, sr=22050, amp=0.95, seed=3) * 1.4
    p2 = LD.VmicProcessor()
    y2 = np.concatenate([p2.process(loud[i:i + 6615], 22050) for i in range(0, len(loud), 6615)])
    ok("limiter: hot input (clipping) is held under -1 dBFS", float(np.max(np.abs(y2))) <= LD.db_to_lin(-1.0) + 1e-6)
    ok("normaliser: loud input is turned down toward the target", LD.loudness_lufs(y2[-22050 * 2:], 22050) < LD.loudness_lufs(loud[-22050 * 2:], 22050) - 3)
    p3 = LD.VmicProcessor()
    sil = np.zeros(22050, np.float32) + 1e-4 * np.random.default_rng(1).standard_normal(22050).astype(np.float32)
    y3 = p3.process(sil, 22050)
    ok("normaliser: silence / room noise is not pumped up", float(np.max(np.abs(y3))) < 1e-3 and p3.gain_db == 0.0)
    p4 = LD.VmicProcessor(normalize=False, boost_db=6)
    y4 = p4.process(np.full(2205, 0.1, np.float32), 22050)
    ok("boost: +6 dB doubles the level when normalising is off", abs(float(y4[-1]) - 0.1995) < 0.01, float(y4[-1]))
    p4.set_boost(99)
    ok("boost: clamped to the slider range", p4.boost_db == LD.BOOST_RANGE[1])
    p5 = LD.VmicProcessor(comfort_noise=True, seed=4)
    y5 = p5.process(np.zeros(22050, np.float32), 22050)
    rms = float(np.sqrt(np.mean(y5 ** 2)))
    ok("comfort noise: very low floor (about -70 dBFS) only when switched on", 1e-4 < rms < 1e-3 and LD.VmicProcessor().process(np.zeros(100, np.float32), 22050).any() == False, rms)


def test_router_vmic_and_channels():
    r = audio_out.Router()
    r.backend = "mock"
    r.mock_devices = [{"id": "mock:spk", "name": "Speakers (Razer USB Sound Card)", "raw": "spk", "default": True, "virtual": False},
                      {"id": "mock:cable", "name": "CABLE Input (VB-Audio Virtual Cable)", "raw": "cable", "default": False, "virtual": True}]
    r.cfg.update(monitor_device="mock:spk", monitor_chosen=True, virtual_device="mock:cable", monitor_volume=1.0)
    r._mon = None
    quiet = (speechy(2.0, sr=22050, amp=0.03) * 32767).astype(np.int16)
    for i in range(0, len(quiet), 6615):
        r.play_stream(quiet[i:i + 6615], 22050, jitter_s=0.07)
    time.sleep(0.6)
    mon, vir = r.sinks.get("monitor"), r.sinks.get("virtual")
    m = np.concatenate([x[2] for x in mon.received]).astype(np.float32) / 32768
    v = np.concatenate([x[2] for x in vir.received]).astype(np.float32) / 32768
    ok("router: streaming blocks reach both sinks through the stream path", mon.stream_blocks > 0 and vir.stream_blocks > 0)
    ok("router: virtual mic is louder than the raw conversion (normalised)", np.sqrt(np.mean(v[-22050:] ** 2)) > 3 * np.sqrt(np.mean(m[-22050:] ** 2)))
    ok("router: monitor is left untouched", np.allclose(m, quiet.astype(np.float32) / 32768, atol=1.5 / 32768))
    ok("router: virtual mic peaks under -1 dBFS", float(np.max(np.abs(v))) <= LD.db_to_lin(-1.0) + 2 / 32768)
    j = r.set_vmic(boost_db=-3, normalize=False, comfort_noise=False)
    ok("router: set_vmic updates the processor", j["boost_db"] == -3 and j["normalize"] is False)
    r.close()
    ok("channels: virtual cable is opened with all its channels first (16-ch CABLE In)", audio_out.channel_candidates("virtual", 16)[0] == 16)
    ok("channels: renamed stereo cable -> 2, mono -> 1", audio_out.channel_candidates("virtual", 2) == [2, 1] and audio_out.channel_candidates("virtual", 1) == [1])
    ok("channels: monitor stays stereo", audio_out.channel_candidates("monitor", 8) == [2, 1])
    f = audio_out.fill_channels(np.arange(4, dtype=np.float32), 16)
    ok("channels: the same audio on every channel", f.shape == (4, 16) and np.all(f[:, 15] == f[:, 0]) and f.flags["C_CONTIGUOUS"])


def test_sounddevice_sink_with_fake_portaudio():
    """SoundDeviceSink against a fake sounddevice module: native rate, all channels, callback stream, fallbacks."""
    import types
    opened = []

    class FakeStream:
        def __init__(self, device=None, samplerate=None, channels=None, dtype=None, latency=None, callback=None):
            if channels == 16 and fake.refuse16:
                raise RuntimeError("Invalid number of channels")
            self.kw = dict(device=device, samplerate=samplerate, channels=channels, callback=callback)
            opened.append(self)
            self.written = []
        def start(self): pass
        def stop(self): pass
        def close(self): pass
        def write(self, x): self.written.append(x.copy())

    fake = types.ModuleType("sounddevice")
    fake.refuse16 = False
    fake.OutputStream = FakeStream
    fake.query_devices = lambda idx=None: {"default_samplerate": 44100.0, "max_output_channels": 16, "name": "CABLE In 16ch"}
    real = sys.modules.get("sounddevice")
    sys.modules["sounddevice"] = fake
    orig_refresh, orig_resolve = audio_out._sd_refresh, audio_out.resolve_sd_index
    audio_out._sd_refresh = lambda force=False: True
    audio_out.resolve_sd_index = lambda dev: 7
    try:
        s = audio_out.SoundDeviceSink("virtual", "sdn:CABLE In 16ch", "x")
        s.write((np.ones(2205) * 1000).astype(np.int16), 22050, 1.0)
        st = opened[-1]
        ok("sd sink: phrase writes open the cable at its native rate with all 16 channels", st.kw["samplerate"] == 44100 and st.kw["channels"] == 16 and st.written[0].shape[1] == 16)
        ok("sd sink: every channel carries the signal", np.allclose(st.written[0][:, 0], st.written[0][:, 15]) and abs(float(st.written[0][100, 9]) - 1000 / 32768) < 1e-3)
        s.write_stream((np.ones(6615) * 2000).astype(np.int16), 22050, 1.0, {"jitter_s": 0.05})
        cb = opened[-1]
        ok("sd sink: streaming switches to a callback stream (16 ch, native rate)", cb.kw["callback"] is not None and cb.kw["channels"] == 16 and s.stream is None)
        out = np.zeros((441, 16), np.float32)
        for _ in range(7):                      # 50 ms start-up cushion, then audio
            cb.kw["callback"](out, 441, None, None)
        ok("sd sink: callback fills all channels from the jitter buffer", np.all(out[:, 3] == out[:, 0]) and float(out[-1, 0]) > 0.05, float(out[-1, 0]))
        s.comfort_noise = True
        s.jbuf.buf = np.zeros(0, np.float32); s.jbuf.playing = False
        out2 = np.zeros((441, 16), np.float32)
        cb.kw["callback"](out2, 441, None, None)
        ok("sd sink: comfort noise fills gaps when switched on", 0 < float(np.max(np.abs(out2))) < 0.01)
        s.close()
        fake.refuse16 = True
        opened.clear()
        s2 = audio_out.SoundDeviceSink("virtual", "sdn:x", "x")
        s2.write((np.ones(100) * 1000).astype(np.int16), 22050, 1.0)
        ok("sd sink: a driver that refuses 16 channels falls back to fewer", opened and opened[-1].kw["channels"] == 8)
        s2.close()
        fake.query_devices = lambda idx=None: {"default_samplerate": 48000.0, "max_output_channels": 2, "name": "Speakers (Razer)"}
        opened.clear()
        s3 = audio_out.SoundDeviceSink("monitor", "sdn:spk", "x")
        s3.write((np.ones(100) * 1000).astype(np.int16), 22050, 1.0)
        ok("sd sink: monitor opens stereo at the device rate", opened[-1].kw["channels"] == 2 and opened[-1].kw["samplerate"] == 48000)
        s3.close()
    finally:
        audio_out._sd_refresh, audio_out.resolve_sd_index = orig_refresh, orig_resolve
        if real is not None:
            sys.modules["sounddevice"] = real
        else:
            sys.modules.pop("sounddevice", None)


def test_ws_streaming():
    """Full /ws/live session in streaming mode with a fake Seed-VC engine and mock audio devices."""
    from fastapi.testclient import TestClient
    import server
    c = TestClient(server.app)
    vid = "6f6f6f6f6f6f"
    TT.make_voice(server.VOICES, vid, 8.0)
    fe = FakeEngines()
    E = server.ENGINES
    saved = dict(resolve=E.resolve, warm=E.warm, ss=E.stream_start, si=E.stream_infer, st=E.stream_stop,
                 info=dict(E.worker.info), mic=server.MIC.apply, play=server.router.play_stream)
    played = []
    E.resolve = lambda start_install=False: {"engine": "seedvc", "notice": None}
    E.warm = lambda: {"device": "cuda"}
    E.worker.info = {"device": "cuda:0"}
    E.stream_start, E.stream_infer, E.stream_stop = fe.stream_start, fe.stream_infer, lambda: None
    server.MIC.apply = lambda: {"ok": True, "message": ""}
    server.router.play_stream = lambda pcm, sr, jitter_s=0.07, chunk_id=None: played.append((len(pcm), sr, chunk_id)) or {"monitor": True, "virtual": True}
    try:
        with c.websocket_connect("/ws/live") as ws:
            ws.send_text(json.dumps({"type": "start", "voice_id": vid}))
            ready = None
            for _ in range(10):
                m = ws.receive_json()
                if m["type"] == "ready":
                    ready = m; break
            ok("ws stream: ready in streaming mode with 40 ms packets", ready and ready["live_mode"] == "stream" and ready["packet_ms"] == 40 and ready["stream"]["preset"] == "balanced", ready)
            x = (speechy(1.6) * 32767).astype("<i2")
            for i in range(0, len(x), 640):
                ws.send_bytes(x[i:i + 640].tobytes())
            time.sleep(0.7)                      # stats are sent at most twice a second, on the next block
            y = (speechy(0.6, seed=9) * 32767).astype("<i2")
            for i in range(0, len(y), 640):
                ws.send_bytes(y[i:i + 640].tobytes())
            got = []
            for _ in range(40):
                m = ws.receive_json()
                got.append(m)
                if m["type"] == "stream" and m.get("blocks", 0) >= 3:
                    break
            st = [m for m in got if m["type"] == "stream"]
            ok("ws stream: stats arrive (latency, rtf, keeping up)", st and st[-1]["rtf"] is not None and st[-1]["latency_ms"] and st[-1]["keeping_up"] is True, st[-1] if st else got[-3:])
            ok("ws stream: converted blocks go to the router's stream path", len(played) >= 3 and played[0][1] == SR, played[:3])
            ws.send_text(json.dumps({"type": "preset", "preset": "smooth"}))
            for _ in range(50):
                m = ws.receive_json()
                if m["type"] == "preset":
                    break
            ok("ws stream: preset can be changed mid-session", m["type"] == "preset" and m["stream"]["preset"] == "smooth", m)
    finally:
        E.resolve, E.warm, E.stream_start, E.stream_infer, E.stream_stop = saved["resolve"], saved["warm"], saved["ss"], saved["si"], saved["st"]
        E.worker.info = saved["info"]
        server.MIC.apply = saved["mic"]
        server.router.play_stream = saved["play"]
        time.sleep(0.3)
        server.MIC.restore()
    ok("ws stream: Live activity released after the socket closes", not server.ACTIVITY.live_active())


def main():
    tests = [test_geometry, test_chunking, test_backlog_drop, test_sola, test_preset_switch_seamless, test_gate,
             test_jitter_buffer, test_resampler, test_stepdown, test_runner, test_runner_stepdown_and_fallback,
             test_runner_thread, test_worker_protocol, test_loudness, test_router_vmic_and_channels,
             test_sounddevice_sink_with_fake_portaudio, test_settings_and_server, test_ws_streaming]
    for t in tests:
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback; traceback.print_exc()
            ok(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
    passed = sum(1 for r in results if r[0])
    print(f"\n{passed}/{len(results)} streaming/1.4.6 tests passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
