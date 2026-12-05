"""Tests for 1.4.7 mic sensitivity: input gain, soft limiter, voice-detection threshold,
streaming pre-roll, auto-calibration math, and persistence (voice-settings.json + API).
Runs on Linux without a GPU or a sound card."""
from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import test_training as TT  # noqa: E402  (sets VCS_DATA / VCS_SKIP_UPDATE, gives ok())

import mic_sens as MS  # noqa: E402
import live_stream as LS  # noqa: E402
import seedvc_engine  # noqa: E402
import server  # noqa: E402

ok, results = TT.ok, TT.results
IN_SR = 16000


def tone(n, sr=IN_SR, f=180.0, amp=0.05):
    t = np.arange(n) / sr
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def noise(n, amp=0.002, seed=3):
    return (amp * np.random.default_rng(seed).standard_normal(n)).astype(np.float32)


def test_gain_and_limiter():
    x = tone(IN_SR, amp=0.1)
    y0 = MS.apply_gain(x, 0.0)
    ok("gain: 0 dB leaves a quiet signal unchanged", np.allclose(y0, x, atol=1e-7))
    y6 = MS.apply_gain(x, 6.0)
    ok("gain: +6 dB is about 2x", abs(MS.rms(y6) / MS.rms(x) - MS.db_to_amp(6.0)) < 0.02, MS.rms(y6) / MS.rms(x))
    y24 = MS.apply_gain(x, 24.0)
    ok("gain: +24 dB is allowed", MS.clamp_gain_db(24) == 24.0 and MS.rms(y24) > MS.rms(y6))
    ok("gain: above +24 dB is clamped", MS.clamp_gain_db(40) == 24.0 and MS.clamp_gain_db(-3) == 0.0)
    ok("gain: NaN falls back to 0", MS.clamp_gain_db(float("nan")) == 0.0)

    hot = tone(IN_SR, amp=0.8)
    limited = MS.apply_gain(hot, 24.0)
    peak = float(np.max(np.abs(limited)))
    ok("limiter: a boosted hot signal never hard-clips past 1.0", peak <= 1.0 + 1e-6, peak)
    ok("limiter: soft-clip stays at or under the ceiling on typical peaks", peak <= 1.0)
    # below the ceiling, the limiter must not change the waveform
    quiet = tone(IN_SR, amp=0.2)
    raw = quiet * MS.db_to_amp(6.0)
    out = MS.apply_gain(quiet, 6.0)
    ok("limiter: signal under the ceiling is a clean gain (no soft-clip)", np.allclose(out, raw, atol=1e-6))
    # a single spike is softened, not hard clipped to a square
    spike = np.zeros(2048, np.float32); spike[1000] = 5.0
    sl = MS.soft_limit(spike)
    ok("limiter: a huge spike is folded into (ceiling, 1]", MS.LIMITER_CEILING < sl[1000] <= 1.0, float(sl[1000]))
    ok("limiter: samples under the ceiling stay put", sl[0] == 0.0 and abs(sl[999]) < 1e-8)


def test_threshold_and_display():
    ok("threshold: default is more sensitive than the old 0.012 floor",
       MS.DEFAULT_THRESHOLD < 0.012 and MS.DEFAULT_THRESHOLD == 0.008)
    ok("threshold: clamp respects the published range",
       MS.clamp_threshold(0.0001) == MS.VAD_THRESHOLD_RANGE[0]
       and MS.clamp_threshold(1.0) == MS.VAD_THRESHOLD_RANGE[1]
       and MS.clamp_threshold(float("nan")) == MS.DEFAULT_THRESHOLD)
    ok("display: default threshold sits at 4.8% of the meter",
       abs(MS.threshold_display(MS.DEFAULT_THRESHOLD) - 0.048) < 1e-9)
    ok("display: rms 1/6 fills the meter, louder is clipped to 1",
       MS.display_level(1.0 / 6.0) == 1.0 and MS.display_level(1.0) == 1.0 and MS.display_level(0.0) == 0.0)
    quiet = tone(480, amp=0.004)   # rms ~ 0.0028, below default 0.008
    loud = tone(480, amp=0.05)     # rms ~ 0.035
    ok("gate helper: quiet frame is not voiced at the default threshold",
       not MS.any_voiced(quiet, MS.DEFAULT_THRESHOLD))
    ok("gate helper: louder frame is voiced at the default threshold",
       MS.any_voiced(loud, MS.DEFAULT_THRESHOLD))
    ok("gate helper: lowering the threshold makes the quiet frame voiced",
       MS.any_voiced(quiet, 0.002))
    # engine settings stay in sync with this module (seedvc_engine cannot import numpy)
    ok("constants: seedvc_engine ranges match mic_sens",
       seedvc_engine.INPUT_GAIN_RANGE == MS.INPUT_GAIN_RANGE
       and seedvc_engine.VAD_THRESHOLD_RANGE == MS.VAD_THRESHOLD_RANGE
       and seedvc_engine.LEVEL_SCALE == MS.LEVEL_SCALE
       and seedvc_engine.VOICE_SETTINGS_DEFAULTS["vad_threshold"] == MS.DEFAULT_THRESHOLD)


def test_phrase_segmenter_threshold():
    seg = server.PhraseSegmenter(threshold=0.02)
    # 200 ms of quiet then a clearly voiced vowel, then a pause long enough to end the phrase
    quiet = noise(int(0.25 * IN_SR), amp=0.002)
    vowel = tone(int(0.5 * IN_SR), amp=0.08)
    pause = noise(int(0.6 * IN_SR), amp=0.002)
    done, _ = seg.feed(np.concatenate([quiet, vowel, pause]))
    ok("phrase: a mid-level voice is captured at a mid threshold", len(done) == 1 and done[0][0].size > IN_SR * 0.4, len(done))
    # same audio, a high threshold misses it
    seg2 = server.PhraseSegmenter(threshold=0.07)
    done2, _ = seg2.feed(np.concatenate([quiet, vowel, pause]))
    ok("phrase: a high threshold misses a quieter voice", len(done2) == 0, len(done2))
    # pre-roll keeps audio from before the first voiced frame
    start = np.where(np.abs(done[0][0]) > 0.01)[0]
    # the phrase should start before the vowel (quiet preroll is present)
    ok("phrase: pre-roll is kept before the first voiced frame", start.size and start[0] < int(0.25 * IN_SR), int(start[0]) if start.size else None)
    # live threshold change
    seg3 = server.PhraseSegmenter(threshold=0.07)
    seg3.set_threshold(0.01)
    done3, _ = seg3.feed(np.concatenate([quiet, vowel, pause]))
    ok("phrase: set_threshold mid-lifetime takes effect without a restart", len(done3) == 1)


def test_stream_gate_threshold_and_preroll():
    g = LS.StreamGeometry("balanced", sr_out=22050)

    # A quiet voice below the old 0.012 floor, above the new 0.008 default, is now converted.
    quiet_speech = tone(g.block_16k, amp=0.015)  # rms ~ 0.0106
    eng = LS  # just to use Fake? we'll use a local engine
    class Eng:
        def __init__(self):
            self.calls = 0
            self.windows = []
        def infer(self, window, geom, st):
            self.calls += 1
            self.windows.append(window.copy())
            return np.zeros(geom.return_length * geom.zc, np.float32), {"infer_s": 0.0}

    e_old = Eng()
    conv_old = LS.StreamConverter(e_old.infer, g, gate=LS.EnergyGate(threshold=0.012, preroll_s=0.0, hangover_s=0.0))
    conv_old.push(np.concatenate([noise(g.block_16k, 0.001), quiet_speech, quiet_speech]))
    while conv_old.step() is not None:
        pass
    e_new = Eng()
    conv_new = LS.StreamConverter(e_new.infer, g, gate=LS.EnergyGate(threshold=0.008, preroll_s=0.0, hangover_s=0.0))
    conv_new.push(np.concatenate([noise(g.block_16k, 0.001), quiet_speech, quiet_speech]))
    while conv_new.step() is not None:
        pass
    ok("stream gate: default-like 0.008 picks up a voice the old 0.012 floor missed",
       e_old.calls == 0 and e_new.calls >= 2, (e_old.calls, e_new.calls))

    # Pre-roll: a below-threshold consonant just before a vowel is converted once speech follows.
    consonant = tone(g.block_16k, amp=0.006)   # rms ~ 0.0042, under 0.008
    vowel = tone(g.block_16k, amp=0.05)
    e = Eng()
    conv = LS.StreamConverter(e.infer, g, gate=LS.EnergyGate(threshold=0.008, preroll_s=0.20, hangover_s=0.0))
    # one block of room noise, then the quiet consonant, then two vowel blocks
    conv.push(np.concatenate([noise(g.block_16k, 0.001), consonant, vowel, vowel]))
    results_steps = []
    while (r := conv.step()) is not None:
        results_steps.append(r)
    voiced_n = sum(1 for r in results_steps if r["voiced"])
    ok("stream pre-roll: the quiet block before the vowel is converted",
       voiced_n >= 3 and e.calls >= 3, (voiced_n, e.calls, [r["voiced"] for r in results_steps]))
    # without pre-roll the consonant block is dropped
    e2 = Eng()
    conv2 = LS.StreamConverter(e2.infer, g, gate=LS.EnergyGate(threshold=0.008, preroll_s=0.0, hangover_s=0.0))
    conv2.push(np.concatenate([noise(g.block_16k, 0.001), consonant, vowel, vowel]))
    steps2 = []
    while (r := conv2.step()) is not None:
        steps2.append(r)
    ok("stream pre-roll: without look-ahead the quiet consonant is skipped",
       sum(1 for r in steps2 if r["voiced"]) == 2, [r["voiced"] for r in steps2])

    # Hangover of 300 ms keeps one silent 300 ms block after speech (balanced block = 0.30 s)
    e3 = Eng()
    conv3 = LS.StreamConverter(e3.infer, g, gate=LS.EnergyGate(threshold=0.008, preroll_s=0.0, hangover_s=0.30))
    conv3.push(np.concatenate([vowel, vowel, noise(g.block_16k, 0.001)]))
    steps3 = []
    while (r := conv3.step()) is not None:
        steps3.append(r)
    ok("stream hangover: a 300 ms silent block after speech is still converted",
       e3.calls == 3 and steps3[-1]["voiced"] is True, (e3.calls, [r["voiced"] for r in steps3]))

    # Mid-session threshold change (no converter restart)
    e4 = Eng()
    gate = LS.EnergyGate(threshold=0.05, preroll_s=0.0, hangover_s=0.0)
    conv4 = LS.StreamConverter(e4.infer, g, gate=gate)
    mid = tone(g.block_16k, amp=0.03)  # rms ~ 0.021, below 0.05, above 0.008
    conv4.push(np.concatenate([mid, mid]))
    while conv4.step() is not None:
        pass
    missed = e4.calls
    gate.set_threshold(0.008)
    conv4.push(np.concatenate([mid, mid]))
    while conv4.step() is not None:
        pass
    ok("stream gate: set_threshold takes effect on the next block, no restart",
       missed == 0 and e4.calls >= 2, (missed, e4.calls))


def test_calibration_math():
    # Quiet room + quiet talker: should boost toward the target and set a threshold above the noise.
    sil = noise(int(3.0 * IN_SR), amp=0.002, seed=1)
    sp = tone(int(3.0 * IN_SR), amp=0.02, f=140.0) + noise(int(3.0 * IN_SR), amp=0.002, seed=2)
    r = MS.calibrate(sil, sp)
    ok("calibrate: quiet talker succeeds", r["ok"] is True, r)
    ok("calibrate: gain is boosted (but within 0..24 dB)", 0 < r["input_gain_db"] <= 24, r["input_gain_db"])
    g = MS.db_to_amp(r["input_gain_db"])
    speech_after = r["speech_rms"] * g
    ok("calibrate: post-gain speech is near the target (or as close as +24 dB allows)",
       abs(speech_after - MS.CALIB_TARGET_RMS) / MS.CALIB_TARGET_RMS < 0.15, (speech_after, r))
    ok("calibrate: threshold sits above the post-gain noise and below post-gain speech",
       r["noise_rms"] * g < r["vad_threshold"] < r["speech_rms"] * g, (r["vad_threshold"], r["noise_rms"] * g, r["speech_rms"] * g))

    # Already-loud talker: gain stays 0 (the slider cannot attenuate)
    sil2 = noise(int(3.0 * IN_SR), amp=0.002, seed=4)
    sp2 = tone(int(3.0 * IN_SR), amp=0.25, f=140.0)
    r2 = MS.calibrate(sil2, sp2)
    ok("calibrate: a loud talker is not attenuated (gain stays 0 dB)", r2["ok"] and r2["input_gain_db"] == 0.0, r2)

    # Speech no louder than the room: fail clearly
    r3 = MS.calibrate(sil, sil.copy())
    ok("calibrate: silence-as-speech is rejected", r3["ok"] is False and "background" in r3["message"].lower(), r3["message"])

    r4 = MS.calibrate(tone(100), sp)
    ok("calibrate: a too-short quiet sample is rejected", r4["ok"] is False and "short" in r4["message"].lower(), r4["message"])


def test_persistence_and_api():
    path = Path(TT.TMP if hasattr(TT, "TMP") else "/tmp") / f"mic-sens-{os.getpid()}.json"
    s = seedvc_engine.VoiceSettings(path)
    d = s.get()
    ok("settings: input gain defaults to 0 dB, threshold 0.008, AGC / NS / EC on",
       d["input_gain_db"] == 0.0 and abs(d["vad_threshold"] - 0.008) < 1e-12
       and d["auto_gain_control"] is True and d["noise_suppression"] is True and d["echo_cancellation"] is True, d)
    s.update({"input_gain_db": 30, "vad_threshold": 0.003, "auto_gain_control": False, "noise_suppression": False})
    d = s.get()
    ok("settings: gain is clamped to +24 dB and threshold / toggles are saved",
       d["input_gain_db"] == 24.0 and abs(d["vad_threshold"] - 0.003) < 1e-12
       and d["auto_gain_control"] is False and d["noise_suppression"] is False, d)
    # persist to disk and reload
    s2 = seedvc_engine.VoiceSettings(path)
    d2 = s2.get()
    ok("settings: values survive a reload from data/voice-settings.json",
       d2["input_gain_db"] == 24.0 and abs(d2["vad_threshold"] - 0.003) < 1e-12 and d2["auto_gain_control"] is False, d2)
    for bad in ({"input_gain_db": "loud"}, {"vad_threshold": "low"}, {"auto_gain_control": "yes"}):
        try:
            s.update(bad); good = False
        except ValueError:
            good = True
        ok(f"settings: rejects {bad}", good)
    ok("settings: corrupt gain / threshold fall back",
       seedvc_engine.VoiceSettings.sanitize({"input_gain_db": float("nan"), "vad_threshold": -1})["input_gain_db"] == 0.0
       and abs(seedvc_engine.VoiceSettings.sanitize({"vad_threshold": "nope"})["vad_threshold"] - 0.008) < 1e-12)

    from fastapi.testclient import TestClient
    c = TestClient(server.app)
    r = c.post("/api/voice-settings", json={"input_gain_db": 9, "vad_threshold": 0.005, "noise_suppression": False})
    ok("server: voice settings accept the mic-sensitivity keys",
       r.status_code == 200 and r.json()["input_gain_db"] == 9.0 and abs(r.json()["vad_threshold"] - 0.005) < 1e-12
       and r.json()["noise_suppression"] is False, r.text[:200])
    ok("server: MICIN picks up the new gain and threshold without a restart",
       server.MICIN.gain_db == 9.0 and abs(server.MICIN.threshold - 0.005) < 1e-12)
    gained = server.MICIN.process(np.full(1000, 0.05, np.float32))
    ok("server: MICIN.process applies the saved gain",
       abs(MS.rms(gained) / 0.05 - MS.db_to_amp(9.0)) < 0.05, MS.rms(gained))

    sil = MS.encode_int16(noise(int(3.0 * IN_SR), amp=0.002, seed=8))
    sp = MS.encode_int16(tone(int(3.0 * IN_SR), amp=0.02) + noise(int(3.0 * IN_SR), amp=0.002, seed=9))
    r = c.post("/api/mic-calibrate", json={"silence": base64.b64encode(sil).decode(), "speech": base64.b64encode(sp).decode(), "sr": 16000})
    j = r.json()
    ok("server: auto-calibrate returns ok and writes the settings",
       r.status_code == 200 and j.get("ok") is True and j["input_gain_db"] > 0 and "vad_threshold" in j, j)
    ok("server: calibrate updates MICIN live",
       server.MICIN.gain_db == j["input_gain_db"] and abs(server.MICIN.threshold - j["vad_threshold"]) < 1e-8)

    # restore so later suites that share this process see the defaults
    c.post("/api/voice-settings", json={"input_gain_db": 0, "vad_threshold": 0.008, "noise_suppression": True,
                                        "auto_gain_control": True, "echo_cancellation": True,
                                        "mic_boost_db": 0, "comfort_noise": False, "live_mode": "stream",
                                        "stream_preset": "balanced"})

    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    css = (ROOT / "static" / "style.css").read_text(encoding="utf-8")
    ok("ui: Mic sensitivity section is in Live settings, the Live panel and the test-clip area",
       html.count("Mic sensitivity") >= 3 and 'data-mic-sens="live"' in html and 'data-mic-sens="test"' in html
       and 'data-mic-sens="settings"' in html)
    ok("ui: Input gain and Voice detection sliders, Auto-calibrate button",
       "inputGain" in html and "vadThresh" in html and "Auto-calibrate" in html and "calibBtn" in html)
    ok("ui: live meter has a threshold line", 'id="liveThresh"' in html and "levelbar-thresh" in css)
    ok("ui: capture toggles (echo cancellation, noise suppression, AGC) with a quiet-voice tooltip",
       'id="echoCancel"' in html and 'id="noiseSuppr"' in html and 'id="autoGain"' in html
       and "duck or thin a quiet voice" in html)
    ok("ui: JS binds gain / threshold / calibrate and applies capture constraints through openMic",
       "paintMicSens" in js and "runCalibrate" in js and "micConstraints" in js and "/api/mic-calibrate" in js
       and "restartLiveMic" in js)
    ok("ui: assets are versioned for 1.4.7", "style.css?v=1.4.7" in html and "app.js?v=1.4.7" in html)


def main() -> int:
    tests = [test_gain_and_limiter, test_threshold_and_display, test_phrase_segmenter_threshold,
             test_stream_gate_threshold_and_preroll, test_calibration_math, test_persistence_and_api]
    for t in tests:
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback; traceback.print_exc()
            ok(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
    passed = sum(1 for r in results if r[0])
    print(f"\n{passed}/{len(results)} micsens/1.4.7 tests passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
