"""Microphone input gain, soft limiter, voice-detection threshold and auto-calibration (1.4.7).

The browser sends a 16 kHz float/int16 stream. Gain and the limiter run on that stream *before* the
energy gate (phrase mode and streaming) and before conversion, so a quiet headset mic can be brought
up without changing the virtual-mic "Mic boost" (that's the Discord feed, after conversion).

This module is numpy + stdlib only so the math is unit-tested without a GPU or a sound card.
Range constants are duplicated in seedvc_engine.VoiceSettings (which must stay importable without numpy).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

IN_SR = 16000
FRAME = 480                    # 30 ms @ 16 kHz, same as the phrase / stream energy gate
LEVEL_SCALE = 6.0              # display level = min(1, rms * LEVEL_SCALE); matches pre-1.4.7 meters

INPUT_GAIN_RANGE = (0.0, 24.0)          # dB, applied before VAD / conversion
VAD_THRESHOLD_RANGE = (0.002, 0.08)     # RMS. Lower = more sensitive.
# Pre-1.4.7 floor was 0.012 (and max(0.012, noise * 3.5)). 0.008 is about 3.5 dB more sensitive.
DEFAULT_THRESHOLD = 0.008
DEFAULT_INPUT_GAIN_DB = 0.0
LIMITER_CEILING = 0.95         # soft-clip starts here; output never exceeds 1.0

PREROLL_S = 0.20               # look-ahead so the streaming gate keeps word starts
HANGOVER_S = 0.30              # keep the gate open after the last voiced frame (word endings)

CALIB_SILENCE_S = 3.0
CALIB_SPEECH_S = 3.0
# Comfortable post-gain speech RMS (about -18 dBFS). Leaves headroom for the soft limiter.
CALIB_TARGET_RMS = 0.12


def clamp_gain_db(db: float) -> float:
    lo, hi = INPUT_GAIN_RANGE
    if db != db:  # NaN
        return DEFAULT_INPUT_GAIN_DB
    return round(max(lo, min(hi, float(db))), 1)


def clamp_threshold(rms: float) -> float:
    lo, hi = VAD_THRESHOLD_RANGE
    if rms != rms or rms <= 0:
        return DEFAULT_THRESHOLD
    return float(max(lo, min(hi, float(rms))))


def db_to_amp(db: float) -> float:
    return float(10.0 ** (float(db) / 20.0))


def amp_to_db(amp: float) -> float:
    a = max(1e-12, float(amp))
    return float(20.0 * math.log10(a))


def rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(x * x)))


def frame_rms(x: np.ndarray, frame: int = FRAME) -> np.ndarray:
    """RMS of each `frame`-sample hop (last partial frame is used if it's at least half a frame)."""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    n = len(x)
    if n == 0:
        return np.zeros(0, np.float32)
    hops = n // frame
    out = []
    if hops:
        y = x[: hops * frame].reshape(hops, frame)
        out.append(np.sqrt(np.mean(y * y, axis=1)))
    rem = x[hops * frame:]
    if len(rem) >= frame // 2:
        out.append(np.array([np.sqrt(np.mean(rem * rem))], dtype=np.float32))
    if not out:
        return np.array([rms(x)], dtype=np.float32)
    return np.concatenate(out).astype(np.float32)


def display_level(rms_val: float, scale: float = LEVEL_SCALE) -> float:
    """0..1 meter position from an RMS value (same mapping the Live meter has always used)."""
    return float(min(1.0, max(0.0, float(rms_val) * scale)))


def threshold_display(threshold_rms: float, scale: float = LEVEL_SCALE) -> float:
    return display_level(threshold_rms, scale)


def any_voiced(x: np.ndarray, threshold: float, frame: int = FRAME) -> bool:
    """True if any 30 ms frame (or the whole clip, if shorter) is above `threshold` RMS."""
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0 or threshold <= 0:
        return False
    for v in frame_rms(x, frame):
        if float(v) > threshold:
            return True
    return False


def soft_limit(x: np.ndarray, ceiling: float = LIMITER_CEILING) -> np.ndarray:
    """Tanh soft-clip above `ceiling`. Output stays in [-1, 1] and is unchanged below the ceiling."""
    y = np.asarray(x, dtype=np.float32)
    if y.size == 0:
        return y.astype(np.float32, copy=False)
    c = float(ceiling)
    if c <= 0 or c >= 1.0:
        return np.clip(y, -1.0, 1.0)
    out = y.copy()
    over = np.abs(out) > c
    if np.any(over):
        out[over] = np.sign(out[over]) * (c + (1.0 - c) * np.tanh((np.abs(out[over]) - c) / (1.0 - c)))
    # tanh approaches 1 but a huge input could theoretically land on 1.0; keep a hair under just in case
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def apply_gain(x: np.ndarray, gain_db: float, ceiling: float = LIMITER_CEILING) -> np.ndarray:
    """Apply input gain (0..+24 dB) and a soft limiter so the result does not hard-clip."""
    y = np.asarray(x, dtype=np.float32)
    if y.size == 0:
        return y.astype(np.float32, copy=False)
    db = clamp_gain_db(gain_db)
    if db == 0.0:
        # still limit in case the source itself is hot
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak <= ceiling:
            return y.astype(np.float32, copy=False) if y.dtype == np.float32 else y.astype(np.float32)
        return soft_limit(y, ceiling)
    return soft_limit(y * np.float32(db_to_amp(db)), ceiling)


def calibrate(silence: np.ndarray, speech: np.ndarray) -> dict[str, Any]:
    """From ~3 s of quiet then ~3 s of talking, pick an input gain and a voice-detection threshold.

    Gain raises a quiet voice toward CALIB_TARGET_RMS (never attenuates; the slider is 0 to +24 dB).
    The threshold is placed above the (post-gain) noise floor and well below the speech level.
    """
    sil = np.asarray(silence, dtype=np.float32).reshape(-1)
    sp = np.asarray(speech, dtype=np.float32).reshape(-1)
    noise_frames = frame_rms(sil) if sil.size else np.zeros(0, np.float32)
    speech_frames = frame_rms(sp) if sp.size else np.zeros(0, np.float32)
    if noise_frames.size:
        noise = float(np.percentile(noise_frames, 80))
    else:
        noise = rms(sil)
    # Speech level: median of frames that are clearly louder than the room, else overall RMS.
    if speech_frames.size:
        voiced = speech_frames[speech_frames > max(noise * 2.0, 0.004)]
        speech_lvl = float(np.median(voiced)) if voiced.size else float(np.median(speech_frames))
    else:
        speech_lvl = rms(sp)

    result = {
        "ok": False,
        "input_gain_db": DEFAULT_INPUT_GAIN_DB,
        "vad_threshold": DEFAULT_THRESHOLD,
        "noise_rms": round(float(noise), 6),
        "speech_rms": round(float(speech_lvl), 6),
        "message": "",
    }
    if sil.size < IN_SR * 0.8:
        result["message"] = "The quiet sample was too short. Stay silent for about 3 seconds, then try again."
        return result
    if sp.size < IN_SR * 0.8:
        result["message"] = "The talking sample was too short. Speak for about 3 seconds, then try again."
        return result
    if speech_lvl <= max(noise * 1.6, 0.003):
        result["message"] = ("Could not tell your voice from the background. Try again in a quieter room, "
                             "and speak a little louder during the talking step.")
        return result

    if speech_lvl < 1e-8:
        gain_db = 0.0
    else:
        gain_db = amp_to_db(CALIB_TARGET_RMS / speech_lvl)
        # The slider cannot cut the mic, only boost it.
        gain_db = clamp_gain_db(max(0.0, gain_db))

    g = db_to_amp(gain_db)
    noise_g = noise * g
    speech_g = speech_lvl * g

    # Sit above the noise with a modest margin, but stay well below typical speech.
    raw = noise_g * 2.5
    lo = noise_g * 1.6
    hi = speech_g * 0.35
    if lo < hi:
        thresh = min(max(raw, lo), hi)
    else:
        thresh = noise_g + 0.35 * max(0.0, speech_g - noise_g)
    thresh = clamp_threshold(thresh)

    result.update({
        "ok": True,
        "input_gain_db": gain_db,
        "vad_threshold": round(thresh, 5),
        "noise_rms": round(float(noise), 6),
        "speech_rms": round(float(speech_lvl), 6),
        "message": (f"Input gain set to +{gain_db:.0f} dB and voice detection placed just above your "
                    f"background noise. Check the meter: your voice should rise above the line, and the "
                    f"line should sit above the quiet level."),
    })
    return result


def decode_int16(data: bytes, sr: int = IN_SR) -> np.ndarray:
    """Little-endian int16 mono PCM -> float32 in [-1, 1]. `sr` is accepted for the API and ignored."""
    del sr
    x = np.frombuffer(data, dtype="<i2")
    return (x.astype(np.float32) / 32768.0)


def encode_int16(x: np.ndarray) -> bytes:
    y = np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0)
    return (y * 32767.0).astype("<i2").tobytes()


class MicSettings:
    """Process-wide, thread-safe copy of the current input gain and VAD threshold (updated when settings save)."""

    def __init__(self, gain_db: float = DEFAULT_INPUT_GAIN_DB, threshold: float = DEFAULT_THRESHOLD):
        self._gain_db = clamp_gain_db(gain_db)
        self._threshold = clamp_threshold(threshold)
        self._lock = __import__("threading").Lock()

    def set(self, gain_db: float | None = None, threshold: float | None = None) -> None:
        with self._lock:
            if gain_db is not None:
                self._gain_db = clamp_gain_db(gain_db)
            if threshold is not None:
                self._threshold = clamp_threshold(threshold)

    def apply_dict(self, d: dict | None) -> None:
        d = d or {}
        self.set(gain_db=d.get("input_gain_db", self.gain_db),
                 threshold=d.get("vad_threshold", self.threshold))

    @property
    def gain_db(self) -> float:
        with self._lock:
            return self._gain_db

    @property
    def threshold(self) -> float:
        with self._lock:
            return self._threshold

    def process(self, x: np.ndarray) -> np.ndarray:
        """Apply the current input gain and limiter. Safe to call from the live receive loop."""
        return apply_gain(x, self.gain_db)

    def public(self) -> dict:
        t = self.threshold
        return {
            "input_gain_db": self.gain_db,
            "vad_threshold": t,
            "threshold_level": round(threshold_display(t), 4),
            "level_scale": LEVEL_SCALE,
            "input_gain_range": list(INPUT_GAIN_RANGE),
            "vad_threshold_range": list(VAD_THRESHOLD_RANGE),
        }
