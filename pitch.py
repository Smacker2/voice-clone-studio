"""Lightweight pitch (F0) estimation and pitch matching for Phantom Voices. numpy only.

* yin_f0()        YIN pitch tracker (de Cheveigne and Kawahara, 2002), FFT based, vectorised over frames.
* median_f0()     median pitch of the voiced frames of a clip (Hz) and how much voiced audio it is based on.
* semitone_shift() 12 * log2(target / source), clamped.
* PitchTracker    running source-pitch estimate for the live changer plus a smoothed shift, so the applied shift
                  does not jump from phrase to phrase.

Used by both the live changer and the test clip. The shift itself is applied to the source audio inside the
Seed-VC worker (seedvc_worker.py); see the README for why (Seed-VC's own semi-tone-shift only exists for its
pitch-conditioned singing model).
"""
from __future__ import annotations

import math

import numpy as np

FMIN = 60.0
FMAX = 450.0
FRAME_S = 0.040          # analysis window (40 ms covers >= 2 periods at 60 Hz = 33 ms)
HOP_S = 0.010
THRESHOLD = 0.2          # YIN absolute threshold
MIN_VOICED_S = 0.25      # need at least this much voiced audio for an estimate
MAX_SHIFT = 12.0
# Auto mode applies this share of the measured pitch gap. Seed-VC already moves the voice most of the way to
# the reference by itself; in our CPU test shifting the source by the full gap did not raise the speaker
# similarity (see README), so Auto only applies half. Manual mode applies exactly what the slider says.
AUTO_STRENGTH = 0.5


def _resample_to(y: np.ndarray, sr: int, target: int = 16000) -> tuple[np.ndarray, int]:
    """Resample to 16 kHz for analysis. Downsampling is low-passed first (windowed-sinc FIR) to avoid aliasing."""
    if sr == target or len(y) < 2:
        return y, sr
    if sr > target:
        cutoff = 0.45 * target / sr                       # fraction of the input sample rate
        taps = 129
        k = np.arange(taps) - (taps - 1) / 2
        h = np.sinc(2 * cutoff * k) * np.hamming(taps)
        h /= h.sum()
        y = np.convolve(y, h, mode="same").astype(np.float32)
    n_out = int(round(len(y) * target / sr))
    x = np.linspace(0, len(y) - 1, n_out)
    return np.interp(x, np.arange(len(y)), y).astype(np.float32), target


def yin_f0(y: np.ndarray, sr: int, fmin: float = FMIN, fmax: float = FMAX, threshold: float = THRESHOLD):
    """Per-frame F0 in Hz (0.0 for unvoiced frames) and the frame energy (rms). Frame rate = 1 / HOP_S."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y, sr = _resample_to(y, sr)
    win = int(FRAME_S * sr)
    hop = int(HOP_S * sr)
    if len(y) < win + hop:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    tau_min = max(2, int(sr / fmax))
    tau_max = min(win // 2, int(sr / fmin))
    n = 1 + (len(y) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    fr = y[idx].astype(np.float64)
    fr -= fr.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(fr * fr, axis=1) + 1e-12)
    # difference function d(tau) = sum_j (x_j - x_{j+tau})^2 via autocorrelation (FFT)
    half = win // 2
    nfft = 1 << int(math.ceil(math.log2(win + half)))
    F = np.fft.rfft(fr, nfft, axis=1)
    acf = np.fft.irfft(F * np.conj(F), nfft, axis=1)[:, : tau_max + 1]
    # energy terms over the integration window of length `half`
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(fr * fr, axis=1)], axis=1)
    e0 = cs[:, half][:, None]                                   # sum_{j<half} x_j^2
    taus = np.arange(tau_max + 1)
    e_tau = cs[:, half + taus] - cs[:, taus]                    # sum_{j<half} x_{j+tau}^2
    # autocorrelation restricted to the first `half` samples: r(tau) = sum_{j<half} x_j x_{j+tau}
    fr_h = fr.copy()
    fr_h[:, half:] = 0.0
    Fh = np.fft.rfft(fr_h, nfft, axis=1)
    r = np.fft.irfft(np.conj(Fh) * F, nfft, axis=1)[:, : tau_max + 1]
    d = e0 + e_tau - 2.0 * r
    d[:, 0] = 0.0
    # cumulative mean normalised difference
    csum = np.cumsum(d[:, 1:], axis=1)
    cmnd = np.ones_like(d)
    cmnd[:, 1:] = d[:, 1:] * taus[None, 1:] / np.maximum(csum, 1e-12)
    f0 = np.zeros(n, np.float32)
    voiced_floor = max(1e-3, 0.1 * float(np.percentile(rms, 90))) if n else 1e-3
    for i in range(n):
        if rms[i] < voiced_floor:
            continue
        c = cmnd[i, tau_min: tau_max + 1]
        below = np.flatnonzero(c < threshold)
        if len(below) == 0:
            continue
        t = below[0]
        while t + 1 < len(c) and c[t + 1] < c[t]:   # walk to the local minimum
            t += 1
        tau = t + tau_min
        if 1 <= tau < tau_max:                       # parabolic interpolation
            a, b, cc = cmnd[i, tau - 1], cmnd[i, tau], cmnd[i, tau + 1]
            den = a - 2 * b + cc
            if abs(den) > 1e-12:
                tau = tau + 0.5 * (a - cc) / den
        f = sr / tau
        if fmin <= f <= fmax:
            f0[i] = f
    return f0, rms.astype(np.float32)


def _clean_track(f0: np.ndarray) -> np.ndarray:
    """Voiced frames only, with octave-jump outliers removed (keeps frames within ~a fifth of the median)."""
    v = f0[f0 > 0]
    if len(v) < 5:
        return v
    med = float(np.median(v))
    return v[(v > med * 0.66) & (v < med * 1.5)]


def median_f0(y: np.ndarray, sr: int) -> dict:
    """{"hz": float|None, "voiced_s": float, "frames": int}. hz is None when there is too little voiced speech."""
    f0, _ = yin_f0(y, sr)
    v = _clean_track(f0)
    voiced_s = len(v) * HOP_S
    if voiced_s < MIN_VOICED_S:
        return {"hz": None, "voiced_s": round(voiced_s, 2), "frames": int(len(v))}
    return {"hz": float(np.median(v)), "voiced_s": round(voiced_s, 2), "frames": int(len(v)), "_v": v}


def semitone_shift(src_hz: float | None, tgt_hz: float | None, limit: float = MAX_SHIFT) -> float:
    if not src_hz or not tgt_hz or src_hz <= 0 or tgt_hz <= 0:
        return 0.0
    return float(max(-limit, min(limit, 12.0 * math.log2(tgt_hz / src_hz))))


def auto_shift(measured: float, strength: float = AUTO_STRENGTH) -> float:
    """Shift Auto mode applies for a measured gap (semitones)."""
    return clamp_shift(measured * strength)


def clamp_shift(x: float, limit: float = MAX_SHIFT) -> float:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return 0.0
    if x != x:  # NaN
        return 0.0
    return max(-limit, min(limit, x))


class PitchTracker:
    """Running source pitch for one live session.

    update(audio16k) folds a finished phrase into the estimate (median of the last MAX_FRAMES voiced frames)
    and returns the smoothed shift to apply to that phrase:
      * first phrase: the full measured shift,
      * later phrases: exponential smoothing (ALPHA) and at most MAX_STEP semitones of change per phrase,
      * changes smaller than DEADBAND semitones are ignored, so a steady voice gives a steady shift.
    """
    MAX_FRAMES = 3000      # ~30 s of voiced speech
    ALPHA = 0.35
    MAX_STEP = 1.0
    DEADBAND = 0.4

    def __init__(self, target_hz: float | None):
        self.target_hz = target_hz
        self.frames: list[float] = []
        self.src_hz: float | None = None
        self.shift: float | None = None
        self.phrases = 0

    def update(self, audio: np.ndarray, sr: int = 16000) -> dict:
        m = median_f0(audio, sr)
        if m.get("hz") is not None:
            self.frames.extend(m["_v"].tolist())
            if len(self.frames) > self.MAX_FRAMES:
                self.frames = self.frames[-self.MAX_FRAMES:]
            self.src_hz = float(np.median(self.frames))
            self.phrases += 1
        return self.current()

    def current(self) -> dict:
        raw = semitone_shift(self.src_hz, self.target_hz)
        if self.shift is None:
            if self.src_hz is not None and self.target_hz:
                self.shift = raw
        else:
            delta = raw - self.shift
            if abs(delta) >= self.DEADBAND:
                step = self.ALPHA * delta
                step = max(-self.MAX_STEP, min(self.MAX_STEP, step))
                self.shift = clamp_shift(self.shift + step)
        return {"src_hz": self.src_hz, "tgt_hz": self.target_hz, "raw_shift": raw,
                "shift": 0.0 if self.shift is None else float(self.shift)}
