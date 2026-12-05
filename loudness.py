"""Virtual-microphone loudness (1.4.6): Discord's voice detection often misses converted audio because it is
quiet, so audio going to the virtual cable (never the monitor) is

  1. loudness-normalised toward TARGET_LUFS (ITU-R BS.1770 K-weighted loudness, measured on a running
     ~3 s window of speech; silence is gated out so pauses are never pumped up),
  2. raised by the user's "Mic boost" (dB),
  3. peak-limited so it never goes above PEAK_DBFS (-1 dBFS): gain changes are ramped, then a soft knee.

Optional comfort noise (off by default) adds a very quiet noise floor (about -70 dBFS) so apps that drop
digital silence keep the input open. numpy only; state is kept between chunks so a stream cut into blocks
is treated like one signal.
"""
from __future__ import annotations

import math

import numpy as np

TARGET_LUFS = -16.0
PEAK_DBFS = -1.0
MAX_GAIN_DB = 24.0          # never amplify more than this (noise would come up with it)
MIN_GAIN_DB = -12.0
ABS_GATE_LUFS = -50.0       # chunks quieter than this are treated as silence (gain is frozen)
BOOST_RANGE = (-12.0, 18.0)
COMFORT_DBFS = -70.0


def db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def lin_to_db(x: float) -> float:
    return 20.0 * math.log10(max(1e-12, float(x)))


def k_weight_gain(freqs: np.ndarray) -> np.ndarray:
    """|H(f)|^2 of the BS.1770 K-weighting (high-shelf +4 dB above ~1.5 kHz and a 38 Hz high-pass),
    evaluated from the analog prototypes, so it works at any sample rate without filter state."""
    f = np.maximum(np.asarray(freqs, dtype=np.float64), 1e-3)
    # stage 1: high shelf, +3.999 dB, fc 1681.97 Hz, Q 0.7072
    g_db, fc, q = 3.99984385397, 1681.97445095, 0.7071752369554193
    a = 10 ** (g_db / 40)
    s = 1j * f / fc
    # RBJ high shelf (analog prototype): unity at DC, +g_db at high frequencies
    sa = math.sqrt(a)
    shelf = a * (a * s * s + (sa / q) * s + 1) / (s * s + (sa / q) * s + a)
    # stage 2: 2nd-order high-pass, fc 38.13 Hz, Q 0.5003
    fh, qh = 38.13547087613982, 0.5003270373238773
    sh = 1j * f / fh
    hp = (sh * sh) / (sh * sh + sh / qh + 1)
    h = np.abs(shelf) ** 2 * np.abs(hp) ** 2
    return h


def loudness_lufs(x: np.ndarray, sr: int) -> float:
    """K-weighted loudness of one chunk (LUFS, ungated). -inf-ish (-120) for silence."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 16:
        return -120.0
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    p = np.sum(np.abs(spec) ** 2 * k_weight_gain(freqs))
    # Parseval: mean square = (|X0|^2 + 2*sum|Xk|^2 (+|XN/2|^2)) / N^2 ; approximate with 2*sum / N^2
    ms = 2.0 * p / (len(x) ** 2)
    return -0.691 + 10.0 * math.log10(max(ms, 1e-12))


class VmicProcessor:
    """Stateful loudness normaliser + peak limiter for the virtual-mic path."""

    def __init__(self, target_lufs: float = TARGET_LUFS, peak_dbfs: float = PEAK_DBFS, boost_db: float = 0.0,
                 normalize: bool = True, comfort_noise: bool = False, window_s: float = 3.0, seed: int | None = None):
        self.target = float(target_lufs)
        self.ceiling = db_to_lin(peak_dbfs)
        self.boost_db = 0.0
        self.set_boost(boost_db)
        self.normalize = bool(normalize)
        self.comfort_noise = bool(comfort_noise)
        self.window_s = float(window_s)
        self.hist: list[tuple[float, float]] = []    # (mean-square energy, seconds) of recent voiced chunks
        self.gain_db = 0.0                           # current normalisation gain (without boost)
        self.lim_gain = 1.0                          # current limiter gain
        self.rng = np.random.default_rng(seed)

    def set_boost(self, db) -> None:
        try:
            v = float(db)
        except (TypeError, ValueError):
            v = 0.0
        if v != v:
            v = 0.0
        self.boost_db = max(BOOST_RANGE[0], min(BOOST_RANGE[1], v))

    def configure(self, boost_db=None, normalize=None, comfort_noise=None) -> None:
        if boost_db is not None:
            self.set_boost(boost_db)
        if normalize is not None:
            self.normalize = bool(normalize)
        if comfort_noise is not None:
            self.comfort_noise = bool(comfort_noise)

    def reset(self) -> None:
        self.hist.clear()
        self.gain_db = 0.0
        self.lim_gain = 1.0

    def _measure(self, x: np.ndarray, sr: int) -> float | None:
        """Running loudness over the last window_s of voiced audio; None while there is none."""
        dur = len(x) / sr
        # measure in 400 ms (or shorter) pieces so a long phrase with pauses is gated piece by piece
        step = max(1, int(0.4 * sr))
        for i in range(0, len(x), step):
            piece = x[i:i + step]
            if len(piece) < sr * 0.05:
                continue
            l = loudness_lufs(piece, sr)
            if l > ABS_GATE_LUFS:
                self.hist.append((10 ** ((l + 0.691) / 10.0), len(piece) / sr))
        tot, keep = 0.0, []
        for e, d in reversed(self.hist):
            if tot >= self.window_s:
                break
            keep.append((e, d))
            tot += d
        self.hist = list(reversed(keep))
        if not self.hist:
            return None
        ms = sum(e * d for e, d in self.hist) / max(1e-9, sum(d for _, d in self.hist))
        del dur
        return -0.691 + 10.0 * math.log10(max(ms, 1e-12))

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        """float32 mono chunk in [-1, 1] -> processed chunk (same length)."""
        x = np.asarray(x, dtype=np.float32)
        n = len(x)
        if n == 0:
            return x
        if self.normalize:
            loud = self._measure(x, sr)
            if loud is not None:
                want = max(MIN_GAIN_DB, min(MAX_GAIN_DB, self.target - loud))
                # move quickly down (avoid blasting), slowly up (avoid pumping): per-second limits
                dur = n / sr
                up, down = 6.0 * dur, 20.0 * dur
                d = want - self.gain_db
                self.gain_db += max(-down, min(up, d)) if abs(d) > 0.05 else 0.0
            target_gain_db = self.gain_db + self.boost_db
        else:
            target_gain_db = self.boost_db
        g_lin = db_to_lin(target_gain_db)
        y = x * g_lin
        # limiter: ramp toward the gain that keeps this chunk's peak under the ceiling
        peak = float(np.max(np.abs(y))) if n else 0.0
        want = min(1.0, (self.ceiling * 0.97) / peak) if peak > 0 else 1.0
        new = want if want < self.lim_gain else min(want, self.lim_gain + 0.5 * n / sr)
        ramp = min(n, max(1, int(0.005 * sr)))
        gl = np.full(n, new, np.float32)
        gl[:ramp] = np.linspace(self.lim_gain, new, ramp, dtype=np.float32)
        self.lim_gain = new
        y = y * gl
        # soft knee: anything the ramp let through is squeezed below the ceiling
        knee = self.ceiling * 0.85
        over = np.abs(y) > knee
        if np.any(over):
            span = self.ceiling - knee
            y[over] = np.sign(y[over]) * (knee + span * np.tanh((np.abs(y[over]) - knee) / span))
        if self.comfort_noise:
            y = y + (self.rng.standard_normal(n).astype(np.float32) * db_to_lin(COMFORT_DBFS))
        return np.clip(y, -self.ceiling, self.ceiling).astype(np.float32)

    def public(self) -> dict:
        return {"target_lufs": self.target, "peak_dbfs": round(lin_to_db(self.ceiling), 2), "boost_db": self.boost_db,
                "normalize": self.normalize, "comfort_noise": self.comfort_noise, "gain_db": round(self.gain_db, 1)}


def comfort_noise_block(n: int, rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    return (rng.standard_normal(n) * db_to_lin(COMFORT_DBFS)).astype(np.float32)
