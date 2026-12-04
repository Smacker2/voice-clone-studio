"""Reference-voice preparation for voice conversion.

Picks the best stretch of clean speech from a voice's ref.wav (target 10-25 s),
squeezes long pauses, trims leading/trailing silence and normalises loudness.
Used for both engines (Seed-VC and FreeVC). The original ref.wav is never
changed; the result is cached next to it as ref_prepared.wav.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

PREP_VERSION = 1
FRAME_S = 0.02
MAX_S = 25.0
MIN_GOOD_S = 3.0
GAP_KEEP_S = 0.25       # pauses longer than this are shortened to this
PAD_S = 0.06
TARGET_RMS_DB = -20.0
PEAK = 0.95


def _frames_rms(y: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    hop = max(1, int(sr * FRAME_S))
    n = len(y) // hop
    if n == 0:
        return np.zeros(0, np.float32), hop
    fr = y[: n * hop].reshape(n, hop)
    return np.sqrt(np.mean(fr * fr, axis=1) + 1e-12).astype(np.float32), hop


def speech_mask(y: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    """Per-frame boolean speech mask from an adaptive energy gate."""
    rms, hop = _frames_rms(y, sr)
    if len(rms) == 0:
        return np.zeros(0, bool), hop
    floor = float(np.percentile(rms, 10))
    loud = float(np.percentile(rms, 95))
    thr = max(floor * 3.0, loud * 0.08, 1e-3)
    m = rms > thr
    # fill short gaps (< 150 ms) inside speech, drop blips (< 100 ms)
    m = _close_gaps(m, int(0.15 / FRAME_S))
    m = _drop_short(m, int(0.10 / FRAME_S))
    return m, hop


def _runs(m: np.ndarray):
    """Yield (start, end, value) runs over a boolean array."""
    if len(m) == 0:
        return
    start = 0
    for i in range(1, len(m) + 1):
        if i == len(m) or m[i] != m[start]:
            yield start, i, bool(m[start])
            start = i


def _close_gaps(m: np.ndarray, n: int) -> np.ndarray:
    m = m.copy()
    runs = list(_runs(m))
    for k, (a, b, v) in enumerate(runs):
        if not v and 0 < k < len(runs) - 1 and (b - a) < n:
            m[a:b] = True
    return m


def _drop_short(m: np.ndarray, n: int) -> np.ndarray:
    m = m.copy()
    for a, b, v in _runs(m):
        if v and (b - a) < n:
            m[a:b] = False
    return m


def condense(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Keep speech (with a little padding), shorten pauses to GAP_KEEP_S. Returns (audio, mask, hop)."""
    m, hop = speech_mask(y, sr)
    if not m.any():
        return y, m, hop
    pad = int(PAD_S / FRAME_S)
    keep = m.copy()
    idx = np.flatnonzero(m)
    for i in idx:  # dilate
        keep[max(0, i - pad): i + pad + 1] = True
    gap_frames = int(GAP_KEEP_S / FRAME_S)
    pieces, mask_out = [], []
    runs = list(_runs(keep))
    for k, (a, b, v) in enumerate(runs):
        if v:
            pieces.append(y[a * hop: b * hop]); mask_out.append(m[a:b])
        elif 0 < k < len(runs) - 1:  # interior pause: keep a short natural gap
            n = min(b - a, gap_frames)
            mid = a + (b - a - n) // 2
            pieces.append(y[mid * hop: (mid + n) * hop]); mask_out.append(np.zeros(n, bool))
    out = np.concatenate(pieces) if pieces else y
    return out.astype(np.float32), np.concatenate(mask_out) if mask_out else m, hop


def best_window(y: np.ndarray, mask: np.ndarray, hop: int, sr: int, max_s: float = MAX_S) -> np.ndarray:
    """Choose the max_s window with the most clean (unclipped) speech, starting at a pause when possible."""
    n_win = int(max_s / FRAME_S)
    if len(mask) <= n_win:
        return y
    rms_clip = np.abs(y[: len(mask) * hop]).reshape(len(mask), hop).max(axis=1) >= 0.995
    good = (mask & ~rms_clip).astype(np.float32)
    csum = np.concatenate([[0.0], np.cumsum(good)])
    step = max(1, int(0.1 / FRAME_S))
    best, best_i = -1.0, 0
    for i in range(0, len(mask) - n_win + 1, step):
        score = csum[i + n_win] - csum[i]
        if i > 0 and mask[i]:
            score -= 2.0  # prefer not to cut into a word
        if score > best:
            best, best_i = score, i
    return y[best_i * hop: (best_i + n_win) * hop]


def normalize(y: np.ndarray, mask: np.ndarray | None = None, hop: int = 0) -> tuple[np.ndarray, float]:
    y = y - float(np.mean(y)) if len(y) else y
    if len(y) == 0:
        return y, 0.0
    if mask is not None and hop and mask.any():
        fr = y[: len(mask) * hop].reshape(len(mask), hop)[mask[: len(y) // hop]]
        rms = float(np.sqrt(np.mean(fr * fr) + 1e-12))
    else:
        rms = float(np.sqrt(np.mean(y * y) + 1e-12))
    gain = 10 ** (TARGET_RMS_DB / 20) / max(rms, 1e-6)
    peak = float(np.max(np.abs(y))) * gain
    if peak > PEAK:
        gain *= PEAK / peak
    gain = min(gain, 30.0)  # never boost noise more than ~30 dB
    out = (y * gain).astype(np.float32)
    fade = min(len(out) // 4, int(0.015 * 22050))
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]
    return out, float(20 * np.log10(max(gain, 1e-9)))


def prepare_array(y: np.ndarray, sr: int, max_s: float = MAX_S) -> tuple[np.ndarray, dict]:
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    original_s = len(y) / sr if sr else 0.0
    cond, mask, hop = condense(y, sr)
    speech_s = float(mask.sum()) * FRAME_S if len(mask) else 0.0
    if len(cond) / sr < MIN_GOOD_S or speech_s < MIN_GOOD_S * 0.6:
        # too little detected speech (very quiet or noisy clip): keep the original, just normalise
        out, gain_db = normalize(y[: int(sr * max_s)])
        return out, {"original_s": round(original_s, 2), "prepared_s": round(len(out) / sr, 2),
                     "speech_s": round(speech_s, 2), "gain_db": round(gain_db, 1), "mode": "fallback"}
    win = best_window(cond, mask, hop, sr, max_s)
    wmask, whop = speech_mask(win, sr)
    out, gain_db = normalize(win, wmask, whop)
    return out, {"original_s": round(original_s, 2), "prepared_s": round(len(out) / sr, 2),
                 "speech_s": round(float(wmask.sum()) * FRAME_S, 2), "gain_db": round(gain_db, 1), "mode": "trimmed"}


def prepared_ref(ref: Path, max_s: float = MAX_S) -> Path:
    """Return the cached prepared reference for ref.wav, (re)building it if ref.wav changed.

    Falls back to the original file if anything goes wrong, so conversion never breaks because of this."""
    import soundfile as sf
    ref = Path(ref)
    out = ref.with_name("ref_prepared.wav")
    meta = ref.with_name("ref_prepared.json")
    try:
        st = ref.stat()
        sig = {"v": PREP_VERSION, "size": st.st_size, "mtime": int(st.st_mtime), "max_s": max_s}
        try:
            old = json.loads(meta.read_text(encoding="utf-8"))
            if out.exists() and {k: old.get(k) for k in sig} == sig:
                return out
        except (OSError, ValueError):
            pass
        y, sr = sf.read(str(ref), dtype="float32", always_2d=True)
        prep, info = prepare_array(y.mean(axis=1), sr, max_s)
        tmp = out.with_name("ref_prepared.tmp.wav")
        sf.write(str(tmp), prep, sr, subtype="PCM_16")
        os.replace(tmp, out)
        meta.write_text(json.dumps({**sig, **info}), encoding="utf-8")
        return out
    except Exception:  # noqa: BLE001
        return ref
