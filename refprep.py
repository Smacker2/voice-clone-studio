"""Reference-voice preparation for voice conversion (algorithm version 2).

Picks the best reference from a voice's ref.wav and normalises it. Used for both engines.

  1. Find the "takes": stretches of continuous audio, split wherever the recording has a digital-silence gap
     (how stitched clips are joined) or a pause longer than 2.5 s.
  2. If any take is at least 15 s long, use the best scoring 15-25 s window of ONE take (speech share,
     speech-to-noise ratio, clipping, steady level, length). No stitching.
  3. Otherwise, if the clip is one short take, use it as it is (trimmed).
  4. Otherwise stitch the speech from several short takes (long pauses squeezed) up to 25 s.

The original ref.wav is never changed. The result is cached next to it as ref_prepared.wav, with the
quality report in ref_prepared.json (cache key includes PREP_VERSION, so a new algorithm re-prepares).
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import numpy as np

PREP_VERSION = 3          # 3: noise-gated recordings (game voice files) are no longer split at their silent pauses
FRAME_S = 0.02
MAX_S = 25.0
SINGLE_MIN_S = 15.0       # a single take at least this long beats stitching
SHORT_WARN_S = 8.0        # below this the reference is "too short"
MIN_GOOD_S = 3.0
GAP_KEEP_S = 0.25         # pauses longer than this are shortened to this when stitching
PAD_S = 0.06
HARD_GAP_S = 0.16         # digital silence this long = a join between clips (unless the file is noise-gated)
GATE_MIN_GAPS = 3         # noise-gated file: at least this many digital-silence pauses ...
GATE_SHARE = 0.6          # ... making up at least this share of the pauses of 0.3 s or more
GATE_PAUSE_S = 0.3
LONG_PAUSE_S = 2.5        # a pause this long ends a take (digital-silence joins always do)
SQUEEZE_OVER_S = 1.0      # inside one take, pauses longer than this ...
SQUEEZE_TO_S = 0.6        # ... are shortened to this
ABS_SPEECH_RMS = 0.004    # about -48 dBFS: a clip whose loudest part is quieter than this has no usable speech
TARGET_RMS_DB = -20.0
PEAK = 0.95
CLIP_LEVEL = 0.99
TONAL_MUSIC_DB = 15.0     # steady tone / music behind the voice (see _tonal_peak_db)

_lock = threading.Lock()

GUIDANCE = ("Best reference: 15-25 seconds of ONE person talking in one clean, steady take, "
            "with no music, no echo and no clipping. Short or stitched clips still work but match less closely.")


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
    if loud < ABS_SPEECH_RMS:      # flat room noise / digital silence: nothing to find
        return np.zeros(len(rms), bool), hop
    # the gate never rises above 8 dB under the loud speech level, so a take with almost no pauses
    # (floor = speech level) is not mistaken for silence
    thr = max(min(floor * 3.0, loud * 0.4), loud * 0.08, 1e-3)
    m = rms > thr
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
    for i in np.flatnonzero(m):
        keep[max(0, i - pad): i + pad + 1] = True
    gap_frames = int(GAP_KEEP_S / FRAME_S)
    pieces, mask_out = [], []
    runs = list(_runs(keep))
    for k, (a, b, v) in enumerate(runs):
        if v:
            pieces.append(y[a * hop: b * hop]); mask_out.append(m[a:b])
        elif 0 < k < len(runs) - 1:
            n = min(b - a, gap_frames)
            mid = a + (b - a - n) // 2
            pieces.append(y[mid * hop: (mid + n) * hop]); mask_out.append(np.zeros(n, bool))
    out = np.concatenate(pieces) if pieces else y
    return out.astype(np.float32), np.concatenate(mask_out) if mask_out else m, hop


def best_window(y: np.ndarray, mask: np.ndarray, hop: int, sr: int, max_s: float = MAX_S) -> np.ndarray:
    """Pick the max_s window with the most clean (unclipped) speech, avoiding cutting into a word."""
    n_win = int(max_s / FRAME_S)
    if len(mask) <= n_win:
        return y
    clip = np.abs(y[: len(mask) * hop]).reshape(len(mask), hop).max(axis=1) >= 0.995
    good = (mask & ~clip).astype(np.float32)
    csum = np.concatenate([[0.0], np.cumsum(good)])
    step = max(1, int(0.1 / FRAME_S))
    best, best_i = -1.0, 0
    for i in range(0, len(mask) - n_win + 1, step):
        score = csum[i + n_win] - csum[i]
        if i > 0 and mask[i]:
            score -= 2.0
        if score > best:
            best, best_i = score, i
    return y[best_i * hop: (best_i + n_win) * hop]


def normalize(y: np.ndarray, mask: np.ndarray | None = None, hop: int = 0, sr: int = 22050) -> tuple[np.ndarray, float]:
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
    gain = min(gain, 30.0)
    out = (y * gain).astype(np.float32)
    fade = min(len(out) // 4, int(0.015 * sr))
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]
    return out, float(20 * np.log10(max(gain, 1e-9)))


# --------------------------------------------------------------------------- measurements
def _tonal_peak_db(y: np.ndarray, sr: int, nonspeech: np.ndarray, hop: int) -> float | None:
    """How strongly a steady tone/chord stands out in the quiet (non-speech) parts, in dB.

    Takes the quietest non-speech frames, removes the spectral tilt (subtract a smoothed spectrum), averages
    over frames, and returns the highest stable peak between 150 Hz and 4 kHz. Room noise and hiss give
    about 3-9 dB; sustained music or a hum gives 15 dB and more (a synthetic chord measured 34 dB)."""
    idx = np.flatnonzero(nonspeech)
    if len(idx) < 5:
        return None
    rms = np.array([np.sqrt(np.mean(y[i * hop:(i + 1) * hop] ** 2)) for i in idx])
    keep = rms > 1e-4
    idx, rms = idx[keep], rms[keep]
    if len(idx) < 5:
        return None
    idx = idx[np.argsort(rms)][:60]
    win = 2048
    rows = []
    for i in idx:
        seg = y[i * hop: i * hop + win]
        if len(seg) < win:
            continue
        S = 20 * np.log10(np.abs(np.fft.rfft(seg * np.hanning(win))) + 1e-9)
        rows.append(S - np.convolve(S, np.ones(41) / 41, "same"))
    if len(rows) < 3:
        return None
    avg = np.mean(rows, axis=0)
    lo, hi = int(150 / (sr / win)), int(4000 / (sr / win))
    return float(avg[lo:hi].max())


def measure(y: np.ndarray, sr: int, mask: np.ndarray | None = None, hop: int | None = None) -> dict:
    """Quality numbers for an audio stretch: speech share, SNR, clipping, level steadiness, background type."""
    if mask is None or hop is None:
        mask, hop = speech_mask(y, sr)
    rms, hop2 = _frames_rms(y, sr)
    n = min(len(rms), len(mask))
    rms, mask = rms[:n], mask[:n]
    if n == 0 or not mask.any():
        return {"speech_share": 0.0, "snr_db": 0.0, "clip_pct": 0.0, "level_std_db": 0.0, "tonal_db": None,
                "speech_dbfs": -90.0, "bg_ratio": 1.0}
    speech = rms[mask]
    sp_med = float(np.median(speech))
    ns = rms[~mask]
    ns = ns[ns > 1e-4]
    noise = float(np.median(ns)) if len(ns) >= 3 else None
    snr = 20 * np.log10(sp_med / max(noise, 1e-6)) if noise else 60.0
    db = 20 * np.log10(np.maximum(speech, 1e-6))
    clip_pct = 100.0 * float(np.mean(np.abs(y[: n * hop]) >= CLIP_LEVEL))
    tonal = _tonal_peak_db(y, sr, ~mask, hop) if noise else None
    return {"speech_share": float(mask.mean()), "snr_db": float(min(snr, 60.0)), "clip_pct": clip_pct,
            "level_std_db": float(np.std(db)), "tonal_db": tonal,
            "speech_dbfs": float(20 * np.log10(max(sp_med, 1e-6))), "bg_ratio": float(noise / sp_med) if noise else 0.0}


def _score(m: dict, dur: float, max_s: float) -> float:
    sp = min(1.0, m["speech_share"] / 0.75)
    snr = float(np.clip((m["snr_db"] - 10) / 25, 0, 1))
    clip = 1.0 - min(1.0, m["clip_pct"] / 0.2)
    steady = float(np.clip(1 - (m["level_std_db"] - 6) / 8, 0, 1))
    length = min(1.0, dur / max_s)
    return 0.30 * sp + 0.30 * snr + 0.15 * clip + 0.10 * steady + 0.15 * length


def is_noise_gated(rms: np.ndarray, mask: np.ndarray) -> bool:
    """True for one continuous recording whose pauses were noise-gated to digital silence (typical for game
    voice files), as opposed to separate clips joined with digital silence.

    In joined clips the pauses inside each clip still carry room noise and only the joins are digitally silent.
    In a gated recording (nearly) every pause between sentences drops to digital silence. So: at least
    GATE_MIN_GAPS digital-silence pauses, and they make up at least GATE_SHARE of all inner pauses of
    GATE_PAUSE_S or more (leading and trailing silence are not counted)."""
    n = min(len(rms), len(mask))
    if n == 0 or not mask[:n].any():
        return False
    digital = rms[:n] < 1e-4
    runs = [(a, b) for a, b, v in _runs(mask[:n]) if not v]
    inner = [(a, b) for a, b in runs if a > 0 and b < n and (b - a) * FRAME_S >= GATE_PAUSE_S]
    if len(inner) < GATE_MIN_GAPS:
        return False
    min_hard = int(HARD_GAP_S / FRAME_S)
    gated = 0
    for a, b in inner:
        if any(v and (e - s0) >= min_hard for s0, e, v in _runs(digital[a:b])):
            gated += 1
    return gated >= GATE_MIN_GAPS and gated / len(inner) >= GATE_SHARE


def find_takes(y: np.ndarray, sr: int, mask: np.ndarray, hop: int) -> list[tuple[int, int]]:
    """Frame ranges (start, end) of continuous takes. Boundaries: digital-silence gaps and long pauses."""
    rms, _ = _frames_rms(y, sr)
    n = min(len(rms), len(mask))
    if n == 0:
        return []
    digital = rms[:n] < 1e-4
    cut = np.zeros(n, bool)
    min_hard = int(HARD_GAP_S / FRAME_S)
    if not is_noise_gated(rms[:n], mask[:n]):
        for a, b, v in _runs(digital):
            if v and (b - a) >= min_hard:
                cut[a:b] = True
    min_long = int(LONG_PAUSE_S / FRAME_S)
    for a, b, v in _runs(~mask[:n]):
        if v and (b - a) >= min_long:
            cut[a:b] = True
    takes = []
    for a, b, v in _runs(~cut):
        if not v:
            continue
        # trim to speech (with padding)
        idx = np.flatnonzero(mask[a:b])
        if len(idx) == 0:
            continue
        pad = int(PAD_S / FRAME_S)
        s0, s1 = max(a, a + idx[0] - pad), min(b, a + idx[-1] + 1 + pad)
        if (s1 - s0) * FRAME_S >= 1.0:
            takes.append((s0, s1))
    return takes


def squeeze_pauses(y: np.ndarray, sr: int, mask: np.ndarray, hop: int, max_pause: float = SQUEEZE_OVER_S,
                   keep: float = SQUEEZE_TO_S) -> tuple[np.ndarray, np.ndarray]:
    """Shorten pauses longer than max_pause to `keep` seconds (natural audio from the middle of the pause is
    kept). Speech and short pauses are untouched, so the take stays one continuous recording."""
    n = min(len(mask), len(y) // hop)
    pieces, masks = [], []
    over, keep_f = int(max_pause / FRAME_S), int(keep / FRAME_S)
    for a, b, v in _runs(mask[:n]):
        if (not v) and (b - a) > over:
            mid = a + ((b - a) - keep_f) // 2
            a, b = mid, mid + keep_f
        pieces.append(y[a * hop: b * hop])
        masks.append(mask[a:b])
    if not pieces:
        return y, mask
    return np.concatenate(pieces).astype(np.float32), np.concatenate(masks)


def _best_single_window(y: np.ndarray, sr: int, mask: np.ndarray, hop: int, take: tuple[int, int], max_s: float):
    """Best 15-25 s window inside one take. Returns (score, start_frame, end_frame, measures)."""
    a, b = take
    n_take = b - a
    best = None
    lens = sorted({min(n_take, int(L / FRAME_S)) for L in (max_s, 20.0, SINGLE_MIN_S) if L <= max_s}, reverse=True)
    step = int(0.5 / FRAME_S)
    for L in lens:
        if L * FRAME_S < SINGLE_MIN_S and L != n_take:
            continue
        starts = list(range(a, b - L + 1, step)) or [a]
        if starts[-1] != b - L:
            starts.append(b - L)
        for st in starts:
            # snap the start to a speech onset and the end to a speech offset (within +-1 s) when possible
            s0, s1 = st, st + L
            seg_mask = mask[s0:s1]
            m = measure(y[s0 * hop: s1 * hop], sr, seg_mask, hop)
            sc = _score(m, (s1 - s0) * FRAME_S, max_s)
            if best is None or sc > best[0]:
                best = (sc, s0, s1, m)
    return best


def _snap(mask: np.ndarray, s0: int, s1: int, lo: int, hi: int) -> tuple[int, int]:
    """Move the cut points to nearby pauses (non-speech frames) so the window does not start/end mid-word."""
    w = int(1.0 / FRAME_S)
    best0, best1 = s0, s1
    for d in range(0, w):
        for cand in (s0 + d, s0 - d):
            if lo <= cand < hi and not mask[cand]:
                best0 = cand
                break
        else:
            continue
        break
    for d in range(0, w):
        for cand in (s1 - d, s1 + d):
            if lo < cand <= hi and not mask[cand - 1]:
                best1 = cand
                break
        else:
            continue
        break
    if best1 <= best0 or (best1 - best0) * FRAME_S < SINGLE_MIN_S - 0.5:
        return s0, s1
    if (best1 - best0) * FRAME_S > MAX_S + 0.2:
        return s0, s1
    return best0, best1


def _warnings(m: dict, prepared_s: float, mode: str, original_clip_pct: float) -> list[dict]:
    w = []
    if prepared_s < SHORT_WARN_S:
        w.append({"code": "too_short", "text": f"Only {prepared_s:.0f} s of reference. Use 15 s or more of one clean take."})
    if original_clip_pct >= 0.1 or m["clip_pct"] >= 0.1:
        w.append({"code": "clipping", "text": "The recording is clipped (too loud). Record again a bit quieter."})
    music = m.get("tonal_db") is not None and m["tonal_db"] >= TONAL_MUSIC_DB
    if music:
        w.append({"code": "music", "text": "Sounds like background music or a steady tone behind the voice. Use a dry voice-only clip."})
    elif m["snr_db"] < 15:
        w.append({"code": "noisy", "text": f"Noisy background (speech is only about {m['snr_db']:.0f} dB above it). A quieter room works better."})
    if m["speech_dbfs"] < -45:
        w.append({"code": "quiet", "text": "Very quiet recording. It was boosted, which also boosts noise."})
    if m["level_std_db"] > 11:
        w.append({"code": "uneven", "text": "The volume changes a lot. A steadier take works better."})
    return w


def _grade(m: dict, prepared_s: float, warns: list[dict], mode: str) -> str:
    codes = {x["code"] for x in warns}
    if codes & {"clipping", "music", "no_speech"} or prepared_s < 5:
        return "poor"
    if codes or mode == "stitched" or prepared_s < SINGLE_MIN_S - 1:
        return "ok"
    return "good"


def prepare_array(y: np.ndarray, sr: int, max_s: float = MAX_S) -> tuple[np.ndarray, dict]:
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    original_s = len(y) / sr if sr else 0.0
    orig_clip_pct = 100.0 * float(np.mean(np.abs(y) >= CLIP_LEVEL)) if len(y) else 0.0
    mask, hop = speech_mask(y, sr)
    speech_s = float(mask.sum()) * FRAME_S if len(mask) else 0.0
    base = {"algo": PREP_VERSION, "original_s": round(original_s, 2), "speech_s": round(speech_s, 2)}

    def finish(out, gain_db, mode, takes, win_mask=None, note=None):
        wm, wh = speech_mask(out, sr)
        m = measure(out, sr, wm, wh)
        prepared_s = len(out) / sr
        warns = _warnings(m, prepared_s, mode, orig_clip_pct)
        info = {**base, "mode": mode, "takes": int(takes), "prepared_s": round(prepared_s, 2),
                "speech_s": round(float(wm.sum()) * FRAME_S, 2), "gain_db": round(gain_db, 1),
                "snr_db": round(m["snr_db"], 1), "clip_pct": round(max(m["clip_pct"], orig_clip_pct), 3),
                "level_std_db": round(m["level_std_db"], 1), "tonal_db": None if m["tonal_db"] is None else round(m["tonal_db"], 1),
                "warnings": warns, "grade": _grade(m, prepared_s, warns, mode), "guidance": GUIDANCE}
        if note:
            info["note"] = note
        return out, info

    if len(mask) == 0 or speech_s < MIN_GOOD_S * 0.6:
        out, gain_db = normalize(y[: int(sr * max_s)], sr=sr)
        o, info = finish(out, gain_db, "fallback", 0)
        info["warnings"].insert(0, {"code": "no_speech", "text": "Almost no speech was detected in this clip."})
        info["grade"] = "poor"
        return o, info

    takes = find_takes(y, sr, mask, hop)
    rms_all, _ = _frames_rms(y, sr)
    if is_noise_gated(rms_all, mask):
        base["gated"] = True
    prepared_takes = []
    for t in takes:
        ty, tm = squeeze_pauses(y[t[0] * hop: t[1] * hop], sr, mask[t[0]:t[1]], hop)
        prepared_takes.append((ty, tm))
    long_idx = [i for i, (ty, tm) in enumerate(prepared_takes) if len(tm) * FRAME_S >= SINGLE_MIN_S]
    if long_idx:
        best = None
        for i in long_idx:
            ty, tm = prepared_takes[i]
            cand = _best_single_window(ty, sr, tm, hop, (0, len(tm)), max_s)
            if best is None or cand[0] > best[0][0]:
                best = (cand, i)
        (sc, s0, s1, _), i = best
        ty, tm = prepared_takes[i]
        if (s1 - s0) < len(tm):
            s0, s1 = _snap(tm, s0, s1, 0, len(tm))
        seg = ty[s0 * hop: s1 * hop]
        wm, wh = speech_mask(seg, sr)
        out, gain_db = normalize(seg, wm, wh, sr)
        return finish(out, gain_db, "single", len(takes))
    take_speech = sum(float(mask[a:b].sum()) for a, b in takes) * FRAME_S
    if len(takes) == 1 and take_speech >= 0.8 * speech_s:
        s0, s1 = takes[0]
        seg = y[s0 * hop: s1 * hop]
        wm, wh = speech_mask(seg, sr)
        out, gain_db = normalize(seg, wm, wh, sr)
        return finish(out, gain_db, "single", len(takes), note="short single take")
    # several short takes: stitch their speech together (pauses squeezed), best 25 s
    cond, cmask, chop = condense(y, sr)
    if len(cond) / sr < MIN_GOOD_S:
        out, gain_db = normalize(y[: int(sr * max_s)], sr=sr)
        return finish(out, gain_db, "fallback", len(takes))
    win = best_window(cond, cmask, chop, sr, max_s)
    wm, wh = speech_mask(win, sr)
    out, gain_db = normalize(win, wm, wh, sr)
    if len(takes) <= 1:  # one recording with long pauses (squeezed), not joined clips
        return finish(out, gain_db, "single", len(takes), note="long pauses shortened")
    return finish(out, gain_db, "stitched", len(takes))


def _read_meta(meta: Path) -> dict | None:
    try:
        d = json.loads(meta.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def prepared_ref(ref: Path, max_s: float = MAX_S) -> Path:
    """Return the cached prepared reference for ref.wav, (re)building it if ref.wav or the algorithm changed.

    Falls back to the original file if anything goes wrong, so conversion never breaks because of this."""
    import soundfile as sf
    ref = Path(ref)
    out = ref.with_name("ref_prepared.wav")
    meta = ref.with_name("ref_prepared.json")
    try:
        with _lock:
            st = ref.stat()
            sig = {"v": PREP_VERSION, "size": st.st_size, "mtime": int(st.st_mtime), "max_s": max_s}
            old = _read_meta(meta)
            if old and out.exists() and {k: old.get(k) for k in sig} == sig and "f0_hz" in old:
                return out
            y, sr = sf.read(str(ref), dtype="float32", always_2d=True)
            y = y.mean(axis=1)
            prep, info = prepare_array(y, sr, max_s)
            try:
                import pitch
                f = pitch.median_f0(prep, sr)
                info["f0_hz"] = None if f.get("hz") is None else round(float(f["hz"]), 1)
                info["f0_voiced_s"] = f.get("voiced_s")
            except Exception:  # noqa: BLE001
                info["f0_hz"] = None
            tmp = out.with_name("ref_prepared.tmp.wav")
            sf.write(str(tmp), prep, sr, subtype="PCM_16")
            os.replace(tmp, out)
            meta.write_text(json.dumps({**sig, **info}), encoding="utf-8")
            return out
    except Exception:  # noqa: BLE001
        return ref


def quality_info(ref: Path, max_s: float = MAX_S) -> dict | None:
    """Reference quality report for the voice card (builds the prepared reference if needed). None on failure."""
    ref = Path(ref)
    p = prepared_ref(ref, max_s)
    if p == ref:
        return None
    d = _read_meta(ref.with_name("ref_prepared.json"))
    if not d:
        return None
    keys = ("mode", "takes", "original_s", "prepared_s", "speech_s", "snr_db", "clip_pct", "level_std_db",
            "warnings", "grade", "guidance", "f0_hz", "algo", "note", "tonal_db", "gated")
    return {k: d.get(k) for k in keys if k in d}


def reference_f0(ref: Path) -> float | None:
    """Median pitch (Hz) of the prepared reference, from the cache written by prepared_ref()."""
    ref = Path(ref)
    if prepared_ref(ref) == ref:
        return None
    d = _read_meta(ref.with_name("ref_prepared.json")) or {}
    v = d.get("f0_hz")
    return float(v) if v else None
