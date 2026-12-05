"""Streaming live voice changer (1.4.6): block-by-block conversion while you talk.

Modelled on Seed-VC's official real-time GUI (real-time-gui.py in the pinned Seed-VC source):
  * the microphone stream is cut into fixed blocks (block_s, a multiple of 20 ms);
  * every block is converted together with ~2.5 s of left context (the content encoder needs it) and a
    tiny right context, with only a few diffusion steps and the voice reference cached once per session;
  * consecutive output blocks are joined with SOLA (find the best-matching offset inside a 20 ms search
    window, then crossfade 50 ms), so there are no clicks or phase jumps between blocks.

Everything in this module is numpy + stdlib so it runs (and is unit-tested) in the main app; the GPU
work happens in the Seed-VC worker (seedvc_worker.SeedVC.stream_infer), reached through an `infer`
callable. Time is passed in explicitly wherever a decision depends on it, so the tests need no sleeps.
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np

IN_SR = 16000          # microphone stream from the browser
UNIT_S = 0.02          # Seed-VC's real-time GUI works in 20 ms units (zc = sr // 50)
UNIT_16K = 320

EXTRA_S = 2.5          # left context for the content encoder (real-time-gui extra_time_ce)
DIT_EXTRA_S = 0.5      # left context the diffusion model sees (extra_time); the rest is cut after the encoder
RIGHT_S = 0.02         # right context (extra_time_right)
CROSSFADE_S = 0.05     # crossfade between blocks
CFG_RATE = 0.0   # streaming default. Measured on an RTX 2070 Super: same speed as 0.7 (the cost is per step) but
                 # about half the hiss with few steps and fp16; speaker similarity unchanged (WavLM-SV 0.88-0.89)

# Latency presets, tuned on an RTX 2070 Super (8 GB). Per-block GPU time is about 45 ms (Whisper features) +
# 60 ms (vocoder) + 32 ms per diffusion step, almost independent of the block length, so SMALLER blocks need MORE
# GPU time per second of speech: "Low" is the hardest to keep up with and "Smooth" the easiest. When the
# converter falls behind, the app steps down Low -> Balanced -> Smooth (and then suggests Phrase mode).
STREAM_PRESETS = {
    "low":      {"label": "Low",      "block_s": 0.24, "steps": 3, "ref_s": 3.0, "cfg": 0.0, "jitter_s": 0.06},
    "balanced": {"label": "Balanced", "block_s": 0.30, "steps": 4, "ref_s": 4.0, "cfg": 0.0, "jitter_s": 0.08},
    "smooth":   {"label": "Smooth",   "block_s": 0.50, "steps": 8, "ref_s": 5.0, "cfg": 0.0, "jitter_s": 0.10},
}
PRESET_ORDER = ("low", "balanced", "smooth")     # stepping DOWN = moving right
LIVE_MODES = ("stream", "phrase")
MODE_LABELS = {"stream": "Streaming", "phrase": "Phrase"}
CLIENT_PACKET_MS = 40   # browser packet size in streaming mode (phrase mode keeps 100 ms)
DEVICE_LATENCY_MS = 30  # typical WASAPI/MME output buffer, added to the end-to-end estimate


def next_preset(cur: str) -> str | None:
    """The next easier preset, or None when already at the easiest."""
    try:
        i = PRESET_ORDER.index(cur)
    except ValueError:
        return "balanced"
    return PRESET_ORDER[i + 1] if i + 1 < len(PRESET_ORDER) else None


def _units(seconds: float) -> int:
    return max(1, int(round(seconds / UNIT_S)))


class StreamGeometry:
    """Block / context sizes for one preset, in 20 ms units, 16 kHz samples and output samples."""

    def __init__(self, preset: str = "balanced", sr_out: int = 22050, block_s: float | None = None,
                 extra_s: float = EXTRA_S, dit_extra_s: float = DIT_EXTRA_S, right_s: float = RIGHT_S,
                 crossfade_s: float = CROSSFADE_S, steps: int | None = None, ref_s: float | None = None,
                 cfg: float | None = None):
        p = STREAM_PRESETS.get(preset) or STREAM_PRESETS["balanced"]
        self.preset = preset if preset in STREAM_PRESETS else "balanced"
        self.sr = int(sr_out)
        self.zc = self.sr // 50                          # output samples per 20 ms unit
        self.block_u = _units(block_s if block_s is not None else p["block_s"])
        self.cross_u = _units(crossfade_s)
        self.extra_u = _units(extra_s)
        self.right_u = _units(right_s)                   # >= 1 (the worker slices [-out-tail:-tail])
        self.ce_dit_frames = int(round((extra_s - dit_extra_s) * 50))
        self.steps = int(steps if steps is not None else p["steps"])
        self.ref_s = float(ref_s if ref_s is not None else p["ref_s"])
        self.jitter_s = float(p["jitter_s"])
        self.cfg = float(cfg if cfg is not None else p.get("cfg", CFG_RATE))
        # output-domain frames (model sample rate), same formulas as real-time-gui.start_vc
        self.block_frame = self.block_u * self.zc
        self.sola_buffer_frame = min(self.cross_u * self.zc, 4 * self.zc)
        self.sola_search_frame = self.zc                 # 20 ms search window (as in the GUI)
        # 20 ms units the worker must return: block + crossfade + search
        self.return_length = (self.block_frame + self.sola_buffer_frame + self.sola_search_frame) // self.zc
        self.skip_head = self.extra_u
        self.skip_tail = self.right_u
        self.block_16k = self.block_u * UNIT_16K
        self.window_16k = (self.skip_head + self.return_length + self.skip_tail) * UNIT_16K

    @property
    def block_s(self) -> float:
        return self.block_u * UNIT_S

    @property
    def algo_delay_s(self) -> float:
        """Delay the block structure itself adds: one block of buffering plus the right context and the part of
        every returned chunk that is held back for the next crossfade."""
        return self.block_s + self.right_u * UNIT_S + (self.sola_buffer_frame + self.sola_search_frame) / self.sr

    def public(self) -> dict:
        return {"preset": self.preset, "label": STREAM_PRESETS[self.preset]["label"], "block_ms": round(self.block_s * 1000),
                "steps": self.steps, "ref_s": self.ref_s, "cfg": self.cfg, "context_s": round(self.extra_u * UNIT_S, 2),
                "crossfade_ms": round(self.sola_buffer_frame / self.sr * 1000), "jitter_ms": round(self.jitter_s * 1000),
                "algo_ms": round(self.algo_delay_s * 1000)}


def fade_windows(n: int) -> tuple[np.ndarray, np.ndarray]:
    """sin^2 fade-in and its complement (equal-power for correlated signals, sums to exactly 1)."""
    if n <= 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    fi = (np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, n)) ** 2).astype(np.float32)
    return fi, (1.0 - fi).astype(np.float32)


def sola_offset(head: np.ndarray, sola_buffer: np.ndarray) -> int:
    """Best offset (0..len(head)-len(buffer)) where `head` matches the previous chunk's tail, by normalised
    cross-correlation (same as real-time-gui / DDSP-SVC)."""
    n = len(sola_buffer)
    span = len(head) - n + 1
    if n == 0 or span <= 1:
        return 0
    if not np.any(sola_buffer):
        return 0
    frames = np.lib.stride_tricks.sliding_window_view(head.astype(np.float64), n)[:span]
    num = frames @ sola_buffer.astype(np.float64)
    den = np.sqrt(np.sum(frames * frames, axis=1)) + 1e-8
    return int(np.argmax(num / den))


class SolaJoiner:
    """Joins overlapping converted chunks into one continuous stream (SOLA + crossfade)."""

    def __init__(self, block_frame: int, sola_buffer_frame: int, sola_search_frame: int):
        self.block_frame = int(block_frame)
        self.buf_n = int(sola_buffer_frame)
        self.search_n = int(sola_search_frame)
        self.fade_in, self.fade_out = fade_windows(self.buf_n)
        self.sola_buffer = np.zeros(self.buf_n, np.float32)
        self.last_offset = 0

    def reset(self) -> None:
        self.sola_buffer[:] = 0

    def resize(self, block_frame: int) -> None:
        """New block size (preset switch); the crossfade tail is kept so the switch is seamless."""
        self.block_frame = int(block_frame)

    def join(self, chunk: np.ndarray) -> np.ndarray:
        """chunk: >= block + crossfade + search samples. Returns exactly block_frame samples."""
        need = self.block_frame + self.buf_n + self.search_n
        chunk = np.asarray(chunk, dtype=np.float32)
        if len(chunk) < need:
            chunk = np.concatenate([np.zeros(need - len(chunk), np.float32), chunk])
        off = sola_offset(chunk[: self.buf_n + self.search_n], self.sola_buffer)
        self.last_offset = off
        w = chunk[off:].copy()
        w[: self.buf_n] = w[: self.buf_n] * self.fade_in + self.sola_buffer * self.fade_out
        self.sola_buffer = w[self.block_frame: self.block_frame + self.buf_n].copy()
        return w[: self.block_frame]


class EnergyGate:
    """Speech gate (same energy rule as the phrase segmenter): converting silence wastes GPU time and makes
    Seed-VC hiss, so silent blocks are skipped. A hangover keeps word endings; StreamConverter adds a short
    look-ahead (pre-roll) so a quiet consonant at the start of a word is not dropped."""

    FRAME = 480  # 30 ms

    def __init__(self, hangover_s: float = 0.30, preroll_s: float = 0.20, threshold: float = 0.008):
        import mic_sens
        self.noise = 0.004
        self.hangover_s = float(hangover_s)
        self.preroll_s = float(preroll_s)
        self.threshold_rms = mic_sens.clamp_threshold(threshold)
        self.open_until = -1.0
        self.level = 0.0

    def set_threshold(self, rms: float) -> None:
        import mic_sens
        self.threshold_rms = mic_sens.clamp_threshold(rms)

    def threshold(self) -> float:
        return float(self.threshold_rms)

    def force_open(self, t_audio: float) -> None:
        """Treat this moment as voiced (used when pre-roll look-ahead catches the start of a word)."""
        self.open_until = max(self.open_until, float(t_audio) + self.hangover_s)

    def voiced(self, x: np.ndarray, t_audio: float) -> bool:
        """x: one block of 16 kHz audio; t_audio: stream time (s) at the end of the block."""
        import mic_sens
        n = len(x) // self.FRAME
        hit = False
        level = 0.0
        thr = self.threshold()
        for i in range(max(1, n)):
            fr = x[i * self.FRAME:(i + 1) * self.FRAME] if n else x
            if len(fr) == 0:
                continue
            rms = float(np.sqrt(np.mean(fr * fr)))
            level = max(level, rms)
            if rms > thr:
                hit = True
            elif t_audio > self.open_until + 1e-6:
                self.noise = 0.98 * self.noise + 0.02 * rms
        self.level = mic_sens.display_level(level)
        if hit:
            self.open_until = t_audio + self.hangover_s
        # 1e-6: a hangover that lands exactly on a block boundary (e.g. 300 ms hang, 300 ms blocks)
        # must still count as open; float division would otherwise drop the ending.
        return hit or t_audio <= self.open_until + 1e-6


class StreamConverter:
    """Cuts the 16 kHz input into blocks, keeps the rolling context window, calls `infer` for each block and
    SOLA-joins the results.

    infer(window16k: float32, geom: StreamGeometry, semitones: float) -> (float32 audio at geom.sr with
    geom.return_length * geom.zc samples, info dict). It may raise; the error propagates from step().
    """

    HISTORY_S = 4.0

    def __init__(self, infer, geom: StreamGeometry, max_backlog_blocks: int = 3, gate: EnergyGate | None = None):
        self.infer = infer
        self.geom = geom
        self.max_backlog = max(1, int(max_backlog_blocks))
        self.gate = gate or EnergyGate()
        self.joiner = SolaJoiner(geom.block_frame, geom.sola_buffer_frame, geom.sola_search_frame)
        self.hist = np.zeros(int(self.HISTORY_S * IN_SR), np.float32)
        self._pending: list[np.ndarray] = []
        self._pending_n = 0
        self._arrivals: list[tuple[int, float]] = []   # (cumulative sample count, arrival time)
        self._in_total = 0          # samples pushed
        self._taken = 0             # samples consumed into blocks
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self.limiter = SoftLimiter()
        self.semitones = 0.0
        self.blocks = 0
        self.dropped_blocks = 0
        self.closed = False
        self._held: dict | None = None   # last uncommitted silent block (pre-roll look-ahead)

    # ---------------------------------------------------------------- input side (receive loop)
    def push(self, x: np.ndarray, t_arrival: float | None = None) -> None:
        x = np.asarray(x, dtype=np.float32)
        if not len(x):
            return
        with self._cv:
            self._pending.append(x)
            self._pending_n += len(x)
            self._in_total += len(x)
            self._arrivals.append((self._in_total, time.time() if t_arrival is None else t_arrival))
            del self._arrivals[:-64]
            self._cv.notify_all()

    def pending_blocks(self) -> int:
        with self._lock:
            return self._pending_n // self.geom.block_16k

    def _preroll_n(self) -> int:
        return max(1, int(round(float(getattr(self.gate, "preroll_s", 0.0)) * IN_SR)))

    def _can_step(self) -> bool:
        """A full block is waiting, or a held silent block has enough look-ahead (or the stream is closing)."""
        if self._held is not None:
            return self._pending_n >= self._preroll_n() or self._pending_n >= self.geom.block_16k or self.closed
        return self._pending_n >= self.geom.block_16k

    def wait_block(self, timeout: float) -> bool:
        with self._cv:
            if self._can_step():
                return True
            if self.closed:
                return False
            self._cv.wait(timeout)
            return self._can_step()

    def close(self) -> None:
        with self._cv:
            self.closed = True
            self._cv.notify_all()

    def _take(self, n: int) -> np.ndarray:
        out = np.empty(n, np.float32)
        o = 0
        while o < n:
            a = self._pending[0]
            k = min(n - o, len(a))
            out[o:o + k] = a[:k]
            o += k
            if k == len(a):
                self._pending.pop(0)
            else:
                self._pending[0] = a[k:]
        self._pending_n -= n
        self._taken += n
        return out

    def _arrival_of(self, sample_index: int) -> float | None:
        for total, t in self._arrivals:
            if total >= sample_index:
                return t
        return self._arrivals[-1][1] if self._arrivals else None

    def _shift_in(self, x: np.ndarray) -> None:
        n = len(x)
        if n >= len(self.hist):
            self.hist[:] = x[-len(self.hist):]
        else:
            self.hist[:-n] = self.hist[n:]
            self.hist[-n:] = x

    # ---------------------------------------------------------------- preset switch
    def set_geometry(self, geom: StreamGeometry) -> None:
        """Switch preset mid-stream: the input history and the crossfade tail are kept, so there is no gap."""
        with self._lock:
            self.geom = geom
            if geom.sola_buffer_frame != self.joiner.buf_n or geom.sola_search_frame != self.joiner.search_n:
                self.joiner = SolaJoiner(geom.block_frame, geom.sola_buffer_frame, geom.sola_search_frame)
            else:
                self.joiner.resize(geom.block_frame)

    def reset_output(self) -> None:
        """After bypass: forget the crossfade tail so the voice fades back in."""
        self.joiner.reset()

    def flush_input(self) -> None:
        with self._lock:
            self._pending, self._pending_n = [], 0
            self._taken = self._in_total
            self._held = None

    # ---------------------------------------------------------------- one block (converter thread)
    def _peek(self, n: int) -> np.ndarray:
        """Copy up to n pending samples without consuming them. Caller must hold the lock."""
        n = min(max(0, int(n)), self._pending_n)
        out = np.empty(n, np.float32)
        o = 0
        for a in self._pending:
            k = min(n - o, len(a))
            out[o:o + k] = a[:k]
            o += k
            if o >= n:
                break
        return out

    def _emit(self, window: np.ndarray, blk: np.ndarray, voiced: bool, dropped: int,
              t_complete: float | None, t_audio: float, now: float | None) -> dict:
        g = self.geom
        self.dropped_blocks += dropped
        self.blocks += 1
        t0 = time.time() if now is None else now
        info: dict = {}
        infer_s = 0.0
        if voiced:
            t1 = time.time()
            chunk, info = self.infer(window, g, self.semitones)
            infer_s = float((info or {}).get("infer_s") or (time.time() - t1))
        else:
            chunk = np.zeros(g.return_length * g.zc, np.float32)
        out = self.limiter.process(self.joiner.join(chunk), g.sr)
        return {"audio": out, "input": blk, "voiced": voiced, "infer_s": infer_s, "dropped": dropped, "info": info or {},
                "t_complete": t_complete, "t_start": t0, "level": self.gate.level, "block_s": g.block_s, "t_audio": t_audio}

    def step(self, now: float | None = None) -> dict | None:
        """Convert the next block. Returns None if a full block is not there yet, else
        {"audio": float32 (block_frame samples at geom.sr), "voiced", "infer_s", "dropped", "wait_s", "info"}.

        While the gate is closed, the most recent silent block is held for `gate.preroll_s` so a quiet
        consonant at the start of the next word can still be converted. Already-open (voiced / hangover)
        blocks are emitted immediately, so this does not add delay while you are talking.
        """
        import mic_sens
        g = self.geom
        held_job = None
        with self._lock:
            # A held silent block: wait for look-ahead (or close) before committing it as silence.
            if self._held is not None:
                peek = self._peek(self._preroll_n())
                have_peek = len(peek) >= self._preroll_n() or self.closed
                if not have_peek and self._pending_n < g.block_16k:
                    return None
                held = self._held
                ahead_voiced = mic_sens.any_voiced(peek, self.gate.threshold()) if len(peek) else False
                self._held = None
                held_job = (held, ahead_voiced)

            elif self._pending_n < g.block_16k:
                return None
        if held_job is not None:
            held, ahead_voiced = held_job
            if ahead_voiced:
                self.gate.force_open(held["t_audio"])
            # convert the held block when look-ahead is speech so the word start is not silence
            return self._emit(held["window"], held["blk"], bool(ahead_voiced), held["dropped"],
                              held["t_complete"], held["t_audio"], now)
        with self._lock:
            if self._pending_n < g.block_16k:
                return None
            dropped = 0
            # fell behind: skip to the newest block (older audio still enters the context window)
            while self._pending_n > g.block_16k * (self.max_backlog + 1):
                self._shift_in(self._take(g.block_16k))
                dropped += 1
            blk = self._take(g.block_16k)
            self._shift_in(blk)
            t_complete = self._arrival_of(self._taken)
            window = self.hist[-g.window_16k:].copy()
            t_audio = self._taken / IN_SR

        voiced = self.gate.voiced(blk, t_audio)
        if not voiced and self.gate.preroll_s > 0 and not self.closed:
            # Hold this silent block until look-ahead arrives (next step commits or converts it).
            self._held = {"blk": blk, "window": window, "t_complete": t_complete, "t_audio": t_audio,
                          "dropped": dropped}
            # If look-ahead is already in the buffer, commit immediately so a full push+drain still finishes.
            with self._lock:
                already = self._pending_n >= self._preroll_n() or self._pending_n >= g.block_16k
            if already:
                return self.step(now)
            return None
        return self._emit(window, blk, voiced, dropped, t_complete, t_audio, now)


class RtfMonitor:
    """Real-time factor = GPU time per block / block length, over the last few seconds of VOICED blocks.
    Above 1.0 the converter cannot keep up and the voice falls further behind."""

    def __init__(self, window_s: float = 3.0):
        self.window_s = window_s
        self.samples: list[tuple[float, float, float]] = []   # (time, infer_s, block_s)
        self.drops: list[float] = []

    def add(self, t: float, infer_s: float, block_s: float) -> None:
        self.samples.append((t, float(infer_s), float(block_s)))
        self._trim(t)

    def add_drop(self, t: float, n: int = 1) -> None:
        self.drops.extend([t] * int(n))
        self._trim(t)

    def _trim(self, t: float) -> None:
        cut = t - self.window_s
        self.samples = [s for s in self.samples if s[0] >= cut]
        self.drops = [d for d in self.drops if d >= cut]

    def clear(self) -> None:
        self.samples.clear()
        self.drops.clear()

    def rtf(self) -> float | None:
        if not self.samples:
            return None
        return sum(s[1] for s in self.samples) / max(1e-6, sum(s[2] for s in self.samples))

    def covered_s(self) -> float:
        return sum(s[2] for s in self.samples)

    def keeping_up(self) -> bool | None:
        r = self.rtf()
        if r is None:
            return None
        return r < 1.0 and not self.drops


class StepDown:
    """Decides when to move to an easier preset: the converter has been too slow (RTF >= limit, or blocks were
    dropped) for `sustain_s` seconds of measured speech. After a switch it waits `cooldown_s` before judging
    again, so the new preset gets a fair measurement."""

    def __init__(self, limit: float = 1.0, sustain_s: float = 3.0, cooldown_s: float = 5.0):
        self.limit = limit
        self.sustain_s = sustain_s
        self.cooldown_s = cooldown_s
        self.bad_since: float | None = None
        self.quiet_until = 0.0
        self.suggested_phrase = False

    def reset(self, now: float) -> None:
        self.bad_since = None
        self.quiet_until = now + self.cooldown_s

    def check(self, now: float, mon: RtfMonitor, preset: str) -> dict | None:
        """Returns None, {"action": "preset", "to": name} or {"action": "phrase"} (once)."""
        if now < self.quiet_until:
            return None
        r = mon.rtf()
        bad = (r is not None and r >= self.limit and mon.covered_s() >= 1.0) or len(mon.drops) >= 2
        if not bad:
            self.bad_since = None
            return None
        if self.bad_since is None:
            self.bad_since = now
            return None
        if now - self.bad_since < self.sustain_s:
            return None
        nxt = next_preset(preset)
        self.reset(now)
        mon.clear()
        if nxt:
            return {"action": "preset", "to": nxt}
        if not self.suggested_phrase:
            self.suggested_phrase = True
            return {"action": "phrase"}
        return None


class SoftLimiter:
    """Keeps streamed blocks out of clipping without a whole-phrase peak normalisation (phrase mode scales the
    finished phrase; a stream cannot look ahead). Gain changes are ramped across the block (no zipper noise or
    clicks), the release is slow, and a gentle soft-clip catches the few samples a ramp cannot."""

    def __init__(self, ceiling: float = 0.89, release_per_s: float = 0.5):
        self.ceiling = ceiling
        self.release_per_s = release_per_s
        self.gain = 1.0

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if not len(x):
            return x
        peak = float(np.max(np.abs(x)))
        want = min(1.0, self.ceiling / peak) if peak > 0 else 1.0
        dur = len(x) / sr
        if want < self.gain:
            new = want                                         # attack within this block
        else:
            new = min(want, self.gain + self.release_per_s * dur)  # slow release
        ramp_n = min(len(x), max(1, int(0.01 * sr)))
        g = np.full(len(x), new, np.float32)
        g[:ramp_n] = np.linspace(self.gain, new, ramp_n, dtype=np.float32)
        self.gain = new
        y = x * g
        over = np.abs(y) > self.ceiling
        if np.any(over):                                       # soft knee above the ceiling, never past 1.0
            c = self.ceiling
            y[over] = np.sign(y[over]) * (c + (1 - c) * np.tanh((np.abs(y[over]) - c) / (1 - c)))
        return y


class StreamResampler:
    """Linear-interpolating resampler that keeps its phase between calls, so a stream cut into blocks is
    resampled exactly like one long signal (np.interp per block would bend the time axis at every edge)."""

    def __init__(self, sr_in: int, sr_out: int):
        self.sr_in, self.sr_out = int(sr_in), int(sr_out)
        self.step = self.sr_in / self.sr_out
        self.pos = 0.0                    # position of the next output sample, relative to buffer start
        self.prev = np.zeros(0, np.float32)

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if self.sr_in == self.sr_out:
            return x
        buf = np.concatenate([self.prev, x]) if len(self.prev) else x
        if len(buf) < 2:
            self.prev = buf
            return np.zeros(0, np.float32)
        last = len(buf) - 1               # need buf[i0 + 1]
        n = int(math.floor((last - 1e-9 - self.pos) / self.step)) + 1 if self.pos < last else 0
        if n <= 0:
            self.prev = buf[-1:]
            self.pos -= len(buf) - 1
            return np.zeros(0, np.float32)
        p = self.pos + self.step * np.arange(n)
        i0 = np.floor(p).astype(np.int64)
        fr = (p - i0).astype(np.float32)
        y = buf[i0] * (1 - fr) + buf[np.minimum(i0 + 1, last)] * fr
        nxt = self.pos + self.step * n
        keep_from = int(math.floor(nxt))
        keep_from = min(keep_from, last)
        self.prev = buf[keep_from:].copy()
        self.pos = nxt - keep_from
        return y.astype(np.float32)


class JitterBuffer:
    """Output buffer between the converter (bursty: one block every block_s) and the sound card (steady).

    * Starts (and restarts after a gap) with `target_s` of silence in front of the audio, which absorbs the
      converter's timing jitter.
    * On an underrun the last samples are faded out (no click), the buffer refills to target and fades in.
    * If it grows beyond `max_s` (the device runs slow or a burst arrived) the oldest audio is dropped with a
      short crossfade, so latency cannot creep up.
    Thread-safe: push() from the writer thread, pull() from the audio callback."""

    def __init__(self, sr: int, target_s: float = 0.07, max_s: float = 0.6, fade_s: float = 0.005):
        self.sr = int(sr)
        self.target = max(1, int(target_s * sr))
        self.max = max(self.target * 2, int(max_s * sr))
        self.fade = max(1, int(fade_s * sr))
        self.buf = np.zeros(0, np.float32)
        self.playing = False
        self.fade_in_pending = False
        self.predelay = 0
        self.underruns = 0
        self.dropped_samples = 0
        self.last_out = 0.0
        self._lock = threading.Lock()

    def level_s(self) -> float:
        """Audio waiting to be heard (including the start-up silence still to play)."""
        return (len(self.buf) + max(0, self.predelay)) / self.sr

    def set_target(self, target_s: float) -> None:
        with self._lock:
            self.target = max(1, int(target_s * self.sr))
            self.max = max(self.max, self.target * 2)

    def push(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float32)
        with self._lock:
            self.buf = np.concatenate([self.buf, x]) if len(self.buf) else x.copy()
            if len(self.buf) > self.max:
                drop = len(self.buf) - self.target
                f = min(self.fade, drop, len(self.buf) - drop)
                if f > 0:
                    fi, fo = fade_windows(f)
                    head = self.buf[drop:drop + f] * fi + self.buf[drop - f:drop] * fo
                    self.buf = np.concatenate([head, self.buf[drop + f:]])
                else:
                    self.buf = self.buf[drop:]
                self.dropped_samples += drop

    def pull(self, n: int) -> np.ndarray:
        out = np.zeros(n, np.float32)
        with self._lock:
            o = 0
            if not self.playing:
                if not len(self.buf):
                    return out
                # (re)start: hold back `target` of silence in front of the audio, so the next block may arrive up to
                # `target` late without a gap, however big the burst that just arrived was
                self.playing = True
                self.fade_in_pending = True
                self.predelay = self.target
            if self.predelay > 0:
                k0 = min(n, self.predelay)
                self.predelay -= k0
                o = k0
                if o == n:
                    return out
            k = min(n - o, len(self.buf))
            out[o:o + k] = self.buf[:k]
            self.buf = self.buf[k:]
            if self.fade_in_pending and k:
                f = min(self.fade, k)
                out[o:o + f] *= fade_windows(f)[0]
                self.fade_in_pending = False
            if o + k < n:                  # underrun: fade the tail we have, then silence until refilled
                f = min(self.fade, k)
                if f:
                    out[o + k - f:o + k] *= fade_windows(f)[1]
                self.playing = False
                self.underruns += 1
            if k:
                self.last_out = float(out[o + k - 1])
        return out

    def stats(self) -> dict:
        return {"level_ms": round((len(self.buf) + max(0, self.predelay)) / self.sr * 1000), "underruns": self.underruns,
                "dropped_ms": round(self.dropped_samples / self.sr * 1000), "playing": self.playing}


def latency_estimate_ms(geom: StreamGeometry, wait_s: float, infer_s: float, jitter_level_s: float,
                        packet_ms: float = CLIENT_PACKET_MS, device_ms: float = DEVICE_LATENCY_MS) -> int:
    """End-to-end delay for the first word of a block: browser packet + one block of buffering + right
    context + queue wait + GPU time + crossfade hold-back + output jitter buffer + sound-card buffer."""
    return int(round(packet_ms + geom.algo_delay_s * 1000 + (wait_s + infer_s + jitter_level_s) * 1000 + device_ms))
