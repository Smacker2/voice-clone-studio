""""Train this voice" for Phantom Voices 1.4.0: dataset preparation, the background training job, and the
choice of which model (base or fine-tuned) a voice uses.

Layout (all under the data folder, which the auto-updater never touches):
  data/training/<voice>/clips/<id>.wav       extra clips the user added for training (22.05 kHz mono)
  data/training/<voice>/dataset/*.wav        prepared 3-10 s utterances (rebuilt for every run)
  data/training/<voice>/dataset.json         dataset report (seconds, utterances, dropped, warnings)
  data/training/<voice>/run/ckpt_step_*.pth  resume checkpoint (newest only; deleted when training finishes)
  data/training/<voice>/state.json           job state (survives app restarts)
  data/training/<voice>/train.log            trainer output
  data/models/finetuned/<voice>/model.pth    the fine-tuned model (plain tensors)
  data/models/finetuned/<voice>/model.json   {"use": true, "steps", "created", "commit", "base", ...}

The training itself runs in the Seed-VC environment (seedvc_train.py), never in the app's own Python.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

import numpy as np

import refprep
import seedvc_engine as se

SR = 22050
UTT_MIN_S = 3.0
UTT_MAX_S = 10.0
UTT_TARGET_S = 7.0
MAX_TOTAL_S = 600.0       # use at most 10 minutes of speech
WARN_TOTAL_S = 60.0       # under 1 minute: warn (still allowed)
MIN_TOTAL_S = 6.0         # need at least this much clean speech to train at all
MAX_CLIPS_S = 15 * 60.0   # cap on extra clips the user can add (raw length)
CLIP_FRAC = 0.0005        # an utterance with more than 0.05 % full-scale samples is clipped
NOISY_SNR_DB = 12.0
STEP_PRESETS = {"quick": 300, "standard": 600, "thorough": 1000}
STEP_LABELS = {"quick": "Quick (300 steps)", "standard": "Standard (600 steps)", "thorough": "Thorough (1000 steps)"}
DEFAULT_PRESET = "standard"
SAVE_EVERY = 100
CANCEL_WAIT_S = 45.0
ACTIVE = ("preparing", "starting", "running")


# --------------------------------------------------------------------------- dataset preparation
def _load_mono(path: Path, max_s: float | None = None) -> np.ndarray:
    """Load a file as mono 22.05 kHz. With max_s only the first max_s seconds are read (long library sources)."""
    import soundfile as sf
    with sf.SoundFile(str(path)) as f:
        sr = f.samplerate
        y = f.read(int(max_s * sr) if max_s else -1, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        try:
            from scipy.signal import resample_poly
            g = np.gcd(int(sr), SR)
            y = resample_poly(y, SR // g, int(sr) // g).astype(np.float32)
        except Exception:  # noqa: BLE001
            n = int(round(len(y) * SR / sr))
            y = np.interp(np.linspace(0, len(y) - 1, n), np.arange(len(y)), y).astype(np.float32)
    return y


def split_utterances(y: np.ndarray, sr: int = SR, min_s: float = UTT_MIN_S, max_s: float = UTT_MAX_S,
                     target_s: float = UTT_TARGET_S) -> list[tuple[int, int]]:
    """Sample ranges of 3-10 s utterances, cut in pauses. Long stretches without a pause are cut at the
    quietest point. Pieces shorter than min_s are left out."""
    mask, hop = refprep.speech_mask(y, sr)
    n = len(mask)
    if n == 0 or not mask.any():
        return []
    rms, _ = refprep._frames_rms(y, sr)
    rms = rms[:n]
    fs = refprep.FRAME_S
    # candidate cut points: the middle of every pause of 0.12 s or more, weighted by pause length
    cuts = []
    for a, b, v in refprep._runs(mask):
        if not v and a > 0 and b < n and (b - a) * fs >= 0.12:
            cuts.append(((a + b) // 2, (b - a) * fs))
    first = int(np.flatnonzero(mask)[0])
    last = int(np.flatnonzero(mask)[-1]) + 1
    pad = int(0.1 / fs)
    pos = max(0, first - pad)
    end = min(n, last + pad)
    out = []
    lo_f, hi_f, tgt_f = int(min_s / fs), int(max_s / fs), int(target_s / fs)
    while end - pos >= lo_f:
        if end - pos <= hi_f:
            out.append((pos, end))
            break
        cand = [(c, w) for c, w in cuts if pos + lo_f <= c <= pos + hi_f]
        if cand:
            # prefer long pauses near the target length
            c = max(cand, key=lambda cw: cw[1] - abs(cw[0] - (pos + tgt_f)) * fs * 0.15)[0]
        else:
            seg = rms[pos + tgt_f: pos + hi_f]
            c = pos + tgt_f + int(np.argmin(seg)) if len(seg) else pos + hi_f
        out.append((pos, c))
        pos = c
        # skip the rest of the pause
        while pos < end and not mask[pos]:
            pos += 1
        pos = max(0, pos - pad)
    res = []
    for a, b in out:
        # trim to speech with a little padding
        idx = np.flatnonzero(mask[a:b])
        if len(idx) == 0:
            continue
        s0 = max(a, a + int(idx[0]) - pad)
        s1 = min(b, a + int(idx[-1]) + 1 + pad)
        if (s1 - s0) * fs >= min_s - 1e-6:
            res.append((s0 * hop, min(len(y), s1 * hop)))
    return res


def judge_utterance(seg: np.ndarray, sr: int = SR) -> str | None:
    """Reason to drop an utterance ("clipped", "noisy", "music", "no_speech") or None to keep it."""
    if len(seg) == 0:
        return "no_speech"
    if float(np.mean(np.abs(seg) >= refprep.CLIP_LEVEL)) > CLIP_FRAC:
        return "clipped"
    m, hop = refprep.speech_mask(seg, sr)
    if not m.any() or float(m.sum()) * refprep.FRAME_S < 1.5:
        return "no_speech"
    q = refprep.measure(seg, sr, m, hop)
    if q.get("tonal_db") is not None and q["tonal_db"] >= refprep.TONAL_MUSIC_DB:
        return "music"
    if q["snr_db"] < NOISY_SNR_DB:
        return "noisy"
    return None


def prepare_dataset(sources: list[Path], out_dir: Path, max_total_s: float = MAX_TOTAL_S, max_raw_s: float = MAX_CLIPS_S) -> dict:
    """Split every source into clean 3-10 s utterances, normalise them and write them to out_dir (emptied
    first). Returns the report shown in the UI."""
    import soundfile as sf
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    dropped = {"clipped": 0, "noisy": 0, "music": 0, "no_speech": 0, "over_limit": 0}
    total, kept, raw_s, unreadable, raw_capped = 0.0, 0, 0.0, 0, False
    for k, src in enumerate(sources):
        room = max_raw_s - raw_s
        if room < 1.0:  # the 15 minute cap on raw audio is used up
            raw_capped = True
            continue
        try:
            y = _load_mono(Path(src), room + 0.5)
        except Exception:  # noqa: BLE001
            unreadable += 1
            continue
        if len(y) / SR > room:
            y = y[: int(room * SR)]
            raw_capped = True
        raw_s += len(y) / SR
        for a, b in split_utterances(y):
            seg = y[a:b]
            why = judge_utterance(seg)
            if why:
                dropped[why] += 1
                continue
            dur = len(seg) / SR
            if total + dur > max_total_s:
                dropped["over_limit"] += 1
                continue
            m, hop = refprep.speech_mask(seg, SR)
            norm, _ = refprep.normalize(seg, m, hop, SR)
            sf.write(str(out_dir / f"utt_{k:02d}_{kept:04d}.wav"), norm, SR, subtype="PCM_16")
            kept += 1
            total += dur
    warnings = []
    if total < MIN_TOTAL_S:
        warnings.append({"code": "too_little", "text": f"Only {total:.0f} s of clean speech was found. Add clips with more clean speech (1-10 minutes works best)."})
    elif total < WARN_TOTAL_S:
        warnings.append({"code": "short", "text": f"Only {total:.0f} s of clean speech. Training works, but 1-10 minutes of clean speech gives a much closer match. Add more clips if you can."})
    if dropped["clipped"] + dropped["noisy"] + dropped["music"]:
        warnings.append({"code": "dropped", "text": "Left out " + ", ".join(
            f"{v} {k.replace('_', ' ')}" for k, v in dropped.items() if v and k in ("clipped", "noisy", "music")) + " piece(s)."})
    if dropped["over_limit"]:
        warnings.append({"code": "over_limit", "text": f"Used the first {max_total_s / 60:.0f} minutes of clean speech; the rest was left out."})
    if unreadable:
        warnings.append({"code": "unreadable", "text": f"{unreadable} file(s) could not be read."})
    if raw_capped:
        warnings.append({"code": "raw_cap", "text": f"Only the first {max_raw_s / 60:.0f} minutes of the audio were used (the limit for one training run)."})
    return {"utterances": kept, "seconds": round(total, 1), "raw_seconds": round(raw_s, 1), "dropped": dropped,
            "warnings": warnings, "ok": total >= MIN_TOTAL_S and kept >= 1, "sources": len(sources)}


# --------------------------------------------------------------------------- trained-model selection
def model_compatible(meta: dict | None) -> bool:
    return bool(meta) and meta.get("commit") == se.SEEDVC_COMMIT and meta.get("base") == base_model_name()


def base_model_name() -> str:
    return next(f["file"] for f in se.HF_FILES if f["key"] == "dit")


def select_checkpoint(model_dir: Path) -> Path | None:
    """The fine-tuned model to use for a voice, or None for the base model. A model is used only when it
    exists, the per-voice toggle is on, and it was trained from the base model this app installs."""
    model_dir = Path(model_dir)
    pth = model_dir / "model.pth"
    try:
        meta = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict) or not meta.get("use", True) or not pth.is_file() or pth.stat().st_size < 1024:
        return None
    if not model_compatible(meta):
        return None
    return pth


# --------------------------------------------------------------------------- the job manager
class TrainingManager:
    """One training job at a time (it needs the whole GPU). State is saved per voice, so the UI and a
    restarted app know where a job stopped; a stopped job resumes from its newest checkpoint."""

    def __init__(self, data: Path, engines, voices_dir: Path, popen=None, library=None, gate=None):
        self.data = Path(data)
        self.gate = gate                # loadguard.LoadGate (1.4.8): training's model load waits its turn and checks memory
        self.library = library          # library.Library (1.4.2) or None: clips then live in data/training/<voice>/clips
        self.engines = engines
        self.voices = Path(voices_dir)
        self.root = self.data / "training"
        self.models = self.data / "models" / "finetuned"
        self.popen = popen or subprocess.Popen
        self._lock = threading.RLock()
        self._states: dict[str, dict] = {}
        self.active: str | None = None
        self._proc = None
        self._thread = None
        self._job_sources: dict[str, list[dict]] = {}
        self.allow_cpu = os.environ.get("PV_TRAIN_ALLOW_CPU") == "1"
        self._recover()

    # ---- paths
    def tdir(self, vid: str) -> Path:
        return self.root / vid

    def mdir(self, vid: str) -> Path:
        return self.models / vid

    # ---- state
    def _default_state(self) -> dict:
        return {"status": "idle", "step": 0, "total": 0, "loss": None, "sec_per_step": None, "eta_s": None,
                "message": None, "error": None, "batch_size": None, "accum": None, "precision": None,
                "started": None, "finished": None, "preset": DEFAULT_PRESET, "attempts": 0, "vram_peak_mb": None,
                "device": None, "plan": None}

    def state(self, vid: str) -> dict:
        with self._lock:
            st = self._states.get(vid)
            if st is None:
                st = self._default_state()
                try:
                    raw = json.loads((self.tdir(vid) / "state.json").read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        st.update(raw)
                except (OSError, ValueError):
                    pass
                self._states[vid] = st
            return st

    def _save(self, vid: str) -> None:
        st = self.state(vid)
        d = self.tdir(vid)
        try:
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / "state.json.tmp"
            tmp.write_text(json.dumps(st), encoding="utf-8")
            os.replace(tmp, d / "state.json")
        except OSError:
            pass

    def _set(self, vid: str, **kw) -> None:
        with self._lock:
            self.state(vid).update(kw)
            self._save(vid)

    def _recover(self) -> None:
        """After an app restart: a job that was running is marked interrupted (resumable)."""
        if not self.root.is_dir():
            return
        for d in sorted(self.root.iterdir(), key=lambda p: p.parts):
            if not d.is_dir():
                continue
            st = self.state(d.name)
            if st.get("status") in ACTIVE:
                has_ck = any((d / "run").glob("ckpt_step_*.pth")) if (d / "run").is_dir() else False
                self._set(d.name, status="interrupted",
                          message=(f"Training stopped at step {st.get('step', 0)} of {st.get('total', 0)} when the app closed. "
                                   + ("Press Resume to continue from the last checkpoint." if has_ck else "Press Resume to start again.")))

    # ---- availability
    def availability(self) -> dict:
        """{"ok": bool, "reason": plain-language text when training is not possible here}."""
        e = self.engines
        try:
            if not e.installer.is_installed():
                st = (e.installer.state or {}).get("status")
                if st == "running":
                    return {"ok": False, "transient": True,
                            "reason": "Seed-VC is still installing. Training is available once it is ready."}
                return {"ok": False, "reason": "Seed-VC isn't installed, so voices can't be trained. Open Voice engine to install it."}
            pick = e.device_pick()
        except Exception as ex:  # noqa: BLE001
            return {"ok": False, "reason": f"Could not check the GPU ({ex})."}
        if self.allow_cpu:
            return {"ok": True, "reason": None}
        if pick.get("device") == "cpu":
            return {"ok": False, "reason": "Training needs an NVIDIA GPU. The processing device is set to CPU in Settings."}
        if not e.gpu().get("present"):
            return {"ok": False, "reason": "Training needs an NVIDIA graphics card, and none was found."}
        tier = e.tier()
        if tier.get("train_batch", 0) < 1:
            return {"ok": False, "reason": "This graphics card is too old or too small for training."}
        return {"ok": True, "reason": None}

    def busy(self) -> str | None:
        return self.active

    # ---- clips
    def clips_dir(self, vid: str) -> Path:
        return self.tdir(vid) / "clips"

    def _voice_name(self, vid: str) -> str:
        try:
            return json.loads((self.voices / vid / "meta.json").read_text(encoding="utf-8")).get("name") or vid
        except (OSError, ValueError):
            return vid

    def list_clips(self, vid: str) -> list[dict]:
        """Extra clips of this voice for the '+ Add clips' list. With the library (1.4.2) these are the voice's
        library clips, each with an include-in-training checkbox."""
        if self.library is not None:
            out = []
            for it in self.library.items(voice=vid, role="clip"):
                out.append({"id": it["id"], "seconds": round(float(it.get("duration") or 0), 1), "name": it.get("name") or it["id"],
                            "train": bool(it.get("train", True)), "exists": self.library.abs_path(it).is_file()})
            return out
        d = self.clips_dir(vid)
        out = []
        if d.is_dir():
            import soundfile as sf
            for p in sorted(d.glob("*.wav"), key=lambda q: q.parts):
                try:
                    dur = float(sf.info(str(p)).duration)
                except Exception:  # noqa: BLE001
                    dur = 0.0
                meta = {}
                try:
                    meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    pass
                out.append({"id": p.stem, "seconds": round(dur, 1), "name": meta.get("name") or p.stem, "train": True, "exists": True})
        return out

    def add_clip(self, vid: str, wav: Path, name: str | None = None) -> dict:
        import soundfile as sf
        have = sum(c["seconds"] for c in self.list_clips(vid))
        dur = float(sf.info(str(wav)).duration)
        if have + dur > MAX_CLIPS_S:
            raise ValueError(f"That would be more than {MAX_CLIPS_S / 60:.0f} minutes of extra clips. Remove some first.")
        if self.library is not None:
            it, created = self.library.add_file(Path(wav), voice=vid, voice_name=self._voice_name(vid), role="clip", kind="clip",
                                                original=name or "", name=(name or "clip"), train=True, move=True)
            return {"id": it["id"], "seconds": round(float(it.get("duration") or dur), 1), "name": it.get("name") or it["id"],
                    "train": bool(it.get("train", True)), "duplicate": not created}
        d = self.clips_dir(vid)
        d.mkdir(parents=True, exist_ok=True)
        cid = uuid.uuid4().hex[:10]
        shutil.move(str(wav), str(d / f"{cid}.wav"))
        (d / f"{cid}.json").write_text(json.dumps({"name": (name or "")[:80]}), encoding="utf-8")
        return {"id": cid, "seconds": round(dur, 1), "name": name or cid}

    def add_library_clip(self, vid: str, item_id: str) -> dict:
        """'Pick from the Library': use an existing library item of another voice (or an unassigned one) as extra
        training audio here. The audio is copied into this voice's library folder (the original stays where it is)."""
        if self.library is None:
            raise ValueError("The library is not available.")
        it = self.library.get(item_id)
        if not it:
            raise FileNotFoundError("That library item was not found.")
        p = self.library.abs_path(it)
        if not p.is_file():
            raise FileNotFoundError("The audio file for that library item is missing.")
        have = sum(c["seconds"] for c in self.list_clips(vid))
        if have + float(it.get("duration") or 0) > MAX_CLIPS_S:
            raise ValueError(f"That would be more than {MAX_CLIPS_S / 60:.0f} minutes of extra clips. Remove some first.")
        if it.get("voice") == vid and it.get("role") in ("clip", "source"):
            self.library.update(item_id, train=True)
            return {"id": it["id"], "seconds": it.get("duration"), "name": it.get("name"), "train": True, "duplicate": True}
        new, created = self.library.add_file(p, voice=vid, voice_name=self._voice_name(vid), role="clip", kind=it.get("kind") or "clip",
                                             original=it.get("original") or it.get("name") or "", name=it.get("name") or "clip",
                                             url=it.get("url"), train=True, move=False)
        return {"id": new["id"], "seconds": new.get("duration"), "name": new.get("name"), "train": True, "duplicate": not created}

    def set_clip_train(self, vid: str, cid: str, train: bool) -> bool:
        if self.library is None:
            return False
        it = self.library.get(cid)
        if not it or it.get("voice") != vid or it.get("role") not in ("clip", "source"):
            return False
        self.library.update(cid, train=bool(train))
        return True

    def delete_clip(self, vid: str, cid: str) -> bool:
        if not cid.isalnum():
            return False
        if self.library is not None:
            it = self.library.get(cid)
            if not it or it.get("voice") != vid or it.get("role") != "clip":
                return False
            return self.library.delete(cid)
        d = self.clips_dir(vid)
        found = False
        for ext in (".wav", ".json"):
            p = d / f"{cid}{ext}"
            if p.exists():
                p.unlink()
                found = True
        return found

    def _rel(self, p: Path) -> str:
        try:
            return Path(p).relative_to(self.data).as_posix()
        except ValueError:
            return str(p)

    def plan(self, vid: str) -> list[dict]:
        """The training audio for a voice, in order: [{id, role, name, seconds, used_s, file}], file relative to the
        data folder. With the library: the linked full source (or, if there is none, the voice's own sample) plus every
        clip ticked for training; identical audio is counted once and the total is capped at 15 minutes of raw audio."""
        out: list[dict] = []
        ref = self.voices / vid / "ref.wav"
        if self.library is None:
            if ref.exists():
                out.append({"id": "sample", "role": "sample", "name": "Voice sample", "seconds": None, "file": self._rel(ref)})
            for p in sorted(self.clips_dir(vid).glob("*.wav"), key=lambda q: q.parts) if self.clips_dir(vid).is_dir() else []:
                out.append({"id": p.stem, "role": "clip", "name": p.stem, "seconds": None, "file": self._rel(p)})
            return out
        lib = self.library
        seen: set[str] = set()
        sources = [i for i in lib.items(voice=vid, role="source") if i.get("train", True) and lib.abs_path(i).is_file()]
        clips = [i for i in lib.items(voice=vid, role="clip") if i.get("train", True) and lib.abs_path(i).is_file()]
        if not sources and ref.exists():
            import library as _lib
            out.append({"id": "sample", "role": "sample", "name": "Voice sample", "seconds": None, "file": self._rel(ref),
                        "sha1": _lib.pcm_sha1(ref)})
            if out[0]["sha1"]:
                seen.add(out[0]["sha1"])
        for it in sources + clips:
            sha = it.get("sha1")
            if sha and sha in seen:
                continue
            if sha:
                seen.add(sha)
            out.append({"id": it["id"], "role": it["role"], "name": it.get("name") or it["id"],
                        "seconds": float(it.get("duration") or 0), "file": self._rel(lib.abs_path(it)), "sha1": sha})
        left = MAX_CLIPS_S
        import soundfile as sf
        for e in out:
            if e["seconds"] is None:
                try:
                    e["seconds"] = round(float(sf.info(str(self.data / e["file"])).duration), 1)
                except Exception:  # noqa: BLE001
                    e["seconds"] = 0.0
            e["used_s"] = round(max(0.0, min(e["seconds"], left)), 1)
            left -= e["used_s"]
        return out

    def sources(self, vid: str) -> list[Path]:
        return [self.data / e["file"] for e in self.plan(vid)]

    # ---- trained model
    def model_info(self, vid: str) -> dict | None:
        d = self.mdir(vid)
        try:
            meta = json.loads((d / "model.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(meta, dict) or not (d / "model.pth").is_file():
            return None
        return {**meta, "use": bool(meta.get("use", True)), "compatible": model_compatible(meta),
                "size_mb": round((d / "model.pth").stat().st_size / 1e6)}

    def active_checkpoint(self, vid: str) -> Path | None:
        return select_checkpoint(self.mdir(vid))

    def set_use(self, vid: str, use: bool) -> dict | None:
        d = self.mdir(vid)
        info = self.model_info(vid)
        if info is None:
            return None
        meta = json.loads((d / "model.json").read_text(encoding="utf-8"))
        meta["use"] = bool(use)
        tmp = d / "model.json.tmp"
        tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(tmp, d / "model.json")
        return self.model_info(vid)

    def delete_model(self, vid: str) -> bool:
        d = self.mdir(vid)
        if not d.exists():
            return False
        shutil.rmtree(d, ignore_errors=True)
        return True

    def discard_progress(self, vid: str) -> None:
        if self.active == vid:
            raise RuntimeError("Training is running. Cancel it first.")
        shutil.rmtree(self.tdir(vid) / "run", ignore_errors=True)
        self._set(vid, **{k: v for k, v in self._default_state().items() if k != "preset"})

    def forget(self, vid: str) -> None:
        """The voice was deleted: stop its job and remove its training data and trained model."""
        if self.active == vid:
            self.cancel(vid, wait=True)
        with self._lock:
            self._states.pop(vid, None)
        shutil.rmtree(self.tdir(vid), ignore_errors=True)
        shutil.rmtree(self.mdir(vid), ignore_errors=True)

    # ---- public
    def public(self, vid: str) -> dict:
        st = dict(self.state(vid))
        if st.get("status") == "running" and st.get("sec_per_step") and st.get("total"):
            st["eta_s"] = round(max(0, st["total"] - st.get("step", 0)) * st["sec_per_step"])
        rpt = None
        try:
            rpt = json.loads((self.tdir(vid) / "dataset.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        run = self.tdir(vid) / "run"
        st["resumable"] = bool(run.is_dir() and any(run.glob("ckpt_step_*.pth")))
        st["dataset"] = rpt
        st["clips"] = self.list_clips(vid)
        try:
            st["audio"] = [{k: v for k, v in e.items() if k != "sha1"} for e in self.plan(vid)]
        except Exception:  # noqa: BLE001
            st["audio"] = []
        st["model"] = self.model_info(vid)
        st["active"] = self.active == vid
        return st

    def summary(self) -> dict:
        return {"busy": self.active, "availability": self.availability(), "presets": dict(STEP_PRESETS),
                "preset_labels": dict(STEP_LABELS), "default_preset": DEFAULT_PRESET,
                "min_total_s": MIN_TOTAL_S, "warn_total_s": WARN_TOTAL_S, "max_total_s": MAX_TOTAL_S}

    # ---- run
    def start(self, vid: str, preset: str = DEFAULT_PRESET, resume: bool = False, sources: list[dict] | None = None) -> dict:
        """Start a job now. sources is a plan() snapshot taken when the job was queued (default: the voice's plan now)."""
        if preset not in STEP_PRESETS:
            raise ValueError("Unknown training length.")
        av = self.availability()
        if not av["ok"]:
            raise RuntimeError(av["reason"])
        with self._lock:
            if self.active:
                raise RuntimeError("Another voice is training right now. Wait for it to finish or cancel it.")
            if not (self.voices / vid / "ref.wav").exists():
                raise FileNotFoundError("Voice not found.")
            snap = [dict(e) for e in (sources if sources is not None else self.plan(vid))]
            missing = [e.get("name") or e.get("file") for e in snap if not (self.data / str(e.get("file", ""))).is_file()]
            if missing:
                raise FileNotFoundError("Training audio is missing: " + ", ".join(str(m) for m in missing[:3]) + ".")
            if not snap:
                raise FileNotFoundError("This voice has no training audio.")
            self._job_sources[vid] = snap
            if not resume:
                shutil.rmtree(self.tdir(vid) / "run", ignore_errors=True)
            tier = self.engines.tier()
            st = self.state(vid)
            batch = int(st.get("batch_size") or 0) if resume and st.get("batch_size") else int(tier.get("train_batch") or 1)
            accum = int(st.get("accum") or 0) if resume and st.get("accum") else int(tier.get("train_accum") or 1)
            if not resume:
                batch, accum = max(1, int(tier.get("train_batch") or 1)), max(1, int(tier.get("train_accum") or 1))
            self.active = vid
            try:
                (self.tdir(vid) / "stop").unlink()
            except OSError:
                pass
            self._set(vid, status="preparing", step=st.get("step", 0) if resume else 0, total=STEP_PRESETS[preset],
                      preset=preset, message="Preparing the training clips...", error=None, started=time.time(),
                      finished=None, batch_size=max(1, batch), accum=max(1, accum), attempts=0, loss=None if not resume else st.get("loss"),
                      precision=tier.get("train_precision"), plan=snap)
            self._thread = threading.Thread(target=self._run, args=(vid,), daemon=True, name=f"train-{vid}")
            self._thread.start()
        return self.public(vid)

    def cancel(self, vid: str, wait: bool = False) -> dict:
        if self.active != vid:
            return self.public(vid)
        try:
            self.tdir(vid).mkdir(parents=True, exist_ok=True)
            (self.tdir(vid) / "stop").write_text("stop", encoding="utf-8")
        except OSError:
            pass
        self._set(vid, message="Stopping after the current step (saving progress)...")
        if wait and self._thread:
            self._thread.join(CANCEL_WAIT_S + 15)
        return self.public(vid)

    def join(self, timeout=None):
        if self._thread:
            self._thread.join(timeout)

    def _cmd(self, vid: str, batch: int, accum: int) -> tuple[list[str], dict]:
        p = self.engines.p
        pick = self.engines.device_pick()
        env_over, dev = se.launch_env(pick)
        st = self.state(vid)
        prec = st.get("precision") or "auto"
        cmd = [str(p.venv_python), str(p.app_root / "seedvc_train.py"), "--src", str(p.src), "--hf-cache", str(p.hf),
               "--dataset", str(self.tdir(vid) / "dataset"), "--run-dir", str(self.tdir(vid) / "run"),
               "--out", str(self.mdir(vid) / "model.pth"), "--steps", str(int(st["total"])),
               "--batch-size", str(batch), "--accum", str(accum), "--save-every", str(SAVE_EVERY),
               "--precision", prec if prec in ("fp16", "bf16", "fp32") else "auto", "--device", dev,
               "--stop-file", str(self.tdir(vid) / "stop")]
        if self.allow_cpu:
            cmd.append("--allow-cpu")
        env = dict(os.environ)
        for k in ("PYTHONPATH", "PYTHONHOME"):
            env.pop(k, None)
        env.update(env_over)
        env.update({"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "HF_HUB_DISABLE_TELEMETRY": "1",
                    "TQDM_DISABLE": "1"})
        if os.name != "nt":
            env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        return cmd, env

    def _run(self, vid: str) -> None:
        try:
            self._run_inner(vid)
        except Exception as e:  # noqa: BLE001
            import traceback
            self._log(vid, traceback.format_exc())
            self._set(vid, status="error", error=f"{type(e).__name__}: {e}", message="Training failed: " + str(e),
                      finished=time.time())
        finally:
            with self._lock:
                self.active = None
                self._proc = None

    def _log(self, vid: str, text: str) -> None:
        try:
            self.tdir(vid).mkdir(parents=True, exist_ok=True)
            with open(self.tdir(vid) / "train.log", "a", encoding="utf-8", errors="replace") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + text.rstrip() + "\n")
        except OSError:
            pass

    def _run_inner(self, vid: str) -> None:
        # 1. dataset
        snap = self._job_sources.pop(vid, None)
        rpt = prepare_dataset([self.data / e["file"] for e in snap] if snap else self.sources(vid), self.tdir(vid) / "dataset")
        (self.tdir(vid) / "dataset.json").write_text(json.dumps(rpt), encoding="utf-8")
        if not rpt["ok"]:
            self._set(vid, status="error", error="not enough clean speech",
                      message=(rpt["warnings"][0]["text"] if rpt["warnings"] else "Not enough clean speech to train on."),
                      finished=time.time())
            return
        if self._stop_requested(vid):
            self._set(vid, status="cancelled", message="Training cancelled.", finished=time.time())
            return
        # 2. free the GPU: the warm worker holds ~2 GB, which an 8 GB card needs for training
        try:
            self.engines.worker.stop()
        except Exception:  # noqa: BLE001
            pass
        # 3. train, retrying with a smaller batch on out-of-memory (progress resumes from the checkpoint)
        while True:
            st = self.state(vid)
            batch, accum = int(st["batch_size"]), int(st["accum"])
            self._set(vid, status="starting", attempts=int(st.get("attempts", 0)) + 1,
                      message="Loading the models for training (the first time also downloads about 234 MB)...")
            rc, last = self._run_process(vid, batch, accum)
            if rc == 0 and last.get("event") == "done":
                self._finish(vid, rpt)
                return
            if rc == 4 or last.get("event") == "cancelled":
                self._set(vid, status="cancelled", finished=time.time(),
                          message=f"Training cancelled at step {self.state(vid).get('step', 0)}. Press Resume to continue later.")
                return
            if rc == 3 or last.get("event") == "oom":
                if batch > 1:
                    nb = max(1, batch // 2)
                    self._log(vid, f"out of GPU memory at batch {batch}; retrying with batch {nb} x {accum * (batch // nb)}")
                    self._set(vid, batch_size=nb, accum=accum * (batch // nb),
                              message=f"The GPU ran out of memory; trying again with a smaller batch ({nb}).")
                    continue
                self._set(vid, status="error", error="out of GPU memory", finished=time.time(),
                          message=("The GPU ran out of memory even with the smallest batch. Close games and other apps "
                                   "that use the graphics card, then press Resume."))
                return
            err = last.get("error") or f"the trainer stopped (exit code {rc})"
            self._set(vid, status="error", error=err, finished=time.time(),
                      message="Training failed: " + err + ". The base model still works. Details are in the training log.")
            return

    def _stop_requested(self, vid: str) -> bool:
        return (self.tdir(vid) / "stop").exists()

    def _run_process(self, vid: str, batch: int, accum: int) -> tuple[int, dict]:
        import loadguard
        cmd, env = self._cmd(vid, batch, accum)
        self._log(vid, "$ " + " ".join(cmd))
        # 1.4.8: the trainer's model load is one of the heavy loads: wait for any other load to finish, make sure the
        # PC has the memory (unloading idle engines first), and run the load at below-normal priority. The gate is
        # released as soon as the trainer reports ready, so it is not held for the hours of training itself.
        gate_cm = self.gate.load("train") if self.gate is not None else loadguard.no_gate()
        try:
            ticket = gate_cm.__enter__()
        except loadguard.LoadRefused as e:
            return 5, {"event": "fatal", "error": str(e)}
        gate_open = [True]

        def gate_release():
            if gate_open[0]:
                gate_open[0] = False
                try:
                    gate_cm.__exit__(None, None, None)
                except Exception:  # noqa: BLE001
                    pass
        logf = open(self.tdir(vid) / "train.log", "a", encoding="utf-8", errors="replace")
        last: dict = {}
        try:
            proc = self.popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=logf, text=True,
                              encoding="utf-8", errors="replace", bufsize=1, env=env, **se._popen_kw())
        except Exception as e:  # noqa: BLE001
            logf.close()
            gate_release()
            return 2, {"event": "fatal", "error": f"could not start the trainer: {e}"}
        ticket.attach(getattr(proc, "pid", None))
        with self._lock:
            self._proc = proc
        killer = threading.Thread(target=self._watch_cancel, args=(vid, proc), daemon=True)
        killer.start()
        try:
            for line in proc.stdout:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                last = ev
                if ev.get("event") in ("ready", "fatal", "oom", "done", "cancelled"):
                    gate_release()          # loaded (or failed): other loads may go ahead, priority goes back to normal
                self._on_event(vid, ev)
            rc = proc.wait()
        finally:
            logf.close()
            gate_release()
        return rc, last

    def _watch_cancel(self, vid: str, proc) -> None:
        """If a stop was requested and the trainer does not exit in time, kill it."""
        t_stop = None
        while proc.poll() is None:
            if self._stop_requested(vid):
                t_stop = t_stop or time.time()
                if time.time() - t_stop > CANCEL_WAIT_S:
                    try:
                        proc.kill()
                    except Exception:  # noqa: BLE001
                        pass
                    return
            time.sleep(0.5)

    def _on_event(self, vid: str, ev: dict) -> None:
        kind = ev.get("event")
        if kind == "loading":
            self._set(vid, message=f"Loading {ev.get('what', 'models')}...")
        elif kind == "ready":
            self._set(vid, status="running", device=ev.get("gpu") or ev.get("device"), precision=ev.get("precision"),
                      step=int(ev.get("resume_step") or 0),
                      message=f"Training on {ev.get('utterances')} clips ({ev.get('precision')}, batch {ev.get('batch_size')} x {ev.get('accum')}).")
        elif kind == "progress":
            st = self.state(vid)
            upd = {"step": int(ev.get("step", 0)), "total": int(ev.get("total", st.get("total", 0))),
                   "loss": ev.get("loss"), "sec_per_step": ev.get("sec_per_step"), "status": "running"}
            if ev.get("vram_peak_mb"):
                upd["vram_peak_mb"] = ev["vram_peak_mb"]
            with self._lock:
                st.update(upd)
                if upd["step"] % 10 == 0:
                    self._save(vid)
        elif kind == "saved":
            self._save(vid)

    def _finish(self, vid: str, rpt: dict) -> None:
        st = self.state(vid)
        meta = {"use": True, "steps": int(st.get("total", 0)), "preset": st.get("preset"), "created": time.time(),
                "commit": se.SEEDVC_COMMIT, "base": base_model_name(), "seconds": rpt.get("seconds"),
                "utterances": rpt.get("utterances"), "precision": st.get("precision"),
                "batch_size": st.get("batch_size"), "accum": st.get("accum"), "device": st.get("device")}
        d = self.mdir(vid)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "model.json.tmp"
        tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(tmp, d / "model.json")
        shutil.rmtree(self.tdir(vid) / "run", ignore_errors=True)  # resume checkpoints are large; no longer needed
        shutil.rmtree(self.tdir(vid) / "dataset", ignore_errors=True)
        self._set(vid, status="done", step=int(st.get("total", 0)), finished=time.time(), eta_s=0,
                  message="Training finished. This voice now uses its trained model (you can switch back to the base model).")
