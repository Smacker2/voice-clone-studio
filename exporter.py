""""Export voice" (Phantom Voices 1.4.0): a zip with a clean reference for Chatterbox (and other zero-shot
voice-cloning tools), the prepared reference, a README and voice.json, and optionally the voice's
fine-tuned Seed-VC model.

  <Name>/ref.wav                      best clean take, 10-20 s, mono, 24 kHz (Chatterbox's own rate), 16-bit,
                                      peak-normalised to -1 dBFS, cleanest speech first (Chatterbox uses the
                                      first 10 s for the voice and the first 6 s for the speaking style)
  <Name>/reference_prepared.wav       the reference Phantom Voices itself uses (22.05 kHz)
  <Name>/README.md                    how to use it with Chatterbox TTS / VC, tips
  <Name>/voice.json                   name, source, quality notes, export details
  <Name>/seedvc/model.pth + model.json + config yml + README.md   (only when asked and the voice is trained)
"""
from __future__ import annotations

import glob
import json
import re
import time
import zipfile
from pathlib import Path

import numpy as np

import refprep

EXPORT_SR = 24000
EXPORT_MAX_S = 20.0
EXPORT_MIN_S = 10.0
PEAK = 10 ** (-1.0 / 20)   # -1 dBFS
SEEDVC_CONFIG = "config_dit_mel_seed_uvit_whisper_small_wavenet.yml"


def safe_name(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9 _.-]+", "", name or "").strip().replace(" ", "_")
    s = re.sub(r"_+", "_", s).strip("._")
    return (s or "voice")[:40]


def _resample(y: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target:
        return y.astype(np.float32)
    try:
        from scipy.signal import resample_poly
        g = int(np.gcd(int(sr), int(target)))
        return resample_poly(y, target // g, sr // g).astype(np.float32)
    except Exception:  # noqa: BLE001
        n = int(round(len(y) * target / sr))
        return np.interp(np.linspace(0, len(y) - 1, n), np.arange(len(y)), y).astype(np.float32)


def chatterbox_reference(prepared: np.ndarray, sr: int) -> tuple[np.ndarray, dict]:
    """Best 10-20 s of the prepared reference, starting on speech, at 24 kHz, peak -1 dBFS, never clipped."""
    y = np.asarray(prepared, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    mask, hop = refprep.speech_mask(y, sr)
    if len(y) / sr > EXPORT_MAX_S and len(mask):
        y = refprep.best_window(y, mask, hop, sr, EXPORT_MAX_S)
        mask, hop = refprep.speech_mask(y, sr)
    # start on the first speech (with a little lead-in) so Chatterbox's first 6-10 s are voice, not silence
    if len(mask) and mask.any():
        first = int(np.flatnonzero(mask)[0])
        last = int(np.flatnonzero(mask)[-1]) + 1
        a = max(0, (first - int(0.08 / refprep.FRAME_S)) * hop)
        b = min(len(y), (last + int(0.15 / refprep.FRAME_S)) * hop)
        y = y[a:b]
    y = y - float(np.mean(y)) if len(y) else y
    y = _resample(y, sr, EXPORT_SR)
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 0:
        y = y * (PEAK / peak)
    y = np.clip(y, -PEAK, PEAK).astype(np.float32)
    fade = min(len(y) // 4, int(0.01 * EXPORT_SR))
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        y[:fade] *= ramp
        y[-fade:] *= ramp[::-1]
    secs = len(y) / EXPORT_SR
    notes = []
    if secs < EXPORT_MIN_S:
        notes.append(f"Only {secs:.1f} s of clean speech was available; Chatterbox works best with 10 s or more.")
    return y, {"seconds": round(secs, 2), "sample_rate": EXPORT_SR, "peak_dbfs": -1.0 if peak > 0 else None,
               "notes": notes}


README = """# {name} - voice export from Phantom Voices

Files:

- `ref.wav` - clean reference for voice cloning: {ref_s:.1f} s, mono, 24 kHz, 16-bit, peak -1 dBFS, cleanest speech first.
- `reference_prepared.wav` - the reference Phantom Voices itself uses (22.05 kHz).
- `voice.json` - voice name, where the sample came from, and quality notes.
{seedvc_line}
## Use with Chatterbox TTS (text to speech)

```
pip install chatterbox-tts
```

```python
import torchaudio as ta
from chatterbox.tts import ChatterboxTTS

model = ChatterboxTTS.from_pretrained(device="cuda")   # or "cpu"
wav = model.generate(
    "Your text here.",
    audio_prompt_path="ref.wav",   # this voice
    exaggeration=0.5,              # 0.5 = neutral; 0.7+ = more dramatic (also speeds speech up)
    cfg_weight=0.5,                # lower (~0.3) = slower, more deliberate pacing
)
ta.save("out.wav", wav, model.sr)
```

## Use with Chatterbox VC (voice conversion: your recording -> this voice)

```python
import torchaudio as ta
from chatterbox.vc import ChatterboxVC

model = ChatterboxVC.from_pretrained("cuda")
wav = model.generate(audio="my_recording.wav", target_voice_path="ref.wav")
ta.save("converted.wav", wav, model.sr)
```

## Tips

- Use 10 s or more of clean speech of ONE person, with no music or echo. Chatterbox uses the first 10 s of
  the reference for the voice (and the first 6 s for the speaking style), so `ref.wav` starts on clean speech.
- Defaults `exaggeration=0.5`, `cfg_weight=0.5` suit most text. For dramatic delivery try `exaggeration=0.7`
  with `cfg_weight=0.3`. If the reference speaks fast, lower `cfg_weight` to about 0.3.
- If you generate another language than the reference speaks, set `cfg_weight=0` to avoid carrying the accent over.
- Audio made by Chatterbox carries Resemble AI's inaudible Perth watermark.
- Only clone voices you have permission to use.
"""

SEEDVC_README = """# Trained Seed-VC model for {name}

This folder is a Seed-VC fine-tune made by Phantom Voices ("Train this voice"). It ONLY works with Seed-VC
(https://github.com/Plachtaa/seed-vc, GPL-3.0, the speech model "seed-uvit-whisper-small-wavenet", commit
{commit}). It does not work with Chatterbox or other tools.

- `model.pth` - fine-tuned weights ({steps} steps on {seconds} s of speech). Plain tensors in Seed-VC's
  checkpoint format ({{"net": {{"cfm": ..., "length_regulator": ...}}}}).
- `model.json` - training details.
- `{config}` - the matching Seed-VC model config{config_note}.

With the Seed-VC repository:

```
python inference.py --source my_recording.wav --target ../reference_prepared.wav --output out \\
    --checkpoint model.pth --config {config} --diffusion-steps 25 --f0-condition False
```

In Phantom Voices you don't need this folder: the trained model stays with the voice.
"""


def build_export(meta: dict, voice_dir: Path, out_zip: Path, app_version: str, model_dir: Path | None = None,
                 include_model: bool = False, hf_cache: Path | None = None, commit: str = "") -> dict:
    """Write the export zip. Returns {"path", "name", "files": [...], "bytes", "ref": {...}, "included_model": bool}."""
    import soundfile as sf
    voice_dir = Path(voice_dir)
    ref = voice_dir / "ref.wav"
    prep = refprep.prepared_ref(ref)
    y, sr = sf.read(str(prep), dtype="float32", always_2d=True)
    cb, cbinfo = chatterbox_reference(y.mean(axis=1), sr)
    quality = None
    try:
        quality = refprep.quality_info(ref)
    except Exception:  # noqa: BLE001
        quality = None
    name = meta.get("name") or meta.get("id") or "voice"
    top = safe_name(name)
    model_info = None
    model_files = []
    if include_model and model_dir is not None:
        mp = Path(model_dir) / "model.pth"
        mj = Path(model_dir) / "model.json"
        if mp.is_file() and mj.is_file():
            try:
                model_info = json.loads(mj.read_text(encoding="utf-8"))
            except ValueError:
                model_info = {}
            model_files = [(mp, "seedvc/model.pth"), (mj, "seedvc/model.json")]
            cfg = None
            if hf_cache:
                hits = sorted(glob.glob(str(Path(hf_cache) / "**" / SEEDVC_CONFIG), recursive=True))
                cfg = Path(hits[0]) if hits else None
            if cfg and cfg.is_file():
                model_files.append((cfg, f"seedvc/{SEEDVC_CONFIG}"))
    voice_json = {
        "name": name, "id": meta.get("id"), "created": meta.get("created"), "source": meta.get("source"),
        "source_detail": meta.get("source_detail"), "sample_seconds": meta.get("duration"),
        "quality": {k: (quality or {}).get(k) for k in ("grade", "mode", "takes", "prepared_s", "snr_db", "clip_pct",
                                                        "tonal_db", "gated", "f0_hz", "warnings", "note")} if quality else None,
        "export": {"app": "Phantom Voices", "version": app_version, "exported": time.strftime("%Y-%m-%dT%H:%M:%S"),
                   "ref_wav": cbinfo, "includes_seedvc_model": bool(model_files)},
        "seedvc_model": {k: model_info.get(k) for k in ("steps", "seconds", "utterances", "commit", "base", "precision", "created")}
                        if model_info is not None else None,
    }
    readme = README.format(name=name, ref_s=cbinfo["seconds"], seedvc_line=(
        "- `seedvc/` - this voice's fine-tuned Seed-VC model (works in Seed-VC only, see `seedvc/README.md`).\n"
        if model_files else ""))
    import io
    wav_buf = io.BytesIO()
    sf.write(wav_buf, cb, EXPORT_SR, format="WAV", subtype="PCM_16")
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_zip.with_name(out_zip.name + ".part")
    files = []
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        def add_bytes(rel, data):
            z.writestr(f"{top}/{rel}", data)
            files.append(f"{top}/{rel}")
        add_bytes("ref.wav", wav_buf.getvalue())
        z.write(str(prep), f"{top}/reference_prepared.wav")
        files.append(f"{top}/reference_prepared.wav")
        add_bytes("README.md", readme)
        add_bytes("voice.json", json.dumps(voice_json, indent=2))
        if model_files:
            cfg_note = "" if any(r.endswith(".yml") for _, r in model_files) else " (not found in the download cache; use the one from the Seed-VC repo's configs/presets/)"
            add_bytes("seedvc/README.md", SEEDVC_README.format(
                name=name, commit=(model_info or {}).get("commit") or commit, steps=(model_info or {}).get("steps"),
                seconds=(model_info or {}).get("seconds"), config=SEEDVC_CONFIG, config_note=cfg_note))
            for src, rel in model_files:
                comp = zipfile.ZIP_STORED if rel.endswith(".pth") else zipfile.ZIP_DEFLATED
                z.write(str(src), f"{top}/{rel}", compress_type=comp)
                files.append(f"{top}/{rel}")
    tmp.replace(out_zip)
    return {"path": str(out_zip), "name": out_zip.name, "files": files, "bytes": out_zip.stat().st_size,
            "ref": cbinfo, "included_model": bool(model_files)}
