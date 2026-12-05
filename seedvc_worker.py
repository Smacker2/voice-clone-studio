"""Seed-VC inference worker for Phantom Voices.

Runs inside its OWN virtual environment (data/engines/seed-vc-venv) so its
torch/transformers versions can never break the main app. The main app talks
to it over stdin/stdout with one JSON object per line:

  -> {"id": 1, "cmd": "convert", "source": "in.wav", "target": "ref.wav", "out": "out.wav",
      "diffusion_steps": 25, "cfg_rate": 0.7, "length_adjust": 1.0, "max_ref_s": 25}
  <- {"id": 1, "ok": true, "sr": 22050, "seconds": 1.23, "out": "out.wav"}
  -> {"id": 2, "cmd": "ping"}            <- {"id": 2, "ok": true, ...}
  -> {"id": 3, "cmd": "shutdown"}

Streaming live mode (1.4.6), modelled on Seed-VC's real-time-gui.py:
  -> {"cmd": "stream_start", "target": "ref.wav", "max_ref_s": 4, "checkpoint": null}   reference cached once
  -> {"cmd": "stream_infer", "pcm16": <base64 int16 16 kHz window>, "skip_head": 125, "skip_tail": 1,
      "return_length": 18, "ce_dit_frames": 100, "diffusion_steps": 4, "cfg_rate": 0.0, "semitones": 0}
  <- {"ok": true, "sr": 22050, "pcm16": <base64 int16, return_length * sr / 50 samples>, "infer_s": 0.23}
  -> {"cmd": "stream_stop"}

On start it prints {"event": "ready", ...} or {"event": "fatal", "error": ...}.
Everything else (library prints, warnings) goes to stderr, which the app saves
to data/engines/seed-vc-worker.log.

  python seedvc_worker.py --download-only   fetch + verify the pinned model files, then exit

Model: Seed-VC v1 "seed-uvit-whisper-small-wavenet" (zero-shot speech VC,
f0 conditioning off, Whisper-small content encoder, BigVGAN 22 kHz vocoder).
Seed-VC is GPL-3.0 (https://github.com/Plachtaa/seed-vc).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import seedvc_engine as pins  # noqa: E402  (stdlib-only module with the pinned versions)

PROTO = None  # real stdout, reserved for protocol lines


def emit(obj: dict) -> None:
    PROTO.write(json.dumps(obj) + "\n")
    PROTO.flush()


def log(msg: str) -> None:
    sys.stderr.write(time.strftime("%H:%M:%S ") + msg + "\n")
    sys.stderr.flush()


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_models(cache_dir: str, progress=None, files: list | None = None) -> dict:
    """Download (or reuse) every pinned file; verify sha256 where we know it. Returns {key: local_path}."""
    from huggingface_hub import hf_hub_download
    out = {}
    files = pins.HF_FILES if files is None else files
    total = len(files)
    for i, f in enumerate(files):
        if progress:
            progress(i, total, f)
        path = hf_hub_download(repo_id=f["repo"], filename=f["file"], revision=f["revision"], cache_dir=cache_dir)
        want = f.get("sha256")
        if want:
            marker = path + ".pv-verified"
            # hf cache files are symlinks/copies; cache the verification by size+mtime
            st = os.stat(path)
            sig = f"{want}:{st.st_size}:{int(st.st_mtime)}"
            ok = False
            try:
                ok = Path(marker).read_text() == sig
            except OSError:
                pass
            if not ok:
                got = _sha256(path)
                if got != want:
                    raise RuntimeError(f"Checksum mismatch for {f['repo']}/{f['file']}: got {got}, expected {want}")
                try:
                    Path(marker).write_text(sig)
                except OSError:
                    pass
        out[f["key"]] = path
    if progress:
        progress(total, total, None)
    return out


def _install_dac_shim() -> None:
    """Seed-VC imports dac.nn.quantize.VectorQuantize at module level, but only uses it when
    vector_quantize=True, which the speech model does not. The real descript-audio-codec package
    pulls in ~30 heavy packages (tensorboard, old protobuf, ...), so register a tiny stand-in
    unless the real one is installed."""
    import importlib.util
    import types
    if importlib.util.find_spec("dac") is not None:
        return

    class VectorQuantize:  # noqa: D401
        def __init__(self, *a, **k):
            raise RuntimeError("VectorQuantize (descript-audio-codec) is not installed; this Seed-VC config needs it")

    pkg = types.ModuleType("dac")
    pkg.__path__ = []
    nn = types.ModuleType("dac.nn")
    nn.__path__ = []
    quant = types.ModuleType("dac.nn.quantize")
    quant.VectorQuantize = VectorQuantize
    pkg.nn, nn.quantize = nn, quant
    sys.modules.update({"dac": pkg, "dac.nn": nn, "dac.nn.quantize": quant})


class SeedVC:
    def __init__(self, src_dir: str, cache_dir: str, device: str = "auto", fp16: bool = True):
        import torch
        sys.path.insert(0, src_dir)
        os.chdir(src_dir)  # Seed-VC uses a few relative paths
        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.fp16 = bool(fp16) and self.device.type == "cuda"
        self.cap = None
        if self.device.type == "cuda":
            try:
                self.cap = torch.cuda.get_device_capability(self.device)
            except Exception:  # noqa: BLE001
                self.cap = None
            # Pascal and older (compute < 7.0) have no fp16 tensor cores; fp16 there is slower than fp32
            if self.cap is not None and self.cap[0] < 7:
                self.fp16 = False
            torch.backends.cuda.matmul.allow_tf32 = True   # Ampere+ only; no effect on Turing
            torch.backends.cudnn.allow_tf32 = True
        self.voc_half = self.fp16          # vocoder in fp16 too; falls back to fp32 if it ever gives non-finite audio
        self.timing_sync = self.device.type == "cuda"
        files = fetch_models(cache_dir)
        self.base_ckpt = files["dit"]
        self.ckpt_key = None               # None = base model loaded; else (path, size, mtime) of a fine-tuned one
        self.ckpt_error = None

        import yaml
        _install_dac_shim()
        from modules.commons import build_model, load_checkpoint, recursive_munch
        from modules.audio import mel_spectrogram

        config = yaml.safe_load(open(files["dit_config"], "r", encoding="utf-8"))
        model_params = recursive_munch(config["model_params"])
        model_params.dit_type = "DiT"
        model = build_model(model_params, stage="DiT")
        _orig_load = torch.load

        def _trusted_load(*a, **k):  # pinned, checksum-verified checkpoints that predate weights_only
            k.setdefault("weights_only", False)
            return _orig_load(*a, **k)
        torch.load = _trusted_load
        try:
            model, _, _, _ = load_checkpoint(model, None, files["dit"], load_only_params=True,
                                             ignore_modules=[], is_distributed=False)
        finally:
            torch.load = _orig_load
        for key in model:
            model[key].eval()
            model[key].to(self.device)
        model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
        self.model = model
        self.sr = int(config["preprocess_params"]["sr"])
        self.hop = int(config["preprocess_params"]["spect_params"]["hop_length"])

        from modules.campplus.DTDNN import CAMPPlus
        camp = CAMPPlus(feat_dim=80, embedding_size=192)
        camp.load_state_dict(torch.load(files["campplus"], map_location="cpu", weights_only=True))
        self.campplus = camp.eval().to(self.device)

        from modules.bigvgan import bigvgan
        bigvgan_dir = str(Path(files["bigvgan"]).parent)
        voc = bigvgan.BigVGAN.from_pretrained(bigvgan_dir, use_cuda_kernel=False)
        voc.remove_weight_norm()
        self.vocoder = voc.eval().to(self.device)

        from transformers import AutoFeatureExtractor, WhisperModel
        whisper_dir = str(Path(files["whisper"]).parent)
        wdtype = torch.float16 if self.device.type == "cuda" else torch.float32
        wm = WhisperModel.from_pretrained(whisper_dir, torch_dtype=wdtype).to(self.device)
        del wm.decoder
        self.whisper = wm.eval()
        self.whisper_fe = AutoFeatureExtractor.from_pretrained(whisper_dir)

        sp = config["preprocess_params"]["spect_params"]
        self.mel_args = {
            "n_fft": sp["n_fft"], "win_size": sp["win_length"], "hop_size": sp["hop_length"],
            "num_mels": sp["n_mels"], "sampling_rate": self.sr, "fmin": sp.get("fmin", 0),
            "fmax": None if sp.get("fmax", "None") == "None" else 8000, "center": False,
        }
        self._mel = mel_spectrogram
        self._ref_cache: dict = {}

    # ---------------------------------------------------------------- fine-tuned checkpoints (1.4.0)
    def _load_weights(self, path: str, trusted_base: bool) -> None:
        torch = self.torch
        if trusted_base:  # pinned, checksum-verified checkpoint that predates weights_only
            state = torch.load(path, map_location="cpu", weights_only=False)
        else:             # our own fine-tuned files hold plain tensors only: never unpickle code from them
            state = torch.load(path, map_location="cpu", weights_only=True)
        params = state["net"]
        loaded = 0
        for key in self.model:
            if key not in params:
                continue
            cur = self.model[key].state_dict()
            sd = {k[7:] if k.startswith("module.") else k: v for k, v in params[key].items()}
            sd = {k: v for k, v in sd.items() if k in cur and v.shape == cur[k].shape}
            self.model[key].load_state_dict(sd, strict=False)
            loaded += len(sd)
        if not loaded:
            raise RuntimeError("the checkpoint has no matching weights")
        for key in self.model:
            self.model[key].eval()

    def use_checkpoint(self, path: str | None) -> str | None:
        """Switch the DiT weights to a fine-tuned checkpoint (or back to the base model when path is falsy).
        Cached: switching only happens when the voice's model changes. On failure the base model is restored
        and the error is returned (conversion goes on with the base model)."""
        key = None
        err = None
        if path:
            try:
                st = os.stat(path)
                key = (os.path.abspath(path), st.st_size, int(st.st_mtime))
            except OSError:
                err = "the trained model file is missing"
        if key == self.ckpt_key:
            return err
        t0 = time.time()
        try:
            if key is None:
                self._load_weights(self.base_ckpt, trusted_base=True)
            else:
                self._load_weights(path, trusted_base=False)
        except Exception as e:  # noqa: BLE001
            log(traceback.format_exc())
            err = f"{type(e).__name__}: {e}"
            key = None
            self._load_weights(self.base_ckpt, trusted_base=True)
        self.ckpt_key = key
        self._ref_cache.clear()  # the prompt depends on the length-regulator weights
        log(f"weights: {'base' if key is None else key[0]} in {time.time() - t0:.1f} s" + (f" (error: {err})" if err else ""))
        return err

    def _sync(self):
        if self.timing_sync:
            self.torch.cuda.synchronize(self.device)

    def vocode(self, mel):
        torch = self.torch
        if self.voc_half:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                w = self.vocoder(mel.float())
            w = w.float()
            if bool(torch.isfinite(w).all()):
                return w
            log("vocoder: fp16 output was not finite; using fp32 from now on")
            self.voc_half = False
        return self.vocoder(mel.float()).float()

    def warmup(self) -> float:
        """One tiny conversion right after loading so the first real phrase does not pay for CUDA kernel setup."""
        import numpy as np
        import soundfile as sf
        import tempfile
        t0 = time.time()
        d = tempfile.mkdtemp(prefix="pv-warm-")
        try:
            t = np.arange(int(self.sr * 2.0)) / self.sr
            y = (0.2 * np.sin(2 * np.pi * 140 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)
            a, b, o = os.path.join(d, "a.wav"), os.path.join(d, "b.wav"), os.path.join(d, "o.wav")
            sf.write(a, y[: self.sr], self.sr)
            sf.write(b, y, self.sr)
            self.convert(a, b, o, diffusion_steps=2, max_ref_s=2.0)
        finally:
            self._ref_cache.clear()
            import shutil
            shutil.rmtree(d, ignore_errors=True)
        return round(time.time() - t0, 2)

    # ---------------------------------------------------------------- helpers
    def to_mel(self, x):
        return self._mel(x, **self.mel_args)

    def semantic(self, waves_16k):
        torch = self.torch
        inputs = self.whisper_fe([waves_16k.squeeze(0).cpu().numpy()], return_tensors="pt",
                                 return_attention_mask=True, sampling_rate=16000)
        feats = self.whisper._mask_input_features(inputs.input_features, attention_mask=inputs.attention_mask).to(self.device)
        with torch.no_grad():
            out = self.whisper.encoder(feats.to(self.whisper.encoder.dtype), head_mask=None,
                                       output_attentions=False, output_hidden_states=False, return_dict=True)
        s = out.last_hidden_state.to(torch.float32)
        return s[:, :waves_16k.size(-1) // 320 + 1]

    def semantic_long(self, w16):
        torch = self.torch
        if w16.size(-1) <= 16000 * 30:
            return self.semantic(w16)
        overlap = 5
        parts, buf, pos = [], None, 0
        while pos < w16.size(-1):
            if buf is None:
                chunk = w16[:, pos:pos + 16000 * 30]
            else:
                chunk = torch.cat([buf, w16[:, pos:pos + 16000 * (30 - overlap)]], dim=-1)
            s = self.semantic(chunk)
            parts.append(s if pos == 0 else s[:, 50 * overlap:])
            buf = chunk[:, -16000 * overlap:]
            pos += 30 * 16000 if pos == 0 else chunk.size(-1) - 16000 * overlap
        return torch.cat(parts, dim=1)

    def load_wav(self, path: str, sr: int):
        import librosa
        y, _ = librosa.load(path, sr=sr, mono=True)
        return y

    def load_source(self, path: str):
        """Source phrase -> (audio at the model rate on the device, 16 kHz audio on the device or None).

        Live phrases arrive at 16 kHz: they are resampled once on the device for the mel, and the original
        16 kHz audio feeds Whisper directly (before 1.4.0 it went 16 -> 22.05 -> 16 kHz on the CPU)."""
        import soundfile as sf
        import torchaudio
        torch = self.torch
        y, sr = sf.read(path, dtype="float32", always_2d=True)
        x = torch.from_numpy(y.mean(axis=1).copy()).unsqueeze(0).to(self.device)
        if sr == self.sr:
            return x, None
        x16 = x if sr == 16000 else None
        return torchaudio.functional.resample(x, sr, self.sr), x16

    def reference(self, target: str, max_ref_s: float):
        """Prompt condition, mel and speaker style for a reference clip; cached per file version."""
        torch = self.torch
        st = os.stat(target)
        key = (os.path.abspath(target), st.st_size, int(st.st_mtime), round(float(max_ref_s), 1))
        hit = self._ref_cache.get(key)
        if hit is not None:
            return hit
        import torchaudio
        ref = self.load_wav(target, self.sr)[: int(self.sr * max_ref_s)]
        ref = torch.tensor(ref).unsqueeze(0).float().to(self.device)
        ref16 = torchaudio.functional.resample(ref, self.sr, 16000)
        s_ori = self.semantic(ref16)
        mel2 = self.to_mel(ref.float())
        len2 = torch.LongTensor([mel2.size(2)]).to(self.device)
        feat2 = torchaudio.compliance.kaldi.fbank(ref16, num_mel_bins=80, dither=0, sample_frequency=16000)
        feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
        style2 = self.campplus(feat2.unsqueeze(0))
        prompt, *_ = self.model.length_regulator(s_ori, ylens=len2, n_quantizers=3, f0=None)
        val = (prompt, mel2, style2)
        if len(self._ref_cache) > 8:
            self._ref_cache.clear()
        self._ref_cache[key] = val
        return val

    def shift_source(self, src_t, semitones: float, method: str):
        """Pitch-shift the source speech before conversion. Returns (audio, length_factor).

        The speech model has no pitch conditioning (its own semi-tone-shift only exists for the singing
        model), so the shift is applied to the input. Output length is restored through length_factor:
        "resample" plays the audio faster/slower (pitch and formants move together, no phase-vocoder
        artifacts) and Seed-VC's length regulator stretches the content features back to the original
        duration (length_factor = ratio). "librosa" uses a phase-vocoder shift and keeps the duration."""
        if not semitones or abs(semitones) < 0.05 or method == "none":
            return src_t, 1.0
        torch = self.torch
        import torchaudio
        if method == "librosa":
            import librosa
            y = librosa.effects.pitch_shift(src_t.squeeze(0).cpu().numpy(), sr=self.sr, n_steps=float(semitones))
            return torch.tensor(y).unsqueeze(0).float().to(self.device), 1.0
        ratio = 2.0 ** (float(semitones) / 12.0)
        new_freq = max(1000, int(round(10000 / ratio)))
        eff = 10000.0 / new_freq
        out = torchaudio.functional.resample(src_t, orig_freq=10000, new_freq=new_freq)
        return out, eff

    def convert(self, source: str, target: str, out: str, diffusion_steps: int = 25, cfg_rate: float = 0.7,
                length_adjust: float = 1.0, max_ref_s: float = 25.0, semitones: float = 0.0,
                shift_method: str = "resample", checkpoint: str | None = None) -> dict:
        import numpy as np
        import soundfile as sf
        import torchaudio
        torch = self.torch
        t0 = time.time()
        tm = {"weights": 0.0, "reference": 0.0, "features": 0.0, "diffusion": 0.0, "vocoder": 0.0}
        ck_err = self.use_checkpoint(checkpoint) if checkpoint is not None or self.ckpt_key is not None else None
        tm["weights"] = time.time() - t0
        with torch.inference_mode():
            t1 = time.time()
            prompt, mel2, style2 = self.reference(target, max_ref_s)
            self._sync()
            tm["reference"] = time.time() - t1   # ~0 when cached (same voice and file as the last phrase)
            t1 = time.time()
            src_t, src16 = self.load_source(source)
            semitones = max(-12.0, min(12.0, float(semitones or 0.0)))
            src_t2, len_factor = self.shift_source(src_t, semitones, shift_method)
            if src_t2 is not src_t:
                src16 = None  # shifted audio: Whisper must hear the shifted version
            src_t = src_t2
            length_adjust = length_adjust * len_factor
            if src16 is None:
                src16 = torchaudio.functional.resample(src_t, self.sr, 16000)
            s_alt = self.semantic_long(src16)
            mel = self.to_mel(src_t.float())
            tlen = torch.LongTensor([int(mel.size(2) * length_adjust)]).to(self.device)
            cond, *_ = self.model.length_regulator(s_alt, ylens=tlen, n_quantizers=3, f0=None)
            self._sync()
            tm["features"] = time.time() - t1

            max_ctx = self.sr // self.hop * 30
            max_src = max(64, max_ctx - mel2.size(2))
            overlap_frames = 16
            overlap_wave = overlap_frames * self.hop
            chunks, prev, done = [], None, 0
            while done < cond.size(1):
                piece = cond[:, done:done + max_src]
                last = done + max_src >= cond.size(1)
                cat = torch.cat([prompt, piece], dim=1)
                t1 = time.time()
                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.fp16):
                    vc = self.model.cfm.inference(cat, torch.LongTensor([cat.size(1)]).to(self.device),
                                                  mel2, style2, None, int(diffusion_steps),
                                                  inference_cfg_rate=float(cfg_rate))
                    vc = vc[:, :, mel2.size(-1):]
                self._sync()
                t2 = time.time()
                tm["diffusion"] += t2 - t1
                wave = self.vocode(vc).squeeze()[None, :]
                w = wave[0].float().cpu().numpy()
                tm["vocoder"] += time.time() - t2
                if prev is None:
                    if last:
                        chunks.append(w)
                        break
                    chunks.append(w[:-overlap_wave])
                else:
                    head = w if last else w[:-overlap_wave]
                    head = head.copy()
                    n = min(overlap_wave, len(head))
                    fade_out = np.cos(np.linspace(0, np.pi / 2, overlap_wave)) ** 2
                    fade_in = np.cos(np.linspace(np.pi / 2, 0, overlap_wave)) ** 2
                    head[:n] = head[:n] * fade_in[:n] + (prev * fade_out)[:n]
                    chunks.append(head)
                    if last:
                        break
                prev = w[-overlap_wave:]
                done += vc.size(2) - overlap_frames
        y = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)
        peak = float(np.max(np.abs(y))) if len(y) else 0.0
        if peak > 0.99:
            y = y * (0.99 / peak)
        sf.write(out, y, self.sr, subtype="PCM_16")
        res = {"sr": self.sr, "seconds": round(time.time() - t0, 3), "out": out, "samples": int(len(y)),
               "semitones": round(semitones, 2), "timings": {k: round(v, 3) for k, v in tm.items()},
               "trained": self.ckpt_key is not None, "fp16": self.fp16, "vocoder_fp16": self.voc_half}
        if ck_err:
            res["checkpoint_error"] = ck_err
        if self.device.type == "cuda":
            try:  # a nearly full card makes Windows spill GPU memory into system RAM, which is many times slower
                free, total = torch.cuda.mem_get_info(self.device)
                res["vram_free_mb"] = int(free / 2**20)
                res["vram_total_mb"] = int(total / 2**20)
                res["vram_worker_mb"] = int(torch.cuda.memory_reserved(self.device) / 2**20)
            except Exception:  # noqa: BLE001
                pass
        return res


    # ---------------------------------------------------------------- streaming (1.4.6)
    VOC_PAD_FRAMES = 24   # ~0.28 s of mel context in front of the returned audio (BigVGAN receptive field)
    # Modelled on Seed-VC's real-time-gui.py (custom_infer): the app sends a rolling 16 kHz window
    # (left context + crossfade + SOLA search + block + right context, in 20 ms units) for every block;
    # the reference prompt / mel / style are computed once per session and reused for every block.
    def stream_start(self, target: str, max_ref_s: float = 3.0, checkpoint: str | None = None) -> dict:
        t0 = time.time()
        ck_err = self.use_checkpoint(checkpoint) if checkpoint is not None or self.ckpt_key is not None else None
        with self.torch.inference_mode():
            prompt, mel2, style2 = self.reference(target, max_ref_s)
        self._stream = {"prompt": prompt, "mel2": mel2, "style2": style2, "target": target,
                        "max_ref_s": float(max_ref_s)}
        self._sync()
        res = {"sr": self.sr, "hop": self.hop, "prompt_frames": int(mel2.size(-1)),
               "seconds": round(time.time() - t0, 3), "trained": self.ckpt_key is not None, "fp16": self.fp16}
        if ck_err:
            res["checkpoint_error"] = ck_err
        return res

    def stream_infer(self, w16, skip_head: int, skip_tail: int, return_length: int, ce_dit_frames: int = 100,
                     diffusion_steps: int = 6, cfg_rate: float = 0.7, semitones: float = 0.0) -> tuple:
        """One block. w16: float32 numpy window at 16 kHz, length 320 * (skip_head + return_length + skip_tail).
        Returns (float32 numpy audio at self.sr, return_length * sr // 50 samples long; timings dict)."""
        import numpy as np
        import torchaudio
        torch = self.torch
        st = getattr(self, "_stream", None)
        if not st:
            raise RuntimeError("stream_start was not called")
        skip_tail = max(1, int(skip_tail))
        tm = {}
        t0 = time.time()
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(w16, dtype=np.float32)).to(self.device).unsqueeze(0)
            eff = 1.0
            semitones = max(-12.0, min(12.0, float(semitones or 0.0)))
            if abs(semitones) >= 0.05:
                ratio = 2.0 ** (semitones / 12.0)
                new_freq = max(1000, int(round(10000 / ratio)))
                eff = 10000.0 / new_freq          # time in the shifted audio = original time / eff
                x = torchaudio.functional.resample(x, orig_freq=10000, new_freq=new_freq)
            s_alt = self.semantic(x)
            drop = int(round(ce_dit_frames / eff))
            s_alt = s_alt[:, drop:]
            tlen = int((skip_head + return_length + skip_tail - ce_dit_frames) / 50 * self.sr // self.hop)
            cond, *_ = self.model.length_regulator(s_alt, ylens=torch.LongTensor([tlen]).to(self.device),
                                                   n_quantizers=3, f0=None)
            self._sync()
            t1 = time.time()
            tm["features"] = t1 - t0
            prompt, mel2, style2 = st["prompt"], st["mel2"], st["style2"]
            cat = torch.cat([prompt, cond], dim=1)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.fp16):
                vc = self.model.cfm.inference(cat, torch.LongTensor([cat.size(1)]).to(self.device), mel2, style2,
                                              None, int(diffusion_steps), inference_cfg_rate=float(cfg_rate))
                vc = vc[:, :, mel2.size(-1):]
            self._sync()
            t2 = time.time()
            tm["diffusion"] = t2 - t1
            out_len = int(return_length) * self.sr // 50
            tail = skip_tail * self.sr // 50
            # only the end of the mel is heard: vocode what is returned plus a little left context for BigVGAN
            # (the DiT's 0.5 s context is never output), which saves ~40 % of the vocoder time per block
            keep = -(-(out_len + tail) // self.hop) + self.VOC_PAD_FRAMES
            if vc.size(-1) > keep:
                vc = vc[:, :, -keep:]
            wave = self.vocode(vc).squeeze()
            if wave.size(0) < out_len + tail:
                wave = torch.nn.functional.pad(wave, (out_len + tail - wave.size(0), 0))
            out = wave[-out_len - tail: -tail].float().cpu().numpy()
            tm["vocoder"] = time.time() - t2
        return out.astype(np.float32), {k: round(v, 4) for k, v in tm.items()}

    def stream_stop(self) -> None:
        self._stream = None


def handle_stream(eng, cmd: str, req: dict) -> dict:
    """Streaming protocol (1.4.6). Audio travels as base64 little-endian int16 ("pcm16")."""
    import base64
    import numpy as np
    if cmd == "stream_start":
        return eng.stream_start(req["target"], float(req.get("max_ref_s", 3.0)), req.get("checkpoint") or None)
    if cmd == "stream_stop":
        eng.stream_stop()
        return {}
    w = np.frombuffer(base64.b64decode(req["pcm16"]), dtype="<i2").astype(np.float32) / 32768.0
    t0 = time.time()
    out, tm = eng.stream_infer(w, int(req["skip_head"]), int(req["skip_tail"]), int(req["return_length"]),
                               int(req.get("ce_dit_frames", 100)), int(req.get("diffusion_steps", 6)),
                               float(req.get("cfg_rate", 0.7)), float(req.get("semitones", 0.0)))
    pcm = (np.clip(out, -1.0, 1.0) * 32767).astype("<i2")
    return {"sr": eng.sr, "pcm16": base64.b64encode(pcm.tobytes()).decode("ascii"),
            "infer_s": round(time.time() - t0, 4), "timings": tm}


def main(argv=None) -> int:
    global PROTO
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="Seed-VC source folder (pinned commit)")
    p.add_argument("--hf-cache", required=True, help="Hugging Face cache folder for the checkpoints")
    p.add_argument("--device", default="auto")
    p.add_argument("--no-fp16", action="store_true")
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--download-only", action="store_true")
    args = p.parse_args(argv)

    PROTO = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)  # anything a library prints goes to the log, never into the protocol stream
    sys.stdout = sys.stderr
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    if args.download_only:
        try:
            def prog(i, n, f):
                emit({"event": "progress", "done": i, "total": n,
                      "file": (f or {}).get("file"), "repo": (f or {}).get("repo"),
                      "size_mb": round(((f or {}).get("size") or 0) / 1e6)})
            fetch_models(args.hf_cache, prog)
            emit({"event": "downloaded"})
            return 0
        except Exception as e:  # noqa: BLE001
            log(traceback.format_exc())
            emit({"event": "fatal", "error": f"{type(e).__name__}: {e}"})
            return 2

    t0 = time.time()
    try:
        eng = SeedVC(args.src, args.hf_cache, args.device, fp16=not args.no_fp16)
        import torch
        info = {"event": "ready", "device": str(eng.device), "fp16": eng.fp16, "load_s": round(time.time() - t0, 1),
                "torch": torch.__version__, "cuda": bool(torch.cuda.is_available())}
        if eng.device.type == "cuda":
            info["gpu"] = torch.cuda.get_device_name(eng.device)
            info["compute_cap"] = list(eng.cap) if eng.cap else None
            info["vram_mb"] = int(torch.cuda.get_device_properties(eng.device).total_memory / 2**20)
            if not args.no_warmup:
                try:
                    info["warmup_s"] = eng.warmup()
                    info["vram_used_mb"] = int(torch.cuda.max_memory_allocated(eng.device) / 2**20)
                except Exception as e:  # noqa: BLE001  (warm-up is only an optimisation)
                    log("warm-up failed: " + traceback.format_exc())
                    info["warmup_error"] = f"{type(e).__name__}: {e}"
        emit(info)
    except Exception as e:  # noqa: BLE001
        log(traceback.format_exc())
        emit({"event": "fatal", "error": f"{type(e).__name__}: {e}"})
        return 2

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            continue
        rid = req.get("id")
        cmd = req.get("cmd")
        if cmd == "shutdown":
            emit({"id": rid, "ok": True})
            break
        if cmd == "ping":
            emit({"id": rid, "ok": True, "device": str(eng.device)})
            continue
        if cmd in ("stream_start", "stream_infer", "stream_stop"):
            try:
                emit({"id": rid, "ok": True, **handle_stream(eng, cmd, req)})
            except Exception as e:  # noqa: BLE001
                log(traceback.format_exc())
                oom = "out of memory" in str(e).lower()
                emit({"id": rid, "ok": False, "error": f"{type(e).__name__}: {e}", "oom": oom})
                if oom:
                    try:
                        import torch
                        torch.cuda.empty_cache()
                    except Exception:  # noqa: BLE001
                        pass
            continue
        if cmd != "convert":
            emit({"id": rid, "ok": False, "error": f"unknown command {cmd!r}"})
            continue
        try:
            res = eng.convert(req["source"], req["target"], req["out"],
                              diffusion_steps=int(req.get("diffusion_steps", 25)),
                              cfg_rate=float(req.get("cfg_rate", 0.7)),
                              length_adjust=float(req.get("length_adjust", 1.0)),
                              max_ref_s=float(req.get("max_ref_s", 25)),
                              semitones=float(req.get("semitones", 0.0)),
                              shift_method=str(req.get("shift_method", "resample")),
                              checkpoint=req.get("checkpoint") or None)
            emit({"id": rid, "ok": True, **res})
        except Exception as e:  # noqa: BLE001
            log(traceback.format_exc())
            oom = "out of memory" in str(e).lower()
            emit({"id": rid, "ok": False, "error": f"{type(e).__name__}: {e}", "oom": oom})
            if oom:
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
