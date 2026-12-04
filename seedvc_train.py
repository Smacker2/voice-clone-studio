"""Fine-tune Seed-VC on one voice ("Train this voice", Phantom Voices 1.4.0).

Runs inside the Seed-VC virtual environment (data/engines/seed-vc-venv), like seedvc_worker.py, and uses
the downloaded Seed-VC source (pinned commit). The training step mirrors Seed-VC's own train.py
(Plachtaa/seed-vc, GPL-3.0): the source speech is perturbed with the OpenVoice tone-colour converter
towards a random speaker, Whisper-small content features of the perturbed speech condition the DiT,
and the flow-matching loss reconstructs the original mel. Differences from upstream train.py:

  * mixed precision (fp16 + GradScaler on Turing, bf16 on Ampere and newer, fp32 on CPU/old cards)
  * gradient accumulation, so small batches fit 8 GB cards
  * the perturbation / feature extraction runs without autograd (less memory, same gradients)
  * checkpoints for resume are written atomically every --save-every steps (only the newest is kept)
  * a stop file for clean cancel, JSON progress lines on stdout, exit code 3 on out-of-memory
  * the final model holds only plain tensors (loaded with weights_only=True by the worker)

Protocol (one JSON object per line on stdout; everything else goes to stderr / train.log):
  {"event": "loading", "what": ...}
  {"event": "ready", "device": ..., "precision": ..., "utterances": n, "resume_step": k}
  {"event": "progress", "step": k, "total": n, "loss": x, "sec_per_step": s}
  {"event": "saved", "step": k}
  {"event": "done", "out": path, "steps": n}               exit 0
  {"event": "cancelled", "step": k}                         exit 4
  {"event": "oom", "step": k, "error": ...}                 exit 3
  {"event": "fatal", "error": ...}                          exit 2
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import seedvc_engine as pins  # noqa: E402  (stdlib-only module with the pinned versions)

PROTO = None
TRAIN_VERSION = 1
LR = 1e-5  # upstream fine-tuning learning rate


def emit(obj: dict) -> None:
    PROTO.write(json.dumps(obj) + "\n")
    PROTO.flush()


def log(msg: str) -> None:
    sys.stderr.write(time.strftime("%H:%M:%S ") + msg + "\n")
    sys.stderr.flush()


def is_oom(e: BaseException) -> bool:
    name = type(e).__name__
    return name == "OutOfMemoryError" or "out of memory" in str(e).lower() or "CUDNN_STATUS_ALLOC_FAILED" in str(e)


def fetch_train_files(cache_dir: str) -> dict:
    """The extra files training needs (OpenVoice converter + speaker database), pinned and checksum-verified."""
    import seedvc_worker
    return seedvc_worker.fetch_models(cache_dir, files=pins.TRAIN_HF_FILES)


def atomic_save(torch, obj, path: str) -> None:
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def latest_checkpoint(run_dir: str) -> str | None:
    c = glob.glob(os.path.join(run_dir, "ckpt_step_*.pth"))
    if not c:
        return None
    return max(c, key=lambda p: int(os.path.basename(p).split("_")[-1].split(".")[0]))


class Trainer:
    def __init__(self, a):
        import torch
        self.torch = torch
        self.a = a
        src = a.src
        sys.path.insert(0, src)
        os.chdir(src)
        dev = a.device
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        if dev.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("PyTorch can't use the NVIDIA GPU (CUDA is not available in the Seed-VC environment).")
        if dev == "cpu" and not a.allow_cpu:
            raise RuntimeError("Training needs an NVIDIA GPU.")
        self.device = torch.device(dev)
        prec = a.precision
        if self.device.type != "cuda":
            prec = "fp32"
        elif prec == "auto":
            cap = torch.cuda.get_device_capability(self.device)
            prec = "bf16" if cap[0] >= 8 and torch.cuda.is_bf16_supported() else ("fp16" if cap[0] >= 7 else "fp32")
        if prec == "bf16" and not torch.cuda.is_bf16_supported():
            prec = "fp16"
        self.precision = prec
        self.amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(prec)
        self.scaler = torch.amp.GradScaler("cuda", enabled=(prec == "fp16"))

        emit({"event": "loading", "what": "model files"})
        import seedvc_worker
        files = seedvc_worker.fetch_models(a.hf_cache)
        tfiles = fetch_train_files(a.hf_cache)
        import yaml
        seedvc_worker._install_dac_shim()
        from modules.commons import build_model, recursive_munch
        from optimizers import build_optimizer
        from data.ft_dataset import build_ft_dataloader

        config = yaml.safe_load(open(files["dit_config"], "r", encoding="utf-8"))
        self.sr = int(config["preprocess_params"]["sr"])
        spect = config["preprocess_params"]["spect_params"]
        emit({"event": "loading", "what": "Seed-VC model"})
        mp = recursive_munch(config["model_params"])
        mp.dit_type = "DiT"
        self.model = build_model(mp, stage="DiT")
        self._load_net(files["dit"], trusted=True)
        for k in self.model:
            self.model[k].to(self.device)
        self.model.cfm.estimator.setup_caches(max_batch_size=a.batch_size, max_seq_length=8192)
        self.optimizer = build_optimizer({k: self.model[k] for k in self.model}, lr=LR)

        emit({"event": "loading", "what": "speaker and content encoders"})
        from modules.campplus.DTDNN import CAMPPlus
        camp = CAMPPlus(feat_dim=80, embedding_size=192)
        camp.load_state_dict(torch.load(files["campplus"], map_location="cpu", weights_only=True))
        self.campplus = camp.eval().to(self.device)
        from transformers import AutoFeatureExtractor, WhisperModel
        wdir = str(Path(files["whisper"]).parent)
        wdtype = torch.float16 if self.device.type == "cuda" and prec != "fp32" else torch.float32
        wm = WhisperModel.from_pretrained(wdir, torch_dtype=wdtype).to(self.device)
        del wm.decoder
        self.whisper = wm.eval()
        self.whisper_fe = AutoFeatureExtractor.from_pretrained(wdir)
        from modules.openvoice.api import ToneColorConverter
        self.tcc = ToneColorConverter(tfiles["openvoice_config"], device=str(self.device))
        self.tcc.load_ckpt(tfiles["openvoice_ckpt"])
        self.tcc.model.eval()
        self.se_db = torch.load(tfiles["se_db"], map_location="cpu", weights_only=True)

        self.loader = build_ft_dataloader(a.dataset, spect, self.sr, batch_size=a.batch_size, num_workers=0)
        self.n_utts = len(self.loader.dataset)
        self.iters = 0
        self.resumed_from = None
        ck = latest_checkpoint(a.run_dir)
        if ck:
            self._resume(ck)

    # ------------------------------------------------------------------ weights
    def _load_net(self, path: str, trusted: bool) -> None:
        torch = self.torch
        state = torch.load(path, map_location="cpu", weights_only=not trusted)
        params = state["net"]
        for key in self.model:
            if key not in params:
                continue
            cur = self.model[key].state_dict()
            sd = {k[7:] if k.startswith("module.") else k: v for k, v in params[key].items()}
            sd = {k: v for k, v in sd.items() if k in cur and v.shape == cur[k].shape}
            self.model[key].load_state_dict(sd, strict=False)

    def _resume(self, path: str) -> None:
        torch = self.torch
        state = torch.load(path, map_location="cpu", weights_only=True)
        self._load_net(path, trusted=False)
        for k, sd in (state.get("optimizer") or {}).items():
            if k in self.optimizer.optimizers:
                try:
                    self.optimizer.optimizers[k].load_state_dict(sd)
                except Exception as e:  # noqa: BLE001
                    log(f"optimizer state for {k} not restored: {e}")
        for k, sd in (state.get("scheduler") or {}).items():
            if k in self.optimizer.schedulers:
                try:
                    self.optimizer.schedulers[k].load_state_dict(sd)
                except Exception as e:  # noqa: BLE001
                    log(f"scheduler state for {k} not restored: {e}")
        if state.get("scaler") and self.scaler.is_enabled():
            try:
                self.scaler.load_state_dict(state["scaler"])
            except Exception:  # noqa: BLE001
                pass
        self.iters = int(state.get("iters", 0))
        self.resumed_from = path
        log(f"resumed from {path} at step {self.iters}")

    def save_checkpoint(self) -> str:
        torch = self.torch
        state = {"net": {k: self.model[k].state_dict() for k in self.model},
                 "optimizer": {k: o.state_dict() for k, o in self.optimizer.optimizers.items()},
                 "scheduler": {k: s.state_dict() for k, s in self.optimizer.schedulers.items()},
                 "scaler": self.scaler.state_dict() if self.scaler.is_enabled() else {},
                 "iters": int(self.iters), "batch_size": int(self.a.batch_size), "accum": int(self.a.accum),
                 "pv_train_version": TRAIN_VERSION}
        os.makedirs(self.a.run_dir, exist_ok=True)
        path = os.path.join(self.a.run_dir, f"ckpt_step_{self.iters:06d}.pth")
        atomic_save(torch, state, path)
        for old in glob.glob(os.path.join(self.a.run_dir, "ckpt_step_*.pth")):
            if os.path.abspath(old) != os.path.abspath(path):
                try:
                    os.remove(old)
                except OSError:
                    pass
        return path

    def save_final(self) -> str:
        torch = self.torch
        net = {k: {n: t.detach().to("cpu", torch.float32).contiguous() if t.is_floating_point() else t.detach().cpu()
                   for n, t in self.model[k].state_dict().items()} for k in self.model}
        out = self.a.out
        os.makedirs(os.path.dirname(out), exist_ok=True)
        atomic_save(torch, {"net": net, "pv_train_version": TRAIN_VERSION, "steps": int(self.iters)}, out)
        return out

    # ------------------------------------------------------------------ one step (mirrors upstream train.py)
    def semantic(self, waves_16k):
        torch = self.torch
        inputs = self.whisper_fe([w.cpu().numpy() for w in waves_16k], return_tensors="pt",
                                 return_attention_mask=True, sampling_rate=16000)
        feats = self.whisper._mask_input_features(inputs.input_features, attention_mask=inputs.attention_mask).to(self.device)
        out = self.whisper.encoder(feats.to(self.whisper.encoder.dtype), head_mask=None, output_attentions=False,
                                   output_hidden_states=False, return_dict=True)
        s = out.last_hidden_state.to(torch.float32)
        return s[:, :waves_16k.size(-1) // 320 + 1]

    def micro_step(self, batch) -> float:
        torch = self.torch
        import torchaudio
        import torchaudio.compliance.kaldi as kaldi
        waves, mels, wave_lengths, mel_lengths = [b.to(self.device) for b in batch]
        B = waves.size(0)
        with torch.no_grad():
            se_batch = self.tcc.extract_se(waves, wave_lengths)
            ref_se = self.se_db[torch.randint(0, len(self.se_db), (B,))].to(self.device)
            conv = self.tcc.convert(waves, wave_lengths, se_batch, ref_se).squeeze(1)
            w16 = torchaudio.functional.resample(waves, self.sr, 16000)
            wl16 = (wave_lengths.float() * 16000 / self.sr).long()
            c16 = torchaudio.functional.resample(conv, self.sr, 16000)
            S_ori = self.semantic(w16)
            S_alt = self.semantic(c16)
            ys = []
            for b in range(B):
                feat = kaldi.fbank(w16[b:b + 1, :wl16[b]], num_mel_bins=80, dither=0, sample_frequency=16000)
                ys.append(self.campplus((feat - feat.mean(dim=0, keepdim=True)).unsqueeze(0)))
            style = torch.cat(ys, dim=0)
        with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype or torch.float32,
                            enabled=self.amp_dtype is not None):
            alt_cond, _, _, alt_c, alt_b = self.model.length_regulator(S_alt, ylens=mel_lengths, f0=None)
            ori_cond, _, _, ori_c, ori_b = self.model.length_regulator(S_ori, ylens=mel_lengths, f0=None)
            extra = 0
            if alt_c is not None:
                extra = (alt_c + ori_c) * 0.05 + (ori_b + alt_b) * 0.15
            prompt_len = (torch.rand([B], device=self.device) * (mel_lengths - 1)).floor().long()
            prompt_len[torch.rand([B], device=self.device) < 0.1] = 0
            cond = alt_cond.clone()
            for b in range(B):
                cond[b, :prompt_len[b]] = ori_cond[b, :prompt_len[b]]
            n = min(mels.size(2), cond.size(1))
            x, cond = mels[:, :, :n], cond[:, :n]
            lens = torch.clamp(mel_lengths, max=n)
            loss, _ = self.model.cfm(x, lens, prompt_len, cond, style)
            total = (loss + extra) / max(1, self.a.accum)
        self.scaler.scale(total.float()).backward()
        return float(loss.detach().float().item())

    def optimizer_step(self) -> None:
        torch = self.torch
        opts = self.optimizer.optimizers
        for o in opts.values():
            self.scaler.unscale_(o)
        torch.nn.utils.clip_grad_norm_(self.model.cfm.parameters(), 10.0)
        torch.nn.utils.clip_grad_norm_(self.model.length_regulator.parameters(), 10.0)
        for o in opts.values():
            self.scaler.step(o)
        self.scaler.update()
        for s in self.optimizer.schedulers.values():
            s.step()
        for o in opts.values():
            o.zero_grad(set_to_none=True)

    def stop_requested(self) -> bool:
        return bool(self.a.stop_file) and os.path.exists(self.a.stop_file)

    def train(self) -> int:
        a = self.a
        for k in self.model:
            self.model[k].train()
        emit({"event": "ready", "device": str(self.device), "precision": self.precision, "utterances": self.n_utts,
              "resume_step": self.iters, "batch_size": a.batch_size, "accum": a.accum,
              "gpu": self.torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None})
        ema, rate, micro = None, None, 0
        t_last = time.time()
        if self.iters >= a.steps:
            emit({"event": "done", "out": self.save_final(), "steps": self.iters})
            return 0
        while self.iters < a.steps:
            for batch in self.loader:
                if self.stop_requested():
                    self.save_checkpoint()
                    emit({"event": "cancelled", "step": self.iters})
                    return 4
                loss = self.micro_step(batch)
                micro += 1
                if micro % max(1, a.accum):
                    continue
                self.optimizer_step()
                self.iters += 1
                ema = loss if ema is None else 0.98 * ema + 0.02 * loss
                now = time.time()
                dt = now - t_last
                t_last = now
                rate = dt if rate is None else 0.9 * rate + 0.1 * dt
                ev = {"event": "progress", "step": self.iters, "total": a.steps, "loss": round(ema, 4),
                      "sec_per_step": round(rate, 3)}
                if self.device.type == "cuda":
                    ev["vram_peak_mb"] = int(self.torch.cuda.max_memory_allocated(self.device) / 2**20)
                emit(ev)
                if self.iters >= a.steps:
                    break
                if a.save_every and self.iters % a.save_every == 0:
                    self.save_checkpoint()
                    emit({"event": "saved", "step": self.iters})
        out = self.save_final()
        emit({"event": "done", "out": out, "steps": self.iters})
        return 0


def main(argv=None) -> int:
    global PROTO
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--hf-cache", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--precision", default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    p.add_argument("--device", default="auto")
    p.add_argument("--stop-file", default="")
    p.add_argument("--allow-cpu", action="store_true", help="for tests: allow training on the CPU (very slow)")
    p.add_argument("--seed", type=int, default=1234)
    a = p.parse_args(argv)
    for k in ("src", "hf_cache", "dataset", "run_dir", "out", "stop_file"):  # the trainer changes directory
        if getattr(a, k):
            setattr(a, k, os.path.abspath(getattr(a, k)))

    PROTO = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    random.seed(a.seed)
    tr = None
    try:
        import torch
        torch.manual_seed(a.seed)
        tr = Trainer(a)
        return tr.train()
    except BaseException as e:  # noqa: BLE001
        log(traceback.format_exc())
        if isinstance(e, KeyboardInterrupt):
            emit({"event": "cancelled", "step": getattr(tr, "iters", 0)})
            return 4
        if is_oom(e):
            emit({"event": "oom", "step": getattr(tr, "iters", 0), "error": f"{type(e).__name__}: {str(e)[:300]}"})
            return 3
        emit({"event": "fatal", "error": f"{type(e).__name__}: {str(e)[:500]}"})
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
