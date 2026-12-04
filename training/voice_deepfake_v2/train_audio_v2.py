"""Train Tamarillo/voice-deepfake-guard v2 (tiny-en: distilhubert 23.7M, small-en: hubert-base-ls960 94.6M,
base: wav2vec2-xls-r-300m 315.7M) with 2025-2026 SOTA Audio Forensics Recipe:
  - Exact 1-line drop-in schema: id2label={0: "fake", 1: "real"}, AutoModelForAudioClassification
  - Native multi-layer weighted acoustic fusion (use_weighted_layer_sum=True, CNN UNFROZEN, zero trust_remote_code)
  - True RawBoost Algo 4 (LnL convolutive + ISD impulsive + SSI stationary colored noise, Tak et al. ICASSP 2022)
  - On-the-fly Telephony Narrowband (8kHz + 300-3400Hz Butterworth bandpass + 8-bit u-law companding)
  - Mixed clean (30%) / RawBoost (45%) / Telephony (25%) applied 100% symmetrically to real & fake!
  - Layer-wise LR decay (LLRD 0.90) + head 5x LR + Focal Smooth CE + EMA (0.996) + Val-Only EER Selection + Temperature Calibration
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.signal import butter, firwin, lfilter, resample_poly
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForAudioClassification, Wav2Vec2FeatureExtractor, get_cosine_schedule_with_warmup

ID2LABEL = {0: "fake", 1: "real"}
LABEL2ID = {"fake": 0, "real": 1}
SR = 16000

# Precompute 300-3400 Hz telephony Butterworth bandpass coefficients once
_TEL_B, _TEL_A = butter(4, [300.0 / (SR / 2.0), 3400.0 / (SR / 2.0)], btype="band")


def compute_eer(y_true_fake: np.ndarray, p_fake: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true_fake, p_fake)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def compute_ece(y_true: np.ndarray, p_pos: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (p_pos >= bins[i]) & (p_pos < bins[i + 1] if i < n_bins - 1 else p_pos <= bins[i + 1])
        if mask.any():
            ece += float(mask.mean()) * abs(float(y_true[mask].mean()) - float(p_pos[mask].mean()))
    return float(ece)


def _norm_wav(x: np.ndarray) -> np.ndarray:
    mx = float(np.max(np.abs(x)))
    if mx > 1e-6:
        return (x / mx * 0.92).astype(np.float32)
    return x.astype(np.float32)


def _rawboost_lnl(x: np.ndarray, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    """Linear & Non-Linear Convolutive Noise (RawBoost Algo 1, Tak et al. ICASSP 2022)."""
    y = np.zeros_like(x, dtype=np.float64)
    x64 = x.astype(np.float64)
    n_f = 5
    for i in range(n_f):
        f_low = rng.uniform(20.0, 7500.0)
        bw = rng.uniform(100.0, 1000.0)
        f_high = min(f_low + bw, SR / 2.0 - 50.0)
        n_taps = int(rng.randrange(11, 81, 2))
        b = firwin(n_taps, [f_low / (SR / 2.0), f_high / (SR / 2.0)], pass_zero=False)
        gain_db = rng.uniform(-10.0, 0.0)
        if i == 0:
            y += (10.0 ** (gain_db / 20.0)) * lfilter(b, [1.0], x64)
        else:
            bias = rng.uniform(5.0, 20.0)
            y += (10.0 ** ((gain_db - bias) / 20.0)) * lfilter(b, [1.0], np.power(x64, i + 1))
    out = x64 + y
    return _norm_wav(out)


def _rawboost_isd(x: np.ndarray, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    """Impulsive Signal-Dependent Noise (RawBoost Algo 2)."""
    p_frac = rng.uniform(0.02, 0.10)
    n_imp = max(1, int(len(x) * p_frac))
    idx = np_rng.integers(0, len(x), size=n_imp)
    imp = np_rng.uniform(-1.0, 1.0, size=n_imp).astype(np.float32)
    scale = 10.0 ** (-rng.uniform(1.5, 4.0) / 20.0)
    y = x.copy()
    y[idx] = y[idx] + scale * imp * np.abs(y[idx])
    return _norm_wav(y)


def _rawboost_ssi(x: np.ndarray, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    """Stationary Signal-Independent Colored Additive Noise (RawBoost Algo 3)."""
    noise = np_rng.standard_normal(len(x)).astype(np.float64)
    f_low = rng.uniform(20.0, 6500.0)
    bw = rng.uniform(150.0, 1500.0)
    f_high = min(f_low + bw, SR / 2.0 - 50.0)
    n_taps = int(rng.randrange(11, 81, 2))
    b = firwin(n_taps, [f_low / (SR / 2.0), f_high / (SR / 2.0)], pass_zero=False)
    colored = lfilter(b, [1.0], noise)
    sig_pow = float(np.mean(x.astype(np.float64) ** 2)) + 1e-10
    noi_pow = float(np.mean(colored ** 2)) + 1e-10
    snr_db = rng.uniform(10.0, 35.0)
    scale = math.sqrt(sig_pow / (noi_pow * (10.0 ** (snr_db / 10.0))))
    return _norm_wav(x.astype(np.float64) + scale * colored)


def _telephony_channel(x: np.ndarray, rng: random.Random) -> np.ndarray:
    """Simulate PSTN / VoIP narrowband telephony (300-3400Hz bandpass + 8kHz + 8-bit u-law companding)."""
    # 1. Bandpass 300-3400 Hz
    y = lfilter(_TEL_B, _TEL_A, x.astype(np.float64)).astype(np.float32)
    # 2. Downsample to 8kHz and upsample back to 16kHz
    y8 = resample_poly(y, 1, 2).astype(np.float32)
    # 3. 8-bit u-law companding (mu=255)
    mu = 255.0
    y8_clip = np.clip(y8, -1.0, 1.0)
    comp = np.sign(y8_clip) * np.log1p(mu * np.abs(y8_clip)) / np.log1p(mu)
    q = np.round((comp + 1.0) * 127.5) / 127.5 - 1.0
    exp = np.sign(q) * (1.0 / mu) * ((1.0 + mu) ** np.abs(q) - 1.0)
    y16 = resample_poly(exp.astype(np.float32), 2, 1).astype(np.float32)
    if len(y16) > len(x):
        y16 = y16[: len(x)]
    elif len(y16) < len(x):
        y16 = np.pad(y16, (0, len(x) - len(y16)))
    return _norm_wav(y16)


def augment_waveform_v2(wav: np.ndarray, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    """Symmetric 2025-2026 forensic audio augmentation (identical across real & fake)."""
    # 1. Streaming window crop: 25% short (1.0-2.0s), 75% medium (2.0-4.0s)
    win = int(rng.uniform(1.0, 2.0) * SR) if rng.random() < 0.25 else int(rng.uniform(2.0, 4.0) * SR)
    if len(wav) > win:
        st = rng.randint(0, len(wav) - win)
        wav = wav[st : st + win].copy()

    # 2. Branch: 30% clean (gain only), 45% RawBoost Algo 4, 25% Telephony narrowband + u-law
    u = rng.random()
    if u < 0.45:
        mode = rng.random()
        if mode < 0.50:
            # Full RawBoost Algo 4: LnL -> ISD -> SSI
            wav = _rawboost_lnl(wav, rng, np_rng)
            wav = _rawboost_isd(wav, rng, np_rng)
            wav = _rawboost_ssi(wav, rng, np_rng)
        elif mode < 0.75:
            wav = _rawboost_lnl(wav, rng, np_rng)
            wav = _rawboost_ssi(wav, rng, np_rng)
        else:
            wav = _rawboost_isd(wav, rng, np_rng)
            wav = _rawboost_ssi(wav, rng, np_rng)
    elif u < 0.70:
        wav = _telephony_channel(wav, rng)
        if rng.random() < 0.40:
            wav = _rawboost_ssi(wav, rng, np_rng)

    # 3. Random gain perturbation (-8 dB to +4 dB)
    if rng.random() < 0.50:
        wav = np.clip(wav * (10.0 ** (rng.uniform(-8.0, 4.0) / 20.0)), -1.0, 1.0)

    # 4. Subtle waveform time-masking (15% prob, 40-120ms, simulates VoIP packet drop)
    if rng.random() < 0.15 and len(wav) > int(0.6 * SR):
        mlen = rng.randint(int(0.04 * SR), int(0.12 * SR))
        mst = rng.randint(0, len(wav) - mlen)
        wav[mst : mst + mlen] = 0.0

    return np.clip(wav, -1.0, 1.0).astype(np.float32)


class AudioDeepfakeDatasetV2(Dataset):
    def __init__(self, rows: list[dict[str, Any]], root_dir: Path, max_sec: float = 4.0, is_train: bool = True, seed: int = 42):
        self.rows = rows
        self.root_dir = root_dir
        self.max_len = int(max_sec * SR)
        self.is_train = is_train
        self.seed = seed
        self.np_rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, int]:
        r = self.rows[idx]
        p = Path(r["path"]) if "path" in r else (self.root_dir / r["rel_path"])
        try:
            wav, _ = sf.read(str(p), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
        except Exception:
            wav = np.zeros(SR * 2, dtype=np.float32)
        if self.is_train:
            rng = random.Random(self.seed + idx * 9973 + random.randint(0, 1000000))
            wav = augment_waveform_v2(wav, rng, self.np_rng)
        if len(wav) > self.max_len:
            st = (len(wav) - self.max_len) // 2 if not self.is_train else random.randint(0, len(wav) - self.max_len)
            wav = wav[st : st + self.max_len]
        if len(wav) < int(0.5 * SR):
            wav = np.pad(wav, (0, int(0.5 * SR) - len(wav)))
        return wav.astype(np.float32), int(r["label"])


def make_collate(feat_ext: Wav2Vec2FeatureExtractor, max_len: int = 4 * SR):
    def _collate(batch: list[tuple[np.ndarray, int]]) -> dict[str, torch.Tensor]:
        wavs = [b[0] for b in batch]
        labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
        enc = feat_ext(wavs, sampling_rate=SR, padding=True, truncation=True, max_length=max_len, return_attention_mask=True, return_tensors="pt")
        enc["labels"] = labels
        return enc
    return _collate


class FocalCrossEntropy(nn.Module):
    def __init__(self, gamma: float = 1.0, label_smoothing: float = 0.03):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits, dim=-1)
        pt = log_p.exp().gather(1, targets.unsqueeze(1)).squeeze(1).clamp(1e-6, 1.0)
        ce = F.cross_entropy(logits, targets, reduction="none", label_smoothing=self.label_smoothing)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


def build_llrd_param_groups(model: nn.Module, base_lr: float, wd: float = 0.01, llrd: float = 0.90) -> list[dict[str, Any]]:
    """Differential LR: classifier/projector/layer_weights 5x, encoder layers decayed via LLRD, CNN unfrozen."""
    import re
    n_layers = getattr(model.config, "num_hidden_layers", 12)
    groups: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        p_wd = 0.0 if (p.ndim <= 1 or "bias" in name or "layer_norm" in name or "layer_weights" in name) else wd
        if any(k in name for k in ("classifier", "projector", "layer_weights")):
            lr = base_lr * 5.0
        elif "feature_extractor" in name or "feature_projection" in name:
            lr = base_lr * (llrd ** (n_layers + 1))
        else:
            m = re.search(r"layers\.(\d+)\.", name)
            if m:
                depth = int(m.group(1))
                lr = base_lr * (llrd ** (n_layers - 1 - depth))
            else:
                lr = base_lr
        groups.setdefault((round(lr, 10), p_wd), []).append(p)
    return [{"params": ps, "lr": lr, "weight_decay": p_wd} for (lr, p_wd), ps in groups.items()]


@torch.no_grad()
def evaluate_val(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    all_logits, all_y = [], []
    for batch in loader:
        inp = batch["input_values"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_values=inp, attention_mask=mask).logits
        all_logits.append(logits.float().cpu().numpy())
        all_y.append(batch["labels"].numpy())
    logits_np = np.concatenate(all_logits, axis=0)
    y_np = np.concatenate(all_y, axis=0)
    z = logits_np - logits_np.max(axis=-1, keepdims=True)
    probs = np.exp(z) / np.exp(z).sum(axis=-1, keepdims=True)
    p_fake = probs[:, 0]
    y_fake = (y_np == 0).astype(np.int32)
    return {
        "eer": round(compute_eer(y_fake, p_fake), 5),
        "roc_auc": round(float(roc_auc_score(y_fake, p_fake)), 5),
        "acc": round(float((logits_np.argmax(-1) == y_np).mean()), 5),
        "ece": round(compute_ece(y_fake, p_fake), 5),
    }, logits_np, y_np


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    t_logits = torch.tensor(logits, dtype=torch.float32)
    t_labels = torch.tensor(labels, dtype=torch.long)

    def nll(temp: float) -> float:
        return float(F.cross_entropy(t_logits / temp, t_labels).item())

    T = float(minimize_scalar(nll, bounds=(0.3, 5.0), method="bounded").x)
    z = (logits / T) - (logits / T).max(axis=-1, keepdims=True)
    probs = np.exp(z) / np.exp(z).sum(axis=-1, keepdims=True)
    y_fake = (labels == 0).astype(np.int32)
    p_fake = probs[:, 0]
    fpr, _, thrs = roc_curve(y_fake, p_fake)
    thr_5fpr = float(thrs[np.searchsorted(fpr, 0.05)]) if len(thrs) > 0 else 0.5
    thr_1fpr = float(thrs[np.searchsorted(fpr, 0.01)]) if len(thrs) > 0 else 0.9
    return {
        "temperature": round(T, 4),
        "raw_nll": round(nll(1.0), 5),
        "calibrated_nll": round(nll(T), 5),
        "calibrated_ece_fake": round(compute_ece(y_fake, p_fake), 5),
        "val_eer": round(compute_eer(y_fake, p_fake), 5),
        "val_auc": round(float(roc_auc_score(y_fake, p_fake)), 5),
        "thr_val_5pct_fpr": round(min(max(thr_5fpr, 0.01), 0.99), 4),
        "thr_val_1pct_fpr": round(min(max(thr_1fpr, 0.01), 0.99), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", type=str, required=True)
    ap.add_argument("--data-dir", type=str, default="/tmp/audio_cache_v2")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--en-only", action="store_true", help="Filter training/val to English-focused subset")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--llrd", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.environ["HF_HOME"] = "/tmp/hf"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(args.data_dir)
    train_rows = [json.loads(l) for l in (data_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in (data_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.en_only:
        train_rows = [r for r in train_rows if r.get("lang", "en") == "en"]
        val_rows = [r for r in val_rows if r.get("lang", "en") == "en"]

    feat_ext = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=SR, padding_value=0.0, do_normalize=True, return_attention_mask=True)
    cfg = AutoConfig.from_pretrained(args.base_model, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID, use_weighted_layer_sum=True)
    model = AutoModelForAudioClassification.from_pretrained(args.base_model, config=cfg, ignore_mismatched_sizes=True)
    if args.grad_checkpoint and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train-v2] {args.base_model} ({n_params/1e6:.2f}M, en_only={args.en_only}, LLRD={args.llrd}, RawBoost4+Telephony) | train={len(train_rows)}, val={len(val_rows)}", flush=True)

    train_ds = AudioDeepfakeDatasetV2(train_rows, data_dir, max_sec=4.0, is_train=True, seed=args.seed)
    val_ds = AudioDeepfakeDatasetV2(val_rows, data_dir, max_sec=4.0, is_train=False, seed=args.seed)
    collate = make_collate(feat_ext, max_len=4 * SR)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate, pin_memory=True)

    criterion = FocalCrossEntropy(gamma=1.0, label_smoothing=0.03)
    optimizer = torch.optim.AdamW(build_llrd_param_groups(model, args.lr, wd=0.01, llrd=args.llrd))
    total_steps = max(1, (len(train_loader) // args.grad_accum) * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(20, int(0.08 * total_steps)), num_training_steps=total_steps)

    ema_model = copy.deepcopy(model).eval()
    ema_decay = 0.996
    best_eer = 1.0
    best_state = None
    best_logits, best_y = None, None
    history = []

    for ep in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader, 1):
            inp = batch["input_values"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            lbls = batch["labels"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_values=inp, attention_mask=mask).logits
                loss = criterion(logits, lbls) / args.grad_accum
            loss.backward()
            running_loss += float(loss.item()) * args.grad_accum
            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for pe, pm in zip(ema_model.parameters(), model.parameters()):
                        pe.data.mul_(ema_decay).add_(pm.data, alpha=1.0 - ema_decay)
            if step % 250 == 0:
                print(f"  ep {ep}/{args.epochs} step {step}/{len(train_loader)} loss={running_loss/step:.4f}", flush=True)

        m_raw, lg_raw, y_raw = evaluate_val(model, val_loader, device)
        m_ema, lg_ema, y_ema = evaluate_val(ema_model, val_loader, device)
        pick_ema = m_ema["eer"] <= m_raw["eer"]
        m_best = m_ema if pick_ema else m_raw
        history.append({"epoch": ep, "loss": round(running_loss / max(len(train_loader), 1), 4), "val_raw": m_raw, "val_ema": m_ema, "picked": "ema" if pick_ema else "raw"})
        print(f"  [ep {ep}] loss={running_loss/max(len(train_loader),1):.4f} | raw EER={m_raw['eer']*100:.2f}% | ema EER={m_ema['eer']*100:.2f}% (AUC={m_best['roc_auc']:.4f})", flush=True)
        if m_best["eer"] < best_eer:
            best_eer = m_best["eer"]
            src_m = ema_model if pick_ema else model
            best_state = {k: v.detach().cpu().clone() for k, v in src_m.state_dict().items()}
            best_logits = lg_ema if pick_ema else lg_raw
            best_y = y_ema if pick_ema else y_raw

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert best_state is not None
    model.load_state_dict(best_state)
    model.cpu().eval()
    model.save_pretrained(out_dir, safe_serialization=True)
    feat_ext.save_pretrained(out_dir)

    cal = fit_temperature(best_logits, best_y)
    (out_dir / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    summary = {
        "base_model": args.base_model,
        "params_m": round(n_params / 1e6, 2),
        "epochs": args.epochs,
        "en_only": args.en_only,
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "best_val_eer": best_eer,
        "calibration": cal,
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train-v2] SAVED {out_dir} | best_val_eer={best_eer*100:.2f}% | T={cal['temperature']}", flush=True)


if __name__ == "__main__":
    main()
