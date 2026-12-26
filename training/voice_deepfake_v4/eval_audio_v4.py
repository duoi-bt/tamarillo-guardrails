#!/usr/bin/env python3
"""Comprehensive v4 OOD + Real-Codec Stress Evaluation for Tamarillo/voice-deepfake-guard:
  - Zero silent exceptions: asserts 100% of clips in every suite load cleanly!
  - Evaluates all 6 public zero-touch OOD suites + exact 800-clip balanced `ood_kokoro_balanced800`
    (matching published `Tamarillo/voice-deepfake-codecs-2026` `ood_kokoro_test` parquet 1:1!)
  - Evaluates real-ffmpeg codec stress tests on `ood_kokoro_balanced800` (`opus_12k`, `mp3_32k`, `mulaw_8k`)!
  - Reports full operating-point diagnostics: EER, ROC-AUC, Recall@0.50, FPR@0.50, TPR@5%FPR, TPR@1%FPR,
    median `p_fake` on fake vs. real clips (explicit score-collapse detector!), and ECE!
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

SR = 16000
ZERO_TOUCH_4 = ("ood_commercial_tts", "ood_dfadd_diffusion", "ood_in_the_wild", "ood_asvspoof2021_la")
CORE_5 = ("ood_commercial_tts", "ood_asvspoof5", "ood_asvspoof2021_la", "ood_dfadd_diffusion", "ood_in_the_wild")
ALL_SUITES = (
    "ood_commercial_tts",
    "ood_asvspoof5",
    "ood_asvspoof2021_la",
    "ood_dfadd_diffusion",
    "ood_in_the_wild",
    "ood_decro_zh",
    "ood_kokoro_balanced800",
    "ood_kokoro_opus_12k",
    "ood_kokoro_mp3_32k",
    "ood_kokoro_mulaw_8k",
)


def compute_metrics(y_fake: np.ndarray, p_fake: np.ndarray) -> dict[str, Any]:
    assert len(np.unique(y_fake)) == 2, f"Expected 2 classes, got {np.unique(y_fake)}"
    fpr, tpr, _ = roc_curve(y_fake, p_fake)
    fnr = 1.0 - tpr
    eer_idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    auc = float(roc_auc_score(y_fake, p_fake))
    t5 = float(tpr[fpr <= 0.05].max()) if np.any(fpr <= 0.05) else 0.0
    t1 = float(tpr[fpr <= 0.01].max()) if np.any(fpr <= 0.01) else 0.0
    preds = (p_fake >= 0.50).astype(np.int32)
    acc = float((preds == y_fake).mean())
    real_fpr50 = float(preds[y_fake == 0].mean())
    fake_rec50 = float(preds[y_fake == 1].mean())
    med_fake = float(np.median(p_fake[y_fake == 1]))
    med_real = float(np.median(p_fake[y_fake == 0]))
    bins = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    for i in range(15):
        m = (p_fake >= bins[i]) & (p_fake < bins[i + 1] if i < 14 else p_fake <= bins[i + 1])
        if m.any():
            ece += float(m.mean()) * abs(float(y_fake[m].mean()) - float(p_fake[m].mean()))
    return {
        "n": int(len(y_fake)),
        "n_fake": int((y_fake == 1).sum()),
        "n_real": int((y_fake == 0).sum()),
        "eer": round(eer, 5),
        "roc_auc": round(auc, 5),
        "tpr_at_5fpr": round(t5, 4),
        "tpr_at_1fpr": round(t1, 4),
        "acc_at_050": round(acc, 4),
        "real_fpr_050": round(real_fpr50, 4),
        "fake_rec_050": round(fake_rec50, 4),
        "median_p_fake_on_fake": round(med_fake, 4),
        "median_p_fake_on_real": round(med_real, 4),
        "ece": round(ece, 4),
    }


def _find_fake_index(id2label: dict[Any, str]) -> int:
    for k, v in id2label.items():
        if any(tok in str(v).lower() for tok in ("fake", "spoof", "ai", "synth")):
            return int(k)
    return 0


def load_suite_wavs(jsonl_path: Path, root: Path, max_sec: float = 4.0) -> tuple[list[np.ndarray], np.ndarray, list[dict[str, Any]]]:
    rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    wavs, ys, kept = [], [], []
    max_len = int(max_sec * SR)
    for idx, r in enumerate(rows):
        p = Path(r["path"]) if "path" in r else (root / r["rel_path"])
        w, sr = sf.read(str(p), dtype="float32")
        assert sr == SR, f"Expected {SR} Hz audio in {p}, got {sr} Hz"
        if w.ndim > 1:
            w = w.mean(axis=-1)
        if len(w) > max_len:
            w = w[:max_len]
        if len(w) < int(0.5 * SR):
            w = np.pad(w, (0, int(0.5 * SR) - len(w)))
        wavs.append(w.astype(np.float32))
        ys.append(1 if int(r["label"]) == 0 else 0)
        kept.append(r)
    assert len(wavs) == len(rows) and len(wavs) > 0, f"Suite {jsonl_path} load mismatch: {len(wavs)}/{len(rows)}"
    return wavs, np.asarray(ys, dtype=np.int32), kept


@torch.no_grad()
def score_hf_model(model_path: str, wavs: list[np.ndarray], device: torch.device, max_sec: float = 4.0, bs: int = 32) -> tuple[np.ndarray, float]:
    fe = AutoFeatureExtractor.from_pretrained(model_path)
    model = AutoModelForAudioClassification.from_pretrained(model_path).to(device).eval()
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    fake_idx = _find_fake_index(model.config.id2label)
    max_len = int(max_sec * SR)
    scores = []
    for i in range(0, len(wavs), bs):
        chunk = [w[:max_len] for w in wavs[i : i + bs]]
        enc = fe(chunk, sampling_rate=SR, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        kwargs = {"input_values": enc["input_values"].to(device)}
        if "attention_mask" in enc and enc["attention_mask"] is not None:
            kwargs["attention_mask"] = enc["attention_mask"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**kwargs).logits.float().cpu().numpy()
        z = logits - logits.max(axis=-1, keepdims=True)
        probs = np.exp(z) / np.exp(z).sum(axis=-1, keepdims=True)
        scores.append(probs[:, fake_idx])
    del model
    torch.cuda.empty_cache()
    return np.concatenate(scores, axis=0), round(params_m, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="/tmp/audio_cache_v2")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out-json", type=str, required=True)
    args = ap.parse_args()

    os.environ["HF_HOME"] = "/tmp/hf"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.data_dir)

    active_suites = [s for s in ALL_SUITES if (root / f"{s}.jsonl").exists()]
    loaded = {}
    for sn in active_suites:
        loaded[sn] = load_suite_wavs(root / f"{sn}.jsonl", root, max_sec=4.0)
        print(f"[eval-v4] Loaded {sn}: n={len(loaded[sn][0])}", flush=True)

    results: dict[str, Any] = {"models": {}}
    for spec in args.models:
        key, mpath = spec.split("=", 1)
        print(f"\n=== Evaluating {key} ({mpath}) ===", flush=True)
        suites_res = {}
        pm = 0.0
        bs = 16 if ("base" in key or "315m" in key) else 32
        for sn in active_suites:
            wavs, yf, meta = loaded[sn]
            p_fake, pm = score_hf_model(mpath, wavs, device, max_sec=4.0, bs=bs)
            m = compute_metrics(yf, p_fake)
            if sn == "ood_commercial_tts":
                by_plat = {}
                for pref, pname in (("el_", "ElevenLabs"), ("hu_", "HumeAI"), ("po_", "AmazonPolly"), ("lv_", "Luvvoice"), ("hg_", "Kokoro"), ("sp_", "Speechify")):
                    idx_p = [i for i, r in enumerate(meta) if Path(r.get("orig_path", "")).name.startswith(pref)]
                    if len(idx_p) >= 10:
                        by_plat[pname] = {"n": len(idx_p), "recall_at_050": round(float((p_fake[idx_p] >= 0.5).mean()), 4)}
                m["by_platform"] = by_plat
            suites_res[sn] = m
            print(
                f"  {sn:24s}: EER={m['eer']*100:5.2f}% | AUC={m['roc_auc']:.4f} | "
                f"Rec50={m['fake_rec_050']*100:5.1f}% | FPR50={m['real_fpr_050']*100:5.1f}% | "
                f"T@5%={m['tpr_at_5fpr']*100:5.1f}% | med(F/R)={m['median_p_fake_on_fake']:.3f}/{m['median_p_fake_on_real']:.3f}",
                flush=True,
            )

        stream_res = {}
        for sn in ("ood_commercial_tts", "ood_asvspoof2021_la"):
            if sn not in loaded:
                continue
            wavs, yf, _ = loaded[sn]
            sw = {}
            for sec in (1.0, 2.0, 4.0):
                pf, _ = score_hf_model(mpath, wavs, device, max_sec=sec, bs=bs)
                sm = compute_metrics(yf, pf)
                sw[f"{sec:.1f}s"] = {"eer": sm["eer"], "roc_auc": sm["roc_auc"]}
            stream_res[sn] = sw

        z4e = float(np.mean([suites_res[s]["eer"] for s in ZERO_TOUCH_4]))
        z4a = float(np.mean([suites_res[s]["roc_auc"] for s in ZERO_TOUCH_4]))
        o5e = float(np.mean([suites_res[s]["eer"] for s in CORE_5]))
        o5a = float(np.mean([suites_res[s]["roc_auc"] for s in CORE_5]))
        results["models"][key] = {
            "params_m": pm,
            "suites": suites_res,
            "streaming": stream_res,
            "z4_mean_eer": round(z4e, 5),
            "z4_mean_auc": round(z4a, 5),
            "ood5_mean_eer": round(o5e, 5),
            "ood5_mean_auc": round(o5a, 5),
        }
        print(f"  --> {key}: Z4 EER={z4e*100:.2f}% (AUC={z4a:.4f}) | 5-Suite EER={o5e*100:.2f}%", flush=True)

    Path(args.out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[eval-v4] Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
