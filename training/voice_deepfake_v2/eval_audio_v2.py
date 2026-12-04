"""Head-to-head unified evaluation across ALL 6 Zero-Touch Public OOD Suites + Held-Out Cross-Gen Kokoro-82M
+ Streaming Short-Window Sweep (1.0s / 2.0s / 4.0s) on identical frozen audio clips!
Evaluates any subset of models passed via `--models key=path_or_repo ...` (so parallel A100 jobs can merge seamlessly!).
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
    "ood_kokoro_2026",
)


def compute_metrics(y_fake: np.ndarray, p_fake: np.ndarray) -> dict[str, Any]:
    fpr, tpr, _ = roc_curve(y_fake, p_fake)
    fnr = 1.0 - tpr
    eer_idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    auc = float(roc_auc_score(y_fake, p_fake))
    t5 = float(tpr[max(0, np.searchsorted(fpr, 0.05) - 1)])
    t1 = float(tpr[max(0, np.searchsorted(fpr, 0.01) - 1)])
    preds = (p_fake >= 0.50).astype(np.int32)
    acc = float((preds == y_fake).mean())
    real_fpr50 = float(preds[y_fake == 0].mean()) if (y_fake == 0).any() else 0.0
    fake_rec50 = float(preds[y_fake == 1].mean()) if (y_fake == 1).any() else 0.0
    bins = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    for i in range(15):
        m = (p_fake >= bins[i]) & (p_fake < bins[i + 1] if i < 14 else p_fake <= bins[i + 1])
        if m.any():
            ece += float(m.mean()) * abs(float(y_fake[m].mean()) - float(p_fake[m].mean()))
    return {
        "n": int(len(y_fake)),
        "eer": round(eer, 5),
        "roc_auc": round(auc, 5),
        "tpr_at_5fpr": round(t5, 4),
        "tpr_at_1fpr": round(t1, 4),
        "acc_at_050": round(acc, 4),
        "real_fpr_050": round(real_fpr50, 4),
        "fake_rec_050": round(fake_rec50, 4),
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
    for r in rows:
        p = Path(r["path"]) if "path" in r else (root / r["rel_path"])
        try:
            w, _ = sf.read(str(p), dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=-1)
            if len(w) > max_len:
                w = w[:max_len]
            if len(w) < int(0.5 * SR):
                w = np.pad(w, (0, int(0.5 * SR) - len(w)))
            wavs.append(w.astype(np.float32))
            ys.append(1 if int(r["label"]) == 0 else 0)
            kept.append(r)
        except Exception:
            pass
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


def score_spectral_heuristic(wavs: list[np.ndarray]) -> np.ndarray:
    vals = []
    for w in wavs:
        spec = np.abs(np.fft.rfft(w)) ** 2 + 1e-12
        hf_ratio = float(spec[len(spec) // 2 :].sum() / spec.sum())
        flatness = float(np.exp(np.mean(np.log(spec))) / np.mean(spec))
        vals.append(1.0 - min(max(hf_ratio * 2.5 + flatness * 0.5, 0.0), 1.0))
    return np.asarray(vals, dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="/tmp/audio_cache_v2")
    ap.add_argument("--models", nargs="+", required=True, help="List of key=path_or_repo")
    ap.add_argument("--include-heuristic", action="store_true")
    ap.add_argument("--out-json", type=str, required=True)
    args = ap.parse_args()

    os.environ["HF_HOME"] = "/tmp/hf"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.data_dir)

    active_suites = [s for s in ALL_SUITES if (root / f"{s}.jsonl").exists()]
    loaded = {}
    for sn in active_suites:
        loaded[sn] = load_suite_wavs(root / f"{sn}.jsonl", root, max_sec=4.0)
        print(f"[eval-v2] Loaded {sn}: n={len(loaded[sn][0])}", flush=True)

    results: dict[str, Any] = {"models": {}}
    if args.include_heuristic:
        hs = {sn: compute_metrics(loaded[sn][1], score_spectral_heuristic(loaded[sn][0])) for sn in active_suites}
        results["models"]["spectral-heuristic"] = {
            "params_m": 0.0,
            "suites": hs,
            "z4_mean_eer": round(float(np.mean([hs[s]["eer"] for s in ZERO_TOUCH_4])), 5),
            "z4_mean_auc": round(float(np.mean([hs[s]["roc_auc"] for s in ZERO_TOUCH_4])), 5),
            "ood5_mean_eer": round(float(np.mean([hs[s]["eer"] for s in CORE_5])), 5),
            "ood5_mean_auc": round(float(np.mean([hs[s]["roc_auc"] for s in CORE_5])), 5),
        }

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
            print(f"  {sn:22s}: EER={m['eer']*100:5.2f}% | AUC={m['roc_auc']:.4f} | FPR50={m['real_fpr_050']*100:5.1f}% | REC50={m['fake_rec_050']*100:5.1f}%", flush=True)

        # Streaming short-window sweep (1.0s / 2.0s / 4.0s) on commercial_tts + telephony asvspoof2021_la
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
        print(f"  --> {key}: Z4 EER={z4e*100:.2f}% (AUC={z4a:.4f}) | 5-Suite EER={o5e*100:.2f}% | DECRO_zh={suites_res.get('ood_decro_zh',{}).get('eer',0)*100:.2f}%", flush=True)

    Path(args.out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[eval-v2] Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
