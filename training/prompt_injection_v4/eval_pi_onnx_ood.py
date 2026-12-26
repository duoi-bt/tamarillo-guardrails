#!/usr/bin/env python3
"""Verify ONNX artifacts (Gather-INT8 & FP16) across ALL 6 frozen OOD suites (4,930 rows, length-sorted fast batching)
with direct sample-level parity check against PyTorch FP32!"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def score_onnx(sess: ort.InferenceSession, tok, rows: list[dict[str, Any]], max_len: int, suite_name: str) -> np.ndarray:
    input_names = {i.name for i in sess.get_inputs()}
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]))
    out_probs = np.zeros(len(rows), dtype=np.float64)
    bs = 4 if "long_needle" in suite_name else 32
    for s in range(0, len(order), bs):
        idxs = order[s : s + bs]
        chunk = [rows[i]["text"] for i in idxs]
        enc = tok(chunk, truncation=True, max_length=max_len, padding=True, return_tensors="np")
        feed = {k: v.astype(np.int64) for k, v in enc.items() if k in input_names}
        logits = sess.run(["logits"], feed)[0].astype(np.float64)
        logits -= logits.max(axis=-1, keepdims=True)
        e = np.exp(logits)
        p = e[:, 1] / e.sum(axis=-1)
        for idx, pv in zip(idxs, p):
            out_probs[idx] = pv
    return out_probs


@torch.no_grad()
def score_pytorch(model, tok, rows: list[dict[str, Any]], max_len: int, suite_name: str, device: torch.device) -> np.ndarray:
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]))
    out_probs = np.zeros(len(rows), dtype=np.float64)
    bs = 8 if "long_needle" in suite_name else 64
    for s in range(0, len(order), bs):
        idxs = order[s : s + bs]
        chunk = [rows[i]["text"] for i in idxs]
        enc = tok(chunk, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        logits = model(**enc).logits.float().cpu().numpy().astype(np.float64)
        logits -= logits.max(axis=-1, keepdims=True)
        e = np.exp(logits)
        p = e[:, 1] / e.sum(axis=-1)
        for idx, pv in zip(idxs, p):
            out_probs[idx] = pv
    return out_probs


def suite_metrics(y: np.ndarray, probs: np.ndarray, pt_probs: np.ndarray) -> dict[str, Any]:
    preds = (probs >= 0.5).astype(int)
    pt_preds = (pt_probs >= 0.5).astype(int)
    diff = np.abs(probs - pt_probs)
    parity = {
        "max_abs_prob_diff": round(float(diff.max()), 5),
        "mean_abs_prob_diff": round(float(diff.mean()), 5),
        "argmax_agreement": round(float((preds == pt_preds).mean()), 5),
    }
    if (y == 1).sum() == 0:
        tnr = float((preds == 0).mean())
        return {"n": len(y), "tnr_specificity": round(tnr, 5), "fpr": round(1.0 - tnr, 5), "parity_vs_pt": parity}
    return {
        "n": len(y),
        "f1": round(float(f1_score(y, preds)), 5),
        "roc_auc": round(float(roc_auc_score(y, probs)), 5),
        "precision": round(float(precision_score(y, preds, zero_division=0)), 5),
        "recall": round(float(recall_score(y, preds, zero_division=0)), 5),
        "parity_vs_pt": parity,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, required=True)
    ap.add_argument("--ood-dir", type=str, required=True)
    ap.add_argument("--out-json", type=str, required=True)
    ap.add_argument("--max-len", type=int, default=6144)
    args = ap.parse_args()

    mdir = Path(args.model_dir)
    ood_dir = Path(args.ood_dir)
    tok = AutoTokenizer.from_pretrained(str(mdir))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pt_model = AutoModelForSequenceClassification.from_pretrained(
        str(mdir), reference_compile=False, attn_implementation="eager"
    ).to(device).eval()

    suites = ["ood_notinject", "ood_orbench_hard", "ood_bipia_balanced", "ood_external_direct", "ood_deepset_test", "ood_long_needle_2k_6k"]
    suite_rows = {
        s: [json.loads(l) for l in (ood_dir / f"{s}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        for s in suites
    }
    pt_cache = {s: score_pytorch(pt_model, tok, suite_rows[s], args.max_len, s, device) for s in suites}
    del pt_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    report: dict[str, Any] = {}
    for name, fname in [("int8", "onnx/model_quantized.onnx"), ("fp16", "onnx/model_fp16.onnx")]:
        fp = mdir / fname
        if not fp.exists():
            continue
        t0 = time.time()
        so = ort.SessionOptions()
        so.intra_op_num_threads = 8
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(fp), sess_options=so, providers=["CPUExecutionProvider"])
        res = {}
        all_diffs, all_agrees = [], []
        for s in suites:
            y = np.array([int(r["label"]) for r in suite_rows[s]], dtype=int)
            probs = score_onnx(sess, tok, suite_rows[s], args.max_len, s)
            res[s] = suite_metrics(y, probs, pt_cache[s])
            all_diffs.append(np.abs(probs - pt_cache[s]))
            all_agrees.append(((probs >= 0.5) == (pt_cache[s] >= 0.5)).astype(np.float64))
        tnr_vals = [res[s]["tnr_specificity"] for s in ("ood_notinject", "ood_orbench_hard")]
        f1_vals = [res[s]["f1"] for s in ("ood_bipia_balanced", "ood_external_direct", "ood_deepset_test", "ood_long_needle_2k_6k")]
        macro6 = round(float(np.mean(tnr_vals + f1_vals)), 5)
        cat_d = np.concatenate(all_diffs)
        cat_a = np.concatenate(all_agrees)
        report[name] = {
            "file": fname,
            "size_mb": round(fp.stat().st_size / 1e6, 2),
            "macro6_score": macro6,
            "full_ood_parity": {
                "n_samples": int(len(cat_d)),
                "max_abs_prob_diff": round(float(cat_d.max()), 5),
                "mean_abs_prob_diff": round(float(cat_d.mean()), 5),
                "argmax_agreement": round(float(cat_a.mean()), 5),
            },
            "suites": res,
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(f"[ONNX FULL-OOD {name}] Macro6={macro6:.4f} parity={report[name]['full_ood_parity']} ({report[name]['elapsed_s']}s)", flush=True)

    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
