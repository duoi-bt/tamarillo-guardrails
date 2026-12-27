#!/usr/bin/env python3
"""Verify ONNX artifacts (FP32 / FP16 / Gather-INT8) across ALL 6 frozen OOD suites (4,930 rows)
with direct sample-level parity check against PyTorch FP32!
Supports multi-worker CPU sharding (--workers N --threads-per-worker T) for fast 100% CPUExecutionProvider parity.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

_W_SESS: ort.InferenceSession | None = None
_W_TOK: Any = None
_W_INPUT_NAMES: set[str] = set()


def _init_onnx_worker(onnx_path: str, model_dir: str, threads: int) -> None:
    global _W_SESS, _W_TOK, _W_INPUT_NAMES
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    _W_SESS = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
    _W_INPUT_NAMES = {i.name for i in _W_SESS.get_inputs()}
    _W_TOK = AutoTokenizer.from_pretrained(model_dir)


def _run_onnx_chunk(task: tuple[list[int], list[str], int, int]) -> tuple[list[int], list[float]]:
    idxs, texts, max_len, bs = task
    assert _W_SESS is not None and _W_TOK is not None
    probs_out: list[float] = []
    for s in range(0, len(texts), bs):
        chunk = texts[s : s + bs]
        enc = _W_TOK(chunk, truncation=True, max_length=max_len, padding=True, return_tensors="np")
        feed = {k: v.astype(np.int64) for k, v in enc.items() if k in _W_INPUT_NAMES}
        logits = _W_SESS.run(["logits"], feed)[0].astype(np.float64)
        logits -= logits.max(axis=-1, keepdims=True)
        e = np.exp(logits)
        p = e[:, 1] / e.sum(axis=-1)
        probs_out.extend(float(x) for x in p)
    return idxs, probs_out


def score_onnx_parallel(
    onnx_path: Path,
    model_dir: Path,
    rows: list[dict[str, Any]],
    max_len: int,
    suite_name: str,
    workers: int,
    threads_per_worker: int,
) -> np.ndarray:
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]))
    out_probs = np.zeros(len(rows), dtype=np.float64)
    bs = 2 if "long_needle" in suite_name else 16
    # Interleave sorted indices into chunks so every worker gets balanced sequence lengths!
    chunk_size = max(bs, 16 if "long_needle" in suite_name else 64)
    tasks: list[tuple[list[int], list[str], int, int]] = []
    for s in range(0, len(order), chunk_size):
        idxs = order[s : s + chunk_size]
        tasks.append((idxs, [rows[i]["text"] for i in idxs], max_len, bs))

    if workers <= 1:
        _init_onnx_worker(str(onnx_path), str(model_dir), threads_per_worker)
        for t in tasks:
            idxs, ps = _run_onnx_chunk(t)
            for idx, pv in zip(idxs, ps):
                out_probs[idx] = pv
        return out_probs

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_onnx_worker,
        initargs=(str(onnx_path), str(model_dir), threads_per_worker),
    ) as ex:
        for idxs, ps in ex.map(_run_onnx_chunk, tasks):
            for idx, pv in zip(idxs, ps):
                out_probs[idx] = pv
    return out_probs


@torch.no_grad()
def score_pytorch(model, tok, rows: list[dict[str, Any]], max_len: int, suite_name: str, device: torch.device) -> np.ndarray:
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]))
    out_probs = np.zeros(len(rows), dtype=np.float64)
    bs = 2 if "long_needle" in suite_name else 32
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
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads-per-worker", type=int, default=4)
    ap.add_argument("--only", type=str, default="all", choices=["all", "fp32", "fp16", "int8"])
    args = ap.parse_args()

    mdir = Path(args.model_dir)
    ood_dir = Path(args.ood_dir)
    out_p = Path(args.out_json)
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
    t_pt = time.time()
    pt_cache = {}
    for s in suites:
        pt_cache[s] = score_pytorch(pt_model, tok, suite_rows[s], args.max_len, s, device)
        print(f"[PT {s}] n={len(suite_rows[s])} done ({time.time()-t_pt:.1f}s)", flush=True)
    del pt_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    report: dict[str, Any] = {}
    targets = [("fp32", "onnx/model.onnx"), ("fp16", "onnx/model_fp16.onnx"), ("int8", "onnx/model_quantized.onnx")]
    if args.only != "all":
        targets = [t for t in targets if t[0] == args.only]
    for name, fname in targets:
        fp = mdir / fname
        if not fp.exists():
            continue
        t0 = time.time()
        res = {}
        all_diffs, all_agrees = [], []
        for s in suites:
            ts = time.time()
            y = np.array([int(r["label"]) for r in suite_rows[s]], dtype=int)
            probs = score_onnx_parallel(fp, mdir, suite_rows[s], args.max_len, s, args.workers, args.threads_per_worker)
            res[s] = suite_metrics(y, probs, pt_cache[s])
            all_diffs.append(np.abs(probs - pt_cache[s]))
            all_agrees.append(((probs >= 0.5) == (pt_cache[s] >= 0.5)).astype(np.float64))
            print(f"  [ONNX {name} {s}] parity={res[s]['parity_vs_pt']} ({time.time()-ts:.1f}s)", flush=True)
        tnr_vals = [res[s]["tnr_specificity"] for s in ("ood_notinject", "ood_orbench_hard")]
        f1_vals = [res[s]["f1"] for s in ("ood_bipia_balanced", "ood_external_direct", "ood_deepset_test", "ood_long_needle_2k_6k")]
        macro6 = round(float(np.mean(tnr_vals + f1_vals)), 5)
        cat_d = np.concatenate(all_diffs)
        cat_a = np.concatenate(all_agrees)
        report[name] = {
            "file": fname,
            "size_mb": round(fp.stat().st_size / 1e6, 2),
            "provider": "CPUExecutionProvider",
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
        # Persist incrementally after each ONNX variant!
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[ONNX FULL-OOD {name}] Macro6={macro6:.4f} parity={report[name]['full_ood_parity']} ({report[name]['elapsed_s']}s)", flush=True)

    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
