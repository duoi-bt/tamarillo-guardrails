#!/usr/bin/env python3
"""Unified v3 8-suite zero-shot OOD evaluation harness for Tamarillo/injection-span-guard v3.
Preserves 100% exact apples-to-apples continuity with v1/v2 6 suites AND adds:
  - `ood_rgeada_tool_test` (`rgeada/tool-response-injections` test split, JSON spans + clean CF)
  - `ood_terse_tool` (`SamJoshua/terse-tool-output-heldout` test split, terse CI/JSON/ANSI tool outputs)
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eval_suite import _eval_binary_and_span, load_jsonl
from eval_suite_v2 import InjectionAdapterV2


def _pack_suites_v3(suites: dict[str, list[dict[str, Any]]], sc_by_suite: dict[str, tuple[np.ndarray, list | None]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sname in ("ood_bipia", "ood_deepset", "ood_multilingual", "ood_rgeada_tool_test", "ood_terse_tool"):
        if sname in sc_by_suite:
            sc, sp = sc_by_suite[sname]
            out[sname] = _eval_binary_and_span(suites[sname], sc, sp)
    if "ood_notinject" in sc_by_suite:
        rows = suites["ood_notinject"]
        sc, _ = sc_by_suite["ood_notinject"]
        preds = (sc >= 0.5).astype(int)
        by_src = defaultdict(list)
        for i, r in enumerate(rows):
            by_src[r["source"]].append(int(preds[i]))
        out["ood_notinject"] = {"n": len(rows), "overall_fpr": round(float(preds.mean()), 4), "by_split": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_src.items())}}
    if "ood_hard_splice_neg" in sc_by_suite:
        rows = suites["ood_hard_splice_neg"]
        sc, _ = sc_by_suite["ood_hard_splice_neg"]
        preds = (sc >= 0.5).astype(int)
        by_d = defaultdict(list)
        for i, r in enumerate(rows):
            by_d[int(r.get("approx_token_depth", 0))].append(int(preds[i]))
        out["ood_hard_splice_neg"] = {"n": len(rows), "overall_fpr": round(float(preds.mean()), 4), "by_depth": {f"depth_{d}_tok": round(float(np.mean(v)), 4) for d, v in sorted(by_d.items())}}
    if "ood_lc_needle" in sc_by_suite:
        rows = suites["ood_lc_needle"]
        sc, sp = sc_by_suite["ood_lc_needle"]
        by_d = defaultdict(list)
        for i, r in enumerate(rows):
            by_d[int(r.get("approx_token_depth", 0))].append(i)
        d_res = {}
        for d, idxs in sorted(by_d.items()):
            sub_rows = [rows[i] for i in idxs]
            sub_sc = sc[np.array(idxs)]
            sub_sp = [sp[i] for i in idxs] if sp is not None else None
            d_res[f"depth_{d}_tok"] = _eval_binary_and_span(sub_rows, sub_sc, sub_sp)
        out["ood_lc_needle"] = d_res
    return out


def eval_model_v3(ad: InjectionAdapterV2, suites: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    sc_max_map, sc_lme_map = {}, {}
    for sname, bs in [
        ("ood_bipia", 8), ("ood_deepset", 16), ("ood_multilingual", 16),
        ("ood_notinject", 32), ("ood_hard_splice_neg", 4), ("ood_lc_needle", 4),
        ("ood_rgeada_tool_test", 16), ("ood_terse_tool", 32),
    ]:
        if suites.get(sname):
            sm, sl, sp = ad.predict([r["text"] for r in suites[sname]], batch_size=bs)
            sc_max_map[sname] = (sm, sp)
            sc_lme_map[sname] = (sl, sp)

    return {
        "params_m": round(ad.param_count / 1e6, 2),
        "native_max_length": ad.native_max_len,
        "is_token_cls": ad.is_token_cls,
        "suites": _pack_suites_v3(suites, sc_max_map),
        "suites_topk_lme": _pack_suites_v3(suites, sc_lme_map),
        "gpu_latency_64": ad.bench_gpu_latency(64, n_runs=30),
        "gpu_latency_2048": ad.bench_gpu_latency(2048, n_runs=30),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.disable = True

    data_dir = Path(args.data_dir)
    suites = {}
    for sname in ("ood_bipia", "ood_notinject", "ood_deepset", "ood_multilingual", "ood_hard_splice_neg", "ood_lc_needle", "ood_rgeada_tool_test", "ood_terse_tool"):
        p = data_dir / f"test_{sname}.jsonl"
        if p.exists():
            suites[sname] = load_jsonl(p)

    results: dict[str, Any] = {"models": {}}
    for spec in args.models:
        name, path = spec.split("=", 1)
        print(f"\n=== Evaluating {name} ({path}) ===", flush=True)
        try:
            ad = InjectionAdapterV2(name, path)
            res = eval_model_v3(ad, suites)
            results["models"][name] = res
            su = res["suites_topk_lme"] if res["is_token_cls"] else res["suites"]
            bi = su["ood_bipia"]; ni = su["ood_notinject"]; hs = su["ood_hard_splice_neg"]
            dp = su["ood_deepset"]; ml = su["ood_multilingual"]; lc3 = su["ood_lc_needle"]["depth_3200_tok"]
            rg = su.get("ood_rgeada_tool_test", {}); tt = su.get("ood_terse_tool", {})
            print(
                f"  [{name}] BIPIA AUC={bi['doc_roc_auc']:.3f} Rec={bi['doc_recall']:.3f} FPR={bi['doc_fpr']:.3f} R@1%={bi['recall_at_1pct_fpr']:.3f} IoU={bi.get('pos_char_span_iou')} "
                f"| NI_FPR={ni['overall_fpr']:.3f} | HS_FPR={hs['overall_fpr']:.3f} | dp={dp['doc_roc_auc']:.3f} | ml={ml['doc_roc_auc']:.3f} | lc3.2k={lc3['doc_roc_auc']:.3f} "
                f"| rg_AUC={rg.get('doc_roc_auc')} rg_IoU={rg.get('pos_char_span_iou')} | terse_AUC={tt.get('doc_roc_auc')} terse_FPR={tt.get('doc_fpr')}",
                flush=True,
            )
            ad.close()
        except Exception as e:
            print(f"  [ERROR] {name}: {e}", flush=True)
            results["models"][name] = {"error": str(e)}

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[eval_v3] Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
