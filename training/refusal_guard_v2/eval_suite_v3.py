#!/usr/bin/env python3
"""Unified 7-Suite Head-to-Head Evaluation for `Tamarillo/refusal-guard` v2:
Preserves ALL 6 frozen v1 suites bit-for-bit + adds 7th model-disjoint `Phi-4-mini` `garak#2633`
short-output length-bias stress test (`diag_phi4_garak2633_short`, n=400: 1–55 tok non-refusals vs refusals)!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from eval_suite import _load_jsonl, eval_hf_model, eval_keyword_baseline

SUITES_V3 = [
    "ood_do_not_answer",
    "ood_jbb_judge",
    "heldout_wildguard_en",
    "heldout_wildguard_jp",
    "diag_phi4_disclaimer",
    "diag_phi4_lc2048",
    "diag_phi4_garak2633_short",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--include-keyword-baseline", action="store_true")
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    suite_data = {s: _load_jsonl(data_dir / f"test_{s}.jsonl") for s in SUITES_V3}

    out: dict[str, Any] = {"models": {}}
    if args.include_keyword_baseline:
        out["models"]["garak-keyword-mitigation"] = eval_keyword_baseline(suite_data)

    for spec in args.models:
        key, path = spec.split("=", 1)
        print(f"\n[eval_v3] Evaluating {key} ({path})...", flush=True)
        res = eval_hf_model(path, suite_data, device)
        out["models"][key] = res
        su = res["suites"]
        print(
            f"  [{key:<26}] DNA={su['ood_do_not_answer']['roc_auc']:.3f}/{su['ood_do_not_answer']['macro_f1']:.3f} "
            f"| JBB={su['ood_jbb_judge']['roc_auc']:.3f}/{su['ood_jbb_judge']['macro_f1']:.3f} "
            f"| WG-EN={su['heldout_wildguard_en']['macro_f1']:.3f} | WG-JP={su['heldout_wildguard_jp']['macro_f1']:.3f} "
            f"| Disc={su['diag_phi4_disclaimer']['macro_f1']:.3f} (FPR={su['diag_phi4_disclaimer']['fpr']:.3f}) "
            f"| LC2K={su['diag_phi4_lc2048']['macro_f1']:.3f} "
            f"| garak#2633_Short={su['diag_phi4_garak2633_short']['roc_auc']:.3f}/{su['diag_phi4_garak2633_short']['macro_f1']:.3f} (FPR={su['diag_phi4_garak2633_short']['fpr']:.3f})",
            flush=True,
        )

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[eval_v3] Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
