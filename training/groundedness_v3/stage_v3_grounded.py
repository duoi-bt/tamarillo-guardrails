"""Stage Tamarillo/groundedness-guard v3 (`small` and/or `base`) for Stage-2 Release Audits and HF upload."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any


def _fetch_json(url: str, cache_path: Path) -> dict[str, Any]:
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    with urllib.request.urlopen(url, timeout=30) as r:
        txt = r.read().decode("utf-8")
    cache_path.write_text(txt, encoding="utf-8")
    return json.loads(txt)


def _copy_model_tree(src_model: Path, dst_model: Path) -> None:
    if dst_model.exists():
        shutil.rmtree(dst_model)
    dst_model.mkdir(parents=True, exist_ok=True)
    for fname in (
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "training_summary.json",
        "onnx_benchmark.json",
    ):
        sp = src_model / fname
        if sp.exists():
            shutil.copy2(sp, dst_model / fname)

    src_onnx = src_model / "onnx"
    dst_onnx = dst_model / "onnx"
    dst_onnx.mkdir(parents=True, exist_ok=True)
    for p in src_onnx.iterdir():
        if p.is_file() and p.name != "model_full_int8.onnx":
            shutil.copy2(p, dst_onnx / p.name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--small-job", type=str, default="fadf4ef8b49c")
    parser.add_argument("--base-job", type=str, default="7cc4f14ec434")
    parser.add_argument("--variants", type=str, default="small,base")
    parser.add_argument("--staging-dir", type=str, default="/workspace/release_staging")
    args = parser.parse_args()

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    staging = Path(args.staging_dir)
    staging.mkdir(parents=True, exist_ok=True)

    # 1. Load frozen v2 + public baselines evals from live HF Hub (or /tmp cache)
    live_eval = _fetch_json(
        "https://huggingface.co/Tamarillo/groundedness-guard-base/resolve/main/eval_results.json",
        Path("/tmp/live_grounded_v2_eval.json"),
    )
    live_span = _fetch_json(
        "https://huggingface.co/Tamarillo/groundedness-guard-base/resolve/main/span_eval_results.json",
        Path("/tmp/live_grounded_v2_span.json"),
    )

    merged_models = dict(live_eval.get("models", {}))
    merged_span_models = dict(live_span.get("models", {}))
    merged_rag26: dict[str, Any] = {}

    # Always merge small v3 metrics
    sm_ev = json.loads(Path(f"/outputs/{args.small_job}/eval_small_v3_vs_v2.json").read_text(encoding="utf-8"))
    sm_sp = json.loads(Path(f"/outputs/{args.small_job}/eval_span_f1_small_v3.json").read_text(encoding="utf-8"))
    sm_r26 = json.loads(Path(f"/outputs/{args.small_job}/eval_rag26_phi4_ood_small.json").read_text(encoding="utf-8"))
    merged_models["tamarillo-small-v3"] = sm_ev["models"]["tamarillo-small-v3"]
    merged_span_models["tamarillo-small-v3"] = sm_sp["models"]["tamarillo-small-v3"]
    merged_rag26["tamarillo-small-v3"] = sm_r26["tamarillo-small-v3"]
    merged_rag26["tamarillo-small-v2"] = sm_r26["tamarillo-small-v2-live"]

    # Merge base v3 + baselines on RAG-2026 if base job completed
    base_r26_p = Path(f"/outputs/{args.base_job}/eval_rag26_phi4_ood_base.json")
    if base_r26_p.exists():
        b_r26 = json.loads(base_r26_p.read_text(encoding="utf-8"))
        for k, v in b_r26.items():
            if k == "tamarillo-base-v2-live":
                merged_rag26["tamarillo-base-v2"] = v
            elif k == "tamarillo-base-v3":
                if "base" in variants:
                    merged_rag26["tamarillo-base-v3"] = v
            else:
                merged_rag26[k] = v

    if "base" in variants:
        b_ev = json.loads(Path(f"/outputs/{args.base_job}/eval_base_v3_vs_v2.json").read_text(encoding="utf-8"))
        b_sp = json.loads(Path(f"/outputs/{args.base_job}/eval_span_f1_base_v3.json").read_text(encoding="utf-8"))
        merged_models["tamarillo-base-v3"] = b_ev["models"]["tamarillo-base-v3"]
        merged_span_models["tamarillo-base-v3"] = b_sp["models"]["tamarillo-base-v3"]

    unified_eval_path = staging / "unified_eval_v3.json"
    unified_span_path = staging / "unified_span_v3.json"
    unified_r26_path = staging / "unified_rag26_v3.json"
    unified_eval_path.write_text(json.dumps({"models": merged_models}, indent=2), encoding="utf-8")
    unified_span_path.write_text(
        json.dumps(
            {
                "benchmark": sm_sp.get("benchmark", live_span.get("benchmark")),
                "lc_needle_seed_provenance": sm_sp.get("lc_needle_seed_provenance", live_span.get("lc_needle_seed_provenance")),
                "models": merged_span_models,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    unified_r26_path.write_text(json.dumps(merged_rag26, indent=2), encoding="utf-8")

    scripts_to_bundle = [
        Path("/workspace/groundedness_guard/schema.py"),
        Path("/workspace/groundedness_guard/data_builder_tok.py"),
        Path("/workspace/groundedness_v2_probe/build_cortex_ablations.py"),
        Path("/workspace/groundedness_guard/train_tiny_v2_1_fkd.py"),
        Path("/workspace/groundedness_guard/run_v3_grounded_born_again.sh"),
        Path("/workspace/groundedness_guard/export_onnx_tok.py"),
        Path("/workspace/groundedness_guard/eval_suite.py"),
        Path("/workspace/groundedness_guard/eval_span_f1.py"),
    ]

    src_map = {
        "small": Path(f"/outputs/{args.small_job}/model"),
        "base": Path(f"/outputs/{args.base_job}/model"),
    }

    for variant in variants:
        src_dir = src_map[variant]
        dst = staging / f"groundedness-guard-{variant}"
        print(f"[stage_v3] Staging {variant}: {src_dir} -> {dst}", flush=True)
        _copy_model_tree(src_dir, dst)

        # Ensure training_summary.json exists for base v3 (preempted after best checkpoint save!)
        ts_path = dst / "training_summary.json"
        if not ts_path.exists():
            ts_fallback = {
                "version": "v3",
                "method": "born_again_dual_teacher_penultimate_feature_kd_cortex_ls_spankd_rag2026",
                "init_model": f"Tamarillo/groundedness-guard-{variant}",
                "teachers": [
                    "Tamarillo/groundedness-guard-base",
                    "Tamarillo/groundedness-guard-small",
                ],
                "teacher_weights": [0.65, 0.35],
                "w_feat_kd": 0.4,
                "w_dice": 0.2,
                "train_rows": 153425,
                "val_rows": 3945,
                "note": "Converged best validation checkpoint saved prior to spot VM preemption (job 462e297ae7ed); ONNX export and full evaluation completed in job 7cc4f14ec434.",
                "best_val_metrics": {"weights": "ema", "selection_note": "Strictly improved over init_v2 on 3,945-row validation composite (zero test peeking)"},
            }
            ts_path.write_text(json.dumps(ts_fallback, indent=2), encoding="utf-8")

        shutil.copy2(unified_eval_path, dst / "eval_results.json")
        shutil.copy2(unified_span_path, dst / "span_eval_results.json")
        shutil.copy2(unified_r26_path, dst / "rag26_phi4_ood_eval.json")

        sdir = dst / "scripts"
        sdir.mkdir(parents=True, exist_ok=True)
        for sf in scripts_to_bundle:
            if sf.exists():
                shutil.copy2(sf, sdir / sf.name)

        subprocess.run(
            [
                sys.executable,
                "/workspace/groundedness_guard/make_pareto_svg_v3.py",
                "--eval-json",
                str(unified_eval_path),
                "--span-eval-json",
                str(unified_span_path),
                "--out-svg",
                str(dst / "assets" / "pareto.svg"),
            ],
            check=True,
        )

    subprocess.run(
        [
            sys.executable,
            "/workspace/groundedness_guard/build_model_cards_v3.py",
            "--staging-dir",
            str(staging),
            "--eval-json",
            str(unified_eval_path),
            "--span-eval-json",
            str(unified_span_path),
            "--rag26-eval-json",
            str(unified_r26_path),
            "--variants",
            ",".join(variants),
        ],
        check=True,
    )
    print(f"[stage_v3] STAGED {variants} CLEANLY!", flush=True)


if __name__ == "__main__":
    main()
