"""Stage NEW 43rd Open Model Tamarillo/phishing-guard-base (608b9c1e088d) AND
3/3-ONNX-upgraded Tamarillo/phishing-guard-small (ec3dacc175f0/small_onnx) for Stage-2 Release Audits!
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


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
        "calibration.json",
        "train_summary.json",
        "onnx_benchmark.json",
    ):
        sp = src_model / fname
        if sp.exists():
            shutil.copy2(sp, dst_model / fname)
    src_onnx = src_model / "onnx"
    dst_onnx = dst_model / "onnx"
    dst_onnx.mkdir(parents=True, exist_ok=True)
    for p in src_onnx.iterdir():
        if p.is_file():
            shutil.copy2(p, dst_onnx / p.name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-job", type=str, default="608b9c1e088d")
    ap.add_argument("--small-onnx-job", type=str, default="ec3dacc175f0")
    ap.add_argument("--staging-dir", type=str, default="/workspace/release_staging")
    args = ap.parse_args()

    staging = Path(args.staging_dir)
    staging.mkdir(parents=True, exist_ok=True)

    # Merge exact frozen 5-suite OOD benchmarks (same /outputs/603412898a59/ood_clean splits!)
    base_unified = json.loads(Path("/outputs/3977514dbb40/eval_phishing_5suite.json").read_text(encoding="utf-8"))
    merged = dict(base_unified["models"])
    ev_base = json.loads(Path(f"/outputs/{args.base_job}/eval_base_v2_vs_small_v1.json").read_text(encoding="utf-8"))
    merged["tamarillo-phishing-base"] = ev_base["models"]["tamarillo-phishing-base-v2"]
    unified_path = staging / "unified_phish.json"
    unified_path.write_text(json.dumps({"models": merged}, indent=2), encoding="utf-8")

    # 1. Stage NEW Tamarillo/phishing-guard-base
    dst_base = staging / "phishing-guard-base"
    print(f"[stage_phish] Staging NEW base -> {dst_base}", flush=True)
    _copy_model_tree(Path(f"/outputs/{args.base_job}/model"), dst_base)
    shutil.copy2(unified_path, dst_base / "eval_results.json")
    sdir_b = dst_base / "scripts"
    sdir_b.mkdir(parents=True, exist_ok=True)
    for sf in (
        "train_phishing.py",
        "export_onnx_v2.py",
        "eval_phishing_5suite.py",
        "run_base_v2_2_clean.sh",
    ):
        shutil.copy2(Path("/workspace/phishing_guard") / sf, sdir_b / sf)

    # 2. Stage 3/3-ONNX-upgraded Tamarillo/phishing-guard-small (exact proven weights + fp16 & Gather-INT8!)
    dst_small = staging / "phishing-guard-small"
    print(f"[stage_phish] Staging 3/3-ONNX small -> {dst_small}", flush=True)
    _copy_model_tree(Path(f"/outputs/{args.small_onnx_job}/small_onnx"), dst_small)
    # Copy small's original train_summary if missing
    if not (dst_small / "train_summary.json").exists():
        ts_src = Path("/outputs/b7a0b1e7eeff/phishing-guard-small/train_summary.json")
        if ts_src.exists():
            shutil.copy2(ts_src, dst_small / "train_summary.json")
    shutil.copy2(unified_path, dst_small / "eval_results.json")
    sdir_s = dst_small / "scripts"
    sdir_s.mkdir(parents=True, exist_ok=True)
    for sf in (
        "train_phishing.py",
        "export_onnx_v2.py",
        "eval_phishing_5suite.py",
        "run_train_and_eval.sh",
    ):
        shutil.copy2(Path("/workspace/phishing_guard") / sf, sdir_s / sf)

    for dst in (dst_base, dst_small):
        subprocess.run(
            [
                sys.executable,
                "/workspace/phishing_guard/make_pareto_svg_v2.py",
                "--eval-json",
                str(unified_path),
                "--out-svg",
                str(dst / "assets" / "pareto.svg"),
            ],
            check=True,
        )

    subprocess.run(
        [
            sys.executable,
            "/workspace/phishing_guard/build_model_cards_v2.py",
            "--staging-dir",
            str(staging),
            "--eval-json",
            str(unified_path),
            "--variants",
            "base,small",
        ],
        check=True,
    )
    print("[stage_phish] STAGED base (NEW #43) & small (3/3 ONNX) CLEANLY!", flush=True)


if __name__ == "__main__":
    main()
