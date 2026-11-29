"""Stage Tamarillo/zeroshot-policy-guard-{tiny-en,small,base} v2 for Stage-2 Release Audits and in-place HF upload."""

from __future__ import annotations

import argparse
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
        if p.is_file():
            shutil.copy2(p, dst_onnx / p.name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-job", type=str, required=True)
    parser.add_argument("--small-job", type=str, required=True)
    parser.add_argument("--tiny-job", type=str, required=True)
    parser.add_argument("--eval-job", type=str, required=True)
    parser.add_argument("--only", type=str, default="tiny-en,small,base")
    parser.add_argument("--staging-dir", type=str, default="/workspace/release_staging")
    args = parser.parse_args()

    staging = Path(args.staging_dir)
    staging.mkdir(parents=True, exist_ok=True)

    eval_json = Path(f"/outputs/{args.eval_job}/unified_eval_v2.json")
    wanted = [x.strip() for x in args.only.split(",") if x.strip()]
    job_map = {"tiny-en": args.tiny_job, "small": args.small_job, "base": args.base_job}

    scripts_to_bundle = [
        Path("/workspace/zeroshot_policy_guard/schema.py"),
        Path("/workspace/zeroshot_policy_guard/synth_zeroshot_v2.py"),
        Path("/workspace/zeroshot_policy_guard/data_builder_v2.py"),
        Path("/workspace/zeroshot_policy_guard/train_v2.py"),
        Path("/workspace/zeroshot_policy_guard/export_onnx_v2.py"),
        Path("/workspace/zeroshot_policy_guard/eval_suite_v2.py"),
    ]

    for variant in wanted:
        jid = job_map[variant]
        src_dir = Path(f"/outputs/{jid}/model")
        dst = staging / f"zeroshot-policy-guard-{variant}"
        print(f"[stage_zs_v2] Staging {variant}: {src_dir} -> {dst}", flush=True)
        _copy_model_tree(src_dir, dst)
        shutil.copy2(eval_json, dst / "eval_results.json")
        ds_stats = Path(f"/outputs/{jid}/dataset_stats.json")
        if ds_stats.exists():
            shutil.copy2(ds_stats, dst / "dataset_stats.json")
        sdir = dst / "scripts"
        sdir.mkdir(parents=True, exist_ok=True)
        for sf in scripts_to_bundle:
            if sf.exists():
                shutil.copy2(sf, sdir / sf.name)
        subprocess.run(
            [
                sys.executable,
                "/workspace/zeroshot_policy_guard/make_pareto_svg_v2.py",
                "--eval-json",
                str(eval_json),
                "--out-svg",
                str(dst / "assets" / "pareto.svg"),
            ],
            check=True,
        )

    subprocess.run(
        [
            sys.executable,
            "/workspace/zeroshot_policy_guard/build_model_cards_v2.py",
            "--staging-dir",
            str(staging),
            "--eval-json",
            str(eval_json),
            "--only",
            args.only,
        ],
        check=True,
    )
    print("[stage_zs_v2] STAGING COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
