#!/usr/bin/env python3
"""Stage the 2-repo v2 release (Tamarillo/refusal-guard-{tiny-en,small}) from finish job outputs,
generating assets/pareto.svg, bundling reproducible v2 scripts, and building Stage-2-audit-ready README.md!
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "schema.py",
    "synth_refusal_v3.py",
    "data_builder_v2.py",
    "data_builder_v3.py",
    "train_v2.py",
    "train_fkd_v3.py",
    "export_onnx_v2.py",
    "eval_suite.py",
    "eval_suite_v3.py",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id", type=str, required=True)
    parser.add_argument("--staging-dir", type=str, default="/workspace/release_staging")
    args = parser.parse_args()

    staging = Path(args.staging_dir)
    staging.mkdir(parents=True, exist_ok=True)
    src_scripts = Path("/workspace/refusal_guard")
    job_dir = Path(f"/outputs/{args.job_id}")

    unified_path = job_dir / "unified_eval_refusal_v3.json"
    eval_data = json.loads(unified_path.read_text(encoding="utf-8"))

    for variant in ("tiny-en", "small"):
        src = job_dir / variant
        dst = staging / f"refusal-guard-{variant}"
        if dst.exists():
            shutil.rmtree(dst)
        print(f"[stage_refusal_v2] Copying {variant}: {src} -> {dst}", flush=True)
        shutil.copytree(src, dst)
        (dst / "eval_results.json").write_text(json.dumps(eval_data, indent=2), encoding="utf-8")

        stats_src = job_dir / ("dataset_stats_en.json" if variant == "tiny-en" else "dataset_stats_multi.json")
        shutil.copy2(stats_src, dst / "dataset_stats.json")

        sc_dst = dst / "scripts"
        sc_dst.mkdir(parents=True, exist_ok=True)
        for fn in SCRIPTS:
            shutil.copy2(src_scripts / fn, sc_dst / fn)

        subprocess.run(
            [
                sys.executable,
                str(src_scripts / "make_pareto_svg_v2.py"),
                "--eval-json",
                str(unified_path),
                "--out-svg",
                str(dst / "assets/pareto.svg"),
            ],
            check=True,
        )

    subprocess.run(
        [
            sys.executable,
            str(src_scripts / "build_model_cards_v2.py"),
            "--staging-dir",
            str(staging),
            "--eval-json",
            str(unified_path),
        ],
        check=True,
    )
    print("[stage_refusal_v2] DONE staging tiny-en & small v2!")


if __name__ == "__main__":
    main()
