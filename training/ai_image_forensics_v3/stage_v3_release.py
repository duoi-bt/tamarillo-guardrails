#!/usr/bin/env python3
"""Stage `Tamarillo/ai-image-forensics-guard-{small,base}` v3 releases (`small` 92.9M Effort-SVD+FKD 224px
from 018e2a0f5464 & `base` 316.3M Effort-SVD SigLIP2-L-384 from 79da91ba949e), merging unified 6-suite eval JSON,
generating Pareto SVG, bundling reproducible v3 scripts, and building Stage-2-audit-ready README.md!
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "train_image_effort_v3.py",
    "train_image_effort_fkd_v3.py",
    "train_image_v2.py",
    "prepare_v2_manifests.py",
    "export_image_onnx.py",
    "eval_image_suite.py",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--small-job", type=str, default="018e2a0f5464")
    ap.add_argument("--base-onnx-job", type=str, default="0cb6c50397a5")
    ap.add_argument("--base-eval-job", type=str, default="d28321c96c55")
    ap.add_argument("--staging-dir", type=str, default="/workspace/release_staging")
    args = ap.parse_args()

    staging = Path(args.staging_dir)
    staging.mkdir(parents=True, exist_ok=True)
    src_scripts = Path("/workspace/ai_image_forensics")

    # Merge unified_image_eval_v2.json + v3 small & v3 base!
    unified = json.loads((src_scripts / "unified_image_eval_v2.json").read_text(encoding="utf-8"))
    ev_small = json.loads(Path(f"/outputs/{args.small_job}/eval_small_v3.json").read_text(encoding="utf-8"))["models"]["tamarillo-small-v3"]
    ev_base = json.loads(Path(f"/outputs/{args.base_eval_job}/eval_effort_large.json").read_text(encoding="utf-8"))["models"]["effort-siglip2-large-384"]
    unified["models"]["tamarillo-v3-small"] = ev_small
    unified["models"]["tamarillo-v3-base"] = ev_base

    unified_path = staging / "unified_image_eval_v3.json"
    unified_path.write_text(json.dumps(unified, indent=2), encoding="utf-8")

    srcs = {
        "small": Path(f"/outputs/{args.small_job}/model_small_v3"),
        "base": Path(f"/outputs/{args.base_onnx_job}/model_base_v3"),
    }

    for variant, src in srcs.items():
        dst = staging / f"ai-image-forensics-guard-{variant}"
        if dst.exists():
            shutil.rmtree(dst)
        print(f"[stage_img_v3] Copying {variant}: {src} -> {dst}", flush=True)
        shutil.copytree(src, dst)
        (dst / "eval_results.json").write_text(json.dumps(unified, indent=2), encoding="utf-8")

        sc_dst = dst / "scripts"
        sc_dst.mkdir(parents=True, exist_ok=True)
        for fn in SCRIPTS:
            shutil.copy2(src_scripts / fn, sc_dst / fn)

        subprocess.run(
            [
                sys.executable,
                str(src_scripts / "make_pareto_svg_v3.py"),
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
            str(src_scripts / "build_model_cards_v3.py"),
            "--staging-dir",
            str(staging),
            "--eval-json",
            str(unified_path),
        ],
        check=True,
    )
    print("[stage_img_v3] DONE staging small & base v3!")


if __name__ == "__main__":
    main()
