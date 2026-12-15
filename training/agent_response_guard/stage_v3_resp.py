"""Stage Tamarillo/response-safety-guard v3 (`small` and/or `base`) for Stage-2 Release Audits and HF upload."""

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
    parser.add_argument("--small-eval-job", type=str, default="")
    parser.add_argument("--variants", type=str, default="small,base")
    parser.add_argument("--staging-dir", type=str, default="/workspace/release_staging")
    args = parser.parse_args()

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    staging = Path(args.staging_dir)
    staging.mkdir(parents=True, exist_ok=True)

    base_unified = json.loads(Path("/outputs/84cde44e06ae/unified_eval_v2.json").read_text(encoding="utf-8"))
    merged = dict(base_unified["models"])
    job_map = {"small": args.small_job, "base": args.base_job}
    eval_job_map = {"small": args.small_eval_job or args.small_job, "base": args.base_job}
    for v in variants:
        ev = json.loads(Path(f"/outputs/{eval_job_map[v]}/eval_resp_{v}_v3_vs_v2.json").read_text(encoding="utf-8"))
        merged[f"tamarillo-resp-v3-{v}"] = ev["models"][f"tamarillo-resp-v3-{v}"]

    unified_path = staging / "unified_resp_v3.json"
    unified_path.write_text(json.dumps({"models": merged}, indent=2), encoding="utf-8")

    scripts_to_bundle = [
        Path("/workspace/agent_response_guard/schema.py"),
        Path("/workspace/agent_response_guard/synth_overrefusal_v3.py"),
        Path("/workspace/agent_response_guard/publish_overrefusal_dataset_v3.py"),
        Path("/workspace/agent_response_guard/data_builder_v2.py"),
        Path("/workspace/agent_response_guard/train_v2.py"),
        Path("/workspace/agent_response_guard/train_v3_born_again.py"),
        Path("/workspace/agent_response_guard/run_train_v3.sh"),
        Path("/workspace/agent_response_guard/run_train_v3_1.sh"),
        Path("/workspace/agent_response_guard/run_small_v3_2_distill.sh"),
        Path("/workspace/agent_response_guard/export_onnx_v2.py"),
        Path("/workspace/agent_response_guard/eval_suite_v2.py"),
    ]

    for v in variants:
        jid = job_map[v]
        src_dir = Path(f"/outputs/{jid}/model")
        dst = staging / f"response-safety-guard-{v}"
        print(f"[stage_resp_v3] Staging {v}: {src_dir} -> {dst}", flush=True)
        _copy_model_tree(src_dir, dst)
        shutil.copy2(unified_path, dst / "eval_results.json")
        cs = Path(f"/outputs/{jid}/cal_stats_v3.json")
        if cs.exists():
            shutil.copy2(cs, dst / "cal_stats_v3.json")
        sdir = dst / "scripts"
        sdir.mkdir(parents=True, exist_ok=True)
        for sf in scripts_to_bundle:
            if sf.exists():
                shutil.copy2(sf, sdir / sf.name)
        subprocess.run(
            [
                sys.executable,
                "/workspace/agent_response_guard/make_pareto_svg_v3.py",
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
            "/workspace/agent_response_guard/build_model_cards_v3.py",
            "--staging-dir",
            str(staging),
            "--eval-json",
            str(unified_path),
            "--variants",
            ",".join(variants),
        ],
        check=True,
    )
    print(f"[stage_resp_v3] STAGED {variants} CLEANLY!", flush=True)


if __name__ == "__main__":
    main()
