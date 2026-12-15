"""Stage Tamarillo/toxicity-safety-guard v3 (`small` and/or `base`) for Stage-2 Release Audits and HF upload."""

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
        if p.is_file() and p.name != "model_full_int8.onnx":
            shutil.copy2(p, dst_onnx / p.name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-job", type=str, required=True)
    parser.add_argument("--small-job", type=str, required=True)
    parser.add_argument("--variants", type=str, default="small,base")
    parser.add_argument("--staging-dir", type=str, default="/workspace/release_staging")
    args = parser.parse_args()

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    staging = Path(args.staging_dir)
    staging.mkdir(parents=True, exist_ok=True)

    # Merge frozen 11-model v2 unified eval (identical /outputs/06184227f626/prepared_data/eval_suites!) + v3 runs
    base_unified = json.loads(Path("/workspace/toxicity_safety_guard/unified_eval_v2.json").read_text(encoding="utf-8"))
    merged = dict(base_unified["models"])
    job_map = {"small": args.small_job, "base": args.base_job}
    for v in variants:
        ev_path = None
        for cand in (
            Path(f"/outputs/{job_map[v]}/eval_{v}_v3_2_vs_v2.json"),
            Path(f"/outputs/{job_map[v]}/eval_{v}_v3_1_vs_v2.json"),
            Path(f"/outputs/{job_map[v]}/eval_{v}_v3_vs_v2.json"),
        ):
            if cand.exists():
                ev_path = cand
                break
        assert ev_path is not None, f"Missing eval json for {v} in /outputs/{job_map[v]}"
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
        src_key = next(
            k for k in (f"tamarillo-v3_2-{v}", f"tamarillo-v3_1-{v}", f"tamarillo-v3-{v}") if k in ev["models"]
        )
        merged[f"tamarillo-v3-{v}"] = ev["models"][src_key]

    unified_path = staging / "unified_tox_v3.json"
    unified_path.write_text(json.dumps({"models": merged}, indent=2), encoding="utf-8")

    scripts_to_bundle = [
        Path("/workspace/toxicity_safety_guard/schema.py"),
        Path("/workspace/toxicity_safety_guard/synth_overrefusal_v3.py"),
        Path("/workspace/toxicity_safety_guard/build_cal_v3.py"),
        Path("/workspace/toxicity_safety_guard/train_v2.py"),
        Path("/workspace/toxicity_safety_guard/train_v3_born_again.py"),
        Path("/workspace/toxicity_safety_guard/run_v3_tox_born_again.sh"),
        Path("/workspace/toxicity_safety_guard/run_v3_1_decoupled_cal.sh"),
        Path("/workspace/toxicity_safety_guard/run_v3_1_gentle.sh"),
        Path("/workspace/toxicity_safety_guard/run_v3_2_pure_decouple.sh"),
        Path("/workspace/toxicity_safety_guard/export_onnx_v2.py"),
        Path("/workspace/toxicity_safety_guard/eval_suite_v2.py"),
    ]

    for v in variants:
        jid = job_map[v]
        src_dir = Path(f"/outputs/{jid}/model")
        dst = staging / f"toxicity-safety-guard-{v}"
        print(f"[stage_tox_v3] Staging {v}: {src_dir} -> {dst}", flush=True)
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
                "/workspace/toxicity_safety_guard/make_pareto_svg_v3.py",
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
            "/workspace/toxicity_safety_guard/build_model_cards_v3.py",
            "--staging-dir",
            str(staging),
            "--eval-json",
            str(unified_path),
            "--variants",
            ",".join(variants),
        ],
        check=True,
    )
    print(f"[stage_tox_v3] STAGED {variants} CLEANLY!", flush=True)


if __name__ == "__main__":
    main()
