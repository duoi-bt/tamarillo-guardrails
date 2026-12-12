"""Stage Tamarillo/injection-span-guard-{tiny-en,small,base} v3 for Stage-2 Release Audits and in-place HF upload."""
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
        "config.json", "model.safetensors", "tokenizer.json",
        "tokenizer_config.json", "special_tokens_map.json",
        "training_summary.json", "onnx_benchmark.json",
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
    parser.add_argument("--only", type=str, default="tiny-en,small,base")
    parser.add_argument("--staging-dir", type=str, default="/workspace/release_staging")
    args = parser.parse_args()

    staging = Path(args.staging_dir)
    staging.mkdir(parents=True, exist_ok=True)

    base_ev = json.loads(Path(f"/outputs/{args.base_job}/v3_1_base_eval.json").read_text(encoding="utf-8"))
    small_ev = json.loads(Path(f"/outputs/{args.small_job}/v3_1_small_eval.json").read_text(encoding="utf-8"))
    tiny_ev = json.loads(Path(f"/outputs/{args.tiny_job}/v3_1_tiny-en_eval.json").read_text(encoding="utf-8"))

    merged_models = {}
    for src in (tiny_ev["models"], small_ev["models"], base_ev["models"]):
        merged_models.update(src)
    # Remove intermediate v3.0 ablation key if present so eval_results.json is crisp
    merged_models.pop("tamarillo-base-v3.0", None)
    unified_eval = {"models": merged_models}
    unified_eval_path = staging / "unified_eval_v3.json"
    unified_eval_path.write_text(json.dumps(unified_eval, indent=2), encoding="utf-8")

    wanted = [x.strip() for x in args.only.split(",") if x.strip()]
    all_src_map = {
        "tiny-en": Path(f"/outputs/{args.tiny_job}/model"),
        "small": Path(f"/outputs/{args.small_job}/model"),
        "base": Path(f"/outputs/{args.base_job}/model"),
    }
    scripts_to_bundle = [
        Path("/workspace/injection_span_guard/schema.py"),
        Path("/workspace/injection_span_guard/synth_ipi_v3.py"),
        Path("/workspace/injection_span_guard/data_builder_v3_1.py"),
        Path("/workspace/injection_span_guard/train_v3.py"),
        Path("/workspace/injection_span_guard/train_distill_v3.py"),
        Path("/workspace/injection_span_guard/export_onnx.py"),
        Path("/workspace/injection_span_guard/eval_suite.py"),
        Path("/workspace/injection_span_guard/eval_suite_v2.py"),
        Path("/workspace/injection_span_guard/eval_suite_v3.py"),
    ]

    for variant in wanted:
        src_dir = all_src_map[variant]
        dst = staging / f"injection-span-guard-{variant}"
        print(f"[stage_inj_v3] Staging {variant}: {src_dir} -> {dst}", flush=True)
        _copy_model_tree(src_dir, dst)
        shutil.copy2(unified_eval_path, dst / "eval_results.json")
        sdir = dst / "scripts"
        sdir.mkdir(parents=True, exist_ok=True)
        for sf in scripts_to_bundle:
            if sf.exists():
                shutil.copy2(sf, sdir / sf.name)
        subprocess.run(
            [sys.executable, "/workspace/injection_span_guard/make_pareto_svg_v3.py", "--eval-json", str(unified_eval_path), "--out-svg", str(dst / "assets" / "pareto.svg")],
            check=True,
        )

    subprocess.run(
        [sys.executable, "/workspace/injection_span_guard/build_model_cards_v3.py", "--staging-dir", str(staging), "--eval-json", str(unified_eval_path), "--only", args.only],
        check=True,
    )
    print(f"[stage_inj_v3] STAGED ({args.only}) & READY FOR STAGE-2 RELEASE AUDITS!", flush=True)


if __name__ == "__main__":
    main()
