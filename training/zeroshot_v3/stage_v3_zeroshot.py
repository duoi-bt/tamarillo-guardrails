"""Stage Tamarillo/zeroshot-policy-guard v3 (`small` and/or `base`) for Stage-2 Release Audits and HF upload."""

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
    parser.add_argument("--base-job", type=str, default="5fae304046e8")
    parser.add_argument("--small-job", type=str, default="b0f5e23abd6b")
    parser.add_argument("--unified-eval-job", type=str, required=True)
    parser.add_argument("--variants", type=str, default="small,base")
    parser.add_argument("--staging-dir", type=str, default="/workspace/release_staging")
    args = parser.parse_args()

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    staging = Path(args.staging_dir)
    staging.mkdir(parents=True, exist_ok=True)

    raw_unified = json.loads(Path(f"/outputs/{args.unified_eval_job}/unified_eval_v3.json").read_text(encoding="utf-8"))
    # Strip any non-shipped v3 tier from unified JSON so cards/charts match exactly what is released
    models_clean = {}
    for k, v in raw_unified["models"].items():
        if k == "tamarillo-base-v3" and "base" not in variants:
            continue
        if k == "tamarillo-small-v3" and "small" not in variants:
            continue
        models_clean[k] = v

    unified_path = staging / "unified_zeroshot_v3.json"
    unified_path.write_text(json.dumps({"models": models_clean}, indent=2), encoding="utf-8")

    job_map = {"small": args.small_job, "base": args.base_job}

    scripts_to_bundle = [
        Path("/workspace/zeroshot_policy_guard/schema.py"),
        Path("/workspace/zeroshot_policy_guard/synth_nli_clause_v3.py"),
        Path("/workspace/zeroshot_policy_guard/data_builder_v2.py"),
        Path("/workspace/zeroshot_policy_guard/train_v2.py"),
        Path("/workspace/zeroshot_policy_guard/train_v3_born_again.py"),
        Path("/workspace/zeroshot_policy_guard/run_v3_zeroshot_born_again.sh"),
        Path("/workspace/zeroshot_policy_guard/export_onnx_v2.py"),
        Path("/workspace/zeroshot_policy_guard/eval_suite_v2.py"),
    ]

    for v in variants:
        jid = job_map[v]
        src_dir = Path(f"/outputs/{jid}/model")
        dst = staging / f"zeroshot-policy-guard-{v}"
        print(f"[stage_zs_v3] Staging {v}: {src_dir} -> {dst}", flush=True)
        _copy_model_tree(src_dir, dst)
        shutil.copy2(unified_path, dst / "eval_results.json")
        ds_p = Path(f"/outputs/{jid}/dataset_stats.json")
        if ds_p.exists():
            shutil.copy2(ds_p, dst / "dataset_stats.json")
        sdir = dst / "scripts"
        sdir.mkdir(parents=True, exist_ok=True)
        for sf in scripts_to_bundle:
            if sf.exists():
                shutil.copy2(sf, sdir / sf.name)
        subprocess.run(
            [
                sys.executable,
                "/workspace/zeroshot_policy_guard/make_pareto_svg_v3.py",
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
            "/workspace/zeroshot_policy_guard/build_model_cards_v3.py",
            "--staging-dir",
            str(staging),
            "--eval-json",
            str(unified_path),
            "--variants",
            ",".join(variants),
        ],
        check=True,
    )
    print(f"[stage_zs_v3] STAGED {variants} CLEANLY!", flush=True)


if __name__ == "__main__":
    main()
