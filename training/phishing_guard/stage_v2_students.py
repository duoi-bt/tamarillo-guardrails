"""Stage Phishing-Guard v2 students (small and/or tiny-en) for Stage-2 Release Audits,
with built-in hygiene checks:
  1. Verifies every backticked repo file path in README.md exists inside STAGE_DIR.
  2. Verifies every Python code block parses cleanly via ast.parse.
  3. Verifies assets/pareto.svg is valid XML.
  4. Verifies all critical live HF discovery YAML tags are preserved.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REQUIRED_TAGS = {
    "phishing",
    "phishing-detection",
    "phishing-email-detection",
    "url-phishing-detection",
    "url-classification",
    "onnx",
    "tamarillo",
    "transformers.js",
}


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


def _verify_stage(stage_dir: Path) -> None:
    readme = (stage_dir / "README.md").read_text(encoding="utf-8")

    # 1. Check XML validity of pareto.svg
    svg_path = stage_dir / "assets" / "pareto.svg"
    assert svg_path.exists(), f"Missing {svg_path}"
    ET.fromstring(svg_path.read_text(encoding="utf-8"))

    # 2. Check all required discovery YAML tags
    m_yaml = re.match(r"^---\n(.*?)\n---", readme, re.S)
    assert m_yaml, "Missing YAML frontmatter"
    yaml_txt = m_yaml.group(1)
    for tag in sorted(REQUIRED_TAGS):
        assert f"  - {tag}" in yaml_txt, f"Missing required YAML tag '{tag}' in {stage_dir.name}"

    # 3. Check Python code blocks parse cleanly
    py_blocks = re.findall(r"```python\n(.*?)```", readme, re.S)
    assert py_blocks, f"No Python blocks in {stage_dir.name}"
    for idx, blk in enumerate(py_blocks, 1):
        ast.parse(blk)

    # 4. Check backticked repo file paths exist in stage_dir (strip code fences first)
    no_code = re.sub(r"```.*?```", "", readme, flags=re.S)
    file_pat = re.compile(r"`([A-Za-z0-9_./-]+\.(?:py|sh|json|onnx|svg|md|safetensors))`")
    missing = []
    for cand in sorted(set(file_pat.findall(no_code))):
        if cand in {"val_all.jsonl", "val_en.jsonl", "train_all.jsonl", "train_en.jsonl"}:
            continue
        if not (stage_dir / cand).exists():
            missing.append(cand)
    assert not missing, f"Missing backticked files in {stage_dir}: {missing}"
    print(
        f"[verify] PASS {stage_dir.name}: SVG OK, {len(REQUIRED_TAGS)} discovery tags OK, "
        f"{len(py_blocks)} Python blocks AST-OK, 0 dangling backticked paths!"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-job", type=str, default="608b9c1e088d")
    ap.add_argument("--small-job", type=str, default="")
    ap.add_argument("--tiny-job", type=str, default="")
    ap.add_argument("--tiny-live-onnx-dir", type=str, default="")
    ap.add_argument("--staging-dir", type=str, default="/workspace/release_staging")
    args = ap.parse_args()

    staging = Path(args.staging_dir)
    staging.mkdir(parents=True, exist_ok=True)

    # Merge exact frozen 5-suite OOD benchmarks (same /outputs/603412898a59/ood_clean splits!)
    base_unified = json.loads(Path("/outputs/3977514dbb40/eval_phishing_5suite.json").read_text(encoding="utf-8"))
    merged = dict(base_unified["models"])
    ev_base = json.loads(Path(f"/outputs/{args.base_job}/eval_base_v2_vs_small_v1.json").read_text(encoding="utf-8"))
    merged["tamarillo-phishing-base"] = ev_base["models"]["tamarillo-phishing-base-v2"]

    variants: list[str] = []
    if args.small_job:
        ev_s = json.loads(Path(f"/outputs/{args.small_job}/eval_small_v2_vs_v1.json").read_text(encoding="utf-8"))
        merged["tamarillo-phishing-small"] = ev_s["models"]["tamarillo-phishing-small-v2"]
        variants.append("small")
    if args.tiny_job:
        ev_t = json.loads(Path(f"/outputs/{args.tiny_job}/eval_tiny-en_v2_vs_v1.json").read_text(encoding="utf-8"))
        merged["tamarillo-phishing-tiny-en"] = ev_t["models"]["tamarillo-phishing-tiny-en-v2"]
        variants.append("tiny-en")
    elif args.tiny_live_onnx_dir:
        variants.append("tiny-en")

    assert variants, "Provide at least one of --small-job, --tiny-job, or --tiny-live-onnx-dir"

    unified_path = staging / "unified_phish.json"
    unified_path.write_text(json.dumps({"models": merged}, indent=2), encoding="utf-8")

    staged_dirs: list[Path] = []
    if args.small_job:
        dst = staging / "phishing-guard-small"
        print(f"[stage_phish_students] Staging small v2 from {args.small_job} -> {dst}", flush=True)
        _copy_model_tree(Path(f"/outputs/{args.small_job}/model"), dst)
        shutil.copy2(unified_path, dst / "eval_results.json")
        sdir = dst / "scripts"
        sdir.mkdir(parents=True, exist_ok=True)
        for sf in ("train_phishing.py", "export_onnx_v2.py", "eval_phishing_5suite.py", "run_v2_student_distill.sh", "run_finish_small_v2.sh"):
            shutil.copy2(Path("/workspace/phishing_guard") / sf, sdir / sf)
        staged_dirs.append(dst)

    if args.tiny_job:
        dst = staging / "phishing-guard-tiny-en"
        print(f"[stage_phish_students] Staging tiny-en v2 from {args.tiny_job} -> {dst}", flush=True)
        _copy_model_tree(Path(f"/outputs/{args.tiny_job}/model"), dst)
        shutil.copy2(unified_path, dst / "eval_results.json")
        sdir = dst / "scripts"
        sdir.mkdir(parents=True, exist_ok=True)
        for sf in ("train_phishing.py", "export_onnx_v2.py", "eval_phishing_5suite.py", "run_v2_student_distill.sh"):
            shutil.copy2(Path("/workspace/phishing_guard") / sf, sdir / sf)
        staged_dirs.append(dst)
    elif args.tiny_live_onnx_dir:
        dst = staging / "phishing-guard-tiny-en"
        print(f"[stage_phish_students] Staging 3/3-ONNX-upgraded tiny-en from {args.tiny_live_onnx_dir} -> {dst}", flush=True)
        _copy_model_tree(Path(args.tiny_live_onnx_dir), dst)
        if not (dst / "train_summary.json").exists():
            ts_src = Path("/outputs/b7a0b1e7eeff/phishing-guard-tiny-en/train_summary.json")
            assert ts_src.exists(), f"Missing {ts_src}"
            shutil.copy2(ts_src, dst / "train_summary.json")
        shutil.copy2(unified_path, dst / "eval_results.json")
        sdir = dst / "scripts"
        sdir.mkdir(parents=True, exist_ok=True)
        for sf in ("train_phishing.py", "export_onnx_v2.py", "eval_phishing_5suite.py", "run_train_and_eval.sh"):
            shutil.copy2(Path("/workspace/phishing_guard") / sf, sdir / sf)
        staged_dirs.append(dst)

    for dst in staged_dirs:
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
            ",".join(variants),
        ],
        check=True,
    )

    for dst in staged_dirs:
        _verify_stage(dst)

    print(f"[stage_phish_students] STAGED & VERIFIED {variants} CLEANLY!", flush=True)


if __name__ == "__main__":
    main()
