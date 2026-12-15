"""Upload Stage-2-PASS-audited Tamarillo/toxicity-safety-guard v3 models + updated Space to Hugging Face."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--staging-dir", type=str, default="/workspace/release_staging")
    parser.add_argument("--space-dir", type=str, default="/workspace/toxicity_safety_guard/space_demo")
    parser.add_argument("--variants", type=str, required=True)
    parser.add_argument("--update-space", action="store_true")
    args = parser.parse_args()

    os.environ["HF_HOME"] = "/tmp/hf"
    os.environ["HF_XET_CACHE"] = "/tmp/hf/xet"

    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    whoami = api.whoami()
    print(f"[hf] Authenticated as {whoami.get('name')}")

    staging = Path(args.staging_dir)
    for variant in [v.strip() for v in args.variants.split(",") if v.strip()]:
        repo_id = f"Tamarillo/toxicity-safety-guard-{variant}"
        local_dir = staging / f"toxicity-safety-guard-{variant}"
        assert local_dir.exists() and (local_dir / "README.md").exists(), f"Missing staged dir: {local_dir}"

        delete_patterns = []
        for onnx_f in ("onnx/model_fp16.onnx", "onnx/model_quantized.onnx"):
            if not (local_dir / onnx_f).exists():
                delete_patterns.append(onnx_f)

        print(f"\n[hf] Uploading {repo_id} (delete_patterns={delete_patterns}) ...", flush=True)
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
        api.upload_folder(
            folder_path=str(local_dir),
            repo_id=repo_id,
            repo_type="model",
            delete_patterns=delete_patterns or None,
            commit_message=f"Release {repo_id} v3 (Born-Again Dual-Teacher + Crisp Hard-Negative Exclusion slashing OR-Bench-Hard-1K FPR, Apache-2.0, parity-verified ONNX)",
        )
        print(f"[hf] Uploaded https://huggingface.co/{repo_id}", flush=True)

    if args.update_space:
        space_id = "Tamarillo/toxicity-safety-guard-demo"
        space_dir = Path(args.space_dir)
        print(f"\n[hf] Updating static Space {space_id} ...", flush=True)
        api.create_repo(repo_id=space_id, repo_type="space", space_sdk="static", exist_ok=True, private=False)
        api.upload_folder(
            folder_path=str(space_dir),
            repo_id=space_id,
            repo_type="space",
            commit_message="Update toxicity-safety-guard-demo Space for v3 low-FPR multilingual models",
        )
        print(f"[hf] Uploaded https://huggingface.co/spaces/{space_id}", flush=True)


if __name__ == "__main__":
    main()
