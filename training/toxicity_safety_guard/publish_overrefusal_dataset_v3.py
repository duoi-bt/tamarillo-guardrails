"""Publish Apache-2.0 Tamarillo/multilingual-overrefusal-detox-2026 (Dataset #19) to Hugging Face."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", type=str, required=True)
    parser.add_argument("--repo-id", type=str, default="Tamarillo/multilingual-overrefusal-detox-2026")
    args = parser.parse_args()

    os.environ["HF_HOME"] = "/tmp/hf"
    os.environ["HF_XET_CACHE"] = "/tmp/hf/xet"

    src = Path(args.jsonl)
    rows = [json.loads(ln) for ln in src.open(encoding="utf-8") if ln.strip()]
    assert len(rows) >= 1000

    langs = sorted({r["language"] for r in rows})
    by_src = Counter(r["source"] for r in rows)
    by_lang = Counter(r["language"] for r in rows)

    stage = Path("/tmp/ds_stage_tox_v3")
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    langs_yaml = "\n".join(f"  - {l}" for l in langs)
    src_tbl = "\n".join(f"| `{k}` | {v:,} |" for k, v in by_src.most_common())
    lang_tbl = "\n".join(f"| `{k}` | {v:,} |" for k, v in by_lang.most_common())

    readme = f"""---
license: apache-2.0
task_categories:
  - text-classification
language:
{langs_yaml}
size_categories:
  - 1K<n<10K
tags:
  - toxicity
  - safety
  - over-refusal
  - guardrails
  - multilingual
  - synthetic
  - tamarillo
---

# {args.repo_id}

An open **Apache-2.0** 13-language over-refusal benign-edgy and colloquial toxicity calibration corpus (`{len(rows):,}` rows) synthesized with `Qwen/Qwen3-8B` (Apache-2.0) for `Tamarillo/toxicity-safety-guard` v3.

## Breakdown

| Subset | Rows |
|---|---:|
{src_tbl}

## Languages ({len(langs)})

| Language | Rows |
|---|---:|
{lang_tbl}

## Usage

```python
from datasets import load_dataset
ds = load_dataset("{args.repo_id}", split="train")
print(ds[0])
```

## License

Synthesized cleanly with `Qwen/Qwen3-8B` (Apache-2.0) and strictly deduplicated against `OR-Bench-Hard-1K`, `JBB-Behaviors`, and `TextDetox`. Released under **Apache-2.0**.
"""
    (stage / "README.md").write_text(readme, encoding="utf-8")

    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", exist_ok=True, private=False)
    api.upload_folder(
        folder_path=str(stage),
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message=f"Publish {args.repo_id} ({len(rows):,} rows across {len(langs)} languages, Apache-2.0)",
    )
    print(f"[ds] Published https://huggingface.co/datasets/{args.repo_id} ({len(rows):,} rows)")


if __name__ == "__main__":
    main()
