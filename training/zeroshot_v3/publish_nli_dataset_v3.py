"""Publish Apache-2.0 Tamarillo/multilingual-nli-clause-entailment-2026 companion dataset to Hugging Face."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", type=str, required=True)
    parser.add_argument("--repo-id", type=str, default="Tamarillo/multilingual-nli-clause-entailment-2026")
    args = parser.parse_args()

    os.environ["HF_HOME"] = "/tmp/hf"
    os.environ["HF_XET_CACHE"] = "/tmp/hf/xet"

    src = Path(args.jsonl)
    rows = [json.loads(ln) for ln in src.open(encoding="utf-8") if ln.strip()]
    assert len(rows) >= 500, f"Too few rows: {len(rows)}"

    langs = sorted({r["language"] for r in rows})
    by_task = Counter(r["task_type"] for r in rows)
    by_lang = Counter(r["language"] for r in rows)
    n_pairs = sum(len(r["hypotheses"]) for r in rows)

    stage = Path("/tmp/ds_stage_nli_2026")
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    langs_yaml = "\n".join(f"  - {l}" for l in langs)
    lang_tbl = "\n".join(f"| `{k}` | {v:,} | {v*4:,} |" for k, v in by_lang.most_common())
    task_tbl = "\n".join(f"| `{k}` | {v:,} | {v*4:,} |" for k, v in by_task.most_common())

    readme = f"""---
license: apache-2.0
task_categories:
  - text-classification
  - zero-shot-classification
task_ids:
  - natural-language-inference
language:
{langs_yaml}
size_categories:
  - 1K<n<10K
tags:
  - nli
  - natural-language-inference
  - multilingual
  - clause-entailment
  - zero-shot
  - guardrails
  - synthetic
  - tamarillo
---

# {args.repo_id}

An open **Apache-2.0** 15-language grouped deductive NLI and long-document clause-entailment corpus generated with `Qwen/Qwen3-8B` (Apache-2.0) to train and evaluate multilingual zero-shot classifiers (`Tamarillo/zeroshot-policy-guard` v3).

Each row is a **4-way hard-negative group** (`{len(rows):,}` groups = **`{n_pairs:,}` `(premise, hypothesis)` pairs**):
- `hypotheses[0]` (`label = 0`): strictly entailed paraphrase
- `hypotheses[1]` (`label = 1`): plausible unverified neutral statement (*not mentioned*)
- `hypotheses[2]` (`label = 1`): factual/numeric/condition contradiction
- `hypotheses[3]` (`label = 1`): negation/quantifier/causal-reversal contradiction

## Split Breakdown

| Task Type | Groups | Pairs |
|---|---:|---:|
{task_tbl}

## Language Coverage ({len(langs)} Languages)

| Language | Groups | Pairs |
|---|---:|---:|
{lang_tbl}

## Usage

```python
from datasets import load_dataset
ds = load_dataset("{args.repo_id}", split="train")
print(ds[0])
```

## License & Provenance

Synthesized cleanly from scratch using `Qwen/Qwen3-8B` (Apache-2.0) with strict script verification and premise deduplication; zero overlap with `XNLI`, `ContractNLI`, `SIB-200`, `CLINC150`, `AG News`, or `Banking77`. Released under **Apache-2.0**.
"""
    (stage / "README.md").write_text(readme, encoding="utf-8")

    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", exist_ok=True, private=False)
    api.upload_folder(
        folder_path=str(stage),
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message=f"Publish {args.repo_id} ({len(rows):,} groups / {n_pairs:,} pairs across {len(langs)} languages, Apache-2.0)",
    )
    print(f"[ds] Published https://huggingface.co/datasets/{args.repo_id} ({len(rows):,} groups)")


if __name__ == "__main__":
    main()
