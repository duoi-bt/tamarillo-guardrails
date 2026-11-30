"""Publish Tamarillo/ai-text-forensics-2026 — Open Adversarial Humanizer & Diverse-Domain AI-Text Forensics Corpus.

Splits:
  - `qwen3_train`: ~3,200 Apache-2.0 `Qwen/Qwen3-8B` clean + 2nd-pass adversarial LLM-humanized/paraphrased pairs
    sharing `group_id` across 8 real-world domains (strictly excluding RAID OOD `recipes` & `poetry`).
  - `phi4_humanizer_ood_test`: ~600 MIT `microsoft/Phi-4-mini-instruct` strictly unseen clean + 2nd-pass adversarial
    humanized AI passages across disjoint prompts (never used in `ai-text-forensics-guard` v2 training!).
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synth-dir", type=str, required=True)
    parser.add_argument("--repo-id", type=str, default="Tamarillo/ai-text-forensics-2026")
    args = parser.parse_args()

    synth_dir = Path(args.synth_dir)
    qwen_p = synth_dir / "qwen3_forensics_train_v2.jsonl"
    phi_p = synth_dir / "phi4_humanizer_ood_ai.jsonl"
    sum_p = synth_dir / "synth_forensics_v2_summary.json"
    for p in (qwen_p, phi_p, sum_p):
        if not p.exists():
            raise FileNotFoundError(f"Missing required artifact: {p}")

    qwen_rows = _load_jsonl(qwen_p)
    phi_rows = _load_jsonl(phi_p)
    summary = json.loads(sum_p.read_text(encoding="utf-8"))

    q_atk = Counter(r["attack"] for r in qwen_rows)
    q_dom = Counter(r["domain"] for r in qwen_rows)
    p_atk = Counter(r["attack"] for r in phi_rows)
    n_groups = len({r["group_id"] for r in qwen_rows if r.get("group_id")})

    readme = f"""---
license: apache-2.0
task_categories:
  - text-classification
language:
  - en
tags:
  - ai-text-detection
  - ai-forensics
  - llm-humanizer
  - adversarial-paraphrase
  - synthetic
  - tamarillo
pretty_name: Tamarillo AI-Text Forensics & Adversarial Humanizer Corpus 2026
size_categories:
  - 1K<n<10K
configs:
  - config_name: default
    data_files:
      - split: qwen3_train
        path: data/qwen3_train.jsonl
      - split: phi4_humanizer_ood_test
        path: data/phi4_humanizer_ood_test.jsonl
---

# Tamarillo/ai-text-forensics-2026

An open, commercially permissive **2026 Adversarial LLM-Humanizer & Diverse-Domain AI-Text Forensics Corpus** built to train and benchmark modern AI-generated text detectors against **2nd-pass LLM humanizer / casual-rewriter evasion** across 8 real-world prose domains.

Companion open corpus for the [`Tamarillo/ai-text-forensics-guard`](https://huggingface.co/collections/Tamarillo) v2 model family (`tiny-en`, `small-en`, `base-en`).

## Dataset Structure & Splits

| Split | Generator (License) | Total Rows | Clean AI | 2nd-Pass Humanized AI | Paired `group_id` Groups | Intended Use |
|---|---|---:|---:|---:|---:|---|
| `qwen3_train` | `Qwen/Qwen3-8B` (Apache-2.0) | **{len(qwen_rows):,}** | {q_atk.get('none', 0):,} | {q_atk.get('llm_humanizer_paraphrase', 0):,} | {n_groups:,} | Training + paired clean-vs-humanized KL consistency |
| `phi4_humanizer_ood_test` | `microsoft/Phi-4-mini-instruct` (MIT) | **{len(phi_rows):,}** | {p_atk.get('none', 0):,} | {p_atk.get('llm_humanizer_paraphrase', 0):,} | — | Strictly disjoint unseen-generator OOD humanizer evaluation |

### Domain Distribution (`qwen3_train`)

All 8 domains are strictly disjoint from RAID's held-out `recipes` and `poetry` OOD domains:

{chr(10).join(f'- `{k}`: {v:,} rows' for k, v in sorted(q_dom.items()))}

## Schema

Each JSONL row contains:
- `text` (`string`): Generated passage (clean or 2nd-pass adversarially humanized/paraphrased).
- `label` (`int`): `1` (`ai_generated`). Pair with your own permissive human negatives (e.g., `OpenAssistant/oasst2`, `FiscalNote/billsum`, `yaful/MAGE` human split, `liamdugan/raid` human split) for binary classification.
- `source` (`string`): Split provenance (`qwen3_8b_clean_2026`, `qwen3_8b_humanized_2026`, `ood_phi4_clean_2026`, `ood_phi4_humanized_2026`).
- `generator` (`string`): Exact open-weights model ID (`Qwen/Qwen3-8B` or `microsoft/Phi-4-mini-instruct`).
- `domain` (`string`): Prose genre (`technical_tutorial`, `argumentative_essay`, `workplace_email_memo`, `product_review`, `narrative_fiction`, `business_analysis`, `howto_guide`, `scientific_explainer`).
- `attack` (`string`): `none` or `llm_humanizer_paraphrase`.
- `group_id` (`string`, present in `qwen3_train`): Shared identifier linking each clean AI draft with its 2nd-pass humanized counterpart for paired paraphrase-invariance consistency training.

## Quickstart

```python
from datasets import load_dataset

ds = load_dataset("Tamarillo/ai-text-forensics-2026")
print(ds["qwen3_train"][0])
print(ds["phi4_humanizer_ood_test"][0])
```

## License & Provenance

- **`qwen3_train`** is generated with [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) (Apache-2.0).
- **`phi4_humanizer_ood_test`** is generated with [`microsoft/Phi-4-mini-instruct`](https://huggingface.co/microsoft/Phi-4-mini-instruct) (MIT).
- Released under **Apache-2.0**. Contains 100% synthetic prose with zero personal data or copyrighted training scrapes.
"""

    stage = Path("/tmp/stage_forensics_ds_2026")
    (stage / "data").mkdir(parents=True, exist_ok=True)
    (stage / "README.md").write_text(readme, encoding="utf-8")
    (stage / "data" / "qwen3_train.jsonl").write_text(qwen_p.read_text(encoding="utf-8"), encoding="utf-8")
    (stage / "data" / "phi4_humanizer_ood_test.jsonl").write_text(phi_p.read_text(encoding="utf-8"), encoding="utf-8")
    (stage / "synth_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", exist_ok=True)
    api.upload_folder(
        folder_path=str(stage),
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message="Publish Tamarillo/ai-text-forensics-2026 (Qwen3-8B train + Phi-4-mini OOD humanizer test)",
    )
    print(f"[dataset] Published https://huggingface.co/datasets/{args.repo_id} successfully!", flush=True)


if __name__ == "__main__":
    main()
