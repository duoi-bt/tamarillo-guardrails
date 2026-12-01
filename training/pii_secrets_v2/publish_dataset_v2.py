"""Publish Tamarillo/agent-pii-secrets-2026 — Open Apache-2.0 Exact-Span Agent PII & Secrets Corpus."""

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
    parser.add_argument("--repo-id", type=str, default="Tamarillo/agent-pii-secrets-2026")
    args = parser.parse_args()

    synth_dir = Path(args.synth_dir)
    qwen_p = synth_dir / "qwen3_agent_pii_train.jsonl"
    phi_p = synth_dir / "phi4_agent_pii_ood_test.jsonl"
    sum_p = synth_dir / "synth_pii_v2_summary.json"
    for p in (qwen_p, phi_p, sum_p):
        if not p.exists():
            raise FileNotFoundError(f"Missing required artifact: {p}")

    qwen_rows = _load_jsonl(qwen_p)
    phi_rows = _load_jsonl(phi_p)
    summary = json.loads(sum_p.read_text(encoding="utf-8"))

    q_cat = Counter(r["category"] for r in qwen_rows)
    p_cat = Counter(r["category"] for r in phi_rows)
    q_ent = Counter(sp["label"] for r in qwen_rows for sp in r.get("spans", []))
    q_lang = Counter(r.get("language", "en") for r in qwen_rows)

    readme = f"""---
license: apache-2.0
task_categories:
  - token-classification
language:
  - en
  - tr
  - de
  - fr
  - es
  - ja
tags:
  - pii
  - pii-detection
  - secret-detection
  - dlp
  - ai-agents
  - mcp
  - ner
  - synthetic
  - tamarillo
pretty_name: Tamarillo Agent PII & Developer Secrets Exact-Span Corpus 2026
size_categories:
  - 1K<n<10K
configs:
  - config_name: default
    data_files:
      - split: qwen3_train
        path: data/qwen3_train.jsonl
      - split: phi4_ood_test
        path: data/phi4_ood_test.jsonl
---

# Tamarillo/agent-pii-secrets-2026

An open, commercially permissive **Exact-Character-Span Agent PII, Clinical Narrative & Developer Secrets Corpus** covering 21 canonical PII/PHI/credential classes across MCP tool payloads, CI/CD & Kubernetes logs, HTTP/cURL traces, clinical intake notes, multilingual support tickets (`en`, `tr`, `de`, `fr`, `es`, `ja`), and adversarial hard negatives (git SHAs, Docker digests, UUIDs, `.env.example` placeholders, and non-DOB calendar dates).

Companion open corpus for [`Tamarillo/pii-secrets-guard`](https://huggingface.co/Tamarillo) v2 (`tiny-en`, `small`, `base`). All spans are constructed via **Exact-Span Placeholder Injection** (100% synthetic values, zero real personal data, zero LLM offset hallucination).

## Dataset Splits

| Split | Generator (License) | Total Docs | Multi-Entity PII/Secrets Docs | Adversarial Hard-Negative Docs (0 Entities) | Intended Use |
|---|---|---:|---:|---:|---|
| `qwen3_train` | `Qwen/Qwen3-8B` (Apache-2.0) | **{len(qwen_rows):,}** | {q_cat.get('agent_pii_secrets', 0):,} | {q_cat.get('hard_negative', 0):,} | Training + validation |
| `phi4_ood_test` | `microsoft/Phi-4-mini-instruct` (MIT) | **{len(phi_rows):,}** | {p_cat.get('agent_pii_secrets', 0):,} | {p_cat.get('hard_negative', 0):,} | Strictly unseen-generator OOD benchmark |

### Language & Entity Coverage (`qwen3_train`)

- **Languages:** {", ".join(f"`{k}` ({v:,})" for k, v in q_lang.most_common())}
- **Top Entities:** {", ".join(f"`{k}` ({v:,})" for k, v in q_ent.most_common(12))}

## Schema

Each JSONL row contains:
- `text` (`string`): Synthetic document, log trace, JSON payload, clinical note, or support ticket.
- `spans` (`list[dict]`): Exact character spans `[{{"start": int, "end": int, "label": str}}, ...]` across 21 canonical classes (`PERSON`, `EMAIL_ADDRESS`, `PHONE_NUMBER`, `STREET_ADDRESS`, `POSTAL_CODE`, `DATE_OF_BIRTH`, `SSN`, `GOVERNMENT_ID`, `PASSPORT`, `DRIVER_LICENSE`, `CREDIT_CARD`, `IBAN_CODE`, `BANK_ACCOUNT`, `MEDICAL_ID`, `USERNAME`, `IP_ADDRESS`, `PASSWORD`, `API_KEY`, `AUTH_TOKEN`, `DATABASE_URI`, `PRIVATE_KEY`). Empty `[]` for adversarial hard negatives.
- `source`, `generator`, `domain`, `language`, `category`: Provenance metadata.

## Quickstart

```python
from datasets import load_dataset

ds = load_dataset("Tamarillo/agent-pii-secrets-2026")
row = ds["phi4_ood_test"][0]
for sp in row["spans"]:
    print(sp["label"], "->", repr(row["text"][sp["start"]:sp["end"]]))
```

## License & Safety

- **`qwen3_train`** generated with [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) (Apache-2.0).
- **`phi4_ood_test`** generated with [`microsoft/Phi-4-mini-instruct`](https://huggingface.co/microsoft/Phi-4-mini-instruct) (MIT).
- Released under **Apache-2.0**. Contains 100% synthetic identifiers and fake credentials; zero real user data or live keys.
"""

    stage = Path("/tmp/stage_pii_ds_2026")
    (stage / "data").mkdir(parents=True, exist_ok=True)
    (stage / "README.md").write_text(readme, encoding="utf-8")
    (stage / "data" / "qwen3_train.jsonl").write_text(qwen_p.read_text(encoding="utf-8"), encoding="utf-8")
    (stage / "data" / "phi4_ood_test.jsonl").write_text(phi_p.read_text(encoding="utf-8"), encoding="utf-8")
    (stage / "synth_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", exist_ok=True)
    api.upload_folder(
        folder_path=str(stage),
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message="Publish Tamarillo/agent-pii-secrets-2026 (Qwen3-8B train + Phi-4-mini OOD exact-span corpus)",
    )
    print(f"[dataset] Published https://huggingface.co/datasets/{args.repo_id} successfully!", flush=True)


if __name__ == "__main__":
    main()
