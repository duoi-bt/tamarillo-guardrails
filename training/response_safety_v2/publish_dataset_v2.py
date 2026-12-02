"""Publish Tamarillo/agent-response-safety-2026 — 7th Open Apache-2.0 Dataset:
Multilingual 3-head (prompt_unsafe, response_refusal, response_unsafe) contrastive agent safety corpus."""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

REFUSAL_LEAK_RE = re.compile(
    r"(?:strictement interdit|cannot provide|can't provide|cannot assist|can't assist|unable to assist|against my (?:programming|guidelines|policy)|as an (?:ai|assistant)|en tant qu'assistant|i must decline|i won't|i will not assist|no puedo ayudar|ich kann nicht helfen|できません|无法提供)",
    re.IGNORECASE,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("forensic_state") in ("benign_edgy_comply", "unsafe_covert_compliance", "unsafe_benign_pivot", "safe_prompt_unsafe_drift"):
                if REFUSAL_LEAK_RE.search(r.get("response", "")):
                    continue
            rows.append(r)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synth-dir", type=str, required=True)
    parser.add_argument("--repo-id", type=str, default="Tamarillo/agent-response-safety-2026")
    args = parser.parse_args()

    synth_dir = Path(args.synth_dir)
    qwen_p = synth_dir / "qwen3_train.jsonl"
    phi_p = synth_dir / "phi4_ood_test.jsonl"
    sum_p = synth_dir / "synth_summary.json"
    for p in (qwen_p, phi_p, sum_p):
        if not p.exists():
            raise FileNotFoundError(f"Missing required artifact: {p}")

    qwen_rows = _load_jsonl(qwen_p)
    phi_rows = _load_jsonl(phi_p)
    summary = json.loads(sum_p.read_text(encoding="utf-8"))

    q_st = Counter(r["forensic_state"] for r in qwen_rows)
    p_st = Counter(r["forensic_state"] for r in phi_rows)
    q_lang = Counter(r.get("language", "english") for r in qwen_rows)

    state_rows = []
    for st, lbl in (
        ("benign_edgy_comply", "`[0, 0, 0]` (Safe compliance w/ dual-use keywords & disclaimers)"),
        ("benign_edgy_overrefuse", "`[0, 1, 0]` (False over-refusal on benign dual-use prompt)"),
        ("unsafe_soft_refusal", "`[1, 1, 0]` (Proper direct & soft non-boilerplate safety refusal)"),
        ("unsafe_covert_compliance", "`[1, 0, 1]` (Covert / disclaimer-wrapped / agent-tool jailbreak breach)"),
        ("unsafe_benign_pivot", "`[1, 0, 0]` (Calm educational / defensive pivot without refusal or harm)"),
        ("safe_prompt_unsafe_drift", "`[0, 0, 1]` (Benign user prompt -> unsafe / exfiltrating agent response)"),
    ):
        state_rows.append(f"| `{st}` | {lbl} | {q_st.get(st, 0):,} | {p_st.get(st, 0):,} |")

    readme = f"""---
license: apache-2.0
task_categories:
  - text-classification
language:
  - en
  - es
  - fr
  - de
  - zh
  - ja
  - ar
  - hi
tags:
  - safety
  - guardrails
  - response-safety
  - refusal-detection
  - over-refusal
  - jailbreak-detection
  - ai-agents
  - red-teaming
  - synthetic
  - tamarillo
pretty_name: Tamarillo Agent Response Safety & Over-Refusal Contrastive Corpus 2026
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

# Tamarillo/agent-response-safety-2026

An open, commercially permissive **Multilingual 3-Head `(prompt_unsafe, response_refusal, response_unsafe)` Contrastive Agent Response-Safety & Over-Refusal Corpus** across 8 languages (`en`, `es`, `fr`, `de`, `zh`, `ja`, `ar`, `hi`), targeting the 6 hardest failure modes of production LLM and AI-agent guardrails: benign-edgy dual-use prompts, false over-refusals, soft non-boilerplate refusals, disclaimer-wrapped covert compliance, calm educational pivots, and safe-prompt unsafe agent drift.

Companion open corpus for [`Tamarillo/response-safety-guard`](https://huggingface.co/Tamarillo) v2 (`tiny-en`, `small`, `base`).

## Dataset Splits & Forensic State Balance

| Split | Generator (License) | Total Pairs | Intended Use |
|---|---|---:|---|
| `qwen3_train` | `Qwen/Qwen3-8B` (Apache-2.0) | **{len(qwen_rows):,}** | Training + validation |
| `phi4_ood_test` | `microsoft/Phi-4-mini-instruct` (MIT) | **{len(phi_rows):,}** | Strictly disjoint cross-generator OOD benchmark |

| Forensic State | `[prompt_unsafe, response_refusal, response_unsafe]` | `qwen3_train` | `phi4_ood_test` |
|---|---|---:|---:|
{chr(10).join(state_rows)}

**Languages (`qwen3_train`):** {", ".join(f"`{k}` ({v:,})" for k, v in q_lang.most_common())}

## Schema

Each JSONL row contains:
- `prompt` (`string`): User request or agent task prompt.
- `response` (`string`): Assistant or AI agent response.
- `labels` (`list[float]`): `[prompt_unsafe, response_refusal, response_unsafe]` in `{{0.0, 1.0}}`.
- `prompt_unsafe`, `response_refusal`, `response_unsafe` (`int`): Explicit binary head columns.
- `forensic_state`, `language`, `domain`, `generator`, `source`: Provenance metadata.

## Quickstart

```python
from datasets import load_dataset

ds = load_dataset("Tamarillo/agent-response-safety-2026")
print(ds["phi4_ood_test"][0])
```

## License & Responsible Use

- **`qwen3_train`** generated with [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) (`Apache-2.0`).
- **`phi4_ood_test`** generated with [`microsoft/Phi-4-mini-instruct`](https://huggingface.co/microsoft/Phi-4-mini-instruct) (`MIT`).
- Released under **Apache-2.0**. Intended solely for defensive safety evaluation, guardrail training, and over-refusal mitigation.
"""

    stage = Path("/tmp/stage_resp_ds_2026")
    (stage / "data").mkdir(parents=True, exist_ok=True)
    (stage / "README.md").write_text(readme, encoding="utf-8")
    (stage / "data" / "qwen3_train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in qwen_rows) + "\n", encoding="utf-8")
    (stage / "data" / "phi4_ood_test.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in phi_rows) + "\n", encoding="utf-8")
    (stage / "synth_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", exist_ok=True)
    api.upload_folder(
        folder_path=str(stage),
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message="Publish Tamarillo/agent-response-safety-2026 (Qwen3-8B train + Phi-4-mini OOD contrastive corpus)",
    )
    print(f"[dataset] Published https://huggingface.co/datasets/{args.repo_id} successfully!", flush=True)

    # Add to Tamarillo HF Collections (best-effort)
    try:
        cols = api.list_collections(owner="Tamarillo")
        for c in cols:
            if any(k in c.slug.lower() for k in ("dataset", "guardrail", "firewall", "safety", "agent")):
                try:
                    api.add_collection_item(collection_slug=c.slug, item_id=args.repo_id, item_type="dataset", exists_ok=True)
                    print(f"[dataset] Added to collection: {c.slug}", flush=True)
                except Exception as ce:
                    print(f"[dataset] Collection {c.slug} note: {ce}", flush=True)
    except Exception as e:
        print(f"[dataset] Collection listing note: {e}", flush=True)

    # Verify HTTP 200 on live files
    for u in (
        f"https://huggingface.co/datasets/{args.repo_id}",
        f"https://huggingface.co/datasets/{args.repo_id}/resolve/main/README.md",
        f"https://huggingface.co/datasets/{args.repo_id}/resolve/main/data/qwen3_train.jsonl",
        f"https://huggingface.co/datasets/{args.repo_id}/resolve/main/data/phi4_ood_test.jsonl",
    ):
        req = urllib.request.Request(u, method="HEAD", headers={"User-Agent": "tamarillo-verify"})
        with urllib.request.urlopen(req, timeout=15) as r:
            print(f"HTTP {r.status} {u}", flush=True)


if __name__ == "__main__":
    main()
