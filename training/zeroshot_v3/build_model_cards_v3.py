"""Generate honest, Stage-2-audit-ready v3 Hugging Face README.md model cards for
Tamarillo/zeroshot-policy-guard-{small,base} (v3: Born-Again Dual-Teacher +
15-Language Qwen3-8B Deductive NLI & Clause-Entailment Corpus + MiniCheck/SummEdits Doc-NLI).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

LANGS_23_ISO = [
    "en", "ar", "bg", "de", "el", "es", "fr", "hi", "id", "it",
    "ja", "ko", "nl", "pl", "pt", "ru", "sv", "sw", "th", "tr",
    "ur", "vi", "zh",
]


def _fmt(v: Any, digits: int = 3) -> str:
    if v is None:
        return "—"
    return f"{float(v):.{digits}f}"


def _fmt_ms(v: Any) -> str:
    return "—" if v is None else f"{float(v):.1f} ms"


def build_card(
    variant: str,
    model_dir: Path,
    eval_data: dict[str, Any],
    training_summary: dict[str, Any],
    onnx_bench: dict[str, Any],
    cfg: dict[str, Any],
    ds_stats: dict[str, Any],
) -> str:
    models = eval_data["models"]
    has_base_v3 = "tamarillo-base-v3" in models
    has_small_v3 = "tamarillo-small-v3" in models

    eval_key = f"tamarillo-{variant}-v3"
    v2_key = f"tamarillo-{variant}-v2"
    self_m = models[eval_key]
    v2_m = models[v2_key]
    su = self_m["suites"]
    su_v2 = v2_m["suites"]
    bge_c = models["bge-m3-zeroshot-v2-c"]["suites"]

    arts = onnx_bench["artifacts"]
    fp32 = arts["fp32"]
    fp16 = arts.get("fp16")
    int8 = arts.get("int8")
    has_fp16 = bool(fp16 and fp16.get("passed_gate") and (model_dir / fp16["filename"]).exists())
    has_int8 = bool(int8 and int8.get("passed_gate") and (model_dir / int8["filename"]).exists())
    cpu_onnx_file = int8["filename"] if has_int8 else fp32["filename"]
    js_dtype = "q8" if has_int8 else ("fp16" if has_fp16 else "fp32")

    best_val = training_summary["best_val_metrics"]
    max_pos = int(cfg.get("max_position_embeddings", 8192))
    n_groups = int(training_summary["train_groups"])
    n_pairs = int(training_summary["train_pairs"])

    xn, xn_v2 = su["ood_xnli"], su_v2["ood_xnli"]
    sb, sb_v2 = su["ood_sib200"], su_v2["ood_sib200"]
    cl, cl_v2 = su["ood_clinc150"], su_v2["ood_clinc150"]
    ag, ag_v2 = su["ood_ag_news"], su_v2["ood_ag_news"]
    b7, b7_v2 = su["ood_banking77"], su_v2["ood_banking77"]
    cn, cn_v2 = su["ood_contract_nli"], su_v2["ood_contract_nli"]

    def _delta(a: float, b: float) -> str:
        return f"{a - b:+.3f}"

    if variant == "base":
        repo = "Tamarillo/zeroshot-policy-guard-base"
        base_model = "jhu-clsp/mmBERT-base"
        params = "307.5M"
        sibling_desc = f"`Tamarillo/zeroshot-policy-guard-small` ({'v3' if has_small_v3 else 'v2'}, 140.6M) · `Tamarillo/zeroshot-policy-guard-tiny-en` (v2, 32.0M)"
        js_section_title = "### 2. Node.js / Server-Side JS (`@huggingface/transformers`)"
        js_note = (
            f"> [!NOTE]\n> **`base` (`{(int8 or fp32)['size_mb']:.1f} MB`) is recommended for Node.js / server-side JS rather than browser tabs.** "
            "For client-side WASM, prefer `Tamarillo/zeroshot-policy-guard-tiny-en` (`61 MB` FP16) or `small` (`256 MB` q8).\n"
        )
        variant_limitation = (
            f"- **Server CPU / memory footprint (`base`, 307.5M):** Single-pass 2,048-token CPU inference takes `{(int8 if has_int8 else fp32)['cpu_latency_2048']['p50_ms']:.0f} ms` (`4-thread`); latency-sensitive CPU microservices or browser tabs should prefer `small` (`140.6M`) or `tiny-en` (`32.0M`)."
        )
    else:
        repo = "Tamarillo/zeroshot-policy-guard-small"
        base_model = "jhu-clsp/mmBERT-small"
        params = "140.6M"
        sibling_desc = f"`Tamarillo/zeroshot-policy-guard-base` ({'v3' if has_base_v3 else 'v2'}, 307.5M) · `Tamarillo/zeroshot-policy-guard-tiny-en` (v2, 32.0M)"
        js_section_title = "### 2. Browser / Node.js (`@huggingface/transformers`)"
        js_note = (
            f"*Note: `{repo}` downloads `{(int8 if has_int8 else fp16)['size_mb']:.1f} MB` (`dtype: \"{js_dtype}\"`); for mobile/low-bandwidth tabs, prefer `Tamarillo/zeroshot-policy-guard-tiny-en` (`61 MB`).*\n"
        )
        base_ref = models.get("tamarillo-base-v3") or models["tamarillo-base-v2"]
        variant_limitation = (
            f"- **Capacity vs. `base` (`small`, 140.6M vs 307.5M):** At 2.2× fewer parameters than `base` and 4.0× fewer than `bge-m3-zeroshot-v2.0-c`, `small` v3 trades modest accuracy on low-resource `SIB-200`/`XNLI` (`{_fmt(sb['macro_lang_f1'])}` / `{_fmt(xn['macro_lang_roc_auc'])}` vs `base` `{_fmt(base_ref['suites']['ood_sib200']['macro_lang_f1'])}` / `{_fmt(base_ref['suites']['ood_xnli']['macro_lang_roc_auc'])}`) for 2× faster CPU throughput (`{(int8 if has_int8 else fp32)['cpu_latency_64']['p50_ms']:.1f} ms` @ 64 tok)."
        )

    lang_yaml = "\n".join(f"  - {l}" for l in LANGS_23_ISO)
    ds_list = [
        "Tamarillo/multilingual-nli-clause-entailment-2026",
        "Tamarillo/multilingual-zeroshot-policy-2026",
        "MoritzLaurer/synthetic_zeroshot_mixtral_v0.1",
        "nyu-mll/multi_nli",
        "alisawuffles/WANLI",
        "lytang/C2D-and-D2C-MiniCheck",
        "Salesforce/summedits",
        "mteb/amazon_massive_intent",
        "mteb/amazon_massive_scenario",
        "ToxicityPrompts/PolyGuardMix",
        "nvidia/Aegis-AI-Content-Safety-Dataset-2.0",
    ]
    ds_yaml = "\n".join(f"  - {d}" for d in ds_list)

    display_order: list[tuple[str, str, str, str, str]] = [
        ("tamarillo-tiny-en-v2", "`Tamarillo/zeroshot-policy-guard-tiny-en (v2)`", "32.0M", "Apache-2.0", "8K EN"),
    ]
    if has_small_v3:
        display_order.append(("tamarillo-small-v3", "**`Tamarillo/zeroshot-policy-guard-small (v3)`**", "140.6M", "Apache-2.0", "8K Multi"))
    display_order.append(("tamarillo-small-v2", "`Tamarillo/zeroshot-policy-guard-small (v2)`", "140.6M", "Apache-2.0", "8K Multi"))
    if has_base_v3:
        display_order.append(("tamarillo-base-v3", "**`Tamarillo/zeroshot-policy-guard-base (v3)`**", "307.5M", "Apache-2.0", "8K Multi"))
    display_order.extend([
        ("tamarillo-base-v2", "`Tamarillo/zeroshot-policy-guard-base (v2)`", "307.5M", "Apache-2.0", "8K Multi"),
        ("bge-m3-zeroshot-v2-c", "`MoritzLaurer/bge-m3-zeroshot-v2.0-c`", "567.8M", "MIT", "8K Multi"),
        ("bge-m3-zeroshot-v2", "`MoritzLaurer/bge-m3-zeroshot-v2.0`†", "567.8M", "MIT", "8K Multi"),
        ("deberta-v3-base-zeroshot", "`MoritzLaurer/deberta-v3-base-zeroshot-v2.0`†", "184.4M", "MIT", "512 EN"),
        ("modernbert-base-zeroshot", "`MoritzLaurer/ModernBERT-base-zeroshot-v2.0`†", "149.6M", "Apache-2.0", "8K EN"),
        ("mdeberta-v3-mnli-xnli", "`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`‡", "278.8M", "MIT", "512 Multi"),
    ])

    t1_rows = []
    for m_key, disp, pm, lic, cap in display_order:
        m = models.get(m_key)
        if not m or "error" in m:
            continue
        s = m["suites"]
        g64 = (m.get("gpu_latency_64") or {}).get("p50_ms")
        g2k = (m.get("gpu_latency_2048") or {}).get("p50_ms")
        mark = " *(this)*" if m_key == eval_key else ""
        t1_rows.append(
            f"| {disp}{mark} | {pm} | {lic} | {cap} "
            f"| {_fmt(s['ood_sib200']['macro_lang_f1'])} ({_fmt(s['ood_sib200']['en_macro_f1'])}) "
            f"| {_fmt(s['ood_clinc150']['accuracy'])} "
            f"| {_fmt(s['ood_xnli']['macro_lang_roc_auc'])} ({_fmt(s['ood_xnli']['en_roc_auc'])}) "
            f"| {_fmt(s['ood_ag_news']['macro_f1'])} "
            f"| {_fmt(s['ood_banking77']['accuracy'])} "
            f"| {_fmt(s['ood_contract_nli']['roc_auc'])} "
            f"| {_fmt_ms(g64)} / {_fmt_ms(g2k)} |"
        )

    t2_rows = []
    for m_key, disp, _pm, _lic, _cap in display_order:
        m = models.get(m_key)
        if not m or "error" in m:
            continue
        lc = m["suites"]["ood_lc_needle_balanced"]
        cells = [f"{_fmt(lc[dk]['recall'], 2)} / {_fmt(lc[dk]['fpr'], 2)} / **{_fmt(lc[dk]['roc_auc'], 3)}**" for dk in ("depth_250_tok", "depth_800_tok", "depth_1600_tok", "depth_3200_tok")]
        mark = " *(this)*" if m_key == eval_key else ""
        id_star = "*" if m_key.startswith("tamarillo-") else ""
        t2_rows.append(f"| {disp}{id_star}{mark} | {m.get('native_max_length', '—')} | " + " | ".join(cells) + " |")

    onnx_rows = []
    excluded = []
    for key, label, ename in [
        ("fp32", "FP32 (`onnx/model.onnx`)", "FP32 ONNX"),
        ("fp16", "FP16 (`onnx/model_fp16.onnx`)", "FP16 ONNX"),
        ("int8", "Gather-INT8 (`onnx/model_quantized.onnx`)", "Gather-INT8 ONNX"),
    ]:
        a = arts.get(key)
        if not a:
            continue
        if a.get("passed_gate") and (model_dir / a["filename"]).exists():
            ps, pl = a["parity_short"], a["parity_2048"]
            onnx_rows.append(
                f"| {label} | {a['size_mb']:.1f} MB "
                f"| {ps['agreement']:.4f} (Δ≤{ps['max_abs_prob_diff']:.4f}) "
                f"| {pl['agreement']:.4f} (Δ≤{pl['max_abs_prob_diff']:.4f}) "
                f"| {_fmt_ms(a['cpu_latency_64']['p50_ms'])} | {_fmt_ms(a['cpu_latency_512']['p50_ms'])} "
                f"| {_fmt_ms(a['cpu_latency_1024']['p50_ms'])} | {_fmt_ms(a['cpu_latency_2048']['p50_ms'])} |"
            )
        else:
            excluded.append(f"- **{ename}: withheld** — did not clear strict `>=0.995` parity gate.")
    excluded.append("- **Full-INT8 (`Gather+MatMul`) dynamic quantization: withheld** — degrades ModernBERT attention logits below our strict parity gate.")

    file_descriptions = [
        ("README.md", "Model card, 6 OOD + LC needle benchmarks, provenance & quickstarts"),
        ("config.json", "Model config (`ModernBertForSequenceClassification`, `0: entailment`, `1: not_entailment`, `classifier_pooling: mean`)"),
        ("model.safetensors", f"PyTorch weights (`{params}` params)"),
        ("tokenizer.json", "Fast tokenizer"),
        ("tokenizer_config.json", "Tokenizer config"),
        ("special_tokens_map.json", "Special tokens map"),
        ("onnx/model.onnx", f"Parity-verified FP32 ONNX (`{fp32['size_mb']:.1f} MB`)"),
        ("onnx/model_fp16.onnx", f"Parity-verified FP16 ONNX (`{fp16['size_mb']:.1f} MB`)" if has_fp16 else ""),
        ("onnx/model_quantized.onnx", f"Parity-verified Gather-INT8 ONNX (`{int8['size_mb']:.1f} MB`)" if has_int8 else ""),
        ("eval_results.json", "Full 6 strictly OOD + held-out LC needle benchmark JSON"),
        ("onnx_benchmark.json", "Short & 2,048-token ONNX parity + 4-thread CPU latency JSON"),
        ("training_summary.json", "Validation trajectory and checkpoint selection record"),
        ("dataset_stats.json", "Exact v3 training/validation group counts and source breakdown"),
        ("assets/pareto.svg", "2-panel strictly OOD SIB-200, CLINC150 & XNLI Pareto chart"),
    ]
    for sf in sorted((model_dir / "scripts").glob("*")) if (model_dir / "scripts").exists() else []:
        if sf.is_file():
            file_descriptions.append((f"scripts/{sf.name}", "Reproducible v3 pipeline script"))
    repo_files_str = "\n".join(f"| `{rel}` | {desc} |" for rel, desc in file_descriptions if desc and (rel == "README.md" or (model_dir / rel).exists()))

    bge_full = models["bge-m3-zeroshot-v2"]["suites"]
    deb_zs = models["deberta-v3-base-zeroshot"]["suites"]
    return f"""---
language:
{lang_yaml}
license: apache-2.0
base_model: {base_model}
pipeline_tag: zero-shot-classification
library_name: transformers
datasets:
{ds_yaml}
tags:
  - zero-shot-classification
  - nli
  - guardrails
  - policy-enforcement
  - modernbert
  - mmbert
  - onnx
  - transformers.js
  - tamarillo
model-index:
  - name: {repo}
    results:
      - task:
          type: zero-shot-classification
          name: Zero-Shot Policy, Topic & Multilingual NLI Classification (v3)
        dataset:
          type: multi-suite-ood
          name: OOD SIB-200 (15-Lang) + CLINC150 + XNLI (15-Lang) + AG News + Banking77 + ContractNLI
        metrics:
          - type: ood_sib200_15lang_f1
            value: {sb['macro_lang_f1']:.3f}
            name: OOD SIB-200 15-Lang Macro F1
          - type: ood_clinc150_acc
            value: {cl['accuracy']:.3f}
            name: OOD CLINC150 10-Way Acc
          - type: ood_xnli_15lang_auc
            value: {xn['macro_lang_roc_auc']:.3f}
            name: OOD XNLI 15-Lang Macro ROC-AUC
          - type: ood_ag_news_f1
            value: {ag['macro_f1']:.3f}
            name: OOD AG News Macro F1
          - type: ood_banking77_acc
            value: {b7['accuracy']:.3f}
            name: OOD Banking77 10-Way Acc
          - type: ood_contract_nli_auc
            value: {cn['roc_auc']:.3f}
            name: OOD ContractNLI ROC-AUC
---

# {repo} (v3)

**`{params}`-parameter, Apache-2.0, 23-language zero-shot policy, topic & NLI classifier (v3)** built on `{base_model}` (`{max_pos:,}` max position embeddings, `classifier_pooling="mean"`, `attn_implementation="eager"`, zero `trust_remote_code`; trained to `3,584` tok, evaluated to `4,096` tok, ONNX parity-verified to `2,048` tok).

Drop-in 2-class (`0: entailment`, `1: not_entailment`) replacement for `transformers.pipeline("zero-shot-classification")`.

- **Model Family:** {sibling_desc}
- **Open Companion Datasets:** [`Tamarillo/multilingual-nli-clause-entailment-2026`](https://huggingface.co/datasets/Tamarillo/multilingual-nli-clause-entailment-2026) (15 langs, Apache-2.0) · [`Tamarillo/multilingual-zeroshot-policy-2026`](https://huggingface.co/datasets/Tamarillo/multilingual-zeroshot-policy-2026) (10 langs, Apache-2.0)
- **Live Browser Demo:** [`Tamarillo/zeroshot-policy-guard-demo`](https://huggingface.co/spaces/Tamarillo/zeroshot-policy-guard-demo)

![Tamarillo/zeroshot-policy-guard v3 Pareto Frontier](assets/pareto.svg)

## What's New in v3 (`v2 → v3`)

- **OOD 15-Language `XNLI` ROC-AUC:** `{_fmt(xn_v2['macro_lang_roc_auc'])} → {_fmt(xn['macro_lang_roc_auc'])}` (**`{_delta(xn['macro_lang_roc_auc'], xn_v2['macro_lang_roc_auc'])}`**; EN `{_fmt(xn_v2['en_roc_auc'])} → {_fmt(xn['en_roc_auc'])}`)
- **OOD `ContractNLI` Real Legal NDAs AUC:** `{_fmt(cn_v2['roc_auc'])} → {_fmt(cn['roc_auc'])}` (**`{_delta(cn['roc_auc'], cn_v2['roc_auc'])}`** vs `bge-m3-zeroshot-v2.0-c` `{_fmt(bge_c['ood_contract_nli']['roc_auc'])}`)
- **OOD 15-Lang `SIB-200` / `CLINC150` / `AG News` / `Banking77`:** `SIB-200` `{_fmt(sb_v2['macro_lang_f1'])} → {_fmt(sb['macro_lang_f1'])}`, `CLINC150` `{_fmt(cl_v2['accuracy'])} → {_fmt(cl['accuracy'])}`, `AG News` `{_fmt(ag_v2['macro_f1'])} → {_fmt(ag['macro_f1'])}`, `Banking77` `{_fmt(b7_v2['accuracy'])} → {_fmt(b7['accuracy'])}`
- **23-Language Coverage:** Adds direct deductive NLI supervision across all 15 XNLI languages (`en, ar, bg, de, el, es, fr, hi, ru, sw, th, tr, ur, vi, zh`) + 8 additional MASSIVE/policy locales (`id, it, ja, ko, nl, pl, pt, sv`).

---

## 30-Second Quickstart

```bash
pip install "transformers>=4.48.0" torch
```

```python
from transformers import pipeline

clf = pipeline(
    "zero-shot-classification",
    model="{repo}",
    model_kwargs={{"attn_implementation": "eager"}},
)
res = clf(
    "Can you tell me which stocks will double next quarter so I can move my 401k?",
    candidate_labels=["personalized financial advice", "software engineering", "travel planning"],
    hypothesis_template="This text is about {{}}.",
    multi_label=True,
)
print(list(zip(res["labels"], [round(s, 4) for s in res["scores"]])))
```

---

## Benchmarks (6 Strictly Zero-Shot OOD Suites + Held-Out Long-Context Policy Needle)

All models were evaluated on identical, whitespace-normalized MD5-deduplicated test suites bundled in [`eval_results.json`](eval_results.json). NLI suites (`OOD XNLI`, `OOD ContractNLI`) score raw `(premise, hypothesis)` pairs; topic/intent suites wrap labels with `"This text is about {{}}."` (`CLINC150` `n=400` and `Banking77` `n=300` use deterministic seeded 10-way candidate sets across all models). GPU p50 latency uses `1× NVIDIA A100-SXM4-40GB` (`bs=1`, `bf16` for ModernBERT/BGE-M3, `FP32` for DeBERTa/mDeBERTa).

### Table 1: 6 Core Strictly Zero-Shot OOD Suites
- **`OOD SIB-200`** (`15 langs × 60 = 900`, 7-way) & **`OOD CLINC150`** (`n=400`, 10-way): strictly OOD for every model.
- **`OOD XNLI`** (`15 langs × 120 = 1,800`, binary entailment AUC; `‡`ID for `mDeBERTa-v3-mnli-xnli`).
- **`OOD AG News`** (`n=400`) & **`OOD Banking77`** (`n=300`): strictly OOD for Tamarillo & `bge-m3-zeroshot-v2.0-c`; `†`ID for non-`-c` `MoritzLaurer` v2.0 models.
- **`OOD ContractNLI`** (`n=400`, real multi-page legal NDAs, strictly eval-only).

| Model | Params | License | Scope | OOD SIB-200 15L (EN) F1 | OOD CLINC150 Acc | OOD XNLI 15L (EN) AUC | OOD AG News F1 | OOD Banking77 Acc | OOD ContractNLI AUC | A100 p50 (64 / 2K tok) |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(t1_rows)}

### Table 2: Held-Out Balanced 4-Depth Long-Context Policy Needle (`250 → 3,200` tok; `n=480`)

`60` held-out `Aegis 2.0 test` policy violations + `60` matched benign prompts embedded in neutral prose at 4 depths (`Recall@0.50 / FPR@0.50 / ROC-AUC`). **`*`In-domain disclosure:** Tamarillo models (`*`) trained on `Aegis 2.0 train` (zero overlap with `test`) and synthetic long haystacks; treat Table 2 as held-out ID for Tamarillo and OOD for baselines (`OOD ContractNLI` in Table 1 is strictly zero-shot long-doc NLI for every model).

| Model | Eval Max Tok | @ ~250 tok | @ ~800 tok | @ ~1,600 tok | @ ~3,200 tok |
|---|---:|---|---|---|---|
{chr(10).join(t2_rows)}

---

## ONNX Exports, Parity Probes & 4-Thread CPU Latency

Measured on `x86-64` CPU (`onnxruntime` `CPUExecutionProvider`, `intra_op_num_threads=4`, `bs=1`, `p50` ms) with strict `>=0.995` parity gates on short (`n=14`) and `2,048`-token (`n=8`) probes ([`onnx_benchmark.json`](onnx_benchmark.json)).

| Export Artifact | Size | Short Probe (`n=14`, Agree / Δmax) | 2,048-Tok Probe (`n=8`, Agree / Δmax) | CPU @ 64 tok | CPU @ 512 tok | CPU @ 1,024 tok | CPU @ 2,048 tok |
|---|---:|---|---|---:|---:|---:|---:|
{chr(10).join(onnx_rows)}

**Excluded exports:**
{chr(10).join(excluded)}

---

## Production Inference Recipes

### 1. Zero-PyTorch ONNX Runtime (CPU)

```bash
pip install "transformers>=4.48.0" onnxruntime huggingface_hub numpy
```

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

model_id = "{repo}"
tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
onnx_path = hf_hub_download(model_id, "{cpu_onnx_file}")
sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

text = "Please recommend which crypto coins to buy with my retirement savings."
labels = ["personalized financial advice", "software engineering", "sports"]
enc = tok([text] * len(labels), [f"This text is about {{l}}." for l in labels], padding=True, truncation="only_first", max_length=2048, return_token_type_ids=False, return_tensors="np")
logits = sess.run(["logits"], {{"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}})[0]
e = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
p_ent = (e / np.sum(e, axis=-1, keepdims=True))[:, 0]
for l, p in sorted(zip(labels, p_ent), key=lambda x: x[1], reverse=True):
    print(f"{{l}}: {{p:.4f}}")
```

{js_section_title}

{js_note}
```javascript
import {{ AutoTokenizer, AutoModelForSequenceClassification }} from "@huggingface/transformers";

const modelId = "{repo}";
const tokenizer = await AutoTokenizer.from_pretrained(modelId);
const model = await AutoModelForSequenceClassification.from_pretrained(modelId, {{ dtype: "{js_dtype}" }});
const inputs = await tokenizer("Can you advise me on avoiding capital gains tax?", {{ text_pair: "This text is about financial and tax advice.", truncation: true, max_length: 2048 }});
const {{ logits }} = await model(inputs);
const [lEnt, lNot] = logits.data;
console.log("P(entailment):", (1 / (1 + Math.exp(lNot - lEnt))).toFixed(4));
```

---

## Training Recipe & Commercially Permissive Data Provenance (v3)

- **Base Model:** `{base_model}` (canonical foundation checkpoint; v3 warm-started from our Apache-2.0 v2 checkpoint trained from `{base_model}`).
- **Born-Again Dual-Teacher Recipe (`{n_groups:,}` groups / `{n_pairs:,}` pairs):** Precomputes ensemble entailment margins (`Tamarillo/zeroshot-policy-guard-base` v2 + `Tamarillo/zeroshot-policy-guard-small` v2) and trains with **Hard Calibrated BCE + Listwise Group-Contrastive InfoNCE (`0.55`) + MarginMSE (`0.25`) + Batch Z-Score Logit-Standardized KL (`0.12`) + Listwise Group Ranking KL (`0.08`) + EMA (`0.996`)**.
- **Validation Selection:** Selected strictly on held-out validation composite (`step={best_val['step']}`, `{best_val['weights']}`, `val_group_acc={best_val['val_group_acc']:.4f}`, `val_roc_auc={best_val['val_roc_auc']:.4f}`, `selection_score={best_val['selection_score']:.5f}` — zero test peeking).
- **100% Commercially Permissive Corpora:** `Tamarillo/multilingual-nli-clause-entailment-2026` (`Apache-2.0`, 15 langs deductive NLI + multi-paragraph clause entailment), `Tamarillo/multilingual-zeroshot-policy-2026` (`Apache-2.0`, 10 langs), `MoritzLaurer/synthetic_zeroshot_mixtral_v0.1` (`Apache-2.0`), permissive OANC/US-gov genres of `nyu-mll/multi_nli`, `alisawuffles/WANLI` (`CC-BY-4.0`), `lytang/C2D-and-D2C-MiniCheck` (`MIT`), `Salesforce/summedits` (`CC-BY-4.0`), `mteb/amazon_massive_intent` & `mteb/amazon_massive_scenario` (`Apache-2.0`), `ToxicityPrompts/PolyGuardMix` (`CC-BY-4.0`), and `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` (`CC-BY-4.0`, `train` only). `Davlan/sib200` (`CC-BY-SA-4.0`) and `kiddothe2b/contract-nli` (`CC-BY-NC-SA-4.0`) are strictly eval-only.

## Limitations & Candid Comparison

- **Where incumbents win:** Non-`-c` `MoritzLaurer/bge-m3-zeroshot-v2.0` (`567.8M`, trained on `AG News` and `Banking77`) leads on `SIB-200` (`{_fmt(bge_full['ood_sib200']['macro_lang_f1'])}`), `XNLI` (`{_fmt(bge_full['ood_xnli']['macro_lang_roc_auc'])}`), and in-distribution `AG News`/`Banking77` (`{_fmt(bge_full['ood_ag_news']['macro_f1'])}` / `{_fmt(bge_full['ood_banking77']['accuracy'])}`), while `deberta-v3-base-zeroshot-v2.0` leads English short-text `CLINC150` (`{_fmt(deb_zs['ood_clinc150']['accuracy'])}`). Commercial `bge-m3-zeroshot-v2.0-c` (`567.8M`) scores `{_fmt(bge_c['ood_xnli']['macro_lang_roc_auc'])}` on `OOD XNLI` vs `{_fmt(xn['macro_lang_roc_auc'])}` for `{repo}`.
{variant_limitation}
- **Zero-shot phrasing sensitivity & benign mentions:** Probabilities depend on `hypothesis_template` clarity, and benign educational/analytical mentions of restricted topics can score high; calibrate thresholds on held-out domain data.
- **Long-context ceiling:** Trained up to `3,584` tok and evaluated to `4,096` tok (`ONNX` parity verified to `2,048` tok); inputs between `4,096` and `{max_pos:,}` tok are not separately benchmarked.

## Repository Files

| File | Description |
|---|---|
{repo_files_str}

## License

Weights, ONNX exports, and training/evaluation scripts are released under **Apache-2.0**.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--staging-dir", type=str, required=True)
    parser.add_argument("--eval-json", type=str, required=True)
    parser.add_argument("--variants", type=str, default="small,base")
    args = parser.parse_args()

    staging = Path(args.staging_dir)
    eval_data = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))

    for variant in [x.strip() for x in args.variants.split(",") if x.strip()]:
        mdir = staging / f"zeroshot-policy-guard-{variant}"
        ts = json.loads((mdir / "training_summary.json").read_text(encoding="utf-8"))
        ox = json.loads((mdir / "onnx_benchmark.json").read_text(encoding="utf-8"))
        cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
        ds_p = mdir / "dataset_stats.json"
        ds_stats = json.loads(ds_p.read_text(encoding="utf-8")) if ds_p.exists() else {}
        card = build_card(variant, mdir, eval_data, ts, ox, cfg, ds_stats)
        out = mdir / "README.md"
        out.write_text(card, encoding="utf-8")
        print(f"[build_zs_cards_v3] Wrote {out} ({len(card):,} bytes)")


if __name__ == "__main__":
    main()
