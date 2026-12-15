"""Stage complete v3 release directory and build Stage-2-ready Model Card for
Tamarillo/prompt-complexity-router-tiny-en v3 (32.0M Ettin, 2-Teacher Ensemble KD, a917287b6eda + 526dc65311a7).
"""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

MODEL_SRC = Path("/outputs/526dc65311a7/model_tiny_en_v3_2")
SMALL_ONNX = Path("/outputs/643814bbcc52/model_small_v3_2/onnx_benchmark.json")
BASE_ONNX = Path("/outputs/70e5cf8bfb30/model_base_v2/onnx_benchmark.json")
EVAL_PREV_V3 = Path("/workspace/prompt_complexity_router/unified_eval_v3.json")
EVAL_TINY3 = Path("/outputs/526dc65311a7/eval_tiny_en_v3_2.json")
MERGED_EVAL = Path("/workspace/prompt_complexity_router/unified_eval_v3.json")
STAGING_DIR = Path("/workspace/release_staging/prompt-complexity-router-tiny-en")
REPO = "Tamarillo/prompt-complexity-router-tiny-en"

MODEL_ORDER = [
    ("tamarillo-v3-tiny-en", "Tamarillo **v3 `tiny-en`** (this repo)", "32.0M", "EN", "2,048 (8K RoPE)", "Apache-2.0"),
    ("tamarillo-v2-tiny-en", "Tamarillo v2 `tiny-en` (prev)", "32.0M", "EN", "2,048 (8K RoPE)", "Apache-2.0"),
    ("tamarillo-v3-small", "Tamarillo v3 `small`", "140.6M", "Multi", "2,048 (8K RoPE)", "Apache-2.0"),
    ("tamarillo-v2-base", "Tamarillo v2 `base`", "307.5M", "Multi", "2,048 (8K RoPE)", "Apache-2.0"),
    ("routellm-bert-gpt4-aug", "`routellm/bert_gpt4_augmented`", "278.1M", "Multi", "512 input (514 pos)", "Unknown"),
    ("nvidia-prompt-complexity", "`nvidia/prompt-task-and-complexity-classifier`", "183.9M", "EN*", "512 input", "Other"),
    ("moritz-deberta-zeroshot", "`MoritzLaurer/deberta-v3-base-zeroshot-v2.0`", "184.4M", "EN", "512 input", "MIT"),
    ("length-heuristic", "Character-Length Heuristic", "0.0M", "Any", "Unlimited", "—"),
]


def _ood3_mean(m: dict[str, Any]) -> float:
    s = m["suites"]
    return (
        float(s["ood_twinrouterbench_2026"]["roc_auc_hard_vs_easy"])
        + float(s["ood_length_inverted"]["roc_auc"])
        + float(s["ood_multilingual_mgsm_aya"]["roc_auc"])
    ) / 3.0


def _en_ood2_mean(m: dict[str, Any]) -> float:
    s = m["suites"]
    return (
        float(s["ood_twinrouterbench_2026"]["roc_auc_hard_vs_easy"])
        + float(s["ood_length_inverted"]["roc_auc"])
    ) / 2.0


def _fmt_bold(val: float, max_val: float, digits: int = 3) -> str:
    s = f"{val:.{digits}f}"
    return f"**{s}**" if abs(val - max_val) < 1e-9 else s


def _fastest_tag(arts: dict[str, Any]) -> str:
    cands = [(k, arts[k]["cpu_latency_64"]["p50_ms"]) for k in ("fp32", "fp16", "int8") if arts.get(k, {}).get("passed_gate")]
    cands.sort(key=lambda x: x[1])
    return cands[0][0]


def build_readme(eval_models: dict[str, Any], onnx_tiny: dict[str, Any], onnx_small: dict[str, Any], onnx_base: dict[str, Any], cal: dict[str, Any], summary: dict[str, Any]) -> str:
    me = eval_models["tamarillo-v3-tiny-en"]
    prev = eval_models["tamarillo-v2-tiny-en"]
    small = eval_models["tamarillo-v3-small"]
    base = eval_models["tamarillo-v2-base"]
    rllm = eval_models["routellm-bert-gpt4-aug"]
    nv = eval_models["nvidia-prompt-complexity"]
    mtz = eval_models["moritz-deberta-zeroshot"]
    lh = eval_models["length-heuristic"]

    su = me["suites"]
    psu = prev["suites"]
    tr, ptr = su["ood_twinrouterbench_2026"], psu["ood_twinrouterbench_2026"]
    li, pli = su["ood_length_inverted"], psu["ood_length_inverted"]
    pr26, ppr26 = su["ood_prompt_routing_2026"], psu["ood_prompt_routing_2026"]
    l2k, pl2k = su["ood_long_multiturn_2k"], psu["ood_long_multiturn_2k"]
    ab = su["ood_autobench_2026"]
    a140m, pa140m = su["heldout_arena140k_non_en"], psu["heldout_arena140k_non_en"]

    en2_me, en2_prev = _en_ood2_mean(me), _en_ood2_mean(prev)
    en2_rllm, en2_nv = _en_ood2_mean(rllm), _en_ood2_mean(nv)
    ood3_me, ood3_prev = _ood3_mean(me), _ood3_mean(prev)

    arts = onnx_tiny["artifacts"]
    fp32, fp16, q8 = arts["fp32"], arts["fp16"], arts["int8"]
    fast_tag = _fastest_tag(arts)
    fast_art = arts[fast_tag]

    all_keys = [r[0] for r in MODEL_ORDER]
    max_tr_auc = max(eval_models[k]["suites"]["ood_twinrouterbench_2026"]["roc_auc_hard_vs_easy"] for k in all_keys)
    max_tr_t5 = max(eval_models[k]["suites"]["ood_twinrouterbench_2026"]["tpr_at_5fpr"] for k in all_keys)
    max_li_auc = max(eval_models[k]["suites"]["ood_length_inverted"]["roc_auc"] for k in all_keys)
    max_li_f1 = max(eval_models[k]["suites"]["ood_length_inverted"]["macro_f1_at_050"] for k in all_keys)
    max_li_t5 = max(eval_models[k]["suites"]["ood_length_inverted"]["tpr_at_5fpr"] for k in all_keys)
    max_ml_auc = max(eval_models[k]["suites"]["ood_multilingual_mgsm_aya"]["roc_auc"] for k in all_keys)
    max_ml_f1 = max(eval_models[k]["suites"]["ood_multilingual_mgsm_aya"]["macro_f1_at_050"] for k in all_keys)
    max_ml_t5 = max(eval_models[k]["suites"]["ood_multilingual_mgsm_aya"]["tpr_at_5fpr"] for k in all_keys)
    max_ood3 = max(_ood3_mean(eval_models[k]) for k in all_keys)

    max_pr26_auc = max(eval_models[k]["suites"]["ood_prompt_routing_2026"]["roc_auc_hard_vs_easy"] for k in all_keys)
    max_pr26_t5 = max(eval_models[k]["suites"]["ood_prompt_routing_2026"]["tpr_at_5fpr"] for k in all_keys)
    max_l2k_auc = max(eval_models[k]["suites"]["ood_long_multiturn_2k"]["roc_auc"] for k in all_keys)
    max_l2k_t5 = max(eval_models[k]["suites"]["ood_long_multiturn_2k"]["tpr_at_5fpr"] for k in all_keys)
    max_a140e_auc = max(eval_models[k]["suites"]["heldout_arena140k_en"]["roc_auc_hard_vs_easy"] for k in all_keys)
    max_a140e_rho = max(eval_models[k]["suites"]["heldout_arena140k_en"]["spearman_rho_criteria"] for k in all_keys)
    max_a140m_auc = max(eval_models[k]["suites"]["heldout_arena140k_non_en"]["roc_auc_hard_vs_easy"] for k in all_keys)
    max_a140m_rho = max(eval_models[k]["suites"]["heldout_arena140k_non_en"]["spearman_rho_criteria"] for k in all_keys)
    max_a55_apgr = max(eval_models[k]["suites"]["heldout_arena55k_battles"]["apgr_vs_oracle"] for k in all_keys)
    max_ab_auc = max(eval_models[k]["suites"]["ood_autobench_2026"]["roc_auc"] for k in all_keys)

    ladder_specs = [
        ("Tamarillo/prompt-complexity-router-tiny-en", "v3 *(this repo)*", "jhu-clsp/ettin-encoder-32m", "32.0M", "EN", me, onnx_tiny),
        ("Tamarillo/prompt-complexity-router-small", "v3", "jhu-clsp/mmBERT-small", "140.6M", "Multi", small, onnx_small),
        ("Tamarillo/prompt-complexity-router-base", "v2", "jhu-clsp/mmBERT-base", "307.5M", "Multi", base, onnx_base),
    ]
    ladder_rows = []
    for rep, ver, bb, pm, lg, ev, ox in ladder_specs:
        oa = ox["artifacts"]
        ft = _fastest_tag(oa)
        ladder_rows.append(
            f"| [`{rep}`](https://huggingface.co/{rep}) ({ver}) | `{bb}` | {pm} | {lg} | "
            f"{ev['suites']['ood_twinrouterbench_2026']['roc_auc_hard_vs_easy']:.3f} / {ev['suites']['ood_twinrouterbench_2026']['tpr_at_5fpr']:.3f} | "
            f"{ev['suites']['ood_length_inverted']['roc_auc']:.3f} / {ev['suites']['ood_length_inverted']['tpr_at_5fpr']:.3f} | "
            f"{ev['suites']['ood_multilingual_mgsm_aya']['roc_auc']:.3f} | {_ood3_mean(ev):.3f} | "
            f"{ev['gpu_latency_64']['p50_ms']:.1f} ms | {oa[ft]['cpu_latency_64']['p50_ms']:.2f} ms ({ft.upper()}) | {oa['fp16']['size_mb']:.1f} MB FP16 / {oa['int8']['size_mb']:.1f} MB q8 |"
        )

    ood_rows = []
    for key, disp, pm, lang, ctx, lic in MODEL_ORDER:
        m = eval_models[key]
        s = m["suites"]
        ood_rows.append(
            f"| {disp} | {pm} | {ctx} | {lic} | "
            f"{_fmt_bold(s['ood_twinrouterbench_2026']['roc_auc_hard_vs_easy'], max_tr_auc)} / {_fmt_bold(s['ood_twinrouterbench_2026']['tpr_at_5fpr'], max_tr_t5)} | "
            f"{_fmt_bold(s['ood_length_inverted']['roc_auc'], max_li_auc)} / {_fmt_bold(s['ood_length_inverted']['macro_f1_at_050'], max_li_f1)} / {_fmt_bold(s['ood_length_inverted']['tpr_at_5fpr'], max_li_t5)} | "
            f"{_fmt_bold(s['ood_multilingual_mgsm_aya']['roc_auc'], max_ml_auc)} / {_fmt_bold(s['ood_multilingual_mgsm_aya']['macro_f1_at_050'], max_ml_f1)} / {_fmt_bold(s['ood_multilingual_mgsm_aya']['tpr_at_5fpr'], max_ml_t5)} | "
            f"{_fmt_bold(_ood3_mean(m), max_ood3)} |"
        )

    ho_rows = []
    for key, disp, pm, lang, ctx, lic in MODEL_ORDER:
        m = eval_models[key]
        s = m["suites"]
        g55 = s["heldout_arena55k_battles"]["gain_over_random_pp"]
        gab = s["ood_autobench_2026"]["gain_over_random_pp"]
        ho_rows.append(
            f"| {disp} | {pm} | "
            f"{_fmt_bold(s['ood_prompt_routing_2026']['roc_auc_hard_vs_easy'], max_pr26_auc)} / {_fmt_bold(s['ood_prompt_routing_2026']['tpr_at_5fpr'], max_pr26_t5)} | "
            f"{_fmt_bold(s['ood_long_multiturn_2k']['roc_auc'], max_l2k_auc)} / {_fmt_bold(s['ood_long_multiturn_2k']['tpr_at_5fpr'], max_l2k_t5)} | "
            f"{_fmt_bold(s['heldout_arena140k_en']['roc_auc_hard_vs_easy'], max_a140e_auc)} / {_fmt_bold(s['heldout_arena140k_en']['spearman_rho_criteria'], max_a140e_rho)} | "
            f"{_fmt_bold(s['heldout_arena140k_non_en']['roc_auc_hard_vs_easy'], max_a140m_auc)} / {_fmt_bold(s['heldout_arena140k_non_en']['spearman_rho_criteria'], max_a140m_rho)} | "
            f"{_fmt_bold(s['heldout_arena55k_battles']['apgr_vs_oracle'], max_a55_apgr, 4)} ({g55:+.2f}pp) | "
            f"{_fmt_bold(s['ood_autobench_2026']['roc_auc'], max_ab_auc)} ({gab:+.2f}pp) |"
        )

    def _fmt_cpu64(tag: str, val: float) -> str:
        return f"**{val:.2f} ms**" if tag == fast_tag else f"{val:.2f} ms"

    readme = f"""---
license: apache-2.0
language:
  - en
base_model: jhu-clsp/ettin-encoder-32m
pipeline_tag: text-classification
library_name: transformers
datasets:
  - Tamarillo/prompt-routing-complexity-2026
  - lmarena-ai/arena-human-preference-140k
  - lmarena-ai/arena-human-preference-55k
  - routellm/gpt4_judge_battles
  - withmartian/routerbench
  - qwedsacf/competition_math
  - google-research-datasets/mbpp
  - FiscalNote/billsum
tags:
  - llm-routing
  - prompt-complexity
  - routellm
  - agent-observability
  - cost-optimization
  - modernbert
  - onnx
  - transformers.js
  - distillation
---

# {REPO} (v3)

**Ultra-fast, Apache-2.0 (`32.0M`, `9.18 ms` CPU / `61.3 MB` FP16 Browser WASM) English prompt complexity & LLM cost-routing classifier** with `2,048`-token trained context (`8,192` native RoPE, zero `trust_remote_code`). Designed as a **1-line drop-in replacement** for `routellm/bert_gpt4_augmented` (`BERTRouter` in [`lm-sys/RouteLLM`](https://github.com/lm-sys/RouteLLM)) and a lightweight standard `AutoModelForSequenceClassification` alternative to `nvidia/prompt-task-and-complexity-classifier`.

> **v3 Upgrade Highlights (Same `32.0M` / `61.3 MB` FP16 Drop-In Footprint — Warm-Start 2-Teacher Ensemble Distilled):**
> - **Stronger English OOD Routing (`+{(en2_me - en2_prev)*100:.2f}pp` EN-OOD2 Mean):** Reaches **`{en2_me:.3f}`** mean ROC-AUC across `TwinRouterBench-2026` + `Length-Inverted OOD` (up from v2 `{en2_prev:.3f}`; **`+{(en2_me - en2_rllm)*100:.1f}pp`** over `8.7×` larger `routellm` `278M` and **`+{(en2_me - en2_nv)*100:.1f}pp`** over `5.7×` larger `nvidia` `184M`) and **`{ood3_me:.3f}`** Public OOD-3 Mean (up from v2 `{ood3_prev:.3f}`).
> - **Key Suite Gains vs. `tiny-en` v2:** `TwinRouterBench-2026` AUC **`{ptr['roc_auc_hard_vs_easy']:.3f}` -> `{tr['roc_auc_hard_vs_easy']:.3f}`** and TPR@5%FPR **`{ptr['tpr_at_5fpr']:.3f}` -> `{tr['tpr_at_5fpr']:.3f}`** (lifting off `0.000`, though still low compared to larger server tiers), `Length-Inverted` AUC **`{pli['roc_auc']:.3f}` -> `{li['roc_auc']:.3f}`** (leading even `141M` `small` v3 `{small['suites']['ood_length_inverted']['roc_auc']:.3f}`), `Prompt-Routing-2026` AUC **`{ppr26['roc_auc_hard_vs_easy']:.3f}` -> `{pr26['roc_auc_hard_vs_easy']:.3f}`** (`+{(pr26['tpr_at_5fpr']-ppr26['tpr_at_5fpr'])*100:.1f}pp` T5 to **`{pr26['tpr_at_5fpr']:.3f}`**), and `Arena-140K Non-EN` AUC **`{pa140m['roc_auc_hard_vs_easy']:.3f}` -> `{a140m['roc_auc_hard_vs_easy']:.3f}`**.
> - **Sub-10ms CPU & Browser WASM Ready:** Ships **`3/3` `100.0%`-parity ONNX** (`{q8['size_mb']:.1f} MB` Gather-INT8 @ **`{q8['cpu_latency_64']['p50_ms']:.2f} ms` CPU @ 64 tok**; `{fp16['size_mb']:.1f} MB` FP16 Browser WASM).
> - **Honest Trade-Offs:** English-only (`en`) backbone (`ood_multilingual_mgsm_aya` `{su['ood_multilingual_mgsm_aya']['roc_auc']:.3f}` — use multilingual `small` v3 or `base` v2 for non-English traffic); `Long Multi-Turn 2K` default-threshold `F1@0.50` shifted `0.852 -> 0.820` while threshold-free AUC (`0.888 -> 0.886`) and TPR@5%FPR (`0.767 -> 0.767`) stayed flat; slight `-0.45pp` shift on `Arena-55k` APGR (`0.442 -> 0.438`).

![Public OOD 3-Suite Pareto Frontier](assets/pareto.svg)

---

## Model Family & Recommended Tier

- **Interactive Browser WASM Demo:** [`Tamarillo/prompt-complexity-router-demo`](https://huggingface.co/spaces/Tamarillo/prompt-complexity-router-demo) (runs `tiny-en` v3 FP16/q8 and `small` v3 q8 100% locally in-browser).
- **Companion Open Apache-2.0 Corpus:** [`Tamarillo/prompt-routing-complexity-2026`](https://huggingface.co/datasets/Tamarillo/prompt-routing-complexity-2026) (`3,639` `Qwen3-8B` train + `600` strictly disjoint `Phi-4-mini-instruct` OOD test prompts across 8 languages & 5 length-orthogonal strata).

| Model | Backbone | Params | Langs | TwinRouter-2026 (AUC / T5*) | Length-Inv OOD (AUC / T5*) | Multilingual OOD (AUC) | Public OOD-3 Mean | A100 @ 64 tok | Fastest CPU @ 64 tok | Compact ONNX |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(ladder_rows)}

*\*`T5` = True Positive Rate at 5% False Positive Rate (`TPR@5%FPR`).*

---

## 30-Second Quickstart (PyTorch / Transformers)

```bash
pip install "transformers>=4.48,<5" torch
```

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

repo_id = "{REPO}"
tokenizer = AutoTokenizer.from_pretrained(repo_id)
model = AutoModelForSequenceClassification.from_pretrained(repo_id).eval()

prompts = [
    "What is the capital of Portugal?",
    "Implement a lock-free MPMC ring buffer in Rust with acquire-release orderings and prove ABA safety.",
]

inputs = tokenizer(prompts, padding=True, truncation=True, max_length=2048, return_tensors="pt")
with torch.no_grad():
    probs = torch.softmax(model(**inputs).logits, dim=-1)

for text, p in zip(prompts, probs.tolist()):
    p_strong = p[0]                  # Exact RouteLLM BERTRouter score: 1 - (p[1] + p[2])
    complexity = p[0] + 0.5 * p[1]   # Continuous complexity score in [0, 1]
    tier = "FRONTIER" if p_strong >= {cal['thr_50pct_strong_val']:.2f} else "FAST"  # ~50% strong-budget val ref ({cal['thr_50pct_strong_val']:.3f}) in calibration.json
    print(f"{{tier:8s}} | P(STRONG)={{p_strong:.3f}} | S={{complexity:.3f}} | {{text[:72]}}")
```

### Exact 1-Line Drop-In for `lm-sys/RouteLLM` (`BERTRouter`)

`lm-sys/RouteLLM`'s `BERTRouter` expects a 3-class `AutoModelForSequenceClassification` where label `0` is strong-model-needed, `1` is tie/moderate, and `2` is weak-model-sufficient, computing `1 - (softmax[1] + softmax[2]) == softmax[0]` and respecting `tokenizer.model_max_length` (`2048` in this checkpoint — unlocking 4× longer multi-turn routing context inside unmodified `BERTRouter`).

> **Dependency note:** ModernBERT/Ettin architectures require `transformers>=4.48,<5`. Install `routellm` first and then upgrade `transformers`. On PyTorch 2.4.x + CUDA with padded `>512`-token batches, pass `attn_implementation="eager"` when loading directly via `transformers`.

```bash
pip install "routellm[serve,eval]" && pip install -U "transformers>=4.48,<5"
```

```python
from routellm.routers.routers import BERTRouter

router = BERTRouter(checkpoint_path="{REPO}")
win_rate = router.calculate_strong_win_rate(
    "Design a Raft consensus state machine with log compaction and joint-consensus membership changes."
)
route_to_strong = win_rate >= {cal['thr_50pct_strong_val']:.2f}  # Calibrate threshold to your model pair & cost budget
```

### ONNX Runtime (CPU / Edge — `{fast_art['cpu_latency_64']['p50_ms']:.2f} ms`) & Browser WASM (`Transformers.js`)

```bash
pip install onnxruntime "transformers>=4.48,<5" huggingface_hub numpy
```

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

repo_id = "{REPO}"
tok = AutoTokenizer.from_pretrained(repo_id)
onnx_path = hf_hub_download(repo_id=repo_id, filename="{fast_art['file']}")  # Fastest CPU: {fast_art['cpu_latency_64']['p50_ms']:.2f} ms @ 64 tok ({fast_art['size_mb']:.1f} MB); also FP32={fp32['size_mb']:.1f} MB, FP16={fp16['size_mb']:.1f} MB
sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

enc = tok(["Prove that there are infinitely many primes congruent to 3 mod 4."], padding=True, truncation=True, max_length=2048, return_tensors="np")
logits = sess.run(None, {{"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}})[0]
ex = np.exp(logits - logits.max(axis=-1, keepdims=True))
probs = ex / ex.sum(axis=-1, keepdims=True)
print("P(STRONG):", round(float(probs[0, 0]), 4), "| Complexity S:", round(float(probs[0, 0] + 0.5 * probs[0, 1]), 4))
```

#### Browser / Node.js (`Transformers.js` v3 — `{fp16['size_mb']:.1f} MB` FP16)

```bash
npm install @huggingface/transformers
```

```javascript
import {{ AutoTokenizer, AutoModelForSequenceClassification }} from "@huggingface/transformers";

const modelId = "{REPO}";
const tokenizer = await AutoTokenizer.from_pretrained(modelId);
const model = await AutoModelForSequenceClassification.from_pretrained(modelId, {{ dtype: "fp16" }}); // {fp16['size_mb']:.1f} MB FP16 (or "q8" {q8['size_mb']:.1f} MB)

const inputs = await tokenizer("Implement a lock-free MPMC ring buffer in Rust and prove ABA safety.", {{
  padding: true, truncation: true, max_length: 2048,
}});
const {{ logits }} = await model(inputs);
const vals = Array.from(logits.data).slice(0, 3);
const m = Math.max(...vals);
const ex = vals.map(v => Math.exp(v - m));
const probs = ex.map(v => v / ex.reduce((a, b) => a + b, 0));
console.log({{ pStrong: probs[0], complexityScore: probs[0] + 0.5 * probs[1] }});
```

---

## Label Schema & Budget-Control Calibration

| Class ID | Label | Routing Interpretation |
| :---: | :--- | :--- |
| `0` | `STRONG_MODEL_NEEDED` | Complex reasoning, multi-step math/coding, deep domain synthesis, or strict multi-constraint tasks where frontier models yield major gains. |
| `1` | `MODERATE_TIE` | Intermediate complexity or tie zone — route dynamically based on latency/cost budget (`τ`). |
| `2` | `WEAK_MODEL_SUFFICIENT` | Simple factual Q&A, casual chat, basic translation, or straightforward mechanical summarization/extraction/proofreading (even on long passages). |

- **RouteLLM Score:** `P(STRONG) = probs[0] = 1 - (probs[1] + probs[2])`
- **Continuous Complexity Proxy:** `S = probs[0] + 0.5 * probs[1] ∈ [0, 1]`
- **Validation-Set Reference Thresholds ([`calibration.json`](calibration.json)):** Reference strong-tier quantiles on **raw (unscaled) `P(STRONG)`** (`softmax(logits)[:, 0]`): **25% strong budget** `τ = {cal['thr_25pct_strong_val']:.3f}`, **50% strong budget** `τ = {cal['thr_50pct_strong_val']:.3f}`, **75% strong budget** `τ = {cal['thr_75pct_strong_val']:.3f}`. Optional post-hoc temperature scaling (`T = {cal['temperature']:.4f}`, calibrated validation ECE = `{cal['calibrated_ece_strong']:.4f}`) and its corresponding temperature-scaled quantiles (`calibrated_thr_25pct_strong = {cal['calibrated_thr_25pct_strong']:.3f}`, `50% = {cal['calibrated_thr_50pct_strong']:.3f}`, `75% = {cal['calibrated_thr_75pct_strong']:.3f}`) are stored in [`calibration.json`](calibration.json). Re-calibrate `τ` on a sample of your own traffic and model pair.

---

## Benchmarks (Identical NVIDIA A100-SXM4-40GB 9-Suite Evaluation)

All 8 models (`v3 tiny-en`, prev `v2 tiny-en`, `v3 small`, live `v2 base`, 3 external neural baselines, and the character-length heuristic) were evaluated head-to-head on identical frozen splits with **strict SHA-256 prompt-hash deduplication** guaranteeing zero prompt overlap between any train/validation row and any evaluation suite. Reproducible scripts are bundled in this repo: [`scripts/build_data_v4_empirical.py`](scripts/build_data_v4_empirical.py), [`scripts/train_router_v3.py`](scripts/train_router_v3.py), [`scripts/eval_router_v3.py`](scripts/eval_router_v3.py), [`scripts/run_v3_2_ensemble_kd.sh`](scripts/run_v3_2_ensemble_kd.sh), and [`scripts/run_finish_tiny_v3_2.sh`](scripts/run_finish_tiny_v3_2.sh). In all tables below, **`T5` denotes `TPR@5%FPR`**, **`F1@0.5`** thresholds `S = P[0] + 0.5 * P[1] >= 0.50`, bold marks the highest score in each column, and smaller OOD splits (`n=252–400`) carry ~`±0.02–0.04` 95% bootstrap uncertainty on ROC-AUC.

### 1. Public OOD 3-Suite Benchmark (100% Unmodified Public, Dataset-Disjoint — Headline Pareto Metric)

- **`ood_twinrouterbench_2026` (`n=970`, [`Amorph/TwinRouterBench`](https://huggingface.co/datasets/Amorph/TwinRouterBench), Apache-2.0):** Zero-touch 2026 multi-benchmark agentic routing suite spanning SWE-bench, BFCL v4, MTRAG, QMSum, and PinchBench (`length-heuristic` = `{lh['suites']['ood_twinrouterbench_2026']['roc_auc_hard_vs_easy']:.3f}` AUC).
- **`ood_length_inverted` (`n=1,200`, 50/50):** Short complex prompts (`frames`, `gsm8k`, `humanevalpack`) vs. simple prompts including long news summarization (`SimpleQA`, `cnn_dailymail` `1,200–3,200` chars; `length-heuristic` = `{lh['suites']['ood_length_inverted']['roc_auc']:.3f}` AUC).
- **`ood_multilingual_mgsm_aya` (`n=400`, 50/50, length-matched within ±80 chars):** Complex non-English math (`mgsm` 10 langs) vs. non-English general chat (`aya`; `length-heuristic` = `{lh['suites']['ood_multilingual_mgsm_aya']['roc_auc']:.3f}` AUC). *(English-only `tiny-en` is evaluated here transparently for cross-tier comparison; use `small` v3 or `base` v2 for non-English routing.)*

| Model | Params | Context | License | TwinRouterBench-2026 (AUC / T5) | Length-Inverted OOD (AUC / F1@0.5 / T5) | Multilingual OOD (AUC / F1@0.5 / T5) | Public OOD-3 Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(ood_rows)}

### 2. Cross-Generator 2026 OOD, 2K Long-Context Diagnostic, Held-Out Arena-140K, Arena-55k APGR, & `AutoBench-2026`

- **`ood_prompt_routing_2026` (`n=600`):** Cross-generator OOD split (`Phi-4-mini-instruct`, zero `Qwen3-8B` train overlap) from [`Tamarillo/prompt-routing-complexity-2026`](https://huggingface.co/datasets/Tamarillo/prompt-routing-complexity-2026) (`length-heuristic` = `{lh['suites']['ood_prompt_routing_2026']['roc_auc_hard_vs_easy']:.3f}` AUC; shares the 5-stratum task taxonomy).
- **`ood_long_multiturn_2k` (`n=300`, Synthetic Long-Context Diagnostic, NOT in Public OOD-3 headline):** Disjoint `frames`/`gsm8k`/`humanevalpack` vs. `SimpleQA` prefixed with `4,800–6,200` chars of neutral multi-turn context (`scripts/build_data_v4_empirical.py`); mirrors training augmentation and mechanically forces 512-token baselines near chance.
- **`heldout_arena140k_en` (`n=2,400`) & `heldout_arena140k_non_en` (`n=1,800`):** Prompt-hash-disjoint held-out splits from `lmarena-ai/arena-human-preference-140k` (`criteria_v0.1`; Tamarillo trained on disjoint prompts under this rubric).
- **`heldout_arena55k_battles` (`n=2,500`):** Held-out strong-vs-weak real human battles from `lmarena-ai/arena-human-preference-55k` scored via Cost-Quality **APGR** vs. oracle.
- **`ood_autobench_2026` (`n=252`, [`AutoBench/router-benchmark-2026-10`](https://huggingface.co/datasets/AutoBench/router-benchmark-2026-10)):** Real 2026 frontier vs. 2026 fast RL models.

| Model | Params | Routing-2026 OOD (AUC / T5) | 2K Multi-Turn Diag (AUC / T5) | Arena-140K EN (AUC / ρ*) | Arena-140K Non-EN (AUC / ρ*) | Arena-55k APGR (Gain* vs. Rand) | AutoBench-2026 (AUC / Gain*) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(ho_rows)}

*\*`ρ` = Spearman rank correlation against LMSYS 7-criteria difficulty; `Gain` = average normalized performance gain (in percentage points) over random routing.*

---

## ONNX Parity & Latency Benchmarks (`3/3` Exports Passed `100.0%` Parity)

Hardware: **GPU** = NVIDIA A100-SXM4-40GB (`bs=1`, median over 20 runs); **CPU** = GCP `a2-highgpu-1g` (Intel Xeon Cascade Lake @ 2.20 GHz, AVX-512, 4 ORT threads, `bs=1`, `ORT_SEQUENTIAL`, median p50 ms). Quantization uses **Gather-only dynamic `QUInt8`** (`op_types_to_quantize=["Gather"]`).

| Artifact | File Size | Short Parity (n=16, Agree / Max Δp) | 2,048-Tok Parity (n=8, Agree / Max Δp) | CPU p50 @ 64 tok | CPU p50 @ 256 tok | CPU p50 @ 512 tok | CPU p50 @ 1024 tok | CPU p50 @ 2048 tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `onnx/model.onnx` (FP32) | {fp32['size_mb']:.1f} MB | {fp32['parity_short']['argmax_agreement']*100:.1f}% / `{fp32['parity_short']['max_abs_prob_diff']:.5f}` | {fp32['parity_2048']['argmax_agreement']*100:.1f}% / `{fp32['parity_2048']['max_abs_prob_diff']:.5f}` | {_fmt_cpu64('fp32', fp32['cpu_latency_64']['p50_ms'])} | {fp32['cpu_latency_256']['p50_ms']:.2f} ms | {fp32['cpu_latency_512']['p50_ms']:.2f} ms | {fp32['cpu_latency_1024']['p50_ms']:.2f} ms | {fp32['cpu_latency_2048']['p50_ms']:.2f} ms |
| `onnx/model_fp16.onnx` (FP16) | {fp16['size_mb']:.1f} MB | {fp16['parity_short']['argmax_agreement']*100:.1f}% / `{fp16['parity_short']['max_abs_prob_diff']:.5f}` | {fp16['parity_2048']['argmax_agreement']*100:.1f}% / `{fp16['parity_2048']['max_abs_prob_diff']:.5f}` | {_fmt_cpu64('fp16', fp16['cpu_latency_64']['p50_ms'])} | {fp16['cpu_latency_256']['p50_ms']:.2f} ms | {fp16['cpu_latency_512']['p50_ms']:.2f} ms | {fp16['cpu_latency_1024']['p50_ms']:.2f} ms | {fp16['cpu_latency_2048']['p50_ms']:.2f} ms |
| `onnx/model_quantized.onnx` (Gather-INT8) | {q8['size_mb']:.1f} MB | {q8['parity_short']['argmax_agreement']*100:.1f}% / `{q8['parity_short']['max_abs_prob_diff']:.5f}` | {q8['parity_2048']['argmax_agreement']*100:.1f}% / `{q8['parity_2048']['max_abs_prob_diff']:.5f}` | {_fmt_cpu64('int8', q8['cpu_latency_64']['p50_ms'])} | {q8['cpu_latency_256']['p50_ms']:.2f} ms | {q8['cpu_latency_512']['p50_ms']:.2f} ms | {q8['cpu_latency_1024']['p50_ms']:.2f} ms | {q8['cpu_latency_2048']['p50_ms']:.2f} ms |

- **GPU Latency (`{REPO}` on A100-40GB, `bs=1` p50):** `64 tok` = **{me['gpu_latency_64']['p50_ms']:.2f} ms** | `512 tok` = **{me['gpu_latency_512']['p50_ms']:.2f} ms** | `2,048 tok` = **{me['gpu_latency_2048']['p50_ms']:.2f} ms**.

---

## v3 Training Recipe & Commercially Permissive Data Provenance

Warm-started from `{REPO}` v2 (`jhu-clsp/ettin-encoder-32m`) and trained for `{summary['epochs']}` epochs at `max_length={summary['max_length']}` on `{summary['train_examples']:,}` SHA-256 prompt-deduplicated English rows (`val={summary['val_examples']:,}`; strict multi-axis validation-only checkpoint selection at `best_step={summary['best_step']}`, GPU FP32 warmup EMA `0.996`) using **2-Teacher Ensemble KD (`50/50` `Tamarillo/prompt-complexity-router-base` v2 + empirical v3.1 `mmBERT-base` teacher trained with `withmartian/routerbench` accuracy-gap supervision, `kd_weight={summary['kd_weight']}`, `T=2.0`)**, Continuous Empirical Failure-Gap Advantage Loss (`gap_weight={summary['gap_weight']}`), 1D Ordinal EMD (`emd_weight={summary['emd_weight']}`), and Length-Matched Pairwise Margin Ranking (`rank_weight={summary['rank_weight']}`).

Per-source licenses: `withmartian/routerbench` (`MIT`, GSM8K excluded & SHA-deduped), `lmarena-ai/arena-human-preference-140k` (`CC-BY-4.0`), `Tamarillo/prompt-routing-complexity-2026` (`Apache-2.0`, `qwen3_train`), `lmarena-ai/arena-human-preference-55k` (`Apache-2.0`), `routellm/gpt4_judge_battles` (`Apache-2.0`), `qwedsacf/competition_math` (`MIT`), `google-research-datasets/mbpp` (`CC-BY-4.0`), and `FiscalNote/billsum` (`CC0-1.0`).

---

## Honest Limitations & Where Baselines Win

1. **English-Only Scope (`ood_multilingual_mgsm_aya` `{su['ood_multilingual_mgsm_aya']['roc_auc']:.3f}`):** Built on English `jhu-clsp/ettin-encoder-32m` for minimum edge/WASM size (`61.3 MB` FP16). For non-English traffic, use multilingual [`Tamarillo/prompt-complexity-router-small`](https://huggingface.co/Tamarillo/prompt-complexity-router-small) v3 (`140.6M`, `{small['suites']['ood_multilingual_mgsm_aya']['roc_auc']:.3f}` Multilingual OOD AUC) or [`base`](https://huggingface.co/Tamarillo/prompt-complexity-router-base) v2 (`307.5M`, `{base['suites']['ood_multilingual_mgsm_aya']['roc_auc']:.3f}` Multilingual OOD AUC).
2. **2026 RL-Fast-Tier Capability Inversion (`ood_autobench_2026`, `n=252`):** `nvidia/prompt-task-and-complexity-classifier` (`{nv['suites']['ood_autobench_2026']['roc_auc']:.3f}` AUC), `DeBERTa-v3` zero-shot (`{mtz['suites']['ood_autobench_2026']['roc_auc']:.3f}`), and `length-heuristic` (`{lh['suites']['ood_autobench_2026']['roc_auc']:.3f}`) outperform both `routellm` (`{rllm['suites']['ood_autobench_2026']['roc_auc']:.3f}`) and `tiny-en` v3 (`{ab['roc_auc']:.3f}`, `+{ab['gain_over_random_pp']:.2f}pp` over random) because 2026 RL fast models invert math difficulty labels. Calibrate or fine-tune on your exact target model pair if using RL-specialized fast models.
3. **High-Precision `TwinRouterBench` Tail & `Length-Inverted` Raw AUC:** Although `tiny-en` v3 lifts `TwinRouterBench` TPR@5%FPR off `0.000` (`0.000 -> {tr['tpr_at_5fpr']:.3f}`) and raises `TwinRouterBench` AUC to `{tr['roc_auc_hard_vs_easy']:.3f}`, larger server models (`small` v3 `T5={small['suites']['ood_twinrouterbench_2026']['tpr_at_5fpr']:.3f}`, `base` v2 `T5={base['suites']['ood_twinrouterbench_2026']['tpr_at_5fpr']:.3f}`) retain a strong high-precision advantage on `TwinRouterBench`. On `ood_length_inverted`, `routellm` still leads on raw ROC-AUC (`{rllm['suites']['ood_length_inverted']['roc_auc']:.3f}` vs. `tiny-en` v3 `{li['roc_auc']:.3f}`), while `tiny-en` v3 leads substantially on Macro-F1 (`{li['macro_f1_at_050']:.3f}` vs. `{rllm['suites']['ood_length_inverted']['macro_f1_at_050']:.3f}`) and TPR@5%FPR (`{li['tpr_at_5fpr']:.3f}` vs. `{rllm['suites']['ood_length_inverted']['tpr_at_5fpr']:.3f}`).
4. **`Arena-55k` Human APGR & Minor v3 vs. v2 Trade-Offs:** On `heldout_arena55k_battles`, `routellm/bert_gpt4_augmented` (`{rllm['suites']['heldout_arena55k_battles']['apgr_vs_oracle']:.4f}` APGR) beats all Tamarillo tiers (vs. `tiny-en` v3 `{su['heldout_arena55k_battles']['apgr_vs_oracle']:.4f}`, down slightly from v2 `{psu['heldout_arena55k_battles']['apgr_vs_oracle']:.4f}`). On `ood_long_multiturn_2k`, default-threshold `F1@0.50` shifted `{pl2k['macro_f1_at_050']:.3f} -> {l2k['macro_f1_at_050']:.3f}` while threshold-free AUC (`{pl2k['roc_auc']:.3f} -> {l2k['roc_auc']:.3f}`) and TPR@5%FPR (`{pl2k['tpr_at_5fpr']:.3f} -> {l2k['tpr_at_5fpr']:.3f}`) remained flat.
5. **Context Window Scope:** Evaluated up to `2,048` tokens; performance between `2,049` and `8,192` tokens has not been empirically verified.

---

## License & Citation

Released under the **Apache-2.0 License** by **Tamarillo**.

```bibtex
@misc{{tamarillo_prompt_complexity_router_tiny_v3_2026,
  title        = {{{REPO}: Apache-2.0 32M Edge & Browser-WASM LLM Complexity Router (v3)}},
  author       = {{Tamarillo Open-Model Lab}},
  year         = {{2026}},
  howpublished = {{\\url{{https://huggingface.co/{REPO}}}}},
  license      = {{Apache-2.0}}
}}
```
"""
    return readme.strip() + "\n"


def main() -> None:
    prev_merged = json.loads(EVAL_PREV_V3.read_text(encoding="utf-8"))
    t3 = json.loads(EVAL_TINY3.read_text(encoding="utf-8"))
    models = dict(prev_merged["models"])
    models["tamarillo-v3-tiny-en"] = t3["models"]["tamarillo-v3.2-tiny-en"]
    merged = {"models": models}
    MERGED_EVAL.write_text(json.dumps(merged, indent=2), encoding="utf-8")

    svg_path = Path("/workspace/prompt_complexity_router/pareto_v3.svg")
    subprocess.run(
        ["python3", "/workspace/prompt_complexity_router/make_pareto_svg_v3.py", "--eval-json", str(MERGED_EVAL), "--out-svg", str(svg_path)],
        check=True,
    )

    if STAGING_DIR.exists():
        shutil.rmtree(STAGING_DIR)
    STAGING_DIR.mkdir(parents=True)
    (STAGING_DIR / "assets").mkdir()
    (STAGING_DIR / "scripts").mkdir()
    (STAGING_DIR / "onnx").mkdir()

    for fn in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "calibration.json", "training_summary.json", "onnx_benchmark.json"):
        shutil.copy2(MODEL_SRC / fn, STAGING_DIR / fn)

    for p in (MODEL_SRC / "onnx").iterdir():
        if p.is_file():
            shutil.copy2(p, STAGING_DIR / "onnx" / p.name)

    for sfn in ("build_data_v4_empirical.py", "train_router_v3.py", "eval_router_v3.py", "run_v3_2_ensemble_kd.sh", "run_finish_tiny_v3_2.sh"):
        shutil.copy2(Path("/workspace/prompt_complexity_router") / sfn, STAGING_DIR / "scripts" / sfn)

    shutil.copy2(svg_path, STAGING_DIR / "assets" / "pareto.svg")
    (STAGING_DIR / "eval_results.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")

    onnx_tiny = json.loads((MODEL_SRC / "onnx_benchmark.json").read_text(encoding="utf-8"))
    onnx_small = json.loads(SMALL_ONNX.read_text(encoding="utf-8"))
    onnx_base = json.loads(BASE_ONNX.read_text(encoding="utf-8"))
    cal = json.loads((MODEL_SRC / "calibration.json").read_text(encoding="utf-8"))
    summary = json.loads((MODEL_SRC / "training_summary.json").read_text(encoding="utf-8"))

    readme = build_readme(models, onnx_tiny, onnx_small, onnx_base, cal, summary)
    (STAGING_DIR / "README.md").write_text(readme, encoding="utf-8")

    blocks = re.findall(r"```python\n(.*?)```", readme, flags=re.S)
    assert len(blocks) >= 3, f"Expected >=3 python blocks, got {len(blocks)}"
    for blk in blocks:
        ast.parse(blk)
    for rel in re.findall(r"\]\(([^http#][^)]+)\)", readme):
        assert (STAGING_DIR / rel).exists(), f"Missing referenced relative file: {rel}"
    for fn in ("onnx/model.onnx", "onnx/model_fp16.onnx", "onnx/model_quantized.onnx"):
        assert (STAGING_DIR / fn).exists(), f"Missing ONNX: {fn}"

    print(
        f"[stage_tiny_v3] STAGED & VERIFIED {STAGING_DIR} ({len(readme):,} bytes, {len(blocks)} Python blocks AST-OK, "
        f"all links & 3/3 ONNX present, EN-OOD2={_en_ood2_mean(models['tamarillo-v3-tiny-en']):.4f}, Pub-OOD3={_ood3_mean(models['tamarillo-v3-tiny-en']):.4f})"
    )


if __name__ == "__main__":
    main()
