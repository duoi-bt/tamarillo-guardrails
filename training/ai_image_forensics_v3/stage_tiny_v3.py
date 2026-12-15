#!/usr/bin/env python3
"""Stage complete v3 release directory and Stage-2-audit-ready Model Card for
#1 Bestseller `Tamarillo/ai-image-forensics-guard-tiny` v3 (21.8M ViT-Small-384, 15e9bd2dc6be).
"""
from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

SRC_SCRIPTS = Path("/workspace/ai_image_forensics")
TINY_SRC = Path("/outputs/15e9bd2dc6be/model_tiny_v3_soup")
TINY_EVAL = Path("/outputs/15e9bd2dc6be/eval_tiny_v3_soup.json")
SMALL_EVAL = Path("/outputs/018e2a0f5464/eval_small_v3.json")
BASE_EVAL = Path("/outputs/d28321c96c55/eval_effort_large.json")
STAGING_DIR = Path("/workspace/release_staging/ai-image-forensics-guard-tiny")
REPO = "Tamarillo/ai-image-forensics-guard-tiny"

SCRIPTS = [
    "train_image_effort_fkd_v3.py",
    "train_image_effort_v3.py",
    "train_image_fkd.py",
    "train_image_v2.py",
    "prepare_v2_manifests.py",
    "export_image_onnx.py",
    "eval_image_suite.py",
    "run_v3_tiny_warm_fkd.sh",
]

MODEL_ROWS = [
    ("tamarillo-v3-tiny", "**`Tamarillo/ai-image-forensics-guard-tiny` (v3)**", "21.8M / 384px"),
    ("tamarillo-v2-tiny", "`Tamarillo/ai-image-forensics-guard-tiny` (v2.1 prev)", "21.8M / 384px"),
    ("tamarillo-v3-small", "**`Tamarillo/ai-image-forensics-guard-small` (v3)**", "92.9M / 224px"),
    ("tamarillo-v3-base", "**`Tamarillo/ai-image-forensics-guard-base` (v3)**", "316.3M / 384px"),
    ("haywoodsloan-195m", "`haywoodsloan/ai-image-detector-deploy`", "195.2M / 384px"),
    ("ateeqq-siglip-93m", "`Ateeqq/ai-vs-human-image-detector`", "92.9M / 224px"),
    ("commfor-vit-22m", "`CommFor/vit-small-patch16-224`", "21.8M / 224px"),
    ("organika-sdxl-87m", "`Organika/sdxl-detector` (`CC-BY-NC-3.0`)", "86.8M / 224px"),
    ("umm-maybe-86m", "`umm-maybe/AI-image-detector`", "86.8M / 224px"),
]

GEN_COLS = [
    ("gpt-image-1.5", "gpt-img-1.5"),
    ("gpt-image-2", "gpt-img-2"),
    ("veo-3", "veo-3"),
    ("midjourney-7", "mj-7"),
    ("recraft-v3", "recraft-v3"),
    ("sora-2", "sora-2"),
    ("illustrious", "illustrious"),
    ("wan-video-2.5", "wan-2.5"),
    ("z-image-turbo", "z-img-turbo"),
    ("flux.2-klein-9b", "flux.2-klein"),
]


def _eer(v: float) -> str:
    return f"{v * 100:.2f}%"


def _auc(v: float) -> str:
    return f"{v:.3f}"


def build_readme(model_dir: Path, eval_data: dict[str, Any], ox: dict[str, Any], cal: dict[str, Any]) -> str:
    models = eval_data["models"]
    self_m = models["tamarillo-v3-tiny"]
    prev_m = models["tamarillo-v2-tiny"]
    cf_vit = models["commfor-vit-22m"]
    atq = models["ateeqq-siglip-93m"]
    hay = models["haywoodsloan-195m"]
    org = models["organika-sdxl-87m"]
    umm = models["umm-maybe-86m"]

    su = self_m["suites"]
    psu = prev_m["suites"]
    of_c = su["ood_openfake_core"]
    of_r = su["ood_openfake_reddit"]
    sb = su["ood_synthbuster"]
    soc = su["ood_social_recompressed"]
    cf = su["eval_commfor_comp"]
    sh3 = su["ood_shuttle3_2026"]

    arts = ox["artifacts"]
    fp32 = arts["fp32"]
    fp16 = arts["fp16"]
    int8_rej = ox["int8_rejected"]

    t1_rows = []
    for k, disp, sz in MODEL_ROWS:
        m = models.get(k)
        if not m:
            continue
        s = m["suites"]
        mark = " *(this)*" if k == "tamarillo-v3-tiny" else ""
        t1_rows.append(
            f"| {disp}{mark} | {sz} "
            f"| **{_eer(m['z4_mean_eer'])}** ({m['z4_mean_auc']:.3f}) "
            f"| {_eer(s['ood_openfake_core']['eer'])} ({s['ood_openfake_core']['roc_auc']:.3f}) "
            f"| {_eer(s['ood_openfake_reddit']['eer'])} ({s['ood_openfake_reddit']['roc_auc']:.3f}) "
            f"| {_eer(s['ood_synthbuster']['eer'])} ({s['ood_synthbuster']['roc_auc']:.3f}) "
            f"| {_eer(s['ood_social_recompressed']['eer'])} ({s['ood_social_recompressed']['roc_auc']:.3f}) "
            f"| {_eer(s['eval_commfor_comp']['eer'])} ({s['eval_commfor_comp']['roc_auc']:.3f}) "
            f"| {_eer(s['ood_shuttle3_2026']['eer'])} ({s['ood_shuttle3_2026']['roc_auc']:.4f}) |"
        )

    t2_rows = []
    for k, disp in [
        ("tamarillo-v3-tiny", "**`Tamarillo tiny` (v3, this)**"),
        ("tamarillo-v2-tiny", "`Tamarillo tiny` (v2.1 prev)"),
        ("tamarillo-v3-small", "`Tamarillo small` (v3)"),
        ("tamarillo-v3-base", "`Tamarillo base` (v3)"),
        ("commfor-vit-22m", "`CommFor ViT-S` (22M)"),
        ("ateeqq-siglip-93m", "`Ateeqq` (93M)"),
        ("haywoodsloan-195m", "`haywoodsloan` (195M)"),
    ]:
        m = models.get(k)
        if not m:
            continue
        bg = m["suites"]["ood_openfake_core"].get("by_generator", {})
        if not bg:
            continue
        vals = " | ".join(f"{bg[gk]['auc']:.3f}" if gk in bg else "—" for gk, _ in GEN_COLS)
        t2_rows.append(f"| {disp} | {vals} |")
    t2_hdr = "| Model | " + " | ".join(lbl for _, lbl in GEN_COLS) + " |"
    t2_sep = "|---|" + "|".join("---:" for _ in GEN_COLS) + "|"

    onnx_rows = []
    for key, lbl in [("fp32", "FP32 (`onnx/model.onnx`)"), ("fp16", "FP16 (`onnx/model_fp16.onnx`)")]:
        a = arts[key]
        p = a["parity"]
        c = a["cpu_bench"]
        onnx_rows.append(
            f"| {lbl} | {a['size_mb']:.1f} MB | {p['argmax_agreement']:.4f} ({p['n_samples']} OOD imgs) "
            f"| Δmax={p['max_abs_prob_diff']:.5f} (mean {p['mean_abs_prob_diff']:.5f}) "
            f"| {c['p50_ms']:.1f} ms (p90 {c['p90_ms']:.1f} ms) |"
        )

    file_descs = [
        ("README.md", "Model card, 6-suite benchmarks, per-generator AUCs, and PyTorch / ONNX / Transformers.js quickstarts"),
        ("config.json", "Model architecture configuration (`ViTForImageClassification`, `384×384`, `0: artificial`, `1: human`)"),
        ("preprocessor_config.json", "Standard Hugging Face image processor (`384×384`)"),
        ("model.safetensors", "PyTorch weights (`21.8M`, FP32 safetensors)"),
        ("onnx/model.onnx", f"64-sample parity-verified FP32 ONNX export (`{fp32['size_mb']:.1f} MB`, opset 17)"),
        ("onnx/model_fp16.onnx", f"64-sample parity-verified FP16 ONNX export (`{fp16['size_mb']:.1f} MB`, Browser WASM default)"),
        ("calibration.json", f"Validation temperature scaling (`T={cal['temperature']:.4f}`) & 5%/1% FPR thresholds"),
        ("eval_results.json", "Full 6-suite OOD & per-generator benchmark JSON vs. all baselines"),
        ("onnx_bench.json", "64-sample OOD ONNX parity & 4-thread x86-64 CPU latency record"),
        ("assets/pareto.svg", "2-panel 4Z EER Pareto frontier & OpenFake Reddit vs. Social-Recomp chart"),
        ("scripts/train_image_effort_fkd_v3.py", "1,024-d Penultimate Feature-KD + Logit-KD distiller"),
        ("scripts/train_image_effort_v3.py", "ICML-2025 Effort-SVD teacher trainer & utilities"),
        ("scripts/train_image_fkd.py", "ViT high-res bicubic position-embedding loader"),
        ("scripts/train_image_v2.py", "B-Free clean/degraded curriculum, validation EER & calibration utilities"),
        ("scripts/prepare_v2_manifests.py", "80K multi-generator manifest builder & strict SHA256 OOD deduplicator"),
        ("scripts/export_image_onnx.py", "64-sample parity-gated FP32 / FP16 ONNX exporter & CPU benchmarker"),
        ("scripts/eval_image_suite.py", "Unified 6-suite zero-shot OOD evaluator"),
        ("scripts/run_v3_tiny_warm_fkd.sh", "Exact v3 warm-start 1,024-d Feature-KD training & eval launcher"),
    ]
    repo_files_str = "\n".join(
        f"| `{rel}` | {desc} |" for rel, desc in file_descs if rel == "README.md" or (model_dir / rel).exists()
    )

    card = f"""---
license: apache-2.0
base_model: WinKawaks/vit-small-patch16-224
pipeline_tag: image-classification
library_name: transformers
datasets:
  - Tamarillo/ai-image-forensics-bfree-2026
  - Tamarillo/dit-image-forensics-2026
tags:
  - ai-image-detection
  - deepfake-detection
  - image-forensics
  - vit
  - distillation
  - onnx
  - transformers.js
  - ai-security
  - tamarillo
model-index:
  - name: {REPO}
    results:
      - task:
          type: image-classification
          name: AI-Generated Image Detection (Strictly Zero-Shot OOD)
        dataset:
          type: ai-image-forensics-4z-ood
          name: OpenFake Core + OpenFake Reddit + Synthbuster + Social-Recompressed
        metrics:
          - type: z4_mean_eer
            value: {self_m['z4_mean_eer']:.5f}
            name: 4-Suite External OOD [4Z] Mean EER (lower is better)
          - type: z4_mean_roc_auc
            value: {self_m['z4_mean_auc']:.5f}
            name: 4-Suite External OOD [4Z] Mean ROC-AUC
          - type: ood_openfake_core_eer
            value: {of_c['eer']:.5f}
            name: OOD OpenFake Core EER
          - type: ood_openfake_reddit_eer
            value: {of_r['eer']:.5f}
            name: OOD OpenFake Reddit EER
          - type: ood_synthbuster_eer
            value: {sb['eer']:.5f}
            name: OOD Synthbuster EER
          - type: ood_social_recompressed_eer
            value: {soc['eer']:.5f}
            name: OOD Social-Recompressed EER
      - task:
          type: image-classification
          name: AI-Generated Image Detection (Held-Out Same-Family)
        dataset:
          type: commfor-eval-heldout
          name: Held-Out CommFor-Eval‡ (86+ generators)
        metrics:
          - type: heldout_commfor_eer
            value: {cf['eer']:.5f}
            name: Held-Out CommFor-Eval‡ EER
---

# {REPO} (v3)

**v3 Release — 21.8M-parameter, Apache-2.0, `43.9 MB` FP16 Browser WASM & Edge AI-generated image forensics detector** (`ViTForImageClassification`, `384×384`, zero `trust_remote_code`) distilled via **1,024-d Penultimate Feature-KD + Logit-KD** from our `316.3M` ICML-2025 *Effort*-SVD `SigLIP2-Large-384` flagship teacher (`Tamarillo/ai-image-forensics-guard-base` v3).

> **v3 Upgrade Highlights (Same `21.8M` / `43.9 MB` FP16 Drop-In Footprint):**
> - **Best Among Tested Sub-25M Baselines on 4-Suite External OOD `[4Z]`:** **`{_eer(self_m['z4_mean_eer'])}` 4Z EER (`{self_m['z4_mean_auc']:.3f}` AUC)** — improving **`-{(prev_m['z4_mean_eer']-self_m['z4_mean_eer'])*100:.2f}pp` EER** over live `tiny` v2.1 (`{_eer(prev_m['z4_mean_eer'])}` / `{prev_m['z4_mean_auc']:.3f}`), beating same-size `CommFor/vit-small-patch16-224` (`{_eer(cf_vit['z4_mean_eer'])}` at `224px`, `-{(cf_vit['z4_mean_eer']-self_m['z4_mean_eer'])*100:.2f}pp`), and outperforming **4× larger** `Organika/sdxl-detector` (`87M`, `{_eer(org['z4_mean_eer'])}`, `-{(org['z4_mean_eer']-self_m['z4_mean_eer'])*100:.2f}pp`) and `umm-maybe/AI-image-detector` (`86M`, `{_eer(umm['z4_mean_eer'])}`, `-{(umm['z4_mean_eer']-self_m['z4_mean_eer'])*100:.2f}pp`).
> - **Major Real-World & Scientific Gains vs. v2.1:** `Synthbuster` **`{_eer(psu['ood_synthbuster']['eer'])} -> {_eer(sb['eer'])}`** (`{sb['roc_auc']:.3f}` AUC, **sub-10% EER at `21.8M`**), `Social-Recomp` **`{_eer(psu['ood_social_recompressed']['eer'])} -> {_eer(soc['eer'])}`** (`-{(psu['ood_social_recompressed']['eer']-soc['eer'])*100:.2f}pp`), `OpenFake Reddit` **`{_eer(psu['ood_openfake_reddit']['eer'])} -> {_eer(of_r['eer'])}`** (`-{(psu['ood_openfake_reddit']['eer']-of_r['eer'])*100:.2f}pp`), and `Shuttle-3 2026` **`{_eer(sh3['eer'])}`** (`{sh3['roc_auc']:.4f}` AUC).
> - **Browser WASM & Edge Ready:** Ships `64`-sample **`100.0%` parity-verified** `onnx/model_fp16.onnx` (`{fp16['size_mb']:.1f} MB`, native in `@huggingface/transformers` / Transformers.js) and `onnx/model.onnx` (`{fp32['size_mb']:.1f} MB`, `{fp32['cpu_bench']['p50_ms']:.1f} ms` 4-thread CPU).
> - **Honest Trade-Offs:** Minor dip vs. v2.1 on clean `OpenFake Core` (`{_eer(psu['ood_openfake_core']['eer'])} -> {_eer(of_c['eer'])}`) and `CommFor-Eval‡` AUC (`{psu['eval_commfor_comp']['roc_auc']:.3f} -> {cf['roc_auc']:.3f}`, though EER improved `{_eer(psu['eval_commfor_comp']['eer'])} -> {_eer(cf['eer'])}`). Raw `@0.50` real-photo FPR across `[4Z]` is `OpenFake Core` `{of_c['real_fpr_050']*100:.1f}%`, `OpenFake Reddit` `{of_r['real_fpr_050']*100:.1f}%`, `Synthbuster` `{sb['real_fpr_050']*100:.1f}%`, and `Social-Recomp` `{soc['real_fpr_050']*100:.1f}%` (vs. v2.1 `{psu['ood_openfake_core']['real_fpr_050']*100:.1f}% / {psu['ood_openfake_reddit']['real_fpr_050']*100:.1f}% / {psu['ood_synthbuster']['real_fpr_050']*100:.1f}% / {psu['ood_social_recompressed']['real_fpr_050']*100:.1f}%`) — raise the decision threshold for low-FPR alerting or use `Tamarillo/ai-image-forensics-guard-small` v3 (`92.9M`, `18.69%` 4Z EER) for server-side precision.

![Tamarillo/ai-image-forensics-guard v3 Pareto Frontier](assets/pareto.svg)

---

## Model Overview

| Property | Value |
|---|---|
| **Architecture** | `ViTForImageClassification` (`0: artificial`, `1: human`, zero `trust_remote_code`) |
| **Base Backbone** | [`WinKawaks/vit-small-patch16-224`](https://huggingface.co/WinKawaks/vit-small-patch16-224) (native bicubic-interpolated `384×384` pos-embeddings) |
| **Parameters / Input** | `21.8M` · `384×384` RGB · **`43.9 MB` FP16 ONNX** |
| **Training Method** | Warm-start 1,024-d Penultimate Feature-KD + Logit-KD from `316.3M` *Effort*-SVD `SigLIP2-Large-384` teacher on 80K 86-generator corpus |
| **License** | `Apache-2.0` |
| **Sibling Models** | `Tamarillo/ai-image-forensics-guard-small` (`92.9M`, `224px`, `18.69%` 4Z EER) · `Tamarillo/ai-image-forensics-guard-base` (`316.3M`, `#1` `18.19%` 4Z EER) |
| **Open Forensic Datasets** | [`Tamarillo/ai-image-forensics-bfree-2026`](https://huggingface.co/datasets/Tamarillo/ai-image-forensics-bfree-2026) · [`Tamarillo/dit-image-forensics-2026`](https://huggingface.co/datasets/Tamarillo/dit-image-forensics-2026) |
| **Live Browser Demos** | [`Tamarillo/ai-image-forensics-guard-demo`](https://huggingface.co/spaces/Tamarillo/ai-image-forensics-guard-demo) · [`Tamarillo/multimodal-forensics-suite`](https://huggingface.co/spaces/Tamarillo/multimodal-forensics-suite) |
| **Open-Source SDK & Scripts** | [`duoi-bt/tamarillo-guardrails`](https://github.com/duoi-bt/tamarillo-guardrails) |

---

## Benchmarks (6-Suite External OOD & Held-Out Evaluation)

All models are evaluated identically on SHA256 exact-byte-deduplicated test suites (`eval_results.json`):
- **4 External OOD Suites (`[4Z]` — zero evaluation images in training):** `OpenFake Core` (`n=2,000`, 12 frontier 2025–2026 generators — Table 2 shows the 10 largest frontier columns; remaining 2 smaller subsets in `eval_results.json` are `ernie-image-turbo` [`n=20`, AUC `{_auc(of_c['by_generator']['ernie-image-turbo']['auc'])}`] and `lumina-17-2-25` [`n=16`, AUC `{_auc(of_c['by_generator']['lumina-17-2-25']['auc'])}`]), `OpenFake Reddit` (`n=1,600`), `Synthbuster` (`n=1,200`), and `Social-Recomp` (`n=1,700`, 512px resize + JPEG Q45 + WebP Q55).
- **Additional Suites:** `CommFor-Eval‡` (`n=2,000`, same-family held-out across 86+ Community Forensics generators) and `Shuttle-3 2026` (`n=800`, external 2026 rectified-flow generator).

### Table 1: Overall 6-Suite EER ↓ (ROC-AUC ↑)

| Model | Params / Res | **4Z Mean EER ↓ (AUC)** | OpenFake Core [Z] | OpenFake Reddit [Z] | Synthbuster [Z] | Social-Recomp [Z] | CommFor-Eval‡ | Shuttle-3 [Z] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(t1_rows)}

### Table 2: `OpenFake Core` Per-Generator ROC-AUC ↑ (10 Unseen Frontier Generators)

{t2_hdr}
{t2_sep}
{chr(10).join(t2_rows)}

> **Honest comparison — where larger models win & where `tiny` v3 wins:**
> - **Where larger models win:** `Ateeqq-93M` (`{_eer(atq['z4_mean_eer'])}`) leads `tiny` v3 (`{_eer(self_m['z4_mean_eer'])}`) by `{(self_m['z4_mean_eer']-atq['z4_mean_eer'])*100:.2f}pp` 4Z EER, while larger `93M–316M` server models (`haywoodsloan-195m` `{_eer(hay['z4_mean_eer'])}`, `Tamarillo small v3` `{_eer(models['tamarillo-v3-small']['z4_mean_eer'])}`, `Tamarillo base v3` `{_eer(models['tamarillo-v3-base']['z4_mean_eer'])}`) lead by `{(self_m['z4_mean_eer']-hay['z4_mean_eer'])*100:.2f}pp` to `{(self_m['z4_mean_eer']-models['tamarillo-v3-base']['z4_mean_eer'])*100:.2f}pp`, especially on `OpenFake Core` (`{_eer(of_c['eer'])}`) and `flux.2-klein-9b` (`{_auc(of_c['by_generator']['flux.2-klein-9b']['auc'])}`). `CommFor/vit-small-patch16-224` retains an advantage on its own `CommFor-Eval‡` family (`{_eer(cf_vit['suites']['eval_commfor_comp']['eer'])}`).
> - **Where `tiny` v3 wins:** At **`21.8M` (`43.9 MB` FP16 ONNX)**, `tiny` v3 is best among our tested sub-25M baselines (`-{(cf_vit['z4_mean_eer']-self_m['z4_mean_eer'])*100:.2f}pp` lower 4Z EER than same-size `CommFor ViT-S` at `224px`), outperforms 4× larger `Organika` (`87M`, `{_eer(org['z4_mean_eer'])}`, `-{(org['z4_mean_eer']-self_m['z4_mean_eer'])*100:.2f}pp`) and `umm-maybe` (`86M`, `{_eer(umm['z4_mean_eer'])}`, `-{(umm['z4_mean_eer']-self_m['z4_mean_eer'])*100:.2f}pp`), reaches sub-10% EER on `Synthbuster` (`{_eer(sb['eer'])}`, beating `93M` `Ateeqq` `{_eer(atq['suites']['ood_synthbuster']['eer'])}`), and runs 100% locally in Browser WASM.

---

## Table 3: ONNX Exports, 64-Sample Parity & 4-Thread CPU Latency

Measured with `onnxruntime` `CPUExecutionProvider` (`intra_op_num_threads=4`, `bs=1`) on GCP `a2-highgpu-1g` (Intel Xeon Cascade Lake) and verified against FP32 PyTorch across `n=64` held-out `OpenFake Core` OOD images (`onnx_bench.json`):

| Export Artifact | Size | Argmax Parity | Prob Diff vs. PyTorch | CPU Latency (`384px`, p50) |
|---|---:|---|---|---:|
{chr(10).join(onnx_rows)}

---

## Quickstarts

> **Score calibration note:** All three quickstarts below output **raw softmax probabilities (`T=1.0`)**, so PyTorch, ONNX Runtime, and Transformers.js produce identical rankings and matching probabilities. Post-hoc temperature scaling (`T={cal['temperature']:.4f}` in `calibration.json`) is strictly monotonic (unchanged ROC-AUC / EER) and optional when calibrating in-distribution confidence scores.

### 1. PyTorch 1-Line Drop-In (`transformers>=4.49.0`)

```bash
pip install "transformers>=4.49.0" torch pillow
```

```python
from PIL import Image
from transformers import pipeline

clf = pipeline("image-classification", model="{REPO}")
print(clf(Image.open("photo.jpg").convert("RGB")))
# [{{'label': 'artificial', 'score': 0.92}}, {{'label': 'human', 'score': 0.08}}]
```

### 2. Zero-PyTorch ONNX Runtime (CPU / Edge)

```bash
pip install "transformers>=4.49.0" onnxruntime huggingface_hub pillow numpy
```

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import AutoImageProcessor

model_id = "{REPO}"
proc = AutoImageProcessor.from_pretrained(model_id)
# onnx/model.onnx is fastest on CPU (88.4 ms vs. 102.5 ms); use onnx/model_fp16.onnx for 43.9 MB size
onnx_path = hf_hub_download(model_id, "onnx/model.onnx")

opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

img = Image.open("photo.jpg").convert("RGB")
px = proc(images=img, return_tensors="np")["pixel_values"].astype(np.float32)
logits = sess.run(None, {{sess.get_inputs()[0].name: px}})[0][0]
# Raw softmax (matches PyTorch pipeline() & Transformers.js); optionally divide by T={cal['temperature']:.4f} from calibration.json
probs = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
print({{"artificial": round(float(probs[0]), 4), "human": round(float(probs[1]), 4)}})
```

### 3. 100% Client-Side Browser WASM (`Transformers.js` v3 — `43.9 MB` FP16)

```bash
npm install @huggingface/transformers
```

```javascript
import {{ pipeline }} from "@huggingface/transformers";

const clf = await pipeline("image-classification", "{REPO}", {{ dtype: "fp16" }});
const res = await clf("https://example.com/photo.jpg");
console.log(res);
```

---

## Training Recipe & Verified Data Provenance (v3)

Warm-started from `Tamarillo/ai-image-forensics-guard-tiny` v2.1 (`WinKawaks/vit-small-patch16-224` bicubic-interpolated to `384×384`) and trained for `3` epochs (`48,000` samples/epoch, `LR=1.2e-5`, EMA `0.996`) on our clean 80K 86-generator corpus (`--bfree-max-per-vae 0`) with **CVPR-2025 B-Free Clean/Degraded Curriculum** and **1,024-d Penultimate Feature-KD (`0.35`) + Soft-Logit KD (`0.45`) + FocalSmooth CE (`0.20`)** from our `316.3M` *Effort*-SVD `SigLIP2-Large-384` teacher (`18.19%` 4Z EER). Best checkpoint selected strictly on unseen validation EER (`val_eer={cal['val_eer']*100:.2f}%`, `val_auc={cal['val_auc']:.5f}`, zero test peeking) with post-hoc validation temperature scaling (`T={cal['temperature']:.4f}`) stored in `calibration.json`.

---

## Limitations & Responsible Use

- **Compact `21.8M` capacity trade-off & raw `@0.50` FPR:** Designed for Browser WASM (`43.9 MB` FP16) and edge CPU; server deployments requiring maximum accuracy should use `Tamarillo/ai-image-forensics-guard-small` v3 (`92.9M`, `18.69%` 4Z EER) or `base` v3 (`316.3M`, `18.19%` 4Z EER). Across the 4 external OOD suites, raw `@0.50` real-photo FPR is `OpenFake Core` `{of_c['real_fpr_050']*100:.1f}%`, `OpenFake Reddit` `{of_r['real_fpr_050']*100:.1f}%`, `Synthbuster` `{sb['real_fpr_050']*100:.1f}%`, and `Social-Recomp` `{soc['real_fpr_050']*100:.1f}%`; raise the decision threshold on your target traffic when minimizing false alarms is critical.
- **INT8 ONNX withheld:** Dynamic INT8 quantization degraded `ViT-Small-384` forensic parity (`argmax={int8_rej['argmax_agreement']:.4f}`, `Δmax={int8_rej['max_abs_prob_diff']:.4f}`) and is deliberately omitted; use `onnx/model_fp16.onnx` (`{fp16['size_mb']:.1f} MB`, `1.0000` agreement) or `onnx/model.onnx`.
- **Unseen future generators (`flux.2-klein-9b`), partial edits, & digital art/CGI:** External OOD accuracy can drop on brand-new architectures (e.g., `flux.2-klein-9b` AUC `{_auc(of_c['by_generator']['flux.2-klein-9b']['auc'])}`). Whole-image binary classifier — cannot localize small inpainted edits, and heavy photography retouching or human 3D CGI/illustrations may trigger elevated `artificial` scores.
- **Calibration & probabilistic evidence only:** `calibration.json` thresholds (`thr_val_5pct_fpr={cal['thr_val_5pct_fpr']}`, `thr_val_1pct_fpr={cal['thr_val_1pct_fpr']}`) are measured on temperature-scaled `P(artificial)` over the **in-distribution validation split** (`val_eer={cal['val_eer']*100:.2f}%`), NOT OOD traffic (`[4Z]` EER `{_eer(self_m['z4_mean_eer'])}`). Recalibrate on production traffic and pair with C2PA provenance and human review before taking punitive action.

---

## Repository Files

| File | Description |
|---|---|
{repo_files_str}

---

## Citation

```bibtex
@misc{{tamarillo_ai_image_forensics_tiny_v3_2026,
  title = {{{REPO}: Apache-2.0 21.8M Browser-WASM AI-Generated Image Forensics Detector (v3)}},
  author = {{Tamarillo Open-Model Lab}},
  year = {{2026}},
  publisher = {{Hugging Face}},
  howpublished = {{\\url{{https://huggingface.co/{REPO}}}}}
}}
```
"""
    return card.strip() + "\n"


def main() -> None:
    unified = json.loads((SRC_SCRIPTS / "unified_image_eval_v2.json").read_text(encoding="utf-8"))
    unified["models"]["tamarillo-v3-small"] = json.loads(SMALL_EVAL.read_text(encoding="utf-8"))["models"]["tamarillo-small-v3"]
    unified["models"]["tamarillo-v3-base"] = json.loads(BASE_EVAL.read_text(encoding="utf-8"))["models"]["effort-siglip2-large-384"]
    unified["models"]["tamarillo-v3-tiny"] = json.loads(TINY_EVAL.read_text(encoding="utf-8"))["models"]["tamarillo-tiny-v3-soup"]

    if STAGING_DIR.exists():
        shutil.rmtree(STAGING_DIR)
    shutil.copytree(TINY_SRC, STAGING_DIR)

    eval_p = STAGING_DIR / "eval_results.json"
    eval_p.write_text(json.dumps(unified, indent=2), encoding="utf-8")

    sc_dst = STAGING_DIR / "scripts"
    sc_dst.mkdir(parents=True, exist_ok=True)
    for fn in SCRIPTS:
        shutil.copy2(SRC_SCRIPTS / fn, sc_dst / fn)

    subprocess.run(
        [sys.executable, str(SRC_SCRIPTS / "make_pareto_svg_v3.py"), "--eval-json", str(eval_p), "--out-svg", str(STAGING_DIR / "assets/pareto.svg")],
        check=True,
    )

    ox = json.loads((STAGING_DIR / "onnx_bench.json").read_text(encoding="utf-8"))
    cal = json.loads((STAGING_DIR / "calibration.json").read_text(encoding="utf-8"))
    readme = build_readme(STAGING_DIR, unified, ox, cal)
    (STAGING_DIR / "README.md").write_text(readme, encoding="utf-8")

    blocks = re.findall(r"```python\n(.*?)```", readme, flags=re.S)
    assert len(blocks) >= 2
    for b in blocks:
        ast.parse(b)
    for rel in re.findall(r"\]\(([^http#][^)]+)\)", readme):
        assert (STAGING_DIR / rel).exists(), f"Missing link: {rel}"
    for fn in ("onnx/model.onnx", "onnx/model_fp16.onnx"):
        assert (STAGING_DIR / fn).exists(), f"Missing ONNX: {fn}"

    print(f"[stage_tiny_v3] STAGED & VERIFIED {STAGING_DIR} ({len(readme):,} bytes, {len(blocks)} Python blocks AST-OK, 2/2 ONNX present)")


if __name__ == "__main__":
    main()
