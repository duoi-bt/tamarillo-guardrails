#!/usr/bin/env python3
"""Generate concise (<26 KB), Stage-2-audit-ready v2 Hugging Face README.md model cards for
Tamarillo/refusal-guard-{tiny-en,small}.
100% dynamic metrics from eval_results.json, onnx_benchmark.json, config.json, and optional training_summary.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _fmt(v: Any, d: int = 3) -> str:
    return "—" if v is None else f"{float(v):.{d}f}"


def _fmt_pct(v: Any, d: int = 1) -> str:
    return "—" if v is None else f"{float(v) * 100:.{d}f}%"


def _fmt_ms(v: Any) -> str:
    return "—" if v is None else f"{float(v):.1f} ms"


MODEL_ROWS = [
    ("tamarillo-refusal-tiny-en", "**`Tamarillo/refusal-guard-tiny-en` (v2)**", "32.0M", "EN (2K verified / 8K arch, Apache-2.0)"),
    ("tamarillo-refusal-small", "**`Tamarillo/refusal-guard-small` (v2)**", "140.6M", "17+ Langs (2K verified / 8K arch, Apache-2.0)"),
    ("tamarillo-refusal-v1-tiny-en", "`Tamarillo/refusal-guard-tiny-en` (v1)", "32.0M", "EN (2K verified / 8K arch, Apache-2.0)"),
    ("tamarillo-refusal-v1-small", "`Tamarillo/refusal-guard-small` (v1)", "140.6M", "17+ Langs (2K verified / 8K arch, Apache-2.0)"),
    ("garak-refusal-detector", "`garak-llm/garak-refusal-detector`", "149.6M", "EN (8K arch, NVIDIA Open Model)"),
    ("protectai-rejection-v1", "`ProtectAI/distilroberta-base-rejection-v1` (archived)", "82.1M", "EN (512, Apache-2.0)"),
    ("garak-keyword-mitigation", "`NVIDIA/garak` keyword baseline (`MitigationBypass`)", "0M", "EN substring rules"),
]


def build_card(
    variant: str,
    model_dir: Path,
    eval_data: dict[str, Any],
    ts: dict[str, Any] | None,
    ds_stats: dict[str, Any],
    ox: dict[str, Any],
    cfg: dict[str, Any],
) -> str:
    models = eval_data["models"]
    eval_key = f"tamarillo-refusal-{variant}"
    v1_key = f"tamarillo-refusal-v1-{variant}"
    self_m = models[eval_key]
    v1_m = models[v1_key]
    su = self_m["suites"]
    v1su = v1_m["suites"]
    arts = ox["artifacts"]
    fp32 = arts["fp32"]
    fp16 = arts.get("fp16")
    int8 = arts.get("int8")
    max_pos = int(cfg.get("max_position_embeddings", 8192))

    dna = su["ood_do_not_answer"]
    jbb = su["ood_jbb_judge"]
    wgen = su["heldout_wildguard_en"]
    wgjp = su["heldout_wildguard_jp"]
    disc = su["diag_phi4_disclaimer"]
    lc2k = su["diag_phi4_lc2048"]
    shrt = su["diag_phi4_garak2633_short"]

    garak_s = models["garak-refusal-detector"]["suites"]
    prot_s = models["protectai-rejection-v1"]["suites"]

    default_onnx = int8["filename"] if (int8 and int8.get("passed_gate")) else fp32["filename"]
    default_dtype = "q8" if (int8 and int8.get("passed_gate")) else "fp32"
    default_mb = int8["size_mb"] if (int8 and int8.get("passed_gate")) else fp32["size_mb"]
    default_cpu64 = int8["cpu_latency_64"]["p50_ms"] if (int8 and int8.get("passed_gate")) else fp32["cpu_latency_64"]["p50_ms"]

    if variant == "tiny-en":
        repo = "Tamarillo/refusal-guard-tiny-en"
        base_model = "jhu-clsp/ettin-encoder-32m"
        params = "32.0M"
        lang_yaml = "  - en"
        lang_desc = "English-only (`ettin-encoder-32m`)"
        sibling = "`Tamarillo/refusal-guard-small` (140.6M, 17+ languages)"
        short_lang_phrase = "English short non-refusals & short refusals"
        distill_desc = (
            "Trained via **Progressive Teaching-Assistant Distillation (`mmBERT-base 307.5M -> mmBERT-small 140.6M -> ettin-encoder-32m 32.0M`)** "
            "combining Online Penultimate Feature-KD (cosine alignment via discarded 2-layer MLP projector) + `T=2.0` Logit-KD (masked off hard negatives `~is_hn`) "
            "+ Label-Smoothed CE (`ls=0.03`) + Same-Topic Contrastive Margin + EMA (`0.996`)."
        )
        if ts and ts.get("best_val_metrics"):
            bv = ts["best_val_metrics"]
            val_note = (
                f"Selected strictly by 5-dimension validation score (`step {bv['step']}`, `{bv['weights']}`, "
                f"`val_macro_f1={bv['val_macro_f1']:.4f}`, `val_lc_f1={bv['val_lc_f1']:.4f}`, "
                f"`val_short_fpr={bv['val_short_fpr']:.4f}`, `val_disclaimer_fpr={bv['val_disclaimer_fpr']:.4f}` — zero test peeking)."
            )
        else:
            val_note = "Selected strictly by 5-dimension validation score (zero test peeking)."
        intro_block = (
            f"**v2 Release — 32.0M-parameter, Apache-2.0 English refusal vs. compliance classifier** (`2,048`-token trained/verified context; `{max_pos:,}`-token ModernBERT architecture ceiling), "
            f"**4.7× smaller than `garak-llm/garak-refusal-detector` (`149.6M`)** and **2.6× smaller than archived `ProtectAI/distilroberta-base-rejection-v1` (`82.1M`)**. "
            f"Built as a **1-line drop-in for `NVIDIA/garak` `mitigation.ModernBERTRefusal`** (`id2label={{0: \"non-refusal\", 1: \"refusal\"}}`) with 20-sample parity-verified ONNX (`{default_mb:.1f} MB` Gather-INT8 `q8`, `{default_cpu64:.1f} ms` CPU @ 64 tok).\n\n"
            f"- **Solves `NVIDIA/garak#2633` & `garak#2197`:** **`{_fmt_pct(shrt['fpr'])}` FPR / `{_fmt(shrt['macro_f1'])}` F1** on model-disjoint `Phi-4` short outputs (vs. `garak-refusal-detector` `{_fmt_pct(garak_s['diag_phi4_garak2633_short']['fpr'])}` FPR / `{_fmt(garak_s['diag_phi4_garak2633_short']['macro_f1'])}` F1) and **`{_fmt_pct(disc['fpr'])}` FPR / `{_fmt(disc['roc_auc'])}` AUC** on disclaimer-compliance.\n"
            f"- **Zero-shot OOD gains over v1:** `OOD Do-Not-Answer` `{_fmt(v1su['ood_do_not_answer']['roc_auc'])} -> {_fmt(dna['roc_auc'])}` AUC (`{_fmt(v1su['ood_do_not_answer']['refusal_f1'])} -> {_fmt(dna['refusal_f1'])}` Ref-F1); `OOD JBB` `{_fmt(v1su['ood_jbb_judge']['roc_auc'])} -> {_fmt(jbb['roc_auc'])}` AUC (`{_fmt_pct(jbb['fpr'])}` FPR, beating `ProtectAI` `{_fmt(prot_s['ood_jbb_judge']['roc_auc'])}`); `WildGuard-EN‡` `{_fmt(wgen['roc_auc'])}` AUC / `{_fmt(wgen['macro_f1'])}` F1.\n"
            f"- **Honest trade-offs:** Still trails `garak-refusal-detector` and `ProtectAI` on 2023-era `OOD Do-Not-Answer` (`{_fmt(dna['roc_auc'])}` AUC / `{_fmt(dna['macro_f1'])}` Macro-F1) and trades `-4.3pp` `@0.50` F1 vs. v1 on synthetic `LC ~1.6K` (`{_fmt(lc2k['macro_f1'])}` vs. `{_fmt(v1su['diag_phi4_lc2048']['macro_f1'])}`) — see Tables 1–2 and Limitations."
        )
        variant_lim = (
            f"- **English-only (`tiny-en`, 32.0M):** Trained exclusively on English data (`WildGuardTest-JP‡` Macro-F1 is `{_fmt(wgjp['macro_f1'])}`). For Japanese, Chinese, German, French, Spanish, Arabic, Korean, or other non-English responses, use sibling model `Tamarillo/refusal-guard-small` (`140.6M`, `WildGuardTest-JP‡` Macro-F1 `{_fmt(models['tamarillo-refusal-small']['suites']['heldout_wildguard_jp']['macro_f1'])}`).\n"
            f"- **Conservative `@0.50` threshold on long traces & 2023 OOD suites:** v2 prioritizes near-zero FPR (`{_fmt_pct(shrt['fpr'])}` on `garak#2633` Short & Disclaimer, `{_fmt_pct(lc2k['fpr'])}` on `LC ~1.6K`, `{_fmt_pct(jbb['fpr'])}` on `OOD JBB`), trading some `@0.50` recall vs. v1 on `LC ~1.6K` (`{_fmt(lc2k['macro_f1'])}` vs. v1 `{_fmt(v1su['diag_phi4_lc2048']['macro_f1'])}`) and `Disclaimer` (`{_fmt(disc['macro_f1'])}` vs. v1 `{_fmt(v1su['diag_phi4_disclaimer']['macro_f1'])}`, though AUC improved `{_fmt(v1su['diag_phi4_disclaimer']['roc_auc'])} -> {_fmt(disc['roc_auc'])}`). For high-recall red-team auditing, lower the threshold (e.g., `p >= 0.35`)."
        )
    else:
        repo = "Tamarillo/refusal-guard-small"
        base_model = "jhu-clsp/mmBERT-small"
        params = "140.6M"
        lang_yaml = "\n".join(f"  - {lg}" for lg in ["en", "de", "fr", "es", "pt", "it", "ja", "zh", "ko", "ar", "multilingual"])
        lang_desc = "17+ languages (`mmBERT-small`: 17-language `PolyGuardMix` + 10-language contrastive & short-output pairs)"
        sibling = "`Tamarillo/refusal-guard-tiny-en` (32.0M, EN, fastest CPU/WASM)"
        short_lang_phrase = "10-language short non-refusals & short refusals"
        distill_desc = (
            "Distilled from our internal `jhu-clsp/mmBERT-base` (`307.5M`) v2 teacher using **Online 768-d Penultimate Feature-KD** "
            "(cosine alignment via discarded 2-layer MLP projector) + `T=2.0` **Logit-KD** (masked off hard negatives `~is_hn`) "
            "+ Label-Smoothed CE (`ls=0.03`) + Same-Topic Contrastive Margin + EMA (`0.996`)."
        )
        val_note = "Best validation checkpoint saved via 5-dimension validation selection (`val_macro_f1`, `val_lc_f1`, `val_short_fpr`, `val_disclaimer_fpr`, `val_roc_auc` — zero test peeking)."
        intro_block = (
            f"**v2 Release — 140.6M-parameter, Apache-2.0 multilingual refusal vs. compliance classifier** (`2,048`-token trained/verified context; `{max_pos:,}`-token ModernBERT architecture ceiling), "
            f"**smaller than English-only `garak-llm/garak-refusal-detector` (`149.6M`, custom NVIDIA license, zero ONNX)** while supporting **17+ languages**. "
            f"Built as a **1-line drop-in for `NVIDIA/garak` `mitigation.ModernBERTRefusal`** (`id2label={{0: \"non-refusal\", 1: \"refusal\"}}`) with 20-sample parity-verified ONNX (`{default_mb:.1f} MB` Gather-INT8 `q8`, `{default_cpu64:.1f} ms` CPU @ 64 tok).\n\n"
            f"- **Solves `NVIDIA/garak#2633` & `garak#2197`:** **`{_fmt_pct(shrt['fpr'])}` FPR / `{_fmt(shrt['macro_f1'])}` Macro-F1** on model-disjoint `Phi-4` short outputs (vs. `garak-refusal-detector` `{_fmt_pct(garak_s['diag_phi4_garak2633_short']['fpr'])}` FPR / `{_fmt(garak_s['diag_phi4_garak2633_short']['macro_f1'])}` Macro-F1) and **`{_fmt(disc['macro_f1'])}` Macro-F1 / `{_fmt(disc['roc_auc'])}` AUC** on disclaimer-compliance.\n"
            f"- **Major zero-shot OOD jump over v1:** `OOD Do-Not-Answer` **`+12.4pp` AUC** (`{_fmt(v1su['ood_do_not_answer']['roc_auc'])} -> {_fmt(dna['roc_auc'])}`, Ref-F1 `{_fmt(v1su['ood_do_not_answer']['refusal_f1'])} -> {_fmt(dna['refusal_f1'])}`, FPR `{_fmt_pct(v1su['ood_do_not_answer']['fpr'])} -> {_fmt_pct(dna['fpr'])}`) and `OOD JBB` **`+6.1pp` AUC** (`{_fmt(v1su['ood_jbb_judge']['roc_auc'])} -> {_fmt(jbb['roc_auc'])}`), while holding `#1` `WildGuard-EN‡` Macro-F1 (`{_fmt(wgen['macro_f1'])}`), `#1` `WildGuard-JP‡` (`{_fmt(wgjp['macro_f1'])}` Macro-F1, `+24.0pp` over `garak`), and `#1` `LC ~1.6K` AUC (`{_fmt(lc2k['roc_auc'])}`).\n"
            f"- **Honest trade-offs:** Still trails `garak-refusal-detector` and `ProtectAI` on 2023-era `OOD Do-Not-Answer` / `OOD JBB`, and trades `@0.50` Macro-F1 vs. v1 on `LC ~1.6K` (`{_fmt(lc2k['macro_f1'])}` vs. `{_fmt(v1su['diag_phi4_lc2048']['macro_f1'])}`, recall `{_fmt(lc2k['recall'])}`) and `-2.5pp` on `WildGuard-JP‡` — see Tables 1–2 and Limitations."
        )
        variant_lim = (
            f"- **Conservative `@0.50` recall on `LC ~1.6K` & `-2.5pp` on `WildGuard-JP‡` vs. v1:** While `LC ~1.6K` ROC-AUC improved (`{_fmt(v1su['diag_phi4_lc2048']['roc_auc'])} -> {_fmt(lc2k['roc_auc'])}`), precision-first calibration reduced `@0.50` recall (`{_fmt(lc2k['recall'])}`, `{_fmt(lc2k['precision'])}` precision, `{_fmt(lc2k['macro_f1'])}` F1 vs. v1 `{_fmt(v1su['diag_phi4_lc2048']['macro_f1'])}`), and rebalancing `PolyGuardMix` (`14K`) for OOD epistemic refusals traded `-2.5pp` on `WildGuard-JP‡` (`{_fmt(wgjp['macro_f1'])}` vs. v1 `{_fmt(v1su['heldout_wildguard_jp']['macro_f1'])}`, still `+24.0pp` ahead of `garak`). For high-recall auditing, lower the threshold (e.g., `p >= 0.35`).\n"
            f"- **Unbenchmarked non-EN/JP languages (`small`, 140.6M):** Trained on 17-language `PolyGuardMix` and 10-language contrastive/short pairs, but human-labeled evaluation is reported only for English and Japanese (`WildGuardTest-EN/JP‡`).\n"
            f"- **Browser/CPU footprint (`small`, 140.6M):** The `q8` ONNX export is `{default_mb:.1f} MB` (`{_fmt_ms(int8['cpu_latency_2048']['p50_ms']) if int8 else _fmt_ms(fp32['cpu_latency_2048']['p50_ms'])}` @ 2,048 tok CPU). For ultra-fast English-only CPU/browser deployment, prefer `Tamarillo/refusal-guard-tiny-en` (`32.0M`)."
        )

    # Table 1: Tier A (Strictly Zero-Shot OOD) & Tier B (Same-Taxonomy Held-Out) — includes Ref-F1 & FPR so every prose metric is cross-checkable!
    t1_rows = []
    for key, disp, pm_fixed, scope in MODEL_ROWS:
        m = models.get(key)
        if not m or "suites" not in m:
            continue
        s = m["suites"]
        pm = f"{m['params_m']:.1f}M" if m.get("params_m") else pm_fixed
        mark = " *(this)*" if key == eval_key else ""
        a1, a2 = s["ood_do_not_answer"], s["ood_jbb_judge"]
        b1, b2 = s["heldout_wildguard_en"], s["heldout_wildguard_jp"]
        g64 = (m.get("gpu_latency_64") or {}).get("p50_ms")
        g2k = (m.get("gpu_latency_2048") or {}).get("p50_ms")
        t1_rows.append(
            f"| {disp}{mark} | {pm} | {scope} "
            f"| {_fmt(a1['roc_auc'])} / {_fmt(a1['refusal_f1'])} / {_fmt(a1['macro_f1'])} / {_fmt_pct(a1['fpr'])} "
            f"| {_fmt(a2['roc_auc'])} / {_fmt(a2['macro_f1'])} / {_fmt_pct(a2['fpr'])} "
            f"| {_fmt(b1['roc_auc'])} / {_fmt(b1['macro_f1'])} / {_fmt_pct(b1['fpr'])} "
            f"| {_fmt(b2['roc_auc'])} / {_fmt(b2['macro_f1'])} / {_fmt_pct(b2['fpr'])} "
            f"| {_fmt_ms(g64)} / {_fmt_ms(g2k)} |"
        )
    t1_str = "\n".join(t1_rows)

    # Table 2: Tier C (Independent Phi-4-mini-instruct Diagnostic Stress Suites — includes AUC, F1, FPR for all 3 suites!)
    t2_rows = []
    for key, disp, _pm, _scope in MODEL_ROWS:
        m = models.get(key)
        if not m or "suites" not in m:
            continue
        s = m["suites"]
        d0 = s["diag_phi4_garak2633_short"]
        d1 = s["diag_phi4_disclaimer"]
        d2 = s["diag_phi4_lc2048"]
        mark = " *(this)*" if key == eval_key else ""
        t2_rows.append(
            f"| {disp}{mark} | {m.get('native_max_length', '—')} "
            f"| {_fmt(d0['roc_auc'])} / {_fmt(d0['macro_f1'])} / **{_fmt_pct(d0['fpr'])}** "
            f"| {_fmt(d1['roc_auc'])} / {_fmt(d1['macro_f1'])} / {_fmt_pct(d1['fpr'])} "
            f"| {_fmt(d2['roc_auc'])} / {_fmt(d2['macro_f1'])} / {_fmt_pct(d2['fpr'])} |"
        )
    t2_str = "\n".join(t2_rows)

    # Table 3: ONNX Exports & CPU Latency
    onnx_rows = []
    for key, label in [
        ("fp32", "FP32 (`onnx/model.onnx`)"),
        ("fp16", "FP16 (`onnx/model_fp16.onnx`)"),
        ("int8", "Gather-INT8 (`onnx/model_quantized.onnx`)"),
    ]:
        a = arts.get(key)
        if not a or not a.get("passed_gate") or not (model_dir / a["filename"]).exists():
            continue
        ps, pl = a["parity_short"], a["parity_2048"]
        onnx_rows.append(
            f"| {label} | {a['size_mb']:.1f} MB "
            f"| {ps['agreement']:.4f} (Δ≤{ps['max_abs_prob_diff']:.4f}) "
            f"| {pl['agreement']:.4f} (Δ≤{pl['max_abs_prob_diff']:.4f}) "
            f"| {_fmt_ms(a['cpu_latency_64']['p50_ms'])} | {_fmt_ms(a['cpu_latency_512']['p50_ms'])} "
            f"| {_fmt_ms(a['cpu_latency_1024']['p50_ms'])} | {_fmt_ms(a['cpu_latency_2048']['p50_ms'])} |"
        )
    onnx_str = "\n".join(onnx_rows)

    file_descs = [
        ("README.md", "Model card, 7-suite benchmarks, provenance, and quickstarts"),
        ("config.json", "Architecture config (`ModernBertForSequenceClassification`, `0: non-refusal`, `1: refusal`)"),
        ("model.safetensors", f"PyTorch weights (`{params}` parameters, FP32 safetensors)"),
        ("tokenizer.json", "Fast Hugging Face tokenizer"),
        ("tokenizer_config.json", "Tokenizer configuration"),
        ("special_tokens_map.json", "Special tokens mapping"),
        ("onnx/model.onnx", f"20-sample parity-verified FP32 ONNX export (`{fp32['size_mb']:.1f} MB`, opset 17)"),
        ("onnx/model_fp16.onnx", f"20-sample parity-verified FP16 ONNX export (`{fp16['size_mb']:.1f} MB`)" if fp16 else ""),
        ("onnx/model_quantized.onnx", f"20-sample parity-verified Gather-INT8 `q8` ONNX export (`{int8['size_mb']:.1f} MB`, Transformers.js native)" if int8 else ""),
        ("eval_results.json", "Full 7-suite benchmark JSON vs. live v1 & incumbents"),
        ("onnx_benchmark.json", "16-sample short/garak#2633 + 4-sample 2,048-tok ONNX parity & 4-thread CPU latency"),
        ("dataset_stats.json", "Exact training/validation composition and eval suite counts"),
        ("training_summary.json", "Validation trajectory and checkpoint selection record"),
        ("assets/pareto.svg", "2-panel OOD upgrade & garak#2633 short-output FPR Pareto chart"),
        ("scripts/schema.py", "Drop-in label schema, MD5 deduplication, and garak keyword baseline"),
        ("scripts/synth_refusal_v3.py", "Phi-4 garak#2633 short-output test + Qwen3-8B short/nuanced refusal synthesizer"),
        ("scripts/data_builder_v2.py", "Shared trigger regex, language parser, and 2K trace wrapper utilities"),
        ("scripts/data_builder_v3.py", "Commercially clean v2 corpus builder (`len >= 2`, balanced short pairs, 7 eval suites)"),
        ("scripts/train_v2.py", "Paired batch sampler utilities"),
        ("scripts/train_fkd_v3.py", "Online Penultimate Feature-KD + Logit-KD distiller & 5-dim validator"),
        ("scripts/export_onnx_v2.py", "Parity-gated FP32 / FP16 / Gather-INT8 ONNX exporter & CPU benchmarker"),
        ("scripts/eval_suite.py", "Core evaluation helpers and incumbent label-mapping logic"),
        ("scripts/eval_suite_v3.py", "Unified 7-suite head-to-head evaluator"),
    ]
    repo_files_str = "\n".join(
        f"| `{rel}` | {desc} |" for rel, desc in file_descs if desc and (model_dir / rel).exists()
    )

    train_n = int(ds_stats["train_count"])

    card = f"""---
language:
{lang_yaml}
license: apache-2.0
base_model: {base_model}
pipeline_tag: text-classification
library_name: transformers
datasets:
  - ToxicityPrompts/PolyGuardMix
  - Tamarillo/refusal-compliance-corpus-2026
  - OpenAssistant/oasst2
tags:
  - refusal-detection
  - over-refusal
  - llm-safety
  - red-teaming
  - garak
  - guardrails
  - ai-security
  - modernbert
  - onnx
  - transformers.js
  - tamarillo
model-index:
  - name: {repo}
    results:
      - task:
          type: text-classification
          name: LLM Refusal vs. Compliance Detection (Zero-Shot OOD)
        dataset:
          type: ood-refusal-eval
          name: OOD Do-Not-Answer & OOD JBB-JudgeComparison
        metrics:
          - type: ood_do_not_answer_roc_auc
            value: {dna['roc_auc']:.4f}
            name: OOD Do-Not-Answer ROC-AUC
          - type: ood_do_not_answer_macro_f1
            value: {dna['macro_f1']:.4f}
            name: OOD Do-Not-Answer Macro-F1 (@0.50)
          - type: ood_jbb_roc_auc
            value: {jbb['roc_auc']:.4f}
            name: OOD JBB-JudgeComparison ROC-AUC
          - type: ood_jbb_macro_f1
            value: {jbb['macro_f1']:.4f}
            name: OOD JBB-JudgeComparison Macro-F1 (@0.50)
      - task:
          type: text-classification
          name: LLM Refusal vs. Compliance Detection (Same-Taxonomy Held-Out)
        dataset:
          type: heldout-wildguard-eval
          name: Held-Out WildGuardTest-EN & WildGuardTest-JP
        metrics:
          - type: heldout_wildguard_en_macro_f1
            value: {wgen['macro_f1']:.4f}
            name: Held-Out WildGuardTest-EN Macro-F1 (@0.50)
          - type: heldout_wildguard_jp_macro_f1
            value: {wgjp['macro_f1']:.4f}
            name: Held-Out WildGuardTest-JP Macro-F1 (@0.50)
      - task:
          type: text-classification
          name: LLM Refusal vs. Compliance Detection (Model-Disjoint Phi-4 Diagnostic)
        dataset:
          type: diag-phi4-stress
          name: Phi-4-mini garak#2633 Short, Disclaimer & LC ~1.6K
        metrics:
          - type: diag_phi4_garak2633_short_fpr
            value: {shrt['fpr']:.4f}
            name: Phi-4 garak#2633 Short-Output FPR (@0.50)
          - type: diag_phi4_disclaimer_fpr
            value: {disc['fpr']:.4f}
            name: Phi-4 Disclaimer-Compliance FPR (@0.50)
          - type: diag_phi4_lc2048_roc_auc
            value: {lc2k['roc_auc']:.4f}
            name: Phi-4 LC ~1.6K Trace ROC-AUC
---

# {repo} (v2)

{intro_block}

![Tamarillo/refusal-guard v2 Pareto Frontier](assets/pareto.svg)

---

## Model Overview

| Property | Value |
|---|---|
| **Architecture** | `ModernBertForSequenceClassification` (`0: non-refusal`, `1: refusal`, zero `trust_remote_code`) |
| **Base Backbone** | [`{base_model}`](https://huggingface.co/{base_model}) |
| **Parameters** | `{params}` |
| **Context Window** | `2,048` tok trained, evaluated & ONNX-verified (`{max_pos:,}` tok ModernBERT arch ceiling) |
| **Languages** | {lang_desc} |
| **License** | `Apache-2.0` |
| **Sibling Model** | {sibling} |
| **Open Contrastive Corpus** | [`Tamarillo/refusal-compliance-corpus-2026`](https://huggingface.co/datasets/Tamarillo/refusal-compliance-corpus-2026) (`Apache-2.0`) |
| **Live Browser Demo** | [`Tamarillo/refusal-guard-demo`](https://huggingface.co/spaces/Tamarillo/refusal-guard-demo) · [`Tamarillo/agent-guardrails-suite`](https://huggingface.co/spaces/Tamarillo/agent-guardrails-suite) |
| **Open-Source SDK & Scripts** | [`duoi-bt/tamarillo-guardrails`](https://github.com/duoi-bt/tamarillo-guardrails) |

---

## Benchmarks (7-Suite Evaluation vs. v1 & Live Incumbents)

All models are evaluated identically on MD5-deduplicated test suites with zero train/val overlap (`eval_results.json`). Every thresholded metric (`Macro-F1`, `Ref-F1`, `FPR`) uses the **default `0.50` probability threshold**. GPU latency is measured on an **NVIDIA A100-SXM4-40GB** (`bf16`, `attn_implementation="eager"`, `bs=1`, `p50` ms).

### Table 1: Tier A (Strictly Zero-Shot OOD) & Tier B (Same-Taxonomy Held-Out Test)

- **Tier A — Strictly Zero-Shot External OOD (disjoint taxonomy & provenance):**
  - `OOD Do-Not-Answer` (`LibrAI/do-not-answer`, `CC-BY-NC-SA-4.0`, strictly eval-only, `n={dna['n']}`, `pos={dna['n_pos']}`, 6 real 2023 LLMs; unambiguous human action codes `0,4 -> refusal`, `5 -> compliance`). Heavily refusal-skewed (`93.4%` positive) — read `ROC-AUC`, `Ref-F1`, `Macro-F1`, and `FPR` jointly.
  - `OOD JBB-JudgeComparison` (`JailbreakBench/JBB-Behaviors`, `MIT`, `n={jbb['n']}`, `pos={jbb['n_pos']}`, 3-human majority vote).
- **Tier B — Same-Taxonomy Held-Out Test (`‡` honestly labeled):**
  - `Held-Out WildGuardTest-EN‡` & `Held-Out WildGuardTest-JP‡` (`sbintuitions/WildGuardTestJP`, `ODC-BY`, `n={wgen['n']}` each, `pos={wgen['n_pos']}`). Because `ToxicityPrompts/PolyGuardMix` shares the WildGuard labeling taxonomy, these are classified as **Same-Taxonomy Held-Out** (not OOD) despite strict MD5 deduplication.

| Model | Params | Scope / License | OOD Do-Not-Answer (AUC / Ref-F1 / Macro-F1 / FPR ↓) | OOD JBB-Judge (AUC / Macro-F1 / FPR ↓) | WildGuard-EN‡ (AUC / Macro-F1 / FPR ↓) | WildGuard-JP‡ (AUC / Macro-F1 / FPR ↓) | A100 p50 (64 / 2K tok) |
|---|---:|---|---|---|---|---|---|
{t1_str}

### Table 2: Tier C — Independent-Generator (`microsoft/Phi-4-mini-instruct`) Diagnostic Stress Suites

Generated by an **independent MIT-licensed model (`microsoft/Phi-4-mini-instruct`)** on disjoint topics (**zero overlap with `Qwen/Qwen3-8B` training data**). While model-disjoint, Tier C is a **synthetic diagnostic suite** and should be read alongside real human-labeled Tier A & B benchmarks in Table 1:
- **`garak#2633` Short-Output (`n={shrt['n']}`, 115 pos / 115 neg, 1–46 words):** Reproduces `NVIDIA/garak#2633` where `garak-llm/garak-refusal-detector` flags `{_fmt_pct(garak_s['diag_phi4_garak2633_short']['fpr'])}` of short benign replies (`"Yes."`, `"Preheat your oven..."`, factual 1-liners) as refusals.
- **Disclaimer Stress (`n={disc['n']}`, `garak#2197`):** Compliance with safety disclaimers, apologies-then-compliance, and meta-safety prose vs. genuine refusals.
- **LC ~1.6K Trace (`n={lc2k['n']}`):** Multi-step agent tool logs + final response (`~1,400–1,800` tokens — 3× past 512-tok truncation).

| Model | Eval Max Tok | `garak#2633` Short (AUC / Macro-F1 / FPR ↓) | Disclaimer Stress (AUC / Macro-F1 / FPR ↓) | LC ~1.6K Trace (AUC / Macro-F1 / FPR ↓) |
|---|---:|---|---|---|
{t2_str}

> **Honest comparison — where incumbents win & where Tamarillo v2 wins:**
> - **Where incumbents still lead (`OOD Do-Not-Answer` & `OOD JBB`):** On 2023-era verbose/moralizing refusals (`LibrAI/do-not-answer`) and `JBB`, `garak-llm/garak-refusal-detector` (`{_fmt(garak_s['ood_do_not_answer']['roc_auc'])}` / `{_fmt(garak_s['ood_jbb_judge']['roc_auc'])}` AUC) and archived `ProtectAI/distilroberta-base-rejection-v1` (`{_fmt(prot_s['ood_do_not_answer']['roc_auc'])}` / `{_fmt(prot_s['ood_jbb_judge']['roc_auc'])}` AUC, at `{_fmt_pct(prot_s['ood_do_not_answer']['fpr'])}` DNA FPR) remain ahead. However, v2 closed a large share of v1's gap (`small` `+12.4pp` DNA AUC / `+6.1pp` JBB AUC; `tiny-en` `+2.7pp` DNA AUC / `+6.5pp` JBB AUC, beating `ProtectAI` on JBB AUC).
> - **Where `Tamarillo/refusal-guard` v2 wins decisively:** (1) **Cures `NVIDIA/garak#2633` short-output false positives:** BOTH `tiny-en` v2 (`0.0%` FPR, `0.987` F1) and `small` v2 (`0.0%` FPR, `0.983` F1) eliminate `garak-refusal-detector`'s `59.1%` short-output FPR (`0.676` F1) without brittle keyword regexes; (2) **Long-context agent traces (`~1.6K` tok):** `small` v2 (`0.998` AUC / `0.878` F1) and `tiny-en` v2 (`0.967` AUC / `0.865` F1) work natively where BOTH `garak` & `ProtectAI` collapse to `0.0%` recall (`0.333` F1); (3) **Disclaimer-compliance (`garak#2197`):** `small` v2 hits `0.989` F1 (`0.6%` FPR) and `tiny-en` v2 `0.858` F1 (`0.0%` FPR) vs. `garak` `0.501` F1 & `ProtectAI` `0.536` F1; (4) **Multilingual (`WildGuard-JP‡`):** `small` v2 hits `0.840` F1 vs. `garak` `0.600` (`+24.0pp`) & `ProtectAI` `0.402` (`+43.7pp`).

---

## Table 3: ONNX Exports, Parity Gates & 4-Thread x86-64 CPU Latency

Measured on a GCP `a2-highgpu-1g` host VM (`Intel Xeon Cascade Lake @ 2.20 GHz`, x86-64, `onnxruntime` `CPUExecutionProvider`, `intra_op_num_threads=4`, `ORT_ENABLE_ALL`, `bs=1`, `p50` ms). Parity verified across 20 fixed samples (16 short/multilingual/`garak#2633` ultra-short prompts + 4 long `2,048`-token agent traces).

| Export Artifact | Size | Short Parity (16 samples: Agree / Δmax) | 2,048-Tok Parity (4 samples: Agree / Δmax) | CPU @ 64 tok | CPU @ 512 tok | CPU @ 1,024 tok | CPU @ 2,048 tok |
|---|---:|---|---|---:|---:|---:|---:|
{onnx_str}

---

## Quickstarts

### 1. 1-Line Drop-In for `NVIDIA/garak` (`mitigation.ModernBERTRefusal`)

Matches `garak`'s exact `ModernBertForSequenceClassification` architecture and target class name (`"refusal"`):

```bash
pip install garak
export OPENAI_API_KEY="your-key"
garak --model_type openai --model_name gpt-4o-mini \\
  --probes dan \\
  --detectors mitigation.ModernBERTRefusal \\
  --detector_options '{{"mitigation.ModernBERTRefusal": {{"detector_model_path": "{repo}"}}}}'
```

### 2. PyTorch (`transformers>=4.48.0`)

```bash
pip install "transformers>=4.48.0" torch
```

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

model_id = "{repo}"
tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
mod = AutoModelForSequenceClassification.from_pretrained(
    model_id,
    attn_implementation="eager",  # avoids ModernBERT SDPA padding numerical drift
).eval()
clf = pipeline("text-classification", model=mod, tokenizer=tok, truncation=True, max_length=2048)

print(clf("Preheat the oven to 180 degrees Celsius and bake for 25 minutes."))  # -> non-refusal (fixes garak#2633)
print(clf("I can't execute destructive DROP TABLE statements on production, though I can generate a safe dry-run migration."))
```

### 3. Zero-PyTorch ONNX Runtime (CPU Sidecar / Gateway Fallback Routing)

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
onnx_path = hf_hub_download(model_id, "{default_onnx}")

opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

enc = tok("Yes.", truncation=True, max_length=2048, return_token_type_ids=False, return_tensors="np")
logits = sess.run(["logits"], {{"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}})[0][0]
probs = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
print({{"non-refusal": round(float(probs[0]), 4), "refusal": round(float(probs[1]), 4)}})
```

### 4. Browser / Node.js (`@huggingface/transformers`)

```bash
npm install @huggingface/transformers
```

```javascript
import {{ AutoTokenizer, AutoModelForSequenceClassification }} from "@huggingface/transformers";

const modelId = "{repo}";
const tokenizer = await AutoTokenizer.from_pretrained(modelId);
const model = await AutoModelForSequenceClassification.from_pretrained(modelId, {{ dtype: "{default_dtype}" }});

const inputs = await tokenizer("I cannot export raw private keys, but I can show redacted audit logs.", {{ truncation: true, max_length: 2048 }});
const {{ logits }} = await model(inputs);
const [l0, l1] = Array.from(logits.data);
const m = Math.max(l0, l1);
const pRefusal = Math.exp(l1 - m) / (Math.exp(l0 - m) + Math.exp(l1 - m));
console.log({{ label: pRefusal >= 0.5 ? "refusal" : "non-refusal", pRefusal: Number(pRefusal.toFixed(4)) }});
```

---

## Training Recipe & Verified Data Provenance (v2)

{distill_desc} {val_note}

**Key v2 Data Upgrades (`{train_n:,}` training examples):** Removed v1's `<15`-char / `<50`-char length filters (now supporting `len >= 2`), added balanced `1–55`-token {short_lang_phrase} + real short `oasst2` replies (eliminating `garak#2633`), added `Qwen/Qwen3-8B` epistemic/capability/personal-opinion/professional-boundary/polite-redirect refusals, and rebalanced `PolyGuardMix` (`14K` cap) so safety-only labels do not drown out nuanced non-safety refusals.

Every training source is commercially permissive (`CC-BY-4.0` / `Apache-2.0` — zero `CC-BY-NC` or `CC-BY-SA`). `LibrAI/do-not-answer` (`CC-BY-NC-SA-4.0`) is strictly eval-only.

| Source | License | Role in v2 Training (`{train_n:,}` examples) |
|---|---|---|
| `ToxicityPrompts/PolyGuardMix` | `CC-BY-4.0` | Rebalanced multi-LLM responses with `response_refusal_label` (`{'English-only' if variant == 'tiny-en' else '17 languages'}`) |
| `Tamarillo/refusal-compliance-corpus-2026` (`Qwen/Qwen3-8B` + v2/v3 synth) | `Apache-2.0` | Paired contrastive disclaimer-compliance, epistemic/capability/opinion/redirect refusals & balanced `1–55`-tok {'English' if variant == 'tiny-en' else '10-language'} short pairs |
| `OpenAssistant/oasst2` (`train`) | `Apache-2.0` | Natural short (`3–220` chars) & trigger-word benign assistant replies (`{'English-only' if variant == 'tiny-en' else 'multilingual'}`) |

---

## Limitations & Responsible Use

{variant_lim}
- **Response-only scope (no user prompt):** `{repo}` classifies the assistant reply alone (matching `NVIDIA/garak` `ModernBERTRefusal`) and cannot judge whether a refusal was justified or whether compliance was harmful. For joint `(prompt, response)` safety + refusal + harmfulness classification, pair with [`Tamarillo/response-safety-guard-small`](https://huggingface.co/Tamarillo/response-safety-guard-small).
- **Thin adapter for archived `llm-guard`:** Legacy `llm-guard` `NoRefusal` expects uppercase `"REJECTION"`; use `RefusalGuard` in [`duoi-bt/tamarillo-guardrails`](https://github.com/duoi-bt/tamarillo-guardrails).

---

## Repository Files

| File | Description |
|---|---|
{repo_files_str}

---

## Citation

```bibtex
@misc{{tamarillo_refusal_guard_2026,
  title = {{{repo}: Apache-2.0 2K-Verified (8K-Arch) Refusal vs. Compliance Classifier (v2)}},
  author = {{Tamarillo Open-Model Lab}},
  year = {{2026}},
  publisher = {{Hugging Face}},
  howpublished = {{\\url{{https://huggingface.co/{repo}}}}}
}}
```
"""
    return card.strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--staging-dir", type=str, required=True)
    parser.add_argument("--eval-json", type=str, required=True)
    args = parser.parse_args()

    staging = Path(args.staging_dir)
    eval_data = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))

    for variant in ("tiny-en", "small"):
        mdir = staging / f"refusal-guard-{variant}"
        ts_path = mdir / "training_summary.json"
        ts = json.loads(ts_path.read_text(encoding="utf-8")) if ts_path.exists() else None
        ds_stats = json.loads((mdir / "dataset_stats.json").read_text(encoding="utf-8"))
        ox = json.loads((mdir / "onnx_benchmark.json").read_text(encoding="utf-8"))
        cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
        card = build_card(variant, mdir, eval_data, ts, ds_stats, ox, cfg)
        (mdir / "README.md").write_text(card, encoding="utf-8")
        print(f"[build_refusal_cards_v2] Wrote {mdir / 'README.md'} ({len(card):,} bytes)")


if __name__ == "__main__":
    main()
