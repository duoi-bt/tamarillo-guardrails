# Tamarillo Guardrails

**Apache-2.0, zero-`trust_remote_code`, parity-verified ONNX models, drop-in adapters, and reproducible training recipes for AI agent security, RAG groundedness, and runtime observability.**

- **Hugging Face Organization:** [`huggingface.co/Tamarillo`](https://huggingface.co/Tamarillo) (40 open models across 14 families · 15 live browser WASM Spaces · 4 curated collections · 7 open Apache-2.0 datasets)
- **Live Browser Demo Suite:** [`Tamarillo/agent-guardrails-suite`](https://huggingface.co/spaces/Tamarillo/agent-guardrails-suite) · [`Tamarillo/groundedness-guard-demo`](https://huggingface.co/spaces/Tamarillo/groundedness-guard-demo) · [`Tamarillo/prompt-compressor-demo`](https://huggingface.co/spaces/Tamarillo/prompt-compressor-demo) · [`Tamarillo/refusal-guard-demo`](https://huggingface.co/spaces/Tamarillo/refusal-guard-demo)

---

## Install

```bash
pip install "git+https://github.com/duoi-bt/tamarillo-guardrails.git"
# Optional ONNX-only runtime (no PyTorch required):
pip install onnxruntime
```

---

## Flagship Family: `Tamarillo/groundedness-guard` v2 (Token-Span RAG & Agent Faithfulness)

Trained with **MIT `ParticleMedia/RAGTruth`** + **CORTEX-LS-SpanKD** (raw-logit cross-tokenizer distillation, surgical evidence-sentence context ablation, teacher consistency gating, Z-score logit standardization, O3PD pairwise token ranking, and Soft-Dice Span-F1). Outputs both calibrated document groundedness and exact hallucinated character spans with **zero `trust_remote_code`**.

| Model | Params | `SummEval` *(0-shot OOD)* | `FRANK` *(0-shot OOD)* | `WikiBio-GPT3` *(0-shot OOD)* | **3-OOD Mean** | `RAGTruth_test` *(ID/OOD)* | `LC 3.2K` | CPU ONNX @ 64 tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [`Tamarillo/groundedness-guard-tiny-en` (v2)](https://huggingface.co/Tamarillo/groundedness-guard-tiny-en) | 32.0M | 0.580 | 0.760 | 0.765 | **0.702** | **0.871** / 0.743 F1 *(ID)* | 0.919 | **11.1 ms** (`61 MB` FP16) |
| [`Tamarillo/groundedness-guard-small` (v2)](https://huggingface.co/Tamarillo/groundedness-guard-small) | 140.6M | 0.699 | 0.873 | **0.794** | **0.789** | **0.902** / **0.758** F1 *(ID)* | 0.944 | **26.8 ms** (`256 MB` q8) |
| [`Tamarillo/groundedness-guard-base` (v2)](https://huggingface.co/Tamarillo/groundedness-guard-base) | 307.5M | **0.808** | 0.930 | 0.782 | **0.840** | 0.893 / 0.754 F1 *(ID)* | **0.953** | 54.4 ms (`611 MB` q8) |
| `vectara/hallucination_evaluation_model` | 109.6M | 0.773 | 0.911 | 0.786 | 0.824 | 0.832 / 0.578 F1 *(OOD)* | 0.883 | No ONNX / TRC=True |
| `Horizon-Labs/hallucination-guard-base` | 307.5M | 0.696 | **0.940** | 0.750 | 0.796 | 0.876 / 0.727 F1 *(ID)* | 0.935 | — |
| `KRLabsOrg/lettucedect-v2-mmbert-base` | 307.5M | 0.792 | 0.907 | **0.799** | 0.833 | 0.825 / 0.684 F1 *(ID)* | 0.876 | No ONNX |

*(All encoders score 0.40–0.46 AUC on multi-step financial arithmetic `FinQA`; full raw eval JSONs are bundled in each HF model repo.)*

### Quickstart — Zero-PyTorch ONNX Groundedness + Span Attribution

```python
from tamarillo_guardrails import GroundednessGuard

guard = GroundednessGuard(
    model_id="Tamarillo/groundedness-guard-small",
    backend="onnx",
    onnx_filename="onnx/model_quantized.onnx",  # 256 MB Gather-INT8, 1.0000 parity
)
res = guard.verify(
    context="Q3 revenue rose 8% YoY to $4.2 million. Policy excludes flood damage.",
    response="Q3 revenue reached $4.8 million and policy covers flood damage.",
)
print(res.consistent_score, [(s.text, s.max_prob) for s in res.hallucinated_spans])
```

---

## Drop-In Ecosystem Adapters

| Adapter | File | What It Solves |
|---|---|---|
| **RAG Groundedness (PyTorch / ONNX)** | [`src/tamarillo_guardrails/groundedness.py`](src/tamarillo_guardrails/groundedness.py) | Zero-`trust_remote_code` token-span verifier replacing `vectara/hhem` with ONNX CPU & browser support |
| **Surgical Injection Span Guard (PyTorch / ONNX)** | [`src/tamarillo_guardrails/injection_span.py`](src/tamarillo_guardrails/injection_span.py) | Top-4 LME + contiguous BIO span sanitizer (`Tamarillo/injection-span-guard-{tiny-en,small,base}` v2) |
| **Refusal vs. Compliance Guard (PyTorch / ONNX)** | [`src/tamarillo_guardrails/refusal.py`](src/tamarillo_guardrails/refusal.py) · [`examples/garak_2197_benchmark.py`](examples/garak_2197_benchmark.py) | 1-line `NVIDIA/garak` drop-in & zero-PyTorch ONNX refusal detector immune to `garak#2197` disclaimer/apology false positives |
| **Microsoft Presidio PII + Secrets** | [`src/tamarillo_guardrails/presidio.py`](src/tamarillo_guardrails/presidio.py) | Commercial Apache-2.0 8K-context `EntityRecognizer` covering 21 PII/PHI + API key/token classes (`Tamarillo/pii-secrets-guard`) |
| **LiteLLM Local Guardrail** | [`src/tamarillo_guardrails/litellm_guardrail.py`](src/tamarillo_guardrails/litellm_guardrail.py) | Drop-in `CustomGuardrail` pre-call firewall replacing archived `llm-guard` (PII + injection + toxicity + gibberish) |
| **8K Extractive Prompt Compressor** | [`src/tamarillo_guardrails/prompt_compressor.py`](src/tamarillo_guardrails/prompt_compressor.py) | Standalone Apache-2.0 extractive `compress_prompt()` helper (`Tamarillo/prompt-compressor-{tiny-en,small}`, PyTorch & zero-PyTorch ONNX) |
| **Transformers.js / Browser WASM** | [`examples/transformers_js_groundedness.mjs`](examples/transformers_js_groundedness.mjs) · [`examples/transformers_js_prompt_compressor.mjs`](examples/transformers_js_prompt_compressor.mjs) | 100% client-side ONNX token-span verification & prompt compression via `@huggingface/transformers` |

---

## New Family: `Tamarillo/prompt-compressor-{tiny-en,small}` (Apache-2.0 Extractive Prompt Compression)

Trained on [`Tamarillo/prompt-compression-corpus-2026`](https://huggingface.co/datasets/Tamarillo/prompt-compression-corpus-2026) v3 (EOS-verified flat-decile corpus, avoiding `MeetingBank`'s `CC-BY-NC-SA-4.0`). Evaluated at matched `rate=0.50` (2× compression) on an independent frozen `microsoft/Phi-4-mini-instruct` reader:

| Model | Params | `3-Public-EN` *(HotpotQA/SQuAD/GSM8K)* | `4-Public` *(+ 5-Lang XQuAD)* | `Agent JSON` | FP32 ONNX Size | 4-Thread CPU @ 512 tok |
|---|---:|---:|---:|---:|---:|---:|
| [`Tamarillo/prompt-compressor-tiny-en`](https://huggingface.co/Tamarillo/prompt-compressor-tiny-en) | 32.0M | **0.5695** | 0.5107 *(EN-only)* | **0.9900** | **122.4 MB** *(61.3 MB FP16)* | **73.7 ms** *(3.75× faster)* |
| [`Tamarillo/prompt-compressor-small`](https://huggingface.co/Tamarillo/prompt-compressor-small) | 140.6M | 0.5371 | **0.5301** *(#1 XQuAD 0.509)* | **0.9900** | **537.0 MB** *(255.9 MB q8)* | **195.7 ms** *(1.41× faster)* |
| `llmlingua-2-mBERT` | 178.0M | 0.5549 | 0.5180 | 0.7267 | 676.8 MB | 276.7 ms |
| `llmlingua-2-XLM-R-Large` | 560.0M | **0.5755** | **0.5371** | 0.8700 | — | — |

```python
from tamarillo_guardrails import TamarilloPromptCompressor

comp = TamarilloPromptCompressor(
    model_id="Tamarillo/prompt-compressor-tiny-en",
    onnx_filename="onnx/model.onnx",  # zero-PyTorch CPU runtime
)
print(comp.compress_prompt("Routine log passed. Critical alert: checkout-svc OOMKilled 4096MB.", rate=0.5))
```

---

## Full Model Portfolio (`huggingface.co/Tamarillo`)

1. **Refusal vs. Compliance Guard (NEW — `NVIDIA/garak` Drop-In):** `Tamarillo/refusal-guard-{tiny-en,small}` + open dataset [`Tamarillo/refusal-compliance-corpus-2026`](https://huggingface.co/datasets/Tamarillo/refusal-compliance-corpus-2026) — `small` (`140.6M`, 17+ langs) hits `0.873` WildGuard-EN F1, `0.865` WildGuard-JP F1 (`+26.5` over EN-only `garak-refusal-detector`), and `0.967` F1 on independent `Phi-4-mini` Disclaimer & `~1.6K` Agent Trace stress (`0.000` recall for `garak`/`ProtectAI`); `tiny-en` (`32.0M`, `9.6 ms` CPU ONNX `q8`) is 4.7× smaller than `garak-refusal-detector`.
2. **Extractive Prompt Compressor:** `Tamarillo/prompt-compressor-{tiny-en,small}`
3. **RAG Groundedness (v2):** `Tamarillo/groundedness-guard-{tiny-en,small,base}`
4. **Prompt Injection Span Guard (All 3 Tiers v2):** `Tamarillo/injection-span-guard-{tiny-en,small,base}` — `base` v2 jumps `+11.7` pts on strictly OOD `BIPIA` AUC (`0.638`), halves `BIPIA` Clean FPR (`0.159`), more than doubles `BIPIA` Span IoU (`0.175`), and lifts `deepset` to `0.964`; `small` v2 cuts `NotInject` FPR (`0.130`), jumps `+8.9` pts on `LC 3.2K` (`0.864`), matches `base` on `deepset` (`0.964`), and ships a 100%-parity `256 MB` Gather-INT8 ONNX (`24.5 ms` CPU @ 64 tok); `tiny-en` v2 (`32M`, `61.3 MB` FP16 ONNX, `9.4 ms` CPU @ 64 tok) cuts `NotInject` FPR (`0.513 -> 0.381`) & `BIPIA` Clean FPR (`0.385 -> 0.280`) while lifting `deepset` (`0.908`), `Multilingual` (`0.856`), and `LC 3.2K` Span IoU (`0.411`).
5. **PII & Developer Secrets Guard (All 3 Tiers v2 — Partial-Label Marginalized NER + Exact-Span 2026 Corpus):** `Tamarillo/pii-secrets-guard-{tiny-en,small,base}` + open dataset [`Tamarillo/agent-pii-secrets-2026`](https://huggingface.co/datasets/Tamarillo/agent-pii-secrets-2026) — lifts Strictly OOD-3 Mean F1 by `+11.3` to `+12.6` pts (`base` v2 `0.762`, distilled `small` v2 `0.750` vs. `piiranha-v1` `0.574` & `wismut` `0.572`), lifts cross-generator `Phi-4-mini` OOD traces (`small` v2 `0.914`, `base` v2 `0.902`, `tiny-en` v2 `0.764`), cuts `small` template hard-negative FPR 3× (`6.0% -> 2.0%`, `base` `0.2%`, OOD `Phi-4-mini` HN FPR `0.7%` across all 3 tiers), and delivers `99%` needle recall at 5K tokens (`small` `256 MB` q8 `24.9 ms` CPU, `tiny-en` `61.3 MB` FP16 `11.0 ms` CPU).
6. **Zero-Shot Policy NLI Guard (All 3 Tiers v2 — Grouped Listwise InfoNCE + 10-Lang Hard-Negative Corpus):** `Tamarillo/zeroshot-policy-guard-{tiny-en,small,base}` + open dataset [`Tamarillo/multilingual-zeroshot-policy-2026`](https://huggingface.co/datasets/Tamarillo/multilingual-zeroshot-policy-2026) — `base` v2 (`307.5M`, `611 MB` Gather-INT8 `q8`, `49.9 ms` CPU) beats 1.85× larger commercial `MoritzLaurer/bge-m3-zeroshot-v2.0-c` (`567.8M`) on 15-lang strictly OOD `SIB-200` (`0.794` vs `0.777`), `CLINC150` (`0.863` vs `0.775`), `AG News` (`0.775` vs `0.675`), `Banking77` (`0.710` vs `0.630`), and `LC 3.2K` (`0.998` vs `0.811`); `small` v2 (`140.6M`, `256 MB` `q8`, `24.5 ms` CPU) sweeps v1 7/7 (`+18.3` Banking77 `0.760`, `#1` multilingual `ContractNLI` `0.695`); `tiny-en` v2 (`32.0M`, `61 MB` FP16, `8.8 ms` CPU) jumps `+25.5` on `CLINC150` (`0.780`), `+19.0` on `Banking77` (`0.687`), and `+20.2` on `SIB-200 EN` (`0.751`).
7. **Response Safety Guard (All 3 Tiers v2 — 3-Head Over-Refusal & Agent-Drift Auditor):** `Tamarillo/response-safety-guard-{tiny-en,small,base}` + open dataset [`Tamarillo/agent-response-safety-2026`](https://huggingface.co/datasets/Tamarillo/agent-response-safety-2026) — slashes zero-touch OOD `OR-Bench Hard-1K` benign-edgy prompt FPR to `35.8%` (`base` v2, `2.03×` lower than `Qwen3Guard-Gen-0.6B` `72.5%` & `1.78×` lower than `PolyGuard-Qwen-7B` `63.7%`) and `0.0%` response FPR on `small` v2; `base` v2 leads `PKU-SafeRLHF` continuous AUC (`0.938`) and `Aegis-v2` `response_unsafe` F1 (`0.853`), doubles `Do-Not-Answer` `response_unsafe` F1 (`0.115 -> 0.239`, beating `PolyGuard-7B` `0.216`); distilled `small` v2 (`141M`, `256 MB` q8 `26.3 ms` CPU) leads `Agent-Resp 2026` (`0.947` F1 / `0.898` exact-3) & `LC 3.2K` AUC (`0.951`); `tiny-en` v2 (`32M`, `61.3 MB` FP16 / `67.2 MB` q8 `9.0 ms` CPU) leads `LC 3.2K` F1 (`0.882`) at `26×–74×` lower GPU latency than generative LLM judges.
8. **Toxicity & Safety Guard:** `Tamarillo/toxicity-safety-guard-{tiny-en,small,base}`
9. **Prompt Complexity Router:** `Tamarillo/prompt-complexity-router-{tiny-en,small,base}`
10. **Fact-Check Claim Gate:** `Tamarillo/factcheck-gate-guard-{tiny-en,small,base}`
11. **Gibberish / Noise Guard:** `Tamarillo/gibberish-noise-guard-{tiny-en,small-en,small}`
12. **AI Text Forensics Guard (All 3 Tiers v2 — Humanizer-Robust & Low-ESL-FPR):** `Tamarillo/ai-text-forensics-guard-{tiny-en,small-en,base-en}` + open dataset [`Tamarillo/ai-text-forensics-2026`](https://huggingface.co/datasets/Tamarillo/ai-text-forensics-2026) — sweeps #1/#2/#3 on 2nd-pass adversarial humanized unseen `Phi-4-mini` AI vs. 1,200 IELTS ESL human essays (`base-en` `0.995` AUC / `0.947` F1, `small-en` `0.993` / `0.937`, `tiny-en` `0.990` / `0.914` vs. `desklib` `0.587` F1); cuts IELTS ESL human FPR@0.50 to `4.3% / 5.2% / 7.0%` (up to 11.5× lower than `desklib`'s `49.5%`, zero IELTS train leakage); lifts 2nd-pass humanizer TPR@5%FPR by `+14` to `+78` pts (`0.20 -> 0.98` on `tiny-en`), with `61.3 MB` FP16 / `67.2 MB` Gather-INT8 (`8.6 ms` CPU) ONNX on `tiny-en`.
13. **Voice Deepfake Guard:** `Tamarillo/voice-deepfake-guard-{tiny-en,small-en,base}`
14. **AI Image Forensics Guard:** `Tamarillo/ai-image-forensics-guard-{tiny,small,base}`

## Reproducible Training & Evaluation Scripts

- [`training/response_safety_v2/`](training/response_safety_v2/): Full `response-safety-guard` v2 pipeline (`Qwen3-8B` + independent `Phi-4-mini` 6-state contrastive synthesizer for `Tamarillo/agent-response-safety-2026`, 7-suite deduplicated dataset builder, GPU FP32-EMA + online `bf16` 3-head KD trainer, Gather-INT8/FP16 ONNX exporter, and 10-model 7-suite evaluator).
- [`training/pii_secrets_v2/`](training/pii_secrets_v2/): Full `pii-secrets-guard` v2 pipeline (`Qwen3-8B` + independent `Phi-4-mini` Exact-Span Placeholder Injection synthesizer for `Tamarillo/agent-pii-secrets-2026`, partial-label-preserving dataset builder, true Partial-Label Marginalized NER + online `bf16` token-level KD trainer, Gather-INT8/FP16 ONNX exporter, and 11-model 10-suite evaluator).
- [`training/ai_text_forensics_v2/`](training/ai_text_forensics_v2/): Full `ai-text-forensics-guard` v2 pipeline (`Qwen3-8B` clean + 2nd-pass adversarial humanizer & independent `Phi-4-mini` OOD synthesizer, pre-2022 domain-deconfounded dataset builder, paired KL + OOM-safe Z-score/MarginMSE KD trainer, Gather-INT8/FP16 ONNX exporter, and 10-model 9-suite evaluator).
- [`training/zeroshot_v2/`](training/zeroshot_v2/): Full `zeroshot-policy-guard` v2 pipeline (`Qwen3-8B` 10-language hard-negative group synthesizer, grouped multi-hypothesis dataset & 7-suite OOD benchmark builder, Listwise InfoNCE + Listwise/MarginMSE/Z-Score KD trainer, Gather-INT8 ONNX exporter, and 11-model evaluator).
- [`training/refusal_guard/`](training/refusal_guard/): Full `refusal-guard` (`Qwen3-8B` contrastive corpus + independent `Phi-4-mini` diagnostic generator, paired contrastive + logit-standardized KD trainer, Gather-INT8 ONNX exporter, and 3-tier 6-suite evaluator vs. `garak`/`ProtectAI`).

- [`training/groundedness_v2/`](training/groundedness_v2/): Full `groundedness-guard` v2 (`CORTEX-LS-SpanKD`) data builder, context-ablation counterfactual generator, distillation trainer, ONNX parity exporter, and 7-suite + PsiloQA Span-F1 evaluators.
- [`training/injection_span_v2/`](training/injection_span_v2/): Full `injection-span-guard` v2 real Nemotron IPI extractor + `Qwen3-8B` inline indirect-injection synthesizer, Soft-Dice + Top-4 LME + Paired Counterfactual + `CORTEX-LS-SpanKD` trainer, Gather-INT8 ONNX exporter, and 6-suite zero-shot OOD evaluator.
- [`training/prompt_compressor/`](training/prompt_compressor/): Self-gating EOS-verified corpus v3 synthesizer (`Qwen/Qwen3-8B`), `prompt-compressor-{small,tiny-en}` trainer/distiller, ONNX parity exporter, and 5-suite `Phi-4-mini-instruct` Reader-QA evaluator.

## License

Apache-2.0.
