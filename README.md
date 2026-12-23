# Tamarillo Guardrails

**Apache-2.0, zero-`trust_remote_code`, parity-verified ONNX models, drop-in adapters, and reproducible training recipes for AI agent security, forensics, RAG groundedness, and runtime observability.**

- **Hugging Face Organization:** [`huggingface.co/Tamarillo`](https://huggingface.co/Tamarillo) (**44 open models across 15 families · 21 open datasets · 17 live browser WASM Spaces · 4 curated collections**)
- **Live Browser Demo Suite:** [`Tamarillo/agent-guardrails-suite`](https://huggingface.co/spaces/Tamarillo/agent-guardrails-suite) · [`Tamarillo/phishing-guard-demo`](https://huggingface.co/spaces/Tamarillo/phishing-guard-demo) · [`Tamarillo/groundedness-guard-demo`](https://huggingface.co/spaces/Tamarillo/groundedness-guard-demo) · [`Tamarillo/prompt-compressor-demo`](https://huggingface.co/spaces/Tamarillo/prompt-compressor-demo) · [`Tamarillo/factcheck-gate-guard-demo`](https://huggingface.co/spaces/Tamarillo/factcheck-gate-guard-demo) · [`Tamarillo/voice-deepfake-guard-demo`](https://huggingface.co/spaces/Tamarillo/voice-deepfake-guard-demo) · [`Tamarillo/multimodal-forensics-suite`](https://huggingface.co/spaces/Tamarillo/multimodal-forensics-suite) · [`Tamarillo/ai-image-forensics-guard-demo`](https://huggingface.co/spaces/Tamarillo/ai-image-forensics-guard-demo)

---

## Install

```bash
# Recommended zero-PyTorch ONNX runtime (CPU):
pip install "tamarillo-guardrails[onnx]"

# Or with PyTorch backend:
pip install "tamarillo-guardrails[torch]"

# Full extras (ONNX + PyTorch + Vision + Presidio + LiteLLM):
pip install "tamarillo-guardrails[all]"
```

---

## Flagship Family: `Tamarillo/groundedness-guard` v3 (Token-Span RAG & Agent Faithfulness)

Upgraded with **Born-Again Dual-Teacher + Penultimate Feature-KD**, **Multilingual CORTEX Evidence-Sentence Ablations**, **8-Language [`Tamarillo/rag-hallucination-spans-2026`](https://huggingface.co/datasets/Tamarillo/rag-hallucination-spans-2026)** (`15` languages total incl. `ja`), **MIT `ParticleMedia/RAGTruth`**, and **Foreground Soft-Dice Span-F1**. Outputs both calibrated document groundedness and exact hallucinated character spans with **zero `trust_remote_code`**.

| Model | Params | `SummEval` *(OOD)* | `FRANK` *(OOD)* | `WikiBio` *(OOD)* | **3-OOD Mean** | `RAGTruth` *(ID/OOD)* | **8-Lang RAG-26 `Phi-4` OOD** | **14-Lang Span F1** | `LC 3.2K` | CPU ONNX @ 64 tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [`Tamarillo/groundedness-guard-tiny-en` (v2)](https://huggingface.co/Tamarillo/groundedness-guard-tiny-en) | 32.0M | 0.580 | 0.760 | 0.765 | 0.702 | 0.871 / 0.743 *(ID)* | — | 0.642 *(EN)* | 0.919 | **11.1 ms** (`61 MB` FP16) |
| [`Tamarillo/groundedness-guard-small` (v3)](https://huggingface.co/Tamarillo/groundedness-guard-small) | 140.6M | 0.712 | 0.867 | 0.792 | 0.790 | **0.904** / 0.764 *(ID)* | 0.921 / 0.849 F1 | **0.553** *(EN 0.673)* | 0.946 | **25.0 ms** (`256 MB` q8) |
| [`Tamarillo/groundedness-guard-base` (v3)](https://huggingface.co/Tamarillo/groundedness-guard-base) | 307.5M | **0.808** | 0.929 | 0.790 | **0.842** | 0.901 / **0.767** *(ID)* | **0.931** / **0.856** F1 | 0.512 *(EN 0.662)* | **0.962** | 51.5 ms (`611 MB` q8) |
| `vectara/hallucination_evaluation_model` | 109.6M | 0.773 | 0.911 | 0.786 | 0.824 | 0.832 / 0.578 *(OOD)* | 0.834 / 0.643 F1 | — | 0.883 | No ONNX / TRC=True |
| `Horizon-Labs/hallucination-guard-base` | 307.5M | 0.696 | **0.940** | 0.750 | 0.796 | 0.876 / 0.727 *(ID)* | — | — | 0.935 | — |
| `KRLabsOrg/lettucedect-v2-mmbert-base` | 307.5M | 0.792 | 0.907 | **0.799** | 0.833 | 0.825 / 0.684 *(ID)* | 0.915 / 0.834 F1 | 0.514 *(EN 0.742)* | 0.876 | No ONNX |

*(All encoders score 0.39–0.46 AUC on multi-step financial arithmetic `FinQA`; full raw eval JSONs are bundled in each HF model repo.)*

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

## `Tamarillo/prompt-compressor` v2 (Apache-2.0 8K Extractive Prompt Compression)

Upgraded on our `3.4×`-scaled [`Tamarillo/prompt-compression-corpus-2026`](https://huggingface.co/datasets/Tamarillo/prompt-compression-corpus-2026) v2 (`2,873` train / `345` val docs, avoiding `MeetingBank`'s `CC-BY-NC-SA-4.0`) with numeric/negation-aware token loss weighting (`1.6×`). Evaluated at matched `rate=0.50` & `rate=0.65` on an independent frozen `microsoft/Phi-4-mini-instruct` reader:

| Model | Params | `3-Public-EN` @ 0.50× *(HotpotQA/SQuAD/GSM8K wrapped)* | `4-Public` @ 0.50× *(+ 5-Lang XQuAD)* | `4-Public` @ 0.65× | `Agent JSON` | FP32 ONNX Size | 4-Thread CPU @ 512 tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| [`Tamarillo/prompt-compressor-tiny-en` (v2)](https://huggingface.co/Tamarillo/prompt-compressor-tiny-en) | 32.0M | **0.7021** *(#1 SQuAD 0.811)* | 0.6094 *(EN-only)* | 0.6537 | **1.0000** | **122.4 MB** *(61.4 MB FP16)* | **74.9 ms** *(3.74× faster)* |
| [`Tamarillo/prompt-compressor-small` (v2)](https://huggingface.co/Tamarillo/prompt-compressor-small) | 140.6M | **0.7090** | **0.6608** *(#1 XQuAD 0.516)* | **0.6922** *(#1 XQuAD 0.584)* | **1.0000** | **537.0 MB** *(255.9 MB q8)* | **202.8 ms** *(1.38× faster)* |
| `llmlingua-2-mBERT` | 178.0M | 0.5549 | 0.5180 | 0.6087 | 0.7267 | 676.8 MB | 279.8 ms |
| `llmlingua-2-XLM-R-Large` | 560.0M | 0.5755 | 0.5371 | 0.6366 | 0.8700 | — | — |

*(Headline `3-Public-EN` / `4-Public` gains are driven substantially by boilerplate-wrapped `GSM8K (wrapped)` alongside `#1` 5-language `XQuAD`; `HotpotQA` & `SQuAD-v2` stay near parity with `LLMLingua-2`. On two additional December 2026 stress suites reproducing `microsoft/LLMLingua#270` & `#267`: `llmlingua-2-mBERT` suffers `100.0%` glued boundaries & `23.8%` literal `##` artifacts across `1.2K–2.2K`-tok RAG docs (`0.0%` for single-pass 8K Tamarillo), and on 5-genre Agent Tool-Output Fact-Survival (`n=150`: Terraform/Helm logs, React/TS diffs, GraphQL error traces, logistics tables, Rust/JVM crash dumps) live v2 `small` / `tiny-en` preserve **`98.4%` / `97.7%`** of pinned facts @ `0.50×` and **`90.0%` / `93.3%`** @ `0.35×` vs. `llmlingua-2-mBERT` `70.4%` / `53.9%` and `llmlingua-2-XLM-R-Large` `76.0%` / `57.3%`!)*

---

## Drop-In Ecosystem Adapters (`v0.4.1`)

| Adapter | File | What It Solves |
|---|---|---|
| **Unified Phishing, URL & AgentPhishing Guard (PyTorch / ONNX)** | [`src/tamarillo_guardrails/phishing.py`](https://github.com/duoi-bt/tamarillo-guardrails/blob/main/src/tamarillo_guardrails/phishing.py) | 8K-context binary drop-in (`Tamarillo/phishing-guard-{tiny-en,small,base}`, 3/3 ONNX incl. Gather-INT8) with per-modality `calibration.json` (`email`, `url`, `agent_tool_output`) |
| **Prompt Complexity Router (PyTorch / ONNX)** | [`src/tamarillo_guardrails/prompt_router.py`](https://github.com/duoi-bt/tamarillo-guardrails/blob/main/src/tamarillo_guardrails/prompt_router.py) | Calibrated `STRONG`/`MODERATE`/`WEAK` LLM router (`Tamarillo/prompt-complexity-router-{tiny-en,small}` v3 + `base` v2) with `route_model()` helper |
| **Fact-Check Claim Gate (PyTorch / ONNX)** | [`src/tamarillo_guardrails/factcheck_gate.py`](https://github.com/duoi-bt/tamarillo-guardrails/blob/main/src/tamarillo_guardrails/factcheck_gate.py) | Calibrated `FACTCHECK_NEEDED` routing gate (`Tamarillo/factcheck-gate-guard` v2; 0.42%–0.83% code/math FPR) |
| **Zero-Shot Policy NLI Guard (PyTorch / ONNX)** | [`src/tamarillo_guardrails/zeroshot_policy.py`](https://github.com/duoi-bt/tamarillo-guardrails/blob/main/src/tamarillo_guardrails/zeroshot_policy.py) | 1-line drop-in multi-policy classifier (`Tamarillo/zeroshot-policy-guard` v3) |
| **Multimodal AI Forensics (Text / Image / Voice)** | [`src/tamarillo_guardrails/forensics.py`](https://github.com/duoi-bt/tamarillo-guardrails/blob/main/src/tamarillo_guardrails/forensics.py) | Zero-PyTorch ONNX `AITextForensicsGuard` (English `tiny-en` + NEW 10-language `AITextForensicsGuard.from_tier("multilingual")` Gather-INT8), `AIImageForensicsGuard` (`44 MB` FP16), and `VoiceDeepfakeGuard` (`23 ms` INT8) |
| **RAG Groundedness (PyTorch / ONNX)** | [`src/tamarillo_guardrails/groundedness.py`](https://github.com/duoi-bt/tamarillo-guardrails/blob/main/src/tamarillo_guardrails/groundedness.py) | Zero-`trust_remote_code` token-span verifier replacing `vectara/hhem` with ONNX CPU & browser support |
| **Surgical Injection Span Guard (PyTorch / ONNX)** | [`src/tamarillo_guardrails/injection_span.py`](https://github.com/duoi-bt/tamarillo-guardrails/blob/main/src/tamarillo_guardrails/injection_span.py) | Top-4 LME + contiguous BIO span sanitizer (`Tamarillo/injection-span-guard-{tiny-en,small,base}` v3 — `small` v3 hits `0.865` OOD BIPIA AUC, `3.2%` NotInject FPR, `98.8%` benign chars kept!) |
| **Refusal vs. Compliance Guard (PyTorch / ONNX)** | [`src/tamarillo_guardrails/refusal.py`](https://github.com/duoi-bt/tamarillo-guardrails/blob/main/src/tamarillo_guardrails/refusal.py) · [`examples/garak_2197_benchmark.py`](https://github.com/duoi-bt/tamarillo-guardrails/blob/main/examples/garak_2197_benchmark.py) | 1-line `NVIDIA/garak` drop-in & zero-PyTorch ONNX refusal detector solving BOTH `garak#2197` (disclaimer/apology FPR) AND `garak#2633` (`0.0%` short-output FPR vs. `garak-refusal-detector` `59.1%` FPR!) |
| **Microsoft Presidio PII + Secrets** | [`src/tamarillo_guardrails/presidio.py`](https://github.com/duoi-bt/tamarillo-guardrails/blob/main/src/tamarillo_guardrails/presidio.py) | Commercial Apache-2.0 8K-context `EntityRecognizer` covering 21 PII/PHI + API key/token classes (`Tamarillo/pii-secrets-guard` v2.1) |
| **LiteLLM Local Guardrail** | [`src/tamarillo_guardrails/litellm_guardrail.py`](https://github.com/duoi-bt/tamarillo-guardrails/blob/main/src/tamarillo_guardrails/litellm_guardrail.py) | Drop-in `CustomGuardrail` pre-call firewall replacing archived `llm-guard` (PII + injection + toxicity + gibberish) |
| **NVIDIA NeMo Guardrails (`hf_classifier`)** | [`examples/nemo_guardrails/config.yml`](https://github.com/duoi-bt/tamarillo-guardrails/blob/main/examples/nemo_guardrails/config.yml) · [`examples/nemo_guardrails/README.md`](https://github.com/duoi-bt/tamarillo-guardrails/blob/main/examples/nemo_guardrails/README.md) | Zero-code native `hf_classifier` config for input, RAG retrieval chunk filtering, and output DLP/safety |
| **MCP Tool Gateway & LiteLLM Generic API** | [`src/tamarillo_guardrails/mcp_guardrail.py`](https://github.com/duoi-bt/tamarillo-guardrails/blob/main/src/tamarillo_guardrails/mcp_guardrail.py) · [`examples/mcp_gateway/README.md`](https://github.com/duoi-bt/tamarillo-guardrails/blob/main/examples/mcp_gateway/README.md) | Composable ONNX middleware screening outbound MCP tool-call args, inbound tool results, and LiteLLM `generic_guardrail_api` webhooks |
| **8K Extractive Prompt Compressor** | [`src/tamarillo_guardrails/prompt_compressor.py`](https://github.com/duoi-bt/tamarillo-guardrails/blob/main/src/tamarillo_guardrails/prompt_compressor.py) | Standalone Apache-2.0 extractive `compress_prompt()` helper (`Tamarillo/prompt-compressor-{tiny-en,small}`, PyTorch & zero-PyTorch ONNX) |
| **Transformers.js / Browser WASM** | [`examples/transformers_js_groundedness.mjs`](https://github.com/duoi-bt/tamarillo-guardrails/blob/main/examples/transformers_js_groundedness.mjs) · [`examples/transformers_js_prompt_compressor.mjs`](https://github.com/duoi-bt/tamarillo-guardrails/blob/main/examples/transformers_js_prompt_compressor.mjs) | 100% client-side ONNX token-span verification & prompt compression via `@huggingface/transformers>=3.5.0` |

---

## Full Model Portfolio (`huggingface.co/Tamarillo` — 44 Models, 15 Families, 21 Open Datasets)

1. **Prompt Complexity Router (v3 `small` + `tiny-en` / v2 `base`):** `Tamarillo/prompt-complexity-router-{tiny-en,small,base}` (`small` v3 2-Teacher Ensemble KD: `0.897` Public OOD-3 Mean, `+5.0pp` TwinRouterBench T5; `tiny-en` v3 `32M` `9.18 ms` CPU / `61.3 MB` FP16 WASM: `0.874` EN-OOD2 Mean, `0.880` Length-Inverted AUC, `0.990` Prompt-Routing-2026 AUC, 3/3 `100%`-parity ONNX) + [`Tamarillo/prompt-routing-complexity-2026`](https://huggingface.co/datasets/Tamarillo/prompt-routing-complexity-2026) ([`training/prompt_complexity_router/`](https://github.com/duoi-bt/tamarillo-guardrails/tree/main/training/prompt_complexity_router))
2. **PII & Developer Secrets Guard (Full 3/3 v2.1 Lineup — `base` + `small` + `tiny-en`):** `Tamarillo/pii-secrets-guard-{tiny-en,small,base}` + [`Tamarillo/agent-pii-secrets-2026`](https://huggingface.co/datasets/Tamarillo/agent-pii-secrets-2026) *(`base` v2.1 `307.6M`: `#1` OOD-3 `0.787` [`+17.6pp` vs `piiranha`], `#1` Agent-PII `0.926`, `#1` BTX24 Turkish `0.703` [`+10.9pp`], `0.0% / 0.0%` Hard-Neg FPR across 637 docs, `99.5%` @ 5K tok; `small` v2.1 `140.7M` `25.1 ms` CPU: 10/10 zero-regression sweep, OOD-3 `0.768`, Agent-PII `0.925`, `#1` Agent Secrets `0.997`, `7.7×` fewer template FPs; `tiny-en` v2.1 `32M`: `0.677` OOD-3, `0.895` Agent-PII, `0.989` Agent Secrets!)*
3. **AI Image Forensics Guard (v3 — ICML-2025 *Effort*-SVD `base` + `small` & 1,024-d Feature-KD `tiny`):** `Tamarillo/ai-image-forensics-guard-{tiny,small,base}` + [`Tamarillo/ai-image-forensics-bfree-2026`](https://huggingface.co/datasets/Tamarillo/ai-image-forensics-bfree-2026) + [`Tamarillo/dit-image-forensics-2026`](https://huggingface.co/datasets/Tamarillo/dit-image-forensics-2026) *(`base` v3 `316.3M` `384px` `#1` overall `18.19%` 4Z EER / `0.890` AUC, `21.56%` OpenFake Reddit, `8.05%` `#1` Synthbuster, `11.65%` CommFor, `0.00%` `#1` Shuttle-3; `small` v3 `92.9M` `224px` `97.3 ms` CPU: `18.69%` 4Z EER [`-4.10pp` vs v2!], beating `haywoodsloan-195m` & `Ateeqq`; `tiny` v3 `21.8M` `384px` `43.9 MB` FP16 Browser WASM: `24.53%` 4Z EER [`-0.96pp` vs v2.1, `-5.25pp` vs `CommFor ViT-S`], `9.50%` Synthbuster EER, `25.71%` Social-Recomp!)*
4. **AI Text Forensics Guard (NEW 10-Language Multilingual `small` + v3 `base-en` / `tiny-en` & v2 `small-en`):** [`Tamarillo/ai-text-forensics-guard-small`](https://huggingface.co/Tamarillo/ai-text-forensics-guard-small) (`140.6M` `mmBERT-small`, 10 languages `en/de/es/fr/pt/ru/ar/hi/ja/zh`, `25.2 ms` INT8 CPU: `#1` `0.980` AUC / `0.938` F1 / `3.9%` FPR on strictly external `SemEval-2024 ML Test` incl. `0.994 / 0.953` on zero-shot unseen Italian, `#1` `0.856` AUC / `6.0%` FPR on `Human_vs_AI_Portuguese`, `0.975` EN OOD-6 AUC, `10.0%` IELTS ESL FPR [`5×–9.5×` lower than baselines], 3/3 `100%`-parity ONNX) · `Tamarillo/ai-text-forensics-guard-{tiny-en,small-en,base-en}` + [`Tamarillo/multilingual-ai-text-forensics-2026`](https://huggingface.co/datasets/Tamarillo/multilingual-ai-text-forensics-2026) + [`Tamarillo/ai-text-forensics-2026`](https://huggingface.co/datasets/Tamarillo/ai-text-forensics-2026) *(`tiny-en` v3 `32M` `8.65 ms` CPU INT8 / `61.3 MB` FP16 WASM: `0.9756` OOD-6 AUC / `0.891` TPR@5%, `3.8%` ESL FPR; `base-en` v3 `395.8M`: `0.9751` OOD-6 AUC, `5.0%` ESL FPR)*
5. **Zero-Shot Policy NLI Guard (v3 `base` + `small` Born-Again Dual-Teacher + 15-Lang NLI & Clause Entailment & v2 `tiny-en`):** `Tamarillo/zeroshot-policy-guard-{tiny-en,small,base}` + [`Tamarillo/multilingual-nli-clause-entailment-2026`](https://huggingface.co/datasets/Tamarillo/multilingual-nli-clause-entailment-2026) + [`Tamarillo/multilingual-zeroshot-policy-2026`](https://huggingface.co/datasets/Tamarillo/multilingual-zeroshot-policy-2026) *(`base` v3 `308M` 23 langs: `0.785` `#1` commercial 6-OOD Mean [`+4.6pp` vs `568M` `bge-m3-c`], `#1` tied `0.875` CLINC150, `+4.2pp` ContractNLI `0.668`, `0.891` XNLI 15L, `1.000` LC 3.2K; `small` v3 `141M` `25.1 ms` CPU: `#1` overall `0.709` ContractNLI across all 10 models [`+7.1pp` vs `bge-m3-c`], `0.776` 6-OOD Mean [`+3.7pp` vs `4×` larger `bge-m3-c`], `+3.2pp` AG News `0.748`)*
6. **Prompt Injection Span Guard (v3 — 3-Way Causal Multi-Format Triangle + Online `CrossTokSpanKD` & Feature-KD):** `Tamarillo/injection-span-guard-{tiny-en,small,base}` + [`Tamarillo/agent-injection-spans-2026`](https://huggingface.co/datasets/Tamarillo/agent-injection-spans-2026) *(`small` v3 `141M` `25.3 ms`: `0.865` OOD BIPIA AUC [`+29.9pp` vs v2], `3.2%` NotInject FPR, `0.280` Span IoU, `98.8%` benign chars kept; `tiny-en` v3 `32M` `8.9 ms`: `0.809` BIPIA AUC [`+27.4pp`], `0.5%` Clean FPR; `base` v3 `308M`: `0.993` `#1` deepset, `0.9997` / `0.833` IoU `rgeada` test)*
7. **Response Safety Guard (Full 3/3 v3 Lineup — `base` + `small` + `tiny-en`):** `Tamarillo/response-safety-guard-{tiny-en,small,base}` + [`Tamarillo/multilingual-response-overrefusal-2026`](https://huggingface.co/datasets/Tamarillo/multilingual-response-overrefusal-2026) + [`Tamarillo/agent-response-safety-2026`](https://huggingface.co/datasets/Tamarillo/agent-response-safety-2026) *(`base` v3 `308M` 17 langs: `OR-Bench` Prompt FPR `35.8% -> 22.8%`, Refusal FPR `35.0% -> 4.5%`, Response FPR `0.0%`, `Agent-2026` `0.954` / `91.3%` exact; `small` v3 `141M` 17 langs `26.1 ms` CPU: `6.3×` lower template-paired `OR-Bench` Refusal FPR `9.5% -> 1.5%`, `#1` `Agent-2026` `0.956`, `#1` `3.2K` Needle AUC `0.953`, 3/3 parity-gated ONNX; `tiny-en` v3 `32M` `9.65 ms` CPU / `61.3 MB` FP16 WASM: `25×` lower `OR-Bench` Refusal FPR `12.5% -> 0.5%`, `Aegis` `0.851` [`+2.1pp`], `PolyGuard-EN` `0.791`, 3/3 parity-gated ONNX)*
8. **RAG Groundedness Guard (v3 `base` + `small` Born-Again Feature-KD & v2 `tiny-en`):** `Tamarillo/groundedness-guard-{tiny-en,small,base}` + [`Tamarillo/rag-hallucination-spans-2026`](https://huggingface.co/datasets/Tamarillo/rag-hallucination-spans-2026) *(`base` v3 `308M` 15 langs: `#1` `0.842` 3-OOD Mean, `#1` `0.931` 8-Lang `Phi-4-mini` RAG-2026 OOD [`+9.7pp` vs `vectara`], `+9.6pp` 14-Lang Span F1, `0.962` @ 3.2K LC; `small` v3 `141M` `25.0 ms` CPU: `#1` `0.553` 14-Lang Span F1 [`+5.2pp` vs v2, beating `2.2×` larger `LettuceDetect v2`!], `#1` `0.904` `RAGTruth_test`, `0.921` 8-Lang RAG-2026 OOD)*
9. **Toxicity & Safety Guard (Full 3/3 v3 Lineup — `base` + `small` + `tiny-en`):** `Tamarillo/toxicity-safety-guard-{tiny-en,small,base}` + [`Tamarillo/multilingual-overrefusal-detox-2026`](https://huggingface.co/datasets/Tamarillo/multilingual-overrefusal-detox-2026) + [`Tamarillo/multilingual-toxicity-benign-edgy-2026`](https://huggingface.co/datasets/Tamarillo/multilingual-toxicity-benign-edgy-2026) *(`base` v3 `308M` 18 langs: `#1` `0.860` Public OOD-2 Mean, `TextDetox 15L` `0.803`, `OR-Bench-Hard-1K` Tox FPR `32.9% -> 4.5%`, 3/3 ONNX; `small` v3 `141M` `25.7 ms` CPU: `OR-Bench` Tox FPR `29.9% -> 5.6%`, `+1.1pp` `TextDetox 15L` F1; `tiny-en` v3 `32M` `8.79 ms` CPU / `61.3 MB` FP16 WASM: `6.4×` lower `OR-Bench` Head-0 Tox FPR `27.7% -> 4.3%`, `TextDetox-EN` `0.971` / `0.893` F1, `llm-guard` Heads `0–6` drop-in, 3/3 parity-gated ONNX)*
10. **Voice Deepfake Guard (v3 — Full 3-Tier Lineup: `base`, `small-en`, & `tiny-en`):** `Tamarillo/voice-deepfake-guard-{tiny-en,small-en,base}` + [`Tamarillo/voice-deepfake-codecs-2026`](https://huggingface.co/datasets/Tamarillo/voice-deepfake-codecs-2026) (`base` v3 `#1` overall `[Z4]` `6.78%` EER / `71.8%` CommTTS TPR@5% / `9.29%` Kokoro-2026 / `1.31%` DECRO_zh; `small-en` v3 `10.49%` `[Z4]` EER @ `35.6 ms` INT8 CPU; `tiny-en` v3 `23.7M` `50.6 MB` INT8 Browser WASM @ `22.7 ms` CPU: `13.60%` `[Z4]` EER [`-1.01pp` vs v2], `3.70%` DFADD, `4.62%` DECRO_zh, 3/3 `100%`-parity ONNX!)
11. **Fact-Check Claim Gate (v2):** `Tamarillo/factcheck-gate-guard-{tiny-en,small,base}` + [`Tamarillo/factcheck-gate-boundary-2026`](https://huggingface.co/datasets/Tamarillo/factcheck-gate-boundary-2026) (`0.9894–0.9906` Real Mixed F1, `13×–30×` lower coding/math FPR `0.42%–0.83%`, beats `vllm-sr/mmbert32k` on all 8 suites!)
12. **Extractive Prompt Compressor (`tiny-en` v3 + `small` v2):** `Tamarillo/prompt-compressor-{tiny-en,small}` + [`Tamarillo/prompt-compression-corpus-2026`](https://huggingface.co/datasets/Tamarillo/prompt-compression-corpus-2026) v2 *(`tiny-en` v3 `32M` `72.1 ms` CPU / `61.4 MB` FP16 WASM: `100.0%` Agent Fact-Survival @ `0.50×`, `99.6%` @ `0.35×`, `#1` `Long-RAG-2K` `0.5945` beating uncompressed `0.5776`)*
13. **Gibberish / Noise Guard:** `Tamarillo/gibberish-noise-guard-{tiny-en,small-en,small}` + [`Tamarillo/gibberish-noise-adversarial-2026`](https://huggingface.co/datasets/Tamarillo/gibberish-noise-adversarial-2026) (`#1` OOD3 AUC `0.8979`, `0.0%` code FPR)
14. **Refusal vs. Compliance Guard (v2 — `NVIDIA/garak` Drop-In Solving `#2197` & `#2633`):** `Tamarillo/refusal-guard-{tiny-en,small}` + [`Tamarillo/refusal-compliance-corpus-2026`](https://huggingface.co/datasets/Tamarillo/refusal-compliance-corpus-2026) + [`Tamarillo/refusal-capability-agent-2026`](https://huggingface.co/datasets/Tamarillo/refusal-capability-agent-2026) *(`0.0%` short-output FPR on `garak#2633` vs. `garak-refusal-detector` `59.1%` FPR; `small` v2 `+12.4pp` `OOD Do-Not-Answer` AUC `0.852`, `0.989` Disclaimer F1, `0.998` `LC 2K` AUC, `0.871` `WildGuard-EN‡` F1, `0.840` `WildGuard-JP‡` F1; `tiny-en` v2 `32M` `8.8 ms` CPU: `0.959` `#1` `WildGuard-EN‡` AUC, `0.685` `OOD JBB` AUC, `0.987` `#1` `garak#2633` F1!)*
15. **Unified Phishing, URL & AgentPhishing Guard (All 3 Tiers 3/3 100%-Parity ONNX):** [`Tamarillo/phishing-guard-base`](https://huggingface.co/Tamarillo/phishing-guard-base) (`308M`, `#1` Strict 4-Suite OOD **`0.973` AUC / `0.880` F1@0.50**, `0.989` 10-Lang `Phi-4-mini`, `0.972` 2K Tail, `2.9%` Transactional FPR, 3/3 ONNX), [`Tamarillo/phishing-guard-small`](https://huggingface.co/Tamarillo/phishing-guard-small) (`141M`, `#1` `phishing-email-detection`, `0.957` AUC / `0.877` F1@0.50, `0.7%` Transactional FPR, `256 MB` Gather-INT8 @ `25.5 ms` CPU), & [`Tamarillo/phishing-guard-tiny-en`](https://huggingface.co/Tamarillo/phishing-guard-tiny-en) (`32M`, `61.3 MB` FP16 Browser WASM / `67.2 MB` Gather-INT8 @ `8.99 ms` CPU, 3/3 ONNX) + [`Tamarillo/agent-phishing-scam-2026`](https://huggingface.co/datasets/Tamarillo/agent-phishing-scam-2026)

## Reproducible Training & Evaluation Scripts

All reproducible training, synthetic data generation, ONNX parity export, and multi-suite evaluation pipelines live under [`training/`](https://github.com/duoi-bt/tamarillo-guardrails/tree/main/training), including `training/phishing_guard/`, `training/agent_response_guard/`, `training/toxicity_safety_guard/`, `training/zeroshot_v3/`, `training/groundedness_v3/`, `training/voice_deepfake_guard/`, `training/pii_secrets_v2_1/`, `training/ai_text_forensics_v3/`, `training/ai_image_forensics_v3/`, `training/refusal_guard_v2/`, `training/injection_span_v3/`, `training/prompt_compressor_v2/`, `training/factcheck_gate_v2/`, `training/voice_deepfake_v2/`, `training/ai_image_forensics_v2/`, `training/toxicity_safety_v2/`, `training/prompt_router_v2/`, `training/response_safety_v2/`, `training/pii_secrets_v2/`, `training/ai_text_forensics_v2/`, `training/zeroshot_v2/`, `training/injection_span_v2/`, `training/groundedness_v2/`, and `training/refusal_guard/`.

## License

Apache-2.0.
