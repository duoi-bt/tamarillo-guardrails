# Tamarillo Guardrails

**Apache-2.0, zero-`trust_remote_code`, parity-verified ONNX models, drop-in adapters, and reproducible training recipes for AI agent security, RAG groundedness, and runtime observability.**

- **Hugging Face Organization:** [`huggingface.co/Tamarillo`](https://huggingface.co/Tamarillo) (36 open models across 12 families · 13 live browser WASM Spaces · 4 curated collections · 2 Apache-2.0 datasets)
- **Live Browser Demo Suite:** [`Tamarillo/agent-guardrails-suite`](https://huggingface.co/spaces/Tamarillo/agent-guardrails-suite) · [`Tamarillo/groundedness-guard-demo`](https://huggingface.co/spaces/Tamarillo/groundedness-guard-demo)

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
| **Microsoft Presidio PII + Secrets** | [`src/tamarillo_guardrails/presidio.py`](src/tamarillo_guardrails/presidio.py) | Commercial Apache-2.0 8K-context `EntityRecognizer` covering 21 PII/PHI + API key/token classes (`Tamarillo/pii-secrets-guard`) |
| **LiteLLM Local Guardrail** | [`src/tamarillo_guardrails/litellm_guardrail.py`](src/tamarillo_guardrails/litellm_guardrail.py) | Drop-in `CustomGuardrail` pre-call firewall replacing archived `llm-guard` (PII + injection + toxicity + gibberish) |
| **8K Extractive Prompt Compressor** | [`src/tamarillo_guardrails/prompt_compressor.py`](src/tamarillo_guardrails/prompt_compressor.py) | Standalone 8K-context `compress_prompt()` helper (PyTorch & ONNX) |
| **Transformers.js / Browser WASM** | [`examples/transformers_js_groundedness.mjs`](examples/transformers_js_groundedness.mjs) | 100% client-side ONNX token-span verification via `@huggingface/transformers` |

---

## Full Model Portfolio (`huggingface.co/Tamarillo`)

1. **RAG Groundedness (v2):** `Tamarillo/groundedness-guard-{tiny-en,small,base}`
2. **Prompt Injection Span Guard:** `Tamarillo/injection-span-guard-{tiny-en,small,base}`
3. **PII & Developer Secrets Guard:** `Tamarillo/pii-secrets-guard-{tiny-en,small,base}`
4. **Zero-Shot Policy NLI Guard:** `Tamarillo/zeroshot-policy-guard-{tiny-en,small,base}`
5. **Response Safety Guard:** `Tamarillo/response-safety-guard-{tiny-en,small,base}`
6. **Toxicity & Safety Guard:** `Tamarillo/toxicity-safety-guard-{tiny-en,small,base}`
7. **Prompt Complexity Router:** `Tamarillo/prompt-complexity-router-{tiny-en,small,base}`
8. **Fact-Check Claim Gate:** `Tamarillo/factcheck-gate-guard-{tiny-en,small,base}`
9. **Gibberish / Noise Guard:** `Tamarillo/gibberish-noise-guard-{tiny-en,small-en,small}`
10. **AI Text Forensics Guard:** `Tamarillo/ai-text-forensics-guard-{tiny-en,small-en,base-en}`
11. **Voice Deepfake Guard:** `Tamarillo/voice-deepfake-guard-{tiny-en,small-en,base}`
12. **AI Image Forensics Guard:** `Tamarillo/ai-image-forensics-guard-{tiny,small,base}`

## Reproducible Training & Evaluation Scripts

Full `groundedness-guard` v2 (`CORTEX-LS-SpanKD`) data builder, context-ablation counterfactual generator, distillation trainer, ONNX parity exporter, and 7-suite + PsiloQA Span-F1 evaluators are included in [`training/groundedness_v2/`](training/groundedness_v2/).

## License

Apache-2.0.
