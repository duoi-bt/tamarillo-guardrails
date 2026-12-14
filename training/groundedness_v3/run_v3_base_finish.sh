#!/usr/bin/env bash
set -euo pipefail

# Fast ~12-minute finish job for converged base v3 checkpoint (/outputs/462e297ae7ed/model):
# 1. Copies converged safetensors/tokenizer -> $OUTPUT_DIR/model
# 2. Exports parity-verified triple ONNX (FP32 / FP16 / Gather-INT8) + 4-thread CPU bench
# 3. Evaluates base v3 vs live base v2 across ALL 7 core suites, 14-lang PsiloQA Span F1,
#    and Multilingual Phi-4-mini RAG-2026 OOD (n=558)!

BASE_JOB_ID="${1:-462e297ae7ed}"

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export HF_DATASETS_TRUST_REMOTE_CODE=0
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="groundedness_guard:groundedness_guard_probe:groundedness_v2_probe"

mkdir -p "${OUTPUT_DIR}"
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

OUTPUT_ROOT="$(dirname "$OUTPUT_DIR")"
SRC_MODEL="${OUTPUT_ROOT}/${BASE_JOB_ID}/model"
RAG26_DIR="${OUTPUT_ROOT}/5ece1ae39204"
DATA_DIR="/tmp/grounded_v3_base_eval"
MODEL_DIR="${OUTPUT_DIR}/model"
mkdir -p "${DATA_DIR}" "${MODEL_DIR}"

echo "=== [1/5] Copying converged base v3 checkpoint from ${SRC_MODEL} ==="
cp -a "${SRC_MODEL}/." "${MODEL_DIR}/"
ls -lh "${MODEL_DIR}"

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" "transformers==4.51.3" \
  "pyarrow>=15.0" scikit-learn accelerate sentencepiece protobuf onnx onnxruntime

echo "=== [2/5] Exporting Triple ONNX (FP32 / FP16 / Gather-INT8) + 4-Thread CPU Bench ==="
python3 groundedness_guard/export_onnx_tok.py --model-dir "${MODEL_DIR}" --threads 4

echo "=== [3/5] Building Frozen Eval Suites (7 Core Suites) ==="
python3 groundedness_guard/data_builder_tok.py --out-dir "${DATA_DIR}" --mode multilingual --include-ragtruth-train

echo "=== [4/5] Full 7-Suite Head-to-Head Eval (base v3 vs live base v2) + PsiloQA Span F1 ==="
python3 groundedness_guard/eval_suite.py \
  --data-dir "${DATA_DIR}" \
  --models \
    "tamarillo-base-v3=${MODEL_DIR}" \
    "tamarillo-base-v2-live=Tamarillo/groundedness-guard-base" \
  --out-json "${OUTPUT_DIR}/eval_base_v3_vs_v2.json"

python3 groundedness_guard/eval_span_f1.py \
  --models \
    "tamarillo-base-v3=${MODEL_DIR}" \
    "tamarillo-base-v2-live=Tamarillo/groundedness-guard-base" \
  --out-json "${OUTPUT_DIR}/eval_span_f1_base_v3.json"

echo "=== [5/5] Strictly Model-Disjoint Multilingual Phi-4-mini RAG-2026 OOD Eval (n=558) ==="
RAG26_DIR="${RAG26_DIR}" MODEL_DIR="${MODEL_DIR}" OUTPUT_DIR="${OUTPUT_DIR}" python3 - << 'PY'
import json, os, numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score, f1_score
from eval_suite import GroundednessAdapter

rows = [json.loads(ln) for ln in (Path(os.environ["RAG26_DIR"]) / "phi4_ood_test.jsonl").open(encoding="utf-8") if ln.strip()]
prems = [f"Question: {r['question']}\n\nContext:\n{r['context']}" if r.get("question") else r["context"] for r in rows]
hyps = [r["response"] for r in rows]
ys = np.array([int(r["label"]) for r in rows])
is_en = np.array([r.get("language") == "en" for r in rows])

out = {}
for name, path in [
    ("tamarillo-base-v3", os.environ["MODEL_DIR"]),
    ("tamarillo-base-v2-live", "Tamarillo/groundedness-guard-base"),
    ("vectara-hhem", "vectara/hallucination_evaluation_model"),
    ("lettucedect-v2-base", "KRLabsOrg/lettucedect-v2-mmbert-base"),
]:
    try:
        ad = GroundednessAdapter(name, path)
        p_max, p_lme = ad.predict_both(prems, hyps, batch_size=12, max_length=3584)
        p = p_lme if p_lme is not None else p_max
        out[name] = {
            "n_all": int(len(rows)),
            "roc_auc_all": round(float(roc_auc_score(ys, p)), 4),
            "hal_f1_all": round(float(f1_score(1 - ys, (p < 0.5).astype(int))), 4),
            "roc_auc_en": round(float(roc_auc_score(ys[is_en], p[is_en])), 4),
            "roc_auc_non_en": round(float(roc_auc_score(ys[~is_en], p[~is_en])), 4),
        }
        print(f"[rag26_phi4_ood_multi] {name:28s}: {out[name]}", flush=True)
    except Exception as e:
        print(f"[warn] {name}: {e}", flush=True)
(Path(os.environ["OUTPUT_DIR"]) / "eval_rag26_phi4_ood_base.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
PY

rm -rf "${DATA_DIR}"
echo "=== GROUNDEDNESS-GUARD BASE V3 FINISH JOB COMPLETE! ==="
