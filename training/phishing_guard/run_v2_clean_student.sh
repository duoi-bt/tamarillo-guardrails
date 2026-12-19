#!/usr/bin/env bash
set -euo pipefail

# Clean ZERO-lc_tail, 1.0x-weight distillation from NEW #1 Tamarillo/phishing-guard-base (608b9c1e088d)
# Exact clean run_train_and_eval.sh recipe (max_length=1536, zero synthetic thread distortion!)
# + 3/3 Parity-Gated ONNX (FP32, FP16, Gather-INT8) + Frozen 5-Suite Zero-Touch OOD Eval.
# For tiny-en, ALSO exports 3/3 parity-gated ONNX for live Tamarillo/phishing-guard-tiny-en v1
# into ${OUTPUT_DIR}/live_tiny_v1_onnx as a guaranteed zero-regression ONNX upgrade fallback!
TIER="${1:?Usage: run_v2_clean_student.sh <small|tiny-en> [BASE_JOB] [SYNTH_DATA_JOB] [OOD_CLEAN_JOB]}"
BASE_JOB="${2:-608b9c1e088d}"
SYNTH_DATA_JOB="${3:-fc5b3f35f7c1}"
OOD_CLEAN_JOB="${4:-603412898a59}"

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_COMPILE_DISABLE=1
export TOKENIZERS_PARALLELISM=true

OUT_ROOT="$(dirname "${OUTPUT_DIR}")"
DATA_DIR="${OUT_ROOT}/${SYNTH_DATA_JOB}/phishing_data"
OOD_CLEAN_DIR="${OUT_ROOT}/${OOD_CLEAN_JOB}/ood_clean"
TEACHER_DIR="${OUT_ROOT}/${BASE_JOB}/model"
MODEL_OUT="${OUTPUT_DIR}/model"
mkdir -p "${OUTPUT_DIR}" "${MODEL_OUT}" /tmp/hf

trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

test -f "${TEACHER_DIR}/model.safetensors" || { echo "MISSING teacher ${TEACHER_DIR}"; exit 2; }
test -f "${DATA_DIR}/train_all.jsonl" || { echo "MISSING ${DATA_DIR}/train_all.jsonl"; exit 2; }

if [[ "${TIER}" == "small" ]]; then
  BACKBONE="jhu-clsp/mmBERT-small"
  TR_FILE="${DATA_DIR}/train_all.jsonl"
  VA_FILE="${DATA_DIR}/val_all.jsonl"
  LIVE_ID="Tamarillo/phishing-guard-small"
  EPOCHS="4"
  BS="16"
  GA="2"
  LR="3.5e-5"
elif [[ "${TIER}" == "tiny-en" ]]; then
  BACKBONE="jhu-clsp/ettin-encoder-32m"
  TR_FILE="${DATA_DIR}/train_en.jsonl"
  VA_FILE="${DATA_DIR}/val_en.jsonl"
  LIVE_ID="Tamarillo/phishing-guard-tiny-en"
  EPOCHS="4"
  BS="24"
  GA="2"
  LR="5e-5"
else
  echo "Unknown TIER=${TIER}" >&2
  exit 2
fi

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" "transformers==4.51.3" \
  "accelerate>=1.0.0" "safetensors" "sentencepiece" "protobuf" \
  "scikit-learn" "scipy" "onnx>=1.16.0" "onnxruntime>=1.19.0" "onnxconverter-common>=1.14.0"

echo "=== [1/3] Clean Distillation (${TIER}, N_LC=0, weight=1.0x, max_len=1536) from base v2 (${TEACHER_DIR}) ==="
python3 phishing_guard/train_phishing.py \
  --backbone "${BACKBONE}" \
  --teacher-dir "${TEACHER_DIR}" \
  --train-jsonl "${TR_FILE}" \
  --val-jsonl "${VA_FILE}" \
  --out-dir "${MODEL_OUT}" \
  --max-length 1536 \
  --epochs "${EPOCHS}" \
  --batch-size "${BS}" \
  --grad-accum "${GA}" \
  --lr "${LR}" \
  --sup-weight 0.40 \
  --kd-weight 0.35 \
  --feat-weight 0.25 \
  --attn-impl eager \
  --grad-ckpt \
  --seed 2026

echo "=== [2/3] Exporting 3/3 Parity-Gated ONNX + 4-Thread CPU Latency ==="
python3 phishing_guard/export_onnx_v2.py \
  --model-dir "${MODEL_OUT}" \
  --val-jsonl "${VA_FILE}" \
  --long-jsonl "${OOD_CLEAN_DIR}/ood_long_context_tail.jsonl" \
  --threads 4

if [[ "${TIER}" == "tiny-en" ]]; then
  echo "=== [2b/3] Exporting 3/3 Parity-Gated ONNX for LIVE tiny-en v1 (Zero-Regression Fallback!) ==="
  LIVE_ONNX_DIR="${OUTPUT_DIR}/live_tiny_v1_onnx"
  mkdir -p "${LIVE_ONNX_DIR}"
  LIVE_ONNX_DIR="${LIVE_ONNX_DIR}" python3 - << 'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(
    "Tamarillo/phishing-guard-tiny-en",
    local_dir=os.environ["LIVE_ONNX_DIR"],
    allow_patterns=["config.json", "model.safetensors", "tokenizer*", "special_tokens_map.json", "calibration.json", "train_summary.json"],
)
PY
  python3 phishing_guard/export_onnx_v2.py \
    --model-dir "${LIVE_ONNX_DIR}" \
    --val-jsonl "${VA_FILE}" \
    --long-jsonl "${OOD_CLEAN_DIR}/ood_long_context_tail.jsonl" \
    --threads 4
fi

echo "=== [3/3] Frozen 5-Suite Zero-Touch OOD Eval (${TIER} v2.2 clean vs live v1) ==="
MODEL_OUT="${MODEL_OUT}" LIVE_ID="${LIVE_ID}" TIER="${TIER}" OOD_CLEAN_DIR="${OOD_CLEAN_DIR}" OUTPUT_DIR="${OUTPUT_DIR}" python3 - << 'PY'
import json, os, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, "phishing_guard")
from eval_phishing_5suite import SUITES, score_model

ood_dir = Path(os.environ["OOD_CLEAN_DIR"])
suites = {}
for s in SUITES:
    rows = [json.loads(l) for l in (ood_dir / f"{s}.jsonl").open(encoding="utf-8") if l.strip()]
    suites[s] = ([str(r["text"]) for r in rows], np.array([int(r["label"]) for r in rows], dtype=np.int32), rows)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
t = os.environ["TIER"]
out = {"models": {}}
out["models"][f"tamarillo-phishing-{t}-v2"] = score_model(os.environ["MODEL_OUT"], "binary", suites, dev, bs=32)
out["models"][f"tamarillo-phishing-{t}-v1-live"] = score_model(os.environ["LIVE_ID"], "binary", suites, dev, bs=32)
Path(os.environ["OUTPUT_DIR"], f"eval_{t}_v2_vs_v1.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"[phish_clean_student] Saved eval_{t}_v2_vs_v1.json!", flush=True)
PY

echo "=== PHISHING-GUARD ${TIER} CLEAN V2.2 COMPLETE! ==="
