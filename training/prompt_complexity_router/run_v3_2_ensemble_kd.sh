#!/usr/bin/env bash
set -euo pipefail

TIER="${1:?Usage: run_v3_2_ensemble_kd.sh <base|small|tiny-en> [DATA_JOB]}"
DATA_JOB="${2:-03ca1db5170d}"

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "${OUTPUT_DIR}" /tmp/hf
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

OUTPUT_ROOT="$(dirname "${OUTPUT_DIR}")"
DATA_ROOT="${OUTPUT_ROOT}/${DATA_JOB}/prepared_data"
TEACHER1="Tamarillo/prompt-complexity-router-base"
TEACHER2="${OUTPUT_ROOT}/${DATA_JOB}/model_base_v3_full"

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "transformers==4.51.3" \
  "scikit-learn>=1.5.0" "scipy>=1.13.0" "sentencepiece>=0.2.0" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "onnxconverter-common>=1.14.0" "protobuf>=4.25.0"

if [[ "${TIER}" == "base" ]]; then
  INIT_MODEL="Tamarillo/prompt-complexity-router-base"
  DATA_SUB="${DATA_ROOT}/data_multilingual"
  LR="9.0e-6"
  EPOCHS="2"
  OUT_NAME="model_base_v3_2"
elif [[ "${TIER}" == "small" ]]; then
  INIT_MODEL="Tamarillo/prompt-complexity-router-small"
  DATA_SUB="${DATA_ROOT}/data_multilingual"
  LR="1.6e-5"
  EPOCHS="2"
  OUT_NAME="model_small_v3_2"
elif [[ "${TIER}" == "tiny-en" ]]; then
  INIT_MODEL="Tamarillo/prompt-complexity-router-tiny-en"
  DATA_SUB="${DATA_ROOT}/data_en_only"
  LR="3.0e-5"
  EPOCHS="3"
  OUT_NAME="model_tiny_en_v3_2"
else
  echo "Unknown TIER=${TIER}" >&2
  exit 2
fi

MODEL_OUT="${OUTPUT_DIR}/${OUT_NAME}"
echo "=== [1/3] 2-Teacher Ensemble KD (${TIER}) | init=${INIT_MODEL} | T1=${TEACHER1} + T2=${TEACHER2} ==="
python3 prompt_complexity_router/train_router_v3.py \
  --base-model "${INIT_MODEL}" \
  --data-dir "${DATA_SUB}" \
  --out-dir "${MODEL_OUT}" \
  --teacher-dir "${TEACHER1}" \
  --teacher2-dir "${TEACHER2}" \
  --teacher2-weight 0.50 \
  --epochs "${EPOCHS}" \
  --batch-size 16 \
  --grad-accum 4 \
  --lr "${LR}" \
  --max-length 2048 \
  --emd-weight 0.18 \
  --gap-weight 0.25 \
  --rank-weight 0.12 \
  --rank-margin 0.25 \
  --kd-weight 0.65 \
  --kd-temp 2.0 \
  --ema-decay 0.996 \
  --seed 2026

echo "=== [2/3] Exporting 3/3 100%-Parity ONNX (FP32 / FP16 / Gather-INT8) ==="
python3 prompt_complexity_router/export_onnx_v2.py \
  --model-dir "${MODEL_OUT}" \
  --threads 4

echo "=== [3/3] Full 9-Suite Head-to-Head Eval ==="
python3 prompt_complexity_router/eval_router_v3.py \
  --eval-dir "${DATA_ROOT}/eval_suites" \
  --tamarillo-models "tamarillo-v3.2-${TIER}=${MODEL_OUT}" \
  --out-json "${OUTPUT_DIR}/eval_${TIER}_v3_2.json"

echo "=== [run_v3_2_ensemble_kd] ${TIER} COMPLETE! ==="
