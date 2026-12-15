#!/usr/bin/env bash
set -euo pipefail

# Salvage/finish converged prompt-complexity-router-tiny-en v3.2 from a917287b6eda
# (training + calibration finished cleanly before spot preemption during ONNX export).
SRC_JOB="${1:-a917287b6eda}"
DATA_JOB="${2:-03ca1db5170d}"

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1

mkdir -p "${OUTPUT_DIR}" /tmp/hf
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

OUTPUT_ROOT="$(dirname "${OUTPUT_DIR}")"
SRC_MODEL="${OUTPUT_ROOT}/${SRC_JOB}/model_tiny_en_v3_2"
DATA_ROOT="${OUTPUT_ROOT}/${DATA_JOB}/prepared_data"
MODEL_OUT="${OUTPUT_DIR}/model_tiny_en_v3_2"

test -f "${SRC_MODEL}/model.safetensors" || { echo "MISSING ${SRC_MODEL}/model.safetensors"; exit 2; }
cp -r "${SRC_MODEL}" "${MODEL_OUT}"

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "transformers==4.51.3" \
  "scikit-learn>=1.5.0" "scipy>=1.13.0" "sentencepiece>=0.2.0" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "onnxconverter-common>=1.14.0" "protobuf>=4.25.0"

echo "=== [1/2] Exporting 3/3 100%-Parity ONNX (FP32 / FP16 / Gather-INT8) ==="
python3 prompt_complexity_router/export_onnx_v2.py \
  --model-dir "${MODEL_OUT}" \
  --threads 4

echo "=== [2/2] Full 9-Suite Head-to-Head Eval (tiny-en v3.2 vs live tiny-en v2) ==="
python3 prompt_complexity_router/eval_router_v3.py \
  --eval-dir "${DATA_ROOT}/eval_suites" \
  --tamarillo-models "tamarillo-v3.2-tiny-en=${MODEL_OUT}" "tamarillo-v2-tiny-en-live=Tamarillo/prompt-complexity-router-tiny-en" \
  --out-json "${OUTPUT_DIR}/eval_tiny_en_v3_2.json"

echo "=== [run_finish_tiny_v3_2] COMPLETE! ==="
