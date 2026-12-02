#!/usr/bin/env bash
set -euo pipefail

VARIANT="${1:?Usage: run_export_eval_tier_v2.sh <small|tiny-en|base> SYNTH_JOB_ID SRC_JOB_ID}"
SYNTH_JOB_ID="${2:?Missing SYNTH_JOB_ID}"
SRC_JOB_ID="${3:?Missing SRC_JOB_ID}"

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
mkdir -p "${OUTPUT_DIR}/model"
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

OUT_ROOT="$(dirname "${OUTPUT_DIR}")"
SYNTH_DIR="${OUT_ROOT}/${SYNTH_JOB_ID}"
SRC_DIR="${OUT_ROOT}/${SRC_JOB_ID}"

echo "[finalize:${VARIANT}] Copying weights from ${SRC_DIR}/model -> ${OUTPUT_DIR}/model ..."
cp -a "${SRC_DIR}/model/." "${OUTPUT_DIR}/model/"
cp -f "${SRC_DIR}/dataset_stats.json" "${OUTPUT_DIR}/dataset_stats.json"

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "transformers==4.51.3" \
  "datasets>=3.0.0" "accelerate>=0.34.0" "scikit-learn>=1.5.0" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "onnxconverter-common>=1.14.0"

echo "[finalize:${VARIANT}] Exporting FP32 / FP16 / Gather-INT8 ONNX ..."
python3 agent_response_guard/export_onnx_v2.py \
  --model-dir "${OUTPUT_DIR}/model" \
  --threads 4

DATA_DIR="/tmp/resp_v2_eval_${VARIANT}"
python3 agent_response_guard/data_builder_v2.py \
  --out-dir "${DATA_DIR}" \
  --synth-dir "${SYNTH_DIR}" \
  --mode eval_only \
  --seed 42

echo "[finalize:${VARIANT}] Running 7-suite eval ..."
python3 agent_response_guard/eval_suite_v2.py \
  --data-dir "${DATA_DIR}" \
  --models "tamarillo-resp-v2-${VARIANT}=${OUTPUT_DIR}/model" \
  --out-json "${OUTPUT_DIR}/eval_${VARIANT}_v2.json"

rm -rf "${DATA_DIR}"
echo "[finalize:${VARIANT}] COMPLETE!"
