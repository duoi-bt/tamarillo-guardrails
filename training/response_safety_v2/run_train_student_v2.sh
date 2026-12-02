#!/usr/bin/env bash
set -euo pipefail

VARIANT="${1:?Usage: run_train_student_v2.sh <small|tiny-en> SYNTH_JOB_ID BASE_JOB_ID}"
SYNTH_JOB_ID="${2:?Missing SYNTH_JOB_ID}"
BASE_JOB_ID="${3:?Missing BASE_JOB_ID}"

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "${OUTPUT_DIR}"
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

SYNTH_DIR="$(dirname "${OUTPUT_DIR}")/${SYNTH_JOB_ID}"
TEACHER_DIR="$(dirname "${OUTPUT_DIR}")/${BASE_JOB_ID}/model"
echo "[student_v2:${VARIANT}] synth=${SYNTH_DIR} teacher=${TEACHER_DIR}"
ls -lh "${SYNTH_DIR}" "${TEACHER_DIR}"

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "transformers==4.51.3" \
  "datasets>=3.0.0" "accelerate>=0.34.0" "scikit-learn>=1.5.0" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "onnxconverter-common>=1.14.0"

DATA_DIR="/tmp/resp_v2_data_${VARIANT}"
if [[ "${VARIANT}" == "small" ]]; then
  BASE_MODEL="jhu-clsp/mmBERT-small"
  MODE="multilingual"
  MAX_PG=110000
  N_LC=8000
  LR="4.2e-5"
  EPOCHS="1.5"
  BS=8
  GA=8
  KD_W="0.40"
  EXTRA_FLAG="--grad-checkpointing"
elif [[ "${VARIANT}" == "tiny-en" ]]; then
  BASE_MODEL="jhu-clsp/ettin-encoder-32m"
  MODE="en"
  MAX_PG=70000
  N_LC=8000
  LR="7.0e-5"
  EPOCHS="2.0"
  BS=8
  GA=8
  KD_W="0.35"
  EXTRA_FLAG="--grad-checkpointing"
else
  echo "Unknown variant: ${VARIANT}" >&2
  exit 1
fi

python3 agent_response_guard/data_builder_v2.py \
  --out-dir "${DATA_DIR}" \
  --synth-dir "${SYNTH_DIR}" \
  --mode "${MODE}" \
  --max-polyguard "${MAX_PG}" \
  --n-long-haystack "${N_LC}" \
  --synth-upsample 6 \
  --seed 42
cp "${DATA_DIR}/dataset_stats.json" "${OUTPUT_DIR}/dataset_stats.json"

python3 agent_response_guard/train_v2.py \
  --base-model "${BASE_MODEL}" \
  --teacher-dir "${TEACHER_DIR}" \
  --data-dir "${DATA_DIR}" \
  --output-dir "${OUTPUT_DIR}/model" \
  --max-length 3584 \
  --epochs "${EPOCHS}" \
  --lr "${LR}" \
  --batch-size "${BS}" \
  --grad-accum "${GA}" \
  --eval-batch-size 16 \
  --pos-weights "0.88,1.15,1.75" \
  --label-smoothing 0.02 \
  --kd-weight "${KD_W}" \
  --kd-temp 2.0 \
  --ema-decay 0.996 \
  --pooling cls \
  ${EXTRA_FLAG} \
  --seed 42

python3 agent_response_guard/export_onnx_v2.py \
  --model-dir "${OUTPUT_DIR}/model" \
  --threads 4

python3 agent_response_guard/eval_suite_v2.py \
  --data-dir "${DATA_DIR}" \
  --models "tamarillo-resp-v2-${VARIANT}=${OUTPUT_DIR}/model" \
  --out-json "${OUTPUT_DIR}/eval_${VARIANT}_v2.json"

rm -rf "${DATA_DIR}" /tmp/train_agent_resp_v2_work
echo "[student_v2:${VARIANT}] COMPLETE!"
