#!/usr/bin/env bash
set -euo pipefail

BASE_MODEL="${1:?Usage: run_train_student_v2.sh BASE_MODEL MODE TEACHER_JOB_OR_NONE LR BS GA EPOCHS}"
MODE="${2:?Missing MODE (en|multilingual)}"
TEACHER_JOB="${3:?Missing TEACHER_JOB_OR_NONE}"
LR="${4:-4e-5}"
BS="${5:-16}"
GA="${6:-4}"
EPOCHS="${7:-2.5}"

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
mkdir -p "${OUTPUT_DIR}"
exec > >(tee -a "${OUTPUT_DIR}/run.log") 2>&1

OUTPUT_ROOT="$(dirname "$OUTPUT_DIR")"
SYNTH_V2_DIR="${OUTPUT_ROOT}/8c89ce1e84a1"
test -f "${SYNTH_V2_DIR}/qwen3_agent_pii_train.jsonl" || { echo "MISSING SYNTH V2"; exit 2; }

TEACHER_ARGS=()
if [ "${TEACHER_JOB}" != "none" ]; then
  TEACHER_DIR="${OUTPUT_ROOT}/${TEACHER_JOB}/model"
  test -f "${TEACHER_DIR}/config.json" || { echo "MISSING TEACHER at ${TEACHER_DIR}"; exit 2; }
  TEACHER_ARGS=(--teacher-dir "${TEACHER_DIR}" --kd-weight 0.40)
fi

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" \
  "transformers==4.51.3" "accelerate>=0.34.0" "seqeval>=1.2.2" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "protobuf>=4.25.0"

DATA_DIR="/tmp/pii_v2_data"
MODEL_DIR="${OUTPUT_DIR}/model"
mkdir -p "${DATA_DIR}" "${MODEL_DIR}"

if [ "${MODE}" = "en" ]; then
  python3 pii_secrets_guard/data_builder_v2.py \
    --out-dir "${DATA_DIR}" \
    --synth-v2-dir "${SYNTH_V2_DIR}" \
    --mode en \
    --max-nemotron-en 50000 \
    --max-gretel-en 30000 \
    --n-synth-secrets 22000 \
    --n-hard-negatives 14000 \
    --n-long-concat 8000 \
    --seed 42
else
  python3 pii_secrets_guard/data_builder_v2.py \
    --out-dir "${DATA_DIR}" \
    --synth-v2-dir "${SYNTH_V2_DIR}" \
    --mode multilingual \
    --max-nemotron-en 35000 \
    --max-nemotron-ja 10000 \
    --max-gretel-en 22000 \
    --max-gretel-multi 24000 \
    --max-wismut 45000 \
    --n-synth-secrets 18000 \
    --n-hard-negatives 12000 \
    --n-long-concat 8000 \
    --seed 42
fi

cp "${DATA_DIR}/dataset_stats.json" "${OUTPUT_DIR}/dataset_stats.json"

python3 pii_secrets_guard/train_v2.py \
  --base-model "${BASE_MODEL}" \
  --data-dir "${DATA_DIR}" \
  --output-dir "${MODEL_DIR}" \
  "${TEACHER_ARGS[@]}" \
  --max-length 2048 \
  --epochs "${EPOCHS}" \
  --lr "${LR}" \
  --batch-size "${BS}" \
  --grad-accum "${GA}" \
  --hn-weight 1.65 \
  --b-weight 1.15 \
  --grad-checkpointing \
  --seed 42

python3 pii_secrets_guard/export_onnx_v2.py --model-dir "${MODEL_DIR}" --threads 4

MAX_EVAL_LEN=8192
if [ "${MODE}" = "en" ]; then
  MAX_EVAL_LEN=7999
fi

python3 pii_secrets_guard/eval_suite_v2.py \
  --data-dir "${DATA_DIR}" \
  --models "student-v2=${MODEL_DIR}@${MAX_EVAL_LEN}" \
  --limit-per-suite 500 \
  --out-json "${OUTPUT_DIR}/eval_student_v2.json"

rm -rf "${DATA_DIR}"
echo "[run_train_student_v2] COMPLETE!"
