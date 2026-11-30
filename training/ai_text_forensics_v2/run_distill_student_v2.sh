#!/usr/bin/env bash
set -euo pipefail

BASE_MODEL="${1:?Usage: run_distill_student_v2.sh BASE_MODEL TEACHER_JOB_ID LR BATCH_SIZE GRAD_ACCUM}"
TEACHER_JOB_ID="${2:?Missing TEACHER_JOB_ID}"
LR="${3:-4e-5}"
BS="${4:-16}"
GA="${5:-4}"

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
mkdir -p "${OUTPUT_DIR}"
exec > >(tee -a "${OUTPUT_DIR}/run.log") 2>&1

OUTPUT_ROOT="$(dirname "$OUTPUT_DIR")"
RAID_CACHE="${OUTPUT_ROOT}/af4ba32d99d8/raid_cache"
FRONTIER_DIR="${OUTPUT_ROOT}/a45e8057fa4d"
SYNTH_V2_DIR="${OUTPUT_ROOT}/13f988595893"
TEACHER_DIR="${OUTPUT_ROOT}/${TEACHER_JOB_ID}/model"

test -f "${RAID_CACHE}/train_raid.jsonl" || { echo "MISSING RAID CACHE"; exit 2; }
test -f "${FRONTIER_DIR}/frontier_2026_train.jsonl" || { echo "MISSING FRONTIER DIR"; exit 2; }
test -f "${SYNTH_V2_DIR}/qwen3_forensics_train_v2.jsonl" || { echo "MISSING SYNTH V2"; exit 2; }
test -f "${TEACHER_DIR}/config.json" || { echo "MISSING TEACHER MODEL at ${TEACHER_DIR}"; exit 2; }

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" \
  "transformers==4.51.3" "accelerate>=0.34.0" "scikit-learn>=1.5.0" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "protobuf>=4.25.0"

DATA_DIR="/tmp/forensics_v2_data"
MODEL_DIR="${OUTPUT_DIR}/model"
mkdir -p "${DATA_DIR}" "${MODEL_DIR}"

python3 ai_text_forensics_guard/data_builder_v2.py \
  --out-dir "${DATA_DIR}" \
  --raid-cache-dir "${RAID_CACHE}" \
  --frontier-dir "${FRONTIER_DIR}" \
  --synth-v2-dir "${SYNTH_V2_DIR}" \
  --seed 42

cp "${DATA_DIR}/dataset_stats.json" "${OUTPUT_DIR}/dataset_stats.json"

python3 ai_text_forensics_guard/train_v2.py \
  --base-model "${BASE_MODEL}" \
  --teacher-dir "${TEACHER_DIR}" \
  --data-dir "${DATA_DIR}" \
  --output-dir "${MODEL_DIR}" \
  --max-length 2048 \
  --epochs 2.5 \
  --lr "${LR}" \
  --batch-size "${BS}" \
  --grad-accum "${GA}" \
  --fp-weight 1.65 \
  --lam-kl 0.30 \
  --kd-weight 0.45 \
  --grad-checkpointing \
  --seed 42

python3 ai_text_forensics_guard/export_onnx_v2.py --model-dir "${MODEL_DIR}" --threads 4

python3 ai_text_forensics_guard/eval_suite_v2.py \
  --data-dir "${DATA_DIR}" \
  --models "student-v2=${MODEL_DIR}" \
  --out-json "${OUTPUT_DIR}/eval_student_v2.json"

rm -rf "${DATA_DIR}"
echo "[run_distill_student_v2] COMPLETE!"
