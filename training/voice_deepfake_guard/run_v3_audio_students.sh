#!/usr/bin/env bash
set -euo pipefail

TIER="${1:?Usage: run_v3_audio_students.sh <small-en|tiny-en> TEACHER_JOB_ID TEACHER_SUBDIR}"
TEACHER_JOB_ID="${2:?Usage: run_v3_audio_students.sh <small-en|tiny-en> TEACHER_JOB_ID TEACHER_SUBDIR}"
TEACHER_SUBDIR="${3:?Usage: run_v3_audio_students.sh <small-en|tiny-en> TEACHER_JOB_ID TEACHER_SUBDIR}"
CACHE_JOB_ID="${CACHE_JOB_ID:-c23a68769131}"

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export HF_DATASETS_TRUST_REMOTE_CODE=0
export TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p /tmp/audio_cache_v2 "${OUTPUT_DIR}"
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

OUTPUT_ROOT="$(dirname "${OUTPUT_DIR}")"
TEACHER_DIR="${OUTPUT_ROOT}/${TEACHER_JOB_ID}/${TEACHER_SUBDIR}"
echo "=== VOICE DEEPFAKE GUARD v3 STUDENT (${TIER}) | TEACHER=${TEACHER_DIR} ==="
ls -la "${TEACHER_DIR}"

pip uninstall -y torchvision torchaudio > /dev/null 2>&1 || true
python3 -c "import torch; print(f'torch=={torch.__version__.split(\"+\")[0]}')" > /tmp/torch_pin.txt
apt-get update -qq && apt-get install -y -qq libsndfile1 > /dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "transformers==4.51.3" "soundfile" "scipy" "scikit-learn" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "huggingface_hub==0.34.4" "hf_transfer>=0.1.8"

tar -xf "${OUTPUT_ROOT}/${CACHE_JOB_ID}/audio_cache_v2.tar" -C /tmp/audio_cache_v2

if [[ "${TIER}" == "small-en" ]]; then
  BASE_MODEL="facebook/hubert-base-ls960"
  LR="4.5e-5"
  EPOCHS="5"
  BS="16"
  GA="2"
  OUT_NAME="small_en_v3"
elif [[ "${TIER}" == "tiny-en" ]]; then
  BASE_MODEL="ntu-spml/distilhubert"
  LR="7.0e-5"
  EPOCHS="6"
  BS="32"
  GA="1"
  OUT_NAME="tiny_en_v3"
else
  echo "Unknown TIER=${TIER}" >&2
  exit 2
fi

MODEL_OUT="${OUTPUT_DIR}/${OUT_NAME}"
python3 voice_deepfake_guard/train_audio_v3_effort.py \
  --base-model "${BASE_MODEL}" \
  --data-dir /tmp/audio_cache_v2 \
  --out-dir "${MODEL_OUT}" \
  --teacher-dir "${TEACHER_DIR}" \
  --en-only \
  --epochs "${EPOCHS}" \
  --batch-size "${BS}" \
  --grad-accum "${GA}" \
  --lr "${LR}" \
  --oc-weight 0.35 \
  --supcon-weight 0.15 \
  --kd-weight 0.40 \
  --kd-temp 2.0 \
  --seed 42

cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true

python3 voice_deepfake_guard/export_audio_onnx_v2.py \
  --model-dir "${MODEL_OUT}" \
  --data-dir /tmp/audio_cache_v2 \
  --out-json "${MODEL_OUT}/onnx_bench.json"

python3 voice_deepfake_guard/eval_audio_v2.py \
  --data-dir /tmp/audio_cache_v2 \
  --models "tamarillo-v3-${TIER}=${MODEL_OUT}" \
  --out-json "${OUTPUT_DIR}/eval_${TIER}_v3.json"

echo "=== VOICE DEEPFAKE GUARD v3 STUDENT (${TIER}) COMPLETE! ==="
