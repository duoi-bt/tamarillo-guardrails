#!/usr/bin/env bash
set -euo pipefail

# Upgrade `Tamarillo/voice-deepfake-guard-tiny-en` (23.7M DistilHuBERT, 189 DL, #3 on HF for "voice deepfake"!)
# Warm-Start Born-Again 2-Teacher Ensemble KD (0.50 * base v3 6.78% EER + 0.50 * live tiny-en v2)
# + Asymmetric OC-Softmax + Cross-Source SupCon + Streaming Multi-Window Curriculum!

TEACHER_JOB_ID="${1:-59a02b80074c}"
TEACHER_SUBDIR="${2:-base_v3_full}"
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
test -d "${TEACHER_DIR}" || { echo "MISSING ${TEACHER_DIR}"; exit 2; }

pip uninstall -y torchvision torchaudio > /dev/null 2>&1 || true
python3 -c "import torch; print(f'torch=={torch.__version__.split(\"+\")[0]}')" > /tmp/torch_pin.txt
apt-get update -qq && apt-get install -y -qq libsndfile1 > /dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "transformers==4.51.3" "soundfile" "scipy" "scikit-learn" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "huggingface_hub==0.34.4" "hf_transfer>=0.1.8"

tar -xf "${OUTPUT_ROOT}/${CACHE_JOB_ID}/audio_cache_v2.tar" -C /tmp/audio_cache_v2

MODEL_OUT="${OUTPUT_DIR}/tiny_en_v3_warm_ens"
echo "=== [1/3] Warm-Start 2-Teacher Ensemble KD (voice-deepfake-guard-tiny-en, 23.7M DistilHuBERT) ==="
python3 voice_deepfake_guard/train_audio_v3_effort.py \
  --base-model "Tamarillo/voice-deepfake-guard-tiny-en" \
  --data-dir /tmp/audio_cache_v2 \
  --out-dir "${MODEL_OUT}" \
  --teacher-dir "${TEACHER_DIR}" \
  --teacher2-dir "Tamarillo/voice-deepfake-guard-tiny-en" \
  --teacher2-weight 0.50 \
  --en-only \
  --epochs 4 \
  --batch-size 32 \
  --grad-accum 1 \
  --lr 3.0e-5 \
  --oc-weight 0.35 \
  --supcon-weight 0.15 \
  --kd-weight 0.50 \
  --kd-temp 2.0 \
  --seed 2026

echo "=== [2/3] Exporting Parity-Verified ONNX (FP32 / FP16 / INT8) ==="
python3 voice_deepfake_guard/export_audio_onnx_v2.py \
  --model-dir "${MODEL_OUT}" \
  --data-dir /tmp/audio_cache_v2 \
  --out-json "${MODEL_OUT}/onnx_bench.json"

echo "=== [3/3] Head-to-Head OOD Eval (tiny-en v3 warm-ens vs live tiny-en v2) ==="
python3 voice_deepfake_guard/eval_audio_v2.py \
  --data-dir /tmp/audio_cache_v2 \
  --models "tamarillo-v3-tiny-en=${MODEL_OUT}" "tamarillo-v2-tiny-en-live=Tamarillo/voice-deepfake-guard-tiny-en" \
  --out-json "${OUTPUT_DIR}/eval_tiny_en_v3_vs_v2.json"

echo "=== VOICE DEEPFAKE GUARD TINY-EN V3 WARM-ENSEMBLE COMPLETE! ==="
