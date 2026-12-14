#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-effort}"  # effort | full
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
echo "=== VOICE DEEPFAKE GUARD v3 (${MODE}) | CACHE=${CACHE_JOB_ID} ==="

pip uninstall -y torchvision torchaudio > /dev/null 2>&1 || true
python3 -c "import torch; print(f'torch=={torch.__version__.split(\"+\")[0]}')" > /tmp/torch_pin.txt
apt-get update -qq && apt-get install -y -qq libsndfile1 > /dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "transformers==4.51.3" "soundfile" "scipy" "scikit-learn" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "huggingface_hub==0.34.4" "hf_transfer>=0.1.8"

echo "=== Unpacking frozen v2 audio cache (42.9K train, 3.2K val, 7 OOD suites = 14.3K clips) ==="
tar -xf "${OUTPUT_ROOT}/${CACHE_JOB_ID}/audio_cache_v2.tar" -C /tmp/audio_cache_v2
ls -la /tmp/audio_cache_v2/*.jsonl

MODEL_OUT="${OUTPUT_DIR}/base_v3_${MODE}"
EXTRA_ARGS=()
if [[ "${MODE}" == "effort" ]]; then
  LR="1.0e-4"
  EXTRA_ARGS=(--effort-svd --effort-keep-ratio 0.80)
else
  LR="3.5e-5"
fi

echo "=== Training base v3 (${MODE}, XLS-R-300M, OC-Softmax + SupCon + SLS + RawBoost4/Telephony, 5 ep) ==="
python3 voice_deepfake_guard/train_audio_v3_effort.py \
  --base-model "facebook/wav2vec2-xls-r-300m" \
  --data-dir /tmp/audio_cache_v2 \
  --out-dir "${MODEL_OUT}" \
  --epochs 5 \
  --batch-size 16 \
  --grad-accum 2 \
  --grad-checkpoint \
  --lr "${LR}" \
  --oc-weight 0.35 \
  --supcon-weight 0.15 \
  --seed 42 \
  "${EXTRA_ARGS[@]}"

cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true

echo "=== Exporting base v3 (${MODE}) ONNX (FP32 + Native FP16 + Parity-Gated INT8) ==="
python3 voice_deepfake_guard/export_audio_onnx_v2.py \
  --model-dir "${MODEL_OUT}" \
  --data-dir /tmp/audio_cache_v2 \
  --out-json "${MODEL_OUT}/onnx_bench.json"

echo "=== Evaluating base v3 (${MODE}) across ALL 7 Frozen OOD Suites + Streaming Sweep ==="
python3 voice_deepfake_guard/eval_audio_v2.py \
  --data-dir /tmp/audio_cache_v2 \
  --models "tamarillo-v3-base-${MODE}=${MODEL_OUT}" \
  --out-json "${OUTPUT_DIR}/eval_base_v3_${MODE}.json"

echo "=== VOICE DEEPFAKE GUARD v3 (${MODE}) COMPLETE! ==="
