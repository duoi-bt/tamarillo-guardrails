#!/usr/bin/env bash
set -euo pipefail

# Stage B: Distill Tamarillo/injection-span-guard-{small,tiny-en} v3 via Online CrossTokSpanKD + Penultimate Feature-KD
# Usage: bash injection_span_guard/run_distill_student_v3.sh <small|tiny-en> <SYNTH_V3_JOB_ID> <BASE_V3_JOB_ID>

VARIANT="${1:?Pass small or tiny-en}"
SYNTH_JOB_ID="${2:?Pass SYNTH_V3_JOB_ID}"
BASE_JOB_ID="${3:?Pass BASE_V3_JOB_ID}"

OUTPUT_ROOT="$(dirname "${OUTPUT_DIR}")"
SYNTH_DIR="${OUTPUT_ROOT}/${SYNTH_JOB_ID}"
SYNTH_V2_DIR="${OUTPUT_ROOT}/276d37123097"
TEACHER_DIR="${OUTPUT_ROOT}/${BASE_JOB_ID}/model"

if [ "${VARIANT}" = "small" ]; then
  BASE_MODEL="jhu-clsp/mmBERT-small"
  MODE="multilingual"
  EPOCHS="1.6"
  LR="4e-5"
  LIVE_V2="Tamarillo/injection-span-guard-small"
  EVAL_KEY="tamarillo-small-v3.1"
  V2_KEY="tamarillo-small-v2"
else
  BASE_MODEL="jhu-clsp/ettin-encoder-32m"
  MODE="multilingual"
  EPOCHS="2.0"
  LR="6e-5"
  LIVE_V2="Tamarillo/injection-span-guard-tiny-en"
  EVAL_KEY="tamarillo-tiny-en-v3.1"
  V2_KEY="tamarillo-tiny-en-v2"
fi

export HF_HOME="/tmp/hf"
export HF_DATASETS_CACHE="/tmp/hf/datasets"
export HF_HUB_DISABLE_XET=1
export HF_DATASETS_TRUST_REMOTE_CODE=0
export TOKENIZERS_PARALLELISM="false"
export TORCH_COMPILE_DISABLE="1"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONPATH="injection_span_guard"

mkdir -p "${OUTPUT_DIR}/logs" /tmp/hf /tmp/work
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/logs/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "datasets==3.6.0" "transformers==4.51.3" \
  scikit-learn accelerate safetensors sentencepiece protobuf onnx onnxruntime

DATA_DIR="/tmp/work/data_${VARIANT}_v3"
MODEL_DIR="${OUTPUT_DIR}/model"

echo "=== [1/4] Building v3.1 Multi-Format Causal Planted-Task Dataset for ${VARIANT} ==="
python3 injection_span_guard/data_builder_v3_1.py \
  --out-dir "${DATA_DIR}" \
  --synth-dir "${SYNTH_DIR}" \
  --synth-v2-dir "${SYNTH_V2_DIR}" \
  --mode "${MODE}" \
  --n-blunt-pairs 14000 \
  --n-synth-pairs 10000 \
  --n-lc-pairs 6500 \
  --seed 42
cp "${DATA_DIR}/dataset_stats.json" "${OUTPUT_DIR}/dataset_stats.json"

echo "=== [2/4] Distilling ${VARIANT} v3 (${BASE_MODEL}) from base v3 (${TEACHER_DIR}) via Online CrossTokSpanKD + Feature-KD ==="
python3 injection_span_guard/train_distill_v3.py \
  --base-model "${BASE_MODEL}" \
  --teacher-dir "${TEACHER_DIR}" \
  --data-dir "${DATA_DIR}" \
  --output-dir "${MODEL_DIR}" \
  --max-length 2560 \
  --epochs "${EPOCHS}" \
  --lr "${LR}" \
  --batch-size 16 \
  --grad-accum 4 \
  --neg-doc-weight 1.8 \
  --seed 42

echo "=== [3/4] Unified 8-Suite Zero-Shot OOD Eval (${VARIANT} v3.1 vs v2 & base v3.1) ==="
python3 injection_span_guard/eval_suite_v3.py \
  --data-dir "${DATA_DIR}" \
  --models \
    "${EVAL_KEY}=${MODEL_DIR}" \
    "${V2_KEY}=${LIVE_V2}" \
    "tamarillo-base-v3.1=${TEACHER_DIR}" \
  --out-json "${OUTPUT_DIR}/v3_1_${VARIANT}_eval.json"

echo "=== [4/4] Exporting Parity-Verified ONNX (FP32 / FP16 / Gather-INT8) + 4-Length x86 CPU Latency ==="
python3 injection_span_guard/export_onnx.py --model-dir "${MODEL_DIR}" --threads 4

rm -rf /tmp/work
ls -lh "${MODEL_DIR}" "${MODEL_DIR}/onnx" || true
echo "=== INJECTION-SPAN-GUARD ${VARIANT} V3 COMPLETE ==="
