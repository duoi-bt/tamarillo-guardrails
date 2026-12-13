#!/usr/bin/env bash
set -euo pipefail

# Fast ~23-min Finish Job for Tamarillo/refusal-guard v2:
# Reuses already-distilled mmBERT-small v2 checkpoint (140.6M, distilled from 307.5M mmBERT-base teacher in cf45bb6d27df),
# performs Progressive TAKD Distillation (307.5M -> 140.6M -> 32.0M) to train tiny-en v2,
# exports parity-verified FP32/FP16/Gather-INT8 ONNX for BOTH tiers, and runs full 7-suite head-to-head eval!
# Usage: bash refusal_guard/run_refusal_v3_finish.sh <SYNTH_V3_JOB_ID> <SMALL_JOB_ID>

V3_SYNTH_JOB="${1:?Pass SYNTH_V3_JOB_ID}"
SMALL_JOB="${2:?Pass SMALL_JOB_ID}"
OUTPUT_ROOT="$(dirname "${OUTPUT_DIR}")"
V1_SYNTH_DIR="${OUTPUT_ROOT}/c20ee3ea6dfe"
V2_SYNTH_DIR="${OUTPUT_ROOT}/c913f98f2700/v2_synth"
V3_SYNTH_DIR="${OUTPUT_ROOT}/${V3_SYNTH_JOB}"
SMALL_SRC="${OUTPUT_ROOT}/${SMALL_JOB}/small"

export HF_HOME="/tmp/hf"
export HF_DATASETS_CACHE="/tmp/hf/datasets"
export HF_HUB_DISABLE_XET=1
export HF_DATASETS_TRUST_REMOTE_CODE=0
export TOKENIZERS_PARALLELISM="false"
export TORCH_COMPILE_DISABLE="1"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONPATH="refusal_guard"

mkdir -p "${OUTPUT_DIR}/logs" /tmp/hf /tmp/work
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/logs/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "datasets==3.6.0" "transformers==4.51.3" \
  scikit-learn accelerate safetensors sentencepiece protobuf onnx onnxruntime onnxconverter-common

DATA_MULTI="/tmp/work/data_multi"
DATA_EN="/tmp/work/data_en"

echo "=== [1/5] Copying Pre-Trained Distilled mmBERT-small v2 (${SMALL_SRC}) ==="
cp -r "${SMALL_SRC}" "${OUTPUT_DIR}/small"
ls -lh "${OUTPUT_DIR}/small"

echo "=== [2/5] Building v3 Multilingual & EN Datasets + 7 Eval Suites (seed=42) ==="
python3 refusal_guard/data_builder_v3.py \
  --out-dir "${DATA_MULTI}" \
  --v1-synth-dir "${V1_SYNTH_DIR}" \
  --v2-synth-dir "${V2_SYNTH_DIR}" \
  --v3-synth-dir "${V3_SYNTH_DIR}" \
  --mode multilingual \
  --max-polyguard 14000 \
  --seed 42
cp "${DATA_MULTI}/dataset_stats.json" "${OUTPUT_DIR}/dataset_stats_multi.json"

python3 refusal_guard/data_builder_v3.py \
  --out-dir "${DATA_EN}" \
  --v1-synth-dir "${V1_SYNTH_DIR}" \
  --v2-synth-dir "${V2_SYNTH_DIR}" \
  --v3-synth-dir "${V3_SYNTH_DIR}" \
  --mode en \
  --max-polyguard 14000 \
  --seed 42
cp "${DATA_EN}/dataset_stats.json" "${OUTPUT_DIR}/dataset_stats_en.json"

echo "=== [3/5] Progressive TAKD Distilling Tamarillo/refusal-guard-tiny-en v2 (32.0M from 140.6M small TA!) ==="
python3 refusal_guard/train_fkd_v3.py \
  --base-model "jhu-clsp/ettin-encoder-32m" \
  --teacher-dir "${OUTPUT_DIR}/small" \
  --data-dir "${DATA_EN}" \
  --output-dir "${OUTPUT_DIR}/tiny-en" \
  --max-length 2048 \
  --epochs 3.0 \
  --lr 7e-5 \
  --batch-size 32 \
  --grad-accum 2 \
  --seed 42

echo "=== [4/5] Exporting Parity-Verified ONNX (FP32 / FP16 / Gather-INT8 q8) + CPU Latency ==="
python3 refusal_guard/export_onnx_v2.py --model-dir "${OUTPUT_DIR}/tiny-en" --threads 4
python3 refusal_guard/export_onnx_v2.py --model-dir "${OUTPUT_DIR}/small" --threads 4

echo "=== [5/5] Unified 7-Suite Head-to-Head Evaluation (v2 vs live v1 vs garak vs ProtectAI) ==="
python3 refusal_guard/eval_suite_v3.py \
  --data-dir "${DATA_MULTI}" \
  --include-keyword-baseline \
  --models \
    "tamarillo-refusal-tiny-en=${OUTPUT_DIR}/tiny-en" \
    "tamarillo-refusal-small=${OUTPUT_DIR}/small" \
    "tamarillo-refusal-v1-tiny-en=Tamarillo/refusal-guard-tiny-en" \
    "tamarillo-refusal-v1-small=Tamarillo/refusal-guard-small" \
    "garak-refusal-detector=garak-llm/garak-refusal-detector" \
    "protectai-rejection-v1=ProtectAI/distilroberta-base-rejection-v1" \
  --out-json "${OUTPUT_DIR}/unified_eval_refusal_v3.json"

rm -rf /tmp/work
ls -lh "${OUTPUT_DIR}" "${OUTPUT_DIR}/tiny-en/onnx" "${OUTPUT_DIR}/small/onnx" || true
echo "=== REFUSAL-GUARD V2 FINISH COMPLETE ==="
