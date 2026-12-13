#!/usr/bin/env bash
set -euo pipefail

# End-to-end Tamarillo/refusal-guard v2 (garak#2633 Short-Output + OOD Do-Not-Answer/JBB Breakthrough!)
# 1. Build v3 EN & Multilingual datasets + all 7 eval suites (6 frozen v1 + Phi-4 garak#2633 short-output)
# 2. Train internal mmBERT-base teacher (307.5M)
# 3. Distill Tamarillo/refusal-guard-small (140.6M) & tiny-en (32.0M) via Online 768-d Feature-KD + Logit-KD
# 4. Export parity-verified FP32/FP16/Selective-INT8 ONNX + 4-thread CPU latency benchmarks
# 5. Run unified 7-suite head-to-head eval vs live v1 + garak-refusal-detector + ProtectAI + garak-keyword!
# Usage: bash refusal_guard/run_refusal_v3_all.sh <SYNTH_V3_JOB_ID>

V3_SYNTH_JOB="${1:?Pass SYNTH_V3_JOB_ID}"
OUTPUT_ROOT="$(dirname "${OUTPUT_DIR}")"
V1_SYNTH_DIR="${OUTPUT_ROOT}/c20ee3ea6dfe"
V2_SYNTH_DIR="${OUTPUT_ROOT}/c913f98f2700/v2_synth"
V3_SYNTH_DIR="${OUTPUT_ROOT}/${V3_SYNTH_JOB}"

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
TEACHER_DIR="/tmp/work/teacher_base"

echo "=== [1/6] Building v3 Multilingual & EN Datasets + 7 Eval Suites ==="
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

echo "=== [2/6] Training Internal mmBERT-base (307.5M) Teacher ==="
python3 refusal_guard/train_fkd_v3.py \
  --base-model "jhu-clsp/mmBERT-base" \
  --data-dir "${DATA_MULTI}" \
  --output-dir "${TEACHER_DIR}" \
  --max-length 2048 \
  --epochs 2.0 \
  --lr 3e-5 \
  --batch-size 32 \
  --grad-accum 2 \
  --seed 42

echo "=== [3/6] Distilling Tamarillo/refusal-guard-small v2 (140.6M mmBERT-small, Feature-KD + Logit-KD) ==="
python3 refusal_guard/train_fkd_v3.py \
  --base-model "jhu-clsp/mmBERT-small" \
  --teacher-dir "${TEACHER_DIR}" \
  --data-dir "${DATA_MULTI}" \
  --output-dir "${OUTPUT_DIR}/small" \
  --max-length 2048 \
  --epochs 2.5 \
  --lr 4.5e-5 \
  --batch-size 32 \
  --grad-accum 2 \
  --seed 42

echo "=== [4/6] Distilling Tamarillo/refusal-guard-tiny-en v2 (32.0M ettin-encoder-32m, Feature-KD + Logit-KD) ==="
python3 refusal_guard/train_fkd_v3.py \
  --base-model "jhu-clsp/ettin-encoder-32m" \
  --teacher-dir "${TEACHER_DIR}" \
  --data-dir "${DATA_EN}" \
  --output-dir "${OUTPUT_DIR}/tiny-en" \
  --max-length 2048 \
  --epochs 3.0 \
  --lr 7e-5 \
  --batch-size 32 \
  --grad-accum 2 \
  --seed 42

echo "=== [5/6] Exporting Parity-Verified ONNX (FP32 / FP16 / Selective-INT8) + CPU Latency ==="
python3 refusal_guard/export_onnx_v2.py --model-dir "${OUTPUT_DIR}/tiny-en" --threads 4
python3 refusal_guard/export_onnx_v2.py --model-dir "${OUTPUT_DIR}/small" --threads 4

echo "=== [6/6] Unified 7-Suite Head-to-Head Evaluation (v2 vs live v1 vs garak vs ProtectAI) ==="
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
echo "=== REFUSAL-GUARD V2 (V3 PIPELINE) COMPLETE ==="
