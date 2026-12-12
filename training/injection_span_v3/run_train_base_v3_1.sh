#!/usr/bin/env bash
set -euo pipefail

# Stage A (v3.1): Train Tamarillo/injection-span-guard-base v3.1 (307.5M mmBERT-base)
# with 3-Way Causal Blunt Planted-Task Triangle (tables/emails/code/csv/json/prose) + Terse/ANSI Hard Negs!
# Usage: bash injection_span_guard/run_train_base_v3_1.sh <SYNTH_V3_JOB_ID>

SYNTH_JOB_ID="${1:-8a9fba28a82c}"
OUTPUT_ROOT="$(dirname "${OUTPUT_DIR}")"
SYNTH_DIR="${OUTPUT_ROOT}/${SYNTH_JOB_ID}"
SYNTH_V2_DIR="${OUTPUT_ROOT}/276d37123097"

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

DATA_DIR="/tmp/work/data_base_v3_1"
MODEL_DIR="${OUTPUT_DIR}/model"

echo "=== [1/4] Building v3.1 Multi-Format Causal Planted-Task + Terse/ANSI Dataset ==="
python3 injection_span_guard/data_builder_v3_1.py \
  --out-dir "${DATA_DIR}" \
  --synth-dir "${SYNTH_DIR}" \
  --synth-v2-dir "${SYNTH_V2_DIR}" \
  --mode multilingual \
  --n-blunt-pairs 14000 \
  --n-synth-pairs 10000 \
  --n-lc-pairs 6500 \
  --seed 42
cp "${DATA_DIR}/dataset_stats.json" "${OUTPUT_DIR}/dataset_stats.json"

echo "=== [2/4] Training Tamarillo/injection-span-guard-base v3.1 (mmBERT-base, 1.5 ep) ==="
python3 injection_span_guard/train_v3.py \
  --base-model "jhu-clsp/mmBERT-base" \
  --data-dir "${DATA_DIR}" \
  --output-dir "${MODEL_DIR}" \
  --max-length 2560 \
  --epochs 1.5 \
  --lr 3e-5 \
  --batch-size 16 \
  --grad-accum 4 \
  --neg-doc-weight 1.8 \
  --seed 42

echo "=== [3/4] Unified 8-Suite Zero-Shot OOD Eval (base v3.1 vs v3.0, v2 & Baselines) ==="
python3 injection_span_guard/eval_suite_v3.py \
  --data-dir "${DATA_DIR}" \
  --models \
    "tamarillo-base-v3.1=${MODEL_DIR}" \
    "tamarillo-base-v3.0=${OUTPUT_ROOT}/966a9b141909/model" \
    "tamarillo-base-v2=Tamarillo/injection-span-guard-base" \
    "protectai-deberta-base-v2=protectai/deberta-v3-base-prompt-injection-v2" \
    "deepset-deberta-injection=deepset/deberta-v3-base-injection" \
    "horizon-pi-small=Horizon-Labs/prompt-injection-guard-small" \
    "horizon-pi-base=Horizon-Labs/prompt-injection-guard-base" \
  --out-json "${OUTPUT_DIR}/v3_1_base_eval.json"

echo "=== [4/4] Exporting Parity-Verified ONNX (FP32 / FP16 / Gather-INT8) + 4-Length x86 CPU Latency ==="
python3 injection_span_guard/export_onnx.py --model-dir "${MODEL_DIR}" --threads 4

rm -rf /tmp/work
ls -lh "${MODEL_DIR}" "${MODEL_DIR}/onnx" || true
echo "=== INJECTION-SPAN-GUARD BASE V3.1 COMPLETE ==="
