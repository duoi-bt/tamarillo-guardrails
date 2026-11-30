#!/usr/bin/env bash
set -euo pipefail

BASE_JOB="${1:?Usage: run_eval_v2.sh BASE_JOB SMALL_JOB TINY_JOB}"
SMALL_JOB="${2:?Missing SMALL_JOB}"
TINY_JOB="${3:?Missing TINY_JOB}"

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

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" \
  "transformers==4.51.3" "accelerate>=0.34.0" "scikit-learn>=1.5.0" \
  "sentencepiece>=0.2.0" "protobuf>=4.25.0"

DATA_DIR="/tmp/forensics_v2_eval"
mkdir -p "${DATA_DIR}"

python3 ai_text_forensics_guard/data_builder_v2.py \
  --out-dir "${DATA_DIR}" \
  --raid-cache-dir "${RAID_CACHE}" \
  --frontier-dir "${FRONTIER_DIR}" \
  --synth-v2-dir "${SYNTH_V2_DIR}" \
  --eval-only \
  --seed 42

python3 ai_text_forensics_guard/eval_suite_v2.py \
  --data-dir "${DATA_DIR}" \
  --models \
    "tamarillo-base-en-v2=${OUTPUT_ROOT}/${BASE_JOB}/model" \
    "tamarillo-small-en-v2=${OUTPUT_ROOT}/${SMALL_JOB}/model" \
    "tamarillo-tiny-en-v2=${OUTPUT_ROOT}/${TINY_JOB}/model" \
    "tamarillo-base-en-v1=Tamarillo/ai-text-forensics-guard-base-en" \
    "tamarillo-small-en-v1=Tamarillo/ai-text-forensics-guard-small-en" \
    "tamarillo-tiny-en-v1=Tamarillo/ai-text-forensics-guard-tiny-en" \
    "desklib-v1.01=desklib/ai-text-detector-v1.01" \
    "radar-vicuna-7b=TrustSafeAI/RADAR-Vicuna-7B" \
    "fakespot-roberta=fakespot-ai/roberta-base-ai-text-detection-v1" \
    "openai-roberta-large=openai-community/roberta-large-openai-detector" \
  --out-json "${OUTPUT_DIR}/unified_eval_v2.json"

rm -rf "${DATA_DIR}"
echo "[run_eval_v2] COMPLETE!"
