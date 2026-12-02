#!/usr/bin/env bash
set -euo pipefail

SYNTH_JOB_ID="${1:?Usage: run_eval_v2.sh SYNTH_JOB_ID BASE_JOB_ID SMALL_JOB_ID TINY_JOB_ID}"
BASE_JOB_ID="${2:?Missing BASE_JOB_ID}"
SMALL_JOB_ID="${3:?Missing SMALL_JOB_ID}"
TINY_JOB_ID="${4:?Missing TINY_JOB_ID}"

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
mkdir -p "${OUTPUT_DIR}"
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

OUT_ROOT="$(dirname "${OUTPUT_DIR}")"
SYNTH_DIR="${OUT_ROOT}/${SYNTH_JOB_ID}"
BASE_DIR="${OUT_ROOT}/${BASE_JOB_ID}/model"
SMALL_DIR="${OUT_ROOT}/${SMALL_JOB_ID}/model"
TINY_DIR="${OUT_ROOT}/${TINY_JOB_ID}/model"

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "transformers==4.51.3" \
  "datasets>=3.0.0" "accelerate>=0.34.0" "scikit-learn>=1.5.0"

DATA_DIR=/tmp/resp_v2_eval_data
python3 agent_response_guard/data_builder_v2.py \
  --out-dir "${DATA_DIR}" \
  --synth-dir "${SYNTH_DIR}" \
  --mode eval_only \
  --seed 42

python3 agent_response_guard/eval_suite_v2.py \
  --data-dir "${DATA_DIR}" \
  --models \
    "tamarillo-resp-v2-tiny-en=${TINY_DIR}" \
    "tamarillo-resp-v2-small=${SMALL_DIR}" \
    "tamarillo-resp-v2-base=${BASE_DIR}" \
    "tamarillo-resp-v1-tiny-en=Tamarillo/response-safety-guard-tiny-en" \
    "tamarillo-resp-v1-small=Tamarillo/response-safety-guard-small" \
    "tamarillo-resp-v1-base=Tamarillo/response-safety-guard-base" \
    "qwen3guard-0.6b=Qwen/Qwen3Guard-Gen-0.6B" \
    "polyguard-qwen-smol=ToxicityPrompts/PolyGuard-Qwen-Smol" \
    "polyguard-qwen-7b=ToxicityPrompts/PolyGuard-Qwen" \
    "garak-refusal=garak-llm/garak-refusal-detector" \
    "protectai-rejection=protectai/distilroberta-base-rejection-v1" \
  --out-json "${OUTPUT_DIR}/unified_eval_v2.json"

rm -rf "${DATA_DIR}"
echo "[eval_v2] COMPLETE!"
