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
SYNTH_V2_DIR="${OUTPUT_ROOT}/8c89ce1e84a1"

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" \
  "transformers==4.51.3" "accelerate>=0.34.0" "sentencepiece>=0.2.0" "protobuf>=4.25.0"

DATA_DIR="/tmp/pii_v2_eval"
mkdir -p "${DATA_DIR}"

python3 pii_secrets_guard/data_builder_v2.py \
  --out-dir "${DATA_DIR}" \
  --synth-v2-dir "${SYNTH_V2_DIR}" \
  --mode multilingual \
  --eval-only \
  --seed 42

python3 pii_secrets_guard/eval_suite_v2.py \
  --data-dir "${DATA_DIR}" \
  --models \
    "tamarillo-pii-v2-base=${OUTPUT_ROOT}/${BASE_JOB}/model@8192" \
    "tamarillo-pii-v2-small=${OUTPUT_ROOT}/${SMALL_JOB}/model@8192" \
    "tamarillo-pii-v2-tiny-en=${OUTPUT_ROOT}/${TINY_JOB}/model@7999" \
    "tamarillo-pii-v1-base=Tamarillo/pii-secrets-guard-base@8192" \
    "tamarillo-pii-v1-small=Tamarillo/pii-secrets-guard-small@8192" \
    "tamarillo-pii-v1-tiny-en=Tamarillo/pii-secrets-guard-tiny-en@7999" \
  --include-baselines \
  --limit-per-suite 500 \
  --out-json "${OUTPUT_DIR}/unified_eval_v2.json"

rm -rf "${DATA_DIR}"
echo "[run_eval_v2] COMPLETE!"
