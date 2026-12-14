#!/usr/bin/env bash
set -euo pipefail

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export HF_DATASETS_TRUST_REMOTE_CODE=0
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "${OUTPUT_DIR}" /tmp/hf
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "transformers==4.51.3" accelerate sentencepiece protobuf

python3 zeroshot_policy_guard/synth_nli_clause_v3.py \
  --out-dir "${OUTPUT_DIR}" \
  --teacher-model "Qwen/Qwen3-8B" \
  --n-nli 3600 \
  --n-clause 900 \
  --batch-size 24 \
  --seed 202612

ls -lh "${OUTPUT_DIR}"
