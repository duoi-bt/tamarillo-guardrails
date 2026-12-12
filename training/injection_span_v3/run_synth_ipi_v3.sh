#!/usr/bin/env bash
set -euo pipefail

export HF_HOME="/tmp/hf"
export HF_DATASETS_CACHE="/tmp/hf/datasets"
export HF_HUB_DISABLE_XET=1
export HF_DATASETS_TRUST_REMOTE_CODE=0
export TOKENIZERS_PARALLELISM="false"
export TORCH_COMPILE_DISABLE="1"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONPATH="injection_span_guard"

mkdir -p "${OUTPUT_DIR}/logs" /tmp/hf
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/logs/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "datasets==3.6.0" "transformers==4.51.3" \
  accelerate safetensors sentencepiece protobuf

python3 injection_span_guard/synth_ipi_v3.py \
  --teacher "Qwen/Qwen3-8B" \
  --batch-size 128 \
  --out-dir "${OUTPUT_DIR}" \
  --seed 202612

ls -lh "${OUTPUT_DIR}"
