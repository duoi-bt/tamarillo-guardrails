#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/tmp/hf
export HF_HUB_DISABLE_XET=1
export TORCH_COMPILE_DISABLE=1
mkdir -p "${OUTPUT_DIR}" /tmp/hf
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "transformers==4.51.3" "safetensors" "sentencepiece" "protobuf" "scikit-learn"

python3 phishing_guard/eval_en_and_optf1.py
