#!/usr/bin/env bash
set -euo pipefail

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
mkdir -p "${OUTPUT_DIR}"
exec > >(tee -a "${OUTPUT_DIR}/run.log") 2>&1

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "transformers==4.51.3" "accelerate>=0.34.0"

python3 pii_secrets_guard/synth_pii_v2.py \
  --out-dir "${OUTPUT_DIR}" \
  --n-qwen-pos 2600 \
  --n-qwen-hn 700 \
  --n-phi4-pos 380 \
  --n-phi4-hn 140 \
  --batch-size 32 \
  --seed 2026

echo "[run_synth_v2] COMPLETE!"
