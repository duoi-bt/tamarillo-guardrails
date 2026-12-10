#!/usr/bin/env bash
set -euo pipefail

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
mkdir -p "${OUTPUT_DIR}"
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "transformers==4.51.3" "accelerate>=0.34.0"

python3 groundedness_guard/synth_rag_hallucination_spans_2026.py \
  --out-dir "${OUTPUT_DIR}" \
  --n-train-pairs 1600 \
  --n-ood-pairs 380 \
  --batch-size 32 \
  --seed 2026

echo "[run_synth_rag_2026] DONE!"
