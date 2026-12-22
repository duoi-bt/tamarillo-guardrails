#!/usr/bin/env bash
set -euo pipefail

# Step 1: Synthesize 10-Language 2026 Multilingual AI-Text Forensics Corpus (Apache-2.0)
# + Cache strictly zero-touch external multilingual OOD benchmarks (SemEval2024-task8 & Portuguese)
export HF_HOME=/tmp/hf
export HF_DATASETS_CACHE=/tmp/hf/datasets
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=true

DATA_OUT="${OUTPUT_DIR}/multilingual_data"
mkdir -p "${OUTPUT_DIR}" "${DATA_OUT}" /tmp/hf /tmp/hf/datasets
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" \
  "transformers==4.51.3" "accelerate>=0.34.0" "sentencepiece" "protobuf>=4.25.0"

python3 ai_text_forensics_guard/synth_multilingual_2026.py \
  --out-dir "${DATA_OUT}" \
  --batch-size 32 \
  --seed 2026

ls -lh "${DATA_OUT}"
echo "=== MULTILINGUAL AI-TEXT FORENSICS 2026 SYNTHESIS COMPLETE ==="
