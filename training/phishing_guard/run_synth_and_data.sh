#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "${OUTPUT_DIR}/synth_2026" "${OUTPUT_DIR}/phishing_data" /tmp/hf
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" "transformers==4.51.3" \
  "accelerate>=1.0.0" "safetensors" "sentencepiece" "protobuf"

echo "=== [1/2] Synthesizing Qwen3-8B (Apache-2.0) & Phi-4-mini (disjoint OOD) 2026 Phishing Corpora ==="
python3 phishing_guard/synth_phishing_2026.py \
  --out-dir "${OUTPUT_DIR}/synth_2026" \
  --n-train 4200 \
  --n-ood 840 \
  --batch-size 64 \
  --seed 2026
cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" || true

echo "=== [2/2] Building Commercially Clean Train/Val & 5 Strictly Zero-Touch OOD Suites ==="
python3 phishing_guard/build_phishing_data.py \
  --synth-dir "${OUTPUT_DIR}/synth_2026" \
  --out-dir "${OUTPUT_DIR}/phishing_data" \
  --seed 2026

ls -lh "${OUTPUT_DIR}/synth_2026" "${OUTPUT_DIR}/phishing_data" "${OUTPUT_DIR}/phishing_data/ood"
echo "=== PHISHING GUARD STEP 1 (SYNTH + DATA) COMPLETE ==="
