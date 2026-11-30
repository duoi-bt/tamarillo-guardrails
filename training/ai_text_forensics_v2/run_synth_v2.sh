#!/usr/bin/env bash
set -euo pipefail

export HF_HOME="/tmp/hf"
export HF_DATASETS_CACHE="/tmp/hf/datasets"
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM="false"
export TORCH_COMPILE_DISABLE=1

mkdir -p "${OUTPUT_DIR}/logs" /tmp/hf
exec > >(tee -a "${OUTPUT_DIR}/logs/synth.log") 2>&1

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" "transformers==4.51.3" \
  accelerate safetensors sentencepiece protobuf

echo "[run_synth_f2] Synthesizing Qwen3-8B clean+humanizer train corpus & independent Phi-4-mini OOD humanizer test..."
python3 ai_text_forensics_guard/synth_forensics_v2.py \
  --out-dir "${OUTPUT_DIR}" \
  --n-qwen-clean 1600 \
  --n-phi4-clean 300 \
  --batch-size 32 \
  --seed 2026

ls -lh "${OUTPUT_DIR}"
cat "${OUTPUT_DIR}/synth_forensics_v2_summary.json"
echo "[run_synth_f2] COMPLETE!"
