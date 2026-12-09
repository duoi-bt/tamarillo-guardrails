#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/tmp/hf
export HF_HUB_DISABLE_XET=1
export TORCH_COMPILE_DISABLE=1
mkdir -p "${OUTPUT_DIR}" /tmp/hf
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

OUTPUT_ROOT="$(dirname "$OUTPUT_DIR")"
RAID_CACHE="${OUTPUT_ROOT}/af4ba32d99d8/raid_cache"
FRONTIER_DIR="${OUTPUT_ROOT}/a45e8057fa4d"
SYNTH_V2_DIR="${OUTPUT_ROOT}/13f988595893"
MODEL_DIR="${OUTPUT_ROOT}/f717a3b4dc1f/model"

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "datasets==3.6.0" "transformers==4.51.3" "scikit-learn>=1.5.0" "protobuf>=4.25.0"

DATA_DIR="/tmp/forensics_v2_data"
mkdir -p "${DATA_DIR}"
python3 ai_text_forensics_guard/data_builder_v2.py \
  --out-dir "${DATA_DIR}" \
  --raid-cache-dir "${RAID_CACHE}" \
  --frontier-dir "${FRONTIER_DIR}" \
  --synth-v2-dir "${SYNTH_V2_DIR}" \
  --seed 42

python3 ai_text_forensics_guard/eval_suite_v2.py \
  --data-dir "${DATA_DIR}" \
  --models "tiny-en-v2.1-fkd=${MODEL_DIR}" "tiny-en-v2-live=Tamarillo/ai-text-forensics-guard-tiny-en" \
  --out-json "${OUTPUT_DIR}/eval_v2_1_vs_v2.json"

rm -rf "${DATA_DIR}"
echo "=== EVAL V2.1 VS V2 COMPLETE ==="
