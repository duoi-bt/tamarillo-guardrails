#!/usr/bin/env bash
set -euo pipefail

# Canonical seed=42 10-suite apples-to-apples evaluation of tiny-en v2.1 (89b60baa59a7)
# matching /outputs/c76773043034/unified_eval_v2.json splits 100%!

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
mkdir -p "${OUTPUT_DIR}"
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

OUTPUT_ROOT="$(dirname "$OUTPUT_DIR")"
SYNTH_V2_DIR="${OUTPUT_ROOT}/8c89ce1e84a1"
V21_DIR="${OUTPUT_ROOT}/89b60baa59a7/model"
test -f "${V21_DIR}/model.safetensors" || { echo "MISSING 89b60baa59a7 model"; exit 2; }

lscpu | grep -E "Model name|Flags" | head -n 4 || true

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" \
  "transformers==4.51.3" "accelerate>=0.34.0" "seqeval>=1.2.2"

DATA_DIR="/tmp/pii_eval_s42"
mkdir -p "${DATA_DIR}"
python3 pii_secrets_guard/data_builder_v2.py \
  --out-dir "${DATA_DIR}" \
  --synth-v2-dir "${SYNTH_V2_DIR}" \
  --eval-only \
  --seed 42

python3 pii_secrets_guard/eval_suite_v2.py \
  --data-dir "${DATA_DIR}" \
  --models "tamarillo-pii-v2.1-tiny-en=${V21_DIR}@7999" \
  --limit-per-suite 500 \
  --out-json "${OUTPUT_DIR}/eval_tiny_v2_1_seed42.json"

rm -rf "${DATA_DIR}"
echo "[run_eval_tiny_v2_1_seed42] COMPLETE!"
