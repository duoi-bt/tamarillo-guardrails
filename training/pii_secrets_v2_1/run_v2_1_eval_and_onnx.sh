#!/usr/bin/env bash
set -euo pipefail

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
mkdir -p "${OUTPUT_DIR}" /tmp/hf
exec > >(tee -a "${OUTPUT_DIR}/run.log") 2>&1

OUTPUT_ROOT="$(dirname "$OUTPUT_DIR")"
SYNTH_V2_DIR="${OUTPUT_ROOT}/8c89ce1e84a1"
SRC_SMALL="${OUTPUT_ROOT}/f88a372b0b31/model_small_v2_1"
SRC_BASE="${OUTPUT_ROOT}/24c279542e6d/model_base_v2_1"
test -f "${SRC_SMALL}/model.safetensors" || { echo "MISSING SMALL V2.1"; exit 2; }
test -f "${SRC_BASE}/model.safetensors" || { echo "MISSING BASE V2.1"; exit 2; }

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" \
  "transformers==4.51.3" "accelerate>=0.34.0" "seqeval>=1.2.2" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "onnxconverter-common" "protobuf>=4.25.0"

DATA_DIR="/tmp/pii_eval_v2_1"
OUT_SMALL="${OUTPUT_DIR}/model_small_v2_1"
OUT_BASE="${OUTPUT_DIR}/model_base_v2_1"
mkdir -p "${DATA_DIR}"
cp -r "${SRC_SMALL}" "${OUT_SMALL}"
cp -r "${SRC_BASE}" "${OUT_BASE}"

echo "=== [1/3] Building Exact 10 Frozen OOD + Hard-Neg + Long-Context Suites (--eval-only) ==="
python3 pii_secrets_guard/data_builder_v2.py \
  --out-dir "${DATA_DIR}" \
  --synth-v2-dir "${SYNTH_V2_DIR}" \
  --mode multilingual \
  --eval-only \
  --seed 42

echo "=== [2/3] Head-to-Head 10-Suite Eval (small v2.1 & base v2.1 vs live v2) ==="
python3 pii_secrets_guard/eval_suite_v2.py \
  --data-dir "${DATA_DIR}" \
  --models \
    "tamarillo-pii-v2.1-small=${OUT_SMALL}@8192" \
    "tamarillo-pii-v2-small-live=Tamarillo/pii-secrets-guard-small@8192" \
    "tamarillo-pii-v2.1-base=${OUT_BASE}@8192" \
    "tamarillo-pii-v2-base-live=Tamarillo/pii-secrets-guard-base@8192" \
  --limit-per-suite 500 \
  --out-json "${OUTPUT_DIR}/eval_v2_1_small_base_vs_v2.json"

echo "=== [3/3] Exporting Parity-Verified ONNX (FP32 / FP16 / Gather-INT8) for small & base v2.1 ==="
python3 pii_secrets_guard/export_onnx_v2.py --model-dir "${OUT_SMALL}" --threads 4
python3 pii_secrets_guard/export_onnx_v2.py --model-dir "${OUT_BASE}" --threads 4

rm -rf "${DATA_DIR}"
echo "=== PII SECRETS V2.1 EVAL + ONNX COMPLETE ==="
