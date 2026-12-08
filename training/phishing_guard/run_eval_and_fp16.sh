#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TORCH_COMPILE_DISABLE=1

: "${SYNTH_DATA_JOB:=fc5b3f35f7c1}"
: "${OOD_CLEAN_JOB:=603412898a59}"
: "${TRAIN_JOB:=b7a0b1e7eeff}"

OUTPUT_ROOT="$(dirname "$OUTPUT_DIR")"
DATA_DIR="${OUTPUT_ROOT}/${SYNTH_DATA_JOB}/phishing_data"
OOD_CLEAN_DIR="${OUTPUT_ROOT}/${OOD_CLEAN_JOB}/ood_clean"
TINY_DIR="${OUTPUT_ROOT}/${TRAIN_JOB}/phishing-guard-tiny-en"
SMALL_DIR="${OUTPUT_ROOT}/${TRAIN_JOB}/phishing-guard-small"

mkdir -p "${OUTPUT_DIR}/fp16_exports" /tmp/hf
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "transformers==4.51.3" \
  "safetensors" "sentencepiece" "protobuf" "scikit-learn" "scipy" \
  "onnx" "onnxruntime" "onnxconverter-common"

echo "=== [1/2] 8-Model 5-Suite Strictly Zero-Touch OOD Benchmark ==="
python3 phishing_guard/eval_phishing_5suite.py \
  --ood-dir "${OOD_CLEAN_DIR}" \
  --tiny-dir "${TINY_DIR}" \
  --small-dir "${SMALL_DIR}" \
  --out-json "${OUTPUT_DIR}/eval_phishing_5suite.json"
cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" || true

echo "=== [2/2] Rotary-Safe FP16 ONNX Export & 512/2048-Tok Parity Verification ==="
python3 phishing_guard/export_fp16_clean.py \
  --model-dir "${TINY_DIR}" \
  --val-jsonl "${DATA_DIR}/val_en.jsonl" \
  --long-jsonl "${OOD_CLEAN_DIR}/ood_long_context_tail.jsonl" \
  --out-onnx "${OUTPUT_DIR}/fp16_exports/tiny_model_fp16.onnx" \
  --out-json "${OUTPUT_DIR}/fp16_tiny.json"

python3 phishing_guard/export_fp16_clean.py \
  --model-dir "${SMALL_DIR}" \
  --val-jsonl "${DATA_DIR}/val_all.jsonl" \
  --long-jsonl "${OOD_CLEAN_DIR}/ood_long_context_tail.jsonl" \
  --out-onnx "${OUTPUT_DIR}/fp16_exports/small_model_fp16.onnx" \
  --out-json "${OUTPUT_DIR}/fp16_small.json"

ls -lh "${OUTPUT_DIR}" "${OUTPUT_DIR}/fp16_exports"
echo "=== PHISHING GUARD EVAL + FP16 COMPLETE ==="
