#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_COMPILE_DISABLE=1

: "${SYNTH_DATA_JOB:?SYNTH_DATA_JOB env var is required (e.g. fc5b3f35f7c1)}"
: "${OOD_CLEAN_JOB:?OOD_CLEAN_JOB env var is required (e.g. 603412898a59)}"
OUTPUT_ROOT="$(dirname "$OUTPUT_DIR")"
DATA_DIR="${OUTPUT_ROOT}/${SYNTH_DATA_JOB}/phishing_data"
OOD_CLEAN_DIR="${OUTPUT_ROOT}/${OOD_CLEAN_JOB}/ood_clean"
TEACHER_DIR="${OUTPUT_DIR}/_teacher_tmp"
TINY_DIR="${OUTPUT_DIR}/phishing-guard-tiny-en"
SMALL_DIR="${OUTPUT_DIR}/phishing-guard-small"

mkdir -p "${OUTPUT_DIR}" "${TINY_DIR}" "${SMALL_DIR}" /tmp/hf
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

test -f "${DATA_DIR}/train_all.jsonl" || { echo "Missing ${DATA_DIR}/train_all.jsonl"; exit 2; }
test -f "${OOD_CLEAN_DIR}/ood_phi4_multilingual_2026.jsonl" || { echo "Missing ${OOD_CLEAN_DIR}/ood_phi4_multilingual_2026.jsonl"; exit 2; }
ls -lh "${DATA_DIR}" "${OOD_CLEAN_DIR}"

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" "transformers==4.51.3" \
  "accelerate>=1.0.0" "safetensors" "sentencepiece" "protobuf" \
  "scikit-learn" "scipy" "onnx" "onnxruntime" "onnxconverter-common"

echo "=== [1/5] Training Internal Teacher: jhu-clsp/mmBERT-base (307.5M, NOT shipped) ==="
python3 phishing_guard/train_phishing.py \
  --backbone "jhu-clsp/mmBERT-base" \
  --train-jsonl "${DATA_DIR}/train_all.jsonl" \
  --val-jsonl "${DATA_DIR}/val_all.jsonl" \
  --out-dir "${TEACHER_DIR}" \
  --max-length 1536 \
  --epochs 3 \
  --batch-size 16 \
  --grad-accum 2 \
  --lr 2.5e-5 \
  --attn-impl eager \
  --grad-ckpt \
  --seed 2026
cp -f "${TEACHER_DIR}/train_summary.json" "${OUTPUT_DIR}/teacher_train_summary.json" || true
cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" || true

echo "=== [2/5] Distilling Tamarillo/phishing-guard-tiny-en (32M Ettin, Feature-KD + Logit-KD) ==="
python3 phishing_guard/train_phishing.py \
  --backbone "jhu-clsp/ettin-encoder-32m" \
  --teacher-dir "${TEACHER_DIR}" \
  --train-jsonl "${DATA_DIR}/train_en.jsonl" \
  --val-jsonl "${DATA_DIR}/val_en.jsonl" \
  --out-dir "${TINY_DIR}" \
  --max-length 1536 \
  --epochs 4 \
  --batch-size 24 \
  --grad-accum 2 \
  --lr 5e-5 \
  --sup-weight 0.40 \
  --kd-weight 0.35 \
  --feat-weight 0.25 \
  --attn-impl eager \
  --grad-ckpt \
  --seed 2026
cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" || true

echo "=== [3/5] Distilling Tamarillo/phishing-guard-small (141M mmBERT-small, Feature-KD + Logit-KD) ==="
python3 phishing_guard/train_phishing.py \
  --backbone "jhu-clsp/mmBERT-small" \
  --teacher-dir "${TEACHER_DIR}" \
  --train-jsonl "${DATA_DIR}/train_all.jsonl" \
  --val-jsonl "${DATA_DIR}/val_all.jsonl" \
  --out-dir "${SMALL_DIR}" \
  --max-length 1536 \
  --epochs 4 \
  --batch-size 16 \
  --grad-accum 2 \
  --lr 3.5e-5 \
  --sup-weight 0.40 \
  --kd-weight 0.35 \
  --feat-weight 0.25 \
  --attn-impl eager \
  --grad-ckpt \
  --seed 2026

rm -rf "${TEACHER_DIR}"
cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" || true

echo "=== [4/5] Exporting ONNX (FP32, LayerNorm-FP32 FP16, speed+parity-gated INT8) & CPU Latency ==="
python3 phishing_guard/export_onnx_phishing.py \
  --model-dir "${TINY_DIR}" \
  --val-jsonl "${DATA_DIR}/val_en.jsonl" \
  --long-jsonl "${OOD_CLEAN_DIR}/ood_long_context_tail.jsonl" \
  --out-json "${OUTPUT_DIR}/onnx_bench_tiny.json"

python3 phishing_guard/export_onnx_phishing.py \
  --model-dir "${SMALL_DIR}" \
  --val-jsonl "${DATA_DIR}/val_all.jsonl" \
  --long-jsonl "${OOD_CLEAN_DIR}/ood_long_context_tail.jsonl" \
  --out-json "${OUTPUT_DIR}/onnx_bench_small.json"
cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" || true

echo "=== [5/5] 8-Model 5-Suite Strictly Zero-Touch OOD Benchmark ==="
python3 phishing_guard/eval_phishing_5suite.py \
  --ood-dir "${OOD_CLEAN_DIR}" \
  --tiny-dir "${TINY_DIR}" \
  --small-dir "${SMALL_DIR}" \
  --out-json "${OUTPUT_DIR}/eval_phishing_5suite.json"

ls -lh "${OUTPUT_DIR}" "${TINY_DIR}" "${TINY_DIR}/onnx" "${SMALL_DIR}" "${SMALL_DIR}/onnx"
echo "=== PHISHING GUARD STEP 2 (TRAIN + ONNX + 5-SUITE OOD EVAL) COMPLETE ==="
