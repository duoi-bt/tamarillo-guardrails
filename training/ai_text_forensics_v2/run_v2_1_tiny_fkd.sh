#!/usr/bin/env bash
set -euo pipefail

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false
export TORCH_COMPILE_DISABLE=1
mkdir -p "${OUTPUT_DIR}" /tmp/hf
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

OUTPUT_ROOT="$(dirname "$OUTPUT_DIR")"
RAID_CACHE="${OUTPUT_ROOT}/af4ba32d99d8/raid_cache"
FRONTIER_DIR="${OUTPUT_ROOT}/a45e8057fa4d"
SYNTH_V2_DIR="${OUTPUT_ROOT}/13f988595893"

test -f "${RAID_CACHE}/train_raid.jsonl" || { echo "MISSING RAID CACHE"; exit 2; }
test -f "${FRONTIER_DIR}/frontier_2026_train.jsonl" || { echo "MISSING FRONTIER DIR"; exit 2; }
test -f "${SYNTH_V2_DIR}/qwen3_forensics_train_v2.jsonl" || { echo "MISSING SYNTH V2"; exit 2; }

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" \
  "transformers==4.51.3" "accelerate>=0.34.0" "scikit-learn>=1.5.0" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "onnxconverter-common" "protobuf>=4.25.0"

DATA_DIR="/tmp/forensics_v2_data"
MODEL_DIR="${OUTPUT_DIR}/model"
mkdir -p "${DATA_DIR}" "${MODEL_DIR}"

echo "=== [1/4] Building Exact v2 Train/Val & 10 Frozen OOD Suites ==="
python3 ai_text_forensics_guard/data_builder_v2.py \
  --out-dir "${DATA_DIR}" \
  --raid-cache-dir "${RAID_CACHE}" \
  --frontier-dir "${FRONTIER_DIR}" \
  --synth-v2-dir "${SYNTH_V2_DIR}" \
  --seed 42
cp "${DATA_DIR}/dataset_stats.json" "${OUTPUT_DIR}/dataset_stats.json"
cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" || true

echo "=== [2/4] Distilling tiny-en v2.1 (32M Ettin, 1,024-d Feature-KD + Logit-KD from base-en 396M) ==="
python3 ai_text_forensics_guard/train_v2_1_fkd.py \
  --base-model "jhu-clsp/ettin-encoder-32m" \
  --teacher-id "Tamarillo/ai-text-forensics-guard-base-en" \
  --data-dir "${DATA_DIR}" \
  --output-dir "${MODEL_DIR}" \
  --max-length 2048 \
  --epochs 3.5 \
  --lr 5e-5 \
  --batch-size 16 \
  --grad-accum 4 \
  --fp-weight 1.40 \
  --lam-kl 0.30 \
  --sup-weight 0.30 \
  --kd-weight 0.40 \
  --feat-weight 0.30 \
  --seed 2026
cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" || true

echo "=== [3/4] Exporting Parity-Verified ONNX (FP32 / FP16 / INT8) ==="
python3 ai_text_forensics_guard/export_onnx_v2.py --model-dir "${MODEL_DIR}" --threads 4
cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" || true

echo "=== [4/4] Head-to-Head 10-Suite OOD Evaluation (tiny-en v2.1 vs live tiny-en v2 vs base-en v2) ==="
python3 ai_text_forensics_guard/eval_suite_v2.py \
  --data-dir "${DATA_DIR}" \
  --models "tiny-en-v2.1-fkd=${MODEL_DIR},tiny-en-v2-live=Tamarillo/ai-text-forensics-guard-tiny-en" \
  --out-json "${OUTPUT_DIR}/eval_v2_1_vs_v2.json"

rm -rf "${DATA_DIR}"
echo "=== AI TEXT FORENSICS TINY-EN V2.1 FEATURE-KD COMPLETE ==="
