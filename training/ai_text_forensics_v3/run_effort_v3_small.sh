#!/usr/bin/env bash
set -euo pipefail

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false
export TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "${OUTPUT_DIR}" /tmp/hf
exec > >(tee -a "${OUTPUT_DIR}/run.log") 2>&1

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
  "transformers==4.51.3" "accelerate>=0.34.0" "scikit-learn>=1.5.0" "scipy>=1.13.0" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "onnxconverter-common" "protobuf>=4.25.0"

DATA_DIR="/tmp/forensics_v3_small_data"
MODEL_DIR="${OUTPUT_DIR}/model_small_en_v3"
mkdir -p "${DATA_DIR}" "${MODEL_DIR}"

echo "=== [1/4] Building Exact Frozen Train/Val & 9 OOD Suites ==="
python3 ai_text_forensics_guard/data_builder_v2.py \
  --out-dir "${DATA_DIR}" \
  --raid-cache-dir "${RAID_CACHE}" \
  --frontier-dir "${FRONTIER_DIR}" \
  --synth-v2-dir "${SYNTH_V2_DIR}" \
  --seed 42

echo "=== [2/4] Training small-en v3 (149.6M ModernBERT-base, ICML-2025 Effort-SVD + Cross-Domain SupCon) ==="
python3 ai_text_forensics_guard/train_text_effort_v3.py \
  --base-model "answerdotai/ModernBERT-base" \
  --data-dir "${DATA_DIR}" \
  --output-dir "${MODEL_DIR}" \
  --max-length 2048 \
  --epochs 3.0 \
  --lr 1.5e-4 \
  --batch-size 10 \
  --grad-accum 6 \
  --keep-ratio 0.80 \
  --orth-weight 0.10 \
  --supcon-weight 0.20 \
  --fp-weight 1.40 \
  --lam-kl 0.30 \
  --jitter-prob 0.15 \
  --grad-checkpointing \
  --seed 2026

echo "=== [3/4] Exporting Parity-Verified ONNX (FP32 / FP16 / Gather-INT8) ==="
python3 ai_text_forensics_guard/export_onnx_v2.py --model-dir "${MODEL_DIR}" --threads 4

echo "=== [4/4] Head-to-Head 9-Suite OOD Eval (small-en v3 vs live small-en v2) ==="
python3 ai_text_forensics_guard/eval_suite_v2.py \
  --data-dir "${DATA_DIR}" \
  --models "small-en-v3-effort=${MODEL_DIR}" "small-en-v2-live=Tamarillo/ai-text-forensics-guard-small-en" \
  --out-json "${OUTPUT_DIR}/eval_small_v3_vs_v2.json"

rm -rf "${DATA_DIR}"
echo "=== AI TEXT FORENSICS SMALL-EN V3 EFFORT-SVD COMPLETE ==="
