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
TEACHER_DIR="${OUTPUT_ROOT}/89a8aa329386/model_base_en_v3"

test -d "${TEACHER_DIR}" || { echo "MISSING BASE V3 TEACHER"; exit 2; }

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" \
  "transformers==4.51.3" "accelerate>=0.34.0" "scikit-learn>=1.5.0" "scipy>=1.13.0" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "onnxconverter-common" "protobuf>=4.25.0"

echo "=== [1/4] Exporting Parity-Verified ONNX for base-en v3 (395.8M) ==="
OUT_BASE="${OUTPUT_DIR}/model_base_en_v3"
cp -r "${TEACHER_DIR}" "${OUT_BASE}"
python3 ai_text_forensics_guard/export_onnx_v2.py --model-dir "${OUT_BASE}" --threads 4

DATA_DIR="/tmp/forensics_v3_tiny_data"
TINY_DIR="${OUTPUT_DIR}/model_tiny_en_v3"
mkdir -p "${DATA_DIR}" "${TINY_DIR}"

echo "=== [2/4] Building Exact Frozen Train/Val & 9 OOD Suites ==="
python3 ai_text_forensics_guard/data_builder_v2.py \
  --out-dir "${DATA_DIR}" \
  --raid-cache-dir "${RAID_CACHE}" \
  --frontier-dir "${FRONTIER_DIR}" \
  --synth-v2-dir "${SYNTH_V2_DIR}" \
  --seed 42

echo "=== [3/4] Distilling tiny-en v3 (32.0M Ettin, Effort-SVD + 1,024-d Feature-KD from base-en v3) ==="
python3 ai_text_forensics_guard/train_text_effort_fkd_v3.py \
  --base-model "jhu-clsp/ettin-encoder-32m" \
  --teacher-dir "${TEACHER_DIR}" \
  --data-dir "${DATA_DIR}" \
  --output-dir "${TINY_DIR}" \
  --max-length 2048 \
  --epochs 3.5 \
  --lr 2.5e-4 \
  --batch-size 16 \
  --grad-accum 4 \
  --keep-ratio 0.75 \
  --orth-weight 0.08 \
  --supcon-weight 0.15 \
  --fp-weight 1.40 \
  --lam-kl 0.30 \
  --kd-weight 0.40 \
  --feat-weight 0.35 \
  --jitter-prob 0.12 \
  --grad-checkpointing \
  --seed 2026

echo "=== [4/4] Exporting tiny-en v3 ONNX & Head-to-Head 9-Suite OOD Eval vs live tiny-en v2.1 ==="
python3 ai_text_forensics_guard/export_onnx_v2.py --model-dir "${TINY_DIR}" --threads 4
python3 ai_text_forensics_guard/eval_suite_v2.py \
  --data-dir "${DATA_DIR}" \
  --models "tiny-en-v3-fkd=${TINY_DIR}" "tiny-en-v2.1-live=Tamarillo/ai-text-forensics-guard-tiny-en" \
  --out-json "${OUTPUT_DIR}/eval_tiny_v3_vs_v2_1.json"

rm -rf "${DATA_DIR}"
echo "=== BASE V3 ONNX + TINY-EN V3 FKD COMPLETE ==="
