#!/usr/bin/env bash
set -euo pipefail

# Sprint #14 Slot #2: Upgrade #2 Bestseller `Tamarillo/ai-text-forensics-guard-tiny-en` (374 DL!)
# Warm-started Born-Again 2-Teacher Ensemble KD (0.50 * base-en v3 + 0.50 * live tiny-en v2.1)
# + 1,024-d Penultimate Feature-KD from LIVE base-en v3 (396M Effort-SVD).
# Preserves tiny-en v2.1's strong `raid_unseen_domains` (0.868) while capturing base-en v3's
# `dmitva`, `esl_human`, `raid_unseen_models/attacks`, and `long_context_tail` gains!

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false
export TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "${OUTPUT_DIR}" /tmp/hf
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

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

DATA_DIR="/tmp/forensics_v3_tiny_warm_data"
MODEL_DIR="${OUTPUT_DIR}/model_tiny_en_v3_warm_ens"
mkdir -p "${DATA_DIR}" "${MODEL_DIR}"

echo "=== [1/4] Building Exact Frozen Train/Val & 9 OOD Suites ==="
python3 ai_text_forensics_guard/data_builder_v2.py \
  --out-dir "${DATA_DIR}" \
  --raid-cache-dir "${RAID_CACHE}" \
  --frontier-dir "${FRONTIER_DIR}" \
  --synth-v2-dir "${SYNTH_V2_DIR}" \
  --seed 42

echo "=== [2/4] Warm-Start 2-Teacher Ensemble KD + 1,024-d Feature-KD (32M Ettin) ==="
python3 ai_text_forensics_guard/train_v2_1_fkd.py \
  --base-model "Tamarillo/ai-text-forensics-guard-tiny-en" \
  --warm-start \
  --teacher-id "${TEACHER_DIR}" \
  --teacher2-id "Tamarillo/ai-text-forensics-guard-tiny-en" \
  --teacher2-weight 0.50 \
  --data-dir "${DATA_DIR}" \
  --output-dir "${MODEL_DIR}" \
  --max-length 2048 \
  --epochs 2.5 \
  --lr 2.0e-5 \
  --batch-size 16 \
  --grad-accum 4 \
  --fp-weight 1.40 \
  --lam-kl 0.30 \
  --sup-weight 0.25 \
  --kd-weight 0.45 \
  --feat-weight 0.30 \
  --seed 2026

echo "=== [3/4] Exporting Parity-Verified ONNX ==="
python3 ai_text_forensics_guard/export_onnx_v2.py --model-dir "${MODEL_DIR}" --threads 4

echo "=== [4/4] Head-to-Head 9-Suite OOD Eval (tiny-en v3 warm-ens vs live tiny-en v2.1) ==="
python3 ai_text_forensics_guard/eval_suite_v2.py \
  --data-dir "${DATA_DIR}" \
  --models "tiny-en-v3-warm-ens=${MODEL_DIR}" "tiny-en-v2.1-live=Tamarillo/ai-text-forensics-guard-tiny-en" \
  --out-json "${OUTPUT_DIR}/eval_tiny_v3_warm_ens_vs_v2_1.json"

rm -rf "${DATA_DIR}"
echo "=== AI TEXT FORENSICS TINY-EN V3 WARM-ENSEMBLE COMPLETE ==="
