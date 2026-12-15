#!/usr/bin/env bash
set -euo pipefail

VARIANT="${1:?Usage: run_v3_tox_born_again.sh <base|small> SYNTH_V3_JOB [DATA_JOB_ID]}"
SYNTH_V3_JOB="${2:?Missing SYNTH_V3_JOB (e.g. edaeb8709240)}"
DATA_JOB_ID="${3:-06184227f626}"

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="toxicity_safety_guard"

mkdir -p "${OUTPUT_DIR}" /tmp/hf
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

OUTPUT_ROOT="$(dirname "${OUTPUT_DIR}")"
DATA_ROOT="${OUTPUT_ROOT}/${DATA_JOB_ID}/prepared_data"
SYNTH_JSONL="${OUTPUT_ROOT}/${SYNTH_V3_JOB}/qwen3_tox_v3_overrefusal_detox.jsonl"
CAL_DATA="/tmp/tox_v3_${VARIANT}_cal"
MODEL_OUT="${OUTPUT_DIR}/model"
mkdir -p "${CAL_DATA}" "${MODEL_OUT}"

test -f "${SYNTH_JSONL}" || { echo "FATAL: missing ${SYNTH_JSONL}"; exit 3; }

if [[ "${VARIANT}" == "base" ]]; then
  INIT_MODEL="Tamarillo/toxicity-safety-guard-base"
  LR="8.0e-6"
  TW="0.60,0.40"
elif [[ "${VARIANT}" == "small" ]]; then
  INIT_MODEL="Tamarillo/toxicity-safety-guard-small"
  LR="1.5e-5"
  TW="0.65,0.35"
else
  echo "Unknown variant: ${VARIANT}" && exit 2
fi

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "transformers==4.51.3" \
  "datasets>=3.0.0,<4.0.0" "scikit-learn>=1.5.0" "scipy>=1.13.0" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "protobuf>=4.25.0"

echo "=== [1/4] Building v3 Over-Refusal-Calibrated & 15-Lang Detox Mixture ==="
python3 toxicity_safety_guard/build_cal_v3.py \
  --base-data-dir "${DATA_ROOT}" \
  --synth-v3-jsonl "${SYNTH_JSONL}" \
  --out-dir "${CAL_DATA}" \
  --seed 202612
cp "${CAL_DATA}/cal_stats_v3.json" "${OUTPUT_DIR}/cal_stats_v3.json"

echo "=== [2/4] Born-Again Dual-Teacher + Crisp Hard-Negative Exclusion (${VARIANT} v3) ==="
python3 toxicity_safety_guard/train_v3_born_again.py \
  --init-model "${INIT_MODEL}" \
  --teachers "Tamarillo/toxicity-safety-guard-base,Tamarillo/toxicity-safety-guard-small" \
  --teacher-weights "${TW}" \
  --data-dir "${CAL_DATA}/data_multilingual" \
  --out-dir "${MODEL_OUT}" \
  --epochs 2 \
  --batch-size 8 \
  --grad-accum 8 \
  --lr "${LR}" \
  --max-length 3584 \
  --kd-weight 0.35 \
  --pos-weights "1.15,2.20,1.35,1.85,1.25,1.65,1.65,0.50" \
  --ema-decay 0.996 \
  --seed 202612

echo "=== [3/4] Exporting Triple ONNX (FP32 / FP16 / Gather-INT8) ==="
python3 toxicity_safety_guard/export_onnx_v2.py --model-dir "${MODEL_OUT}" --threads 4

echo "=== [4/4] Full 9-Suite Frozen Evaluation (${VARIANT} v3 vs live v2) ==="
python3 toxicity_safety_guard/eval_suite_v2.py \
  --eval-dir "${DATA_ROOT}/eval_suites" \
  --tamarillo-models \
    "tamarillo-v3-${VARIANT}=${MODEL_OUT}" \
    "tamarillo-v2-${VARIANT}-live=${INIT_MODEL}" \
  --out-json "${OUTPUT_DIR}/eval_${VARIANT}_v3_vs_v2.json"

rm -rf "${CAL_DATA}"
echo "=== TOXICITY-SAFETY-GUARD ${VARIANT} V3 COMPLETE! ==="
