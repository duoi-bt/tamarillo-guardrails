#!/usr/bin/env bash
set -euo pipefail

# 8-min Finish Job: Export Triple ONNX (FP32 + FP16 + Gather-INT8) + Identical Frozen 7-Suite Eval
# on an already-converged response-safety-guard v3 checkpoint!
VARIANT="${1:?Usage: run_finish_v3.sh <base|small> SRC_JOB_ID [SYNTH_V2_JOB]}"
SRC_JOB_ID="${2:?Missing SRC_JOB_ID}"
SYNTH_V2_JOB="${3:-eacc556f13e5}"

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
export PYTHONPATH="agent_response_guard"

mkdir -p "${OUTPUT_DIR}/model" /tmp/hf /tmp/resp_eval_only
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

OUT_ROOT="$(dirname "${OUTPUT_DIR}")"
SRC_DIR="${OUT_ROOT}/${SRC_JOB_ID}"
SYNTH_V2_DIR="${OUT_ROOT}/${SYNTH_V2_JOB}"
MODEL_OUT="${OUTPUT_DIR}/model"
LIVE_V2="Tamarillo/response-safety-guard-${VARIANT}"

cp -a "${SRC_DIR}/model/." "${MODEL_OUT}/"
cp -f "${SRC_DIR}/cal_stats_v3.json" "${OUTPUT_DIR}/cal_stats_v3.json" 2>/dev/null || true

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "transformers==4.51.3" \
  "datasets>=3.0.0,<4.0.0" "accelerate>=0.34.0" "scikit-learn>=1.5.0" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "onnxconverter-common>=1.14.0" "protobuf>=4.25.0"

echo "=== [1/3] Building Identical Frozen 7-Suite Eval Splits ==="
python3 agent_response_guard/data_builder_v2.py \
  --out-dir /tmp/resp_eval_only \
  --synth-dir "${SYNTH_V2_DIR}" \
  --mode eval_only \
  --seed 42

echo "=== [2/3] Triple ONNX Export (FP32 + FP16 + Gather-INT8) ==="
python3 agent_response_guard/export_onnx_v2.py --model-dir "${MODEL_OUT}" --threads 4

echo "=== [3/3] Identical Frozen 7-Suite Evaluation (${VARIANT} v3 vs live v2) ==="
python3 agent_response_guard/eval_suite_v2.py \
  --data-dir /tmp/resp_eval_only \
  --models \
    "tamarillo-resp-v3-${VARIANT}=${MODEL_OUT}" \
    "tamarillo-resp-v2-${VARIANT}-live=${LIVE_V2}" \
  --out-json "${OUTPUT_DIR}/eval_resp_${VARIANT}_v3_vs_v2.json"

rm -rf /tmp/resp_eval_only
echo "=== RESPONSE-SAFETY-GUARD ${VARIANT} V3 FINISH COMPLETE! ==="
