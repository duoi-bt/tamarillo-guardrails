#!/usr/bin/env bash
set -euo pipefail

SYNTH_JOB_ID="${1:?Usage: run_train_base_v2.sh SYNTH_JOB_ID}"

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
mkdir -p "${OUTPUT_DIR}"
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

SYNTH_DIR="$(dirname "${OUTPUT_DIR}")/${SYNTH_JOB_ID}"
echo "[base_v2] Using synth dir: ${SYNTH_DIR}"
ls -lh "${SYNTH_DIR}"

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "transformers==4.51.3" \
  "datasets>=3.0.0" "accelerate>=0.34.0" "scikit-learn>=1.5.0" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "onnxconverter-common>=1.14.0"

DATA_DIR=/tmp/resp_v2_data_base
python3 agent_response_guard/data_builder_v2.py \
  --out-dir "${DATA_DIR}" \
  --synth-dir "${SYNTH_DIR}" \
  --mode multilingual \
  --max-polyguard 110000 \
  --n-long-haystack 10000 \
  --synth-upsample 6 \
  --seed 42
cp "${DATA_DIR}/dataset_stats.json" "${OUTPUT_DIR}/dataset_stats.json"

python3 agent_response_guard/train_v2.py \
  --base-model jhu-clsp/mmBERT-base \
  --data-dir "${DATA_DIR}" \
  --output-dir "${OUTPUT_DIR}/model" \
  --max-length 3584 \
  --epochs 2.0 \
  --lr 3.2e-5 \
  --batch-size 8 \
  --grad-accum 8 \
  --eval-batch-size 16 \
  --pos-weights "0.88,1.15,1.75" \
  --label-smoothing 0.02 \
  --ema-decay 0.996 \
  --pooling cls \
  --grad-checkpointing \
  --seed 42

python3 agent_response_guard/export_onnx_v2.py \
  --model-dir "${OUTPUT_DIR}/model" \
  --threads 4

python3 agent_response_guard/eval_suite_v2.py \
  --data-dir "${DATA_DIR}" \
  --models "tamarillo-resp-v2-base=${OUTPUT_DIR}/model" \
  --out-json "${OUTPUT_DIR}/eval_base_v2.json"

rm -rf "${DATA_DIR}" /tmp/train_agent_resp_v2_work
echo "[base_v2] COMPLETE!"
