#!/usr/bin/env bash
set -euo pipefail

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
mkdir -p "${OUTPUT_DIR}"
exec > >(tee -a "${OUTPUT_DIR}/run.log") 2>&1

OUTPUT_ROOT="$(dirname "$OUTPUT_DIR")"
SYNTH_V2_DIR="${OUTPUT_ROOT}/8c89ce1e84a1"
test -f "${SYNTH_V2_DIR}/qwen3_agent_pii_train.jsonl" || { echo "MISSING SYNTH V2 at ${SYNTH_V2_DIR}"; exit 2; }
test -f "${SYNTH_V2_DIR}/phi4_agent_pii_ood_test.jsonl" || { echo "MISSING PHI4 OOD at ${SYNTH_V2_DIR}"; exit 2; }

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" \
  "transformers==4.51.3" "accelerate>=0.34.0" "seqeval>=1.2.2" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "protobuf>=4.25.0"

DATA_DIR="/tmp/pii_v2_data"
MODEL_DIR="${OUTPUT_DIR}/model"
mkdir -p "${DATA_DIR}" "${MODEL_DIR}"

python3 pii_secrets_guard/data_builder_v2.py \
  --out-dir "${DATA_DIR}" \
  --synth-v2-dir "${SYNTH_V2_DIR}" \
  --mode multilingual \
  --max-nemotron-en 35000 \
  --max-nemotron-ja 10000 \
  --max-gretel-en 22000 \
  --max-gretel-multi 24000 \
  --max-wismut 45000 \
  --n-synth-secrets 18000 \
  --n-hard-negatives 12000 \
  --n-long-concat 8000 \
  --seed 42

cp "${DATA_DIR}/dataset_stats.json" "${OUTPUT_DIR}/dataset_stats.json"

python3 pii_secrets_guard/train_v2.py \
  --base-model "jhu-clsp/mmBERT-base" \
  --data-dir "${DATA_DIR}" \
  --output-dir "${MODEL_DIR}" \
  --max-length 2048 \
  --epochs 2.0 \
  --lr 3.0e-5 \
  --batch-size 16 \
  --grad-accum 4 \
  --hn-weight 1.65 \
  --b-weight 1.15 \
  --grad-checkpointing \
  --seed 42

python3 pii_secrets_guard/export_onnx_v2.py --model-dir "${MODEL_DIR}" --threads 4

python3 pii_secrets_guard/eval_suite_v2.py \
  --data-dir "${DATA_DIR}" \
  --models "tamarillo-pii-v2-base=${MODEL_DIR}@8192" \
  --limit-per-suite 500 \
  --out-json "${OUTPUT_DIR}/eval_base_v2.json"

rm -rf "${DATA_DIR}"
echo "[run_train_base_v2] COMPLETE!"
