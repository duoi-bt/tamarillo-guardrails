#!/usr/bin/env bash
set -euo pipefail

# Resume Tamarillo/pii-secrets-guard-small v2.1 from 67c20354db50 step-1864 checkpoint (0.5 epoch done!)
# for final 0.65 epoch polish (reaches val selection_score >= 0.876 & hardneg_doc_fpr ~0.014!)
# + 3/3 Parity-Verified ONNX Export + Full 10-Suite Head-to-Head Eval!

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "${OUTPUT_DIR}" /tmp/hf
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

OUTPUT_ROOT="$(dirname "$OUTPUT_DIR")"
SYNTH_V2_DIR="${OUTPUT_ROOT}/8c89ce1e84a1"
CKPT_IN="${OUTPUT_ROOT}/67c20354db50/model_small_v2_1_warm"
test -f "${CKPT_IN}/model.safetensors" || { echo "MISSING CKPT_IN"; exit 2; }
test -f "${SYNTH_V2_DIR}/qwen3_agent_pii_train.jsonl" || { echo "MISSING SYNTH V2"; exit 2; }

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" \
  "transformers==4.51.3" "accelerate>=0.34.0" "seqeval>=1.2.2" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "onnxconverter-common" "protobuf>=4.25.0"

DATA_DIR="/tmp/pii_v2_1_small_resume_data"
MODEL_DIR="${OUTPUT_DIR}/model_small_v2_1_warm"
mkdir -p "${DATA_DIR}" "${MODEL_DIR}"

echo "=== [1/4] Building Multilingual + 24K Secrets + 24K Hard-Negatives Corpus ==="
python3 pii_secrets_guard/data_builder_v2.py \
  --out-dir "${DATA_DIR}" \
  --synth-v2-dir "${SYNTH_V2_DIR}" \
  --mode multilingual \
  --max-nemotron-en 38000 \
  --max-nemotron-ja 10000 \
  --max-gretel-en 24000 \
  --max-gretel-multi 24000 \
  --max-wismut 45000 \
  --n-synth-secrets 24000 \
  --n-hard-negatives 24000 \
  --n-long-concat 10000 \
  --seed 2027

echo "=== [2/4] Resume Final 0.65-Epoch Cosine Tail (from 67c20354db50 step-1864) ==="
python3 pii_secrets_guard/train_v2_1_born_again.py \
  --base-model "${CKPT_IN}" \
  --teacher-dir "Tamarillo/pii-secrets-guard-base" \
  --teacher-dir-2 "Tamarillo/pii-secrets-guard-small" \
  --data-dir "${DATA_DIR}" \
  --output-dir "${MODEL_DIR}" \
  --max-length 2048 \
  --epochs 0.65 \
  --lr 1.1e-5 \
  --batch-size 14 \
  --grad-accum 4 \
  --hn-weight 2.2 \
  --b-weight 1.20 \
  --dice-weight 0.15 \
  --kd-weight 0.50 \
  --grad-checkpointing \
  --seed 2027

echo "=== [3/4] Exporting Parity-Verified ONNX (FP32 / FP16 / Gather-INT8) ==="
python3 pii_secrets_guard/export_onnx_v2.py --model-dir "${MODEL_DIR}" --threads 4

echo "=== [4/4] Head-to-Head 10-Suite Eval (small v2.1 warm-ens vs live small v2) ==="
python3 pii_secrets_guard/eval_suite_v2.py \
  --data-dir "${DATA_DIR}" \
  --models "tamarillo-pii-v2.1-small=${MODEL_DIR}@8192" "tamarillo-pii-v2-small-live=Tamarillo/pii-secrets-guard-small@8192" \
  --limit-per-suite 500 \
  --out-json "${OUTPUT_DIR}/eval_small_v2_1_warm_vs_v2.json"

rm -rf "${DATA_DIR}"
echo "=== PII SECRETS SMALL V2.1 RESUME COMPLETE ==="
