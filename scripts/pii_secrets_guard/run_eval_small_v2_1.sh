#!/usr/bin/env bash
set -euo pipefail

# Canonical seed=42 10-Suite Head-to-Head Eval for Tamarillo/pii-secrets-guard-small v2.1 (27e1bb6098b1)
# vs live Tamarillo/pii-secrets-guard-small v2.0 (exact same seed=42 splits as unified_eval_v2.json & base v2.1!)

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
mkdir -p "${OUTPUT_DIR}" /tmp/hf
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

OUTPUT_ROOT="$(dirname "$OUTPUT_DIR")"
SYNTH_V2_DIR="${OUTPUT_ROOT}/8c89ce1e84a1"
MODEL_DIR="${OUTPUT_ROOT}/27e1bb6098b1/model_small_v2_1_warm"
test -f "${MODEL_DIR}/model.safetensors" || { echo "MISSING MODEL_DIR"; exit 2; }
test -f "${SYNTH_V2_DIR}/phi4_agent_pii_ood_test.jsonl" || { echo "MISSING PHI4 OOD"; exit 2; }

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" \
  "transformers==4.51.3" "accelerate>=0.34.0" "seqeval>=1.2.2"

DATA_DIR="/tmp/pii_eval_seed42"
mkdir -p "${DATA_DIR}"

echo "=== [1/2] Building Canonical seed=42 Evaluation Suites ==="
python3 pii_secrets_guard/data_builder_v2.py \
  --out-dir "${DATA_DIR}" \
  --synth-v2-dir "${SYNTH_V2_DIR}" \
  --mode multilingual \
  --max-nemotron-en 5000 \
  --max-nemotron-ja 1000 \
  --max-gretel-en 4000 \
  --max-gretel-multi 4000 \
  --max-wismut 6000 \
  --n-synth-secrets 2000 \
  --n-hard-negatives 2000 \
  --n-long-concat 1000 \
  --seed 42

echo "=== [2/2] Canonical seed=42 Head-to-Head 10-Suite Eval (small v2.1 vs live small v2.0) ==="
python3 pii_secrets_guard/eval_suite_v2.py \
  --data-dir "${DATA_DIR}" \
  --models "tamarillo-pii-v2.1-small=${MODEL_DIR}@8192" "tamarillo-pii-v2-small-live=Tamarillo/pii-secrets-guard-small@8192" \
  --limit-per-suite 500 \
  --out-json "${OUTPUT_DIR}/eval_small_v2_1_warm_vs_v2.json"

rm -rf "${DATA_DIR}"
echo "=== PII SECRETS SMALL V2.1 CANONICAL EVAL COMPLETE ==="
