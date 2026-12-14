#!/usr/bin/env bash
set -euo pipefail

BASE_V3_JOB="${1:?Usage: run_unified_eval_v3.sh BASE_V3_JOB SMALL_V3_JOB}"
SMALL_V3_JOB="${2:?Missing SMALL_V3_JOB}"

export PYTHONHASHSEED=42
export HF_HOME=/tmp/hf
export HF_DATASETS_CACHE=/tmp/hf/datasets
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
export PYTHONPATH="zeroshot_policy_guard"

mkdir -p "${OUTPUT_DIR}" /tmp/hf
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" "transformers==4.51.3" \
  scikit-learn sentencepiece protobuf

OUTPUT_ROOT="$(dirname "$OUTPUT_DIR")"
DATA_DIR="/tmp/zs_v3_unified_eval"
mkdir -p "${DATA_DIR}"

echo "=== [1/2] Building Deterministic 7-Suite OOD Eval Set (PYTHONHASHSEED=42, incl. ContractNLI) ==="
python3 zeroshot_policy_guard/data_builder_v2.py --out-dir "${DATA_DIR}" --mode eval_only --seed 42
test -f "${DATA_DIR}/test_ood_contract_nli.jsonl" || { echo "FATAL: missing ContractNLI!"; exit 3; }

echo "=== [2/2] Running Bit-for-Bit Identical 10-Model Unified Evaluation ==="
python3 zeroshot_policy_guard/eval_suite_v2.py \
  --data-dir "${DATA_DIR}" \
  --models \
    "tamarillo-base-v3=${OUTPUT_ROOT}/${BASE_V3_JOB}/model" \
    "tamarillo-small-v3=${OUTPUT_ROOT}/${SMALL_V3_JOB}/model" \
    "tamarillo-base-v2=Tamarillo/zeroshot-policy-guard-base" \
    "tamarillo-small-v2=Tamarillo/zeroshot-policy-guard-small" \
    "tamarillo-tiny-en-v2=Tamarillo/zeroshot-policy-guard-tiny-en" \
    "bge-m3-zeroshot-v2-c=MoritzLaurer/bge-m3-zeroshot-v2.0-c" \
    "bge-m3-zeroshot-v2=MoritzLaurer/bge-m3-zeroshot-v2.0" \
    "deberta-v3-base-zeroshot=MoritzLaurer/deberta-v3-base-zeroshot-v2.0" \
    "modernbert-base-zeroshot=MoritzLaurer/ModernBERT-base-zeroshot-v2.0" \
    "mdeberta-v3-mnli-xnli=MoritzLaurer/mDeBERTa-v3-base-mnli-xnli" \
  --out-json "${OUTPUT_DIR}/unified_eval_v3.json"

rm -rf "${DATA_DIR}"
echo "=== UNIFIED 10-MODEL ZEROSHOT V3 EVAL COMPLETE! ==="
