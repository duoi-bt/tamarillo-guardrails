#!/usr/bin/env bash
set -euo pipefail

TINY_JOB="${1:?tiny-en job id}"
SMALL_JOB="${2:?small job id}"
BASE_JOB="${3:?base job id}"

export HF_HOME=/tmp/hf
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
export PYTHONPATH=factcheck_gate_guard

pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q "datasets==3.6.0" "transformers==4.51.3" peft scikit-learn accelerate sentencepiece protobuf

OUT_ROOT="$(dirname "$OUTPUT_DIR")"
DATA_DIR="/tmp/fcgate_eval_only"
mkdir -p "$DATA_DIR"

echo "=== [1/2] Building deterministic dataset-disjoint eval-only suites ==="
python3 factcheck_gate_guard/data_builder.py --out-dir "$DATA_DIR" --eval-only
cp "$DATA_DIR/eval_dataset_stats.json" "${OUTPUT_DIR}/eval_dataset_stats.json"

echo "=== [2/2] Running unified 7-model A100 evaluation ==="
python3 factcheck_gate_guard/eval_suite.py \
  --data-dir "$DATA_DIR" \
  --models \
    "tamarillo-tiny-en=${OUT_ROOT}/${TINY_JOB}/model" \
    "tamarillo-small=${OUT_ROOT}/${SMALL_JOB}/model" \
    "tamarillo-base=${OUT_ROOT}/${BASE_JOB}/model" \
    "vllmsr-mmbert32k=vllm-sr/mmbert32k-factcheck-classifier-merged" \
    "vllmsr-halugate-sentinel=vllm-sr/halugate-sentinel" \
    "moritz-deberta-zeroshot=MoritzLaurer/deberta-v3-base-zeroshot-v2.0" \
    "tamarillo-zeroshot-small=Tamarillo/zeroshot-policy-guard-small" \
  --out-json "${OUTPUT_DIR}/unified_eval.json"

echo "=== UNIFIED 7-MODEL FACTCHECK-GATE EVALUATION COMPLETE ==="
