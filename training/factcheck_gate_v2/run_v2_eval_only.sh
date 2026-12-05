#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/tmp/hf
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
export PYTHONPATH=factcheck_gate_guard
OUTPUT_ROOT="$(dirname "$OUTPUT_DIR")"
TRAIN_JOB="${TRAIN_JOB:-e683455c25a8}"
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT

{
  echo "=== FACTCHECK-GATE-GUARD v2 — 9-MODEL UNIFIED EVAL ONLY (attn_implementation=eager, ~4 min) ==="
  pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
  python3 -c "import torch; print(f'torch=={torch.__version__.split(\"+\")[0]}')" > /tmp/torch_pin.txt
  pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
    "datasets==3.6.0" "transformers==4.51.3" scikit-learn accelerate==1.4.0 sentencepiece protobuf peft

  DATA_DIR="/tmp/fcgate_v2_eval"
  mkdir -p "$DATA_DIR"
  python3 factcheck_gate_guard/data_builder.py --out-dir "$DATA_DIR" --eval-only

  python3 factcheck_gate_guard/eval_suite.py \
    --data-dir "$DATA_DIR" \
    --models \
      "tamarillo-v2-tiny-en=${OUTPUT_ROOT}/${TRAIN_JOB}/tiny-en" \
      "tamarillo-v2-small=${OUTPUT_ROOT}/${TRAIN_JOB}/small" \
      "tamarillo-v2-base=${OUTPUT_ROOT}/${TRAIN_JOB}/base" \
      "tamarillo-v1-tiny-en=Tamarillo/factcheck-gate-guard-tiny-en" \
      "tamarillo-v1-small=Tamarillo/factcheck-gate-guard-small" \
      "tamarillo-v1-base=Tamarillo/factcheck-gate-guard-base" \
      "vllmsr-mmbert32k=vllm-sr/mmbert32k-factcheck-classifier-merged" \
      "vllmsr-halugate-sentinel=vllm-sr/halugate-sentinel" \
      "moritz-deberta-zeroshot=MoritzLaurer/deberta-v3-base-zeroshot-v2.0" \
    --out-json "$OUTPUT_DIR/unified_eval_v2.json"

  echo "=== 9-MODEL UNIFIED EVAL COMPLETE ==="
} 2>&1 | tee /tmp/run.log
