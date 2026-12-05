#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/tmp/hf
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=factcheck_gate_guard
OUTPUT_ROOT="$(dirname "$OUTPUT_DIR")"
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT

{
  echo "=== FACTCHECK-GATE-GUARD v2 — ALL-IN-ONE A100: Build v2 + Train tiny-en/small/base + ONNX + 10-Model Eval ==="
  pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
  python3 -c "import torch; print(f'torch=={torch.__version__.split(\"+\")[0]}')" > /tmp/torch_pin.txt
  pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
    "datasets==3.6.0" "transformers==4.51.3" scikit-learn accelerate==1.4.0 sentencepiece protobuf onnx onnxruntime onnxconverter-common pyarrow peft

  DATA_DIR="/tmp/fcgate_v2_data"
  mkdir -p "$DATA_DIR" "$OUTPUT_DIR/tiny-en" "$OUTPUT_DIR/small" "$OUTPUT_DIR/base" "$OUTPUT_DIR/hf_dataset_v2"

  echo "=== [1/5] Building v2 Dataset (+3.2K MIT OrcaMath + 3.2K MIT Magicoder, ZERO OOD overlap!) ==="
  python3 factcheck_gate_guard/data_builder_v2.py \
    --out-dir "$DATA_DIR" \
    --chat-label-dir "${OUTPUT_ROOT}/39f13daac444" \
    --parquet-dir "$OUTPUT_DIR/hf_dataset_v2"
  cp "$DATA_DIR/dataset_stats_v2.json" "$OUTPUT_DIR/dataset_stats_v2.json"

  echo "=== [2/5] Training tiny-en v2 (jhu-clsp/ettin-encoder-32m, fn_weight=1.0, bs=8 ga=8) ==="
  python3 factcheck_gate_guard/train.py \
    --base-model jhu-clsp/ettin-encoder-32m \
    --data-dir "$DATA_DIR" \
    --output-dir "$OUTPUT_DIR/tiny-en" \
    --max-length 2048 --epochs 3.0 --lr 6e-5 --batch-size 8 --grad-accum 8 --fn-weight 1.0 --seed 42

  echo "=== [3/5] Training small v2 (jhu-clsp/mmBERT-small, fn_weight=1.0, bs=8 ga=8) ==="
  python3 factcheck_gate_guard/train.py \
    --base-model jhu-clsp/mmBERT-small \
    --data-dir "$DATA_DIR" \
    --output-dir "$OUTPUT_DIR/small" \
    --max-length 2048 --epochs 3.0 --lr 4e-5 --batch-size 8 --grad-accum 8 --grad-checkpointing --fn-weight 1.0 --seed 42

  echo "=== [4/5] Training base v2 (jhu-clsp/mmBERT-base, fn_weight=1.0, bs=4 ga=16) ==="
  python3 factcheck_gate_guard/train.py \
    --base-model jhu-clsp/mmBERT-base \
    --data-dir "$DATA_DIR" \
    --output-dir "$OUTPUT_DIR/base" \
    --max-length 2048 --epochs 2.5 --lr 2.5e-5 --batch-size 4 --grad-accum 16 --grad-checkpointing --fn-weight 1.0 --seed 42

  echo "=== [5/5] Exporting ONNX + Unified 10-Model Evaluation (3 v2 + 3 v1 + 4 Baselines!) ==="
  python3 factcheck_gate_guard/export_onnx.py --model-dir "$OUTPUT_DIR/tiny-en" --threads 4
  python3 factcheck_gate_guard/export_onnx.py --model-dir "$OUTPUT_DIR/small" --threads 4
  python3 factcheck_gate_guard/export_onnx.py --model-dir "$OUTPUT_DIR/base" --threads 4

  python3 factcheck_gate_guard/eval_suite.py \
    --data-dir "$DATA_DIR" \
    --models \
      "tamarillo-v2-tiny-en=$OUTPUT_DIR/tiny-en" \
      "tamarillo-v2-small=$OUTPUT_DIR/small" \
      "tamarillo-v2-base=$OUTPUT_DIR/base" \
      "tamarillo-v1-tiny-en=Tamarillo/factcheck-gate-guard-tiny-en" \
      "tamarillo-v1-small=Tamarillo/factcheck-gate-guard-small" \
      "tamarillo-v1-base=Tamarillo/factcheck-gate-guard-base" \
      "vllmsr-mmbert32k=vllm-sr/mmbert32k-factcheck-classifier-merged" \
      "vllmsr-halugate-sentinel=vllm-sr/halugate-sentinel" \
      "moritz-deberta-zeroshot=MoritzLaurer/deberta-v3-base-zeroshot-v2.0" \
    --out-json "$OUTPUT_DIR/unified_eval_v2.json"

  echo "=== FACTCHECK-GATE-GUARD v2 ALL-IN-ONE COMPLETE ==="
} 2>&1 | tee /tmp/run.log
