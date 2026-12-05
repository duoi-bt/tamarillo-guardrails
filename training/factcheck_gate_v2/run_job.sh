#!/usr/bin/env bash
set -euo pipefail

VARIANT="${1:?variant tiny-en|small|base}"
CHAT_LABEL_JOB="${2:-none}"
IS_SMOKE="${3:-full}"

export HF_HOME=/tmp/hf
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
export PYTHONPATH=factcheck_gate_guard

pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q "datasets==3.6.0" "transformers==4.51.3" scikit-learn accelerate sentencepiece protobuf onnx onnxruntime onnxconverter-common

OUT_ROOT="$(dirname "$OUTPUT_DIR")"
CHAT_ARG=""
if [[ -n "$CHAT_LABEL_JOB" && "$CHAT_LABEL_JOB" != "none" ]]; then
  CHAT_ARG="--chat-label-dir ${OUT_ROOT}/${CHAT_LABEL_JOB}"
fi

DATA_DIR="/tmp/fcgate_data_${VARIANT}"
MODEL_DIR="${OUTPUT_DIR}/model"
mkdir -p "$DATA_DIR" "$MODEL_DIR"

SMOKE_FLAG=""
EPOCHS="3.0"
if [[ "$IS_SMOKE" == "smoke" ]]; then
  SMOKE_FLAG="--smoke"
  EPOCHS="2.0"
fi

case "$VARIANT" in
  tiny-en)
    BASE_MODEL="jhu-clsp/ettin-encoder-32m"
    LR="6e-5"
    BS="32"
    GA="2"
    GC=""
    ;;
  small)
    BASE_MODEL="jhu-clsp/mmBERT-small"
    LR="4e-5"
    BS="32"
    GA="2"
    GC=""
    ;;
  base)
    BASE_MODEL="jhu-clsp/mmBERT-base"
    LR="2.5e-5"
    BS="16"
    GA="4"
    GC="--grad-checkpointing"
    EPOCHS="2.5"
    ;;
  *)
    echo "Unknown variant: $VARIANT" >&2
    exit 2
    ;;
esac

echo "=== [1/4] Building Factcheck-Gate Dataset ($VARIANT, $IS_SMOKE, chat_labels=${CHAT_LABEL_JOB}) ==="
python3 factcheck_gate_guard/data_builder.py --out-dir "$DATA_DIR" $CHAT_ARG $SMOKE_FLAG
cp "$DATA_DIR/dataset_stats.json" "${OUTPUT_DIR}/dataset_stats.json"

echo "=== [2/4] Training $BASE_MODEL (variant=$VARIANT, lr=$LR, epochs=$EPOCHS, max_len=2048) ==="
python3 factcheck_gate_guard/train.py \
  --base-model "$BASE_MODEL" \
  --data-dir "$DATA_DIR" \
  --output-dir "$MODEL_DIR" \
  --max-length 2048 \
  --epochs "$EPOCHS" \
  --lr "$LR" \
  --batch-size "$BS" \
  --grad-accum "$GA" \
  $GC

echo "=== [3/4] Exporting & Parity-Verifying ONNX (FP32 / FP16 / Selective INT8 + 4-Len CPU Latency) ==="
python3 factcheck_gate_guard/export_onnx.py --model-dir "$MODEL_DIR" --threads 4 $SMOKE_FLAG

echo "=== [4/4] Running Self-Evaluation Suite ($VARIANT) ==="
python3 factcheck_gate_guard/eval_suite.py \
  --data-dir "$DATA_DIR" \
  --models "tamarillo-${VARIANT}=${MODEL_DIR}" \
  --out-json "${OUTPUT_DIR}/self_eval.json"

echo "=== FACTCHECK-GATE RUN COMPLETE FOR $VARIANT ($IS_SMOKE) ==="
