#!/usr/bin/env bash
set -euo pipefail

VARIANT="${1:?variant small|tiny-en}"

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false
export TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="groundedness_guard:groundedness_guard_probe:groundedness_v2_probe"

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
cat /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" "transformers==4.51.3" \
  "pyarrow>=15.0" scikit-learn accelerate sentencepiece protobuf onnx onnxruntime

DATA_DIR="/tmp/grounded_tok_v2_cortex_${VARIANT}"
MODEL_DIR="${OUTPUT_DIR}/model"
TEACHER_DIR="groundedness_guard/_v2_base_ckpt"
mkdir -p "$DATA_DIR" "$MODEL_DIR"

case "$VARIANT" in
  small)
    BASE_MODEL="jhu-clsp/mmBERT-small"
    MODE="multilingual"
    S1_LR="4.5e-5"
    S2_LR="3.0e-5"
    S2_EP="2.0"
    BS="16"
    GA="4"
    GC="--grad-checkpointing"
    ;;
  tiny-en)
    BASE_MODEL="jhu-clsp/ettin-encoder-32m"
    MODE="en"
    S1_LR="1.0e-4"
    S2_LR="7.5e-5"
    S2_EP="3.0"
    BS="16"
    GA="4"
    GC="--grad-checkpointing"
    ;;
  *)
    echo "Unknown variant: $VARIANT" >&2
    exit 2
    ;;
esac

echo "=== [1/6] Building v2 Dataset ($VARIANT, mode=$MODE, +MIT RAGTruth Train) ==="
python3 groundedness_guard/data_builder_tok.py --out-dir "$DATA_DIR" --mode "$MODE" --include-ragtruth-train
cp "$DATA_DIR/dataset_stats.json" "${OUTPUT_DIR}/dataset_stats.json"

echo "=== [2/6] Generating Surgical CORTEX Context-Ablation Same-Hypothesis Pairs ==="
python3 groundedness_v2_probe/build_cortex_ablations.py --data-dir "$DATA_DIR" --target-pairs 8000 --seed 42

echo "=== [3/6] Training $VARIANT v2 via CORTEX-LS-SpanKD ($BASE_MODEL <- $TEACHER_DIR) ==="
python3 groundedness_v2_probe/train_distill_v2_probe.py \
  --student-model "$BASE_MODEL" \
  --teacher-dir "$TEACHER_DIR" \
  --data-dir "$DATA_DIR" \
  --s2-file "stage2_grounded_cortex.jsonl" \
  --output-dir "$MODEL_DIR" \
  --max-length 3584 \
  --s1-lr "$S1_LR" \
  --s2-lr "$S2_LR" \
  --s2-epochs "$S2_EP" \
  --batch-size "$BS" \
  --grad-accum "$GA" \
  $GC \
  --seed 42

echo "=== [4/6] Exporting ONNX (FP32 / FP16 / Gather-INT8) + Full-INT8 (Gather+MatMul) Probe ==="
python3 groundedness_guard/export_onnx_tok.py --model-dir "$MODEL_DIR" --threads 4
python3 groundedness_v2_probe/check_full_int8_onnx.py \
  --model-dir "$MODEL_DIR" \
  --out-json "${OUTPUT_DIR}/full_int8_probe.json" \
  --threads 4 \
  --keep-if-pass

echo "=== [5/6] Running Full 7-Suite Head-to-Head Eval (v2 vs v1) ==="
python3 groundedness_guard/eval_suite.py \
  --data-dir "$DATA_DIR" \
  --models \
    "tamarillo-${VARIANT}-v2=${MODEL_DIR}" \
    "tamarillo-${VARIANT}-v1=Tamarillo/groundedness-guard-${VARIANT}" \
  --out-json "${OUTPUT_DIR}/v2_${VARIANT}_eval.json"

echo "=== [6/6] Running PsiloQA Char-Span F1 Eval ==="
if [[ "$VARIANT" == "small" ]]; then
  python3 groundedness_guard/eval_span_f1.py \
    --models \
      "tamarillo-small-v2=${MODEL_DIR}" \
      "tamarillo-small-v1=Tamarillo/groundedness-guard-small" \
      "tamarillo-base-v2=${TEACHER_DIR}" \
      "tamarillo-base-v1=Tamarillo/groundedness-guard-base" \
      "lettucedect-v2-base=KRLabsOrg/lettucedect-v2-mmbert-base" \
    --out-json "${OUTPUT_DIR}/v2_${VARIANT}_span_f1.json"
else
  python3 groundedness_guard/eval_span_f1.py \
    --models \
      "tamarillo-tiny-en-v2=${MODEL_DIR}" \
      "tamarillo-tiny-en-v1=Tamarillo/groundedness-guard-tiny-en" \
    --out-json "${OUTPUT_DIR}/v2_${VARIANT}_span_f1.json"
fi

echo "=== GROUNDEDNESS-GUARD V2 CORTEX-LS-SPANKD COMPLETE FOR $VARIANT ==="
ls -lh "$OUTPUT_DIR" "$MODEL_DIR" "$MODEL_DIR/onnx"
