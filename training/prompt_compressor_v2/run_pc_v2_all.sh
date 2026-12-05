#!/usr/bin/env bash
set -euo pipefail

# End-to-end Tamarillo/prompt-compressor v2 sprint on a single A100 spot VM:
#   1. Synthesize ~2,500-3,000 math-hardened (MIT Orca-Math) + RAG + multilingual extractive compression docs
#      using Qwen/Qwen2.5-7B-Instruct (Apache-2.0, BF16 SDPA, <=26 min cap) and merge with v1 corpus (~4x scale!)
#   2. Train prompt-compressor-small v2 (141M) & distill prompt-compressor-tiny-en v2 (32M) with numeric/negation-aware
#      token loss weighting + export parity-verified FP32/FP16/Gather-INT8 ONNX + 4-length CPU latency
#   3. Run 7-system head-to-head frozen Phi-4-mini-instruct 5-suite Reader-QA eval at rate=0.50 & rate=0.65!

export HF_HOME=/tmp/hf
export HF_DATASETS_CACHE=/tmp/hf/datasets
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false
export TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="prompt_compressor"

mkdir -p "${OUTPUT_DIR}/logs" /tmp/hf /tmp/work
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/logs/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log "${OUTPUT_DIR}/logs/run.log") 2>&1

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" "transformers==4.51.3" \
  "pyarrow>=15.0" scikit-learn accelerate sentencepiece protobuf onnx onnxruntime onnxconverter-common

CORPUS_DIR="${OUTPUT_DIR}/corpus_v2"

echo "=== [1/3] Synthesizing Math-Hardened + RAG + Multilingual Corpus v2 (<=26 min) ==="
python3 prompt_compressor/synth_v2_math_rag.py \
  --teacher "Qwen/Qwen2.5-7B-Instruct" \
  --batch-size 160 \
  --max-minutes 26.0 \
  --out-dir "${CORPUS_DIR}"

echo "=== [2/3] Training & Exporting ONNX: prompt-compressor-small v2 (141M) & tiny-en v2 (32M) ==="
python3 prompt_compressor/train_pc_v2.py \
  --corpus-dir "${CORPUS_DIR}" \
  --out-dir "${OUTPUT_DIR}"

echo "=== [3/3] 7-System Frozen 5-Suite Reader-QA Eval (rate=0.50 & rate=0.65) ==="
python3 prompt_compressor/eval_pc_5suite_v2.py \
  --small-dir "${OUTPUT_DIR}/prompt-compressor-small" \
  --tiny-dir "${OUTPUT_DIR}/prompt-compressor-tiny-en" \
  --reader "microsoft/Phi-4-mini-instruct" \
  --out-json "${OUTPUT_DIR}/eval_5suite_v2.json"

rm -rf /tmp/work
ls -lh "${OUTPUT_DIR}" "${CORPUS_DIR}" "${OUTPUT_DIR}/prompt-compressor-small/onnx" "${OUTPUT_DIR}/prompt-compressor-tiny-en/onnx" || true
echo "=== PROMPT-COMPRESSOR V2 COMPLETE ==="
