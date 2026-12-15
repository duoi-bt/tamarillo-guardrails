#!/usr/bin/env bash
set -euo pipefail

# ~10-min A100 Synthesis for Open Dataset #20: Tamarillo/multilingual-response-overrefusal-2026
SYNTH_V2_JOB="${1:-eacc556f13e5}"

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="agent_response_guard"

mkdir -p "${OUTPUT_DIR}" /tmp/hf /tmp/resp_eval_only
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

OUT_ROOT="$(dirname "${OUTPUT_DIR}")"
SYNTH_V2_DIR="${OUT_ROOT}/${SYNTH_V2_JOB}"

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "transformers==4.51.3" \
  "datasets>=3.0.0,<4.0.0" "accelerate>=0.34.0"

echo "=== [1/2] Building Frozen Eval Hashes (eval_only) ==="
python3 agent_response_guard/data_builder_v2.py \
  --out-dir /tmp/resp_eval_only \
  --synth-dir "${SYNTH_V2_DIR}" \
  --mode eval_only \
  --seed 42

echo "=== [2/2] Synthesizing 2,800 Multilingual Over-Refusal & Soft-Refusal Pairs (Qwen/Qwen3-8B) ==="
python3 agent_response_guard/synth_overrefusal_v3.py \
  --eval-dir /tmp/resp_eval_only \
  --out-jsonl "${OUTPUT_DIR}/qwen3_resp_v3_overrefusal.jsonl" \
  --model-id Qwen/Qwen3-8B \
  --batch-size 32 \
  --seed 202612

rm -rf /tmp/resp_eval_only
echo "=== SYNTHESIS COMPLETE! ==="
