#!/usr/bin/env bash
set -euo pipefail

# Fast ~6-min ONNX Export + 64-sample parity + 4-thread CPU bench for
# `Tamarillo/ai-image-forensics-guard-base` v3 (316.3M Effort-SVD SigLIP2-Large-384)!

BASE_CACHE_JOB="9b6b292aef94"
V2_SYNTH_JOB="81c11ee8ad11"
V1_PAIRS_JOB="14f17a5e20bf"
TEACHER_JOB="13aba7d33cc7"
CAL_JOB="d28321c96c55"

export HF_HOME=/tmp/hf
export HF_HUB_DISABLE_XET=1
export PYTHONPATH="ai_image_forensics"

mkdir -p "${OUTPUT_DIR}" /tmp/hf
exec > >(tee -a "${OUTPUT_DIR}/run.log") 2>&1

OUTPUT_ROOT="$(dirname "${OUTPUT_DIR}")"
python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "transformers==4.51.3" \
  "scikit-learn>=1.5.0" "scipy>=1.13.0" "pillow>=10.0.0" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "onnxconverter-common>=1.14.0" "protobuf>=4.25.0"

python3 ai_image_forensics/prepare_v2_manifests.py \
  --base-cache-tar "${OUTPUT_ROOT}/${BASE_CACHE_JOB}/img_base_cache_v2.tar" \
  --v1-pairs-tar "${OUTPUT_ROOT}/${V1_PAIRS_JOB}/matched_2026_pairs.tar" \
  --v2-bfree-tar "${OUTPUT_ROOT}/${V2_SYNTH_JOB}/bfree_flux_v2.tar" \
  --bfree-max-per-vae 0 \
  --out-dir /tmp/img_ox_work

OUT_BASE="${OUTPUT_DIR}/model_base_v3"
cp -r "${OUTPUT_ROOT}/${TEACHER_JOB}/effort_siglip2_large_384" "${OUT_BASE}"
cp -f "${OUTPUT_ROOT}/${CAL_JOB}/large_calibration.json" "${OUT_BASE}/calibration.json"

python3 ai_image_forensics/export_image_onnx.py \
  --model-dir "${OUT_BASE}" \
  --val-jsonl /tmp/img_ox_work/ood/ood_openfake_core.jsonl \
  --img-size 384 \
  --out-json "${OUT_BASE}/onnx_bench.json"

rm -rf /tmp/img_ox_work
ls -lh "${OUT_BASE}" "${OUT_BASE}/onnx"
cat "${OUT_BASE}/onnx_bench.json"
echo "=== BASE V3 ONNX EXPORT COMPLETE ==="
