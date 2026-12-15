#!/usr/bin/env bash
set -euo pipefail

# Sprint #13 Slot #1: Upgrade #1 Bestseller `Tamarillo/ai-image-forensics-guard-tiny` (479 DL!)
# Warm-start from live `Tamarillo/ai-image-forensics-guard-tiny` (21.8M ViT-Small-384, 0.8078 4Z AUC)
# + gentle Full-FT EMA 1,024-d Feature-KD + Logit-KD from our 316M Effort-SVD SigLIP2-Large-384 Teacher (13aba7d33cc7, 0.8899 4Z AUC)!
# Uses clean multi-generator 80K corpus WITHOUT synthetic VAE distortion (--bfree-max-per-vae 0).

BASE_CACHE_JOB="9b6b292aef94"
EXTRA_CACHE_JOB="6a283560eb7a"
V2_SYNTH_JOB="81c11ee8ad11"
V1_PAIRS_JOB="14f17a5e20bf"
TEACHER_JOB="${1:-13aba7d33cc7}"

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="ai_image_forensics"

mkdir -p "${OUTPUT_DIR}" /tmp/hf
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

OUTPUT_ROOT="$(dirname "${OUTPUT_DIR}")"
TEACHER_DIR="${OUTPUT_ROOT}/${TEACHER_JOB}/effort_siglip2_large_384"

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "transformers==4.51.3" \
  "scikit-learn>=1.5.0" "scipy>=1.13.0" "pillow>=10.0.0" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "onnxconverter-common>=1.14.0" "protobuf>=4.25.0"

echo "=== [1/3] Preparing Clean 80K Multi-Generator Manifests (--bfree-max-per-vae 0) + 6 OOD Suites ==="
python3 ai_image_forensics/prepare_v2_manifests.py \
  --base-cache-tar "${OUTPUT_ROOT}/${BASE_CACHE_JOB}/img_base_cache_v2.tar" \
  --extra-cache-tar "${OUTPUT_ROOT}/${EXTRA_CACHE_JOB}/img_extra_cache_v2.tar" \
  --v1-pairs-tar "${OUTPUT_ROOT}/${V1_PAIRS_JOB}/matched_2026_pairs.tar" \
  --v2-bfree-tar "${OUTPUT_ROOT}/${V2_SYNTH_JOB}/bfree_flux_v2.tar" \
  --bfree-max-per-vae 0 \
  --out-dir /tmp/img_v3_warm_tiny

echo "=== [2/3] Warm-Start 1,024-d FKD + Logit-KD from Live tiny v2 -> 316M Effort-SVD Teacher ==="
OUT_TINY="${OUTPUT_DIR}/model_tiny_v3_warm"
python3 ai_image_forensics/train_image_effort_fkd_v3.py \
  --backbone "Tamarillo/ai-image-forensics-guard-tiny" \
  --img-size 384 \
  --train-jsonl /tmp/img_v3_warm_tiny/train.jsonl \
  --val-jsonl /tmp/img_v3_warm_tiny/val.jsonl \
  --out-dir "${OUT_TINY}" \
  --teacher-dir "${TEACHER_DIR}" \
  --sup-weight 0.20 --kd-weight 0.45 --feat-weight 0.35 \
  --epochs 3 --samples-per-epoch 48000 --batch-size 32 --grad-accum 2 --lr 1.2e-5 --seed 2026

echo "=== [3/3] Exporting ONNX & Full 6-Suite Frozen OOD Eval ==="
python3 ai_image_forensics/export_image_onnx.py \
  --model-dir "${OUT_TINY}" \
  --val-jsonl /tmp/img_v3_warm_tiny/ood/ood_openfake_core.jsonl \
  --img-size 384 \
  --out-json "${OUT_TINY}/onnx_bench.json"

python3 - "${OUT_TINY}" "${OUTPUT_DIR}/eval_tiny_v3_warm.json" <<'PYEOF'
import sys
sys.path.insert(0, "ai_image_forensics")
import eval_image_suite as E
E.SUITES_ALL5 = E.SUITES_ALL5 + ["ood_shuttle3_2026"]
out_d, out_json = sys.argv[1], sys.argv[2]
sys.argv = ["eval_image_suite.py", "--ood-dir", "/tmp/img_v3_warm_tiny/ood", "--models", f"tamarillo-tiny-v3-warm={out_d}", "--out-json", out_json]
E.main()
PYEOF

rm -rf /tmp/img_v3_warm_tiny
echo "=== AI-IMAGE TINY V3 WARM-FKD COMPLETE ==="
