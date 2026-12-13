#!/usr/bin/env bash
set -euo pipefail

# Job A: Distill `base` v3 (93.2M Effort-SVD SigLIP2-B-384) & `small` v3 (92.9M Effort-SVD SigLIP2-B-224)
# via 1,024-d Feature-KD + Logit-KD from our 316M Effort-SVD SigLIP2-Large-384 teacher (13aba7d33cc7)!
# Exports parity-verified ONNX + runs full 6-suite frozen OOD eval for BOTH tiers!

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

echo "=== [1/3] Preparing 80K Multi-Generator Manifests + 6 Frozen OOD Suites ==="
python3 ai_image_forensics/prepare_v2_manifests.py \
  --base-cache-tar "${OUTPUT_ROOT}/${BASE_CACHE_JOB}/img_base_cache_v2.tar" \
  --extra-cache-tar "${OUTPUT_ROOT}/${EXTRA_CACHE_JOB}/img_extra_cache_v2.tar" \
  --v1-pairs-tar "${OUTPUT_ROOT}/${V1_PAIRS_JOB}/matched_2026_pairs.tar" \
  --v2-bfree-tar "${OUTPUT_ROOT}/${V2_SYNTH_JOB}/bfree_flux_v2.tar" \
  --bfree-max-per-vae 250 \
  --out-dir /tmp/img_v3_work

eval_one() {
  local NAME="$1"; local OUT_D="$2"; local OUT_JSON="$3"
  python3 - "$NAME" "$OUT_D" "$OUT_JSON" <<'PYEOF'
import sys
sys.path.insert(0, "ai_image_forensics")
import eval_image_suite as E
E.SUITES_ALL5 = E.SUITES_ALL5 + ["ood_shuttle3_2026"]
name, out_d, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
sys.argv = ["eval_image_suite.py", "--ood-dir", "/tmp/img_v3_work/ood", "--models", f"{name}={out_d}", "--out-json", out_json]
E.main()
PYEOF
}

echo "=== [2/3] Distilling base v3 (93.2M Effort-SVD SigLIP2-B-384 + 1024-d FKD) ==="
OUT_BASE="${OUTPUT_DIR}/model_base_v3"
python3 ai_image_forensics/train_image_effort_fkd_v3.py \
  --backbone "google/siglip2-base-patch16-384" \
  --img-size 384 \
  --train-jsonl /tmp/img_v3_work/train.jsonl \
  --val-jsonl /tmp/img_v3_work/val.jsonl \
  --out-dir "${OUT_BASE}" \
  --teacher-dir "${TEACHER_DIR}" \
  --use-effort --keep-ratio 0.80 --orth-weight 0.15 \
  --epochs 3 --samples-per-epoch 48000 --batch-size 32 --grad-accum 2 --lr 2.0e-4 --seed 2026
python3 ai_image_forensics/export_image_onnx.py \
  --model-dir "${OUT_BASE}" \
  --val-jsonl /tmp/img_v3_work/ood/ood_openfake_core.jsonl \
  --img-size 384 \
  --out-json "${OUT_BASE}/onnx_bench.json"
eval_one "tamarillo-base-v3" "${OUT_BASE}" "${OUTPUT_DIR}/eval_base_v3.json"
cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" || true

echo "=== [3/3] Distilling small v3 (92.9M Effort-SVD SigLIP2-B-224 + 1024-d FKD) ==="
OUT_SMALL="${OUTPUT_DIR}/model_small_v3"
python3 ai_image_forensics/train_image_effort_fkd_v3.py \
  --backbone "google/siglip2-base-patch16-224" \
  --img-size 224 \
  --train-jsonl /tmp/img_v3_work/train.jsonl \
  --val-jsonl /tmp/img_v3_work/val.jsonl \
  --out-dir "${OUT_SMALL}" \
  --teacher-dir "${TEACHER_DIR}" \
  --use-effort --keep-ratio 0.80 --orth-weight 0.15 \
  --epochs 3 --samples-per-epoch 48000 --batch-size 32 --grad-accum 2 --lr 2.0e-4 --seed 2026
python3 ai_image_forensics/export_image_onnx.py \
  --model-dir "${OUT_SMALL}" \
  --val-jsonl /tmp/img_v3_work/ood/ood_openfake_core.jsonl \
  --img-size 224 \
  --out-json "${OUT_SMALL}/onnx_bench.json"
eval_one "tamarillo-small-v3" "${OUT_SMALL}" "${OUTPUT_DIR}/eval_small_v3.json"

rm -rf /tmp/img_v3_work
echo "=== AI-IMAGE V3 BASE & SMALL COMPLETE ==="
