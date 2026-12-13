#!/usr/bin/env bash
set -euo pipefail

# ICML-2025 *Effort* SVD Orthogonal Subspace Shootout for `Tamarillo/ai-image-forensics-guard` v3!
# Uses our 80K cached multi-generator corpus (ZERO download time!) to train & evaluate:
#   1. effort_siglip2_base_384  (93.2M SigLIP2-B-384, direct drop-in vs live base v2!)
#   2. effort_siglip2_large_384 (304M SigLIP2-L-384, Apache-2.0 Effort-SVD teacher!)
# Head-to-head on ALL 6 frozen OOD suites (OpenFake Core, Reddit, Synthbuster, Social-Recomp, CommFor, Shuttle-3)!

BASE_CACHE_JOB="9b6b292aef94"
EXTRA_CACHE_JOB="6a283560eb7a"
V2_SYNTH_JOB="81c11ee8ad11"
V1_PAIRS_JOB="14f17a5e20bf"

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="ai_image_forensics"

mkdir -p "${OUTPUT_DIR}" /tmp/hf
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

OUTPUT_ROOT="$(dirname "${OUTPUT_DIR}")"
python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "transformers==4.51.3" \
  "scikit-learn>=1.5.0" "scipy>=1.13.0" "pillow>=10.0.0" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "onnxconverter-common>=1.14.0" "protobuf>=4.25.0"

echo "=== [1/4] Preparing 80K Multi-Generator Manifests + 6 Frozen OOD Suites ==="
python3 ai_image_forensics/prepare_v2_manifests.py \
  --base-cache-tar "${OUTPUT_ROOT}/${BASE_CACHE_JOB}/img_base_cache_v2.tar" \
  --extra-cache-tar "${OUTPUT_ROOT}/${EXTRA_CACHE_JOB}/img_extra_cache_v2.tar" \
  --v1-pairs-tar "${OUTPUT_ROOT}/${V1_PAIRS_JOB}/matched_2026_pairs.tar" \
  --v2-bfree-tar "${OUTPUT_ROOT}/${V2_SYNTH_JOB}/bfree_flux_v2.tar" \
  --bfree-max-per-vae 250 \
  --out-dir /tmp/img_v3_work

eval_one() {
  local NAME="$1"
  local OUT_D="$2"
  local OUT_JSON="$3"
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

echo "=== [2/4] Candidate 1: Effort-SVD SigLIP2-Base-384 (93.2M, keep_ratio=0.80) ==="
OUT1="${OUTPUT_DIR}/effort_siglip2_base_384"
python3 ai_image_forensics/train_image_effort_v3.py \
  --backbone "google/siglip2-base-patch16-384" \
  --img-size 384 \
  --train-jsonl /tmp/img_v3_work/train.jsonl \
  --val-jsonl /tmp/img_v3_work/val.jsonl \
  --out-dir "${OUT1}" \
  --keep-ratio 0.80 \
  --orth-weight 0.15 \
  --epochs 3 \
  --samples-per-epoch 56000 \
  --batch-size 32 \
  --grad-accum 2 \
  --lr 2.0e-4 \
  --seed 2026
eval_one "effort-siglip2-base-384" "${OUT1}" "${OUTPUT_DIR}/eval_effort_base.json"
cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" || true

echo "=== [3/4] Candidate 2: Effort-SVD SigLIP2-Large-384 (304M Apache-2.0, keep_ratio=0.85) ==="
OUT2="${OUTPUT_DIR}/effort_siglip2_large_384"
python3 ai_image_forensics/train_image_effort_v3.py \
  --backbone "google/siglip2-large-patch16-384" \
  --img-size 384 \
  --train-jsonl /tmp/img_v3_work/train.jsonl \
  --val-jsonl /tmp/img_v3_work/val.jsonl \
  --out-dir "${OUT2}" \
  --keep-ratio 0.85 \
  --orth-weight 0.15 \
  --epochs 3 \
  --samples-per-epoch 56000 \
  --batch-size 16 \
  --grad-accum 4 \
  --lr 1.5e-4 \
  --seed 2026
eval_one "effort-siglip2-large-384" "${OUT2}" "${OUTPUT_DIR}/eval_effort_large.json"
cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" || true

echo "=== [4/4] Merging Effort-SVD Shootout Summary ==="
python3 - <<'PYEOF'
import json, os
from pathlib import Path
out_d = Path(os.environ["OUTPUT_DIR"])
merged = {"models": {}}
for fn in ["eval_effort_base.json", "eval_effort_large.json"]:
    p = out_d / fn
    if p.exists():
        merged["models"].update(json.loads(p.read_text())["models"])
(out_d / "effort_v3_shootout_eval.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
for m, info in merged["models"].items():
    s = info["suites"]
    print(
        f"  {m:26s} ({info['params_m']:6.2f}M) | Z4_EER={info['z4_mean_eer']*100:.2f}% Z4_AUC={info['z4_mean_auc']:.4f} "
        f"| OF={s['ood_openfake_core']['eer']*100:.2f}% Red={s['ood_openfake_reddit']['eer']*100:.2f}% "
        f"SB={s['ood_synthbuster']['eer']*100:.2f}% Soc={s['ood_social_recompressed']['eer']*100:.2f}% "
        f"CF={s['eval_commfor_comp']['eer']*100:.2f}% Sh3={s['ood_shuttle3_2026']['eer']*100:.2f}%"
    )
PYEOF

rm -rf /tmp/img_v3_work
echo "=== AI-IMAGE-FORENSICS EFFORT-SVD V3 SHOOTOUT COMPLETE ==="
