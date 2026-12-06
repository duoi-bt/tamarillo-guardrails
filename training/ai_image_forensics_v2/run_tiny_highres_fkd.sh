#!/usr/bin/env bash
set -euo pipefail

# High-Res 22M Full-Depth 12-Layer Feature-KD Shootout for `Tamarillo/ai-image-forensics-guard-tiny`:
#   1. dinov2_small_fkd_336 (22.1M, 12L DINOv2-Small @ 336px native high-res + 768-d Feature-KD from SigLIP2-384)
#   2. vit_small_fkd_384    (22.0M, 12L ViT-Small-Patch16 @ 384px bicubic-interp + 768-d Feature-KD from SigLIP2-384)
# Both are 100% Apache-2.0, ~44 MB FP16, and 100% native in `@huggingface/transformers@3.5.1` (`dinov2` / `vit`)!

BASE_CACHE_JOB="9b6b292aef94"
V2_SYNTH_JOB="81c11ee8ad11"
V1_PAIRS_JOB="14f17a5e20bf"
TEACHER_BASE="Tamarillo/ai-image-forensics-guard-base"

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "${OUTPUT_DIR}" /tmp/hf
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

OUTPUT_ROOT="$(dirname "${OUTPUT_DIR}")"
python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "transformers==4.51.3" \
  "scikit-learn>=1.5.0" "scipy>=1.13.0" "pillow>=10.0.0" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "protobuf>=4.25.0" "onnxconverter-common"

echo "=== [1/3] Preparing Frozen v2 Manifests from Cached Tarballs ==="
python3 ai_image_forensics/prepare_v2_manifests.py \
  --base-cache-tar "${OUTPUT_ROOT}/${BASE_CACHE_JOB}/img_base_cache_v2.tar" \
  --v1-pairs-tar "${OUTPUT_ROOT}/${V1_PAIRS_JOB}/matched_2026_pairs.tar" \
  --v2-bfree-tar "${OUTPUT_ROOT}/${V2_SYNTH_JOB}/bfree_flux_v2.tar" \
  --bfree-max-per-vae 0 \
  --out-dir /tmp/img_v2_work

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
sys.argv = ["eval_image_suite.py", "--ood-dir", "/tmp/img_v2_work/ood", "--models", f"{name}={out_d}", "--out-json", out_json]
E.main()
PYEOF
}

echo "=== [2/3] Candidate 1: dinov2_small_fkd_336 (22.1M, 12L DINOv2-Small @ 336px + 768-d Feature-KD) ==="
OUT1="${OUTPUT_DIR}/dinov2_small_fkd_336"
PYTHONPATH=ai_image_forensics python3 ai_image_forensics/train_image_fkd.py \
  --backbone "facebook/dinov2-small" \
  --img-size 336 \
  --train-jsonl /tmp/img_v2_work/train.jsonl \
  --val-jsonl /tmp/img_v2_work/val.jsonl \
  --out-dir "${OUT1}" \
  --teacher-dir "${TEACHER_BASE}" \
  --epochs 4 --batch-size 64 --lr 3.0e-5 --num-workers 8 --seed 2026
python3 ai_image_forensics/export_image_onnx.py \
  --model-dir "${OUT1}" \
  --val-jsonl /tmp/img_v2_work/ood/ood_openfake_core.jsonl \
  --img-size 336 \
  --out-json "${OUT1}/onnx_bench.json"
eval_one "dinov2-small-fkd-336" "${OUT1}" "${OUTPUT_DIR}/eval_dinov2_small_fkd_336.json"
cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" || true

echo "=== [3/3] Candidate 2: vit_small_fkd_384 (22.0M, 12L ViT-Small-Patch16 @ 384px + 768-d Feature-KD) ==="
OUT2="${OUTPUT_DIR}/vit_small_fkd_384"
PYTHONPATH=ai_image_forensics python3 ai_image_forensics/train_image_fkd.py \
  --backbone "WinKawaks/vit-small-patch16-224" \
  --img-size 384 \
  --train-jsonl /tmp/img_v2_work/train.jsonl \
  --val-jsonl /tmp/img_v2_work/val.jsonl \
  --out-dir "${OUT2}" \
  --teacher-dir "${TEACHER_BASE}" \
  --epochs 4 --batch-size 64 --lr 3.5e-5 --num-workers 8 --seed 2026
python3 ai_image_forensics/export_image_onnx.py \
  --model-dir "${OUT2}" \
  --val-jsonl /tmp/img_v2_work/ood/ood_openfake_core.jsonl \
  --img-size 384 \
  --out-json "${OUT2}/onnx_bench.json"
eval_one "vit-small-fkd-384" "${OUT2}" "${OUTPUT_DIR}/eval_vit_small_fkd_384.json"
cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" || true

python3 - <<'PYEOF'
import json, os
from pathlib import Path
out_d = Path(os.environ["OUTPUT_DIR"])
merged = {"suites_4z": ["ood_openfake_core", "ood_openfake_reddit", "ood_synthbuster", "ood_social_recompressed"],
          "suites_all5": ["ood_openfake_core", "ood_openfake_reddit", "ood_synthbuster", "ood_social_recompressed", "eval_commfor_comp", "ood_shuttle3_2026"],
          "models": {}}
for fn in ["eval_dinov2_small_fkd_336.json", "eval_vit_small_fkd_384.json"]:
    p = out_d / fn
    if p.exists():
        merged["models"].update(json.loads(p.read_text())["models"])
(out_d / "tiny_highres_fkd_eval.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
print("=== HIGH-RES 22M FEATURE-KD SUMMARY (All 6 Suites ROC-AUC) ===")
for m, info in merged["models"].items():
    s = info["suites"]
    print(
        f"  {m:24s} ({info['params_m']:5.2f}M) | Z4={info['z4_mean_auc']:.4f} (EER {info['z4_mean_eer']*100:.2f}%) "
        f"ALL6={info['all5_mean_auc']:.4f} | OF={s['ood_openfake_core']['roc_auc']:.4f} "
        f"Red={s['ood_openfake_reddit']['roc_auc']:.4f} SB={s['ood_synthbuster']['roc_auc']:.4f} "
        f"Soc={s['ood_social_recompressed']['roc_auc']:.4f} CF={s['eval_commfor_comp']['roc_auc']:.4f} Sh3={s['ood_shuttle3_2026']['roc_auc']:.4f}"
    )
PYEOF

rm -rf /tmp/img_v2_work
ls -lh "${OUTPUT_DIR}" "${OUTPUT_DIR}"/*/onnx || true
echo "=== HIGH-RES 22M FKD SHOOTOUT COMPLETE ==="
