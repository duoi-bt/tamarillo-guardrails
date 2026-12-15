#!/usr/bin/env bash
set -euo pipefail

# Clean 25-min Training for NEW 43rd Open Model: Tamarillo/phishing-guard-base (307.5M mmBERT-base)
# Fixes validation-diagnosed email-vs-url modality calibration skew (val_all email val_opt_thr=0.15 vs url 0.56)
# by applying 1.50x weight to email positive rows on clean fc5b3f35f7c1/train_all.jsonl (ZERO synthetic prose-prior bias!),
# followed by 3/3 100%-parity ONNX export + frozen 5-suite zero-touch OOD evaluation!
SYNTH_DATA_JOB="${1:-fc5b3f35f7c1}"
OOD_CLEAN_JOB="${2:-603412898a59}"

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_COMPILE_DISABLE=1
export TOKENIZERS_PARALLELISM=true

OUT_ROOT="$(dirname "${OUTPUT_DIR}")"
DATA_DIR="${OUT_ROOT}/${SYNTH_DATA_JOB}/phishing_data"
OOD_CLEAN_DIR="${OUT_ROOT}/${OOD_CLEAN_JOB}/ood_clean"
WORK_DATA="/tmp/phish_base_clean"
BASE_OUT="${OUTPUT_DIR}/model"
mkdir -p "${WORK_DATA}" "${BASE_OUT}" /tmp/hf

trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "transformers==4.51.3" \
  "accelerate>=1.0.0" "safetensors" "sentencepiece" "protobuf" \
  "scikit-learn" "scipy" "onnx>=1.16.0" "onnxruntime>=1.19.0"

echo "=== [1/3] Preparing Clean Modality-Balanced Training Split (1.50x email-pos weight, ZERO synthetic prose bias) ==="
DATA_DIR="${DATA_DIR}" WORK_DATA="${WORK_DATA}" python3 - << 'PY'
import json, os, shutil
from pathlib import Path

d = Path(os.environ["DATA_DIR"])
w = Path(os.environ["WORK_DATA"])
shutil.copy2(d / "val_all.jsonl", w / "val_all.jsonl")
out = []
boosted = 0
for ln in (d / "train_all.jsonl").open(encoding="utf-8"):
    if not ln.strip():
        continue
    r = json.loads(ln)
    if r.get("modality") == "email" and int(r["label"]) == 1:
        r["weight"] = round(float(r.get("weight", 1.0)) * 1.50, 4)
        boosted += 1
    out.append(r)
(w / "train_all.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n", encoding="utf-8")
print(f"[phish_base_clean] Prepared {len(out):,} train rows (boosted {boosted:,} email-pos rows by 1.50x)", flush=True)
PY

echo "=== [2/3] Training NEW Tamarillo/phishing-guard-base (307.5M mmBERT-base, max_length=1536, 3 epochs) ==="
python3 phishing_guard/train_phishing.py \
  --backbone "jhu-clsp/mmBERT-base" \
  --train-jsonl "${WORK_DATA}/train_all.jsonl" \
  --val-jsonl "${WORK_DATA}/val_all.jsonl" \
  --out-dir "${BASE_OUT}" \
  --max-length 1536 \
  --epochs 3 \
  --batch-size 16 \
  --grad-accum 2 \
  --lr 2.5e-5 \
  --attn-impl eager \
  --grad-ckpt \
  --seed 2026

echo "=== [3/3] Exporting 3/3 Parity-Verified ONNX + Frozen 5-Suite Zero-Touch OOD Eval ==="
python3 phishing_guard/export_onnx_v2.py \
  --model-dir "${BASE_OUT}" \
  --val-jsonl "${WORK_DATA}/val_all.jsonl" \
  --long-jsonl "${OOD_CLEAN_DIR}/ood_long_context_tail.jsonl" \
  --threads 4

BASE_OUT="${BASE_OUT}" OOD_CLEAN_DIR="${OOD_CLEAN_DIR}" OUTPUT_DIR="${OUTPUT_DIR}" python3 - << 'PY'
import json, os, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, "phishing_guard")
from eval_phishing_5suite import SUITES, score_model

ood_dir = Path(os.environ["OOD_CLEAN_DIR"])
suites = {}
for s in SUITES:
    rows = [json.loads(l) for l in (ood_dir / f"{s}.jsonl").open(encoding="utf-8") if l.strip()]
    suites[s] = ([str(r["text"]) for r in rows], np.array([int(r["label"]) for r in rows], dtype=np.int32), rows)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
out = {"models": {}}
out["models"]["tamarillo-phishing-base-v2"] = score_model(os.environ["BASE_OUT"], "binary", suites, dev, bs=32)
out["models"]["tamarillo-phishing-small-v1-live"] = score_model("Tamarillo/phishing-guard-small", "binary", suites, dev, bs=32)
Path(os.environ["OUTPUT_DIR"], "eval_base_v2_vs_small_v1.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("[phish_base_clean] COMPLETE!", flush=True)
PY

rm -rf "${WORK_DATA}"
