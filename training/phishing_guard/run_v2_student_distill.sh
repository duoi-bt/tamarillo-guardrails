#!/usr/bin/env bash
set -euo pipefail

# Distill Tamarillo/phishing-guard-{small,tiny-en} v2 from NEW #1 Tamarillo/phishing-guard-base (608b9c1e088d)
# Clean modality-balanced (1.50x email-pos) + real-email long-context forwarded-thread tail augmentation
# + Cross-Tokenizer 768-d Penultimate Feature-KD + Logit-KD + 3/3 Parity-Gated ONNX + Frozen 5-Suite OOD Eval!
TIER="${1:?Usage: run_v2_student_distill.sh <small|tiny-en> [BASE_JOB] [SYNTH_DATA_JOB] [OOD_CLEAN_JOB]}"
BASE_JOB="${2:-608b9c1e088d}"
SYNTH_DATA_JOB="${3:-fc5b3f35f7c1}"
OOD_CLEAN_JOB="${4:-603412898a59}"

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_COMPILE_DISABLE=1
export TOKENIZERS_PARALLELISM=true

OUT_ROOT="$(dirname "${OUTPUT_DIR}")"
DATA_DIR="${OUT_ROOT}/${SYNTH_DATA_JOB}/phishing_data"
OOD_CLEAN_DIR="${OUT_ROOT}/${OOD_CLEAN_JOB}/ood_clean"
TEACHER_DIR="${OUT_ROOT}/${BASE_JOB}/model"
WORK_DATA="/tmp/phish_${TIER}_v2_data"
MODEL_OUT="${OUTPUT_DIR}/model"
mkdir -p "${OUTPUT_DIR}" "${WORK_DATA}" "${MODEL_OUT}" /tmp/hf

trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

test -f "${TEACHER_DIR}/model.safetensors" || { echo "MISSING teacher ${TEACHER_DIR}"; exit 2; }
test -f "${DATA_DIR}/train_all.jsonl" || { echo "MISSING ${DATA_DIR}/train_all.jsonl"; exit 2; }

if [[ "${TIER}" == "small" ]]; then
  BACKBONE="jhu-clsp/mmBERT-small"
  TR_NAME="train_all.jsonl"
  VA_NAME="val_all.jsonl"
  LIVE_ID="Tamarillo/phishing-guard-small"
  EPOCHS="4"
  BS="16"
  GA="2"
  LR="3.2e-5"
  N_LC="600"
elif [[ "${TIER}" == "tiny-en" ]]; then
  BACKBONE="Tamarillo/phishing-guard-tiny-en"
  TR_NAME="train_en.jsonl"
  VA_NAME="val_en.jsonl"
  LIVE_ID="Tamarillo/phishing-guard-tiny-en"
  EPOCHS="3"
  BS="24"
  GA="2"
  LR="2.2e-5"
  N_LC="100"
  EMAIL_POS_W="1.15"
else
  echo "Unknown TIER=${TIER}" >&2
  exit 2
fi
EMAIL_POS_W="${EMAIL_POS_W:-1.50}"

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" "transformers==4.51.3" \
  "accelerate>=1.0.0" "safetensors" "sentencepiece" "protobuf" \
  "scikit-learn" "scipy" "onnx>=1.16.0" "onnxruntime>=1.19.0" "onnxconverter-common>=1.14.0"

echo "=== [1/3] Building Clean Modality-Balanced + Real-Email Long-Context Tail Split (${TIER}) ==="
DATA_DIR="${DATA_DIR}" WORK_DATA="${WORK_DATA}" TR_NAME="${TR_NAME}" VA_NAME="${VA_NAME}" N_LC="${N_LC}" EMAIL_POS_W="${EMAIL_POS_W}" python3 - << 'PY'
import json, os, random, shutil
from pathlib import Path

rng = random.Random(202612)
d = Path(os.environ["DATA_DIR"])
w = Path(os.environ["WORK_DATA"])
shutil.copy2(d / os.environ["VA_NAME"], w / "val.jsonl")

epw = float(os.environ["EMAIL_POS_W"])
tr_rows = []
boosted = 0
for ln in (d / os.environ["TR_NAME"]).open(encoding="utf-8"):
    if not ln.strip():
        continue
    r = json.loads(ln)
    if r.get("modality") == "email" and int(r["label"]) == 1:
        r["weight"] = round(float(r.get("weight", 1.0)) * epw, 4)
        boosted += 1
    tr_rows.append(r)

benign_emails = [r["text"] for r in tr_rows if int(r["label"]) == 0 and r.get("modality") == "email" and 120 <= len(r["text"]) <= 1200]
pos_items = [r for r in tr_rows if int(r["label"]) == 1 and r.get("modality") == "email" and 40 <= len(r["text"]) <= 1200]
neg_items = [r for r in tr_rows if int(r["label"]) == 0 and r.get("modality") == "email" and 40 <= len(r["text"]) <= 1200]
n_lc = int(os.environ["N_LC"])
lc_rows = []
for _ in range(n_lc):
    target_chars = rng.choice([2200, 3800, 5600, 7200])
    pre_parts, cur = [], 0
    while cur < target_chars:
        ch = rng.choice(benign_emails)
        pre_parts.append("--- Forwarded Message ---\n" + ch)
        cur += len(ch) + 28
    preamble = "\n\n".join(pre_parts)
    lc_rows.append({"text": preamble + "\n\n--- Latest Reply ---\n" + rng.choice(pos_items)["text"], "label": 1, "modality": "email", "source": "lc_tail_pos_v2", "weight": 1.35})
    lc_rows.append({"text": preamble + "\n\n--- Latest Reply ---\n" + rng.choice(neg_items)["text"], "label": 0, "modality": "email", "source": "lc_tail_neg_v2", "weight": 1.35})

tr_all = tr_rows + lc_rows
rng.shuffle(tr_all)
(w / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in tr_all) + "\n", encoding="utf-8")
print(f"[phish_v2_distill] base_train={len(tr_rows):,} (boosted={boosted:,}) + lc_tail={len(lc_rows):,} -> total={len(tr_all):,}", flush=True)
PY

echo "=== [2/3] Distilling ${TIER} v2 from Clean Unshifted base v2 (${TEACHER_DIR}) ==="
python3 phishing_guard/train_phishing.py \
  --backbone "${BACKBONE}" \
  --teacher-dir "${TEACHER_DIR}" \
  --train-jsonl "${WORK_DATA}/train.jsonl" \
  --val-jsonl "${WORK_DATA}/val.jsonl" \
  --out-dir "${MODEL_OUT}" \
  --max-length 2048 \
  --epochs "${EPOCHS}" \
  --batch-size "${BS}" \
  --grad-accum "${GA}" \
  --lr "${LR}" \
  --sup-weight 0.40 \
  --kd-weight 0.35 \
  --feat-weight 0.25 \
  --attn-impl eager \
  --grad-ckpt \
  --seed 2026

echo "=== [3/3] Exporting 3/3 Parity-Gated ONNX + Frozen 5-Suite Zero-Touch OOD Eval ==="
python3 phishing_guard/export_onnx_v2.py \
  --model-dir "${MODEL_OUT}" \
  --val-jsonl "${WORK_DATA}/val.jsonl" \
  --long-jsonl "${OOD_CLEAN_DIR}/ood_long_context_tail.jsonl" \
  --threads 4

MODEL_OUT="${MODEL_OUT}" LIVE_ID="${LIVE_ID}" TIER="${TIER}" OOD_CLEAN_DIR="${OOD_CLEAN_DIR}" OUTPUT_DIR="${OUTPUT_DIR}" python3 - << 'PY'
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
t = os.environ["TIER"]
out = {"models": {}}
out["models"][f"tamarillo-phishing-{t}-v2"] = score_model(os.environ["MODEL_OUT"], "binary", suites, dev, bs=32)
out["models"][f"tamarillo-phishing-{t}-v1-live"] = score_model(os.environ["LIVE_ID"], "binary", suites, dev, bs=32)
Path(os.environ["OUTPUT_DIR"], f"eval_{t}_v2_vs_v1.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"[phish_v2_distill] Saved eval_{t}_v2_vs_v1.json!", flush=True)
PY

rm -rf "${WORK_DATA}"
echo "=== PHISHING-GUARD ${TIER} V2 COMPLETE! ==="
