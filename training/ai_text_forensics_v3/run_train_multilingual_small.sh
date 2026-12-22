#!/usr/bin/env bash
set -euo pipefail

# Step 2: Train NEW Multilingual Sibling Tamarillo/ai-text-forensics-guard-small (140.6M mmBERT-small, 10 langs, 8K RoPE)
# Combines clean English ai-text-forensics corpus + NEW 10-language 2026 Multilingual AI-Text Forensics Corpus
# + Asymmetric Low-FPR BCE + Paired Paraphrase-Consistency KL + GPU EMA + 3/3 Parity-Gated ONNX
# + Full 7-Model Head-to-Head Multilingual + English Zero-Touch OOD Benchmark!
ML_SYNTH_JOB="${1:?Usage: run_train_multilingual_small.sh <ML_SYNTH_JOB_ID>}"

export HF_HOME=/tmp/hf
export HF_DATASETS_CACHE=/tmp/hf/datasets
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false
export TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="ai_text_forensics_guard"

OUTPUT_ROOT="$(dirname "${OUTPUT_DIR}")"
ML_DIR="${OUTPUT_ROOT}/${ML_SYNTH_JOB}/multilingual_data"
RAID_CACHE="${OUTPUT_ROOT}/af4ba32d99d8/raid_cache"
FRONTIER_DIR="${OUTPUT_ROOT}/a45e8057fa4d"
SYNTH_V2_DIR="${OUTPUT_ROOT}/13f988595893"
EN_DATA_DIR="/tmp/forensics_en_data"
COMBINED_DIR="/tmp/forensics_ml_combined"
MODEL_DIR="${OUTPUT_DIR}/model_small_multilingual"

mkdir -p "${OUTPUT_DIR}" "${EN_DATA_DIR}" "${COMBINED_DIR}" "${MODEL_DIR}" /tmp/hf /tmp/hf/datasets
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

test -f "${ML_DIR}/multilingual_train.jsonl" || { echo "MISSING ${ML_DIR}/multilingual_train.jsonl"; exit 2; }

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" \
  "transformers==4.51.3" "accelerate>=0.34.0" "scikit-learn>=1.5.0" "scipy>=1.13.0" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "onnxconverter-common" "sentencepiece" "protobuf>=4.25.0"

echo "=== [1/4] Building Frozen English Reference Splits + Balanced 10-Lang Combined Train/Val ==="
python3 ai_text_forensics_guard/data_builder_v2.py \
  --out-dir "${EN_DATA_DIR}" \
  --raid-cache-dir "${RAID_CACHE}" \
  --frontier-dir "${FRONTIER_DIR}" \
  --synth-v2-dir "${SYNTH_V2_DIR}" \
  --seed 42

EN_DATA_DIR="${EN_DATA_DIR}" ML_DIR="${ML_DIR}" COMBINED_DIR="${COMBINED_DIR}" python3 - << 'PY'
import json, os, random
from collections import Counter
from pathlib import Path

rng = random.Random(2026)
en_dir = Path(os.environ["EN_DATA_DIR"])
ml_dir = Path(os.environ["ML_DIR"])
out_dir = Path(os.environ["COMBINED_DIR"])

def load_j(p: Path):
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]

en_tr = load_j(en_dir / "train.jsonl")
en_va = load_j(en_dir / "val.jsonl")
ml_tr = load_j(ml_dir / "multilingual_train.jsonl")
ml_va = load_j(ml_dir / "multilingual_val.jsonl")

# Subsample English train to ~20,000 balanced rows so 10 languages have strong, balanced gradient share
en_pos = [r for r in en_tr if int(r["label"]) == 1]
en_neg = [r for r in en_tr if int(r["label"]) == 0]
rng.shuffle(en_pos)
rng.shuffle(en_neg)
en_tr_sub = en_pos[:10000] + en_neg[:10000]

# Add 2x upsampling on non-English multilingual rows (distinct group_id suffix so clean/humanized pairs stay 1-to-1) + multilingual 2K long-context AI-tail docs
non_en_ml = []
for r in ml_tr:
    if r.get("lang") != "en":
        r2 = dict(r)
        if r2.get("group_id"):
            r2["group_id"] = str(r2["group_id"]) + "_u2"
        non_en_ml.append(r2)
hum_by_l = {}
ai_by_l = {}
for r in ml_tr:
    l = r.get("lang", "en")
    (ai_by_l if int(r["label"]) == 1 else hum_by_l).setdefault(l, []).append(r["text"])

lc_rows = []
for l, hlist in hum_by_l.items():
    alist = ai_by_l.get(l, [])
    if len(hlist) < 5 or len(alist) < 5:
        continue
    for k in range(35):
        pre = "\n\n".join(rng.sample(hlist, min(3, len(hlist))))[:3800]
        lc_rows.append({"text": pre + "\n\n" + rng.choice(alist), "label": 1, "lang": l, "source": "ml_lc_tail_pos"})
        lc_rows.append({"text": pre + "\n\n" + rng.choice(hlist), "label": 0, "lang": l, "source": "ml_lc_tail_neg"})

comb_tr = en_tr_sub + ml_tr + non_en_ml + lc_rows
rng.shuffle(comb_tr)

# Combined validation: 1,500 EN val + all multilingual val (strictly balanced for selection!)
rng.shuffle(en_va)
comb_va = en_va[:1500] + ml_va
rng.shuffle(comb_va)

(out_dir / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in comb_tr) + "\n", encoding="utf-8")
(out_dir / "val.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in comb_va) + "\n", encoding="utf-8")
print(f"[combine] train={len(comb_tr):,} (en_sub={len(en_tr_sub):,}, ml={len(ml_tr):,}, non_en_up={len(non_en_ml):,}, lc={len(lc_rows):,}) labels={dict(Counter(int(r['label']) for r in comb_tr))}", flush=True)
print(f"[combine] val={len(comb_va):,} (en=1500, ml={len(ml_va):,}) labels={dict(Counter(int(r['label']) for r in comb_va))}", flush=True)
PY

echo "=== [2/4] Training Tamarillo/ai-text-forensics-guard-small (140.6M mmBERT-small, 10 langs, 8K RoPE) ==="
python3 ai_text_forensics_guard/train_v2.py \
  --base-model "jhu-clsp/mmBERT-small" \
  --data-dir "${COMBINED_DIR}" \
  --output-dir "${MODEL_DIR}" \
  --max-length 2048 \
  --epochs 3 \
  --lr 3.0e-5 \
  --batch-size 8 \
  --grad-accum 8 \
  --grad-checkpointing \
  --fp-weight 1.60 \
  --lam-kl 0.30 \
  --seed 2026

echo "=== [3/4] Exporting 3/3 Parity-Verified ONNX (FP32, FP16, Gather-INT8) + CPU Latency ==="
python3 ai_text_forensics_guard/export_onnx_v2.py --model-dir "${MODEL_DIR}" --threads 4

echo "=== [4/4] Unified 7-Model Head-to-Head Multilingual + English Zero-Touch OOD Eval ==="
python3 ai_text_forensics_guard/eval_multilingual_forensics.py \
  --ml-data-dir "${ML_DIR}" \
  --en-data-dir "${EN_DATA_DIR}" \
  --models \
    "tamarillo-small-multilingual=${MODEL_DIR}" \
    "tamarillo-tiny-en-v3=Tamarillo/ai-text-forensics-guard-tiny-en" \
    "tamarillo-base-en-v3=Tamarillo/ai-text-forensics-guard-base-en" \
    "yaya36095-xlmr=yaya36095/xlm-roberta-text-detector" \
    "bibbbu-xlmr=bibbbu/multilingual-ai-human-detector_xlm-roberta-base" \
    "tropa-mini=wasitaigeneratedcom/tropa-mini-ai-text-detector" \
    "desklib-v1.01=desklib/ai-text-detector-v1.01" \
  --out-json "${OUTPUT_DIR}/eval_multilingual_7model.json"

rm -rf "${EN_DATA_DIR}" "${COMBINED_DIR}"
echo "=== MULTILINGUAL AI-TEXT-FORENSICS-GUARD-SMALL COMPLETE ==="
