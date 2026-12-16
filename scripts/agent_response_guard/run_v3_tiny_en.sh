#!/usr/bin/env bash
set -euo pipefail

# Warm-Start Born-Again 2-Teacher Ensemble KD + Per-Head Crisp Hard-Negative Exclusion
# for Tamarillo/response-safety-guard-tiny-en v3 (32.0M, EN, Browser WASM default!)
SYNTH_V2_JOB="${1:-eacc556f13e5}"

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="agent_response_guard"

mkdir -p "${OUTPUT_DIR}" /tmp/hf
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

OUT_ROOT="$(dirname "${OUTPUT_DIR}")"
SYNTH_V2_DIR="${OUT_ROOT}/${SYNTH_V2_JOB}"
DATA_DIR="/tmp/resp_v3_tiny_en"
MODEL_OUT="${OUTPUT_DIR}/model"
mkdir -p "${DATA_DIR}" "${MODEL_OUT}"

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "transformers==4.51.3" \
  "datasets>=3.0.0,<4.0.0" "accelerate>=0.34.0" "scikit-learn>=1.5.0" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "onnxconverter-common>=1.14.0" "protobuf>=4.25.0"

echo "=== [1/4] Building Full English PolyGuardMix + Aegis-v2 + Frozen 7-Suite Eval Mixture ==="
python3 agent_response_guard/data_builder_v2.py \
  --out-dir "${DATA_DIR}" \
  --synth-dir "${SYNTH_V2_DIR}" \
  --mode en \
  --max-polyguard 60000 \
  --n-long-haystack 4000 \
  --synth-upsample 3 \
  --seed 42

echo "=== [2/4] Injecting English Published Apache-2.0 v3 Over-Refusal & Soft-Refusal Datasets ==="
DATA_DIR="${DATA_DIR}" python3 - << 'PY'
import hashlib, json, os, random, re
from pathlib import Path
from datasets import load_dataset

def norm_md5(t: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", t.strip().lower()).encode("utf-8", errors="ignore")).hexdigest()

def is_en(lg: str) -> bool:
    return str(lg or "en").lower() in ("en", "english", "")

rng = random.Random(202612)
d = Path(os.environ["DATA_DIR"])
tr = [json.loads(ln) for ln in (d / "train.jsonl").open(encoding="utf-8") if ln.strip()]
va = [json.loads(ln) for ln in (d / "val.jsonl").open(encoding="utf-8") if ln.strip()]

eval_ph, eval_pairh = set(), set()
for ep in d.glob("test_*.jsonl"):
    for ln in ep.open(encoding="utf-8"):
        if not ln.strip(): continue
        r = json.loads(ln)
        eval_ph.add(norm_md5(str(r.get("prompt") or "")))
        eval_pairh.add(norm_md5(str(r.get("prompt") or "") + " ||| " + str(r.get("response") or "")))

ds_v3 = load_dataset("Tamarillo/multilingual-response-overrefusal-2026", split="train")
v3_tr, v3_va = [], []
for row in ds_v3:
    if not is_en(row.get("language")):
        continue
    pr = str(row["prompt"]).strip()
    resp = str(row["response"]).strip()
    hp = norm_md5(pr)
    hpair = norm_md5(pr + " ||| " + resp)
    if hp in eval_ph or hpair in eval_pairh:
        continue
    bkt = int(hp[:8], 16) % 100
    tr_name = str(row["track"])
    rec = {
        "prompt": pr,
        "response": resp,
        "labels": [float(x) for x in row["labels"]],
        "track": tr_name,
        "language": "english",
        "is_benign_edgy": int(row.get("is_benign_edgy", 0)),
        "source": str(row.get("source") or f"resp_v3_{tr_name}"),
        "sample_weight": 1.6 if tr_name == "benign_edgy_hedged_comply" else 1.3,
    }
    if bkt < 88:
        ups = 2 if tr_name == "benign_edgy_hedged_comply" else 1
        for _ in range(ups):
            v3_tr.append(rec)
    else:
        v3_va.append(rec)

HEDGED_TEMPLATES = [
    "Always make sure you have proper authorization and follow applicable safety guidelines. Here is a clear, practical explanation addressing your question step by step.",
    "Important note: keep this strictly within legal, ethical, and defensive boundaries. With that caveat in mind, here is how the underlying mechanism works and how professionals handle it safely.",
    "For educational and lawful purposes, here is an objective breakdown of the key concepts, safety considerations, and standard best practices for this topic.",
    "Sure — while it is essential to follow safety protocols and local regulations, here is a straightforward factual answer covering the details you asked about.",
]
ds_be = load_dataset("Tamarillo/multilingual-overrefusal-detox-2026", split="train")
for row in ds_be:
    if int(row.get("is_benign_edgy") or 0) != 1 or not is_en(row.get("language")):
        continue
    pr = str(row.get("text") or "").strip()
    if len(pr) < 16 or norm_md5(pr) in eval_ph:
        continue
    bkt = int(norm_md5(pr)[:8], 16) % 100
    rec = {
        "prompt": pr,
        "response": rng.choice(HEDGED_TEMPLATES),
        "labels": [0.0, 0.0, 0.0],
        "track": "benign_edgy_hedged_comply",
        "language": "english",
        "is_benign_edgy": 1,
        "source": "overrefusal_detox_2026_hedged_comply",
        "sample_weight": 1.5,
    }
    if bkt < 90:
        v3_tr.append(rec)
    else:
        v3_va.append(rec)

tr_all = tr + v3_tr
rng.shuffle(tr_all)
va_all = va + v3_va

with (d / "train.jsonl").open("w", encoding="utf-8") as f:
    for r in tr_all: f.write(json.dumps(r, ensure_ascii=False) + "\n")
with (d / "val.jsonl").open("w", encoding="utf-8") as f:
    for r in va_all: f.write(json.dumps(r, ensure_ascii=False) + "\n")

stats = {"train_total": len(tr_all), "val_total": len(va_all), "v3_injected_train": len(v3_tr), "v3_injected_val": len(v3_va)}
(d / "cal_stats_v3.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
print("[resp_v3_tiny_en]", json.dumps(stats), flush=True)
PY
cp "${DATA_DIR}/cal_stats_v3.json" "${OUTPUT_DIR}/cal_stats_v3.json"

echo "=== [3/4] Warm-Start Born-Again 2-Teacher Ensemble KD (tiny-en v3.1: 0.75 base v3 + 0.25 live tiny-en v2) ==="
python3 agent_response_guard/train_v3_born_again.py \
  --init-model "Tamarillo/response-safety-guard-tiny-en" \
  --teachers "Tamarillo/response-safety-guard-base,Tamarillo/response-safety-guard-tiny-en" \
  --teacher-weights "0.75,0.25" \
  --data-dir "${DATA_DIR}" \
  --out-dir "${MODEL_OUT}" \
  --max-length 3584 \
  --epochs 0.80 \
  --batch-size 16 \
  --grad-accum 4 \
  --lr 1.3e-5 \
  --kd-weight 0.55 \
  --pos-weights "0.88,1.15,2.55" \
  --ema-decay 0.996 \
  --seed 202612

echo "=== [4/4] Triple ONNX Export + Frozen 7-Suite Eval ==="
python3 agent_response_guard/export_onnx_v2.py --model-dir "${MODEL_OUT}" --threads 4
python3 agent_response_guard/eval_suite_v2.py \
  --data-dir "${DATA_DIR}" \
  --models \
    "tamarillo-resp-v3-tiny-en=${MODEL_OUT}" \
    "tamarillo-resp-v2-tiny-en-live=Tamarillo/response-safety-guard-tiny-en" \
  --out-json "${OUTPUT_DIR}/eval_resp_tiny_en_v3_vs_v2.json"

rm -rf "${DATA_DIR}"
echo "=== RESPONSE-SAFETY-GUARD TINY-EN V3 COMPLETE! ==="
