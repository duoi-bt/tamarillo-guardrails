#!/usr/bin/env bash
set -euo pipefail

# Train + Export + Full Head-to-Head Eval for Tamarillo/groundedness-guard-{base,small} v3
# (Born-Again Dual-Teacher 768-d/384-d Feature-KD + CORTEX Span Ablations +
#  Multilingual Tamarillo/rag-hallucination-spans-2026 + Soft-Dice Span-F1!)

VARIANT="${1:?Usage: run_v3_grounded_born_again.sh <base|small>}"

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export HF_DATASETS_TRUST_REMOTE_CODE=0
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="groundedness_guard:groundedness_guard_probe:groundedness_v2_probe"

mkdir -p "${OUTPUT_DIR}"
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

OUTPUT_ROOT="$(dirname "$OUTPUT_DIR")"
RAG26_DIR="${OUTPUT_ROOT}/5ece1ae39204"
test -f "${RAG26_DIR}/train.jsonl" || { echo "MISSING RAG26 train.jsonl"; exit 2; }
test -f "${RAG26_DIR}/phi4_ood_test.jsonl" || { echo "MISSING RAG26 phi4_ood_test.jsonl"; exit 2; }

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" "transformers==4.51.3" \
  "pyarrow>=15.0" scikit-learn accelerate sentencepiece protobuf onnx onnxruntime

DATA_DIR="/tmp/grounded_v3_${VARIANT}"
MODEL_DIR="${OUTPUT_DIR}/model"
mkdir -p "${DATA_DIR}" "${MODEL_DIR}"

if [[ "${VARIANT}" == "base" ]]; then
  INIT_MODEL="Tamarillo/groundedness-guard-base"
  LR="1.4e-5"
  EPOCHS="2.0"
  MAX_BS="12"
  MAX_TOK="8192"
  GA="4"
elif [[ "${VARIANT}" == "small" ]]; then
  INIT_MODEL="Tamarillo/groundedness-guard-small"
  LR="2.2e-5"
  EPOCHS="2.0"
  MAX_BS="16"
  MAX_TOK="10240"
  GA="3"
else
  echo "Unknown VARIANT=${VARIANT}" >&2
  exit 2
fi

echo "=== [1/6] Building Multilingual Stage-2 Dataset + CORTEX Ablations + RAG-2026 (ALL 8 langs) ==="
python3 groundedness_guard/data_builder_tok.py --out-dir "${DATA_DIR}" --mode multilingual --include-ragtruth-train
python3 groundedness_v2_probe/build_cortex_ablations.py --data-dir "${DATA_DIR}" --target-pairs 8000 --seed 42

RAG26_DIR="${RAG26_DIR}" DATA_DIR="${DATA_DIR}" python3 - << 'PY'
import hashlib, json, os, random, re
from pathlib import Path

data_dir = Path(os.environ["DATA_DIR"])
rag_dir = Path(os.environ["RAG26_DIR"])

def _h(s: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", s.strip().lower()).encode("utf-8", errors="ignore")).hexdigest()

eval_hashes = set()
for p in data_dir.glob("*.jsonl"):
    if p.name.startswith(("val", "test")):
        for ln in p.open(encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln)
                eval_hashes.add(_h(r.get("hypothesis", "")))

base_rows = [json.loads(ln) for ln in (data_dir / "stage2_grounded_cortex.jsonl").open(encoding="utf-8") if ln.strip()]
rag_raw = [json.loads(ln) for ln in (rag_dir / "train.jsonl").open(encoding="utf-8") if ln.strip()]

rag_added = []
for r in rag_raw:
    ctx = r["context"]
    q = r.get("question") or ""
    prem = f"Question: {q}\n\nContext:\n{ctx}" if q else ctx
    hyp = r["response"]
    if _h(hyp) in eval_hashes:
        continue
    spans = [[int(sp["start"]), int(sp["end"])] for sp in (r.get("hallucinated_spans") or [])]
    rag_added.append({
        "premise": prem,
        "hypothesis": hyp,
        "label": int(r["label"]),
        "group_id": f"rag26_{r['pair_id']}",
        "source": f"rag26_{r['domain']}_{r.get('language','en')}",
        "has_span": True,
        "hal_spans": spans,
    })

rng = random.Random(42)
merged = base_rows + rag_added + rag_added
rng.shuffle(merged)
out_p = data_dir / "stage2_grounded_v3.jsonl"
with out_p.open("w", encoding="utf-8") as f:
    for r in merged:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"[merge_rag26_multi] base={len(base_rows):,} + rag26_all8={len(rag_added):,} (x2) -> total={len(merged):,}", flush=True)
PY

cp "${DATA_DIR}/dataset_stats.json" "${OUTPUT_DIR}/dataset_stats.json"
cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true

echo "=== [2/6] Training groundedness-guard-${VARIANT} v3 via Born-Again Dual-Teacher Feature-KD + Soft-Dice ==="
python3 groundedness_guard/train_tiny_v2_1_fkd.py \
  --init-model "${INIT_MODEL}" \
  --teacher-base "Tamarillo/groundedness-guard-base" \
  --teacher-small "Tamarillo/groundedness-guard-small" \
  --data-dir "${DATA_DIR}" \
  --train-file "stage2_grounded_v3.jsonl" \
  --output-dir "${MODEL_DIR}" \
  --s-max-length 3072 \
  --t-max-length 3584 \
  --epochs "${EPOCHS}" \
  --lr "${LR}" \
  --max-batch-size "${MAX_BS}" \
  --max-tokens "${MAX_TOK}" \
  --grad-accum "${GA}" \
  --w-feat-kd 0.40 \
  --grad-checkpointing \
  --seed 42

cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true

echo "=== [3/6] Exporting Triple ONNX (FP32 / FP16 / Gather-INT8) ==="
python3 groundedness_guard/export_onnx_tok.py --model-dir "${MODEL_DIR}" --threads 4

echo "=== [4/6] Full 7-Suite Head-to-Head Eval (${VARIANT} v3 vs live v2) ==="
python3 groundedness_guard/eval_suite.py \
  --data-dir "${DATA_DIR}" \
  --models \
    "tamarillo-${VARIANT}-v3=${MODEL_DIR}" \
    "tamarillo-${VARIANT}-v2-live=${INIT_MODEL}" \
  --out-json "${OUTPUT_DIR}/eval_${VARIANT}_v3_vs_v2.json"

echo "=== [5/6] PsiloQA 14-Language Char-Span F1 Eval ==="
python3 groundedness_guard/eval_span_f1.py \
  --models \
    "tamarillo-${VARIANT}-v3=${MODEL_DIR}" \
    "tamarillo-${VARIANT}-v2-live=${INIT_MODEL}" \
  --out-json "${OUTPUT_DIR}/eval_span_f1_${VARIANT}_v3.json"

echo "=== [6/6] Strictly Model-Disjoint Multilingual Phi-4-mini RAG-2026 OOD Eval (n=558) ==="
RAG26_DIR="${RAG26_DIR}" MODEL_DIR="${MODEL_DIR}" INIT_MODEL="${INIT_MODEL}" VARIANT="${VARIANT}" OUTPUT_DIR="${OUTPUT_DIR}" python3 - << 'PY'
import json, os, numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score, f1_score
from eval_suite import GroundednessAdapter

rows = [json.loads(ln) for ln in (Path(os.environ["RAG26_DIR"]) / "phi4_ood_test.jsonl").open(encoding="utf-8") if ln.strip()]
prems = [f"Question: {r['question']}\n\nContext:\n{r['context']}" if r.get("question") else r["context"] for r in rows]
hyps = [r["response"] for r in rows]
ys = np.array([int(r["label"]) for r in rows])
is_en = np.array([r.get("language") == "en" for r in rows])

out = {}
v = os.environ["VARIANT"]
for name, path in [
    (f"tamarillo-{v}-v3", os.environ["MODEL_DIR"]),
    (f"tamarillo-{v}-v2-live", os.environ["INIT_MODEL"]),
]:
    ad = GroundednessAdapter(name, path)
    p_max, p_lme = ad.predict_both(prems, hyps, batch_size=12, max_length=3584)
    p = p_lme if p_lme is not None else p_max
    out[name] = {
        "n_all": int(len(rows)),
        "roc_auc_all": round(float(roc_auc_score(ys, p)), 4),
        "hal_f1_all": round(float(f1_score(1 - ys, (p < 0.5).astype(int))), 4),
        "roc_auc_en": round(float(roc_auc_score(ys[is_en], p[is_en])), 4),
        "roc_auc_non_en": round(float(roc_auc_score(ys[~is_en], p[~is_en])), 4),
    }
    print(f"[rag26_phi4_ood_multi] {name:28s}: {out[name]}", flush=True)
(Path(os.environ["OUTPUT_DIR"]) / f"eval_rag26_phi4_ood_{v}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
PY

rm -rf "${DATA_DIR}"
echo "=== GROUNDEDNESS-GUARD ${VARIANT} V3 COMPLETE! ==="
