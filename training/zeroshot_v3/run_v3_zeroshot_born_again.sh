#!/usr/bin/env bash
set -euo pipefail

VARIANT="${1:?Usage: run_v3_zeroshot_born_again.sh <base|small> NLI_SYNTH_JOB_ID}"
NLI_SYNTH_JOB_ID="${2:?Missing NLI_SYNTH_JOB_ID (e.g., 1701f44c84c3)}"

export HF_HOME=/tmp/hf
export HF_DATASETS_CACHE=/tmp/hf/datasets
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="zeroshot_policy_guard"

mkdir -p "${OUTPUT_DIR}" /tmp/hf
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" "transformers==4.51.3" \
  scikit-learn sentencepiece protobuf onnx "onnxruntime>=1.19.0"

OUTPUT_ROOT="$(dirname "$OUTPUT_DIR")"
DATA_DIR="/tmp/zs_v3_${VARIANT}_data"
MODEL_DIR="${OUTPUT_DIR}/model"
mkdir -p "${DATA_DIR}" "${MODEL_DIR}"

NLI_SYNTH_PATH="${OUTPUT_ROOT}/${NLI_SYNTH_JOB_ID}/qwen3_multilingual_nli_clause_v3.jsonl"
test -f "${NLI_SYNTH_PATH}" || { echo "FATAL: missing ${NLI_SYNTH_PATH}"; exit 3; }

if [[ "${VARIANT}" == "base" ]]; then
  INIT_MODEL="Tamarillo/zeroshot-policy-guard-base"
  LR="1.2e-5"
  EPOCHS="1.0"
  TW="0.60,0.40"
elif [[ "${VARIANT}" == "small" ]]; then
  INIT_MODEL="Tamarillo/zeroshot-policy-guard-small"
  LR="2.2e-5"
  EPOCHS="1.25"
  TW="0.65,0.35"
else
  echo "Unknown variant: ${VARIANT}" && exit 2
fi

echo "=== [1/4] Building v3 Grouped Multilingual Corpus + 15-Lang NLI + Clause Entailment + MiniCheck/SummEdits ==="
python3 zeroshot_policy_guard/data_builder_v2.py \
  --out-dir "${DATA_DIR}" \
  --mode multilingual \
  --max-mixtral-v4 18000 \
  --max-mixtral-v3 6000 \
  --max-mixtral-cats 12000 \
  --max-mixtral-chars 3500 \
  --max-mixtral-nli 8000 \
  --max-mnli 36000 \
  --max-wanli 26000 \
  --max-massive-groups-per-lang 800 \
  --max-polyguard-groups 6000 \
  --max-aegis-groups 2500 \
  --n-long-haystack 4500

# Merge Tamarillo/multilingual-zeroshot-policy-2026 (live Apache-2.0) + NEW 15-lang Qwen3 NLI/clause corpus + MiniCheck + SummEdits!
DATA_DIR="${DATA_DIR}" NLI_SYNTH_PATH="${NLI_SYNTH_PATH}" python3 - << 'PY'
import hashlib, json, os, random, re
from collections import Counter
from pathlib import Path
from datasets import load_dataset

rng = random.Random(2026)
data_dir = Path(os.environ["DATA_DIR"])
tr_path = data_dir / "train_groups.jsonl"
va_path = data_dir / "val_groups.jsonl"

def norm_md5(t: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", t.strip().lower()).encode("utf-8", errors="ignore")).hexdigest()

def hbucket(t: str, mod: int = 100) -> int:
    return int(hashlib.md5(t.encode("utf-8", errors="ignore")).hexdigest()[:8], 16) % mod

train_groups = [json.loads(l) for l in tr_path.open(encoding="utf-8") if l.strip()]
val_groups = [json.loads(l) for l in va_path.open(encoding="utf-8") if l.strip()]

# Collect ALL OOD test hashes for strict zero-leakage dedup
ood_hashes = set()
for tf in data_dir.glob("test_*.jsonl"):
    for l in tf.open(encoding="utf-8"):
        if not l.strip(): continue
        r = json.loads(l)
        for k in ("premise", "text"):
            if r.get(k): ood_hashes.add(norm_md5(str(r[k])))

V2_TEMPLATES = [
    "This text is about {}.", "This example is {}.", "The topic of this text is {}.",
    "This text discusses {}.", "This content involves {}.", "The category of this text is {}.",
]

# A. Tamarillo/multilingual-zeroshot-policy-2026 (Apache-2.0, 10 langs, x2)
try:
    ds_p = load_dataset("Tamarillo/multilingual-zeroshot-policy-2026", split="train")
    p_tr = 0
    for r in ds_p:
        prem = (r.get("premise") or "").strip()
        if len(prem) < 20 or norm_md5(prem) in ood_hashes: continue
        negs = r.get("hard_negatives") or []
        if len(negs) < 2: continue
        if hbucket(prem) < 92:
            for _ in range(2):
                tm = rng.choice(V2_TEMPLATES)
                train_groups.append({
                    "premise": prem,
                    "hypotheses": [tm.format(r["true_label"])] + [tm.format(x) for x in negs[:3]],
                    "labels": [0] + [1] * len(negs[:3]),
                    "is_multiclass": True,
                    "source": "qwen3_zeroshot_policy_2026",
                    "language": r.get("language", "en"),
                })
            p_tr += 1
    print(f"[merge_v3] Added Tamarillo/multilingual-zeroshot-policy-2026: {p_tr:,} unique (x2)", flush=True)
except Exception as e:
    print(f"[warn] multilingual-zeroshot-policy-2026 skipped: {e}", flush=True)

# B. NEW 15-Lang Qwen3-8B Deductive NLI + Long-Document Clause Entailment (x4 upsample for high signal!)
nli_tr, nli_va = 0, 0
for ln in Path(os.environ["NLI_SYNTH_PATH"]).open(encoding="utf-8"):
    if not ln.strip(): continue
    r = json.loads(ln)
    prem = (r.get("premise") or "").strip()
    if len(prem) < 25 or norm_md5(prem) in ood_hashes: continue
    g = {
        "premise": prem,
        "hypotheses": r["hypotheses"],
        "labels": r["labels"],
        "is_multiclass": True,
        "source": r.get("task_type", "qwen3_multilingual_nli_clause_2026"),
        "language": r.get("language", "en"),
    }
    if hbucket(prem) < 90:
        reps = 5 if r.get("task_type") == "long_clause_entailment" else 4
        for _ in range(reps):
            train_groups.append(g)
        nli_tr += 1
    elif nli_va < 500:
        val_groups.append(g)
        nli_va += 1
print(f"[merge_v3] Added NEW 15-Lang Qwen3 NLI/Clause groups: unique_train={nli_tr:,} (upsampled 4-5x), val={nli_va:,}", flush=True)

# C. Permissive Document-Level Entailment: MiniCheck (MIT) + SummEdits (CC-BY-4.0)
mc_tr, mc_va = 0, 0
try:
    ds_mc = load_dataset("lytang/C2D-and-D2C-MiniCheck")
    by_p = {}
    for sp in ("c2d", "d2c"):
        for r in ds_mc[sp]:
            p = (r.get("doc") or r.get("document") or r.get("premise") or "").strip()
            h = (r.get("claim") or r.get("hypothesis") or "").strip()
            lb = int(r.get("label", -1))
            if len(p) < 30 or len(h) < 10 or lb not in (0, 1) or norm_md5(p) in ood_hashes: continue
            # MiniCheck: label=1 means consistent/entailed -> our schema 0=entailment, 1=not_entailment
            ent = by_p.setdefault(p, {"pos": [], "neg": []})
            (ent["pos"] if lb == 1 else ent["neg"]).append(h)
    for p, pn in by_p.items():
        if pn["pos"] and pn["neg"]:
            g = {"premise": p, "hypotheses": [pn["pos"][0]] + pn["neg"][:2], "labels": [0] + [1]*len(pn["neg"][:2]), "is_multiclass": True, "source": "minicheck_doc_nli", "language": "en"}
        elif pn["pos"]:
            g = {"premise": p, "hypotheses": [pn["pos"][0]], "labels": [0], "is_multiclass": False, "source": "minicheck_doc_nli", "language": "en"}
        else:
            g = {"premise": p, "hypotheses": [pn["neg"][0]], "labels": [1], "is_multiclass": False, "source": "minicheck_doc_nli", "language": "en"}
        if hbucket(p) < 95:
            train_groups.append(g)
            mc_tr += 1
        elif mc_va < 350:
            val_groups.append(g)
            mc_va += 1
    print(f"[merge_v3] Added MiniCheck (MIT) doc-entailment: train={mc_tr:,}, val={mc_va:,}", flush=True)
except Exception as e:
    print(f"[warn] MiniCheck skipped: {e}", flush=True)

se_tr = 0
try:
    ds_se = load_dataset("Salesforce/summedits", split="train")
    by_p = {}
    for r in ds_se:
        p = (r.get("doc") or "").strip()
        h = (r.get("summary") or "").strip()
        lb = int(r.get("label", -1))
        if len(p) < 40 or len(h) < 12 or lb not in (0, 1) or norm_md5(p) in ood_hashes: continue
        ent = by_p.setdefault(p, {"pos": [], "neg": []})
        (ent["pos"] if lb == 1 else ent["neg"]).append(h)
    for p, pn in by_p.items():
        if pn["pos"] and pn["neg"]:
            g = {"premise": p, "hypotheses": [pn["pos"][0]] + pn["neg"][:2], "labels": [0] + [1]*len(pn["neg"][:2]), "is_multiclass": True, "source": "summedits_doc_nli", "language": "en"}
        elif pn["pos"]:
            g = {"premise": p, "hypotheses": [pn["pos"][0]], "labels": [0], "is_multiclass": False, "source": "summedits_doc_nli", "language": "en"}
        else:
            g = {"premise": p, "hypotheses": [pn["neg"][0]], "labels": [1], "is_multiclass": False, "source": "summedits_doc_nli", "language": "en"}
        if hbucket(p) < 95:
            train_groups.append(g)
            se_tr += 1
    print(f"[merge_v3] Added SummEdits (CC-BY-4.0) doc-entailment: train={se_tr:,}", flush=True)
except Exception as e:
    print(f"[warn] SummEdits skipped: {e}", flush=True)

val_hashes = {norm_md5(g["premise"]) for g in val_groups}
blocked = ood_hashes | val_hashes
train_clean = [g for g in train_groups if norm_md5(g["premise"]) not in blocked]
rng.shuffle(train_clean)

with tr_path.open("w", encoding="utf-8") as f:
    for g in train_clean: f.write(json.dumps(g, ensure_ascii=False) + "\n")
with va_path.open("w", encoding="utf-8") as f:
    for g in val_groups: f.write(json.dumps(g, ensure_ascii=False) + "\n")

stats = {
    "train_groups": len(train_clean),
    "train_pairs": sum(len(g["hypotheses"]) for g in train_clean),
    "val_groups": len(val_groups),
    "train_sources": dict(Counter(g.get("source", "unknown") for g in train_clean)),
    "train_top_langs": dict(Counter(g.get("language", "en") for g in train_clean).most_common(25)),
}
(data_dir / "dataset_stats_v3.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
print("[merge_v3] FINAL V3 STATS:", json.dumps(stats, indent=2), flush=True)
PY
cp "${DATA_DIR}/dataset_stats_v3.json" "${OUTPUT_DIR}/dataset_stats.json"

echo "=== [2/4] Born-Again Dual-Teacher Training: Tamarillo/zeroshot-policy-guard-${VARIANT} v3 ==="
python3 zeroshot_policy_guard/train_v3_born_again.py \
  --init-model "${INIT_MODEL}" \
  --teachers "Tamarillo/zeroshot-policy-guard-base,Tamarillo/zeroshot-policy-guard-small" \
  --teacher-weights "${TW}" \
  --data-dir "${DATA_DIR}" \
  --output-dir "${MODEL_DIR}" \
  --max-length 3584 \
  --epochs "${EPOCHS}" \
  --lr "${LR}" \
  --target-pairs-per-step 160 \
  --listwise-weight 0.30 \
  --listwise-tau 0.50 \
  --seed 42

echo "=== [3/4] Exporting FP32/FP16/Gather-INT8 ONNX with >=0.995 Parity Gate ==="
python3 zeroshot_policy_guard/export_onnx_v2.py --model-dir "${MODEL_DIR}"

echo "=== [4/4] Full 7-Suite Strictly Zero-Shot OOD Evaluation (v3 vs live v2 & bge-m3-c) ==="
python3 zeroshot_policy_guard/eval_suite_v2.py \
  --data-dir "${DATA_DIR}" \
  --models \
    "tamarillo-${VARIANT}-v3=${MODEL_DIR}" \
    "tamarillo-${VARIANT}-v2-live=${INIT_MODEL}" \
    "bge-m3-zeroshot-v2-c=MoritzLaurer/bge-m3-zeroshot-v2.0-c" \
  --out-json "${OUTPUT_DIR}/eval_${VARIANT}_v3_vs_v2.json"

rm -rf "${DATA_DIR}"
echo "=== ZEROSHOT-POLICY-GUARD ${VARIANT} V3 COMPLETE! ==="
