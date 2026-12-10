#!/usr/bin/env bash
set -euo pipefail

# Stage-3 Hard-Negative Precision Polish (0.5 epoch, lr=1.2e-5) starting from 86bc2f352a24:
#   - 86bc2f352a24 ALREADY achieved:
#       OOD-3 = 0.6775 (+15.24pp vs v2), ood_agent_pii_2026 = 0.8921 (+12.81pp),
#       agent_secrets = 0.9962 (#1 overall!), long_ctx @ 5,000 tok = 0.9982 (#1 overall!),
#       Phi-4-mini OOD HN FPR = 0.73%!
#   - Only remaining defect: template hard_negatives FPR = 10.60% (vs 2.00% live v2).
#   - Fix: Exclude is_hn docs from soft T=2.0 KD blur (`~is_hn` in kd_mask), give hard negatives
#     100% crisp gold `O` NLL with `hn_weight=4.5`, and polish for 0.5 epoch (`lr=1.2e-5`)
#     with `w_ner=0.65, w_logit_kd=0.35, w_feat_kd=0.0` (preserving all OOD + 8K gains!).

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
mkdir -p "${OUTPUT_DIR}"
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

OUTPUT_ROOT="$(dirname "$OUTPUT_DIR")"
SYNTH_V2_DIR="${OUTPUT_ROOT}/8c89ce1e84a1"
INIT_DIR="${OUTPUT_ROOT}/86bc2f352a24/model"
test -f "${INIT_DIR}/model.safetensors" || { echo "MISSING INIT CKPT ${INIT_DIR}"; exit 2; }
test -f "${SYNTH_V2_DIR}/qwen3_agent_pii_train.jsonl" || { echo "MISSING SYNTH V2"; exit 2; }

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" \
  "transformers==4.51.3" "accelerate>=0.34.0" "seqeval>=1.2.2" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "protobuf>=4.25.0"

DATA_DIR="/tmp/pii_v2_1_s3_data"
MODEL_DIR="${OUTPUT_DIR}/model"
mkdir -p "${DATA_DIR}" "${MODEL_DIR}"

echo "[1/4] Building balanced EN + Latin-script + 24K Hard-Negative polish dataset ..."
python3 pii_secrets_guard/data_builder_v2.py \
  --out-dir "${DATA_DIR}" \
  --synth-v2-dir "${SYNTH_V2_DIR}" \
  --mode multilingual \
  --max-nemotron-en 45000 \
  --max-nemotron-ja 0 \
  --max-gretel-en 25000 \
  --max-gretel-multi 9000 \
  --max-wismut 10000 \
  --n-synth-secrets 24000 \
  --n-hard-negatives 24000 \
  --n-long-concat 10000 \
  --seed 77

python3 - << 'PY'
import json
from pathlib import Path
for fn in ("train.jsonl", "val.jsonl"):
    p = Path("/tmp/pii_v2_1_s3_data") / fn
    rows = [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]
    kept = [r for r in rows if r.get("language", "en") not in ("ja", "zh", "ko", "ar", "hi", "ru", "uk", "el")]
    with p.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[filter_latin] {fn}: {len(rows):,} -> {len(kept):,}", flush=True)
PY

# Quick diagnostic of which spans 86bc2f352a24 predicted on test_hard_negatives
INIT_DIR="${INIT_DIR}" python3 - << 'PY'
import json, os, torch
from collections import Counter
from pathlib import Path
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline
init_dir = os.environ["INIT_DIR"]
tok = AutoTokenizer.from_pretrained(init_dir, use_fast=True)
mod = AutoModelForTokenClassification.from_pretrained(init_dir, attn_implementation="eager")
pipe = pipeline("token-classification", model=mod, tokenizer=tok, aggregation_strategy="simple", device=0)
rows = [json.loads(l) for l in Path("/tmp/pii_v2_1_s3_data/test_hard_negatives.jsonl").open(encoding="utf-8") if l.strip()][:200]
c = Counter(); exs = []
for r in rows:
    ps = pipe(r["text"])
    if ps:
        for p in ps:
            c[p["entity_group"]] += 1
        if len(exs) < 6:
            exs.append((r["text"][:140], [(p["entity_group"], p["word"], round(float(p["score"]), 2)) for p in ps]))
print("[diag 86bc2f352a24 hard_neg FPs (n=200)] labels:", dict(c), flush=True)
for t, ps in exs:
    print("  FP:", ps, "|", t, flush=True)
del pipe, mod
torch.cuda.empty_cache()
PY

cp "${DATA_DIR}/dataset_stats.json" "${OUTPUT_DIR}/dataset_stats.json"

echo "[2/4] Running 0.5-epoch Crisp-HN Precision Polish (kd_mask excludes is_hn, hn_weight=4.5) ..."
python3 pii_secrets_guard/train_tiny_v2_1_crosstok_fkd.py \
  --base-model "jhu-clsp/ettin-encoder-32m" \
  --init-from "${INIT_DIR}" \
  --teacher-base "Tamarillo/pii-secrets-guard-base" \
  --teacher-small "Tamarillo/pii-secrets-guard-small" \
  --data-dir "${DATA_DIR}" \
  --output-dir "${MODEL_DIR}" \
  --max-length 2048 \
  --epochs 0.5 \
  --lr 1.2e-5 \
  --max-batch-size 32 \
  --max-tokens 16384 \
  --grad-accum 2 \
  --hn-weight 4.5 \
  --b-weight 1.15 \
  --w-ner 0.65 \
  --w-logit-kd 0.35 \
  --w-feat-kd 0.0 \
  --ent-kd-boost 1.0 \
  --grad-checkpointing \
  --seed 202

echo "[3/4] Exporting FP32 / FP16 / Gather-INT8 ONNX with strict parity gates ..."
python3 pii_secrets_guard/export_onnx_v2.py --model-dir "${MODEL_DIR}" --threads 4

echo "[4/4] Head-to-head 10-suite Evaluation: tiny-en v2.1-polish vs live tiny-en v2 ..."
python3 pii_secrets_guard/eval_suite_v2.py \
  --data-dir "${DATA_DIR}" \
  --models \
    "tamarillo-pii-v2.1-tiny-en=${MODEL_DIR}@7999" \
    "tamarillo-pii-v2-tiny-en-live=Tamarillo/pii-secrets-guard-tiny-en@7999" \
  --limit-per-suite 500 \
  --out-json "${OUTPUT_DIR}/eval_tiny_v2_1_polish_vs_v2.json"

rm -rf "${DATA_DIR}"
echo "[run_tiny_v2_1_stage3_hn_polish] COMPLETE!"
