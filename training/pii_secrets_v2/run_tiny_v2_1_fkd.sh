#!/usr/bin/env bash
set -euo pipefail

# Train + Export + Head-to-Head Eval for Tamarillo/pii-secrets-guard-tiny-en v2.1
# (Cross-Tokenizer Ensemble Logit + Dual Penultimate Feature-KD from base+small v2!)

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
test -f "${SYNTH_V2_DIR}/qwen3_agent_pii_train.jsonl" || { echo "MISSING SYNTH V2"; exit 2; }
test -f "${SYNTH_V2_DIR}/phi4_agent_pii_ood_test.jsonl" || { echo "MISSING PHI4 OOD"; exit 2; }

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" \
  "transformers==4.51.3" "accelerate>=0.34.0" "seqeval>=1.2.2" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "protobuf>=4.25.0"

DATA_DIR="/tmp/pii_v2_1_data"
MODEL_DIR="${OUTPUT_DIR}/model"
mkdir -p "${DATA_DIR}" "${MODEL_DIR}"

echo "[1/4] Building EN + Latin-script global-diversity PII & Secrets v2.1 dataset ..."
# Uses --mode multilingual with EN-heavy ratios + light Latin-script Wismut/Gretel/Qwen3 diversity
# (skipping Japanese CJK so 50K English Ettin BPE focuses on EN + global Latin names/addresses!)
python3 pii_secrets_guard/data_builder_v2.py \
  --out-dir "${DATA_DIR}" \
  --synth-v2-dir "${SYNTH_V2_DIR}" \
  --mode multilingual \
  --max-nemotron-en 50000 \
  --max-nemotron-ja 0 \
  --max-gretel-en 30000 \
  --max-gretel-multi 10000 \
  --max-wismut 12000 \
  --n-synth-secrets 22000 \
  --n-hard-negatives 14000 \
  --n-long-concat 8000 \
  --seed 42

# Filter Japanese rows out of train/val so EN BPE isn't wasted on CJK byte fallback
python3 - << 'PY'
import json
from pathlib import Path
for fn in ("train.jsonl", "val.jsonl"):
    p = Path("/tmp/pii_v2_1_data") / fn
    rows = [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]
    kept = [r for r in rows if r.get("language", "en") not in ("ja", "zh", "ko", "ar", "hi", "ru", "uk", "el")]
    with p.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[filter_latin] {fn}: {len(rows):,} -> {len(kept):,}", flush=True)
PY

cp "${DATA_DIR}/dataset_stats.json" "${OUTPUT_DIR}/dataset_stats.json"

echo "[2/4] Training tiny-en v2.1 via CrossTokSpanKD + Dual Penultimate Feature-KD ..."
python3 pii_secrets_guard/train_tiny_v2_1_crosstok_fkd.py \
  --base-model "jhu-clsp/ettin-encoder-32m" \
  --teacher-base "Tamarillo/pii-secrets-guard-base" \
  --teacher-small "Tamarillo/pii-secrets-guard-small" \
  --data-dir "${DATA_DIR}" \
  --output-dir "${MODEL_DIR}" \
  --max-length 2048 \
  --epochs 2.5 \
  --lr 5e-5 \
  --max-batch-size 32 \
  --max-tokens 16384 \
  --grad-accum 2 \
  --hn-weight 1.65 \
  --b-weight 1.15 \
  --w-ner 0.35 \
  --w-logit-kd 0.40 \
  --w-feat-kd 0.25 \
  --grad-checkpointing \
  --seed 42

echo "[3/4] Exporting FP32 / FP16 / Gather-INT8 ONNX with strict parity gates ..."
python3 pii_secrets_guard/export_onnx_v2.py --model-dir "${MODEL_DIR}" --threads 4

echo "[4/4] Head-to-head Evaluation: tiny-en v2.1 vs live tiny-en v2 across ALL 10 suites ..."
python3 pii_secrets_guard/eval_suite_v2.py \
  --data-dir "${DATA_DIR}" \
  --models \
    "tamarillo-pii-v2.1-tiny-en=${MODEL_DIR}@7999" \
    "tamarillo-pii-v2-tiny-en-live=Tamarillo/pii-secrets-guard-tiny-en@7999" \
  --limit-per-suite 500 \
  --out-json "${OUTPUT_DIR}/eval_tiny_v2_1_vs_v2.json"

rm -rf "${DATA_DIR}"
echo "[run_tiny_v2_1_fkd] COMPLETE!"
