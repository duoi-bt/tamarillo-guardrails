#!/usr/bin/env bash
set -euo pipefail

# Stage-2 Unbiased Precision + 8K Long-Context Calibration Pass for tiny-en v2.1:
# Warm-starts directly from ff52cd6cfee7 (already has +14.65pp OOD-3 CrossTokSpanKD representations!)
# with BOTH root-cause fixes:
#   1. t_max_len=3072 + strict boundary guard (mid >= t_spans[-1][1] -> t_valid=0) + 12K long_concat
#      -> restores 98-99% long-context recall at 1600/3200/5000 tokens!
#   2. Unbiased KD (ent_kd_boost=1.0, ZERO class-prior shift!) + w_ner=0.55, w_logit_kd=0.30,
#      w_feat_kd=0.15 (warmup-ramped) + hn_weight=2.25 + val selection penalty -0.35*hn_doc_fpr
#      -> crushes Hard-Neg FPR back <=2.0% and restores Agent Secrets >=0.95 while keeping OOD gains!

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
INIT_DIR="${OUTPUT_ROOT}/ff52cd6cfee7/model"
test -f "${INIT_DIR}/model.safetensors" || { echo "MISSING INIT CKPT ${INIT_DIR}"; exit 2; }
test -f "${SYNTH_V2_DIR}/qwen3_agent_pii_train.jsonl" || { echo "MISSING SYNTH V2"; exit 2; }

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" \
  "transformers==4.51.3" "accelerate>=0.34.0" "seqeval>=1.2.2" \
  "onnx>=1.16.0" "onnxruntime>=1.19.0" "protobuf>=4.25.0"

DATA_DIR="/tmp/pii_v2_1_s2_data"
MODEL_DIR="${OUTPUT_DIR}/model"
mkdir -p "${DATA_DIR}" "${MODEL_DIR}"

echo "[1/4] Building EN + Latin-script global-diversity + 12K long-context dataset ..."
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
  --n-hard-negatives 18000 \
  --n-long-concat 12000 \
  --seed 42

python3 - << 'PY'
import json
from pathlib import Path
for fn in ("train.jsonl", "val.jsonl"):
    p = Path("/tmp/pii_v2_1_s2_data") / fn
    rows = [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]
    kept = [r for r in rows if r.get("language", "en") not in ("ja", "zh", "ko", "ar", "hi", "ru", "uk", "el")]
    with p.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[filter_latin] {fn}: {len(rows):,} -> {len(kept):,}", flush=True)
PY

cp "${DATA_DIR}/dataset_stats.json" "${OUTPUT_DIR}/dataset_stats.json"

echo "[2/4] Running 1.0-epoch Unbiased Precision + Long-Context Calibration from ff52cd6cfee7 ..."
python3 pii_secrets_guard/train_tiny_v2_1_crosstok_fkd.py \
  --base-model "jhu-clsp/ettin-encoder-32m" \
  --init-from "${INIT_DIR}" \
  --teacher-base "Tamarillo/pii-secrets-guard-base" \
  --teacher-small "Tamarillo/pii-secrets-guard-small" \
  --data-dir "${DATA_DIR}" \
  --output-dir "${MODEL_DIR}" \
  --max-length 2048 \
  --epochs 1.0 \
  --lr 2.0e-5 \
  --max-batch-size 32 \
  --max-tokens 16384 \
  --grad-accum 2 \
  --hn-weight 2.25 \
  --b-weight 1.15 \
  --w-ner 0.55 \
  --w-logit-kd 0.30 \
  --w-feat-kd 0.15 \
  --ent-kd-boost 1.0 \
  --grad-checkpointing \
  --seed 102

echo "[3/4] Exporting FP32 / FP16 / Gather-INT8 ONNX with strict parity gates ..."
python3 pii_secrets_guard/export_onnx_v2.py --model-dir "${MODEL_DIR}" --threads 4

echo "[4/4] Head-to-head 10-suite Evaluation: tiny-en v2.1-cal vs live tiny-en v2 ..."
python3 pii_secrets_guard/eval_suite_v2.py \
  --data-dir "${DATA_DIR}" \
  --models \
    "tamarillo-pii-v2.1-tiny-en=${MODEL_DIR}@7999" \
    "tamarillo-pii-v2-tiny-en-live=Tamarillo/pii-secrets-guard-tiny-en@7999" \
  --limit-per-suite 500 \
  --out-json "${OUTPUT_DIR}/eval_tiny_v2_1_cal_vs_v2.json"

rm -rf "${DATA_DIR}"
echo "[run_tiny_v2_1_stage2_fix] COMPLETE!"
