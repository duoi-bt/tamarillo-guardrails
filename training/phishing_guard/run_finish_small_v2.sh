#!/usr/bin/env bash
set -euo pipefail

# 5-min Finish Job: Parity-gated ONNX Export + Frozen 5-Suite Zero-Touch OOD Eval
# on already-converged Tamarillo/phishing-guard-small v2 checkpoint (d7f5df19fd22)!
SRC_JOB="${1:-d7f5df19fd22}"
SYNTH_DATA_JOB="${2:-fc5b3f35f7c1}"
OOD_CLEAN_JOB="${3:-603412898a59}"

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TORCH_COMPILE_DISABLE=1
export TOKENIZERS_PARALLELISM=true

OUT_ROOT="$(dirname "${OUTPUT_DIR}")"
SRC_MODEL="${OUT_ROOT}/${SRC_JOB}/model"
DATA_DIR="${OUT_ROOT}/${SYNTH_DATA_JOB}/phishing_data"
OOD_CLEAN_DIR="${OUT_ROOT}/${OOD_CLEAN_JOB}/ood_clean"
MODEL_OUT="${OUTPUT_DIR}/model"
mkdir -p "${OUTPUT_DIR}" "${MODEL_OUT}" /tmp/hf

trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

cp -a "${SRC_MODEL}/." "${MODEL_OUT}/"
rm -rf "${MODEL_OUT}/onnx"

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "transformers==4.51.3" \
  "safetensors" "sentencepiece" "protobuf" \
  "scikit-learn" "scipy" "onnx>=1.16.0" "onnxruntime>=1.19.0" "onnxconverter-common>=1.14.0"

echo "=== [1/2] Exporting 3/3 Parity-Gated ONNX + 4-Thread CPU Latency ==="
python3 phishing_guard/export_onnx_v2.py \
  --model-dir "${MODEL_OUT}" \
  --val-jsonl "${DATA_DIR}/val_all.jsonl" \
  --long-jsonl "${OOD_CLEAN_DIR}/ood_long_context_tail.jsonl" \
  --threads 4

echo "=== [2/2] Frozen 5-Suite Zero-Touch OOD Eval (small v2 vs live small v1) ==="
MODEL_OUT="${MODEL_OUT}" OOD_CLEAN_DIR="${OOD_CLEAN_DIR}" OUTPUT_DIR="${OUTPUT_DIR}" python3 - << 'PY'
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
out["models"]["tamarillo-phishing-small-v2"] = score_model(os.environ["MODEL_OUT"], "binary", suites, dev, bs=32)
out["models"]["tamarillo-phishing-small-v1-live"] = score_model("Tamarillo/phishing-guard-small", "binary", suites, dev, bs=32)
Path(os.environ["OUTPUT_DIR"], "eval_small_v2_vs_v1.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("[phish_small_v2_finish] Saved eval_small_v2_vs_v1.json!", flush=True)
PY
echo "=== PHISHING-GUARD SMALL V2 FINISH COMPLETE! ==="
