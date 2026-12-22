#!/usr/bin/env bash
set -euo pipefail

# 8-min Complete Eval: Frozen English OOD-6 + IELTS ESL FPR + Per-Language SemEval-2024 ML Breakdown
# across all 6 working models (tamarillo-small-multilingual, tiny-en v3, base-en v3, yaya36095, bibbbu, desklib)
TRAIN_JOB="${1:-752a74664da8}"
ML_SYNTH_JOB="${2:-c947156568d9}"

export HF_HOME=/tmp/hf
export HF_DATASETS_CACHE=/tmp/hf/datasets
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TORCH_COMPILE_DISABLE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="ai_text_forensics_guard"

OUTPUT_ROOT="$(dirname "${OUTPUT_DIR}")"
MODEL_DIR="${OUTPUT_ROOT}/${TRAIN_JOB}/model_small_multilingual"
ML_DIR="${OUTPUT_ROOT}/${ML_SYNTH_JOB}/multilingual_data"
RAID_CACHE="${OUTPUT_ROOT}/af4ba32d99d8/raid_cache"
FRONTIER_DIR="${OUTPUT_ROOT}/a45e8057fa4d"
SYNTH_V2_DIR="${OUTPUT_ROOT}/13f988595893"
EN_DATA_DIR="/tmp/forensics_en_eval"

mkdir -p "${OUTPUT_DIR}" "${EN_DATA_DIR}" /tmp/hf /tmp/hf/datasets
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "datasets==3.6.0" \
  "transformers==4.51.3" "accelerate>=0.34.0" "scikit-learn>=1.5.0" "scipy>=1.13.0" \
  "sentencepiece" "protobuf>=4.25.0"

echo "=== [1/2] Building Exact Frozen English OOD Splits (--eval-only) ==="
python3 ai_text_forensics_guard/data_builder_v2.py \
  --out-dir "${EN_DATA_DIR}" \
  --raid-cache-dir "${RAID_CACHE}" \
  --frontier-dir "${FRONTIER_DIR}" \
  --synth-v2-dir "${SYNTH_V2_DIR}" \
  --eval-only \
  --seed 42

echo "=== [2/2] Running Complete 6-Model Multilingual (Per-Source SemEval) + English OOD-6 & ESL FPR Eval ==="
MODEL_DIR="${MODEL_DIR}" ML_DIR="${ML_DIR}" EN_DATA_DIR="${EN_DATA_DIR}" OUTPUT_DIR="${OUTPUT_DIR}" python3 - << 'PY'
import json, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "ai_text_forensics_guard")
from eval_multilingual_forensics import UniversalDetector, _load_jsonl, _score_binary

ml_dir = Path(os.environ["ML_DIR"])
en_dir = Path(os.environ["EN_DATA_DIR"])
device = "cuda" if torch.cuda.is_available() else "cpu"

suites = {
    "ext_semeval2024_ml": _load_jsonl(ml_dir / "semeval2024_m4_multilingual_test.jsonl"),
    "ext_portuguese_ood": _load_jsonl(ml_dir / "portuguese_human_vs_ai_ood.jsonl"),
    "diag_phi4_ml_10lang": _load_jsonl(ml_dir / "phi4_multilingual_ood_2026.jsonl"),
}
for s in (
    "ood_raid_unseen_models",
    "ood_raid_unseen_domains",
    "ood_raid_unseen_attacks",
    "ood_raid_long_docs",
    "ood_dmitva",
    "ood_esl_human",
    "ood_humanizer_2026",
    "ood_frontier_2026",
):
    p = en_dir / f"test_{s}.jsonl"
    assert p.exists(), f"Missing {p}"
    suites[s] = _load_jsonl(p)

specs = [
    ("tamarillo-small-multilingual", os.environ["MODEL_DIR"]),
    ("tamarillo-tiny-en-v3", "Tamarillo/ai-text-forensics-guard-tiny-en"),
    ("tamarillo-base-en-v3", "Tamarillo/ai-text-forensics-guard-base-en"),
    ("yaya36095-xlmr", "yaya36095/xlm-roberta-text-detector"),
    ("bibbbu-xlmr", "bibbbu/multilingual-ai-human-detector_xlm-roberta-base"),
    ("desklib-v1.01", "desklib/ai-text-detector-v1.01"),
]

out = {"models": {}}
for name, path in specs:
    t0 = time.time()
    print(f"\n[eval_complete] === {name} ===", flush=True)
    det = UniversalDetector(name, path, device=device)
    m = {"path_or_id": path, "params_m": det.params_m, "max_len": det.max_len, "mode": det.mode, "suites": {}}
    for sname, rows in suites.items():
        texts = [str(r["text"]) for r in rows]
        y = np.array([int(r["label"]) for r in rows], dtype=np.int32)
        p = det.predict_probs(texts, batch_size=16)
        sc = _score_binary(y, p)
        if sname == "ext_semeval2024_ml":
            by_src = defaultdict(list)
            for i, r in enumerate(rows):
                by_src[str(r.get("source", "unk"))].append(i)
            sc["by_source"] = {k: _score_binary(y[idxs], p[idxs]) for k, idxs in sorted(by_src.items())}
        elif sname == "diag_phi4_ml_10lang":
            by_l = defaultdict(list)
            for i, r in enumerate(rows):
                by_l[str(r.get("lang", "unk"))].append(i)
            sc["by_lang"] = {l: _score_binary(y[idxs], p[idxs]) for l, idxs in sorted(by_l.items())}
            cln = [i for i, r in enumerate(rows) if r.get("attack") != "llm_humanizer_paraphrase"]
            hum = [i for i, r in enumerate(rows) if int(r["label"]) == 0 or r.get("attack") == "llm_humanizer_paraphrase"]
            sc["clean_only"] = _score_binary(y[cln], p[cln])
            sc["humanized_only"] = _score_binary(y[hum], p[hum])
        m["suites"][sname] = sc
        print(f"  {sname:26s}: auc={sc['roc_auc']} f1={sc['f1_050']} fpr={sc['fpr_050']} tpr@5%={sc['tpr_at_5fpr']}", flush=True)
    su = m["suites"]
    m["ext_ml2_mean_auc"] = round((su["ext_semeval2024_ml"]["roc_auc"] + su["ext_portuguese_ood"]["roc_auc"]) / 2.0, 5)
    m["ext_ml2_mean_f1"] = round((su["ext_semeval2024_ml"]["f1_050"] + su["ext_portuguese_ood"]["f1_050"]) / 2.0, 5)
    en6 = ["ood_raid_unseen_models", "ood_raid_unseen_domains", "ood_raid_unseen_attacks", "ood_raid_long_docs", "ood_dmitva", "ood_humanizer_2026"]
    m["en_ood6_mean_auc"] = round(sum(su[k]["roc_auc"] for k in en6) / len(en6), 5)
    m["en_ood6_mean_tpr5"] = round(sum(su[k]["tpr_at_5fpr"] for k in en6) / len(en6), 5)
    m["elapsed_sec"] = round(time.time() - t0, 1)
    out["models"][name] = m
    det.close()

Path(os.environ["OUTPUT_DIR"], "eval_multilingual_complete.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("\n[eval_complete] SAVED eval_multilingual_complete.json!", flush=True)
PY

rm -rf "${EN_DATA_DIR}"
echo "=== COMPLETE 6-MODEL MULTILINGUAL + ENGLISH EVAL DONE ==="
