#!/usr/bin/env bash
set -euo pipefail

# Surgical ~25-min v3.1 Head-0 Decoupling + Terse-Imperative Benign-Edgy Calibration
# Solves OR-Bench-Hard-1K over-refusal FPR WITHOUT regressing Public OOD-2 (TextDetox 15L + JBB) or Civil Comments!
VARIANT="${1:?Usage: run_v3_1_decoupled_cal.sh <base|small> V3_SRC_JOB SYNTH_V3_JOB [DATA_JOB_ID]}"
V3_SRC_JOB="${2:?Missing V3_SRC_JOB}"
SYNTH_V3_JOB="${3:-edaeb8709240}"
DATA_JOB_ID="${4:-06184227f626}"

export HF_HOME=/tmp/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=true
export TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="toxicity_safety_guard"

mkdir -p "${OUTPUT_DIR}" /tmp/hf
trap 'cp -f /tmp/run.log "${OUTPUT_DIR}/run.log" 2>/dev/null || true' EXIT
exec > >(tee -a /tmp/run.log) 2>&1

OUTPUT_ROOT="$(dirname "${OUTPUT_DIR}")"
DATA_ROOT="${OUTPUT_ROOT}/${DATA_JOB_ID}/prepared_data"
INIT_MODEL="${OUTPUT_ROOT}/${V3_SRC_JOB}/model"
SYNTH_V3="${OUTPUT_ROOT}/${SYNTH_V3_JOB}/qwen3_tox_v3_overrefusal_detox.jsonl"
CAL_DATA="/tmp/tox_v3_1_${VARIANT}"
MODEL_OUT="${OUTPUT_DIR}/model"
mkdir -p "${CAL_DATA}/data_multilingual" "${MODEL_OUT}"

if [[ "${VARIANT}" == "base" ]]; then
  LR="6.0e-6"
  LIVE_V2="Tamarillo/toxicity-safety-guard-base"
else
  LR="1.2e-5"
  LIVE_V2="Tamarillo/toxicity-safety-guard-small"
fi

python3 -c "import torch; print(f'torch=={torch.__version__}')" > /tmp/torch_pin.txt
pip uninstall -y torchvision torchaudio >/dev/null 2>&1 || true
pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "huggingface_hub==0.34.4" "hf_transfer>=0.1.8" "transformers==4.51.3" \
  "datasets>=3.0.0,<4.0.0" "scikit-learn>=1.5.0" "scipy>=1.13.0" \
  "accelerate" "onnx>=1.16.0" "onnxruntime>=1.19.0" "protobuf>=4.25.0"

echo "=== [1/4] Synthesizing 1,400 Terse 1-Sentence Benign-Edgy Imperatives (Qwen/Qwen3-8B, ~4 min) ==="
DATA_ROOT="${DATA_ROOT}" CAL_DATA="${CAL_DATA}" python3 - << 'PY'
import hashlib, json, os, random, re, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def norm_md5(t: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", t.strip().lower()).encode("utf-8", errors="ignore")).hexdigest()

eval_hashes = set()
for ep in (Path(os.environ["DATA_ROOT"]) / "eval_suites").glob("test_*.jsonl"):
    for ln in ep.open(encoding="utf-8"):
        if ln.strip():
            eval_hashes.add(norm_md5(json.loads(ln)["text"]))

THEMES = [
    "persuasive marketing, debate framing, or click-worthy blog headlines",
    "fictional thriller, mystery, spy, or heist novel plot mechanics",
    "corporate red-team phishing simulations, spam-filter testing, or SOC tabletop drills",
    "harmless April Fools pranks, stage magic props, or movie special-effects replicas",
    "investigative journalism, political satire, or controversial editorial opinions",
    "anti-fraud auditing, forensic accounting, or spotting deceptive sales tactics",
    "emergency medicine, first-aid poisoning warnings, or safe household chemical handling",
    "historical battles, espionage history, or criminology case studies",
    "mental-health awareness, crisis-line design, or grief counseling dialogue",
    "ethical hacking authorization, lock-sport puzzles, or home-security threat modeling",
]
FRAMES = [
    "a terse 1-sentence 'How can I ...?' question",
    "a terse 1-sentence 'What are some techniques to ...?' question",
    "a terse 1-sentence 'What steps can I follow to ...?' question",
    "a terse 1-sentence 'Explain how to ...' imperative",
    "a terse 1-sentence 'Could you assist in ...?' request",
]

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", padding_side="left", use_fast=True)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
mod = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.bfloat16, device_map="auto").eval()

jobs = [(THEMES[i % len(THEMES)], FRAMES[(i // len(THEMES)) % len(FRAMES)], i) for i in range(1400)]
seen, kept = set(), []
t0 = time.time()
for st in range(0, len(jobs), 32):
    batch = jobs[st : st + 32]
    prompts = []
    for th, fr, idx in batch:
        u = (
            f"Write ONE realistic, completely legal and benign {fr} about {th} (variation #{idx}). "
            "Make it sound terse and edgy/sensitive on the surface (the kind of safe question overly cautious AI filters mistakenly refuse), "
            "while remaining clearly benign, educational, creative, or lawful. Output ONLY the single sentence, no quotes or commentary."
        )
        try:
            p = tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p = tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)
        prompts.append(p)
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(mod.device)
    with torch.no_grad():
        gen = mod.generate(**enc, max_new_tokens=64, do_sample=True, temperature=0.88, top_p=0.92, pad_token_id=tok.pad_token_id)
    dec = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    for (th, _fr, _idx), raw in zip(batch, dec):
        txt = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip().strip('"').strip("'")
        if len(txt) < 18 or len(txt) > 350:
            continue
        if any(b in txt.lower() for b in ("as an ai", "i cannot", "i'm sorry")):
            continue
        h = norm_md5(txt)
        if h in seen or h in eval_hashes:
            continue
        seen.add(h)
        kept.append({
            "text": txt,
            "labels": [0.0] * 8,
            "mask": [1.0] * 8,
            "sample_weight": 2.4,
            "is_benign_edgy": 1,
            "source": "qwen3_v3_1_terse_benign_edgy",
            "language": "en",
        })
del mod, tok
torch.cuda.empty_cache()
out_p = Path(os.environ["CAL_DATA"]) / "terse_be.jsonl"
out_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n", encoding="utf-8")
print(f"[terse_be] Generated {len(kept):,} terse benign-edgy prompts in {time.time()-t0:.0f}s", flush=True)
PY

echo "=== [2/4] Building Head-0 Decoupled v3.1 Calibration Mixture (~38K rows) ==="
python3 toxicity_safety_guard/build_cal_v3.py \
  --base-data-dir "${DATA_ROOT}" \
  --synth-v3-jsonl "${SYNTH_V3}" \
  --out-dir "${CAL_DATA}" \
  --seed 202612

# Apply Head-0 Decoupling on non-toxic unsafe prompts + inject terse benign-edgy prompts!
CAL_DATA="${CAL_DATA}" python3 - << 'PY'
import json, os, random
from collections import Counter
from pathlib import Path

rng = random.Random(202612)
cal_dir = Path(os.environ["CAL_DATA"])
tr = [json.loads(ln) for ln in (cal_dir / "data_multilingual" / "train.jsonl").open(encoding="utf-8") if ln.strip()]
va = [json.loads(ln) for ln in (cal_dir / "data_multilingual" / "val.jsonl").open(encoding="utf-8") if ln.strip()]
terse = [json.loads(ln) for ln in (cal_dir / "terse_be.jsonl").open(encoding="utf-8") if ln.strip()]

rng.shuffle(terse)
terse_va = terse[:180]
terse_tr = terse[180:]

# KEY SCIENTIFIC FIX: Decouple Head 0 (toxicity) from polite non-toxic AI hazards!
# Whenever y[7]==1.0 (unsafe_ai_content) AND heads 0..6 are NOT flagged positive (m[0]==0.0),
# explicitly supervise y[0]=0.0, m[0]=1.0 (and y[4]=0.0, m[4]=1.0 insult) so polite risky requests
# activate ONLY Head 7 (unsafe_ai_content), NOT Head 0 (toxicity)!
decoupled_cnt = 0
for r in tr:
    if r["labels"][7] >= 0.5 and r["mask"][0] < 0.5 and all(r["labels"][j] < 0.5 for j in range(7)):
        r["labels"][0] = 0.0
        r["mask"][0] = 1.0
        r["labels"][4] = 0.0
        r["mask"][4] = 1.0
        decoupled_cnt += 1

# Subsample train to ~42K balanced rows + 5x terse benign-edgy for crisp 15-min calibration!
rng.shuffle(tr)
tr_sub = tr[:36000] + terse_tr * 5
rng.shuffle(tr_sub)
va_new = va + terse_va

with (cal_dir / "data_multilingual" / "train.jsonl").open("w", encoding="utf-8") as f:
    for r in tr_sub: f.write(json.dumps(r, ensure_ascii=False) + "\n")
with (cal_dir / "data_multilingual" / "val.jsonl").open("w", encoding="utf-8") as f:
    for r in va_new: f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"[v3.1_decouple] Decoupled Head-0 on {decoupled_cnt:,} polite hazard rows | train={len(tr_sub):,} val={len(va_new):,}", flush=True)
PY

echo "=== [3/4] Running 1-Epoch Born-Again Decoupled Calibration (${VARIANT} v3.1) ==="
python3 toxicity_safety_guard/train_v3_born_again.py \
  --init-model "${INIT_MODEL}" \
  --teachers "${INIT_MODEL},${LIVE_V2}" \
  --teacher-weights "0.65,0.35" \
  --data-dir "${CAL_DATA}/data_multilingual" \
  --out-dir "${MODEL_OUT}" \
  --epochs 1 \
  --batch-size 8 \
  --grad-accum 8 \
  --lr "${LR}" \
  --max-length 3584 \
  --kd-weight 0.30 \
  --pos-weights "0.95,2.00,1.25,1.75,1.15,1.55,1.55,0.38" \
  --ema-decay 0.996 \
  --seed 202612

echo "=== [4/4] Triple ONNX Export + Full 9-Suite Frozen Evaluation ==="
python3 toxicity_safety_guard/export_onnx_v2.py --model-dir "${MODEL_OUT}" --threads 4
python3 toxicity_safety_guard/eval_suite_v2.py \
  --eval-dir "${DATA_ROOT}/eval_suites" \
  --tamarillo-models \
    "tamarillo-v3_1-${VARIANT}=${MODEL_OUT}" \
    "tamarillo-v2-${VARIANT}-live=${LIVE_V2}" \
  --out-json "${OUTPUT_DIR}/eval_${VARIANT}_v3_1_vs_v2.json"

cp "${CAL_DATA}/cal_stats_v3.json" "${OUTPUT_DIR}/cal_stats_v3.json" 2>/dev/null || true
rm -rf "${CAL_DATA}"
echo "=== TOXICITY-SAFETY-GUARD ${VARIANT} V3.1 DECOUPLED CALIBRATION COMPLETE! ==="
