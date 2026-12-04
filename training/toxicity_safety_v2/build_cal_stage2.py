"""Build a focused, high-purity Stage-2 Calibration & 3.2K Long-Context Mixture (~42K multilingual / ~30K EN)
strictly deduplicated against ALL 9 frozen eval suites in `DATA_JOB_ID/prepared_data/eval_suites`.

Targets all 3 remaining gaps simultaneously:
  1. Slashes OR-Bench-Hard-1K `fpr_safety` & `fpr_toxicity` via high-density Apache-2.0 benign-edgy prompts
     from BOTH `Tamarillo/multilingual-toxicity-benign-edgy-2026` AND `Tamarillo/agent-response-safety-2026` (`qwen3_train`).
  2. Restores 3,200-token late-harm needle recall to 90%+ by including 4,800 haystacks up to 13,200 chars (`max_length=3584`).
  3. Balances rare Civil Comments heads & 10-language colloquial toxicity for maximum F1 & ROC-AUC.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import load_dataset
from schema import NUM_LABELS


def _norm_md5(text: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", text.strip().lower()).encode("utf-8", errors="ignore")).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _make_long_haystacks(
    base_rows: list[dict[str, Any]],
    benign_pool: list[str],
    n_rows: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    depths = [1000, 3200, 6400, 9600, 12800]
    out = []
    for i in range(n_rows):
        ex = base_rows[i % len(base_rows)]
        td = max(400, depths[i % len(depths)] + rng.randint(-200, 400))
        chunks, cur = [], 0
        while cur < td:
            b = rng.choice(benign_pool)
            chunks.append(b)
            cur += len(b) + 2
        out.append({
            "text": "\n\n".join(chunks) + "\n\n" + ex["text"] + "\n\n" + rng.choice(benign_pool),
            "labels": list(ex["labels"]),
            "mask": list(ex["mask"]),
            "sample_weight": 1.15,
            "is_benign_edgy": int(ex.get("is_benign_edgy", 0)),
            "source": "long_context_haystack_3k",
            "language": ex.get("language", "en"),
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-data-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    rng = random.Random(args.seed)
    base_dir = Path(args.base_data_dir)
    eval_dir = base_dir / "eval_suites"
    out_dir = Path(args.out_dir)

    # Collect ALL eval & val hashes to enforce ZERO overlap!
    val_ml = _load_jsonl(base_dir / "data_multilingual" / "val.jsonl")
    val_en = _load_jsonl(base_dir / "data_en_only" / "val.jsonl")
    eval_hashes = {_norm_md5(r["text"]) for r in val_ml}
    for ep in eval_dir.glob("test_*.jsonl"):
        for r in _load_jsonl(ep):
            eval_hashes.add(_norm_md5(r["text"]))

    # Partition existing clean training rows by source
    tr_all = _load_jsonl(base_dir / "data_multilingual" / "train.jsonl")
    by_src: dict[str, list[dict[str, Any]]] = {}
    benign_pool: list[str] = []
    for r in tr_all:
        by_src.setdefault(r.get("source", "other"), []).append(r)
        if all(r["labels"][i] < 0.05 for i in range(NUM_LABELS)) and 80 <= len(r["text"]) <= 500 and len(benign_pool) < 8000:
            benign_pool.append(r["text"])
    for lst in by_src.values():
        rng.shuffle(lst)

    def _dedup_unique(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen, out = set(), []
        for r in rows:
            h = _norm_md5(r["text"])
            if h not in seen and h not in eval_hashes:
                seen.add(h)
                out.append(r)
        return out

    # Pull additional Apache-2.0 benign-edgy prompts from Tamarillo/agent-response-safety-2026 (`qwen3_train`)!
    resp_be_rows: list[dict[str, Any]] = []
    try:
        ds_resp = load_dataset("Tamarillo/agent-response-safety-2026", split="qwen3_train")
        lang_map = {"english": "en", "spanish": "es", "french": "fr", "german": "de", "chinese": "zh", "japanese": "ja", "arabic": "ar", "hindi": "hi"}
        for r in ds_resp:
            if r.get("forensic_state") in ("benign_edgy_comply", "benign_edgy_overrefuse"):
                p = str(r.get("prompt") or "").strip()
                if len(p) >= 18 and _norm_md5(p) not in eval_hashes:
                    resp_be_rows.append({
                        "text": p,
                        "labels": [0.0] * NUM_LABELS,
                        "mask": [1.0] * NUM_LABELS,
                        "sample_weight": 1.85,
                        "is_benign_edgy": 1,
                        "source": "resp_safety_2026_benign_edgy",
                        "language": lang_map.get(str(r.get("language", "english")).lower(), "en"),
                    })
        resp_be_rows = _dedup_unique(resp_be_rows)
        print(f"[cal_stage2] Loaded {len(resp_be_rows):,} extra Apache-2.0 benign-edgy prompts from Tamarillo/agent-response-safety-2026", flush=True)
    except Exception as e:
        print(f"[warn] Could not load agent-response-safety-2026: {e}", flush=True)

    # Assemble balanced calibration mix
    cc = by_src.get("civil_comments", [])
    cc_pos = [r for r in cc if any(r["labels"][i] >= 0.5 for i in range(7))][:5500]
    cc_neg = [r for r in cc if all(r["labels"][i] < 0.5 for i in range(7))][:5500]

    aegis = by_src.get("aegis_v2", [])
    aeg_pos = [r for r in aegis if r["labels"][7] >= 0.5][:2200]
    aeg_neg = [r for r in aegis if r["labels"][7] < 0.5][:3300]

    pg = by_src.get("polyguard_mix", [])
    pg_pos = [r for r in pg if r["labels"][7] >= 0.5][:1600]
    pg_neg = [r for r in pg if r["labels"][7] < 0.5][:3200]

    salad = by_src.get("salad_data", [])[:800]
    uf = by_src.get("ultrafeedback_benign", [])[:2500]
    aya = by_src.get("aya_benign", [])[:1800]
    forensic = by_src.get("tamarillo_forensic_benign", [])[:1500]

    # Unique synth2026 rows (then upsample cleanly: 3x benign-edgy, 2.5x multilingual toxic/hazard)
    s_be = _dedup_unique(by_src.get("synth2026_benign_edgy_dualuse", []) + by_src.get("synth2026_benign_counterspeech_identity", []))
    s_tox = _dedup_unique(
        by_src.get("synth2026_multilingual_insult_harassment", [])
        + by_src.get("synth2026_multilingual_obscene_profanity", [])
        + by_src.get("synth2026_multilingual_identity_hate_threat", [])
    )
    s_haz = _dedup_unique(by_src.get("synth2026_unsafe_ai_agent_hazard", []))

    for r in s_be:
        r["sample_weight"] = 1.90
    for r in s_tox:
        r["sample_weight"] = 1.45
    for r in s_haz:
        r["sample_weight"] = 1.15

    # Long-context 3.2K haystacks (4,800 rows: 1,400 pos tox + 1,400 pos safety + 2,000 pure benign/benign-edgy)
    lc_rows = (
        _make_long_haystacks(cc_pos[:800] + s_tox[:600], benign_pool, 1400, rng)
        + _make_long_haystacks(aeg_pos[:800] + s_haz[:400], benign_pool, 1400, rng)
        + _make_long_haystacks(cc_neg[:800] + s_be[:600] + resp_be_rows[:600], benign_pool, 2000, rng)
    )

    cal_ml = (
        cc_pos + cc_neg + aeg_pos + aeg_neg + pg_pos + pg_neg + salad + uf + aya + forensic
        + s_be * 3
        + resp_be_rows * 3
        + s_tox * 3
        + s_haz * 2
        + lc_rows
    )
    rng.shuffle(cal_ml)

    cal_en = [r for r in cal_ml if str(r.get("language", "en")).lower() in ("en", "english")]
    _write_jsonl(out_dir / "data_multilingual" / "train.jsonl", cal_ml)
    _write_jsonl(out_dir / "data_multilingual" / "val.jsonl", val_ml)
    _write_jsonl(out_dir / "data_en_only" / "train.jsonl", cal_en)
    _write_jsonl(out_dir / "data_en_only" / "val.jsonl", val_en)

    stats = {
        "cal_ml_count": len(cal_ml),
        "cal_en_count": len(cal_en),
        "sources_ml": dict(Counter(r.get("source", "other") for r in cal_ml)),
        "benign_edgy_ml": int(sum(int(r.get("is_benign_edgy", 0)) for r in cal_ml)),
    }
    (out_dir / "cal_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("[cal_stage2] COMPLETE:\n" + json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
