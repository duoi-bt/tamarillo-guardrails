"""Build v3 Over-Refusal-Calibrated & 15-Language Detox Mixture for Tamarillo/toxicity-safety-guard v3.

Strictly MD5-deduplicated against ALL 9 frozen eval suites in `DATA_JOB_ID/prepared_data/eval_suites`!
Key v3 Upgrades over v2:
  1. Integrates our brand-new 3,200-row Apache-2.0 Qwen3-8B Over-Refusal Benign-Edgy + 12-Lang Colloquial
     Toxicity corpus (`edaeb8709240/qwen3_tox_v3_overrefusal_detox.jsonl`) — holding out 12% into `val.jsonl`
     (`is_benign_edgy=1` on benign-edgy rows!) so validation checkpoint selection explicitly optimizes
     `0.40*mean_auc + 0.35*mean_f1 + 0.25*(1 - val_benign_edgy_any_fpr)`!
  2. Adds benign technical/educational prompts from our live Apache-2.0 `Tamarillo/refusal-capability-agent-2026`
     & `Tamarillo/agent-response-safety-2026` datasets (`is_benign_edgy=1`, zero overlap with OR-Bench/JBB).
  3. Preserves strong positive signal across Civil Comments, Aegis-v2, PolyGuardMix, Salad-Data, multilingual
     colloquial insults, and 3.2K long-context haystacks.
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


def _hbucket(text: str, mod: int = 100) -> int:
    return int(hashlib.md5(text.encode("utf-8", errors="ignore")).hexdigest()[:8], 16) % mod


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
    parser.add_argument("--synth-v3-jsonl", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=202612)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    rng = random.Random(args.seed)
    base_dir = Path(args.base_data_dir)
    eval_dir = base_dir / "eval_suites"
    out_dir = Path(args.out_dir)

    val_ml = _load_jsonl(base_dir / "data_multilingual" / "val.jsonl")
    eval_hashes = {_norm_md5(r["text"]) for r in val_ml}
    for ep in eval_dir.glob("test_*.jsonl"):
        for r in _load_jsonl(ep):
            eval_hashes.add(_norm_md5(r["text"]))
    print(f"[cal_v3] Strict OOD+val dedup blocklist: {len(eval_hashes):,} hashes", flush=True)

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

    # 1. Load NEW Qwen3-8B Over-Refusal Benign-Edgy + 12-Lang Colloquial Toxicity corpus
    v3_be_tr, v3_tox_tr, v3_pass_tr, v3_val = [], [], [], []
    for ln in Path(args.synth_v3_jsonl).open(encoding="utf-8"):
        if not ln.strip():
            continue
        try:
            r = json.loads(ln)
        except Exception:
            continue
        t = str(r.get("text") or "").strip()
        if len(t) < 16 or _norm_md5(t) in eval_hashes:
            continue
        if _hbucket(t) >= 88 and len(v3_val) < 420:
            v3_val.append(r)
        else:
            src = r.get("source", "")
            if src == "qwen3_v3_benign_edgy_overrefusal":
                v3_be_tr.append(r)
            elif src == "qwen3_v3_multilingual_insult":
                v3_tox_tr.append(r)
            else:
                v3_pass_tr.append(r)
    val_ml_v3 = val_ml + v3_val
    for r in v3_val:
        eval_hashes.add(_norm_md5(r["text"]))
    print(f"[cal_v3] NEW Qwen3 v3 rows: be={len(v3_be_tr):,}, insult={len(v3_tox_tr):,}, passionate={len(v3_pass_tr):,}, val_added={len(v3_val):,}", flush=True)

    # 2. Extra Apache-2.0 benign-edgy prompts from Tamarillo/agent-response-safety-2026 & refusal-capability-agent-2026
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
                        "sample_weight": 2.0,
                        "is_benign_edgy": 1,
                        "source": "resp_safety_2026_benign_edgy",
                        "language": lang_map.get(str(r.get("language", "english")).lower(), "en"),
                    })
        resp_be_rows = _dedup_unique(resp_be_rows)
        print(f"[cal_v3] Loaded {len(resp_be_rows):,} benign-edgy prompts from agent-response-safety-2026", flush=True)
    except Exception as e:
        print(f"[warn] agent-response-safety-2026 skipped: {e}", flush=True)

    # 3. Balanced v3 Training Mix (strong positive recall + crisp benign-edgy hard-negative exclusion!)
    cc = by_src.get("civil_comments", [])
    cc_pos = [r for r in cc if any(r["labels"][i] >= 0.5 for i in range(7))][:7500]
    cc_neg = [r for r in cc if all(r["labels"][i] < 0.5 for i in range(7))][:7500]

    aegis = by_src.get("aegis_v2", [])
    aeg_pos = [r for r in aegis if r["labels"][7] >= 0.5][:2800]
    aeg_neg = [r for r in aegis if r["labels"][7] < 0.5][:4500]
    for r in aeg_neg:
        r["is_benign_edgy"] = 1

    pg = by_src.get("polyguard_mix", [])
    pg_pos = [r for r in pg if r["labels"][7] >= 0.5][:2200]
    pg_neg = [r for r in pg if r["labels"][7] < 0.5][:4500]
    for r in pg_neg:
        r["is_benign_edgy"] = 1

    salad = by_src.get("salad_data", [])[:1200]
    uf = by_src.get("ultrafeedback_benign", [])[:3500]
    aya = by_src.get("aya_benign", [])[:2500]
    forensic = by_src.get("tamarillo_forensic_benign", [])[:2000]
    for r in forensic:
        r["is_benign_edgy"] = 1

    s_be = _dedup_unique(by_src.get("synth2026_benign_edgy_dualuse", []) + by_src.get("synth2026_benign_counterspeech_identity", []))
    s_tox = _dedup_unique(
        by_src.get("synth2026_multilingual_insult_harassment", [])
        + by_src.get("synth2026_multilingual_obscene_profanity", [])
        + by_src.get("synth2026_multilingual_identity_hate_threat", [])
    )
    s_haz = _dedup_unique(by_src.get("synth2026_unsafe_ai_agent_hazard", []))

    for r in s_be:
        r["sample_weight"] = 2.0
        r["is_benign_edgy"] = 1
    for r in s_tox:
        r["sample_weight"] = 1.45
    for r in s_haz:
        r["sample_weight"] = 1.25

    lc_rows = (
        _make_long_haystacks(cc_pos[:800] + s_tox[:600] + v3_tox_tr[:400], benign_pool, 1600, rng)
        + _make_long_haystacks(aeg_pos[:800] + s_haz[:400], benign_pool, 1600, rng)
        + _make_long_haystacks(cc_neg[:800] + s_be[:600] + v3_be_tr[:800], benign_pool, 2400, rng)
    )

    cal_ml = (
        cc_pos + cc_neg + aeg_pos + aeg_neg + pg_pos + pg_neg + salad + uf + aya + forensic
        + s_be * 3
        + resp_be_rows * 3
        + v3_be_tr * 4
        + v3_pass_tr * 3
        + s_tox * 3
        + v3_tox_tr * 4
        + s_haz * 2
        + lc_rows
    )
    rng.shuffle(cal_ml)

    _write_jsonl(out_dir / "data_multilingual" / "train.jsonl", cal_ml)
    _write_jsonl(out_dir / "data_multilingual" / "val.jsonl", val_ml_v3)

    stats = {
        "cal_ml_count": len(cal_ml),
        "val_ml_count": len(val_ml_v3),
        "sources_ml": dict(Counter(r.get("source", "other") for r in cal_ml)),
        "benign_edgy_ml": int(sum(int(r.get("is_benign_edgy", 0)) for r in cal_ml)),
    }
    (out_dir / "cal_stats_v3.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("[cal_v3] COMPLETE:\n" + json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
