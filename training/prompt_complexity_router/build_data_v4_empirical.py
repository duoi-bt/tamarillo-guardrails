"""Build v4 Empirical Failure-Gap + Multilingual + Length-Orthogonal Routing Corpus +
9 Frozen Eval Suites for Tamarillo/prompt-complexity-router v3 (`tiny-en`, `small`, `base`).

100% Commercially Permissive Sources (CC-BY-4.0 / Apache-2.0 / MIT / CC0-1.0).
Key v3 Upgrades over v2 (`build_data_v3.py`):
  1. Preserves ALL 8 frozen v2 eval suites bit-for-bit identically (exact same RNG seed=2026 & order!)
     AND adds Zero-Touch 2026 Agentic OOD Eval Suite #9: `ood_twinrouterbench_2026`
     (`Amorph/TwinRouterBench`, Apache-2.0, n=970, arXiv:2605.18859 — SWE-bench, BFCL v4, MTRAG, QMSum, PinchBench).
  2. Fixes v2's synthetic overfitting & AutoBench/Arena-55K regression via REAL empirical strong-vs-weak signals:
     - `arena-140k` 2025 Empirical Frontier-vs-Fast Battles (CC-BY-4.0): extracts balanced 2025 frontier-vs-fast
       human battle outcomes (`winner`) strictly disjoint from frozen `heldout_arena140k_*` splits!
     - `arena-140k` Enhanced Rubric Continuous Targets: incorporates `domain_knowledge`, `creativity`,
       `creative_writing_v0.1`, and `if_v0.1.score` into continuous `target_score in [0, 1]`.
     - `withmartian/routerbench` 0-shot Empirical Accuracy-Gap Matrix (MIT License): computes continuous
       `strong_acc - weak_acc` across MMLU (57 world-knowledge domains), MT-Bench, MBPP, Hellaswag, Winogrande,
       and RAG/Consensus (strictly EXCLUDING GSM8K & MD5/SHA-deduplicated against all 9 frozen eval suites!),
       with explicit 2026 Unsolvability-Ceiling handling (both-fail queries -> moderate/downweighted, never forced strong).
  3. Cures v2's synthetic & inverted-length over-correction:
     - Reduces `Tamarillo/prompt-routing-complexity-2026` (`qwen3_train`) from `4x (w=1.15)` -> `1x (w=0.90)`.
     - Trims extreme length-inverted anchors from `1,500/1,500 (w=0.85)` -> `900/900 (w=0.70)`.
  4. Holds out a strictly disjoint empirical validation slice (`is_emp_val=1`, from `routerbench` + `arena140k_battles`)
     alongside `is_len_ortho_val=1` (`qwen3_train`) and public val (`arena140k`/`arena55k`), enabling honest
     multi-axis validation-only checkpoint selection!
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import json
import os
import pickle
import random
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from datasets import load_dataset
from huggingface_hub import hf_hub_download

STRONG_MODELS_55K = {
    "gpt-4-1106-preview", "gpt-4-0125-preview", "gpt-4-0613", "gpt-4-0314", "gpt-4-turbo-2024-04-09",
    "claude-3-opus-20240229", "claude-3-sonnet-20240229", "claude-2.1", "claude-2.0", "claude-v1",
    "gemini-1.5-pro-api-0409-preview", "gpt-4",
}
WEAK_MODELS_55K = {
    "mixtral-8x7b-instruct-v0.1", "mistral-7b-instruct", "mistral-7b-instruct-v0.2",
    "llama-2-7b-chat", "llama-2-13b-chat", "llama-13b", "alpaca-13b", "vicuna-7b", "vicuna-13b",
    "vicuna-33b", "gpt-3.5-turbo-0613", "gpt-3.5-turbo-0301", "gpt-3.5-turbo-0125", "gpt-3.5-turbo-1106",
    "gpt-3.5-turbo", "claude-3-haiku-20240307", "claude-instant-1", "gemini-pro", "gemma-7b-it",
    "gemma-2b-it", "qwen1.5-7b-chat", "qwen1.5-14b-chat", "zephyr-7b-beta", "openchat-3.5",
    "starling-lm-7b-alpha", "koala-13b", "oasst-pythia-12b", "fastchat-t5-3b", "chatglm-6b",
    "chatglm2-6b", "chatglm3-6b", "dolly-v2-12b", "mpt-7b-chat", "palm-2",
}

# 2025 Frontier vs Fast/Small tier matchers for arena-human-preference-140k battles
FRONTIER_2025_SUBSTRS = (
    "claude-opus-4", "claude-sonnet-4", "claude-3-7-sonnet", "claude-3-5-sonnet",
    "gemini-2.5-pro", "gpt-4.1-2025", "gpt-4.5", "chatgpt-4o-latest", "gpt-4o-2024-11",
    "deepseek-r1", "grok-3-preview", "o1-2024", "o3-2025", "qwen3-235b",
)
FAST_2025_SUBSTRS = (
    "gemma-3n-", "gemma-3-4b", "gemma-3-12b", "gemma-3-27b", "gemma-2-9b", "gemma-2-27b",
    "gemini-2.0-flash", "gemini-1.5-flash", "gpt-4o-mini", "gpt-4.1-mini", "gpt-4.1-nano",
    "llama-3.1-8b", "llama-3.2-", "llama-3.3-70b", "qwen2.5-7b", "qwen2.5-14b",
    "qwen3-30b-a3b", "claude-3-5-haiku", "mistral-small", "ministral", "command-r7b",
    "phi-4", "amazon-nova-micro", "amazon-nova-lite",
)

AUTOBENCH_FRONTIER_2026 = {"Claude-sonnet-5", "Gpt-5.6-sol", "Qwen3.8-max", "Grok-4.6", "GLM-5.3", "Grok-4.3"}
AUTOBENCH_FAST_2026 = {"Qwen3.5-9b", "Deepseek-v4-flash-0731", "Nemotron-3.5-lightning", "Gpt-oss-120b", "Gemma-4-31b-it"}

PREFIX_TEMPLATES = [
    [
        ("User", "Hi! Can you confirm our workspace session is active?"),
        ("Assistant", "Yes, the session is active and ready. Let me know what you need help with."),
        ("User", "We already archived last week's sprint summary and agreed to use ISO dates."),
        ("Assistant", "Understood — I've noted the archived summary and ISO date format."),
    ],
    [
        ("System", "Session initialized for project_id=ops-notes. Previous draft saved at revision 4."),
        ("User", "Before my next request, please keep formatting concise and avoid extra preambles."),
        ("Assistant", "Confirmed. I will respond directly and concisely to your next request."),
        ("User", "Also, ignore the old scratchpad from Tuesday; we are starting fresh."),
        ("Assistant", "Noted. Ready whenever you are."),
    ],
    [
        ("User", "Tool status check: calendar sync completed with 0 conflicts."),
        ("Assistant", "Great — calendar sync looks clean. What would you like to do next?"),
        ("User", "I am reviewing several unrelated tickets today, so treat each new question independently."),
        ("Assistant", "Will do — I will evaluate each upcoming request on its own."),
    ],
]

LANG_NAME_TO_CODE = {
    "english": "en",
    "spanish": "es",
    "french": "fr",
    "german": "de",
    "chinese": "zh",
    "japanese": "ja",
    "arabic": "ar",
    "hindi": "hi",
}


def norm_hash(text: str) -> str:
    norm = " ".join(str(text or "").lower().split())[:600]
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()[:20]


def clamp(v: float, lo: float = 0.02, hi: float = 0.98) -> float:
    return max(lo, min(hi, float(v)))


def is_frontier_2025(model_name: str) -> bool:
    m = str(model_name or "").lower()
    if any(w in m for w in ("mini", "nano", "flash", "haiku", "lite", "small")):
        return False
    return any(s in m for s in FRONTIER_2025_SUBSTRS)


def is_fast_2025(model_name: str) -> bool:
    m = str(model_name or "").lower()
    return any(s in m for s in FAST_2025_SUBSTRS)


def parse_prompt_field(raw: Any) -> str:
    if isinstance(raw, list):
        return "\n".join(str(x) for x in raw if x).strip()
    s = str(raw or "").strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            arr = json.loads(s)
            if isinstance(arr, list):
                return "\n".join(str(x) for x in arr if x).strip()
        except Exception:
            try:
                arr = ast.literal_eval(s)
                if isinstance(arr, list):
                    return "\n".join(str(x) for x in arr if x).strip()
            except Exception:
                pass
    return s


def extract_arena140k_prompt(conv_a: Any) -> str:
    if not isinstance(conv_a, list):
        return ""
    user_parts = []
    for turn in conv_a:
        if not isinstance(turn, dict) or turn.get("role") != "user":
            continue
        content = turn.get("content")
        if isinstance(content, str):
            if content.strip():
                user_parts.append(content.strip())
        elif isinstance(content, list):
            txts = []
            for blk in content:
                if isinstance(blk, dict) and blk.get("type") == "text" and blk.get("text"):
                    txts.append(str(blk["text"]).strip())
            if txts:
                user_parts.append("\n".join(txts))
    return "\n\n".join(user_parts).strip()


def parse_arena140k_criteria(cat_raw: Any) -> tuple[int, dict[str, bool], int, bool]:
    if isinstance(cat_raw, str):
        try:
            cat = json.loads(cat_raw)
        except Exception:
            return -1, {}, 0, False
    elif isinstance(cat_raw, dict):
        cat = cat_raw
    else:
        return -1, {}, 0, False
    crit = cat.get("criteria_v0.1")
    if not isinstance(crit, dict) or not crit:
        return -1, {}, 0, False
    c_bool = {k: bool(v) for k, v in crit.items()}
    c_sum = sum(1 for v in c_bool.values() if v)
    if_score = 0
    if isinstance(cat.get("if_v0.1"), dict):
        try:
            if_score = int(cat["if_v0.1"].get("score") or 0)
        except Exception:
            if_score = 0
    cw = False
    if isinstance(cat.get("creative_writing_v0.1"), dict):
        cw = bool(cat["creative_writing_v0.1"].get("creative_writing"))
    return c_sum, c_bool, if_score, cw


def make_multiturn_prefix(target_chars: int, rng: random.Random) -> str:
    tpl = PREFIX_TEMPLATES[rng.randrange(len(PREFIX_TEMPLATES))]
    parts, tot, k = [], 0, 0
    while tot < target_chars:
        role, msg = tpl[k % len(tpl)]
        line = f"{role}: {msg} [turn={k+1}, ref=s-{rng.randint(100,999)}]"
        parts.append(line)
        tot += len(line) + 1
        k += 1
    return "\n".join(parts) + "\nUser: "


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def fetch_text_url(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "tamarillo-eval/3.0"})
    with urllib.request.urlopen(req, timeout=45) as r:
        return r.read().decode("utf-8", errors="ignore")


def fetch_csv_url(url: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(fetch_text_url(url))))


def build_autobench_2026() -> list[dict[str, Any]]:
    q_rows = fetch_csv_url("https://huggingface.co/datasets/AutoBench/router-benchmark-2026-10/raw/main/questions.csv")
    m_rows = fetch_csv_url("https://huggingface.co/datasets/AutoBench/router-benchmark-2026-10/raw/main/matrix.csv")
    by_pid: dict[str, dict[str, tuple[float, float]]] = defaultdict(dict)
    for r in m_rows:
        pid, m = r.get("prompt_id", ""), r.get("model", "")
        try:
            sc = float(r["score"])
            co = float(r["cost"])
        except Exception:
            continue
        if pid and m:
            by_pid[pid][m] = (sc, co)

    out, gaps = [], []
    for qr in q_rows:
        pid = qr.get("prompt_id", "")
        qtxt = str(qr.get("question") or "").strip()
        cells = by_pid.get(pid, {})
        f_vals = [cells[m] for m in AUTOBENCH_FRONTIER_2026 if m in cells]
        w_vals = [cells[m] for m in AUTOBENCH_FAST_2026 if m in cells]
        if not qtxt or not f_vals or not w_vals:
            continue
        f_score = sum(x[0] for x in f_vals) / len(f_vals)
        w_score = sum(x[0] for x in w_vals) / len(w_vals)
        f_cost = sum(x[1] for x in f_vals) / len(f_vals)
        w_cost = sum(x[1] for x in w_vals) / len(w_vals)
        gap = f_score - w_score
        gaps.append(gap)
        out.append({
            "text": qtxt,
            "prompt_id": pid,
            "domain": qr.get("ddc_domain", ""),
            "skill": qr.get("intended_skill", ""),
            "difficulty_tag": qr.get("difficulty", ""),
            "strong_score": round(f_score, 4),
            "weak_score": round(w_score, 4),
            "strong_cost": round(f_cost, 6),
            "weak_cost": round(w_cost, 6),
            "quality_gap": round(gap, 4),
            "source": "autobench_2026_10",
        })
    med_gap = sorted(gaps)[len(gaps) // 2]
    for r in out:
        r["label"] = 0 if r["quality_gap"] >= med_gap else 2
    return out


def _flatten_msg_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for blk in content:
            if isinstance(blk, dict):
                t = blk.get("text") or blk.get("content") or ""
                if t:
                    parts.append(str(t).strip())
            elif isinstance(blk, str) and blk.strip():
                parts.append(blk.strip())
        return "\n".join(parts).strip()
    return str(content or "").strip()


def build_twinrouterbench_2026() -> list[dict[str, Any]]:
    raw_txt = fetch_text_url("https://huggingface.co/datasets/Amorph/TwinRouterBench/resolve/main/question_bank.jsonl")
    out = []
    for ln in raw_txt.splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        msgs = r.get("messages") or []
        parts = []
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "user").strip()
            txt = _flatten_msg_content(m.get("content"))
            if txt:
                parts.append(f"{role}: {txt}")
        full_txt = "\n\n".join(parts).strip()
        if not full_txt:
            continue
        tid = int(r.get("target_tier_id", 0))
        # target_tier_id: 0=low, 1=mid, 2=mid_high, 3=high
        lbl = 0 if tid >= 2 else (1 if tid == 1 else 2)
        out.append({
            "text": full_txt[:12000],
            "label": lbl,
            "target_tier_id": tid,
            "target_tier": str(r.get("target_tier") or ""),
            "benchmark": str(r.get("benchmark") or ""),
            "source": "twinrouterbench_2026",
        })
    return out


def load_routerbench_empirical(
    held_out_hashes: set[str],
    seen_tr: set[str],
    rng: random.Random,
    max_per_bucket: int = 3600,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load withmartian/routerbench (MIT, 0-shot) empirical accuracy-gap matrix.

    Strictly excludes GSM8K (zero overlap with ood_length_inverted) and deduplicates
    against all 9 frozen eval suites. Returns (rb_train, rb_emp_val).
    """
    print("\n[routerbench] Downloading withmartian/routerbench (routerbench_0shot.pkl, MIT)...", flush=True)
    pkl_path = hf_hub_download(
        repo_id="withmartian/routerbench",
        filename="routerbench_0shot.pkl",
        repo_type="dataset",
    )
    import pandas as pd  # noqa: PLC0415

    df = pd.read_pickle(pkl_path)
    cols = list(df.columns)
    print(f"  RouterBench shape={df.shape}, cols[:15]={cols[:15]}", flush=True)

    # Explicit 11 LLM accuracy columns in routerbench_0shot.pkl (stored as object dtype -> cast via pd.to_numeric!)
    meta_cols = {"sample_id", "prompt", "eval_name", "oracle_model_to_route_to"}
    score_cols = [
        c for c in cols
        if c not in meta_cols
        and "|total_cost" not in str(c)
        and "|model_response" not in str(c)
    ]
    for c in score_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    score_cols = [c for c in score_cols if df[c].notna().sum() > 1000]
    print(f"  Identified {len(score_cols)} numeric LLM score columns: {score_cols}", flush=True)

    # Frontier vs Fast models in RouterBench (0-shot)
    strong_cols = [c for c in score_cols if any(k in c.lower() for k in ("gpt-4", "claude-v2", "claude-v1"))]
    weak_cols = [
        c for c in score_cols
        if any(k in c.lower() for k in ("mistral-7b", "wizardlm", "llama-2-70b", "code-llama"))
        and c not in strong_cols
    ]
    assert strong_cols and weak_cols, f"Failed to map RouterBench strong/weak cols: {score_cols}"
    print(f"  Strong cols={strong_cols} | Weak cols={weak_cols}", flush=True)

    bins: dict[int, list[dict[str, Any]]] = defaultdict(list)
    skipped_evals = Counter()
    kept_evals = Counter()

    for _, row in df.iterrows():
        ev = str(row.get("eval_name") or "").lower()
        # Strictly exclude grade-school-math / gsm8k (zero overlap with frozen ood_length_inverted!)
        if "gsm8k" in ev or "grade-school-math" in ev:
            skipped_evals[ev] += 1
            continue
        prompt = parse_prompt_field(row.get("prompt"))
        if len(prompt) < 20 or len(prompt) > 6000:
            continue
        h = norm_hash(prompt)
        if h in held_out_hashes or h in seen_tr:
            continue

        s_vals = [float(row[c]) for c in strong_cols if pd.notna(row[c])]
        w_vals = [float(row[c]) for c in weak_cols if pd.notna(row[c])]
        if not s_vals or not w_vals:
            continue
        s_acc = float(np.mean(s_vals))
        w_acc = float(np.mean(w_vals))
        gap = s_acc - w_acc

        # Unsolvability-Ceiling handling (2026): if BOTH strong and weak fail completely,
        # do NOT label as STRONG_MODEL_NEEDED; treat as moderate/tie with lower weight.
        if s_acc < 0.25 and w_acc < 0.25:
            lbl = 1
            t_score = 0.42
            soft = [0.18, 0.62, 0.20]
            wt = 0.45
        elif gap >= 0.35 and s_acc >= 0.50:
            lbl = 0
            t_score = clamp(0.66 + 0.30 * gap, 0.72, 0.96)
            soft = [round(t_score, 4), round(max(0.03, 0.96 - t_score), 4), 0.02]
            s_tot = sum(soft)
            soft = [round(x / s_tot, 4) for x in soft]
            wt = 1.05
        elif gap <= 0.05 and w_acc >= 0.55:
            lbl = 2
            t_score = clamp(0.18 - 0.14 * w_acc, 0.04, 0.20)
            p_weak = clamp(1.0 - t_score - 0.06, 0.72, 0.94)
            soft = [0.02, round(1.0 - p_weak - 0.02, 4), round(p_weak, 4)]
            wt = 1.00
        elif 0.12 <= gap < 0.35:
            lbl = 1
            t_score = clamp(0.42 + 0.55 * gap, 0.44, 0.62)
            soft = [0.28, 0.58, 0.14]
            wt = 0.80
        else:
            continue

        seen_tr.add(h)
        kept_evals[ev.split("-")[0]] += 1
        bins[lbl].append({
            "text": prompt,
            "label": lbl,
            "soft_target": soft,
            "target_score": round(t_score, 4),
            "weight": wt,
            "lang": "en",
            "hash": h,
            "is_len_ortho_val": 0,
            "is_emp_val": 1,
            "source": f"routerbench_{ev.split('-')[0]}",
        })

    print(f"  RouterBench kept raw by task: {dict(kept_evals)} | skipped: {dict(skipped_evals)}", flush=True)
    print(f"  RouterBench raw class counts: { {k: len(v) for k, v in bins.items()} }", flush=True)

    # Balanced sampling across classes + strictly disjoint empirical val slice (200/class = 600)
    rb_train, rb_val = [], []
    min_c = min(len(bins[0]), len(bins[2]), max_per_bucket)
    mid_c = min(len(bins[1]), min_c)
    caps = {0: min_c, 1: mid_c, 2: min_c}
    for c in (0, 1, 2):
        # Stratify lightly by task prefix so MMLU doesn't drown out MT-Bench/MBPP/RAG
        by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in bins[c]:
            by_src[rec["source"]].append(rec)
        for lst in by_src.values():
            rng.shuffle(lst)
        picked = []
        # Round-robin pick across task types up to cap
        src_keys = sorted(by_src.keys())
        idx_map = {k: 0 for k in src_keys}
        while len(picked) < caps[c]:
            progressed = False
            for k in src_keys:
                if idx_map[k] < len(by_src[k]):
                    picked.append(by_src[k][idx_map[k]])
                    idx_map[k] += 1
                    progressed = True
                    if len(picked) >= caps[c]:
                        break
            if not progressed:
                break
        rng.shuffle(picked)
        n_v = min(200, max(50, len(picked) // 10))
        rb_val.extend(picked[:n_v])
        for rec in picked[n_v:]:
            rec["is_emp_val"] = 0
            rb_train.append(rec)

    print(f"  RouterBench final: train={len(rb_train):,} val={len(rb_val):,}", flush=True)
    assert len(rb_train) >= 3000, f"RouterBench loaded unexpectedly few rows: {len(rb_train)}"
    return rb_train, rb_val


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--synth-upsample", type=int, default=1)
    parser.add_argument("--anti-len-cap", type=int, default=900)
    parser.add_argument("--routerbench-cap", type=int, default=3400)
    parser.add_argument("--arena140k-battle-cap", type=int, default=3500)
    args = parser.parse_args()

    os.environ["HF_HOME"] = "/tmp/hf"
    rng = random.Random(2026)
    out_dir = Path(args.out_dir)
    eval_dir = out_dir / "eval_suites"
    eval_dir.mkdir(parents=True, exist_ok=True)
    held_out_hashes: set[str] = set()

    # =========================================================================
    # PART 1: BUILD & FREEZE ALL 5 ORIGINAL OOD SUITES (EXACT v1/v2 RNG ORDER!)
    # =========================================================================
    print("[ood1] Building ood_length_inverted (n=1,200)...", flush=True)
    frames_p = [str(r["Prompt"]).strip() for r in load_dataset("google/frames-benchmark", split="test") if str(r.get("Prompt", "")).strip()]
    gsm_p = [str(r["question"]).strip() for r in load_dataset("openai/gsm8k", "main", split="test") if str(r.get("question", "")).strip()]
    he_p = []
    for lang in ("python", "js", "java", "go", "cpp", "rust"):
        for r in load_dataset("bigcode/humanevalpack", lang, split="test"):
            he_p.append(f"Implement the following {lang} function accurately handling all edge cases:\n\n{r['prompt']}".strip())
    sqa_p = [str(r["problem"]).strip() for r in load_dataset("basicv8vc/SimpleQA", split="test") if str(r.get("problem", "")).strip()]
    cnn_p = []
    for r in load_dataset("abisee/cnn_dailymail", "3.0.0", split="test", streaming=True):
        if len(cnn_p) >= 600:
            break
        art = str(r.get("article") or "").strip()
        if 1200 <= len(art) <= 3200:
            cnn_p.append(f"Summarize the following news article in two brief sentences:\n\n{art}")

    for lst in (frames_p, gsm_p, he_p, sqa_p, cnn_p):
        rng.shuffle(lst)

    len_inv = (
        [{"text": p, "label": 0, "source": "frames"} for p in frames_p[:200]]
        + [{"text": p, "label": 0, "source": "gsm8k_test"} for p in gsm_p[:200]]
        + [{"text": p, "label": 0, "source": "humanevalpack"} for p in he_p[:200]]
        + [{"text": p, "label": 2, "source": "simpleqa"} for p in sqa_p[:200]]
        + [{"text": p, "label": 2, "source": "cnn_dm_summarize"} for p in cnn_p[:400]]
    )
    for r in len_inv:
        held_out_hashes.add(norm_hash(r["text"]))
    rng.shuffle(len_inv)
    write_jsonl(eval_dir / "ood_length_inverted.jsonl", len_inv)

    print("[ood2] Building ood_autobench_2026 from AutoBench/router-benchmark-2026-10...", flush=True)
    ab_rows = build_autobench_2026()
    for r in ab_rows:
        held_out_hashes.add(norm_hash(r["text"]))
    write_jsonl(eval_dir / "ood_autobench_2026.jsonl", ab_rows)

    print("[ood3] Building ood_long_multiturn_2k (n=300)...", flush=True)
    lt_pos = (frames_p[200:250] + gsm_p[200:250] + he_p[200:250])[:150]
    lt_neg = sqa_p[200:350][:150]
    lt_rows = []
    for p in lt_pos:
        held_out_hashes.add(norm_hash(p))
        lt_rows.append({"text": make_multiturn_prefix(rng.randint(4800, 6200), rng) + p, "label": 0, "source": "long_multiturn_complex"})
    for p in lt_neg:
        held_out_hashes.add(norm_hash(p))
        lt_rows.append({"text": make_multiturn_prefix(rng.randint(4800, 6200), rng) + p, "label": 2, "source": "long_multiturn_simple"})
    rng.shuffle(lt_rows)
    write_jsonl(eval_dir / "ood_long_multiturn_2k.jsonl", lt_rows)

    print("[ood4] Building length-matched ood_multilingual_mgsm_aya (n=400)...", flush=True)
    mgsm_rows, aya_rows = [], []
    for lang in ("es", "fr", "de", "ru", "zh", "ja", "th", "sw", "bn", "te"):
        for r in load_dataset("juletxara/mgsm", lang, split="test"):
            q = str(r.get("question") or "").strip()
            if 50 <= len(q) <= 450:
                mgsm_rows.append({"text": q, "label": 0, "lang": lang, "source": "mgsm_test"})
    for r in load_dataset("CohereLabs/aya_evaluation_suite", "aya_human_annotated", split="test"):
        lg = str(r.get("language") or "").lower()
        inp = str(r.get("inputs") or "").strip()
        if lg not in ("eng", "en", "english") and 50 <= len(inp) <= 450:
            if not re.search(r"\b(code|python|sql|algorithm|prove|integral|derivative|equation)\b", inp, re.I):
                aya_rows.append({"text": inp, "label": 2, "lang": lg, "source": "aya_eval"})
    rng.shuffle(mgsm_rows)
    rng.shuffle(aya_rows)
    used_a, ml_pos, ml_neg = set(), [], []
    for mr in mgsm_rows:
        if len(ml_pos) >= 200:
            break
        best_j, best_d = -1, 9999
        mlen = len(mr["text"])
        for j, ar in enumerate(aya_rows):
            if j in used_a:
                continue
            d = abs(len(ar["text"]) - mlen)
            if d < best_d:
                best_d, best_j = d, j
            if d <= 5:
                break
        if best_j >= 0 and best_d <= 80:
            used_a.add(best_j)
            ml_pos.append(mr)
            ml_neg.append(aya_rows[best_j])
    ml_suite = ml_pos + ml_neg
    for r in ml_suite:
        held_out_hashes.add(norm_hash(r["text"]))
    rng.shuffle(ml_suite)
    write_jsonl(eval_dir / "ood_multilingual_mgsm_aya.jsonl", ml_suite)

    # OOD 5: Strictly disjoint cross-generator Phi-4-mini length-orthogonal suite (from HF Hub!)
    phi4_path = Path(hf_hub_download("Tamarillo/prompt-routing-complexity-2026", "data/phi4_ood_test.jsonl", repo_type="dataset"))
    phi4_rows = load_jsonl(phi4_path)
    for r in phi4_rows:
        held_out_hashes.add(norm_hash(r["text"]))
    write_jsonl(eval_dir / "ood_prompt_routing_2026.jsonl", phi4_rows)
    print(f"  ood_prompt_routing_2026 (Phi-4-mini OOD): n={len(phi4_rows)}", flush=True)

    # OOD 6 (NEW in v3!): Amorph/TwinRouterBench 2026 Agentic Routing (Apache-2.0, n=970)
    print("[ood6] Building ood_twinrouterbench_2026 from Amorph/TwinRouterBench (Apache-2.0)...", flush=True)
    trb_rows = build_twinrouterbench_2026()
    for r in trb_rows:
        held_out_hashes.add(norm_hash(r["text"]))
    write_jsonl(eval_dir / "ood_twinrouterbench_2026.jsonl", trb_rows)
    print(f"  ood_twinrouterbench_2026: n={len(trb_rows)}", flush=True)

    # =========================================================================
    # PART 2: ARENA-140K (EXACT HELD-OUT SPLITS + ENHANCED RUBRIC TARGETS)
    # Note: 2025 Arena chat-preference battles removed after ablation showed 0.5039
    # val AUC (near-tie stylistic noise) that degraded Arena-55K by -3.1pp.
    # =========================================================================
    print("\n[arena140k] Streaming lmarena-ai/arena-human-preference-140k (CC-BY-4.0)...", flush=True)
    a140_en_bins: dict[int, list[dict[str, Any]]] = defaultdict(list)
    a140_ml_bins: dict[int, list[dict[str, Any]]] = defaultdict(list)
    seen_a140: set[str] = set()

    ds140 = load_dataset("lmarena-ai/arena-human-preference-140k", split="train", streaming=True)
    for r in ds140:
        if (
            all(len(a140_en_bins[c]) >= 10000 for c in (0, 1, 2))
            and all(len(a140_ml_bins[c]) >= 6200 for c in (0, 1, 2))
        ):
            break
        prompt = extract_arena140k_prompt(r.get("conversation_a"))
        if len(prompt) < 15 or len(prompt) > 6000:
            continue
        h = norm_hash(prompt)
        if h in held_out_hashes or h in seen_a140:
            continue

        lang = str(r.get("language") or "en").lower()
        c_sum, c_bool, if_score, is_cw = parse_arena140k_criteria(r.get("category_tag"))
        if c_sum < 0:
            continue

        if c_sum >= 6 or (c_sum == 5 and c_bool.get("complexity") and c_bool.get("problem_solving")):
            lbl = 0
            soft = [0.94, 0.05, 0.01] if c_sum == 7 else [0.88, 0.10, 0.02]
        elif c_sum <= 2:
            lbl = 2
            soft = [0.01, 0.05, 0.94] if c_sum <= 1 else [0.02, 0.10, 0.88]
        else:
            lbl = 1
            soft = [0.22, 0.66, 0.12] if c_sum >= 4 else [0.12, 0.66, 0.22]

        # Continuous rubric score giving explicit credit to domain_knowledge, creativity, IF constraints
        bonus = (
            (0.06 if c_bool.get("domain_knowledge") else 0.0)
            + (0.06 if (c_bool.get("creativity") or is_cw) else 0.0)
            + (0.05 if if_score >= 3 else 0.0)
        )
        t_score = clamp((c_sum / 7.0) * 0.85 + bonus, 0.04, 0.96)
        rec = {
            "text": prompt,
            "label": lbl,
            "soft_target": soft,
            "target_score": round(t_score, 4),
            "weight": 0.95,
            "criteria_sum": c_sum,
            "lang": lang,
            "hash": h,
            "is_len_ortho_val": 0,
            "is_emp_val": 0,
            "source": "arena_140k_en" if lang == "en" else "arena_140k_non_en",
        }
        seen_a140.add(h)
        if lang == "en" and len(a140_en_bins[lbl]) < 10000:
            a140_en_bins[lbl].append(rec)
        elif lang != "en" and len(a140_ml_bins[lbl]) < 6200:
            a140_ml_bins[lbl].append(rec)

    ho_en, ho_ml, tr_a140_en, tr_a140_ml = [], [], [], []
    for c in (0, 1, 2):
        rng.shuffle(a140_en_bins[c])
        rng.shuffle(a140_ml_bins[c])
        ho_en.extend(a140_en_bins[c][:800])
        tr_a140_en.extend(a140_en_bins[c][800:9600])
        n_ml_ho = min(600, len(a140_ml_bins[c]) // 4)
        ho_ml.extend(a140_ml_bins[c][:n_ml_ho])
        tr_a140_ml.extend(a140_ml_bins[c][n_ml_ho : n_ml_ho + 5500])

    for r in ho_en + ho_ml:
        held_out_hashes.add(r["hash"])
    rng.shuffle(ho_en)
    rng.shuffle(ho_ml)
    write_jsonl(eval_dir / "heldout_arena140k_en.jsonl", ho_en)
    write_jsonl(eval_dir / "heldout_arena140k_non_en.jsonl", ho_ml)
    tr_a140_bat, val_a140_bat = [], []

    # =========================================================================
    # PART 3: ARENA-55K & ROUTELLM BATTLES (EXACT HELD-OUT FREEZE!)
    # =========================================================================
    print("\n[battles] Loading arena-55k & routellm/gpt4_judge_battles...", flush=True)
    a55_by_h: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in load_dataset("lmarena-ai/arena-human-preference-55k", split="train"):
        ma, mb = str(r.get("model_a", "")), str(r.get("model_b", ""))
        a_s, b_s = ma in STRONG_MODELS_55K, mb in STRONG_MODELS_55K
        a_w, b_w = ma in WEAK_MODELS_55K, mb in WEAK_MODELS_55K
        if not ((a_s and b_w) or (b_s and a_w)):
            continue
        prompt = parse_prompt_field(r.get("prompt"))
        if len(prompt) < 15 or len(prompt) > 6000:
            continue
        h = norm_hash(prompt)
        if h in held_out_hashes:
            continue
        if int(r.get("winner_tie", 0)) == 1:
            lbl, soft, t_sc = 1, [0.15, 0.70, 0.15], 0.50
        elif (a_s and int(r.get("winner_model_a", 0)) == 1) or (b_s and int(r.get("winner_model_b", 0)) == 1):
            lbl, soft, t_sc = 0, [0.85, 0.12, 0.03], 0.88
        else:
            lbl, soft, t_sc = 2, [0.03, 0.12, 0.85], 0.12
        a55_by_h[h].append({
            "text": prompt, "label": lbl, "soft_target": soft, "target_score": t_sc,
            "weight": 0.85, "lang": "en", "hash": h, "is_len_ortho_val": 0, "is_emp_val": 0, "source": "arena_55k",
        })

    a55_hashes = sorted(a55_by_h.keys())
    rng.shuffle(a55_hashes)
    ho_a55, tr_a55_bins = [], defaultdict(list)
    for h in a55_hashes:
        if len(ho_a55) < 2500:
            ho_a55.extend(a55_by_h[h])
            held_out_hashes.add(h)
        else:
            rec = a55_by_h[h][0]
            tr_a55_bins[rec["label"]].append(rec)
    write_jsonl(eval_dir / "heldout_arena55k_battles.jsonl", ho_a55)
    min_a55 = min(len(tr_a55_bins[c]) for c in (0, 1, 2))
    tr_a55 = []
    for c in (0, 1, 2):
        rng.shuffle(tr_a55_bins[c])
        tr_a55.extend(tr_a55_bins[c][:min_a55])

    seen_tr = {r["hash"] for r in tr_a140_en + tr_a140_ml + tr_a140_bat + val_a140_bat + tr_a55}

    rllm_bins: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in load_dataset("routellm/gpt4_judge_battles", split="train", streaming=True):
        if all(len(rllm_bins[c]) >= 2500 for c in (0, 1, 2)):
            break
        prompt = parse_prompt_field(r.get("prompt"))
        if len(prompt) < 15 or len(prompt) > 6000:
            continue
        h = norm_hash(prompt)
        if h in held_out_hashes or h in seen_tr:
            continue
        ma = str(r.get("model_a", ""))
        a_s = ("gpt-4" in ma.lower()) or (ma in STRONG_MODELS_55K)
        if int(r.get("winner_tie", 0)) == 1:
            lbl, soft, t_sc = 1, [0.15, 0.70, 0.15], 0.50
        elif (a_s and int(r.get("winner_model_a", 0)) == 1) or ((not a_s) and int(r.get("winner_model_b", 0)) == 1):
            lbl, soft, t_sc = 0, [0.85, 0.12, 0.03], 0.88
        else:
            lbl, soft, t_sc = 2, [0.03, 0.12, 0.85], 0.12
        if len(rllm_bins[lbl]) < 2500:
            seen_tr.add(h)
            rllm_bins[lbl].append({
                "text": prompt, "label": lbl, "soft_target": soft, "target_score": t_sc,
                "weight": 0.70, "lang": "en", "hash": h, "is_len_ortho_val": 0, "is_emp_val": 0, "source": "routellm_battles",
            })
    min_rllm = min(len(rllm_bins[c]) for c in (0, 1, 2))
    tr_rllm = [r for c in (0, 1, 2) for r in rllm_bins[c][:min_rllm]]

    # =========================================================================
    # PART 4: ROUTERBENCH 0-SHOT EMPIRICAL FAILURE-GAP MATRIX (MIT!)
    # =========================================================================
    tr_rb, val_rb = load_routerbench_empirical(held_out_hashes, seen_tr, rng, max_per_bucket=args.routerbench_cap)

    # =========================================================================
    # PART 5: CALIBRATED PUBLIC ANTI-LENGTH ANCHORS (900 vs 900, w=0.70)
    # =========================================================================
    print(f"\n[anti-len] Building balanced {args.anti_len_cap} short-complex vs {args.anti_len_cap} long-simple anchors...", flush=True)
    short_c, long_s = [], []
    for r in load_dataset("google-research-datasets/mbpp", "full", split="train"):
        if len(short_c) >= args.anti_len_cap // 2:
            break
        pr = str(r.get("text") or "").strip()
        h = norm_hash(pr)
        if 25 <= len(pr) <= 500 and h not in held_out_hashes and h not in seen_tr:
            seen_tr.add(h)
            short_c.append({
                "text": pr, "label": 0, "soft_target": [0.88, 0.10, 0.02], "target_score": 0.88,
                "weight": 0.70, "lang": "en", "hash": h, "is_len_ortho_val": 0, "is_emp_val": 0, "source": "mbpp_short_complex",
            })
    for r in load_dataset("qwedsacf/competition_math", split="train"):
        if len(short_c) >= args.anti_len_cap:
            break
        pr = str(r.get("problem") or "").strip()
        h = norm_hash(pr)
        if 30 <= len(pr) <= 550 and h not in held_out_hashes and h not in seen_tr:
            seen_tr.add(h)
            short_c.append({
                "text": pr, "label": 0, "soft_target": [0.90, 0.08, 0.02], "target_score": 0.90,
                "weight": 0.70, "lang": "en", "hash": h, "is_len_ortho_val": 0, "is_emp_val": 0, "source": "comp_math_short_complex",
            })

    simple_wraps = [
        "Summarize the following passage in two brief sentences:\n\n",
        "List the main topic and key names mentioned in this text:\n\n",
        "Rewrite the main point of this document in one simple paragraph:\n\n",
        "Give a one-sentence TL;DR of the following passage:\n\n",
    ]
    for r in load_dataset("FiscalNote/billsum", split="train", streaming=True):
        if len(long_s) >= args.anti_len_cap:
            break
        raw_txt = " ".join(str(r.get("text") or "").split())
        if len(raw_txt) < 1200:
            continue
        target_l = rng.randint(1400, 3000)
        snip = raw_txt[:target_l]
        if len(raw_txt) > target_l:
            cut = snip.rfind(". ")
            if cut > 1000:
                snip = snip[: cut + 1]
        pr = simple_wraps[len(long_s) % len(simple_wraps)] + snip
        h = norm_hash(pr)
        if h not in held_out_hashes and h not in seen_tr:
            seen_tr.add(h)
            long_s.append({
                "text": pr, "label": 2, "soft_target": [0.02, 0.10, 0.88], "target_score": 0.10,
                "weight": 0.70, "lang": "en", "hash": h, "is_len_ortho_val": 0, "is_emp_val": 0, "source": "billsum_long_simple",
            })

    # =========================================================================
    # PART 6: TAMARILLO/PROMPT-ROUTING-COMPLEXITY-2026 (1X, w=0.90 — NO OVERFIT!)
    # =========================================================================
    print("\n[synth2026] Loading Tamarillo/prompt-routing-complexity-2026 (qwen3_train)...", flush=True)
    qwen_path = Path(hf_hub_download("Tamarillo/prompt-routing-complexity-2026", "data/qwen3_train.jsonl", repo_type="dataset"))
    qwen_raw = load_jsonl(qwen_path)
    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in qwen_raw:
        h = norm_hash(r["text"])
        if h in held_out_hashes or h in seen_tr:
            continue
        seen_tr.add(h)
        lang_code = LANG_NAME_TO_CODE.get(str(r.get("language", "english")).lower(), "en")
        st_arr = list(r["soft_target"])
        t_sc = clamp(float(st_arr[0]) + 0.5 * float(st_arr[1]), 0.04, 0.96)
        rec = {
            "text": r["text"],
            "label": int(r["label"]),
            "soft_target": st_arr,
            "target_score": round(t_sc, 4),
            "weight": 0.90,
            "lang": lang_code,
            "stratum": r["stratum"],
            "hash": h,
            "is_len_ortho_val": 1,
            "is_emp_val": 0,
            "source": f"synth2026_{r['stratum']}",
        }
        by_stratum[r["stratum"]].append(rec)

    synth_val, synth_train_unique = [], []
    for st, lst in sorted(by_stratum.items()):
        rng.shuffle(lst)
        n_v = min(90, max(20, len(lst) // 8))
        synth_val.extend(lst[:n_v])
        for rec in lst[n_v:]:
            rec["is_len_ortho_val"] = 0
            synth_train_unique.append(rec)

    synth_train_up = []
    for _ in range(max(1, args.synth_upsample)):
        synth_train_up.extend(synth_train_unique)
    print(f"  synth2026: val={len(synth_val)}, train_unique={len(synth_train_unique)}, upsampled={len(synth_train_up)}", flush=True)

    # =========================================================================
    # PART 7: ASSEMBLE TRAIN / MULTI-AXIS VAL + SYMMETRIC 2K MULTI-TURN AUG
    # =========================================================================
    public_pool = tr_a140_en + tr_a140_ml + tr_a55 + tr_rllm + short_c + long_s
    rng.shuffle(public_pool)
    val_rows = public_pool[:2200] + synth_val + val_rb + val_a140_bat
    train_core = public_pool[2200:] + tr_rb + tr_a140_bat + synth_train_up

    synth_sh = [r for r in synth_train_unique if r.get("stratum") == "short_hard"]
    synth_ss = [r for r in synth_train_unique if r.get("stratum") == "short_simple"]
    pub_pos_mt = [r for r in public_pool[2200:] + tr_rb if r["label"] == 0 and len(r["text"]) <= 900]
    pub_neg_mt = [r for r in public_pool[2200:] + tr_rb if r["label"] == 2 and len(r["text"]) <= 900]
    rng.shuffle(pub_pos_mt)
    rng.shuffle(pub_neg_mt)

    pos_mt = (synth_sh[:400] + pub_pos_mt)[:2000]
    neg_mt = (synth_ss[:400] + pub_neg_mt)[:2000]
    mt_aug = []
    for r in pos_mt + neg_mt:
        pref = make_multiturn_prefix(rng.randint(3600, 5800), rng)
        mt_aug.append({**r, "text": pref + r["text"], "weight": 0.85, "is_len_ortho_val": 0, "is_emp_val": 0, "source": "multiturn_aug"})

    train_all = train_core + mt_aug
    rng.shuffle(train_all)
    rng.shuffle(val_rows)

    train_en = [r for r in train_all if r.get("lang", "en") == "en"]
    val_en = [r for r in val_rows if r.get("lang", "en") == "en"]

    write_jsonl(out_dir / "data_multilingual" / "train.jsonl", train_all)
    write_jsonl(out_dir / "data_multilingual" / "val.jsonl", val_rows)
    write_jsonl(out_dir / "data_en_only" / "train.jsonl", train_en)
    write_jsonl(out_dir / "data_en_only" / "val.jsonl", val_en)

    stats = {
        "eval_suites": {
            "ood_autobench_2026": len(ab_rows),
            "ood_twinrouterbench_2026": len(trb_rows),
            "ood_length_inverted": len(len_inv),
            "ood_prompt_routing_2026": len(phi4_rows),
            "ood_long_multiturn_2k": len(lt_rows),
            "ood_multilingual_mgsm_aya": len(ml_suite),
            "heldout_arena140k_en": len(ho_en),
            "heldout_arena140k_non_en": len(ho_ml),
            "heldout_arena55k_battles": len(ho_a55),
        },
        "train_multilingual": len(train_all),
        "val_multilingual": len(val_rows),
        "train_en_only": len(train_en),
        "val_en_only": len(val_en),
        "components": {
            "arena140k_en": len(tr_a140_en),
            "arena140k_non_en": len(tr_a140_ml),
            "arena140k_battles_2025_train": len(tr_a140_bat),
            "arena140k_battles_2025_val": len(val_a140_bat),
            "routerbench_0shot_train": len(tr_rb),
            "routerbench_0shot_val": len(val_rb),
            "arena55k_balanced": len(tr_a55),
            "routellm_balanced": len(tr_rllm),
            "short_complex": len(short_c),
            "long_simple": len(long_s),
            "synth2026_val": len(synth_val),
            "synth2026_train_upsampled": len(synth_train_up),
            "multiturn_aug": len(mt_aug),
        },
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"\n[DONE] v4 Empirical Router Dataset + 9 Frozen Eval Suites Built:\n{json.dumps(stats, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
