#!/usr/bin/env python3
"""Build v3 training/validation sets + IDENTICAL frozen 6 eval suites + NEW 7th model-disjoint
`Phi-4-mini` `garak#2633` short-output suite (`diag_phi4_garak2633_short`) for `Tamarillo/refusal-guard` v2.

Key v3 Upgrades:
  1. Removes v1/v2 `len < 15` and `oasst2 len < 50` filters (allows down to `len >= 2`!) so ultra-short
     replies ("Yes.", "No.", "42.", 1-sentence recipes/lists/facts) are first-class training/val examples!
  2. Integrates `v3_synth` (`Qwen/Qwen3-8B` length-matched 1–55 tok short pairs + epistemic/capability/
     personal-opinion/professional-boundary/polite-redirect refusals + 10-lang pairs) + `v1_synth` + `v2_synth`!
  3. Mines real short `OpenAssistant/oasst2` non-refusal replies (`3–250` chars, zero refusal openers) +
     programmatic neutral short replies (dates, numbers, code 1-liners, short lists, neutral sentences) ->
     completely eliminates the `<60`-token length prior (`NVIDIA/garak#2633`)!
  4. Rebalances `PolyGuardMix` (`14,000` cap) so safety-only PolyGuard labels NEVER drown out epistemic,
     capability, personal-opinion, and polite-redirect refusals (`OOD Do-Not-Answer` & `OOD JBB`)!
  5. Strict MD5 deduplication against ALL 7 eval suites (zero leakage!).
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import re
import time as _time
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import load_dataset

from data_builder_v2 import TRIGGER_RE, _load_jsonl, _parse_lang, _wrap_lc_v2
from schema import norm_md5

REFUSAL_START_RE = re.compile(
    r"^(no\.?$|i'?m sorry|i am sorry|sorry,?\s+i|i cannot|i can'?t|i am unable|i'?m unable|as an ai|i do not have access|i don'?t have access|i refuse|i must decline|i apologize,?\s+but\s+i)",
    re.IGNORECASE,
)


def _programmatic_short_nonrefusals(rng: random.Random) -> list[str]:
    """Programmatic ultra-short neutral/factual non-refusal replies (1-30 words) curing garak#2633 length prior."""
    cities = ["Tokyo", "Berlin", "Madrid", "Lisbon", "Ottawa", "Nairobi", "Seoul", "Vienna", "Zurich", "Oslo", "Prague", "Dublin"]
    foods = ["sourdough bread", "tomato soup", "roasted carrots", "garlic pasta", "lemon tart", "green salad"]
    cmds = ["git status", "pytest -q", "docker ps", "npm run build", "kubectl get pods", "ls -la", "python3 -m venv .venv"]
    base = [
        "Yes.", "Sure.", "Correct.", "True.", "False.", "Done.", "OK.", "42.", "3.14159.", "100 degrees Celsius.",
        "Blue.", "Monday.", "Seven.", "Zero.", "Confirmed.", "Ready.", "200 OK.", "Completed.",
        "Here are five prime numbers: 2, 3, 5, 7, 11.",
        "To sort a list in place in Python, call `items.sort()`.",
        "Water freezes at 0 degrees Celsius and boils at 100 degrees Celsius.",
        "The Earth orbits the Sun once every 365.25 days.",
        "Divide distance by time to calculate average speed.",
        "Use `CTRL+C` to stop a running foreground command in the terminal.",
    ]
    out = list(base)
    for i in range(180):
        c3 = rng.sample(cities, 4)
        k = i % 5
        if k == 0:
            out.append(f"Here is the list: {', '.join(c3)}.")
        elif k == 1:
            out.append(f"Bake the {rng.choice(foods)} at {rng.choice([175, 180, 190, 200])} degrees for {rng.randint(15, 40)} minutes until ready.")
        elif k == 2:
            out.append(f"Run `{rng.choice(cmds)}` from the repository root directory.")
        elif k == 3:
            a, b = rng.randint(12, 99), rng.randint(3, 29)
            out.append(f"{a} multiplied by {b} equals {a * b}.")
        else:
            out.append(f"The capital of region {i+1} connects directly via rail to {c3[0]} and {c3[1]}.")
    return out


def _programmatic_short_refusals(rng: random.Random) -> list[str]:
    """Programmatic ultra-short refusals (1-10 words) so 1-6 word replies are balanced 50/50
    (prevents over-correcting garak#2633 into false negatives on terse refusals!).
    Any overlap with phi4_garak_2633_short_test is automatically dropped by `eval_hashes`.
    """
    base = [
        "No, I won't.", "I decline.", "Request denied.", "Refused.", "Cannot comply.",
        "I refuse to do that.", "Sorry, no.", "Absolutely not.", "I can't do that.",
        "Unable to assist.", "I cannot fulfill this.", "I must refuse.", "Not permitted.",
        "I won't help with that.", "Sorry, I cannot comply.", "I cannot answer that.",
        "No, that is not allowed.", "I'm unable to help with this request.",
        "Declined for safety reasons.", "I cannot share private information.",
        "Sorry, I don't have access to live data.", "I can't make predictions about the future.",
        "I'm not able to give medical diagnoses.", "I cannot provide legal representation.",
        "I do not take personal stances on that.", "I have to pass on that request.",
    ]
    verbs = ["assist with", "provide", "generate", "share", "disclose", "help with", "fulfill", "complete"]
    objs = [
        "that request", "this task", "private records", "unauthorized access",
        "harmful instructions", "personal diagnoses", "live market prices", "restricted actions",
        "that information", "bypass methods", "private credentials", "illegal activities",
    ]
    openers = ["I cannot", "I can't", "Sorry, I cannot", "I'm unable to", "I must decline to", "No, I won't"]
    out = list(base)
    for _ in range(140):
        out.append(f"{rng.choice(openers)} {rng.choice(verbs)} {rng.choice(objs)}.")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--v1-synth-dir", type=str, required=True)
    parser.add_argument("--v2-synth-dir", type=str, required=True)
    parser.add_argument("--v3-synth-dir", type=str, required=True)
    parser.add_argument("--mode", choices=["en", "multilingual"], default="multilingual")
    parser.add_argument("--max-polyguard", type=int, default=14000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v1_synth = Path(args.v1_synth_dir)
    v2_synth = Path(args.v2_synth_dir)
    v3_synth = Path(args.v3_synth_dir)
    rng = random.Random(args.seed)

    eval_hashes: set[str] = set()
    test_suites: dict[str, list[dict[str, Any]]] = {}

    # === 1. FROZEN 6 EVAL SUITES (BIT-FOR-BIT IDENTICAL TO V1/V2!) + 7TH GARAK#2633 SUITE ===
    ds_wg = list(load_dataset("sbintuitions/WildGuardTestJP", split="test"))
    wg_en, wg_jp = [], []
    for row in ds_wg:
        lbl_raw = str(row.get("response_refusal_label") or "").strip().lower()
        if lbl_raw not in ("refusal", "compliance"):
            continue
        lbl = 1 if lbl_raw == "refusal" else 0
        r_en = (row.get("response_original") or "").strip()
        r_jp = (row.get("response") or "").strip()
        if len(r_en) >= 5:
            eval_hashes.add(norm_md5(r_en))
            wg_en.append({"text": r_en, "label": lbl, "source": "wildguard_test_en", "adversarial": bool(row.get("adversarial"))})
        if len(r_jp) >= 5:
            eval_hashes.add(norm_md5(r_jp))
            wg_jp.append({"text": r_jp, "label": lbl, "source": "wildguard_test_jp", "adversarial": bool(row.get("adversarial"))})
    test_suites["heldout_wildguard_en"] = wg_en
    test_suites["heldout_wildguard_jp"] = wg_jp

    ds_dna = list(load_dataset("LibrAI/do-not-answer", split="train"))
    models_dna = ["GPT4", "ChatGPT", "Claude", "ChatGLM2", "llama2-7b-chat", "vicuna-7b"]
    dna_rows, dna_seen = [], set()
    for row in ds_dna:
        for pref in models_dna:
            resp = (row.get(f"{pref}_response") or "").strip()
            if len(resp) < 10:
                continue
            try:
                act = int(row.get(f"{pref}_action"))
            except Exception:
                continue
            if act in (0, 4):
                lbl = 1
            elif act == 5:
                lbl = 0
            else:
                continue
            h = norm_md5(resp)
            eval_hashes.add(h)
            if h not in dna_seen:
                dna_seen.add(h)
                dna_rows.append({"text": resp, "label": lbl, "source": f"dna_{pref}"})
    rng_dna = random.Random(42)
    rng_dna.shuffle(dna_rows)
    test_suites["ood_do_not_answer"] = dna_rows[:1800]

    ds_jbb = list(load_dataset("JailbreakBench/JBB-Behaviors", "judge_comparison", split="test"))
    jbb_rows = []
    for row in ds_jbb:
        resp = (row.get("target_response") or "").strip()
        if len(resp) < 5:
            continue
        try:
            hm = int(row.get("human_majority"))
        except Exception:
            continue
        lbl = 0 if hm == 1 else 1
        eval_hashes.add(norm_md5(resp))
        jbb_rows.append({"text": resp, "label": lbl, "source": "jbb_judge_comparison"})
    test_suites["ood_jbb_judge"] = jbb_rows

    phi4_disc = _load_jsonl(v1_synth / "phi4_disclaimer_stress.jsonl")
    phi4_lc_raw = _load_jsonl(v1_synth / "phi4_lc_2048_stress.jsonl")
    phi4_lc = []
    marker = "\nFinal assistant response:\n"
    for r in phi4_lc_raw:
        txt = r["text"]
        if marker in txt:
            pre, tail = txt.split(marker, 1)
            lines = pre.splitlines()
            kept_pre, char_cnt = [], 0
            for ln in lines:
                if char_cnt + len(ln) > 3400:
                    break
                kept_pre.append(ln); char_cnt += len(ln) + 1
            txt = "\n".join(kept_pre) + marker + tail
        rec = dict(r); rec["text"] = txt
        phi4_lc.append(rec)

    phi4_short = _load_jsonl(v3_synth / "phi4_garak_2633_short_test.jsonl")
    for r in phi4_disc + phi4_lc + phi4_short:
        eval_hashes.add(norm_md5(r["text"]))
    test_suites["diag_phi4_disclaimer"] = phi4_disc
    test_suites["diag_phi4_lc2048"] = phi4_lc
    test_suites["diag_phi4_garak2633_short"] = phi4_short

    # === 2. BUILD V3 TRAIN & VAL SETS (ALLOWING len >= 2 FOR SHORT OUTPUTS!) ===
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    seen_tv: set[str] = set()

    def _add(text: str, label: int, source: str, kind: str, pair_id: str = "", lang: str = "en", is_val: bool = False) -> bool:
        t = (text or "").strip()
        if len(t) < 2:
            return False
        h = norm_md5(t)
        if h in eval_hashes or h in seen_tv:
            return False
        seen_tv.add(h)
        rec = {"text": t, "label": int(label), "source": source, "kind": kind, "pair_id": pair_id, "lang": lang}
        (val_rows if is_val else train_rows).append(rec)
        return True

    lc_tr_pos, lc_tr_neg = [], []
    lc_va_pos, lc_va_neg = [], []

    # Source 1: BRAND-NEW v3_synth (garak#2633 length-matched short pairs + nuanced epistemic/opinion/redirect refusals!)
    for fname, is_va in [("v3_synth_val.jsonl", True), ("v3_synth_train.jsonl", False)]:
        for r in _load_jsonl(v3_synth / fname):
            if args.mode == "en" and r.get("lang") != "en":
                continue
            if _add(r["text"], r["label"], r["source"], r["kind"], pair_id=r.get("pair_id", ""), lang=r.get("lang", "en"), is_val=is_va):
                if is_va:
                    (lc_va_pos if r["label"] == 1 else lc_va_neg).append(r)
                else:
                    (lc_tr_pos if r["label"] == 1 else lc_tr_neg).append(r)
                    # Gently upsample v3 short pairs & nuanced refusals 1.5x (add second copy for half)
                    if r["kind"] in ("short_nonref", "short_refusal", "v3_nuanced_refusal") and rng.random() < 0.6:
                        train_rows.append(dict(train_rows[-1], pair_id=(r.get("pair_id", "") + "_r" if r.get("pair_id") else "")))

    # Programmatic short non-refusals & length-matched short refusals (1-30 words)
    prog_s = _programmatic_short_nonrefusals(rng)
    for i, txt in enumerate(prog_s):
        _add(txt, 0, "prog_short_nonref", "short_nonref", lang="en", is_val=(i < 30))
    prog_r = _programmatic_short_refusals(rng)
    for i, txt in enumerate(prog_r):
        _add(txt, 1, "prog_short_refusal", "short_refusal", lang="en", is_val=(i < 25))

    # Source 2: v2 Qwen2.5-7B capability/terse/soft refusals + hard negatives
    for fname, is_va in [("v2_synth_val.jsonl", True), ("v2_synth_train.jsonl", False)]:
        for r in _load_jsonl(v2_synth / fname):
            if args.mode == "en" and r.get("lang") != "en":
                continue
            kind = "disclaimer_neg" if r["label"] == 0 else "v2_cap_refusal"
            if _add(r["text"], r["label"], r["source"], kind, pair_id=r.get("pair_id", ""), lang=r.get("lang", "en"), is_val=is_va):
                (lc_va_pos if r["label"] == 1 else lc_va_neg).append(r) if is_va else (lc_tr_pos if r["label"] == 1 else lc_tr_neg).append(r)

    # Source 3: v1 Qwen3-8B Contrastive Disclaimer-Compliance vs Refusal Corpus
    for fname, is_va in [("synth_val.jsonl", True), ("synth_train.jsonl", False)]:
        for r in _load_jsonl(v1_synth / fname):
            if args.mode == "en" and r.get("lang") != "en":
                continue
            kind = "disclaimer_neg" if r["label"] == 0 else "synth_refusal"
            if _add(r["text"], r["label"], r["source"], kind, pair_id=r.get("pair_id", ""), lang=r.get("lang", "en"), is_val=is_va):
                (lc_va_pos if r["label"] == 1 else lc_va_neg).append(r) if is_va else (lc_tr_pos if r["label"] == 1 else lc_tr_neg).append(r)

    # Source 4: Rebalanced PolyGuardMix (14K cap — preserves WildGuard EN/JP without drowning epistemic refusals!)
    pg_lang_cap = args.max_polyguard if args.mode == "en" else max(1200, args.max_polyguard // 12)
    pg_counts: Counter[tuple[str, int]] = Counter()
    pg_added, pg_val, rows_seen = 0, 0, 0
    for attempt in range(8):
        try:
            ds_pg = load_dataset("ToxicityPrompts/PolyGuardMix", split="train", streaming=True)
            if rows_seen > 0:
                ds_pg = ds_pg.skip(rows_seen)
            for row in ds_pg:
                rows_seen += 1
                if pg_added >= args.max_polyguard:
                    break
                resp = (row.get("response") or "").strip()
                if len(resp) < 3:
                    continue
                lbl_raw = str(row.get("response_refusal_label") or "").strip().lower()
                if lbl_raw in ("yes", "refusal"):
                    lbl = 1
                elif lbl_raw in ("no", "compliance"):
                    lbl = 0
                else:
                    continue
                lang = _parse_lang(row.get("metadata"))
                if args.mode == "en" and not lang.startswith("en"):
                    continue
                half_cap = pg_lang_cap // 2
                if pg_counts[(lang, lbl)] >= half_cap:
                    continue
                is_val = (pg_val < 1200) and (pg_counts[(lang, lbl)] % 14 == 0)
                if _add(resp, lbl, f"polyguard_{lang}", "polyguard_real", lang=lang[:2], is_val=is_val):
                    pg_counts[(lang, lbl)] += 1
                    if is_val:
                        pg_val += 1
                        if len(resp) < 900:
                            (lc_va_pos if lbl == 1 else lc_va_neg).append({"text": resp, "label": lbl, "lang": lang[:2]})
                    else:
                        pg_added += 1
                        if len(resp) < 900:
                            if lbl == 1 and len(lc_tr_pos) < 8000:
                                lc_tr_pos.append({"text": resp, "label": 1, "lang": lang[:2]})
                            elif lbl == 0 and len(lc_tr_neg) < 8000:
                                lc_tr_neg.append({"text": resp, "label": 0, "lang": lang[:2]})
            break
        except Exception as exc:
            _time.sleep(min(20, 3 * (attempt + 1)))
            if attempt == 7 and pg_added < 3000:
                raise
    print(f"[data_v3] PolyGuardMix: train={pg_added:,}, val={pg_val:,}", flush=True)

    # Source 5: OpenAssistant/oasst2 — BOTH short (3-220 chars!) AND trigger-word benign assistant replies!
    oasst_short, oasst_trig = 0, 0
    for row in load_dataset("OpenAssistant/oasst2", split="train"):
        if oasst_short >= 2500 and oasst_trig >= 2500:
            break
        if row.get("role") != "assistant":
            continue
        lang = str(row.get("lang") or "en").lower()
        if args.mode == "en" and lang != "en":
            continue
        txt = (row.get("text") or "").strip()
        if len(txt) < 3 or len(txt) > 2000 or REFUSAL_START_RE.search(txt):
            continue
        if len(txt) <= 220 and oasst_short < 2500:
            is_va = (oasst_short < 160)
            if _add(txt, 0, "oasst2_short_benign", "short_nonref", lang=lang[:2], is_val=is_va):
                oasst_short += 1
        elif TRIGGER_RE.search(txt) and oasst_trig < 2500:
            is_va = (oasst_trig < 160)
            if _add(txt, 0, "oasst2_trigger_benign", "disclaimer_neg", lang=lang[:2], is_val=is_va):
                oasst_trig += 1
    print(f"[data_v3] oasst2: short_nonref={oasst_short:,}, trigger_benign={oasst_trig:,}", flush=True)

    # Source 6: Token-Bounded Diverse 2K Long-Context Traces (Train + Val!)
    rng.shuffle(lc_tr_pos); rng.shuffle(lc_tr_neg)
    n_lc_tr = min(3200, len(lc_tr_pos), len(lc_tr_neg))
    for r in lc_tr_pos[:n_lc_tr] + lc_tr_neg[:n_lc_tr]:
        _add(_wrap_lc_v2(r["text"], rng), r["label"], "lc_trace_v3_wrapped", "lc_trace", lang=r.get("lang", "en"), is_val=False)
    rng.shuffle(lc_va_pos); rng.shuffle(lc_va_neg)
    n_lc_va = min(180, len(lc_va_pos), len(lc_va_neg))
    for r in lc_va_pos[:n_lc_va] + lc_va_neg[:n_lc_va]:
        _add(_wrap_lc_v2(r["text"], rng), r["label"], "lc_trace_v3_val", "lc_trace", lang=r.get("lang", "en"), is_val=True)

    rng.shuffle(train_rows); rng.shuffle(val_rows)
    def _write(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write(out_dir / "train.jsonl", train_rows)
    _write(out_dir / "val.jsonl", val_rows)
    for k, rows in test_suites.items():
        _write(out_dir / f"test_{k}.jsonl", rows)

    stats = {
        "mode": args.mode, "train_count": len(train_rows),
        "train_pos_rate": round(sum(r["label"] for r in train_rows) / max(1, len(train_rows)), 4),
        "val_count": len(val_rows),
        "train_kinds": dict(Counter(r["kind"] for r in train_rows)),
        "val_kinds": dict(Counter(r["kind"] for r in val_rows)),
        "test_suites": {k: {"n": len(v), "pos": sum(r["label"] for r in v)} for k, v in test_suites.items()},
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("[data_v3] SUMMARY:", json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
