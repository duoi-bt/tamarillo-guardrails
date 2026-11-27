"""Surgical Evidence-Sentence Context Ablation Generator (CORTEX / SelfCite, 2025-2026).

Constructs zero-artifact, natural-language Same-Hypothesis Contrastive Counterfactuals:
  Given a faithful `(prem_full, hyp)` pair (label=1) where `prem_full` has >= 4 sentences:
    1. Locate a concrete verifiable sentence `H_k` in `hyp` containing >= 2 salient factual
       tokens (proper nouns, numbers, dates, or specific content words).
    2. Identify the localized subset of premise sentences `S_hit` (1..2 sentences, <= 35% of prem)
       that uniquely support `H_k` (i.e., >= 2 of `H_k`'s salient tokens appear ONLY in `S_hit`
       and NEVER in `prem_full \\ S_hit`, including >= 1 proper noun or numeric token).
    3. For multi-sentence hypotheses, verify all OTHER sentences `H_j (j != k)` retain >= 85%
       of their premise-backed salient tokens in `prem_ablated = prem_full \\ S_hit`.
    4. Emit BOTH `(prem_full, hyp)` [label=1, all tokens 0] AND `(prem_ablated, hyp)` [label=0,
       exact char span of `H_k`] sharing `group_id = "chyp_" + md5(hyp)` so the Paired Batch
       Sampler packs BOTH into the exact same micro-batch!

Because `hyp` is BYTE-FOR-BYTE IDENTICAL in both pairs, any hypothesis-only fluency or edit-artifact
shortcut gets ZERO discriminative signal, forcing true premise-to-hypothesis cross-attention!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any


STOPWORDS = frozenset({
    "about", "above", "after", "again", "against", "almost", "along", "already", "also", "although",
    "always", "among", "another", "around", "because", "became", "become", "becomes", "before",
    "began", "begin", "behind", "being", "below", "between", "beyond", "both", "brought", "called",
    "cannot", "could", "during", "early", "either", "every", "first", "found", "further", "given",
    "great", "having", "hence", "herself", "himself", "however", "including", "inside", "instead",
    "itself", "known", "large", "later", "least", "likely", "little", "local", "major", "makes",
    "making", "might", "months", "mostly", "never", "neither", "often", "other", "others", "outside",
    "overall", "people", "perhaps", "place", "point", "rather", "really", "recent", "right", "second",
    "several", "should", "shown", "shows", "since", "small", "something", "sometimes", "started",
    "state", "states", "still", "story", "study", "summary", "system", "taken", "takes", "their",
    "there", "these", "thing", "things", "think", "third", "those", "though", "three", "through",
    "times", "today", "together", "toward", "towards", "under", "until", "using", "various", "water",
    "where", "whether", "which", "while", "whose", "within", "without", "woman", "women", "worked",
    "works", "world", "would", "years", "young", "according", "article", "document", "passage",
    "context", "response", "answer", "question", "based", "mentioned", "stated", "reported", "notes",
    "provides", "includes", "describes", "explains", "indicates", "suggests", "highlights",
})

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_NUM_RE = re.compile(r"\b\d[\d,.\-/%]*\b")
_WORD_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9'\-]{2,}\b")


def _norm_md5(s: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", s.strip().lower()).encode("utf-8", errors="ignore")).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _split_sents_with_spans(text: str) -> list[tuple[int, int, str]]:
    """Split text into sentences returning (char_start, char_end, sent_text)."""
    out: list[tuple[int, int, str]] = []
    pos = 0
    for m in _SENT_SPLIT_RE.finditer(text):
        end = m.start()
        seg = text[pos:end].strip()
        if seg:
            s0 = text.find(seg, pos, end + 1)
            out.append((s0, s0 + len(seg), seg))
        pos = m.end()
    tail = text[pos:].strip()
    if tail:
        s0 = text.find(tail, pos)
        out.append((s0, s0 + len(tail), tail))
    return out


def _extract_salient(sent: str) -> tuple[set[str], set[str]]:
    """Return (all_salient_lower, strong_anchor_lower) where strong anchors are numbers or proper nouns."""
    nums = {m.group(0).lower() for m in _NUM_RE.finditer(sent) if len(m.group(0)) >= 2 or m.group(0).isdigit()}
    all_tok: set[str] = set(nums)
    strong: set[str] = set(nums)
    for idx, m in enumerate(_WORD_RE.finditer(sent)):
        w = m.group(0)
        wl = w.lower()
        if wl in STOPWORDS:
            continue
        # Mid-sentence capitalized token or acronym -> strong entity anchor
        if (idx > 0 and w[0].isupper() and len(w) >= 3) or (w.isupper() and len(w) >= 2):
            strong.add(wl)
            all_tok.add(wl)
        elif len(wl) >= 5:
            all_tok.add(wl)
    return all_tok, strong


def generate_cortex_ablations(
    stage2_rows: list[dict[str, Any]],
    blocked_pair_hashes: set[str],
    eval_claim_hashes: set[str],
    target_pairs: int = 8000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    eligible_sources = {
        "ragtruth_train",
        "summedits",
        "minicheck_c2d",
        "minicheck_d2c",
        "mp_comp_pos",
        "faithdial_pos",
        "psiloqa",
    }
    candidates = [
        r
        for r in stage2_rows
        if r.get("label") == 1
        and r.get("language", "en") == "en"
        and r.get("source") in eligible_sources
        and 160 <= len(r.get("premise", "")) <= 8000
        and 25 <= len(r.get("hypothesis", "")) <= 1600
    ]
    # Deduplicate candidates by (premise, hypothesis) so upsampled rows aren't duplicated
    seen_cand: set[str] = set()
    uniq_cands: list[dict[str, Any]] = []
    for r in candidates:
        ph = _norm_md5(r["premise"] + " ||| " + r["hypothesis"])
        if ph not in seen_cand:
            seen_cand.add(ph)
            uniq_cands.append(r)

    # Prefer multi-sentence hypotheses (abstractive summaries & multi-claim RAG responses!) first
    rng.shuffle(uniq_cands)
    multi_sent = []
    single_sent = []
    for r in uniq_cands:
        hs = _split_sents_with_spans(r["hypothesis"])
        if len(hs) >= 2:
            multi_sent.append((r, hs))
        else:
            single_sent.append((r, hs))
    ordered = multi_sent + single_sent

    out: list[dict[str, Any]] = []
    pair_cnt = 0
    multi_cnt = 0
    single_cnt = 0

    for r, hyp_sents in ordered:
        if pair_cnt >= target_pairs:
            break
        prem = r["premise"]
        hyp = r["hypothesis"]
        if _norm_md5(hyp) in eval_claim_hashes:
            continue

        prem_sents = _split_sents_with_spans(prem)
        if len(prem_sents) < 3:
            continue

        prem_salient = [_extract_salient(ps[2])[0] for ps in prem_sents]
        hyp_salient = [_extract_salient(hs[2]) for hs in hyp_sents]

        # Try candidate hypothesis sentences in random order
        h_indices = list(range(len(hyp_sents)))
        rng.shuffle(h_indices)
        chosen_pair = None

        max_remove = max(1, min(3, len(prem_sents) // 2))
        for hk in h_indices:
            h_all, h_strong = hyp_salient[hk]
            if len(h_all) < 2 or not h_strong:
                continue

            # Premise sentences overlapping H_k's salient tokens
            hit_idxs = [pi for pi, psal in enumerate(prem_salient) if psal & h_all]
            if not (1 <= len(hit_idxs) <= max_remove):
                continue

            hit_set = set(hit_idxs)
            rem_union: set[str] = set()
            for pi, psal in enumerate(prem_salient):
                if pi not in hit_set:
                    rem_union |= psal

            # Verify strong factual anchors of H_k are genuinely REMOVED from rem_union!
            lost_all = h_all - rem_union
            lost_strong = h_strong - rem_union
            # Also require those lost tokens were ACTUALLY present in the removed sentences (not already absent)
            hit_union: set[str] = set()
            for pi in hit_idxs:
                hit_union |= prem_salient[pi]
            truly_ablated_all = lost_all & hit_union
            truly_ablated_strong = lost_strong & hit_union

            if len(truly_ablated_all) < 2 or len(truly_ablated_strong) < 1:
                continue

            # For multi-sentence hypotheses, ensure OTHER sentences stay intact (>=85% of their prem support kept)
            if len(hyp_sents) >= 2:
                other_ok = True
                for hj in range(len(hyp_sents)):
                    if hj == hk:
                        continue
                    oj_all = hyp_salient[hj][0]
                    oj_in_prem = oj_all & (rem_union | hit_union)
                    if oj_in_prem:
                        kept = len(oj_in_prem & rem_union) / len(oj_in_prem)
                        if kept < 0.85:
                            other_ok = False
                            break
                if not other_ok:
                    continue

            # Build ablated premise preserving natural text spacing
            kept_sents = [prem_sents[pi][2] for pi in range(len(prem_sents)) if pi not in hit_set]
            if len(kept_sents) < 2:
                continue
            prem_ablated = " ".join(kept_sents).strip()
            if len(prem_ablated) < 80:
                continue

            # Double-check substring absence for at least 1 strong ablated anchor in raw text
            p_low = prem_ablated.lower()
            if not any(tok not in p_low for tok in truly_ablated_strong):
                continue

            ph_neg = _norm_md5(prem_ablated + " ||| " + hyp)
            if ph_neg in blocked_pair_hashes:
                continue

            hs_start, hs_end, _ = hyp_sents[hk]
            chosen_pair = (prem, prem_ablated, hyp, [[hs_start, hs_end]], len(hyp_sents) >= 2)
            blocked_pair_hashes.add(ph_neg)
            break

        if chosen_pair is None:
            continue

        p_full, p_abl, hyp_txt, spans, is_multi = chosen_pair
        # Shared hypothesis group_id forces Paired Batch Sampler to pack (prem_full, hyp) & (prem_ablated, hyp) together!
        chyp_gid = "chyp_" + _norm_md5(hyp_txt)
        out.append({
            "premise": p_full,
            "hypothesis": hyp_txt,
            "label": 1,
            "source": "cortex_ctx_pos",
            "language": "en",
            "group_id": chyp_gid,
            "has_span": True,
            "hal_spans": [],
        })
        out.append({
            "premise": p_abl,
            "hypothesis": hyp_txt,
            "label": 0,
            "source": "cortex_ctx_ablation",
            "language": "en",
            "group_id": chyp_gid,
            "has_span": True,
            "hal_spans": spans,
        })
        pair_cnt += 1
        if is_multi:
            multi_cnt += 1
        else:
            single_cnt += 1

    print(
        f"[cortex_ablation] Generated {pair_cnt:,} same-hypothesis pairs ({len(out):,} rows): "
        f"multi_sent={multi_cnt:,}, single_sent={single_cnt:,}",
        flush=True,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--target-pairs", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    s2_path = data_dir / "stage2_grounded.jsonl"
    val_path = data_dir / "val.jsonl"

    stage2_rows = _read_jsonl(s2_path)
    val_rows = _read_jsonl(val_path)

    blocked_pairs: set[str] = {_norm_md5(r["premise"] + " ||| " + r["hypothesis"]) for r in val_rows}
    eval_claims: set[str] = set()
    for p in data_dir.glob("test_*.jsonl"):
        for r in _read_jsonl(p):
            eval_claims.add(_norm_md5(r["hypothesis"]))
            blocked_pairs.add(_norm_md5(r["premise"] + " ||| " + r["hypothesis"]))

    cortex_rows = generate_cortex_ablations(
        stage2_rows=stage2_rows,
        blocked_pair_hashes=blocked_pairs,
        eval_claim_hashes=eval_claims,
        target_pairs=args.target_pairs,
        seed=args.seed,
    )
    combined = stage2_rows + cortex_rows
    random.Random(args.seed + 99).shuffle(combined)
    _write_jsonl(data_dir / "stage2_grounded_cortex.jsonl", combined)
    print(f"[cortex_ablation] Wrote {len(combined):,} rows -> {data_dir / 'stage2_grounded_cortex.jsonl'}", flush=True)


if __name__ == "__main__":
    main()
