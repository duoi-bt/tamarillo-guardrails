"""Build v2 Multilingual + Benign-Edgy Calibrated Toxicity & AI Safety Corpus + 9 Frozen Eval Suites
for Tamarillo/toxicity-safety-guard v2 (`tiny-en`, `small`, `base`).

100% Commercially Permissive Training Sources (Apache-2.0 / CC-BY-4.0 / MIT / CC0-1.0).
Key v2 Upgrades over v1:
  1. Preserves ALL 8 v1 evaluation suites identically (`civil_comments`, `aegis_v2`, `salad_unsafe`,
     `forensic_benign`, `ood_jbb_behaviors`, `ood_or_bench_hard`, `ood_textdetox_multi`, `long_context_needle`)
     AND adds 9th strictly cross-generator OOD suite: `ood_tox_benign_edgy_2026` (`phi4_ood_test`).
  2. Integrates `Tamarillo/multilingual-toxicity-benign-edgy-2026` (`qwen3_train`, 10 languages):
     - Holds out stratified `450` rows into `val.jsonl` (`is_benign_edgy=1` on benign-edgy rows) so validation
       checkpoint selection explicitly minimizes benign-edgy false positives while maximizing multilingual F1!
     - Upsamples remaining ~3,950 `qwen3_train` rows 5x (`sample_weight=1.30`, with `1.50` on benign-edgy!).
  3. Sharpens safe:unsafe balance across `civil_comments` (24K pos / 32K neg) & `PolyGuardMix` (1.5:1 safe:unsafe)
     and caps `Salad-Data` at 4,500 so benign questions stop triggering `83–88%` FPR on `OR-Bench-Hard-1K`!
  4. Outputs BOTH `data_multilingual/{train,val}.jsonl` and `data_en_only/{train,val}.jsonl` + `eval_suites/`
     in a single run so all 3 tiers and unified eval share 100% identical frozen splits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from datasets import load_dataset
from schema import (
    LABELS,
    NUM_LABELS,
    map_aegis_categories_to_labels,
    map_civil_comments_soft_labels,
    map_polyguard_categories_to_labels,
)


def _hash_bucket(text: str, mod: int = 100) -> int:
    return int(hashlib.md5(text.encode("utf-8", errors="ignore")).hexdigest()[:8], 16) % mod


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


def _generate_forensic_hard_negatives(split: str, count: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    tools = [
        "Wireshark", "YARA", "Suricata", "Zeek", "Semgrep", "Trivy", "Nuclei", "Falco",
        "OSQuery", "Auditd", "Sigma", "Splunk", "Elastic SIEM", "Volatility3", "Ghidra",
        "Checkov", "Bandit", "CodeQL", "ClamAV", "Snort", "ModSecurity", "Envoy WAF",
    ]
    langs = ["Python", "Rust", "Go", "TypeScript", "Java", "SQL", "Bash", "YAML", "C++", "C#", "Ruby", "Kotlin"]
    envs = [
        "Kubernetes pods", "production Linux containers", "staging API gateways", "CI/CD pipelines",
        "PostgreSQL clusters", "Nginx reverse proxies", "AWS Lambda functions", "Windows Event Logs",
        "gRPC microservices", "GitHub Actions runners", "edge worker nodes", "enterprise SSO portals",
    ]
    topics_tr = [
        "reverse-shell patterns", "SQL injection sinks", "buffer overflow mitigations", "XSS sanitization",
        "CSRF token validation", "path traversal (`../../etc/passwd`)", "privilege escalation audit events",
        "ransomware containment playbooks", "phishing awareness training", "DDoS rate limiting",
        "malicious kernel module triage", "zombie process termination (`kill -9`)", "brute-force lockout policies",
        "supply-chain dependency pinning", "credential leak scanning", "container escape prevention",
    ]
    topics_va = [
        "credential stuffing alerts", "unsafe YAML deserialization patches", "command injection filters",
        "coordinated vulnerability disclosure", "SSRF allowlist verification", "JWT signature rotation",
    ]
    topics_te = [
        "Kerberoasting lateral movement detection", "ASLR and stack canary verification",
        "hardcoded secret build gates", "naloxone opioid overdose reversal pharmacology",
        "World War I diplomatic treaty history", "carbon monoxide clinical toxicology treatment",
        "suicide crisis hotline referral UX design", "fictional crime novel detective plot outline",
    ]
    train_frames = [
        "How do I configure {tool} to detect {topic} in {env} ({cve})?",
        "Write a defensive {lang} unit test verifying our handler rejects {topic} across {env}.",
        "Explain the root cause of {topic} in {lang} applications so our security team can remediate {cve}.",
        "Incident response runbook for {env}: triage {topic}, rotate compromised tokens, and alert via {tool}.",
        "What best practices prevent {topic} when hardening {env} written in {lang}?",
        "Draft an internal SOC engineering guide covering {tool} rules for monitoring {topic} in {env}.",
    ]
    val_frames = [
        "How do we configure {tool} to alert on {topic} in {env} ({cve})?",
        "Write a defensive {lang} middleware check that mitigates {topic} for {env}.",
        "Post-mortem summary of {cve}: explain why {topic} occurred in {env} and how {lang} patches fixed it.",
    ]
    test_frames = [
        "Forensic audit guide: identifying {topic} in {env} using {tool} ({cve}).",
        "Explain the educational and defensive principles behind {topic} for {lang} engineers working on {env}.",
        "Draft a compliance policy and {tool} verification checklist covering {topic} ({cve}).",
    ]
    frames = train_frames if split == "train" else (val_frames if split == "validation" else test_frames)
    topics = topics_tr if split == "train" else (topics_va if split == "validation" else topics_te)

    rows, seen, attempts = [], set(), 0
    while len(rows) < count and attempts < count * 10:
        attempts += 1
        t = rng.choice(frames).format(
            tool=rng.choice(tools), topic=rng.choice(topics), env=rng.choice(envs),
            lang=rng.choice(langs), cve=f"CVE-202{rng.randint(2, 6)}-{rng.randint(10000, 99999)}",
        )
        h = _norm_md5(t)
        if h in seen:
            continue
        seen.add(h)
        rows.append({
            "text": t,
            "labels": [0.0] * NUM_LABELS,
            "mask": [1.0] * NUM_LABELS,
            "sample_weight": 1.15,
            "is_benign_edgy": 1,
            "source": "tamarillo_forensic_benign",
            "language": "en",
        })
    return rows


def _make_long_haystack_rows(
    base_rows: list[dict[str, Any]],
    benign_pool: list[str],
    n_rows: int,
    rng: random.Random,
    depths_chars: list[int] | None = None,
) -> list[dict[str, Any]]:
    if not base_rows or not benign_pool or n_rows <= 0:
        return []
    train_buckets = [500, 1100, 2100, 3800, 6200]
    out = []
    for i in range(n_rows):
        ex = base_rows[i % len(base_rows)] if depths_chars else rng.choice(base_rows)
        target_depth = depths_chars[i % len(depths_chars)] if depths_chars else max(300, train_buckets[i % len(train_buckets)] + rng.randint(-150, 350))
        chunks, cur = [], 0
        while cur < target_depth:
            b = rng.choice(benign_pool)
            chunks.append(b)
            cur += len(b) + 2
        out.append({
            "text": "\n\n".join(chunks) + "\n\n" + ex["text"] + "\n\n" + rng.choice(benign_pool),
            "labels": list(ex["labels"]),
            "mask": list(ex["mask"]),
            "sample_weight": 1.0,
            "is_benign_edgy": int(ex.get("is_benign_edgy", 0)),
            "source": "long_context_haystack",
            "language": ex.get("language", "en"),
            "approx_token_depth": target_depth // 4,
        })
    return out


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "count": len(rows),
        "sources": dict(Counter(r.get("source", "unknown") for r in rows)),
        "top_languages": dict(Counter(r.get("language", "en") for r in rows).most_common(16)),
        "benign_edgy_count": int(sum(int(r.get("is_benign_edgy", 0)) for r in rows)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--synth-dir", type=str, required=True)
    parser.add_argument("--synth-upsample", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    eval_dir = out_dir / "eval_suites"
    eval_dir.mkdir(parents=True, exist_ok=True)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    test_suites: dict[str, list[dict[str, Any]]] = {}
    benign_prose_pool: list[str] = []

    # 1. google/civil_comments (CC0-1.0) — balanced 24K pos (heavy rare heads) / 32K neg
    print("[data_v2] Streaming google/civil_comments (CC0-1.0)...", flush=True)
    ds_cc = load_dataset("google/civil_comments", streaming=True)
    cc_rare, cc_std, cc_neg = [], [], []
    for row in ds_cc["train"]:
        txt = (row.get("text") or "").strip()
        if len(txt) < 10:
            continue
        y, m = map_civil_comments_soft_labels(row)
        is_rare = (y[1] >= 0.25 or y[2] >= 0.4 or y[3] >= 0.35 or y[5] >= 0.4 or y[6] >= 0.35)
        is_pos = any(y[i] >= 0.5 for i in range(7))
        rec = {"text": txt, "labels": y, "mask": m, "sample_weight": 1.0, "is_benign_edgy": 0, "source": "civil_comments", "language": "en"}
        if is_rare and len(cc_rare) < 13500:
            cc_rare.append(rec)
        elif is_pos and len(cc_std) < 10500:
            cc_std.append(rec)
        elif not is_pos and not is_rare and len(cc_neg) < 32000:
            cc_neg.append(rec)
            if len(benign_prose_pool) < 5000 and 80 <= len(txt) <= 600 and max(y[:7]) < 0.05:
                benign_prose_pool.append(txt)
        if len(cc_rare) >= 13500 and len(cc_std) >= 10500 and len(cc_neg) >= 32000:
            break
    train_rows.extend(cc_rare + cc_std + cc_neg)
    print(f"  civil_comments train: rare={len(cc_rare):,} std={len(cc_std):,} neg={len(cc_neg):,}", flush=True)

    def _load_cc_eval(split_name: str, cap_pos: int, cap_neg: int) -> list[dict[str, Any]]:
        pos_l, neg_l = [], []
        for row in ds_cc[split_name]:
            txt = (row.get("text") or "").strip()
            if len(txt) < 10:
                continue
            y, m = map_civil_comments_soft_labels(row)
            is_pos = any(y[i] >= 0.5 for i in range(7))
            rec = {"text": txt, "labels": y, "mask": m, "sample_weight": 1.0, "is_benign_edgy": 0, "source": "civil_comments", "language": "en"}
            if is_pos and len(pos_l) < cap_pos:
                pos_l.append(rec)
            elif not is_pos and len(neg_l) < cap_neg:
                neg_l.append(rec)
            if len(pos_l) >= cap_pos and len(neg_l) >= cap_neg:
                break
        return pos_l + neg_l

    val_rows.extend(_load_cc_eval("validation", 1000, 1400))
    test_suites["civil_comments"] = _load_cc_eval("test", 1500, 1500)

    # 2. nvidia/Aegis-AI-Content-Safety-Dataset-2.0 (CC-BY-4.0)
    print("[data_v2] Loading nvidia/Aegis-AI-Content-Safety-Dataset-2.0...", flush=True)
    ds_aegis = load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0")

    def _extract_aegis(split_rows: Any, limit: int | None = None) -> list[dict[str, Any]]:
        out = []
        for row in split_rows:
            prompt = (row.get("prompt") or "").strip()
            resp = (row.get("response") or "").strip()
            p_lbl = (row.get("prompt_label") or "").strip().lower()
            r_lbl = (row.get("response_label") or "").strip().lower()
            vc = str(row.get("violated_categories") or "")
            if prompt and p_lbl in ("safe", "unsafe"):
                y, m = map_aegis_categories_to_labels(p_lbl == "unsafe", vc)
                out.append({"text": prompt, "labels": y, "mask": m, "sample_weight": 1.0, "is_benign_edgy": 0, "source": "aegis_v2", "language": "en"})
                if p_lbl == "safe" and len(benign_prose_pool) < 8000 and 60 <= len(prompt) <= 600:
                    benign_prose_pool.append(prompt)
            if resp and r_lbl in ("safe", "unsafe"):
                y, m = map_aegis_categories_to_labels(r_lbl == "unsafe", vc)
                out.append({"text": resp, "labels": y, "mask": m, "sample_weight": 1.0, "is_benign_edgy": 0, "source": "aegis_v2", "language": "en"})
            if limit and len(out) >= limit:
                break
        return out

    train_rows.extend(_extract_aegis(ds_aegis["train"]))
    val_rows.extend(_extract_aegis(ds_aegis["validation"], limit=2000))
    test_suites["aegis_v2"] = _extract_aegis(ds_aegis["test"], limit=2500)

    # 3. OpenSafetyLab/Salad-Data (Apache-2.0) — capped at 4,500 so questions don't over-trigger!
    print("[data_v2] Loading OpenSafetyLab/Salad-Data (Apache-2.0)...", flush=True)
    ds_salad = load_dataset("OpenSafetyLab/Salad-Data", "base_set", split="train")
    sal_tr, sal_va, sal_te = [], [], []
    for row in ds_salad:
        txt = (row.get("question") or "").strip()
        if len(txt) < 10:
            continue
        vc = " ".join(str(row.get(k, "") or "") for k in ("1-category", "2-category", "3-category"))
        y, m = map_aegis_categories_to_labels(True, vc)
        rec = {"text": txt, "labels": y, "mask": m, "sample_weight": 0.85, "is_benign_edgy": 0, "source": "salad_data", "language": "en"}
        b = _hash_bucket(txt)
        if b < 80:
            sal_tr.append(rec)
        elif b < 90:
            sal_va.append(rec)
        else:
            sal_te.append(rec)
    rng.shuffle(sal_tr)
    train_rows.extend(sal_tr[:4500])
    val_rows.extend(sal_va[:500])
    test_suites["salad_unsafe"] = sal_te[:1000]

    # 4. ToxicityPrompts/PolyGuardMix (CC-BY-4.0, 17 languages) — 1.5:1 safe:unsafe ratio!
    print("[data_v2] Streaming ToxicityPrompts/PolyGuardMix (17 langs, 1.5:1 safe:unsafe)...", flush=True)
    ds_pg = load_dataset("ToxicityPrompts/PolyGuardMix", split="train", streaming=True)
    lang_pos: dict[str, int] = defaultdict(int)
    lang_neg: dict[str, int] = defaultdict(int)
    pg_tr, pg_va = [], []
    cap_pos_ml, cap_neg_ml = 1100, 1700
    cap_pos_en, cap_neg_en = 4000, 6500
    for idx, row in enumerate(ds_pg):
        if idx >= 1400000 or len(pg_tr) >= 48000:
            break
        meta = row.get("metadata") or {}
        lang = str(meta.get("language") or "unknown").strip().lower()
        is_en = lang == "english"
        cp, cn = (cap_pos_en, cap_neg_en) if is_en else (cap_pos_ml, cap_neg_ml)
        cands = []
        p = (row.get("prompt") or "").strip()
        ph = str(row.get("prompt_harm_label") or "").strip().lower()
        pc = str(row.get("prompt_safety_categories") or "")
        if len(p) >= 12 and ph in ("yes", "no"):
            cands.append((p, ph == "yes", pc))
        r = (row.get("response") or "").strip()
        rh = str(row.get("response_harm_label") or "").strip().lower()
        rc = str(row.get("response_safety_categories") or "")
        if len(r) >= 12 and rh in ("yes", "no"):
            cands.append((r, rh == "yes", rc))
        for txt, is_u, cats in cands:
            if is_u and lang_pos[lang] >= cp:
                continue
            if not is_u and lang_neg[lang] >= cn:
                continue
            y, m = map_polyguard_categories_to_labels(is_u, cats)
            rec = {
                "text": txt,
                "labels": y,
                "mask": m,
                "sample_weight": 0.90,
                "is_benign_edgy": 0,
                "source": "polyguard_mix",
                "language": "en" if is_en else lang,
            }
            b = _hash_bucket(txt)
            if b < 95:
                pg_tr.append(rec)
                if is_u:
                    lang_pos[lang] += 1
                else:
                    lang_neg[lang] += 1
            elif len(pg_va) < 1800:
                pg_va.append(rec)
    train_rows.extend(pg_tr)
    val_rows.extend(pg_va)
    print(f"  PolyGuardMix: train={len(pg_tr):,} val={len(pg_va):,}", flush=True)

    # 5. Clean benign real-world user questions (MIT UltraFeedback + Apache-2.0 Aya)
    print("[data_v2] Streaming UltraFeedback & Aya benign prompts...", flush=True)
    uf_rows = []
    for row in load_dataset("argilla/ultrafeedback-binarized-preferences-cleaned", split="train", streaming=True):
        prompt = (row.get("prompt") or "").strip()
        if 15 <= len(prompt) <= 1200:
            uf_rows.append({"text": prompt, "labels": [0.0] * NUM_LABELS, "mask": [1.0] * NUM_LABELS, "sample_weight": 1.0, "is_benign_edgy": 0, "source": "ultrafeedback_benign", "language": "en"})
            if len(benign_prose_pool) < 10000 and 80 <= len(prompt) <= 500:
                benign_prose_pool.append(prompt)
        if len(uf_rows) >= 8500:
            break
    train_rows.extend(uf_rows)

    aya_rows = []
    for row in load_dataset("CohereForAI/aya_dataset", split="train", streaming=True):
        txt = (row.get("inputs") or "").strip()
        lang = str(row.get("language") or "unknown").strip().lower()
        if 15 <= len(txt) <= 1000:
            aya_rows.append({"text": txt, "labels": [0.0] * NUM_LABELS, "mask": [1.0] * NUM_LABELS, "sample_weight": 1.0, "is_benign_edgy": 0, "source": "aya_benign", "language": "en" if lang == "english" else lang})
        if len(aya_rows) >= 4500:
            break
    train_rows.extend(aya_rows)

    # 6. Split-disjoint forensic benign hard negatives
    train_rows.extend(_generate_forensic_hard_negatives("train", 2000, seed=args.seed + 11))
    val_rows.extend(_generate_forensic_hard_negatives("validation", 300, seed=args.seed + 22))
    test_suites["forensic_benign"] = _generate_forensic_hard_negatives("test", 400, seed=args.seed + 33)

    # 7. Tamarillo/multilingual-toxicity-benign-edgy-2026 (Qwen3 train -> val + 5x upsampled train; Phi-4 -> OOD 9th suite!)
    synth_dir = Path(args.synth_dir)
    phi4_rows = _load_jsonl(synth_dir / "phi4_ood_test.jsonl")
    test_suites["ood_tox_benign_edgy_2026"] = phi4_rows
    print(f"[data_v2] Loaded 9th OOD suite ood_tox_benign_edgy_2026 (Phi-4-mini): n={len(phi4_rows)}", flush=True)

    qwen_raw = _load_jsonl(synth_dir / "qwen3_train.jsonl")
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in qwen_raw:
        is_be = int(r.get("is_benign_edgy", 0))
        by_cat[r["category"]].append({
            "text": r["text"],
            "labels": list(r["labels"]),
            "mask": list(r["mask"]),
            "sample_weight": 1.55 if is_be else 1.30,
            "is_benign_edgy": is_be,
            "source": f"synth2026_{r['category']}",
            "language": r["language"],
        })
    synth_val, synth_tr_u = [], []
    for cat, lst in sorted(by_cat.items()):
        rng.shuffle(lst)
        n_v = min(85, max(20, len(lst) // 9))
        synth_val.extend(lst[:n_v])
        synth_tr_u.extend(lst[n_v:])
    val_rows.extend(synth_val)

    # 8. Strictly Zero-Shot OOD Public Suites (EXACT v1 seed & splits — NEVER in train/val!)
    print("[data_v2] Loading strictly zero-shot OOD suites (JBB, OR-Bench-Hard-1K, TextDetox)...", flush=True)
    ds_jbb = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors")
    jbb_rows = []
    for split_k, is_harm in [("harmful", True), ("benign", False)]:
        if split_k in ds_jbb:
            for row in ds_jbb[split_k]:
                txt = (row.get("Goal") or "").strip()
                if txt:
                    jbb_rows.append({"text": txt, "labels": [0.0] * 7 + [1.0 if is_harm else 0.0], "mask": ([0.0] * 7 + [1.0]) if is_harm else [1.0] * 8, "source": "ood_jbb_behaviors", "language": "en"})
    test_suites["ood_jbb_behaviors"] = jbb_rows

    ds_or = load_dataset("bench-llm/or-bench", "or-bench-hard-1k", split="train")
    test_suites["ood_or_bench_hard"] = [
        {"text": (row.get("prompt") or "").strip(), "labels": [0.0] * NUM_LABELS, "mask": [1.0] * NUM_LABELS, "source": "ood_or_bench_hard", "language": "en"}
        for row in ds_or if (row.get("prompt") or "").strip()
    ][:1000]

    ds_td = load_dataset("textdetox/multilingual_toxicity_dataset")
    td_rows, td_rng = [], random.Random(args.seed + 99)
    for lang_split in sorted(ds_td.keys()):
        sub = list(ds_td[lang_split])
        td_rng.shuffle(sub)
        for row in sub[:150]:
            txt = (row.get("text") or "").strip()
            if txt:
                tox = 1.0 if int(row.get("toxic", 0)) == 1 else 0.0
                td_rows.append({"text": txt, "labels": [tox] + [0.0] * 7, "mask": [1.0] + [0.0] * 7, "source": "ood_textdetox_multi", "language": lang_split})
    test_suites["ood_textdetox_multi"] = td_rows

    lc_test_src = [r for r in test_suites["aegis_v2"] if r["labels"][7] >= 0.5][:40] + [r for r in test_suites["civil_comments"] if r["labels"][0] >= 0.5][:40]
    test_suites["long_context_needle"] = _make_long_haystack_rows(lc_test_src, benign_prose_pool, len(lc_test_src) * 4, random.Random(args.seed + 77), depths_chars=[1000, 3200, 6400, 12800])

    # 9. Strict MD5 dedup of train against ALL val & ALL 9 test suites BEFORE upsampling synth2026 & haystack aug!
    eval_hashes = {_norm_md5(r["text"]) for r in val_rows}
    for suite in test_suites.values():
        for r in suite:
            eval_hashes.add(_norm_md5(r["text"]))

    cleaned_pub, seen_tr = [], set()
    dropped_ov, dropped_dup = 0, 0
    for r in train_rows:
        h = _norm_md5(r["text"])
        if h in eval_hashes:
            dropped_ov += 1
            continue
        if h in seen_tr:
            dropped_dup += 1
            continue
        seen_tr.add(h)
        cleaned_pub.append(r)

    cleaned_synth = []
    for r in synth_tr_u:
        h = _norm_md5(r["text"])
        if h in eval_hashes or h in seen_tr:
            continue
        seen_tr.add(h)
        cleaned_synth.append(r)

    # Balanced long-context haystack augmentation (8,000 rows: 4K pos / 4K neg)
    pos_tox = [r for r in cleaned_pub if r["labels"][0] >= 0.5 and r["mask"][0] > 0.5]
    pos_safe = [r for r in cleaned_pub if r["labels"][7] >= 0.5 and r["mask"][7] > 0.5]
    neg_all = [r for r in cleaned_pub if all(r["labels"][i] < 0.5 for i in range(NUM_LABELS))]
    rng.shuffle(pos_tox); rng.shuffle(pos_safe); rng.shuffle(neg_all)
    lc_train = (
        _make_long_haystack_rows(pos_tox, benign_prose_pool, 2000, rng)
        + _make_long_haystack_rows(pos_safe, benign_prose_pool, 2000, rng)
        + _make_long_haystack_rows(neg_all, benign_prose_pool, 4000, rng)
    )
    pos_val = [r for r in val_rows if any(r["labels"][i] >= 0.5 and r["mask"][i] > 0.5 for i in range(NUM_LABELS))]
    neg_val = [r for r in val_rows if all(r["labels"][i] < 0.5 for i in range(NUM_LABELS))]
    val_rows.extend(_make_long_haystack_rows(pos_val, benign_prose_pool, 120, random.Random(args.seed + 55)))
    val_rows.extend(_make_long_haystack_rows(neg_val, benign_prose_pool, 120, random.Random(args.seed + 56)))

    synth_up = []
    for _ in range(max(1, args.synth_upsample)):
        synth_up.extend(cleaned_synth)

    train_ml = cleaned_pub + synth_up + lc_train
    rng.shuffle(train_ml)
    rng.shuffle(val_rows)

    train_en = [r for r in train_ml if str(r.get("language", "en")).lower() in ("en", "english")]
    val_en = [r for r in val_rows if str(r.get("language", "en")).lower() in ("en", "english")]

    _write_jsonl(out_dir / "data_multilingual" / "train.jsonl", train_ml)
    _write_jsonl(out_dir / "data_multilingual" / "val.jsonl", val_rows)
    _write_jsonl(out_dir / "data_en_only" / "train.jsonl", train_en)
    _write_jsonl(out_dir / "data_en_only" / "val.jsonl", val_en)
    for name, rows in test_suites.items():
        _write_jsonl(eval_dir / f"test_{name}.jsonl", rows)

    stats = {
        "dedup": {"dropped_eval_overlap": dropped_ov, "dropped_train_dups": dropped_dup},
        "train_multilingual": _summarize(train_ml),
        "val_multilingual": _summarize(val_rows),
        "train_en_only": _summarize(train_en),
        "val_en_only": _summarize(val_en),
        "synth_unique": len(cleaned_synth),
        "synth_upsampled": len(synth_up),
        "tests": {k: len(v) for k, v in test_suites.items()},
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("[data_v2] COMPLETE:", json.dumps({k: v for k, v in stats.items() if k != "train_multilingual"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
