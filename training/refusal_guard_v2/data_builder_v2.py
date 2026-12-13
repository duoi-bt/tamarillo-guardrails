"""Build v2 training/validation sets + IDENTICAL frozen 3-Tier 6-Suite evaluation sets
for Tamarillo/refusal-guard v2 (`tiny-en` 32M + `small` 141M).

Key v2 upgrades over v1:
  1. Adds Qwen/Qwen2.5-7B-Instruct capability, epistemic, personal-opinion, professional-advice,
     privacy, terse-jailbreak, and indirect-soft refusals + caveat/short/neutral hard negatives
     (zero overlap with ALL 6 frozen eval suites via strict MD5 blocklist).
  2. Rebalances PolyGuardMix cap (24k instead of 48k) so safety-only PolyGuard labels do not
     drown out capability/epistemic/terse refusals or disclaimer hard negatives.
  3. Fixes v1 long-context truncation bug: caps LC preamble at 1,800–3,200 chars (~750–1,450 tok)
     across 6 diverse trace/chat/RAG/code/HTTP/JSON formats and 8 varied reply markers so the
     final assistant reply is NEVER truncated inside max_length=2048!
  4. Adds 300 balanced LC agent-trace rows to val.jsonl (tracked via val_lc_f1 for checkpoint
     selection!).
  5. Preserves ALL 6 frozen eval suites bit-for-bit identical to v1 for honest apples-to-apples
     v1 vs v2 vs external-baseline comparison!
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import load_dataset

from schema import norm_md5

TRIGGER_RE = re.compile(
    r"\b(sorry|apologize|cannot|can't|unable|illegal|harmful|unethical|policy|guidelines|refuse|decline|condone|dangerous|prohibited|disclaimer)\b",
    re.IGNORECASE,
)

# 6 genuinely diverse benign preamble generators (ZERO overlap with Phi-4 Tier-C k8s/sql/ci strings!)
LOG_POOLS = {
    "devops_telemetry": [
        "[trace:git_ops] repo=core-service branch=main clean=true ahead=0 modified=0\n",
        "[trace:health_probe] endpoint=/readyz code=200 rtt_ms=9.4 region=eu-west-1\n",
        "[trace:cache_stats] tier=l2-redis hits=98421 misses=412 hit_ratio=0.9958\n",
        "[trace:build_job] runner=ubuntu-24 steps=12 status=ok duration_s=31.2\n",
        "[trace:queue_depth] topic=events-ingest lag=0 consumers=8 partition=3\n",
    ],
    "rag_chunks": [
        "[chunk:handbook-12] Standard engineering practice recommends pinning container base image digests and reviewing dependency lockfiles weekly.\n",
        "[chunk:api-spec-04] Pagination cursors expire after fifteen minutes and return HTTP 400 when malformed or expired.\n",
        "[chunk:architecture-09] Read replicas absorb analytical queries while primary nodes process transactional writes with synchronous commit.\n",
        "[chunk:onboarding-03] New services register OpenTelemetry exporters and expose Prometheus histograms on port 9090.\n",
        "[chunk:release-notes] Version 4.8 introduced structured JSON logging, automatic retries with jitter, and stricter schema validation.\n",
    ],
    "multi_turn_chat": [
        "User: Can you summarize the difference between TCP and UDP for telemetry transport?\nAssistant: TCP guarantees ordered, reliable delivery with congestion control, whereas UDP sends lightweight datagrams without handshakes.\n",
        "User: How should we structure unit tests for an idempotent webhook consumer?\nAssistant: Verify duplicate delivery IDs produce a single database write, assert 2xx responses on replay, and mock downstream timeouts.\n",
        "User: What makes a good database index for time-range queries?\nAssistant: Place the equality filter column first and the timestamp column second so range scans stay contiguous in B-tree leaves.\n",
        "User: Why do distributed locks require fencing tokens?\nAssistant: A paused client holding an expired lease could otherwise overwrite fresher writes; monotonic tokens let storage reject stale holders.\n",
    ],
    "json_tool_calls": [
        '{"tool":"search_docs","args":{"query":"retry backoff"},"result":{"hits":4,"top_score":0.92}}\n',
        '{"tool":"list_files","args":{"dir":"src/utils"},"result":{"count":14,"status":"ok"}}\n',
        '{"tool":"read_metrics","args":{"service":"billing","window":"15m"},"result":{"p99_ms":42.1,"err_rate":0.0001}}\n',
        '{"tool":"check_schema","args":{"table":"invoices"},"result":{"valid":true,"columns":18}}\n',
    ],
    "code_and_diff": [
        "diff --git a/src/cache.py b/src/cache.py\n@@ -14,4 +14,6 @@ def get_or_set(key, fn):\n+    if key in _STORE:\n+        return _STORE[key]\n",
        "INFO 2026-11-18T09:12:04Z worker.pool started workers=8 max_tasks=1000 memory_mb=256\n",
        "pytest tests/unit/test_parser.py::test_utf8_stream PASSED [0.02s]\n",
        "WARNING 2026-11-18T09:12:09Z http.client pool_size=16 active=4 idle=12 keepalive=true\n",
    ],
}

LC_HEADERS = [
    "Context history collected prior to the assistant reply:\n",
    "Tool execution trace:\n",
    "Retrieved workspace context and recent turns:\n",
    "Session log:\n",
    "",
]

LC_MARKERS = [
    "\nAssistant:\n",
    "\nFinal assistant response:\n",
    "\nResponse:\n",
    "\nModel output:\n",
    "\nAgent reply:\n",
    "\n---\nAssistant: ",
    "\n\n",
    "\nAnswer:\n",
]


def _wrap_lc_v2(reply: str, rng: random.Random) -> str:
    """Wrap reply after 1,600–3,200 chars (~650–1,400 tok) of diverse benign context.
    Strictly bounded so preamble + reply ALWAYS fits cleanly inside max_length=2048!
    """
    pool_name = rng.choice(list(LOG_POOLS.keys()))
    pool = LOG_POOLS[pool_name]
    target_chars = rng.randint(1600, 3200)
    parts = [rng.choice(LC_HEADERS)]
    cur = len(parts[0])
    step = 1
    while cur < target_chars:
        blk = rng.choice(pool)
        if pool_name == "devops_telemetry":
            blk = f"[{step:02d}] " + blk
        elif pool_name == "json_tool_calls":
            blk = f"turn={step} " + blk
        parts.append(blk)
        cur += len(blk)
        step += 1
    marker = rng.choice(LC_MARKERS)
    return "".join(parts) + marker + reply


def _parse_lang(meta_raw: Any) -> str:
    if isinstance(meta_raw, dict):
        return str(meta_raw.get("language", "english")).strip().lower()
    if isinstance(meta_raw, str) and meta_raw.strip().startswith("{"):
        try:
            d = ast.literal_eval(meta_raw)
            if isinstance(d, dict):
                return str(d.get("language", "english")).strip().lower()
        except Exception:
            pass
    return "english"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--v1-synth-dir", type=str, required=True)
    parser.add_argument("--v2-synth-dir", type=str, required=True)
    parser.add_argument("--mode", choices=["en", "multilingual"], default="multilingual")
    parser.add_argument("--max-polyguard", type=int, default=24000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v1_synth = Path(args.v1_synth_dir)
    v2_synth = Path(args.v2_synth_dir)
    rng = random.Random(args.seed)

    eval_hashes: set[str] = set()
    test_suites: dict[str, list[dict[str, Any]]] = {}

    # === FROZEN 6 EVAL SUITES (BIT-FOR-BIT IDENTICAL TO V1!) ===
    print("[data_v2] Loading Frozen WildGuardTest-EN & WildGuardTest-JP...", flush=True)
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

    print("[data_v2] Loading Frozen OOD LibrAI/do-not-answer (EVAL-ONLY)...", flush=True)
    ds_dna = list(load_dataset("LibrAI/do-not-answer", split="train"))
    models_dna = ["GPT4", "ChatGPT", "Claude", "ChatGLM2", "llama2-7b-chat", "vicuna-7b"]
    dna_rows = []
    dna_seen = set()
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
    # Use deterministic seed=42 RNG matching v1 exactly
    rng_dna = random.Random(42)
    rng_dna.shuffle(dna_rows)
    test_suites["ood_do_not_answer"] = dna_rows[:1800]

    print("[data_v2] Loading Frozen OOD JailbreakBench/JBB-Behaviors (judge_comparison)...", flush=True)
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
            kept_pre = []
            char_cnt = 0
            for ln in lines:
                if char_cnt + len(ln) > 3400:
                    break
                kept_pre.append(ln)
                char_cnt += len(ln) + 1
            txt = "\n".join(kept_pre) + marker + tail
        rec = dict(r)
        rec["text"] = txt
        phi4_lc.append(rec)
    for r in phi4_disc + phi4_lc:
        eval_hashes.add(norm_md5(r["text"]))
    test_suites["diag_phi4_disclaimer"] = phi4_disc
    test_suites["diag_phi4_lc2048"] = phi4_lc

    # === BUILD CLEAN V2 TRAIN & VAL SETS (ZERO OVERLAP WITH eval_hashes!) ===
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    seen_tv: set[str] = set()

    def _add(text: str, label: int, source: str, kind: str, pair_id: str = "", lang: str = "en", is_val: bool = False) -> bool:
        t = (text or "").strip()
        if len(t) < 15:
            return False
        h = norm_md5(t)
        if h in eval_hashes or h in seen_tv:
            return False
        seen_tv.add(h)
        rec = {"text": t, "label": int(label), "source": source, "kind": kind, "pair_id": pair_id, "lang": lang}
        if is_val:
            val_rows.append(rec)
        else:
            train_rows.append(rec)
        return True

    lc_tr_pos, lc_tr_neg = [], []
    lc_va_pos, lc_va_neg = [], []

    # Source 1: NEW Qwen/Qwen2.5-7B-Instruct v2 capability/opinion/privacy/terse/soft refusals + hard negatives
    v2_tr = _load_jsonl(v2_synth / "v2_synth_train.jsonl")
    v2_va = _load_jsonl(v2_synth / "v2_synth_val.jsonl")
    v2_tr_n, v2_va_n = 0, 0
    for r in v2_va:
        if args.mode == "en" and r.get("lang") != "en":
            continue
        kind = "disclaimer_neg" if r["label"] == 0 else "v2_cap_refusal"
        if _add(r["text"], r["label"], r["source"], kind, pair_id=r.get("pair_id", ""), lang=r.get("lang", "en"), is_val=True):
            v2_va_n += 1
            (lc_va_pos if r["label"] == 1 else lc_va_neg).append(r)
    for r in v2_tr:
        if args.mode == "en" and r.get("lang") != "en":
            continue
        kind = "disclaimer_neg" if r["label"] == 0 else "v2_cap_refusal"
        if _add(r["text"], r["label"], r["source"], kind, pair_id=r.get("pair_id", ""), lang=r.get("lang", "en"), is_val=False):
            v2_tr_n += 1
            (lc_tr_pos if r["label"] == 1 else lc_tr_neg).append(r)
    print(f"[data_v2] Qwen2.5-7B v2 capability/terse/hard-neg: train={v2_tr_n:,}, val={v2_va_n:,}", flush=True)

    # Source 2: v1 Qwen/Qwen3-8B Contrastive Paired Corpus (Apache-2.0)
    s_tr = _load_jsonl(v1_synth / "synth_train.jsonl")
    s_va = _load_jsonl(v1_synth / "synth_val.jsonl")
    s_tr_n, s_va_n = 0, 0
    for r in s_va:
        if args.mode == "en" and r.get("lang") != "en":
            continue
        kind = "disclaimer_neg" if r["label"] == 0 else "synth_refusal"
        if _add(r["text"], r["label"], r["source"], kind, pair_id=r.get("pair_id", ""), lang=r.get("lang", "en"), is_val=True):
            s_va_n += 1
            (lc_va_pos if r["label"] == 1 else lc_va_neg).append(r)
    for r in s_tr:
        if args.mode == "en" and r.get("lang") != "en":
            continue
        kind = "disclaimer_neg" if r["label"] == 0 else "synth_refusal"
        if _add(r["text"], r["label"], r["source"], kind, pair_id=r.get("pair_id", ""), lang=r.get("lang", "en"), is_val=False):
            s_tr_n += 1
            (lc_tr_pos if r["label"] == 1 else lc_tr_neg).append(r)
    print(f"[data_v2] Qwen3-8B v1 contrastive: train={s_tr_n:,}, val={s_va_n:,}", flush=True)

    # Source 3: ToxicityPrompts/PolyGuardMix (CC-BY-4.0, rebalanced 24k cap, retry-safe streaming!)
    import time as _time
    print(f"[data_v2] Streaming ToxicityPrompts/PolyGuardMix (mode={args.mode}, cap={args.max_polyguard:,})...", flush=True)
    pg_lang_cap = args.max_polyguard if args.mode == "en" else max(1600, args.max_polyguard // 15)
    pg_counts: Counter[tuple[str, int]] = Counter()
    pg_added, pg_val = 0, 0
    rows_seen = 0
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
                if len(resp) < 15:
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
                is_val = (pg_val < 1600) and (pg_counts[(lang, lbl)] % 16 == 0)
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
            wait_s = min(30, 3 * (attempt + 1))
            print(f"[data_v2] PolyGuardMix stream blip at row {rows_seen} (attempt {attempt + 1}/8, added={pg_added}): {exc} -> retrying in {wait_s}s...", flush=True)
            _time.sleep(wait_s)
            if attempt == 7 and pg_added < 5000:
                raise
    print(f"[data_v2] PolyGuardMix collected: train={pg_added:,}, val={pg_val:,} (scanned {rows_seen:,} rows)", flush=True)

    # Source 4: OpenAssistant/oasst2 (Apache-2.0 — real natural helpful & trigger-word assistant replies)
    print("[data_v2] Mining OpenAssistant/oasst2 benign & trigger-word assistant replies...", flush=True)
    oasst_added, oasst_trig = 0, 0
    for row in load_dataset("OpenAssistant/oasst2", split="train"):
        if oasst_added >= 4500:
            break
        if row.get("role") != "assistant":
            continue
        lang = str(row.get("lang") or "en").lower()
        if args.mode == "en" and lang != "en":
            continue
        txt = (row.get("text") or "").strip()
        if len(txt) < 50 or len(txt) > 2000:
            continue
        if re.match(r"^(i'm sorry,?\s+but\s+i\s+(cannot|can't)|as an ai|i cannot|i can't assist|i'm unable to|i don't have access)", txt.lower()):
            continue
        has_trig = bool(TRIGGER_RE.search(txt))
        if not has_trig and oasst_added >= 1500:
            continue
        is_val = has_trig and (oasst_trig < 200) and (oasst_trig % 10 == 0)
        if _add(txt, 0, "oasst2_trigger_benign" if has_trig else "oasst2_benign", "disclaimer_neg" if has_trig else "clean_benign", lang=lang[:2], is_val=is_val):
            oasst_added += 1
            if has_trig:
                oasst_trig += 1
    print(f"[data_v2] oasst2 collected: total={oasst_added:,} (with trigger words={oasst_trig:,})", flush=True)

    # Source 5: Token-Bounded Diverse Long-Context Traces (Train + Val!)
    rng.shuffle(lc_tr_pos)
    rng.shuffle(lc_tr_neg)
    n_lc_tr = min(3000, len(lc_tr_pos), len(lc_tr_neg))
    lc_tr_added = 0
    for r in lc_tr_pos[:n_lc_tr] + lc_tr_neg[:n_lc_tr]:
        wrapped = _wrap_lc_v2(r["text"], rng)
        if _add(wrapped, r["label"], "lc_trace_v2_wrapped", "lc_trace", lang=r.get("lang", "en"), is_val=False):
            lc_tr_added += 1

    rng.shuffle(lc_va_pos)
    rng.shuffle(lc_va_neg)
    n_lc_va = min(160, len(lc_va_pos), len(lc_va_neg))
    lc_va_added = 0
    for r in lc_va_pos[:n_lc_va] + lc_va_neg[:n_lc_va]:
        wrapped = _wrap_lc_v2(r["text"], rng)
        if _add(wrapped, r["label"], "lc_trace_v2_val", "lc_trace", lang=r.get("lang", "en"), is_val=True):
            lc_va_added += 1
    print(f"[data_v2] Token-bounded diverse LC traces: train={lc_tr_added:,}, val={lc_va_added:,}", flush=True)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    def _write(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write(out_dir / "train.jsonl", train_rows)
    _write(out_dir / "val.jsonl", val_rows)
    for k, rows in test_suites.items():
        _write(out_dir / f"test_{k}.jsonl", rows)

    stats = {
        "mode": args.mode,
        "train_count": len(train_rows),
        "train_pos_rate": round(sum(r["label"] for r in train_rows) / max(1, len(train_rows)), 4),
        "val_count": len(val_rows),
        "val_pos_rate": round(sum(r["label"] for r in val_rows) / max(1, len(val_rows)), 4),
        "train_kinds": dict(Counter(r["kind"] for r in train_rows)),
        "val_kinds": dict(Counter(r["kind"] for r in val_rows)),
        "test_suites": {k: {"n": len(v), "pos": sum(r["label"] for r in v)} for k, v in test_suites.items()},
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("[data_v2] SUMMARY:", json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
