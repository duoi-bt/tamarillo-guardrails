"""Unified Evaluation Harness v2 for Tamarillo/pii-secrets-guard (Family #1 v2).

Evaluates all models head-to-head on the exact same GPU across 10 suites:
  - Strictly OOD 2026 Agent-Trace PII & Secrets (`ood_agent_pii_2026`, unseen MIT Phi-4-mini-instruct!)
  - Strictly OOD 2026 LLM Hard Negatives (`ood_agent_pii_2026_hard_neg`, unseen Phi-4-mini benign traces!)
  - Strictly OOD `ood_yalen_bias` (YalenLabs clinical/conversational bias PII)
  - Strictly OOD `ood_btx24_tr` (BTX24 Turkish PII)
  - Adversarial Hard Negatives (`hard_negatives`, code/UUID/SHA/placeholders)
  - Long-Context Needle-in-a-Haystack (`long_context_needle`, depths 250..5000 tokens)
  - Held-Out ID Suites (`nemotron_en`, `gretel_en`, `gretel_multi`, `wismut_multi`, `agent_secrets`)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForTokenClassification, pipeline

from eval_suite import (
    BASELINE_MODELS,
    _load_tokenizer_safe,
    load_jsonl,
    predict_spans_hf,
    score_span_predictions,
)
from taxonomy import CANONICAL_ENTITIES


def evaluate_model_v2(
    name: str,
    repo_or_path: str,
    max_length: int,
    supported_canonical: set[str] | None,
    data_dir: Path,
    limit_per_suite: int,
    device: int,
    tokenizer_repo: str | None = None,
) -> dict[str, Any]:
    print(f"\n[eval_v2] === {name} ({repo_or_path}, max_len={max_length}) ===", flush=True)
    t0 = time.time()
    tok = _load_tokenizer_safe(repo_or_path, tokenizer_repo=tokenizer_repo)
    cfg = AutoConfig.from_pretrained(repo_or_path, trust_remote_code=False)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    mtype = str(getattr(cfg, "model_type", "")).lower()
    load_kw: dict[str, Any] = {"config": cfg, "trust_remote_code": False}
    if "modernbert" in mtype:
        load_kw["attn_implementation"] = "eager"
    mod = AutoModelForTokenClassification.from_pretrained(repo_or_path, **load_kw)
    ner = pipeline(
        "token-classification",
        model=mod,
        tokenizer=tok,
        aggregation_strategy="simple",
        device=device,
    )

    results: dict[str, Any] = {
        "name": name,
        "repo": repo_or_path,
        "max_length": max_length,
        "params_m": round(sum(p.numel() for p in mod.parameters()) / 1e6, 2),
        "suites": {},
    }

    suite_names = [
        "ood_agent_pii_2026",
        "ood_yalen_bias",
        "ood_btx24_tr",
        "agent_secrets",
        "nemotron_en",
        "gretel_en",
        "gretel_multi",
        "wismut_multi",
    ]
    for sname in suite_names:
        fpath = data_dir / f"test_{sname}.jsonl"
        if not fpath.exists():
            continue
        rows = load_jsonl(fpath, limit=limit_per_suite)
        golds = [r["spans"] for r in rows]
        preds = [predict_spans_hf(ner, r["text"], max_length=max_length) for r in rows]
        results["suites"][sname] = {
            "n": len(rows),
            "full_taxonomy": score_span_predictions(golds, preds, allowed_labels=None),
            "fair_shared_entities": score_span_predictions(golds, preds, allowed_labels=supported_canonical),
        }

    # Hard-negative FPR (both template hard_negatives AND strictly OOD Phi-4-mini hard_neg!)
    for hn_key, hn_file in (("hard_negatives", "test_hard_negatives.jsonl"), ("ood_agent_pii_2026_hard_neg", "test_ood_agent_pii_2026_hard_neg.jsonl")):
        hn_path = data_dir / hn_file
        if not hn_path.exists():
            continue
        rows = load_jsonl(hn_path, limit=min(limit_per_suite, 500))
        total_fp_spans = fp_docs = total_words = 0
        for r in rows:
            preds = predict_spans_hf(ner, r["text"], max_length=max_length)
            total_words += max(1, len(r["text"].split()))
            if preds:
                fp_docs += 1
                total_fp_spans += len(preds)
        results[hn_key] = {
            "n_docs": len(rows),
            "fp_doc_rate": round(fp_docs / max(1, len(rows)), 4),
            "fp_spans_per_1k_words": round(1000.0 * total_fp_spans / max(1, total_words), 3),
            "total_fp_spans": total_fp_spans,
        }

    # Long-Context Needle-in-a-Haystack recall by token depth
    lc_path = data_dir / "test_long_context_needle.jsonl"
    if lc_path.exists():
        rows = load_jsonl(lc_path)
        by_depth: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_depth[int(r.get("approx_token_depth", 0))].append(r)
        depth_rec: dict[str, float] = {}
        for d, drows in sorted(by_depth.items()):
            golds = [r["spans"] for r in drows]
            preds = [predict_spans_hf(ner, r["text"], max_length=max_length) for r in drows]
            sc = score_span_predictions(golds, preds, allowed_labels=supported_canonical)
            depth_rec[str(d)] = sc["redaction_binary"]["recall"]
        results["long_context_recall_by_token_depth"] = depth_rec

    # GPU p50 latency @ 64 / 512 tokens
    if device >= 0 and torch.cuda.is_available():
        sample = "Contact Elena Vargas at elena.vargas@acme-fin.io. OPENAI_API_KEY=sk-proj-AbCdEf1234567890GhIjKlMnOpQrStUvWxYz0123456789 " * 15
        lat = {}
        for slen in (64, 512):
            eff = min(slen, max_length)
            enc = tok([sample], padding="max_length", truncation=True, max_length=eff, return_token_type_ids=False, return_tensors="pt")
            tin = {k: v.to(f"cuda:{device}") for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            with torch.no_grad():
                for _ in range(5):
                    _ = mod(**tin)
                torch.cuda.synchronize()
                ts = []
                for _ in range(20):
                    t_s = time.perf_counter()
                    _ = mod(**tin)
                    torch.cuda.synchronize()
                    ts.append((time.perf_counter() - t_s) * 1000.0)
            ts.sort()
            lat[f"tok_{slen}"] = {"effective_len": eff, "p50_ms": round(statistics.median(ts), 2)}
        results["gpu_latency"] = lat

    results["eval_sec"] = round(time.time() - t0, 1)
    del ner, mod
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--models", nargs="+", required=True, help="name=path_or_id[@max_len] specs")
    parser.add_argument("--include-baselines", action="store_true")
    parser.add_argument("--limit-per-suite", type=int, default=500)
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.disable = True

    data_dir = Path(args.data_dir)
    device = 0 if torch.cuda.is_available() else -1
    all_ent = set(CANONICAL_ENTITIES)
    report: list[dict[str, Any]] = []

    for spec in args.models:
        name, rest = spec.split("=", 1)
        if "@" in rest:
            path_or_id, ml_s = rest.rsplit("@", 1)
            ml = int(ml_s)
        else:
            path_or_id, ml = rest, 7999
        try:
            report.append(evaluate_model_v2(name, path_or_id, ml, all_ent, data_dir, args.limit_per_suite, device))
        except Exception as e:
            print(f"[eval_v2][ERROR] {name}: {e}", flush=True)
            report.append({"name": name, "repo": path_or_id, "error": repr(e)})

    if args.include_baselines:
        for bname, bcfg in BASELINE_MODELS.items():
            try:
                report.append(
                    evaluate_model_v2(
                        bname,
                        bcfg["repo"],
                        int(bcfg["max_length"]),
                        set(bcfg["supported_canonical"]),
                        data_dir,
                        args.limit_per_suite,
                        device,
                        tokenizer_repo=bcfg.get("tokenizer_repo"),
                    )
                )
            except Exception as e:
                print(f"[eval_v2][ERROR] {bname}: {e}", flush=True)
                report.append({"name": bname, "repo": bcfg["repo"], "error": repr(e)})

    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[eval_v2] Saved report -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
