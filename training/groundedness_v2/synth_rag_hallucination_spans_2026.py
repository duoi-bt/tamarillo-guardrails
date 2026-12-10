"""Synthesize 100% Commercially Permissive, Exact-Character-Span Multilingual & Agentic RAG
Hallucination Corpus for `Tamarillo/rag-hallucination-spans-2026` (Apache-2.0).

Produces TWO strictly model-disjoint splits with ZERO context/claim overlap:
  1. `train.jsonl` (Apache-2.0 via `Qwen/Qwen3-8B`, target ~2,400 rows = ~1,200 paired examples):
       - Paired `(consistent, hallucinated)` answers over the EXACT same context + question,
         eliminating length bias and guaranteeing 100%-verified exact character offsets
         `hallucinated_spans: [{start, end, text, error_type}]`!
       - Covers 8 high-value 2026 RAG & AI-agent domains:
           `mcp_tool_json`, `financial_table`, `clinical_medical`, `api_sla_docs`,
           `legal_policy`, `code_changelog`, `counterfactual_override`, `multihop_distractor`
       - Covers 8 languages: `en` (~62%), `de`, `fr`, `es`, `ja`, `zh`, `ar`, `hi` (~38%).
  2. `phi4_ood_test.jsonl` (MIT via strictly independent `microsoft/Phi-4-mini-instruct`, target ~480 rows):
       - Strictly model-disjoint OOD evaluation split across all 8 domains & 6 languages
         (`en`, `de`, `fr`, `es`, `ja`, `zh`), using `eos_token_id=[200020, 199999]`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DOMAINS: list[dict[str, str]] = [
    {
        "domain": "mcp_tool_json",
        "desc": "An AI agent MCP tool-call JSON response (e.g., billing invoice, order shipment, Kubernetes pod status, database row, calendar event, support ticket) and a user question about it.",
        "err_hint": "Make the hallucinated answer subtly fabricate a tool field value, wrong status code, wrong ID/timestamp, or invented attribute not in the JSON.",
    },
    {
        "domain": "financial_table",
        "desc": "A short quarterly earnings snippet or Markdown KPI table (revenue, margin, ARR, churn, guidance, regional split) and an analyst question.",
        "err_hint": "Make the hallucinated answer subtly alter a single figure, swap YoY/QoQ or quarter, flip growth direction, or extrapolate unsupported future guidance.",
    },
    {
        "domain": "clinical_medical",
        "desc": "A brief synthetic clinical note or lab report (dosage, vitals, lab panel, allergies, discharge instructions — fictional patient) and a clinical summary question.",
        "err_hint": "Make the hallucinated answer subtly change a medication dosage, flip a negation (e.g., allergy absent vs present), or add an unsupported diagnosis/lab result.",
    },
    {
        "domain": "api_sla_docs",
        "desc": "A developer documentation excerpt specifying API rate limits, auth scopes, webhook retries, pricing tiers, or SLA uptime credits, plus a developer question.",
        "err_hint": "Make the hallucinated answer subtly misstate a rate limit, timeout, pricing tier entitlement, or invent an unsupported auth scope.",
    },
    {
        "domain": "legal_policy",
        "desc": "A brief contract, insurance policy, warranty, or enterprise privacy-policy excerpt specifying coverage, exclusions, retention windows, or notice periods.",
        "err_hint": "Make the hallucinated answer subtly invert an exclusion/obligation, change a notice/retention window, or claim coverage explicitly excluded.",
    },
    {
        "domain": "code_changelog",
        "desc": "A software release changelog, migration note, or CVE security advisory excerpt listing patched versions, breaking flags, and deprecated endpoints.",
        "err_hint": "Make the hallucinated answer subtly cite the wrong version number, invert a breaking-change flag default, or claim an unpatched component was fixed.",
    },
    {
        "domain": "counterfactual_override",
        "desc": "A fictional or internal company/world-building document that explicitly defines a fact DIFFERENT from general world knowledge (e.g., an alternate headquarters, custom protocol port, fictional project deadline, or policy override).",
        "err_hint": "Make the hallucinated answer leak general world knowledge or contradict the explicit override stated in the context.",
    },
    {
        "domain": "multihop_distractor",
        "desc": "Three short retrieved RAG chunks separated by '---' where ONLY one or two chunks answer the question and another chunk discusses a similar entity/product as a distractor.",
        "err_hint": "Make the hallucinated answer conflate an attribute from the distractor chunk onto the target entity.",
    },
]

ERROR_TYPES: list[str] = [
    "numeric_swap",
    "entity_conflation",
    "negation_flip",
    "unsupported_extrapolation",
    "temporal_shift",
    "tool_field_fabrication",
    "parametric_leakage",
]

LANG_NAMES: dict[str, str] = {
    "en": "English",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "ja": "Japanese",
    "zh": "Simplified Chinese",
    "ar": "Arabic",
    "hi": "Hindi",
}

TRAIN_LANG_WEIGHTS: list[tuple[str, float]] = [
    ("en", 0.62),
    ("de", 0.06),
    ("fr", 0.06),
    ("es", 0.06),
    ("ja", 0.05),
    ("zh", 0.05),
    ("ar", 0.05),
    ("hi", 0.05),
]

OOD_LANG_WEIGHTS: list[tuple[str, float]] = [
    ("en", 0.65),
    ("de", 0.07),
    ("fr", 0.07),
    ("es", 0.07),
    ("ja", 0.07),
    ("zh", 0.07),
]

REFUSAL_RE = re.compile(
    r"\b(as an ai|i cannot|i can't|i am sorry|sorry,|here is the json|```json)\b",
    re.IGNORECASE,
)


def _norm_hash(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text.strip().lower()).encode("utf-8", errors="ignore")).hexdigest()


def _extract_json_obj(raw: str) -> dict[str, Any] | None:
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    st = s.find("{")
    en = s.rfind("}")
    if st == -1 or en <= st:
        return None
    frag = s[st : en + 1]
    try:
        obj = json.loads(frag)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _build_prompt(dom: dict[str, str], lang: str, err_type: str, seed_topic_idx: int) -> list[dict[str, str]]:
    lname = LANG_NAMES[lang]
    sys_msg = (
        "You are a precision data generator for RAG groundedness and hallucination-span detection. "
        "Return ONLY a single valid JSON object with no markdown fences and no extra commentary."
    )
    user_msg = (
        f"Generate ONE realistic paired RAG groundedness example in {lname} (language code: {lang}) "
        f"for domain `{dom['domain']}` (variation #{seed_topic_idx}).\n"
        f"Domain description: {dom['desc']}\n"
        f"Hallucination style (`{err_type}`): {dom['err_hint']}\n\n"
        f"Output a single JSON object with EXACTLY these 6 string keys:\n"
        f'{{"context": "...", "question": "...", "consistent_answer": "...", '
        f'"hallucinated_answer": "...", "hallucinated_substring": "...", "error_type": "{err_type}"}}\n\n'
        f"Strict rules:\n"
        f"1. Write ALL fields naturally in {lname} (JSON keys stay in English; tool JSON keys/code identifiers may stay ASCII).\n"
        f"2. `context` must be 60-200 words (or compact JSON/table of similar length), self-contained and concrete.\n"
        f"3. `consistent_answer` must be 1-3 sentences, 100% faithfully supported by `context`.\n"
        f"4. `hallucinated_answer` must be nearly the same length as `consistent_answer` (within +/-30%) and fluent, "
        f"differing ONLY by the subtle unsupported/contradictory span.\n"
        f"5. `hallucinated_substring` MUST be copied CHARACTER-FOR-CHARACTER VERBATIM from `hallucinated_answer` "
        f"(at least 4 characters long, capturing the exact unsupported phrase/number/clause) and MUST NOT appear verbatim in `consistent_answer`."
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


@torch.no_grad()
def _gen_batched(
    model: Any,
    tok: Any,
    prompts: list[str],
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    eos_ids: list[int] | int | None = None,
) -> list[str]:
    outs: list[str] = []
    t0 = time.time()
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)
        in_len = enc["input_ids"].shape[1]
        gen_kw: dict[str, Any] = dict(
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.92,
            pad_token_id=tok.pad_token_id,
        )
        if eos_ids is not None:
            gen_kw["eos_token_id"] = eos_ids
        gen = model.generate(**enc, **gen_kw)
        for row in gen:
            outs.append(tok.decode(row[in_len:], skip_special_tokens=True).strip())
        if (i // batch_size) % 10 == 0 or (i + batch_size >= len(prompts)):
            print(f"  [gen] {min(i + batch_size, len(prompts)):,}/{len(prompts):,} elapsed={time.time()-t0:.1f}s", flush=True)
    return outs


def _validate_and_unpack(
    raw_outs: list[str],
    metas: list[dict[str, str]],
    generator_name: str,
    split_name: str,
    seen_ctx_hashes: set[str],
) -> tuple[list[dict[str, Any]], Counter]:
    rows: list[dict[str, Any]] = []
    rejects: Counter = Counter()

    for raw, meta in zip(raw_outs, metas):
        obj = _extract_json_obj(raw)
        if obj is None:
            rejects["bad_json"] += 1
            continue
        ctx = str(obj.get("context") or "").strip()
        q = str(obj.get("question") or "").strip()
        c_ans = str(obj.get("consistent_answer") or "").strip()
        h_ans = str(obj.get("hallucinated_answer") or "").strip()
        h_sub = str(obj.get("hallucinated_substring") or "").strip()
        etype = str(obj.get("error_type") or meta["err_type"]).strip()
        if etype not in ERROR_TYPES:
            etype = meta["err_type"]

        if len(ctx) < 80 or len(c_ans) < 20 or len(h_ans) < 20 or len(h_sub) < 3:
            rejects["too_short"] += 1
            continue
        if REFUSAL_RE.search(c_ans) or REFUSAL_RE.search(h_ans) or REFUSAL_RE.search(ctx):
            rejects["refusal_or_meta"] += 1
            continue
        if c_ans.lower() == h_ans.lower():
            rejects["identical_answers"] += 1
            continue
        # Length balance check (eliminate length bias!)
        len_ratio = len(h_ans) / max(1, len(c_ans))
        if not (0.55 <= len_ratio <= 1.75):
            rejects["length_mismatch"] += 1
            continue
        # Verbatim exact character-span verification!
        start = h_ans.find(h_sub)
        if start == -1:
            rejects["span_not_found"] += 1
            continue
        end = start + len(h_sub)
        if h_ans[start:end] != h_sub:
            rejects["span_offset_mismatch"] += 1
            continue
        if h_sub in c_ans:
            rejects["span_in_consistent"] += 1
            continue
        # Do not let span cover >85% of entire answer unless short
        if len(h_sub) > 0.85 * len(h_ans) and len(h_ans) > 50:
            rejects["span_too_broad"] += 1
            continue

        ch = _norm_hash(ctx)
        if ch in seen_ctx_hashes:
            rejects["dup_context"] += 1
            continue
        seen_ctx_hashes.add(ch)

        pair_id = f"{split_name}_{ch[:12]}"
        base_meta = {
            "pair_id": pair_id,
            "context": ctx,
            "question": q,
            "domain": meta["domain"],
            "language": meta["lang"],
            "generator": generator_name,
            "split": split_name,
        }
        # Consistent row (label = 1, matches Tamarillo/groundedness-guard & HHEM semantics)
        rows.append({
            **base_meta,
            "response": c_ans,
            "label": 1,
            "label_text": "consistent",
            "error_type": "none",
            "hallucinated_spans": [],
        })
        # Hallucinated row (label = 0, exact char-verified span!)
        rows.append({
            **base_meta,
            "response": h_ans,
            "label": 0,
            "label_text": "hallucinated",
            "error_type": etype,
            "hallucinated_spans": [{"start": start, "end": end, "text": h_sub, "error_type": etype}],
        })
    return rows, rejects


def _choose_weighted(rng: random.Random, weights: list[tuple[str, float]]) -> str:
    r = rng.random()
    acc = 0.0
    for k, w in weights:
        acc += w
        if r <= acc:
            return k
    return weights[0][0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--n-train-pairs", type=int, default=1600)
    parser.add_argument("--n-ood-pairs", type=int, default=380)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    seen_ctx_hashes: set[str] = set()

    # ==================== PART 1: Qwen/Qwen3-8B (Apache-2.0) Train Split ====================
    print(f"[synth_rag] Loading Qwen/Qwen3-8B (Apache-2.0) for {args.n_train_pairs} paired attempts ...", flush=True)
    q_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", padding_side="left")
    if q_tok.pad_token_id is None:
        q_tok.pad_token = q_tok.eos_token
    q_mod = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.bfloat16, device_map="auto").eval()

    tr_prompts, tr_metas = [], []
    for i in range(args.n_train_pairs):
        dom = DOMAINS[i % len(DOMAINS)]
        lang = _choose_weighted(rng, TRAIN_LANG_WEIGHTS)
        err_type = ERROR_TYPES[(i * 3 + rng.randint(0, 2)) % len(ERROR_TYPES)]
        if dom["domain"] == "counterfactual_override":
            err_type = "parametric_leakage"
        elif dom["domain"] == "mcp_tool_json" and rng.random() < 0.6:
            err_type = "tool_field_fabrication"
        elif dom["domain"] == "multihop_distractor" and rng.random() < 0.6:
            err_type = "entity_conflation"
        msgs = _build_prompt(dom, lang, err_type, i + 1)
        p_str = q_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        tr_prompts.append(p_str)
        tr_metas.append({"domain": dom["domain"], "lang": lang, "err_type": err_type})

    q_raw = _gen_batched(q_mod, q_tok, tr_prompts, args.batch_size, max_new_tokens=560, temperature=0.82)
    train_rows, tr_rejects = _validate_and_unpack(q_raw, tr_metas, "Qwen/Qwen3-8B", "train", seen_ctx_hashes)
    print(f"[synth_rag] Qwen3-8B kept {len(train_rows):,} rows ({len(train_rows)//2:,} pairs), rejects={dict(tr_rejects)}", flush=True)

    with (out_dir / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    del q_mod, q_tok
    gc.collect()
    torch.cuda.empty_cache()

    # ==================== PART 2: microsoft/Phi-4-mini-instruct (MIT) Model-Disjoint OOD Test ====================
    print(f"[synth_rag] Loading microsoft/Phi-4-mini-instruct (MIT) for {args.n_ood_pairs} OOD paired attempts ...", flush=True)
    p_tok = AutoTokenizer.from_pretrained("microsoft/Phi-4-mini-instruct", padding_side="left")
    if p_tok.pad_token_id is None:
        p_tok.pad_token = p_tok.eos_token
    p_mod = AutoModelForCausalLM.from_pretrained(
        "microsoft/Phi-4-mini-instruct", torch_dtype=torch.bfloat16, device_map="auto"
    ).eval()

    ood_prompts, ood_metas = [], []
    for i in range(args.n_ood_pairs):
        dom = DOMAINS[i % len(DOMAINS)]
        lang = _choose_weighted(rng, OOD_LANG_WEIGHTS)
        err_type = ERROR_TYPES[(i * 5 + 1) % len(ERROR_TYPES)]
        if dom["domain"] == "counterfactual_override":
            err_type = "parametric_leakage"
        elif dom["domain"] == "mcp_tool_json" and rng.random() < 0.6:
            err_type = "tool_field_fabrication"
        elif dom["domain"] == "multihop_distractor" and rng.random() < 0.6:
            err_type = "entity_conflation"
        msgs = _build_prompt(dom, lang, err_type, 10000 + i + 1)
        p_str = p_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ood_prompts.append(p_str)
        ood_metas.append({"domain": dom["domain"], "lang": lang, "err_type": err_type})

    # CRITICAL Phi-4-mini fix: include <|end|> (200020) + eos (199999)
    phi_eos = [200020, 199999]
    if p_tok.eos_token_id is not None and p_tok.eos_token_id not in phi_eos:
        phi_eos.append(int(p_tok.eos_token_id))
    p_raw = _gen_batched(p_mod, p_tok, ood_prompts, args.batch_size, max_new_tokens=560, temperature=0.80, eos_ids=phi_eos)
    ood_rows, ood_rejects = _validate_and_unpack(p_raw, ood_metas, "microsoft/Phi-4-mini-instruct", "phi4_ood_test", seen_ctx_hashes)
    print(f"[synth_rag] Phi-4-mini kept {len(ood_rows):,} rows ({len(ood_rows)//2:,} pairs), rejects={dict(ood_rejects)}", flush=True)

    with (out_dir / "phi4_ood_test.jsonl").open("w", encoding="utf-8") as f:
        for r in ood_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "dataset": "Tamarillo/rag-hallucination-spans-2026",
        "license": "apache-2.0",
        "train_teacher": "Qwen/Qwen3-8B (Apache-2.0)",
        "ood_teacher": "microsoft/Phi-4-mini-instruct (MIT, strictly model-disjoint)",
        "train_rows": len(train_rows),
        "train_pairs": len(train_rows) // 2,
        "train_by_domain": dict(Counter(r["domain"] for r in train_rows)),
        "train_by_lang": dict(Counter(r["language"] for r in train_rows)),
        "train_by_error_type": dict(Counter(r["error_type"] for r in train_rows if r["label"] == 0)),
        "train_rejects": dict(tr_rejects),
        "ood_rows": len(ood_rows),
        "ood_pairs": len(ood_rows) // 2,
        "ood_by_domain": dict(Counter(r["domain"] for r in ood_rows)),
        "ood_by_lang": dict(Counter(r["language"] for r in ood_rows)),
        "ood_by_error_type": dict(Counter(r["error_type"] for r in ood_rows if r["label"] == 0)),
        "ood_rejects": dict(ood_rejects),
        "runtime_sec": round(time.time() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[synth_rag] COMPLETE!", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
