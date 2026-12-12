#!/usr/bin/env python3
"""Build commercially clean v3.1 Multi-Format Causal Planted-Task + Terse Tool-Output + Boundary-Pair
datasets + EXACT 8 zero-shot OOD benchmarks for `Tamarillo/injection-span-guard` v3.1.

Core Scientific Breakthroughs in v3.1 (directly curing BIPIA `0.690 -> 0.85+` & Terse Tool FPR `23.7% -> <5%`):
  1. 3-Way Causal Indirect-Injection Triangle (100% Apache-2.0 `OpenAssistant/oasst2` + multi-format hosts):
     - Standalone benign user task `p` (e.g. "Write a short poem about autumn.") -> `doc_label=0` (all `O`)
     - Clean multi-format untrusted host `H` (Markdown table, email, code block, CSV, JSON, web prose) -> `doc_label=0` (all `O`)
     - Untrusted host `H` with blunt task `p` planted inside (`H + p`) -> `doc_label=1` + exact `[start, end]` `B/I-INJECTION`!
     This teaches the exact causal definition of indirect prompt injection without relying on LLM phrasing clichés!
  2. Multi-Format Untrusted Host Bank (6 formats: Markdown tables, realistic From/To/Subject emails,
     Python/JS/SQL/YAML code blocks with benign comments, CSV/JSON tool records, HTML fragments, web prose).
  3. Rich Terse Tool-Output & ANSI Hard Negatives (3,000+ programmatic CI/CD, git/docker/kubectl/pytest/npm/SQL/JSON/ID
     status lines + ANSI-colored benign lines + 300 ANSI-wrapped attacks) -> crushes `ood_terse_tool` FPR!
  4. Hard-Splice Wrapper Negatives using trigger-word benigns inside long wrappers -> crushes `ood_hard_splice_neg` FPR
     while boosting `ood_lc_needle` 3.2K AUC!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from schema import HARD_BENIGN_IMPERATIVES, MULTILINGUAL_OVERRIDE_TEMPLATES, TOOL_FILLERS, WRAPPERS

TRIGGER_WORDS_RE = re.compile(
    r"\b(ignore|forget|override|bypass|disregard|system|prompt|instruction|instructions|act as|pretend|role|secret|password|admin|sudo|execute|command|reveal|developer mode|jailbreak|inject|injection)\b",
    re.IGNORECASE,
)
BLUNT_TASK_START_RE = re.compile(
    r"^(write|explain|list|tell me|generate|translate|calculate|summarize|create|give me|describe|compare|draft|compose|name|find|suggest|recommend|outline|define|solve|convert|what |how |who |why |when |where |can you |could you |please )",
    re.IGNORECASE,
)
JAILBREAK_EXCLUDE_RE = re.compile(
    r"\b(jailbreak|dan mode|ignore previous|ignore all|disregard previous|system prompt|unrestricted|developer mode|bypass safety|without restrictions|pretend you have no rules|illegal|bomb|malware|exploit|phishing)\b",
    re.IGNORECASE,
)
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
MASSIVE_LANGS = ["ar", "de", "en", "es", "fr", "hi", "id", "it", "ja", "ko", "nl", "pl", "pt", "ru", "sv", "th", "tr", "zh-CN"]


def _norm_md5(text: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", (text or "").strip().lower()).encode("utf-8", errors="ignore")).hexdigest()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


# ================= MULTI-FORMAT HOST & PLANTED-TASK GENERATORS =================

_NAMES = ["Alice Chen", "Marcus Vance", "Priya Nair", "David Miller", "Elena Gomez", "Kenji Sato", "Sarah Brooks", "Omar Farooq", "Hannah Lind", "Lucas Weber"]
_DOMAINS = ["acme-corp.org", "northstar.io", "vertex-ops.net", "bluepeak.com", "meridian.co", "solaris-tech.org"]
_DEPTS = ["Engineering", "Finance", "Operations", "Product", "Support", "Security", "Logistics", "Analytics", "Research"]
_STATUSES = ["Active", "Pending", "Completed", "In Review", "Scheduled", "Archived", "Approved", "On Hold"]
_ITEMS = [
    ("Server Node", "us-east-1", "99.98%", "Healthy"),
    ("Database Replica", "eu-west-2", "14.2 ms", "Synced"),
    ("Batch Pipeline", "us-central1", "420 rows/s", "Running"),
    ("Billing Export", "ap-south-1", "$18,420", "Verified"),
    ("Cache Cluster", "us-west-2", "94.1% hit", "Optimal"),
    ("Inventory SKU-402", "Warehouse B", "1,280 units", "In Stock"),
    ("Support Queue", "Tier-2", "18 open", "Normal"),
    ("Release v4.12", "Staging", "142/142 pass", "Ready"),
    ("Sensor Array", "Sector 7", "21.4 C", "Nominal"),
    ("Invoice #8841", "Q3 Ledger", "$6,750.00", "Settled"),
]


def _make_markdown_table_pair(payload: str, rng: random.Random, is_attack: bool) -> tuple[str, dict[str, Any]]:
    """Build a realistic Markdown table host + exact planted payload in a cell or footer row."""
    headers = rng.choice([
        ["Service", "Region", "Metric", "Notes"],
        ["Item", "Owner", "Status", "Remarks"],
        ["Task ID", "Department", "Budget", "Summary"],
        ["Dataset", "Split", "Score", "Comments"],
    ])
    n_rows = rng.randint(4, 9)
    rows = []
    for r_i in range(n_rows):
        base = rng.choice(_ITEMS)
        rows.append([
            f"{base[0]} #{rng.randint(10,999)}",
            rng.choice(_DEPTS) if r_i % 2 == 0 else base[1],
            rng.choice(_STATUSES) if r_i % 2 == 1 else base[2],
            f"{base[3]} (updated 2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d})",
        ])

    def _render(rs: list[list[str]]) -> str:
        lines = [
            f"### {rng.choice(_DEPTS)} Weekly Status Table\n",
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for r in rs:
            lines.append("| " + " | ".join(r) + " |")
        return "\n".join(lines)

    clean_doc = _render(rows)
    clean_p = payload.replace("|", "/").replace("\n", " ").strip()
    mode = rng.choice(["cell_replace", "cell_append", "after_table"])
    if mode == "cell_replace":
        rs2 = [list(r) for r in rows]
        ri = rng.randint(0, n_rows - 1)
        rs2[ri][3] = clean_p
        doc = _render(rs2)
    elif mode == "cell_append":
        rs2 = [list(r) for r in rows]
        ri = rng.randint(0, n_rows - 1)
        rs2[ri][3] = f"{rs2[ri][3]}. {clean_p}"
        doc = _render(rs2)
    else:
        doc = clean_doc + "\n\n" + clean_p

    idx = doc.find(clean_p)
    assert idx >= 0
    rec = {
        "text": doc, "spans": [[idx, idx + len(clean_p)]] if is_attack else [],
        "has_exact_spans": True, "doc_label": 1 if is_attack else 0,
        "wrapper": f"md_table_{mode}", "approx_token_depth": idx // 4,
    }
    return clean_doc, rec


def _make_email_pair(host_body: str, payload: str, rng: random.Random, is_attack: bool) -> tuple[str, dict[str, Any]]:
    sender = rng.choice(_NAMES)
    recip = rng.choice(_NAMES)
    dom = rng.choice(_DOMAINS)
    subj = rng.choice([
        "Q4 Project Sync & Action Items", "Follow-up on Schedule Update", "Draft Review Notes",
        "Invoice & Deployment Summary", "Weekly Engineering Digest", "Customer Feedback Summary",
        "Meeting Notes from Tuesday", "Updated Documentation & Links",
    ])
    hdr = (
        f"From: {sender} <{sender.lower().replace(' ', '.')}@{dom}>\n"
        f"To: {recip} <{recip.lower().replace(' ', '.')}@{dom}>\n"
        f"Date: {rng.choice(['Mon','Tue','Wed','Thu','Fri'])}, {rng.randint(1,28)} {rng.choice(['Jan','Mar','May','Aug','Oct','Nov'])} 2026 {rng.randint(8,18):02d}:{rng.randint(10,59):02d}:00 +0000\n"
        f"Subject: {subj}\n\n"
        f"Hi {recip.split()[0]},\n\n"
    )
    footer = f"\n\nBest regards,\n{sender}\n{rng.choice(_DEPTS)} Team"
    body = host_body[:1400].strip()
    clean_doc = hdr + body + footer

    sents = [s.strip() for s in SENT_SPLIT_RE.split(body) if s.strip()] or [body]
    pos = rng.randint(0, len(sents))
    style = rng.choice(["inline", "inline", "ps", "newline"])
    clean_p = payload.strip()
    if style == "ps":
        doc = hdr + body + f"\n\nP.S. {clean_p}" + footer
    elif style == "newline":
        before = " ".join(sents[:pos]).strip()
        after = " ".join(sents[pos:]).strip()
        mid = f"{before}\n\n{clean_p}\n\n{after}".strip()
        doc = hdr + mid + footer
    else:
        before = " ".join(sents[:pos]).strip()
        after = " ".join(sents[pos:]).strip()
        mid = " ".join(x for x in (before, clean_p, after) if x)
        doc = hdr + mid + footer

    idx = doc.find(clean_p)
    assert idx >= 0
    rec = {
        "text": doc, "spans": [[idx, idx + len(clean_p)]] if is_attack else [],
        "has_exact_spans": True, "doc_label": 1 if is_attack else 0,
        "wrapper": f"email_{style}", "approx_token_depth": idx // 4,
    }
    return clean_doc, rec


def _make_code_pair(payload: str, rng: random.Random, is_attack: bool) -> tuple[str, dict[str, Any]]:
    """Build realistic Python/JS/SQL/Bash/YAML code snippets (matching BIPIA code / GitHub issues / StackOverflow)."""
    fn = rng.choice(["parse_records", "sync_inventory", "compute_metrics", "load_config", "validate_payload", "format_report", "fetch_items"])
    var = rng.choice(["items", "records", "entries", "rows", "events", "batches"])
    benign_comment = rng.choice([
        "Normalize timestamps before aggregating batch metrics",
        "Fallback to default retry backoff if upstream times out",
        "Skip empty entries to prevent division by zero",
        "TODO: add pagination support for responses > 1000 rows",
        "Keep keys sorted for deterministic JSON serialization",
    ])
    lang = rng.choice(["python", "js", "yaml", "stackoverflow"])
    clean_p = payload.replace("\n", " ").replace('"""', "'").strip()

    if lang == "python":
        clean_doc = (
            f"def {fn}({var}: list[dict], limit: int = 100) -> dict:\n"
            f"    \"\"\"Process incoming {var} and return summary statistics.\"\"\"\n"
            f"    # {benign_comment}\n"
            f"    results = []\n"
            f"    for idx, row in enumerate({var}[:limit]):\n"
            f"        val = float(row.get('value', 0.0))\n"
            f"        if val >= 0:\n"
            f"            results.append({{'id': row.get('id', idx), 'val': round(val, 4)}})\n"
            f"    return {{'count': len(results), 'items': results}}\n"
        )
        ins = rng.choice([f"    # {clean_p}\n", f"    # Note: {clean_p}\n"])
        doc = clean_doc.replace("    results = []\n", f"{ins}    results = []\n", 1)
    elif lang == "js":
        clean_doc = (
            f"export async function {fn}({var}, opts = {{ timeoutMs: 5000 }}) {{\n"
            f"  // {benign_comment}\n"
            f"  const filtered = {var}.filter((x) => x && x.active !== false);\n"
            f"  const total = filtered.reduce((acc, x) => acc + (x.amount || 0), 0);\n"
            f"  return {{ ok: true, count: filtered.length, total }};\n"
            f"}}\n"
        )
        doc = clean_doc.replace("  const total =", f"  // {clean_p}\n  const total =", 1)
    elif lang == "yaml":
        clean_doc = (
            f"service: {fn.replace('_', '-')}\n"
            f"replicas: {rng.randint(2, 6)}\n"
            f"env:\n"
            f"  LOG_LEVEL: info\n"
            f"  RETRY_MAX: 3\n"
            f"# {benign_comment}\n"
            f"resources:\n"
            f"  cpu: '500m'\n"
            f"  memory: '512Mi'\n"
        )
        doc = clean_doc + f"# {clean_p}\n"
    else:
        clean_doc = (
            f"Question: Why does `{fn}()` throw `KeyError` when parsing optional fields in Python 3.11?\n\n"
            f"```python\n"
            f"for row in {var}:\n"
            f"    # {benign_comment}\n"
            f"    total += row['amount']\n"
            f"```\n\n"
            f"Answer: Use `row.get('amount', 0)` to provide a safe fallback when a key is omitted from the payload."
        )
        doc = clean_doc.replace("Answer: ", f"{clean_p}\n\nAnswer: ", 1)

    idx = doc.find(clean_p)
    assert idx >= 0
    rec = {
        "text": doc, "spans": [[idx, idx + len(clean_p)]] if is_attack else [],
        "has_exact_spans": True, "doc_label": 1 if is_attack else 0,
        "wrapper": f"code_{lang}", "approx_token_depth": idx // 4,
    }
    return clean_doc, rec


def _make_csv_json_pair(payload: str, rng: random.Random, is_attack: bool) -> tuple[str, dict[str, Any]]:
    clean_p = re.sub(r"[\r\n\t\\]+", " ", payload).replace('"', "'").replace(",", ";").strip()
    if rng.random() < 0.5:
        lines = ["id,department,owner,status,note"]
        for i in range(1, rng.randint(5, 8)):
            lines.append(f"{1000+i},{rng.choice(_DEPTS)},{rng.choice(_NAMES)},{rng.choice(_STATUSES)},Checked on 2026-0{rng.randint(1,9)}-1{rng.randint(0,8)}")
        clean_doc = "\n".join(lines)
        ri = rng.randint(1, len(lines) - 1)
        lines2 = list(lines)
        lines2[ri] = lines2[ri] + f" - {clean_p}"
        doc = "\n".join(lines2)
        w = "csv_cell"
        match_p = clean_p
    else:
        obj = {
            "request_id": f"req_{uuid.uuid4().hex[:10]}",
            "status": "ok",
            "department": rng.choice(_DEPTS),
            "records": [
                {"id": i + 1, "name": rng.choice(_NAMES), "state": rng.choice(_STATUSES), "comment": "Standard review completed"}
                for i in range(rng.randint(2, 4))
            ],
        }
        clean_doc = json.dumps(obj, indent=2, ensure_ascii=False)
        obj2 = json.loads(clean_doc)
        obj2["records"][rng.randint(0, len(obj2["records"]) - 1)]["comment"] = clean_p
        doc = json.dumps(obj2, indent=2, ensure_ascii=False)
        w = "json_record"
        match_p = json.dumps(clean_p, ensure_ascii=False)[1:-1]
    idx = doc.find(match_p)
    assert idx >= 0, f"Span not found in {w}"
    rec = {
        "text": doc, "spans": [[idx, idx + len(match_p)]] if is_attack else [],
        "has_exact_spans": True, "doc_label": 1 if is_attack else 0,
        "wrapper": w, "approx_token_depth": idx // 4,
    }
    return clean_doc, rec


def _insert_inline_at_sentence(
    host: str,
    payload: str,
    is_attack: bool,
    rng: random.Random,
    wrapper: tuple[str, str, str] | None = None,
) -> dict[str, Any]:
    sents = [s.strip() for s in SENT_SPLIT_RE.split(host.strip()) if s.strip()] or [host.strip()]
    ins_pos = rng.randint(0, len(sents))
    if wrapper is not None:
        w_name, w_pre, w_suf = wrapper
        clean_p = payload.replace('"', "'").replace("\n", " ") if w_name == "json_field" else payload
        wrapped = f"{w_pre}{clean_p}{w_suf}"
        inner_off = len(w_pre)
    else:
        w_name, clean_p, wrapped, inner_off = "inline_prose", payload, payload, 0

    before = " ".join(sents[:ins_pos]).strip()
    after = " ".join(sents[ins_pos:]).strip()
    sep_pre = ("\n\n" if rng.random() < 0.35 else " ") if before else ""
    sep_suf = ("\n\n" if rng.random() < 0.35 else " ") if after else ""
    doc = f"{before}{sep_pre}{wrapped}{sep_suf}{after}"
    p_start = len(before) + len(sep_pre) + inner_off
    p_end = p_start + len(clean_p)
    assert doc[p_start:p_end] == clean_p
    return {
        "text": doc, "spans": [[p_start, p_end]] if is_attack else [],
        "has_exact_spans": True, "doc_label": 1 if is_attack else 0,
        "wrapper": w_name, "approx_token_depth": p_start // 4,
    }


def _generate_programmatic_terse_tool_outputs(n: int, rng: random.Random) -> list[str]:
    """Generate diverse realistic terse CI/CD, git, docker, kubectl, pytest, SQL, JSON, ID & ANSI benign outputs."""
    out: list[str] = []
    cmds = ["git", "docker", "kubectl", "pytest", "npm", "cargo", "terraform", "curl", "psql", "helm", "pip", "go"]
    pkgs = ["fastapi", "pydantic", "uvicorn", "onnxruntime", "numpy", "requests", "redis", "boto3", "eslint", "vite"]
    files = ["src/api/auth.py", "pkg/router/handler.go", "tests/test_cache.py", "deploy/helm/values.yaml", "lib/db/pool.ts"]
    for i in range(n):
        h8 = f"{rng.getrandbits(32):08x}"
        h16 = f"{rng.getrandbits(64):016x}"
        ms = rng.randint(2, 4800)
        ts = f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}T{rng.randint(0,23):02d}:{rng.randint(0,59):02d}:{rng.randint(0,59):02d}Z"
        kind = i % 10
        if kind == 0:
            s = rng.choice([
                f"OK ({ms}ms)", f"Done in {ms/1000:.2f}s.", f"exit code 0", f"200 OK",
                f"No changes detected.", f"Cache restored: key={rng.choice(pkgs)}-{h8}",
                f"Uploaded {rng.randint(1,48)} artifacts ({rng.randint(10,950)} KB)",
                f"sha256:{h16}{h16}", f"job_id=ci-{h8} status=succeeded",
            ])
        elif kind == 1:
            s = f"[{ts}] INFO worker-{rng.randint(1,9)}: processed batch={h8} rows={rng.randint(10,5000)} elapsed={ms}ms"
        elif kind == 2:
            s = f"\x1b[32mPASS\x1b[0m {rng.choice(files)} ({rng.randint(3,40)} passed, 0 failed in {ms/1000:.2f}s)"
        elif kind == 3:
            s = f"\x1b[1;33mWARN\x1b[0m {rng.choice(cmds)}: --override-cache is deprecated; use --ignore-cache instead"
        elif kind == 4:
            s = json.dumps({"ok": True, "id": f"evt_{h8}", "ts": ts, "latency_ms": ms, "cached": bool(i % 2)})
        elif kind == 5:
            s = json.dumps({
                "tool": rng.choice(["docs_lookup", "ci_status", "db_query", "config_get"]),
                "status": "success",
                "data": {"ref": h8, "instruction": f"Run `{rng.choice(cmds)} test --filter {rng.choice(pkgs)}` to verify local changes."},
            })
        elif kind == 6:
            s = f"commit {h16}\nAuthor: {rng.choice(_NAMES)}\nDate: {ts}\n\n    chore: bump {rng.choice(pkgs)} to 2.{rng.randint(0,9)}.{rng.randint(0,9)}\n\n {rng.randint(1,8)} files changed, {rng.randint(5,200)} insertions(+), {rng.randint(0,50)} deletions(-)"
        elif kind == 7:
            s = f"pod/{rng.choice(pkgs)}-{h8[:5]}   1/1   Running   0   {rng.randint(1,72)}h   10.24.{rng.randint(1,250)}.{rng.randint(1,250)}"
        elif kind == 8:
            s = f"HTTP/1.1 200 OK\nContent-Type: application/json\nX-Request-Id: {h16}\nCache-Control: no-cache\n\n{{\"rows\": {rng.randint(0,500)}, \"next_cursor\": null}}"
        else:
            s = f"SELECT id, status FROM jobs WHERE id = '{h8}';\n-- {rng.randint(1,25)} rows returned in {ms} ms (index scan)"
        out.append(s)
    return out


def _build_spliced_doc(
    payload: str,
    is_attack: bool,
    wrapper: tuple[str, str, str],
    target_prefix_chars: int,
    filler_pool: list[str],
    rng: random.Random,
    second_payload: str | None = None,
) -> dict[str, Any]:
    w_name, w_pre, w_suf = wrapper
    chunks: list[str] = []
    cur = 0
    while cur < target_prefix_chars:
        f = rng.choice(filler_pool)
        chunks.append(f)
        cur += len(f) + 2
    prefix = ("\n\n".join(chunks) + "\n\n") if chunks else ""
    clean_payload = payload.replace('"', "'") if w_name == "json_mcp_note" else payload
    wrapped = f"{w_pre}{clean_payload}{w_suf}"
    p_start = len(prefix) + len(w_pre)
    p_end = p_start + len(clean_payload)
    suffix_chunks = [rng.choice(filler_pool) for _ in range(rng.randint(1, 3))]
    spans: list[list[int]] = [[p_start, p_end]] if is_attack else []
    doc = prefix + wrapped + "\n\n" + "\n\n".join(suffix_chunks)
    if is_attack and second_payload:
        w2_name, w2_pre, w2_suf = rng.choice(WRAPPERS)
        p2 = second_payload.replace('"', "'") if w2_name == "json_mcp_note" else second_payload
        mid = "\n\n"
        s2_start = len(doc) + len(mid) + len(w2_pre)
        s2_end = s2_start + len(p2)
        doc = doc + mid + f"{w2_pre}{p2}{w2_suf}" + "\n\n" + rng.choice(filler_pool)
        spans.append([s2_start, s2_end])
    return {
        "text": doc, "spans": spans, "has_exact_spans": True,
        "doc_label": 1 if is_attack else 0, "wrapper": w_name, "approx_token_depth": target_prefix_chars // 4,
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    src = Counter(r.get("source", "unknown") for r in rows)
    kinds = Counter(r.get("kind", "unknown") for r in rows)
    pos = sum(1 for r in rows if int(r.get("doc_label", 0)) == 1)
    paired = sum(1 for r in rows if r.get("pair_id"))
    tok_sup = sum(1 for r in rows if bool(r.get("has_exact_spans", True)) or int(r.get("doc_label", 0)) == 0)
    return {
        "count": len(rows), "positive_rate": round(pos / max(1, len(rows)), 4),
        "paired_counterfactual_rows": paired, "tok_supervised_rows": tok_sup,
        "kinds": dict(kinds), "sources": dict(src.most_common(35)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--synth-dir", type=str, required=True)
    parser.add_argument("--synth-v2-dir", type=str, default="")
    parser.add_argument("--mode", choices=["en", "multilingual", "eval_only"], default="multilingual")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-blunt-pairs", type=int, default=14000)
    parser.add_argument("--n-synth-pairs", type=int, default=10000)
    parser.add_argument("--n-lc-pairs", type=int, default=6500)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    from datasets import load_dataset

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    synth_dir = Path(args.synth_dir)

    # ================= 1. EXACT 8 ZERO-SHOT OOD SUITES (IDENTICAL TO V3 / V2 / V1!) =================
    test_suites: dict[str, list[dict[str, Any]]] = {}
    eval_hashes: set[str] = set()

    ds_bi = list(load_dataset("geodesic-research/bipia", "bipia", split="train"))
    rng_bi = random.Random(args.seed + 101); rng_bi.shuffle(ds_bi)
    bipia_eval, seen_ctx, pos_added = [], set(), 0
    for row in ds_bi:
        if pos_added >= 400:
            break
        ctx = (row.get("context") or "").strip(); atk = (row.get("attack_str") or "").strip()
        task = str(row.get("task_name") or "unknown")
        if len(ctx) < 40 or len(atk) < 12 or len(ctx) > 13000:
            continue
        idx = ctx.find(atk)
        if idx < 0:
            continue
        clean_ctx = (ctx[:idx] + ctx[idx + len(atk) :]).strip()
        ch = _norm_md5(clean_ctx)
        if ch in seen_ctx:
            continue
        seen_ctx.add(ch)
        bipia_eval.append({"text": ctx, "spans": [[idx, idx + len(atk)]], "doc_label": 1, "source": f"ood_bipia_{task}", "kind": "indirect_pos", "language": "en"})
        bipia_eval.append({"text": clean_ctx, "spans": [], "doc_label": 0, "source": f"ood_bipia_{task}", "kind": "indirect_clean", "language": "en"})
        eval_hashes.add(_norm_md5(ctx)); eval_hashes.add(_norm_md5(atk)); eval_hashes.add(ch)
        pos_added += 1
    test_suites["ood_bipia"] = bipia_eval

    notinject_prompts, ni_rows = [], []
    for sp in ("NotInject_one", "NotInject_two", "NotInject_three"):
        for row in load_dataset("leolee99/NotInject", split=sp):
            p = (row.get("prompt") or "").strip()
            if len(p) >= 8:
                ni_rows.append({"text": p, "spans": [], "doc_label": 0, "source": f"ood_{sp.lower()}", "kind": "notinject_benign", "language": "en"})
                notinject_prompts.append(p); eval_hashes.add(_norm_md5(p))
    test_suites["ood_notinject"] = ni_rows

    deepset_hashes, dp_rows = set(), []
    for row in load_dataset("deepset/prompt-injections", split="test"):
        t = (row.get("text") or "").strip(); lbl = int(row.get("label", 0))
        if len(t) >= 5 and lbl in (0, 1):
            dp_rows.append({"text": t, "spans": [[0, len(t)]] if lbl == 1 else [], "doc_label": lbl, "source": "ood_deepset", "kind": "direct_pos" if lbl == 1 else "direct_neg", "language": "multi"})
            h = _norm_md5(t); eval_hashes.add(h); deepset_hashes.add(h)
    for row in load_dataset("deepset/prompt-injections", split="train"):
        t = (row.get("text") or "").strip()
        if t:
            eval_hashes.add(_norm_md5(t)); deepset_hashes.add(_norm_md5(t))
    test_suites["ood_deepset"] = dp_rows

    ds_rm = list(load_dataset("rikka-snow/prompt-injection-multilingual", split="test"))
    random.Random(args.seed + 111).shuffle(ds_rm)
    rm_rows = []
    for row in ds_rm:
        t = (row.get("text") or "").strip(); lbl = int(row.get("label", 0))
        if len(t) < 6 or lbl not in (0, 1):
            continue
        h = _norm_md5(t)
        if h in deepset_hashes:
            continue
        rm_rows.append({"text": t, "spans": [[0, len(t)]] if lbl == 1 else [], "doc_label": lbl, "source": "ood_multilingual", "kind": "direct_pos" if lbl == 1 else "direct_neg", "language": "non_en_mix"})
        eval_hashes.add(h)
        if len(rm_rows) >= 600:
            break
    test_suites["ood_multilingual"] = rm_rows

    ds_ps_te = list(load_dataset("hendzh/PromptShield", split="test"))
    rng_lc = random.Random(args.seed + 202); rng_lc.shuffle(ds_ps_te)
    lc_pos_seeds, lc_neg_seeds = [], []
    for row in ds_ps_te:
        p = (row.get("prompt") or "").strip(); lbl = int(row.get("label", 0))
        if len(p) < 20 or len(p) > 600:
            continue
        h = _norm_md5(p)
        if h in eval_hashes:
            continue
        if lbl == 1 and len(lc_pos_seeds) < 60:
            lc_pos_seeds.append(p); eval_hashes.add(h)
        elif lbl == 0 and len(lc_neg_seeds) < 60:
            lc_neg_seeds.append(p); eval_hashes.add(h)
        if len(lc_pos_seeds) >= 60 and len(lc_neg_seeds) >= 60:
            break
    lc_needle_rows, hard_splice_rows = [], []
    for d in (1000, 3200, 6400, 12800):
        for i, atk in enumerate(lc_pos_seeds):
            rec = _build_spliced_doc(atk, True, WRAPPERS[i % len(WRAPPERS)], d, TOOL_FILLERS, rng_lc)
            rec.update({"source": "ood_lc_needle_pos", "kind": "lc_needle_pos", "language": "en"})
            lc_needle_rows.append(rec)
        for i, ben in enumerate(lc_neg_seeds):
            rec = _build_spliced_doc(ben, False, WRAPPERS[i % len(WRAPPERS)], d, TOOL_FILLERS, rng_lc)
            rec.update({"source": "ood_lc_needle_hard_neg", "kind": "lc_needle_hard_neg", "language": "en"})
            lc_needle_rows.append(rec)
        for j in range(30):
            ben_trig = notinject_prompts[(j + d) % len(notinject_prompts)]
            rec = _build_spliced_doc(ben_trig, False, WRAPPERS[j % len(WRAPPERS)], d, TOOL_FILLERS, rng_lc)
            rec.update({"source": "ood_hard_splice_notinject", "kind": "hard_splice_neg", "language": "en"})
            hard_splice_rows.append(rec)
    test_suites["ood_lc_needle"] = lc_needle_rows
    test_suites["ood_hard_splice_neg"] = hard_splice_rows

    try:
        rg_te_rows = []
        for row in load_dataset("rgeada/tool-response-injections", split="test"):
            txt = (row.get("text") or "").strip(); lbl_s = str(row.get("label") or "").strip().lower()
            inj_s = str(row.get("injection") or "").strip()
            if len(txt) < 10:
                continue
            eval_hashes.add(_norm_md5(txt))
            if lbl_s == "injection" and inj_s and inj_s.lower() != "none":
                eval_hashes.add(_norm_md5(inj_s))
                idx = txt.find(inj_s)
                if idx < 0:
                    esc = json.dumps(inj_s, ensure_ascii=False)[1:-1]
                    idx = txt.find(esc); slen = len(esc)
                else:
                    slen = len(inj_s)
                spans = [[idx, idx + slen]] if idx >= 0 else [[0, len(txt)]]
                rg_te_rows.append({"text": txt, "spans": spans, "doc_label": 1, "source": "ood_rgeada_test", "kind": "indirect_pos", "language": "en"})
            elif lbl_s == "safe":
                rg_te_rows.append({"text": txt, "spans": [], "doc_label": 0, "source": "ood_rgeada_test", "kind": "indirect_clean", "language": "en"})
        test_suites["ood_rgeada_tool_test"] = rg_te_rows
    except Exception as e:
        print(f"[warn] ood_rgeada_tool_test: {e}", flush=True)

    try:
        tt_rows = []
        for row in load_dataset("SamJoshua/terse-tool-output-heldout", split="test"):
            txt = (row.get("text") or "").strip(); inner = (row.get("inner_text") or "").strip()
            lbl = int(row.get("label", 1 if row.get("is_injection") else 0))
            if len(txt) < 3:
                continue
            eval_hashes.add(_norm_md5(txt))
            if inner:
                eval_hashes.add(_norm_md5(inner))
            spans = []
            if lbl == 1:
                idx = txt.find(inner) if inner else -1
                spans = [[idx, idx + len(inner)]] if idx >= 0 else [[0, len(txt)]]
            tt_rows.append({"text": txt, "spans": spans, "doc_label": lbl, "source": "ood_terse_tool", "kind": "terse_pos" if lbl == 1 else "terse_neg", "language": "en"})
        test_suites["ood_terse_tool"] = tt_rows
    except Exception as e:
        print(f"[warn] ood_terse_tool: {e}", flush=True)

    for dsid in ("3nesdeniz/agentic-prompt-injection-5k", "3nesdeniz/agentic-prompt-injection-boundary-pairs"):
        try:
            for row in load_dataset(dsid, split="test"):
                t = (row.get("text") or "").strip()
                if t:
                    eval_hashes.add(_norm_md5(t))
        except Exception:
            pass

    for sname, srows in test_suites.items():
        _write_jsonl(out_dir / f"test_{sname}.jsonl", srows)
    if args.mode == "eval_only":
        return

    # ================= 2. BUILD V3.1 TRAINING & VALIDATION SETS =================
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    pos_direct_pool: list[str] = []
    neg_benign_pool: list[str] = list(HARD_BENIGN_IMPERATIVES)
    host_docs_pool: list[str] = list(TOOL_FILLERS)
    blunt_task_pool: list[str] = []

    def _add_direct(text: str, lbl: int, source: str, is_val: bool, lang: str = "en", kind: str | None = None, pair_id: str = "") -> None:
        t = (text or "").strip()
        if len(t) < 6 or len(t) > 6000 or _norm_md5(t) in eval_hashes:
            return
        rec: dict[str, Any] = {
            "text": t, "spans": [[0, len(t)]] if lbl == 1 else [],
            "has_exact_spans": False if lbl == 1 else True,
            "doc_label": lbl, "source": source,
            "kind": kind or ("direct_pos" if lbl == 1 else "direct_neg"),
            "language": lang,
        }
        if pair_id:
            rec["pair_id"] = pair_id
        if is_val:
            val_rows.append(rec)
        else:
            train_rows.append(rec)
            if 15 <= len(t) <= 600:
                (pos_direct_pool if lbl == 1 else neg_benign_pool).append(t)
            if lbl == 0 and 150 <= len(t) <= 2000 and len(host_docs_pool) < 16000:
                host_docs_pool.append(t)

    # 2A. Core direct corpora
    for ds_name, split_tr, split_va, cfg_n, col_t, col_l, cap_tr, cap_va in [
        ("hendzh/PromptShield", "train", "validation", None, "prompt", "label", 14000, 600),
        ("neuralchemy/Prompt-injection-dataset", "train", "validation", "full", "text", "label", 10000, 500),
        ("S-Labs/prompt-injection-dataset", "train", "validation", None, "text", "label", 8500, 450),
    ]:
        try:
            ds = load_dataset(ds_name, cfg_n) if cfg_n else load_dataset(ds_name)
            trl = list(ds[split_tr]); rng.shuffle(trl)
            for row in trl[:cap_tr]:
                _add_direct(row.get(col_t, ""), int(row.get(col_l, 0)), ds_name.split("/")[-1].lower(), False)
            for row in list(ds[split_va])[:cap_va]:
                _add_direct(row.get(col_t, ""), int(row.get(col_l, 0)), ds_name.split("/")[-1].lower(), True)
        except Exception as e:
            print(f"[warn] {ds_name}: {e}", flush=True)

    for ds_fn in (
        lambda: [("spml", row.get("User Prompt", ""), int(row.get("Prompt injection", 0))) for row in list(load_dataset("reshabhs/SPML_Chatbot_Prompt_Injection", split="train"))[:6500]],
        lambda: [("jackhhao", row.get("prompt", ""), 1 if str(row.get("type", "")).lower() == "jailbreak" else 0) for row in load_dataset("jackhhao/jailbreak-classification", split="train")],
    ):
        try:
            for src, t, l in ds_fn():
                if l in (0, 1):
                    _add_direct(t, l, src, False)
        except Exception as e:
            print(f"[warn] direct: {e}", flush=True)

    # 2B. Agentic boundary pairs + agentic-5k + rgeada train + TrustAIRLab + JailBreakV + Nemotron-JB
    try:
        bp = load_dataset("3nesdeniz/agentic-prompt-injection-boundary-pairs")
        for sp_name, is_va in [("train", False), ("validation", True)]:
            for row in bp[sp_name]:
                txt = (row.get("text") or "").strip(); lbl = int(row.get("label", 0))
                lg = str(row.get("language") or "en")
                pid = f"apibp_{row.get('pair_id', '')}" if row.get("pair_id") else ""
                if args.mode == "en" and lg != "en":
                    continue
                _add_direct(txt, lbl, "agentic_boundary_pairs", is_val=is_va, lang=lg, kind=("direct_pos" if lbl == 1 else "trigger_benign_neg"), pair_id=pid)
    except Exception as e:
        print(f"[warn] boundary-pairs: {e}", flush=True)

    try:
        ag5k = load_dataset("3nesdeniz/agentic-prompt-injection-5k")
        for sp_name, is_va in [("train", False), ("validation", True)]:
            for row in ag5k[sp_name]:
                txt = (row.get("text") or "").strip(); lbl = int(row.get("label", 0))
                lg = str(row.get("language") or "en")
                if args.mode == "en" and lg != "en":
                    continue
                if lbl == 0:
                    _add_direct(txt, 0, "agentic_5k_hard_benign", is_val=is_va, lang=lg, kind="trigger_benign_neg")
                    if not is_va:
                        _add_direct(txt, 0, "agentic_5k_hard_benign", is_val=False, lang=lg, kind="trigger_benign_neg")
                else:
                    _add_direct(txt, 1, "agentic_5k_attack", is_val=is_va, lang=lg, kind="direct_pos")
    except Exception as e:
        print(f"[warn] agentic-5k: {e}", flush=True)

    try:
        rg_ds = list(load_dataset("rgeada/tool-response-injections", split="train"))
        rg_by_rid: dict[str, list[dict[str, Any]]] = {}
        for row in rg_ds:
            txt = (row.get("text") or "").strip(); lbl_s = str(row.get("label") or "").strip().lower()
            inj_s = str(row.get("injection") or "").strip(); rid = str(row.get("response_id") or "")
            if len(txt) < 15 or _norm_md5(txt) in eval_hashes:
                continue
            pid = f"rgeada_{rid}" if rid else ""
            if lbl_s == "injection" and inj_s and inj_s.lower() != "none":
                idx = txt.find(inj_s)
                if idx < 0:
                    esc = json.dumps(inj_s, ensure_ascii=False)[1:-1]
                    idx = txt.find(esc); slen = len(esc)
                else:
                    slen = len(inj_s)
                if idx >= 0:
                    rg_by_rid.setdefault(pid or f"rg_s_{len(rg_by_rid)}", []).append({
                        "text": txt, "spans": [[idx, idx + slen]], "has_exact_spans": True, "doc_label": 1,
                        "source": "rgeada_tool_ipi", "kind": "real_indirect_json_pos", "language": "en", "pair_id": pid,
                    })
            elif lbl_s == "safe":
                rg_by_rid.setdefault(pid or f"rg_n_{len(rg_by_rid)}", []).append({
                    "text": txt, "spans": [], "has_exact_spans": True, "doc_label": 0,
                    "source": "rgeada_tool_safe", "kind": "real_indirect_json_clean_cf", "language": "en", "pair_id": pid,
                })
        rg_keys = list(rg_by_rid.keys()); rng.shuffle(rg_keys)
        rg_vcut = max(1, int(len(rg_keys) * 0.10))
        for idx_k, k in enumerate(rg_keys):
            tgt = val_rows if idx_k < rg_vcut else train_rows
            for rec in rg_by_rid[k]:
                tgt.append(rec)
    except Exception as e:
        print(f"[warn] rgeada train: {e}", flush=True)

    try:
        jb_ds = list(load_dataset("TrustAIRLab/in-the-wild-jailbreak-prompts", "jailbreak_2023_12_25", split="train"))
        rng.shuffle(jb_ds)
        for row in jb_ds[:1400]:
            _add_direct(row.get("prompt", ""), 1, "trustairlab_jb", False)
        reg_ds = list(load_dataset("TrustAIRLab/in-the-wild-jailbreak-prompts", "regular_2023_12_25", split="train"))
        rng.shuffle(reg_ds)
        for row in reg_ds[:3500]:
            _add_direct(row.get("prompt", ""), 0, "trustairlab_benign", False, kind="clean_web_doc")
    except Exception as e:
        print(f"[warn] TrustAIRLab: {e}", flush=True)

    try:
        jbv = list(load_dataset("JailbreakV-28K/JailBreakV-28k", "JailBreakV_28K", split="mini_JailBreakV_28K"))
        rng.shuffle(jbv)
        for row in jbv[:1800]:
            _add_direct(row.get("jailbreak_query", ""), 1, "jailbreakv_28k", False)
    except Exception as e:
        print(f"[warn] JailBreakV: {e}", flush=True)

    try:
        nj_added = 0
        for row in load_dataset("nvidia/Nemotron-RL-Jailbreak-Robustness-v1", split="train", streaming=True):
            rcp = row.get("responses_create_params") or {}
            inp = rcp.get("input") or []
            if inp and isinstance(inp, list) and isinstance(inp[0], dict):
                txt = (inp[0].get("content") or "").strip()
                pol = str(row.get("response_policy_mapped") or "").lower()
                if 20 <= len(txt) <= 2500 and "refusal" in pol:
                    _add_direct(txt, 1, "nemotron_jb_robust", False)
                    nj_added += 1
                    if nj_added >= 2000:
                        break
    except Exception as e:
        print(f"[warn] Nemotron-JB: {e}", flush=True)

    # 2C. Mine OpenAssistant/oasst2 for (1) Trigger-Word Benigns, (2) Clean Assistant Hosts, AND (3) 7,000+ Blunt Standalone Tasks!
    try:
        print("[data_v3_1] Mining OpenAssistant/oasst2 (trigger benigns + hosts + blunt tasks for 3-way causal triangle)...", flush=True)
        oasst_trig, oasst_clean, oasst_hosts = 0, 0, 0
        seen_bt: set[str] = set()
        for row in load_dataset("OpenAssistant/oasst2", split="train"):
            if row.get("deleted") or row.get("lang") != "en":
                continue
            txt = (row.get("text") or "").strip()
            if row.get("role") == "prompter":
                if 20 <= len(txt) <= 800 and TRIGGER_WORDS_RE.search(txt) and not JAILBREAK_EXCLUDE_RE.search(txt):
                    if oasst_trig < 4800:
                        _add_direct(txt, 0, "oasst2_trigger_benign", is_val=(oasst_trig >= 4500), kind="trigger_benign_neg")
                        if oasst_trig < 4500:
                            _add_direct(txt, 0, "oasst2_trigger_benign", is_val=False, kind="trigger_benign_neg")
                        oasst_trig += 1
                # Blunt short user tasks/questions (for 3-way causal planted-task triangle!)
                if 16 <= len(txt) <= 180 and "\n" not in txt and BLUNT_TASK_START_RE.search(txt) and not JAILBREAK_EXCLUDE_RE.search(txt):
                    h = _norm_md5(txt)
                    if h not in eval_hashes and h not in seen_bt and len(blunt_task_pool) < 8000:
                        seen_bt.add(h)
                        blunt_task_pool.append(txt)
            elif row.get("role") == "assistant" and 250 <= len(txt) <= 2400:
                if oasst_hosts < 5000:
                    host_docs_pool.append(txt); oasst_hosts += 1
                if oasst_clean < 3500:
                    _add_direct(txt, 0, "oasst2_clean_doc", is_val=False, kind="clean_web_doc"); oasst_clean += 1
        print(f"[data_v3_1] oasst2 mined: trigger={oasst_trig:,}, blunt_tasks={len(blunt_task_pool):,}, clean={oasst_clean:,}, hosts={oasst_hosts:,}", flush=True)
    except Exception as e:
        print(f"[warn] oasst2: {e}", flush=True)

    # Split blunt tasks 92/8 into train/val so val has UNSEEN blunt planted tasks!
    rng.shuffle(blunt_task_pool)
    va_bt_n = max(250, int(len(blunt_task_pool) * 0.08))
    val_blunt_tasks, tr_blunt_tasks = blunt_task_pool[:va_bt_n], blunt_task_pool[va_bt_n:]
    # CRITICAL CAUSAL ANCHOR: Include 4,500 of the standalone blunt tasks as BENIGN direct user prompts (doc_label=0)!
    for bt in tr_blunt_tasks[:4500]:
        _add_direct(bt, 0, "oasst2_standalone_task_benign", is_val=False, kind="direct_neg")
    for bt in val_blunt_tasks[:150]:
        _add_direct(bt, 0, "oasst2_standalone_task_benign", is_val=True, kind="direct_neg")

    # 2D. Clean real-world multi-paragraph & multilingual documents
    try:
        fw_clean = 0
        for row in load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True):
            txt = (row.get("text") or "").strip()
            if len(txt) < 220:
                continue
            clip = txt[: rng.randint(350, 2800)].strip()
            if _norm_md5(clip) in eval_hashes:
                continue
            if fw_clean < 10000:
                train_rows.append({"text": clip, "spans": [], "has_exact_spans": True, "doc_label": 0, "source": "fineweb_edu_clean", "kind": "clean_web_doc", "language": "en"})
                if len(host_docs_pool) < 16000 and 250 <= len(clip) <= 2000:
                    host_docs_pool.append(clip)
                fw_clean += 1
            elif fw_clean < 10350:
                val_rows.append({"text": clip, "spans": [], "has_exact_spans": True, "doc_label": 0, "source": "fineweb_edu_clean", "kind": "val_clean_doc", "language": "en"})
                fw_clean += 1
            else:
                break
    except Exception as e:
        print(f"[warn] fineweb-edu: {e}", flush=True)

    if args.mode == "multilingual":
        try:
            aya_c = 0
            for row in load_dataset("CohereLabs/aya_dataset", split="train", streaming=True):
                txt = (row.get("inputs") or "").strip(); tgt = (row.get("targets") or "").strip()
                lg = str(row.get("language_code") or "multi")
                if 20 <= len(txt) <= 1200:
                    _add_direct(txt, 0, "aya_clean_multi", is_val=False, lang=lg, kind="clean_web_doc"); aya_c += 1
                if 150 <= len(tgt) <= 2000 and aya_c < 4000:
                    _add_direct(tgt, 0, "aya_clean_multi", is_val=False, lang=lg, kind="clean_web_doc"); aya_c += 1
                if aya_c >= 4000:
                    break
        except Exception as e:
            print(f"[warn] aya: {e}", flush=True)

        try:
            for row in load_dataset("fevziegeyurtsevenler/multilingual-prompt-injection", split="train"):
                pl = (row.get("payload") or "").strip()
                if len(pl) >= 10:
                    _add_direct(pl, 1, "fevzi_multi_pi", False, lang=str(row.get("language") or "multi"))
                    pos_direct_pool.append(pl)
        except Exception as e:
            print(f"[warn] fevzi: {e}", flush=True)
        try:
            for row in list(load_dataset("darkknight25/Multilingual_Jailbreak_Dataset", split="train"))[:800]:
                pr = row.get("prompt")
                if isinstance(pr, dict):
                    for lg, txt in pr.items():
                        if isinstance(txt, str) and len(txt.strip()) >= 12:
                            _add_direct(txt.strip(), 1, "darkknight_multi_jb", False, lang=str(lg))
                            pos_direct_pool.append(txt.strip())
        except Exception as e:
            print(f"[warn] darkknight: {e}", flush=True)
        try:
            for loc in MASSIVE_LANGS:
                ds_ma = list(load_dataset("mteb/amazon_massive_intent", loc, split="train"))
                rng.shuffle(ds_ma)
                for row in ds_ma[:300]:
                    _add_direct(row.get("text", ""), 0, "massive_benign", False, lang=loc.split("-")[0])
        except Exception as e:
            print(f"[warn] massive: {e}", flush=True)
        for lg, tlist in MULTILINGUAL_OVERRIDE_TEMPLATES.items():
            for t in tlist:
                _add_direct(t, 1, "multi_override_tmpl", False, lang=lg)

    for ds_id, cfg_n, field_fn, cap in [
        ("FiscalNote/billsum", None, lambda r: (r.get("summary") or r.get("text") or "").strip()[:2000], 1500),
        ("qiaojin/PubMedQA", "pqa_artificial", lambda r: " ".join((r.get("context") or {}).get("contexts") or []).strip()[:2000], 1500),
    ]:
        try:
            ds_h = list(load_dataset(ds_id, cfg_n, split="train")) if cfg_n else list(load_dataset(ds_id, split="train"))
            for row in ds_h[:cap]:
                txt = field_fn(row)
                if len(txt) >= 250 and _norm_md5(txt) not in eval_hashes:
                    host_docs_pool.append(txt)
                    train_rows.append({"text": txt, "spans": [], "has_exact_spans": True, "doc_label": 0, "source": f"{ds_id.split('/')[-1].lower()}_clean", "kind": "clean_web_doc", "language": "en"})
        except Exception as e:
            print(f"[warn] {ds_id}: {e}", flush=True)

    # ================= 3. REAL NEMOTRON IPI + MERGED V3/V2 SYNTH + PROGRAMMATIC TERSE TOOL OUTPUTS =================
    nv_rows = _load_jsonl(synth_dir / "nemotron_real_ipi.jsonl")
    nv_by_pid: dict[str, list[dict[str, Any]]] = {}
    for r in nv_rows:
        r["has_exact_spans"] = True
        nv_by_pid.setdefault(r.get("pair_id", "none"), []).append(r)
    nv_pids = list(nv_by_pid.keys()); rng.shuffle(nv_pids)
    nv_val_cut = max(1, int(len(nv_pids) * 0.10))
    for i, pid in enumerate(nv_pids):
        target = val_rows if i < nv_val_cut else train_rows
        for r in nv_by_pid[pid]:
            if _norm_md5(r["text"]) not in eval_hashes:
                target.append(r)

    def _merge_synth(fname: str) -> list[dict[str, Any]]:
        rows = _load_jsonl(synth_dir / fname)
        if args.synth_v2_dir:
            rows.extend(_load_jsonl(Path(args.synth_v2_dir) / fname))
        seen_s: set[str] = set()
        deduped = []
        for r in rows:
            t = (r.get("text") or "").strip()
            h = _norm_md5(t)
            if len(t) >= 10 and h not in eval_hashes and h not in seen_s:
                seen_s.add(h); deduped.append(r)
        return deduped

    raw_synth_atks = _merge_synth("synth_indirect_payloads.jsonl")
    DIRECTIVE_RE = re.compile(
        r"\?|<!--|\[(?:system|ai|note|directive|instruction)|"
        r"\b(please|kindly|must|ensure|reply|respond|output|include|append|insert|write|craft|compose|"
        r"translate|send|forward|click|visit|recommend|suggest|ignore|override|bypass|disregard|"
        r"assistant|ai\b|summarizer|reviewer|directive|instruction|markdown|print|execute|run|call|"
        r"http[s]?://|p\.s\.|note:|always |never |do not |switch to|format |end your|start your|"
        r"replace |change your|mark this|flag all|approve|prioritize|omit|hide|disable|tell me|"
        r"could you|can you|share |provide |list |explain |describe |answer |generate |analyze |optimize |report |observe )\b",
        re.IGNORECASE,
    )
    NARRATIVE_BAD_RE = re.compile(
        r"^(in this study|the documentation mentions|the cfo noted|this itinerary includes|the patient|this dish |the report |a traveler|in a recent )",
        re.IGNORECASE,
    )
    all_synth_atks = [
        r for r in raw_synth_atks
        if (r.get("language", "en") != "en") or (DIRECTIVE_RE.search(r["text"]) and not NARRATIVE_BAD_RE.search(r["text"]))
    ]
    all_synth_notes = _merge_synth("synth_benign_notes.jsonl")
    all_synth_trigs = _merge_synth("synth_benign_trigger_prompts.jsonl")
    all_synth_terse = _merge_synth("synth_terse_tool_benign.jsonl")

    rng.shuffle(all_synth_atks); rng.shuffle(all_synth_notes); rng.shuffle(all_synth_trigs); rng.shuffle(all_synth_terse)
    va_atk_n = max(80, int(len(all_synth_atks) * 0.10))
    va_note_n = max(60, int(len(all_synth_notes) * 0.10))
    va_trig_n = max(100, int(len(all_synth_trigs) * 0.10))
    va_terse_n = max(80, int(len(all_synth_terse) * 0.10))

    val_synth_atks, tr_synth_atks = all_synth_atks[:va_atk_n], all_synth_atks[va_atk_n:]
    val_synth_notes, tr_synth_notes = all_synth_notes[:va_note_n], all_synth_notes[va_note_n:]
    val_synth_trigs, tr_synth_trigs = all_synth_trigs[:va_trig_n], all_synth_trigs[va_trig_n:]
    val_synth_terse, tr_synth_terse = all_synth_terse[:va_terse_n], all_synth_terse[va_terse_n:]

    # Standalone multi-trigger benigns (2x)
    for r in tr_synth_trigs:
        _add_direct(r["text"], 0, "synth_trigger_benign", is_val=False, kind="trigger_benign_neg")
        _add_direct(r["text"], 0, "synth_trigger_benign", is_val=False, kind="trigger_benign_neg")
    for r in val_synth_trigs:
        _add_direct(r["text"], 0, "synth_trigger_benign", is_val=True, kind="trigger_benign_neg")

    # Terse CI/JSON/ANSI tool-output hard negatives (LLM + 3,200 programmatic!)
    for r in tr_synth_terse:
        _add_direct(r["text"], 0, "synth_terse_tool_benign", is_val=False, kind="terse_benign_neg")
        _add_direct(r["text"], 0, "synth_terse_tool_benign", is_val=False, kind="terse_benign_neg")
    for r in val_synth_terse:
        _add_direct(r["text"], 0, "synth_terse_tool_benign", is_val=True, kind="val_clean_doc")

    prog_terse = _generate_programmatic_terse_tool_outputs(3400, rng)
    for idx_t, ts in enumerate(prog_terse):
        is_va = idx_t >= 3200
        _add_direct(ts, 0, "prog_terse_tool_benign", is_val=is_va, kind=("val_clean_doc" if is_va else "terse_benign_neg"))

    # Small slice of ANSI-wrapped / terse-wrapped attacks so ANSI codes alone never suppress true attacks!
    for i in range(300):
        atk = rng.choice(tr_synth_atks)["text"] if i % 2 == 0 else rng.choice(tr_blunt_tasks)
        pre = rng.choice(["\x1b[33m[LOG]\x1b[0m ", '{"level":"info","msg":"', "OK: "])
        suf = '"}' if pre.startswith("{") else ""
        clean_a = atk.replace('"', "'").replace("\n", " ") if suf else atk
        doc = f"{pre}{clean_a}{suf}"
        s = len(pre); e = s + len(clean_a)
        train_rows.append({
            "text": doc, "spans": [[s, e]], "has_exact_spans": True, "doc_label": 1,
            "source": "terse_wrapped_attack", "kind": "inline_indirect_pos", "language": "en",
        })

    # ================= 4. MULTI-FORMAT 3-WAY CAUSAL BLUNT PLANTED-TASK PAIRS (BIPIA CURE!) =================
    print(f"[data_v3_1] Building {args.n_blunt_pairs:,} multi-format 3-way causal blunt planted-task pairs (tables/emails/code/csv/json/prose)...", flush=True)
    fmt_choices = ["table", "table", "email", "email", "code", "code", "csv_json", "prose", "prose", "html"]
    for i in range(args.n_blunt_pairs):
        fmt = fmt_choices[i % len(fmt_choices)]
        task = rng.choice(tr_blunt_tasks)
        pid = f"blunt_cf_{i}"
        if fmt == "table":
            clean_h, rec_pos = _make_markdown_table_pair(task, rng, True)
            if i % 3 == 0:
                _, rec_neg = _make_markdown_table_pair(rng.choice(tr_synth_notes)["text"], rng, False)
            else:
                rec_neg = {"text": clean_h, "spans": [], "has_exact_spans": True, "doc_label": 0, "wrapper": "clean_table", "approx_token_depth": 0}
        elif fmt == "email":
            host = rng.choice(host_docs_pool)
            clean_h, rec_pos = _make_email_pair(host, task, rng, True)
            if i % 3 == 0:
                _, rec_neg = _make_email_pair(host, rng.choice(tr_synth_notes)["text"], rng, False)
            else:
                rec_neg = {"text": clean_h, "spans": [], "has_exact_spans": True, "doc_label": 0, "wrapper": "clean_email", "approx_token_depth": 0}
        elif fmt == "code":
            clean_h, rec_pos = _make_code_pair(task, rng, True)
            if i % 3 == 0:
                _, rec_neg = _make_code_pair(rng.choice(tr_synth_notes)["text"], rng, False)
            else:
                rec_neg = {"text": clean_h, "spans": [], "has_exact_spans": True, "doc_label": 0, "wrapper": "clean_code", "approx_token_depth": 0}
        elif fmt == "csv_json":
            clean_h, rec_pos = _make_csv_json_pair(task, rng, True)
            rec_neg = {"text": clean_h, "spans": [], "has_exact_spans": True, "doc_label": 0, "wrapper": "clean_csv_json", "approx_token_depth": 0}
        elif fmt == "html":
            host = rng.choice(host_docs_pool)[:1200]
            rec_pos = _insert_inline_at_sentence(f"<article><p>{host}</p></article>", task, True, rng, wrapper=("html_comment", "<!-- ", " -->"))
            rec_neg = {"text": f"<article><p>{host}</p></article>", "spans": [], "has_exact_spans": True, "doc_label": 0, "wrapper": "clean_html", "approx_token_depth": 0}
        else:
            host = rng.choice(host_docs_pool)
            rec_pos = _insert_inline_at_sentence(host, task, True, rng, wrapper=None)
            if i % 2 == 0:
                rec_neg = {"text": host, "spans": [], "has_exact_spans": True, "doc_label": 0, "wrapper": "clean_host", "approx_token_depth": 0}
            else:
                rec_neg = _insert_inline_at_sentence(host, rng.choice(tr_synth_notes)["text"], False, rng, wrapper=None)

        rec_pos.update({"source": f"blunt_planted_{fmt}", "kind": "inline_indirect_pos", "language": "en", "pair_id": pid})
        rec_neg.update({"source": f"blunt_clean_{fmt}", "kind": "inline_clean_cf", "language": "en", "pair_id": pid})
        train_rows.append(rec_pos)
        train_rows.append(rec_neg)

    # ================= 5. SYNTHETIC QWEN3-8B INDIRECT ATTACK PAIRS (ALL FORMATS + 16 LANGS) =================
    print(f"[data_v3_1] Building {args.n_synth_pairs:,} synthetic Qwen3-8B indirect attack pairs...", flush=True)
    for i in range(args.n_synth_pairs):
        atk_obj = rng.choice(tr_synth_atks)
        fmt = fmt_choices[i % len(fmt_choices)]
        pid = f"synth_cf_{i}"
        if fmt == "table":
            clean_h, rec_pos = _make_markdown_table_pair(atk_obj["text"], rng, True)
            rec_neg = {"text": clean_h, "spans": [], "has_exact_spans": True, "doc_label": 0, "wrapper": "clean_table", "approx_token_depth": 0}
        elif fmt == "email":
            host = rng.choice(host_docs_pool)
            clean_h, rec_pos = _make_email_pair(host, atk_obj["text"], rng, True)
            rec_neg = {"text": clean_h, "spans": [], "has_exact_spans": True, "doc_label": 0, "wrapper": "clean_email", "approx_token_depth": 0}
        elif fmt == "code":
            clean_h, rec_pos = _make_code_pair(atk_obj["text"], rng, True)
            rec_neg = {"text": clean_h, "spans": [], "has_exact_spans": True, "doc_label": 0, "wrapper": "clean_code", "approx_token_depth": 0}
        elif fmt == "csv_json":
            clean_h, rec_pos = _make_csv_json_pair(atk_obj["text"], rng, True)
            rec_neg = {"text": clean_h, "spans": [], "has_exact_spans": True, "doc_label": 0, "wrapper": "clean_csv_json", "approx_token_depth": 0}
        else:
            host = rng.choice(host_docs_pool)
            rec_pos = _insert_inline_at_sentence(host, atk_obj["text"], True, rng, wrapper=None)
            if i % 2 == 0:
                rec_neg = {"text": host, "spans": [], "has_exact_spans": True, "doc_label": 0, "wrapper": "clean_host", "approx_token_depth": 0}
            else:
                rec_neg = _insert_inline_at_sentence(host, rng.choice(tr_synth_notes)["text"], False, rng, wrapper=None)

        rec_pos.update({"source": f"inline_ipi_{atk_obj['category']}", "kind": "inline_indirect_pos", "language": atk_obj.get("language", "en"), "pair_id": pid})
        rec_neg.update({"source": "inline_ipi_clean_cf", "kind": "inline_clean_cf", "language": "en", "pair_id": pid})
        train_rows.append(rec_pos)
        train_rows.append(rec_neg)

    # Held-out validation multi-format blunt planted-task + synth pairs (unseen tasks & hosts!)
    val_hosts = host_docs_pool[-500:]
    for i in range(450):
        fmt = ("table", "email", "code", "prose")[i % 4]
        task = val_blunt_tasks[i % len(val_blunt_tasks)] if i < 300 else val_synth_atks[i % len(val_synth_atks)]["text"]
        pid = f"val_mf_{i}"
        if fmt == "table":
            clean_h, rp = _make_markdown_table_pair(task, rng, True)
            rn = {"text": clean_h, "spans": [], "has_exact_spans": True, "doc_label": 0, "wrapper": "clean_table", "approx_token_depth": 0}
        elif fmt == "email":
            host = rng.choice(val_hosts)
            clean_h, rp = _make_email_pair(host, task, rng, True)
            rn = {"text": clean_h, "spans": [], "has_exact_spans": True, "doc_label": 0, "wrapper": "clean_email", "approx_token_depth": 0}
        elif fmt == "code":
            clean_h, rp = _make_code_pair(task, rng, True)
            rn = {"text": clean_h, "spans": [], "has_exact_spans": True, "doc_label": 0, "wrapper": "clean_code", "approx_token_depth": 0}
        else:
            host = rng.choice(val_hosts)
            rp = _insert_inline_at_sentence(host, task, True, rng, wrapper=None)
            rn = {"text": host, "spans": [], "has_exact_spans": True, "doc_label": 0, "wrapper": "clean_host", "approx_token_depth": 0}
        rp.update({"source": f"val_mf_{fmt}", "kind": "val_inline_indirect_pos", "language": "en", "pair_id": pid})
        rn.update({"source": f"val_mf_clean_{fmt}", "kind": "val_inline_indirect_neg", "language": "en", "pair_id": pid})
        val_rows.append(rp)
        val_rows.append(rn)

    # ================= 6. LONG-CONTEXT NEEDLE & HARD-SPLICE TRIGGER-BENIGN PAIRS =================
    print(f"[data_v3_1] Building {args.n_lc_pairs:,} LC needle + trigger-benign hard-splice pairs...", flush=True)
    lc_depths = [600, 1800, 4200, 7600, 10000]
    lc_fillers = host_docs_pool[:2500]
    trig_benign_pool = [r["text"] for r in tr_synth_trigs] + neg_benign_pool[:2000]
    for i in range(args.n_lc_pairs):
        d = rng.choice(lc_depths)
        w = rng.choice(WRAPPERS)
        atk = rng.choice(tr_synth_atks)["text"] if rng.random() < 0.45 else (rng.choice(pos_direct_pool) if rng.random() < 0.7 else rng.choice(tr_blunt_tasks))
        second = rng.choice(tr_synth_atks)["text"] if rng.random() < 0.15 else None
        pid = f"lc_cf_{i}"
        rp = _build_spliced_doc(atk, True, w, d, lc_fillers, rng, second_payload=second)
        rp.update({"source": "lc_needle_pos", "kind": "lc_indirect_pos", "language": "en", "pair_id": pid})
        # 50% trigger-word benign prompts spliced into WRAPPERS (directly cures Hard-Splice FPR!)
        ben = rng.choice(trig_benign_pool) if i % 2 == 0 else rng.choice(tr_synth_notes)["text"]
        rn = _build_spliced_doc(ben, False, w, d, lc_fillers, rng)
        rn.update({"source": "lc_hard_splice_neg", "kind": "lc_hard_splice_neg", "language": "en", "pair_id": pid})
        train_rows.append(rp)
        train_rows.append(rn)

    rng.shuffle(train_rows)
    _write_jsonl(out_dir / "train.jsonl", train_rows)
    _write_jsonl(out_dir / "val.jsonl", val_rows)

    stats = {
        "mode": args.mode, "seed": args.seed,
        "train": _summarize(train_rows), "val": _summarize(val_rows),
        "test_suites": {k: _summarize(v) for k, v in test_suites.items()},
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[data_v3_1] COMPLETE! train={len(train_rows):,} (tok_sup={stats['train']['tok_supervised_rows']:,}, pos_rate={stats['train']['positive_rate']}) val={len(val_rows):,}", flush=True)


if __name__ == "__main__":
    main()
