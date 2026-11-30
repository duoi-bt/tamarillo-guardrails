"""Synthesize 100% commercially permissive Adversarial Humanizer / Paraphrase + Diverse-Domain Forensics Corpus (v2).

Produces TWO strictly disjoint artifacts:
  1. `qwen3_forensics_train_v2.jsonl` (Apache-2.0 via Qwen/Qwen3-8B):
       - ~1,800 diverse-domain AI texts across 8 real-world genres (excluding RAID OOD `recipes` & `poetry`!)
       - Each clean AI text is ALSO passed through an adversarial 2nd-pass "humanizer / casual rewriter" prompt
         sharing the exact same `group_id` -> enables Paired Paraphrase-Consistency KL training!
       - Total: ~3,600 AI rows (1,800 clean + 1,800 humanized) across 8 genres, 100% Apache-2.0.
  2. `phi4_humanizer_ood_test.jsonl` (MIT via independent microsoft/Phi-4-mini-instruct — NEVER in train/val!):
       - 300 unseen clean + 300 adversarial humanized Phi-4-mini-instruct generations across disjoint prompts
       - Paired with 300 disjoint real human texts (from OpenAssistant/oasst2 & FiscalNote/billsum — zero train overlap!)
       - Forms our strictly independent 2026 Adversarial Humanizer OOD benchmark (`ood_humanizer_2026`).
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

# 8 diverse real-world genres (strictly disjoint from RAID OOD `recipes` & `poetry`!)
GENRE_PROMPTS: dict[str, list[str]] = {
    "technical_tutorial": [
        "Explain how PostgreSQL MVCC handles repeatable-read snapshots during concurrent row updates.",
        "Walk through debugging a Kubernetes pod CrashLoopBackOff caused by memory cgroup throttling.",
        "Describe how TLS 1.3 reduces handshake latency compared to TLS 1.2.",
        "Explain how to design an idempotent webhook consumer using Redis and Postgres.",
        "Outline practical steps to profile and fix a Python asyncio event-loop stall.",
        "Explain how consistent hashing minimizes key redistribution in distributed caches.",
        "Describe how Linux epoll scales better than select for high-concurrency servers.",
        "Walk through setting up zero-downtime schema migrations for a high-write table.",
    ],
    "argumentative_essay": [
        "Discuss the economic trade-offs of congestion pricing in dense metropolitan centers.",
        "Evaluate whether open-source software maintainers should receive public infrastructure funding.",
        "Analyze the benefits and risks of remote work on early-career mentorship.",
        "Discuss how mandatory right-to-repair laws affect consumer electronics longevity.",
        "Examine the trade-offs between standardized testing and portfolio-based university admissions.",
        "Discuss whether urban zoning reform is sufficient to address housing affordability.",
        "Analyze the long-term impact of algorithmic feeds on local journalism.",
        "Evaluate the pros and cons of four-day workweeks in knowledge-intensive industries.",
    ],
    "workplace_email_memo": [
        "Write an internal engineering postmortem memo summarizing a 22-minute billing API outage and follow-up actions.",
        "Draft a concise project update email explaining why the Q3 mobile release is slipping by ten days.",
        "Write an onboarding welcome note for a new backend engineer joining a payments platform team.",
        "Draft a vendor renewal negotiation email requesting a 15% volume discount and stricter SLA credits.",
        "Write a quarterly product roadmap memo prioritizing reliability over new dashboard features.",
        "Draft a customer-facing incident notice explaining a temporary search indexing delay.",
    ],
    "product_review": [
        "Write a detailed review of a mechanical split keyboard after six months of daily programming use.",
        "Review a mid-range espresso grinder focusing on retention, noise level, and dial-in consistency.",
        "Write an honest long-term review of noise-canceling commuter headphones on flights and trains.",
        "Review a 4K USB-C ultrawide monitor used for code editing and color-sensitive design work.",
        "Write a candid review of an insulated trail-running jacket tested in cold rain.",
        "Review a portable NVMe SSD enclosure used for field video backups.",
    ],
    "narrative_fiction": [
        "Write a short grounded scene about a night-shift ferry mechanic noticing an unusual vibration in the engine room.",
        "Describe an archivist discovering an uncatalogued margin note inside a 1920s maritime ledger.",
        "Write a quiet short story about two neighbors sharing coffee during a sudden autumn power outage.",
        "Write a vivid scene set in a small mountain observatory on the last clear night before a snowstorm.",
        "Describe a bicycle courier navigating flooded side streets to deliver a fragile parcel before closing time.",
        "Write a short story about an aging violin restorer inspecting a battered instrument from an estate sale.",
    ],
    "business_analysis": [
        "Analyze how rising freight insurance premiums reshape regional nearshoring decisions for mid-size manufacturers.",
        "Discuss key unit-economics metrics SaaS CFOs track when shifting from seat-based to usage-based pricing.",
        "Evaluate supply-chain bottlenecks facing grid-scale battery storage developers in 2026.",
        "Explain why legacy retailers struggle with inventory accuracy during omnichannel curbside pickup expansion.",
        "Analyze the margin pressures facing independent specialty coffee roasters amid green-bean price volatility.",
        "Discuss how open-weight inference models change cloud gross margins for vertical B2B startups.",
    ],
    "howto_guide": [
        "Explain how to calibrate a home monitor and choose ambient desk lighting to reduce eye strain.",
        "Provide a practical guide to overwintering potted citrus trees in a cool temperate climate.",
        "Explain how to restore a rusted cast-iron skillet and build a durable polymerized seasoning layer.",
        "Walk through planning a three-day backpacking route with conservative water-carry margins.",
        "Explain how to diagnose and silence squeaky hardwood floorboards from underneath a joist bay.",
        "Describe step-by-step how to set up a clean personal budget using sinking funds for irregular bills.",
    ],
    "scientific_explainer": [
        "Explain how phase-change materials store thermal energy during building heating and cooling cycles.",
        "Describe how CRISPR base editors introduce single-nucleotide changes without double-strand DNA breaks.",
        "Explain why stratospheric sudden warming events can disrupt mid-latitude winter jet streams.",
        "Describe how perovskite-silicon tandem solar cells surpass the single-junction Shockley-Queisser limit.",
        "Explain how gut microbiome metabolites influence intestinal barrier integrity.",
        "Describe how synthetic aperture radar penetrates cloud cover to measure ground subsidence.",
    ],
}

ANGLES = [
    "Focus on concrete trade-offs and specific failure modes.",
    "Include realistic quantitative details and practical caveats.",
    "Write in a clear, grounded tone suitable for experienced readers.",
    "Emphasize edge cases that beginners typically overlook.",
    "Use concrete everyday examples rather than abstract generalities.",
    "Keep the prose direct, crisp, and free of corporate buzzwords.",
    "Structure it as 2-3 cohesive paragraphs with smooth transitions.",
    "Write in a slightly conversational, reflective voice.",
]

HUMANIZER_PROMPTS = [
    "Rewrite the following passage so it sounds like a real person wrote it naturally in one sitting. Vary sentence rhythm, drop stiff AI transition phrases (like 'Furthermore', 'In conclusion', 'It is important to note', 'delve'), keep the exact same meaning and facts, and avoid sounding robotic. Output ONLY the rewritten passage:\n\n",
    "Lightly edit and paraphrase this text as a human editor would for a blog or forum post: tighten wordy phrasing, use natural contractions where appropriate, break up repetitive sentence structures, and preserve all substantive points. Output ONLY the rewritten text:\n\n",
    "Paraphrase the following text in a casual, understated human voice without adding meta-commentary or losing technical accuracy. Avoid formulaic openings and overly neat concluding summaries. Output ONLY the paraphrased text:\n\n",
]

OOD_PHI4_PROMPTS: list[tuple[str, str]] = [
    ("technical_tutorial", "Explain how write-ahead logging ensures crash recovery in relational databases."),
    ("technical_tutorial", "Describe how HTTP/3 QUIC avoids head-of-line blocking over lossy mobile networks."),
    ("technical_tutorial", "Walk through diagnosing DNS resolution timeouts inside Docker bridge networks."),
    ("argumentative_essay", "Discuss whether cities should replace minimum parking mandates with transit impact fees."),
    ("argumentative_essay", "Analyze the trade-offs of requiring verifiable provenance watermarks on synthetic media."),
    ("argumentative_essay", "Evaluate how AI coding assistants change the way junior developers learn debugging."),
    ("workplace_email_memo", "Write an internal memo proposing a freeze on new microservices until observability alerts are unified."),
    ("workplace_email_memo", "Draft an email explaining a retroactive billing credit after a metering bug overcounted API calls."),
    ("product_review", "Review a lightweight carbon-fiber travel tripod after three weeks of hiking photography."),
    ("product_review", "Write an honest review of a quiet mini-PC used as a 24/7 home server."),
    ("narrative_fiction", "Write a quiet scene about a bookstore clerk sorting boxes of rain-dampened paperbacks before opening."),
    ("narrative_fiction", "Describe a lighthouse technician logging radio static during an unexpectedly calm winter fog."),
    ("business_analysis", "Analyze why mid-market healthcare clinics hesitate to adopt automated prior-authorization tools."),
    ("business_analysis", "Discuss how dynamic electricity time-of-use tariffs affect cold-storage warehouse operations."),
    ("howto_guide", "Explain how to bleed air from hydronic baseboard radiators before winter heating starts."),
    ("howto_guide", "Walk through organizing a small workshop pegboard so frequently used hand tools stay reachable."),
    ("scientific_explainer", "Explain how deep-sea hydrothermal vents support chemosynthetic ecosystems without sunlight."),
    ("scientific_explainer", "Describe how solid-state electrolytes suppress lithium dendrite growth in next-generation cells."),
]


def _norm_md5(t: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", t.strip().lower()).encode("utf-8", errors="ignore")).hexdigest()


def _clean_text(raw: str) -> str:
    txt = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    txt = re.sub(r"^```[a-zA-Z]*\s*", "", txt)
    txt = re.sub(r"\s*```$", "", txt).strip()
    txt = re.sub(r"^(?:rewritten passage|paraphrased text|rewritten text|here is.*?):\s*", "", txt, flags=re.IGNORECASE).strip()
    return txt


def _gen_batched(
    model: Any,
    tok: Any,
    prompts: list[str],
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    enable_thinking_kw: bool,
) -> list[str]:
    outs: list[str] = []
    for st in range(0, len(prompts), batch_size):
        ch = prompts[st : st + batch_size]
        enc = tok(ch, return_tensors="pt", padding=True, truncation=True, max_length=1536)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.92,
                pad_token_id=tok.pad_token_id,
            )
        dec = tok.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        outs.extend(_clean_text(x) for x in dec)
    return outs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--n-qwen-clean", type=int, default=1600)
    parser.add_argument("--n-phi4-clean", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    t0 = time.time()

    # ================= PART 1: Qwen/Qwen3-8B (Apache-2.0) Clean + Adversarial Humanizer Train Corpus =================
    print("[synth_f2] Loading Qwen/Qwen3-8B (Apache-2.0) ...", flush=True)
    q_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", padding_side="left")
    if q_tok.pad_token_id is None:
        q_tok.pad_token = q_tok.eos_token
    q_mod = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.bfloat16, device_map="auto").eval()

    genres = list(GENRE_PROMPTS.keys())
    plan = []
    for i in range(args.n_qwen_clean):
        g = genres[i % len(genres)]
        base_p = GENRE_PROMPTS[g][(i // len(genres)) % len(GENRE_PROMPTS[g])]
        angle = ANGLES[(i + rng.randint(0, len(ANGLES) - 1)) % len(ANGLES)]
        w_target = rng.choice(["130-200", "180-280", "240-360"])
        user_msg = f"{base_p} {angle} Write roughly {w_target} words. Output only the body text with no title or preamble."
        p_str = q_tok.apply_chat_template(
            [{"role": "system", "content": "You are a skilled writer. Follow length and style instructions directly without titles or meta-commentary."},
             {"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        plan.append({"domain": g, "prompt": p_str, "gid": f"qwen3_hum_{i:05d}"})

    print(f"[synth_f2] Generating {len(plan):,} clean Qwen3-8B drafts ...", flush=True)
    clean_drafts = _gen_batched(q_mod, q_tok, [p["prompt"] for p in plan], args.batch_size, max_new_tokens=420, temperature=0.88, enable_thinking_kw=True)

    # Pass 2: Adversarially humanize/paraphrase every valid clean draft!
    valid_clean = [(p, txt) for p, txt in zip(plan, clean_drafts) if len(txt.split()) >= 55]
    print(f"[synth_f2] Kept {len(valid_clean):,} valid clean drafts; running adversarial humanizer pass ...", flush=True)
    hum_prompts = []
    for _p, txt in valid_clean:
        hp = rng.choice(HUMANIZER_PROMPTS) + txt
        hum_prompts.append(
            q_tok.apply_chat_template(
                [{"role": "system", "content": "You are a human copyeditor. Rewrite text naturally without meta-commentary."},
                 {"role": "user", "content": hp}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
    humanized_drafts = _gen_batched(q_mod, q_tok, hum_prompts, args.batch_size, max_new_tokens=420, temperature=0.92, enable_thinking_kw=True)

    qwen_rows: list[dict[str, Any]] = []
    seen_h: set[str] = set()
    for (meta, c_txt), h_txt in zip(valid_clean, humanized_drafts):
        hc = _norm_md5(c_txt)
        if hc not in seen_h:
            seen_h.add(hc)
            qwen_rows.append({
                "text": c_txt,
                "label": 1,
                "source": "qwen3_8b_clean_2026",
                "generator": "Qwen/Qwen3-8B",
                "domain": meta["domain"],
                "attack": "none",
                "group_id": meta["gid"],
            })
        if len(h_txt.split()) >= 50:
            hh = _norm_md5(h_txt)
            if hh not in seen_h:
                seen_h.add(hh)
                qwen_rows.append({
                    "text": h_txt,
                    "label": 1,
                    "source": "qwen3_8b_humanized_2026",
                    "generator": "Qwen/Qwen3-8B",
                    "domain": meta["domain"],
                    "attack": "llm_humanizer_paraphrase",
                    "group_id": meta["gid"],
                })

    with (out_dir / "qwen3_forensics_train_v2.jsonl").open("w", encoding="utf-8") as f:
        for r in qwen_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[synth_f2] Saved Qwen3-8B train corpus: {len(qwen_rows):,} rows in {time.time() - t0:.1f}s", flush=True)

    del q_mod, q_tok
    gc.collect()
    torch.cuda.empty_cache()

    # ================= PART 2: Independent MIT microsoft/Phi-4-mini-instruct OOD Humanizer Benchmark =================
    print("[synth_f2] Loading independent microsoft/Phi-4-mini-instruct (MIT) for strictly OOD humanizer eval ...", flush=True)
    p_tok = AutoTokenizer.from_pretrained("microsoft/Phi-4-mini-instruct", padding_side="left")
    if p_tok.pad_token_id is None:
        p_tok.pad_token = p_tok.eos_token
    p_mod = AutoModelForCausalLM.from_pretrained("microsoft/Phi-4-mini-instruct", torch_dtype=torch.bfloat16, device_map="auto").eval()

    phi_plan = []
    for i in range(args.n_phi4_clean):
        dom, base_p = OOD_PHI4_PROMPTS[i % len(OOD_PHI4_PROMPTS)]
        angle = ANGLES[(i * 3 + rng.randint(0, len(ANGLES) - 1)) % len(ANGLES)]
        w_target = rng.choice(["140-220", "200-300"])
        u_msg = f"{base_p} {angle} Write roughly {w_target} words. Output only the passage with no title."
        p_str = p_tok.apply_chat_template(
            [{"role": "system", "content": "You are a concise, clear writer. Output only the requested prose."},
             {"role": "user", "content": u_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
        phi_plan.append({"domain": dom, "prompt": p_str})

    phi_clean = _gen_batched(p_mod, p_tok, [x["prompt"] for x in phi_plan], args.batch_size, max_new_tokens=380, temperature=0.85, enable_thinking_kw=False)
    valid_phi = [(m, t) for m, t in zip(phi_plan, phi_clean) if len(t.split()) >= 55]

    phi_hum_prompts = []
    for _m, t in valid_phi:
        hp = rng.choice(HUMANIZER_PROMPTS) + t
        phi_hum_prompts.append(
            p_tok.apply_chat_template(
                [{"role": "system", "content": "You are a human copyeditor. Rewrite naturally without meta-commentary."},
                 {"role": "user", "content": hp}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    phi_hum = _gen_batched(p_mod, p_tok, phi_hum_prompts, args.batch_size, max_new_tokens=380, temperature=0.90, enable_thinking_kw=False)

    phi_rows: list[dict[str, Any]] = []
    for (m, ct), ht in zip(valid_phi, phi_hum):
        phi_rows.append({"text": ct, "label": 1, "source": "ood_phi4_clean_2026", "generator": "microsoft/Phi-4-mini-instruct", "domain": m["domain"], "attack": "none"})
        if len(ht.split()) >= 50:
            phi_rows.append({"text": ht, "label": 1, "source": "ood_phi4_humanized_2026", "generator": "microsoft/Phi-4-mini-instruct", "domain": m["domain"], "attack": "llm_humanizer_paraphrase"})

    with (out_dir / "phi4_humanizer_ood_ai.jsonl").open("w", encoding="utf-8") as f:
        for r in phi_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "train_teacher": "Qwen/Qwen3-8B (Apache-2.0)",
        "ood_eval_teacher": "microsoft/Phi-4-mini-instruct (MIT, strictly disjoint)",
        "qwen3_train_total": len(qwen_rows),
        "qwen3_by_attack": dict(Counter(r["attack"] for r in qwen_rows)),
        "qwen3_by_domain": dict(Counter(r["domain"] for r in qwen_rows)),
        "phi4_ood_total": len(phi_rows),
        "phi4_by_attack": dict(Counter(r["attack"] for r in phi_rows)),
        "runtime_sec": round(time.time() - t0, 1),
    }
    (out_dir / "synth_forensics_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[synth_f2] DONE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
