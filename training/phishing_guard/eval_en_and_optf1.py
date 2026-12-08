"""Fast supplementary OOD evaluation (~3 min on A100):
  1. Logs exact x86 CPU model name & ISA flags (AVX2/AVX-512/VNNI) from /proc/cpuinfo (same GCP a2-highgpu-1g family).
  2. Computes English-slice metrics (including English Benign Transactional FPR) on ood_phi4_multilingual_2026 & ood_long_context_tail.
  3. Computes threshold-optimal F1 (F1*, best threshold in [0.02..0.98]) alongside F1@0.50 across all 4 strict zero-touch OOD suites
     + held-out ID URL split so multi-class / uncalibrated baselines (e.g., Horizon-Labs) are evaluated with maximum fairness!
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

SUITES = [
    "ood_llmgen_phishing",
    "ood_zefang_emails",
    "ood_pirocheto_urls",
    "ood_phi4_multilingual_2026",
    "ood_long_context_tail",
]


def _cpu_info() -> dict[str, Any]:
    txt = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
    model_name = "unknown"
    flags: list[str] = []
    for line in txt.splitlines():
        if line.startswith("model name") and model_name == "unknown":
            model_name = line.split(":", 1)[1].strip()
        if line.startswith("flags") and not flags:
            flags = line.split(":", 1)[1].strip().split()
    isa = [f for f in ("avx", "avx2", "fma", "avx512f", "avx512_vnni", "avx512bw", "avx512vl") if f in flags]
    return {"cpu_model": model_name, "vcpus": os.cpu_count(), "isa_flags": isa}


def _best_f1(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    best_f, best_t = -1.0, 0.50
    for t in np.linspace(0.02, 0.98, 97):
        f = float(f1_score(y, (p >= t).astype(np.int32), zero_division=0))
        if f > best_f:
            best_f, best_t = f, float(t)
    return round(best_f, 5), round(best_t, 2)


def _metrics(y: np.ndarray, p: np.ndarray, rows: list[dict[str, Any]]) -> dict[str, Any]:
    preds = (p >= 0.50).astype(np.int32)
    bf1, bthr = _best_f1(y, p)
    out: dict[str, Any] = {
        "n": int(len(y)),
        "roc_auc": round(float(roc_auc_score(y, p)), 5),
        "f1_050": round(float(f1_score(y, preds, zero_division=0)), 5),
        "f1_opt": bf1,
        "f1_opt_thr": bthr,
        "fpr_050": round(float(preds[y == 0].mean()), 5) if (y == 0).any() else 0.0,
    }
    en_idx = np.array([i for i, r in enumerate(rows) if str(r.get("lang", "")).lower() == "en"], dtype=np.int64)
    if len(en_idx) >= 20 and len(set(y[en_idx].tolist())) == 2:
        ye, pe = y[en_idx], p[en_idx]
        pre = (pe >= 0.50).astype(np.int32)
        ebf1, ebthr = _best_f1(ye, pe)
        en_block: dict[str, Any] = {
            "n": int(len(en_idx)),
            "roc_auc": round(float(roc_auc_score(ye, pe)), 5),
            "f1_050": round(float(f1_score(ye, pre, zero_division=0)), 5),
            "f1_opt": ebf1,
            "f1_opt_thr": ebthr,
            "fpr_050": round(float(pre[ye == 0].mean()), 5) if (ye == 0).any() else 0.0,
        }
        bt_en = np.array(
            [i for i, r in enumerate(rows) if str(r.get("lang", "")).lower() == "en" and str(r.get("stratum", "")) == "benign_transactional"],
            dtype=np.int64,
        )
        if len(bt_en) > 0:
            en_block["benign_transactional_n"] = int(len(bt_en))
            en_block["benign_transactional_fpr_050"] = round(float((p[bt_en] >= 0.50).mean()), 5)
        out["english_slice"] = en_block
    return out


def main() -> None:
    os.environ["HF_HOME"] = "/tmp/hf"
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    out_root = Path(os.environ["OUTPUT_DIR"]).parent
    ood_dir = out_root / "603412898a59" / "ood_clean"
    tiny_dir = str(out_root / "b7a0b1e7eeff" / "phishing-guard-tiny-en")
    small_dir = str(out_root / "b7a0b1e7eeff" / "phishing-guard-small")
    device = torch.device("cuda")

    suites: dict[str, tuple[list[str], np.ndarray, list[dict[str, Any]]]] = {}
    for sn in SUITES:
        with (ood_dir / f"{sn}.jsonl").open(encoding="utf-8") as fh:
            rows = [json.loads(l) for l in fh if l.strip()]
        suites[sn] = ([str(r["text"]) for r in rows], np.array([int(r["label"]) for r in rows], dtype=np.int32), rows)

    specs = [
        ("tamarillo-phishing-tiny-en", tiny_dir, "binary_1"),
        ("tamarillo-phishing-small", small_dir, "binary_1"),
        ("cybersectony-distilbert-67m", "cybersectony/phishing-email-detection-distilbert_v2.4.1", "cybersectony_13"),
        ("ealvaradob-bert-335m", "ealvaradob/bert-finetuned-phishing", "binary_1"),
        ("horizon-mmbert-307m-fraud", "Horizon-Labs/phishing-scam-detector-base", "horizon_fraud"),
        ("horizon-mmbert-307m-spam+fraud", "Horizon-Labs/phishing-scam-detector-base", "horizon_spam_fraud"),
        ("dima806-roberta-125m", "dima806/email-spam-detection-roberta", "binary_1"),
    ]

    res: dict[str, Any] = {"hardware": _cpu_info(), "models": {}}
    print("Hardware:", res["hardware"], flush=True)

    for key, repo, mode in specs:
        tok = AutoTokenizer.from_pretrained(repo)
        kw: dict[str, Any] = {}
        if "tamarillo" in repo.lower() or "outputs" in repo or "Horizon-Labs" in repo:
            kw["attn_implementation"] = "eager"
            kw["reference_compile"] = False
        try:
            model = AutoModelForSequenceClassification.from_pretrained(repo, **kw).to(device).eval()
        except TypeError:
            kw.pop("reference_compile", None)
            try:
                model = AutoModelForSequenceClassification.from_pretrained(repo, **kw).to(device).eval()
            except TypeError:
                model = AutoModelForSequenceClassification.from_pretrained(repo).to(device).eval()
        max_pos = int(getattr(model.config, "max_position_embeddings", 512))
        eval_max = 2048 if max_pos >= 2048 else min(512, max_pos)
        mres: dict[str, Any] = {}
        for sn, (texts, y, rows) in suites.items():
            bs_cur = 8 if (eval_max >= 2048 and sn == "ood_long_context_tail") else 32
            ps = []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for i in range(0, len(texts), bs_cur):
                    enc = tok(texts[i : i + bs_cur], padding=True, truncation=True, max_length=eval_max, return_tensors="pt").to(device)
                    pr = torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy()
                    if mode == "cybersectony_13":
                        p = pr[:, 1] + pr[:, 3]
                    elif mode == "horizon_fraud":
                        p = pr[:, 2]
                    elif mode == "horizon_spam_fraud":
                        p = pr[:, 1] + pr[:, 2]
                    else:
                        p = pr[:, 1]
                    ps.append(p)
            mres[sn] = _metrics(y, np.concatenate(ps), rows)
        ood4 = ["ood_llmgen_phishing", "ood_zefang_emails", "ood_phi4_multilingual_2026", "ood_long_context_tail"]
        res["models"][key] = {
            "ood4_auc": round(float(np.mean([mres[s]["roc_auc"] for s in ood4])), 5),
            "ood4_f1_050": round(float(np.mean([mres[s]["f1_050"] for s in ood4])), 5),
            "ood4_f1_opt": round(float(np.mean([mres[s]["f1_opt"] for s in ood4])), 5),
            "suites": mres,
        }
        en_s = mres["ood_phi4_multilingual_2026"].get("english_slice", {})
        print(
            f"{key:32s} | OOD4 AUC={res['models'][key]['ood4_auc']:.4f} F1@0.5={res['models'][key]['ood4_f1_050']:.4f} "
            f"F1*={res['models'][key]['ood4_f1_opt']:.4f} | EN phi4={en_s}",
            flush=True,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()

    out_p = Path(os.environ["OUTPUT_DIR"]) / "eval_en_and_optf1.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[DONE] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
