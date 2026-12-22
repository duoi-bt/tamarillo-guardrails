"""Unified Head-to-Head Multilingual + English Forensics Evaluation Suite
for Tamarillo/ai-text-forensics-guard-small (140.6M mmBERT-small, 10 langs, 8K RoPE).

Evaluates 7 models on the exact same GPU across:
  A. Strictly External Public Multilingual OOD (100% zero-touch):
     1. semeval2024_m4_multilingual_test (d0rj/SemEval2024-task8 subtaskA_multilingual test, n=2,400)
     2. portuguese_human_vs_ai_ood (Samambas/Human_vs_AI_Portuguese, n=1,000)
  B. Author-Created Generator-Disjoint 2026 10-Lang OOD:
     3. phi4_multilingual_ood_2026 (MIT microsoft/Phi-4-mini-instruct clean + humanized vs disjoint C4/Wiki, 10 langs)
        -> also breaks out clean vs humanized and per-language AUC/F1 across all 10 langs!
  C. Existing Frozen English OOD-6 + ESL Human FPR + 2026 Frontier/Humanizer Suites:
     4. ood_raid_unseen_models, ood_raid_unseen_domains, ood_raid_unseen_attacks, ood_raid_long_docs,
        ood_dmitva, ood_esl_human (FPR), ood_humanizer_2026, ood_frontier_2026
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_suite import DesklibAIDetectionModel


def _load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


def _tpr_at_fpr(y: np.ndarray, p: np.ndarray, target_fpr: float = 0.05) -> float:
    if len(set(y.tolist())) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y, p)
    mask = fpr <= target_fpr
    return float(tpr[mask].max()) if np.any(mask) else 0.0


def _score_binary(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    preds = (p >= 0.50).astype(np.int32)
    neg = y == 0
    pos = y == 1
    out: dict[str, Any] = {
        "n": int(len(y)),
        "n_pos": int(pos.sum()),
        "n_neg": int(neg.sum()),
        "fpr_050": round(float((preds[neg] == 1).mean()), 5) if neg.any() else None,
        "tpr_050": round(float((preds[pos] == 1).mean()), 5) if pos.any() else None,
    }
    if pos.any() and neg.any():
        out["roc_auc"] = round(float(roc_auc_score(y, p)), 5)
        out["f1_050"] = round(float(f1_score(y, preds, zero_division=0)), 5)
        out["tpr_at_5fpr"] = round(_tpr_at_fpr(y, p, 0.05), 5)
    else:
        out["roc_auc"] = None
        out["f1_050"] = None
        out["tpr_at_5fpr"] = None
    return out


class UniversalDetector:
    def __init__(self, name: str, path_or_id: str, device: str = "cuda") -> None:
        self.name = name
        self.path_or_id = path_or_id
        self.device = device
        low = path_or_id.lower()
        self.is_desklib = "desklib" in low
        self.tok = AutoTokenizer.from_pretrained(path_or_id, use_fast=True)

        if self.is_desklib:
            self.model = DesklibAIDetectionModel.from_pretrained(path_or_id).to(device).eval()
            self.max_len = 768
            self.ai_idx = 1
            self.mode = "desklib"
        else:
            cfg = AutoConfig.from_pretrained(path_or_id)
            if hasattr(cfg, "reference_compile"):
                cfg.reference_compile = False
            kw: dict[str, Any] = {"config": cfg}
            if getattr(cfg, "model_type", "") == "modernbert":
                kw["attn_implementation"] = "eager"
            self.model = AutoModelForSequenceClassification.from_pretrained(path_or_id, **kw).to(device).eval()
            max_pos = int(getattr(cfg, "max_position_embeddings", 512) or 512)
            self.max_len = min(2048, max_pos - 2) if max_pos >= 1024 else min(512, max_pos)
            n_lbl = int(getattr(cfg, "num_labels", 2))
            id2l = {int(k): str(v).lower() for k, v in (getattr(cfg, "id2label", None) or {}).items()}
            if n_lbl == 1:
                self.mode = "sigmoid"
            elif n_lbl > 2:
                # e.g., tropa-mini {0: human, 1: ai, 2: ai_edited, 3: humanized} -> p(AI) = 1 - p(human)
                self.mode = "one_minus_human"
                self.human_idx = next((i for i, v in id2l.items() if "human" in v and "humaniz" not in v), 0)
            else:
                self.mode = "softmax2"
                ai_cand = next((i for i, v in id2l.items() if any(k in v for k in ("ai", "machine", "fake", "gen", "gpt", "llm"))), None)
                self.ai_idx = 1 if ai_cand is None else ai_cand
        self.params_m = round(sum(p.numel() for p in self.model.parameters()) / 1e6, 2)

    @torch.inference_mode()
    def predict_probs(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        n = len(texts)
        order = sorted(range(n), key=lambda i: len(texts[i]))
        probs = np.zeros(n, dtype=np.float32)
        use_bf16 = self.device == "cuda" and torch.cuda.is_bf16_supported()
        amp_dt = torch.bfloat16 if use_bf16 else torch.float16

        i = 0
        while i < n:
            max_ch = len(texts[order[min(n - 1, i + batch_size - 1)]])
            bs = batch_size
            if max_ch > 4000:
                bs = min(bs, 8)
            elif max_ch > 2000:
                bs = min(bs, 16)
            idxs = order[i : i + bs]
            enc = self.tok(
                [texts[k] for k in idxs],
                padding=True,
                truncation=True,
                max_length=self.max_len,
                return_token_type_ids=False,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(self.device == "cuda")):
                if self.mode == "desklib":
                    out = torch.sigmoid(self.model(enc["input_ids"], enc["attention_mask"]).squeeze(-1)).float()
                else:
                    lg = self.model(**enc).logits.float()
                    if self.mode == "sigmoid":
                        out = torch.sigmoid(lg.squeeze(-1))
                    elif self.mode == "one_minus_human":
                        sm = torch.softmax(lg, dim=-1)
                        out = 1.0 - sm[:, self.human_idx]
                    else:
                        out = torch.softmax(lg, dim=-1)[:, self.ai_idx]
            arr = out.cpu().numpy()
            for k, v in zip(idxs, arr):
                probs[k] = float(v)
            i += len(idxs)
        return probs

    def close(self) -> None:
        del self.model, self.tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ml-data-dir", type=str, required=True)
    ap.add_argument("--en-data-dir", type=str, required=True)
    ap.add_argument("--models", nargs="+", required=True, help="name=path_or_hf_id pairs")
    ap.add_argument("--out-json", type=str, required=True)
    args = ap.parse_args()

    ml_dir = Path(args.ml_data_dir)
    en_dir = Path(args.en_data_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    suites: dict[str, list[dict[str, Any]]] = {
        "ext_semeval2024_ml": _load_jsonl(ml_dir / "semeval2024_m4_multilingual_test.jsonl"),
        "ext_portuguese_ood": _load_jsonl(ml_dir / "portuguese_human_vs_ai_ood.jsonl"),
        "diag_phi4_ml_10lang": _load_jsonl(ml_dir / "phi4_multilingual_ood_2026.jsonl"),
    }
    en_files = [
        "ood_raid_unseen_models",
        "ood_raid_unseen_domains",
        "ood_raid_unseen_attacks",
        "ood_raid_long_docs",
        "ood_dmitva",
        "ood_esl_human",
        "ood_humanizer_2026",
        "ood_frontier_2026",
    ]
    for s in en_files:
        p = en_dir / f"{s}.jsonl"
        if p.exists():
            suites[s] = _load_jsonl(p)

    results: dict[str, Any] = {"models": {}}
    for spec in args.models:
        name, path_or_id = spec.split("=", 1)
        t0 = time.time()
        print(f"\n[eval_ml] === Evaluating {name} ({path_or_id}) ===", flush=True)
        try:
            det = UniversalDetector(name, path_or_id, device=device)
            m_out: dict[str, Any] = {
                "path_or_id": path_or_id,
                "params_m": det.params_m,
                "max_len": det.max_len,
                "mode": det.mode,
                "suites": {},
            }
            for sname, rows in suites.items():
                texts = [str(r["text"]) for r in rows]
                y = np.array([int(r["label"]) for r in rows], dtype=np.int32)
                p = det.predict_probs(texts, batch_size=32)
                sc = _score_binary(y, p)
                if sname == "diag_phi4_ml_10lang":
                    # Per-language + clean vs humanized breakdown
                    by_l: dict[str, list[int]] = defaultdict(list)
                    for idx, r in enumerate(rows):
                        by_l[str(r.get("lang", "unk"))].append(idx)
                    sc["by_lang"] = {l: _score_binary(y[idxs], p[idxs]) for l, idxs in sorted(by_l.items())}
                    clean_idx = [idx for idx, r in enumerate(rows) if r.get("attack") != "llm_humanizer_paraphrase"]
                    hum_idx = [idx for idx, r in enumerate(rows) if int(r["label"]) == 0 or r.get("attack") == "llm_humanizer_paraphrase"]
                    sc["clean_only"] = _score_binary(y[clean_idx], p[clean_idx])
                    sc["humanized_only"] = _score_binary(y[hum_idx], p[hum_idx])
                m_out["suites"][sname] = sc
                print(
                    f"  {sname:28s}: auc={sc['roc_auc']} f1={sc['f1_050']} fpr={sc['fpr_050']} tpr@5%={sc['tpr_at_5fpr']}",
                    flush=True,
                )
            # Compute summary aggregates
            su = m_out["suites"]
            m_out["ext_ml2_mean_auc"] = round((su["ext_semeval2024_ml"]["roc_auc"] + su["ext_portuguese_ood"]["roc_auc"]) / 2.0, 5)
            m_out["ext_ml2_mean_f1"] = round((su["ext_semeval2024_ml"]["f1_050"] + su["ext_portuguese_ood"]["f1_050"]) / 2.0, 5)
            m_out["ml3_mean_auc"] = round((su["ext_semeval2024_ml"]["roc_auc"] + su["ext_portuguese_ood"]["roc_auc"] + su["diag_phi4_ml_10lang"]["roc_auc"]) / 3.0, 5)
            m_out["ml3_mean_f1"] = round((su["ext_semeval2024_ml"]["f1_050"] + su["ext_portuguese_ood"]["f1_050"] + su["diag_phi4_ml_10lang"]["f1_050"]) / 3.0, 5)
            en_ood6_keys = [k for k in ("ood_raid_unseen_models", "ood_raid_unseen_domains", "ood_raid_unseen_attacks", "ood_raid_long_docs", "ood_dmitva", "ood_humanizer_2026") if k in su]
            if en_ood6_keys:
                m_out["en_ood6_mean_auc"] = round(sum(su[k]["roc_auc"] for k in en_ood6_keys) / len(en_ood6_keys), 5)
                m_out["en_ood6_mean_tpr5"] = round(sum(su[k]["tpr_at_5fpr"] for k in en_ood6_keys) / len(en_ood6_keys), 5)
            m_out["elapsed_sec"] = round(time.time() - t0, 1)
            results["models"][name] = m_out
            det.close()
        except Exception as e:
            print(f"[eval_ml] ERROR on {name}: {e}", flush=True)
            results["models"][name] = {"path_or_id": path_or_id, "error": str(e)}

    Path(args.out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[eval_ml] Saved {args.out_json}!", flush=True)


if __name__ == "__main__":
    main()
