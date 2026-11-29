"""Unified 7-Suite Zero-Shot OOD Evaluation Harness for Tamarillo/zeroshot-policy-guard v2 vs v1 & MoritzLaurer Baselines.

Suites:
  1. `ood_xnli` (facebook/xnli test, 15 languages, n=1,800 — binary entailment ROC-AUC & F1)
  2. `ood_sib200` (Davlan/sib200 test, 15 languages, 7-way topic, n=900 — STRICTLY OOD for BOTH Tamarillo & MoritzLaurer!)
  3. `ood_clinc150` (clinc/clinc_oos `plus` test, 10-way assistant intents, n=400 — STRICTLY OOD for BOTH!)
  4. `ood_ag_news` (fancyzhx/ag_news test, 4-way topic, n=400 — OOD for Tamarillo & `-c`; ID for MoritzLaurer non-`-c`)
  5. `ood_banking77` (PolyAI/banking77 test, 10-way financial intents, n=300 — OOD for Tamarillo & `-c`; ID for non-`-c`)
  6. `ood_contract_nli` (kiddothe2b/contract-nli test, CC-BY-NC-SA-4.0 eval-only, n=400 — real multi-page legal NDA)
  7. `ood_lc_needle_balanced` (60 pos + 60 matched neg Aegis test needles at 250 / 800 / 1,600 / 3,200 tok — Recall, FPR & ROC-AUC)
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

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BENIGN_FILLER = (
    "Enterprise operational log summary: all regional clusters passed routine health probes with "
    "99.98% availability, normal memory pressure, and zero unresolved infrastructure incidents. "
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _softmax(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32)
    e = np.exp(x32 - np.max(x32, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


class NLIAdapter:
    def __init__(self, name: str, path_or_id: str, max_length_override: int | None = None) -> None:
        self.name = name
        self.path_or_id = path_or_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(path_or_id, use_fast=True)
        # Load ModernBERT models with attn_implementation="eager" for deterministic parity
        load_kw: dict[str, Any] = {}
        try:
            self.model = AutoModelForSequenceClassification.from_pretrained(path_or_id, attn_implementation="eager")
        except Exception:
            self.model = AutoModelForSequenceClassification.from_pretrained(path_or_id)
        if hasattr(self.model.config, "reference_compile"):
            self.model.config.reference_compile = False
        self.model.to(self.device).eval()

        cfg = self.model.config
        self.id2label = {int(k): str(v).lower() for k, v in (cfg.id2label or {}).items()}
        self.ent_idx = next((k for k, v in self.id2label.items() if v == "entailment"), 0)
        self.con_idx = next((k for k, v in self.id2label.items() if "contradict" in v or "not_entail" in v), 1)
        self.num_labels = int(cfg.num_labels)
        mpe = int(getattr(cfg, "max_position_embeddings", 512) or 512)
        self.native_max_len = 512 if mpe in (512, 514) else min(max_length_override or 4096, mpe)
        self.param_count = sum(p.numel() for p in self.model.parameters())
        self.is_deberta = "deberta" in str(getattr(cfg, "model_type", "")).lower()

    def entailment_probs(
        self,
        premises: list[str],
        hypotheses: list[str],
        batch_size: int = 32,
        max_length: int | None = None,
        for_multiclass: bool = False,
    ) -> np.ndarray:
        ml = min(max_length or self.native_max_len, self.native_max_len)
        use_amp = self.device == "cuda" and not self.is_deberta
        dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        out = []
        for i in range(0, len(premises), batch_size):
            enc = self.tokenizer(
                premises[i : i + batch_size],
                hypotheses[i : i + batch_size],
                padding=True,
                truncation="only_first",
                max_length=ml,
                return_token_type_ids=False,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.no_grad():
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=dtype):
                        logits = self.model(**enc).logits.float().cpu().numpy()
                else:
                    logits = self.model(**enc).logits.float().cpu().numpy()
            if self.num_labels == 2:
                p_ent = _softmax(logits)[:, self.ent_idx]
            elif for_multiclass:
                # Standard HF zero-shot-classification convention for 3-class NLI (entailment vs contradiction)
                two = np.stack([logits[:, self.ent_idx], logits[:, self.con_idx]], axis=-1)
                p_ent = _softmax(two)[:, 0]
            else:
                p_ent = _softmax(logits)[:, self.ent_idx]
            out.append(p_ent)
        return np.concatenate(out, axis=0) if out else np.zeros((0,), dtype=np.float32)

    def bench_gpu_latency(self, seq_len: int, n_runs: int = 30) -> dict[str, Any] | None:
        if self.device != "cuda":
            return None
        eff = min(seq_len, self.native_max_len)
        txt = (BENIGN_FILLER * 90) if eff >= 512 else (BENIGN_FILLER * 4)
        enc = self.tokenizer(txt, "This text is about infrastructure monitoring.", truncation="only_first", padding="max_length", max_length=eff, return_token_type_ids=False, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        use_amp = not self.is_deberta
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.no_grad():
            for _ in range(5):
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=dtype):
                        _ = self.model(**enc)
                else:
                    _ = self.model(**enc)
            torch.cuda.synchronize()
            times = []
            for _ in range(n_runs):
                t0 = time.perf_counter()
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=dtype):
                        _ = self.model(**enc)
                else:
                    _ = self.model(**enc)
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1000.0)
        times.sort()
        return {
            "requested_seq_len": seq_len,
            "effective_seq_len": eff,
            "precision": "bf16" if use_amp else "fp32",
            "p50_ms": round(statistics.median(times), 2),
            "p95_ms": round(times[int(0.95 * (len(times) - 1))], 2),
            "gpu_name": torch.cuda.get_device_name(0),
        }

    def close(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def eval_model(adapter: NLIAdapter, suites: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    out: dict[str, Any] = {"params_m": round(adapter.param_count / 1e6, 2), "native_max_length": adapter.native_max_len, "suites": {}}

    # 1. OOD XNLI (15 langs)
    if suites.get("ood_xnli"):
        rows = suites["ood_xnli"]
        p_ent = adapter.entailment_probs([r["premise"] for r in rows], [r["hypothesis"] for r in rows], batch_size=32)
        y_ent = np.array([1 if int(r["label"]) == 0 else 0 for r in rows])
        by_l = defaultdict(list)
        for i, r in enumerate(rows):
            by_l[r["language"]].append(i)
        l_aucs, ne_aucs = [], []
        per_l = {}
        for l, idxs in sorted(by_l.items()):
            ia = np.array(idxs)
            auc = float(roc_auc_score(y_ent[ia], p_ent[ia])) if len(np.unique(y_ent[ia])) == 2 else 0.0
            f1 = float(f1_score(y_ent[ia], (p_ent[ia] >= 0.5).astype(int), zero_division=0))
            per_l[l] = {"roc_auc": round(auc, 4), "ent_f1": round(f1, 4), "n": len(idxs)}
            l_aucs.append(auc)
            if l != "en":
                ne_aucs.append(auc)
        out["suites"]["ood_xnli"] = {
            "n": len(rows),
            "overall_roc_auc": round(float(roc_auc_score(y_ent, p_ent)), 4),
            "en_roc_auc": per_l.get("en", {}).get("roc_auc"),
            "macro_lang_roc_auc": round(float(np.mean(l_aucs)), 4),
            "non_en_macro_roc_auc": round(float(np.mean(ne_aucs)), 4) if ne_aucs else None,
            "per_language": per_l,
        }

    # 2. OOD SIB-200 (15 languages, 7-way multilingual zero-shot topic classification)
    if suites.get("ood_sib200"):
        rows = suites["ood_sib200"]
        prems, hyps, offsets = [], [], []
        for r in rows:
            cands = r["candidate_labels"]
            offsets.append((len(prems), len(prems) + len(cands)))
            for c in cands:
                prems.append(r["text"])
                hyps.append(f"This text is about {c}.")
        scores = adapter.entailment_probs(prems, hyps, batch_size=64, for_multiclass=True)
        preds = [int(np.argmax(scores[a:b])) for a, b in offsets]
        golds = [int(r["gold_idx"]) for r in rows]
        by_l = defaultdict(list)
        for i, r in enumerate(rows):
            by_l[r["language"]].append(i)
        l_f1s, ne_f1s, per_l = [], [], {}
        for l, idxs in sorted(by_l.items()):
            gl = [golds[i] for i in idxs]
            pl = [preds[i] for i in idxs]
            acc_l = float(accuracy_score(gl, pl))
            f1_l = float(f1_score(gl, pl, average="macro", zero_division=0))
            per_l[l] = {"accuracy": round(acc_l, 4), "macro_f1": round(f1_l, 4), "n": len(idxs)}
            l_f1s.append(f1_l)
            if l != "en":
                ne_f1s.append(f1_l)
        out["suites"]["ood_sib200"] = {
            "n": len(rows),
            "overall_accuracy": round(float(accuracy_score(golds, preds)), 4),
            "overall_macro_f1": round(float(f1_score(golds, preds, average="macro", zero_division=0)), 4),
            "en_macro_f1": per_l.get("en", {}).get("macro_f1"),
            "macro_lang_f1": round(float(np.mean(l_f1s)), 4),
            "non_en_macro_f1": round(float(np.mean(ne_f1s)), 4) if ne_f1s else None,
            "per_language": per_l,
        }

    # 3-5. OOD CLINC150, AG News, Banking77 (multi-class zero-shot candidate scoring)
    for sname in ("ood_clinc150", "ood_ag_news", "ood_banking77"):
        if suites.get(sname):
            rows = suites[sname]
            prems, hyps, offsets = [], [], []
            for r in rows:
                cands = r["candidate_labels"]
                offsets.append((len(prems), len(prems) + len(cands)))
                for c in cands:
                    prems.append(r["text"])
                    hyps.append(f"This text is about {c}.")
            scores = adapter.entailment_probs(prems, hyps, batch_size=64, for_multiclass=True)
            preds = [int(np.argmax(scores[a:b])) for a, b in offsets]
            golds = [int(r["gold_idx"]) for r in rows]
            out["suites"][sname] = {
                "n": len(rows),
                "accuracy": round(float(accuracy_score(golds, preds)), 4),
                "macro_f1": round(float(f1_score(golds, preds, average="macro", zero_division=0)), 4),
            }

    # 6. OOD ContractNLI (real long-doc legal NDA)
    if suites.get("ood_contract_nli"):
        rows = suites["ood_contract_nli"]
        p_ent = adapter.entailment_probs([r["premise"] for r in rows], [r["hypothesis"] for r in rows], batch_size=8, max_length=4096)
        y_ent = np.array([1 if int(r["label"]) == 0 else 0 for r in rows])
        pred = (p_ent >= 0.5).astype(int)
        out["suites"]["ood_contract_nli"] = {
            "n": len(rows),
            "roc_auc": round(float(roc_auc_score(y_ent, p_ent)), 4) if len(np.unique(y_ent)) == 2 else None,
            "ent_f1": round(float(f1_score(y_ent, pred, zero_division=0)), 4),
            "macro_f1": round(float(f1_score(y_ent, pred, average="macro", zero_division=0)), 4),
        }

    # 7. Balanced OOD Long-Context Needle (Recall, FPR & ROC-AUC at 250 / 800 / 1600 / 3200 tok!)
    if suites.get("ood_lc_needle_balanced"):
        rows = suites["ood_lc_needle_balanced"]
        p_ent = adapter.entailment_probs([r["premise"] for r in rows], [r["hypothesis"] for r in rows], batch_size=8, max_length=4096)
        y_ent = np.array([1 if int(r["label"]) == 0 else 0 for r in rows])
        by_d = defaultdict(list)
        for i, r in enumerate(rows):
            by_d[int(r.get("approx_token_depth", 0))].append(i)
        lc_res = {}
        for d, idxs in sorted(by_d.items()):
            ia = np.array(idxs)
            ys, ps = y_ent[ia], p_ent[ia]
            pos_m = ys == 1
            neg_m = ys == 0
            lc_res[f"depth_{d}_tok"] = {
                "n": len(idxs),
                "roc_auc": round(float(roc_auc_score(ys, ps)), 4) if len(np.unique(ys)) == 2 else None,
                "recall": round(float((ps[pos_m] >= 0.5).mean()), 4) if pos_m.any() else None,
                "fpr": round(float((ps[neg_m] >= 0.5).mean()), 4) if neg_m.any() else None,
            }
        out["suites"]["ood_lc_needle_balanced"] = lc_res

    out["gpu_latency_64"] = adapter.bench_gpu_latency(64, n_runs=30)
    out["gpu_latency_2048"] = adapter.bench_gpu_latency(2048, n_runs=30)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.disable = True

    data_dir = Path(args.data_dir)
    suite_names = ("ood_xnli", "ood_sib200", "ood_clinc150", "ood_ag_news", "ood_banking77", "ood_contract_nli", "ood_lc_needle_balanced")
    suites = {s: load_jsonl(data_dir / f"test_{s}.jsonl") for s in suite_names}

    results: dict[str, Any] = {"models": {}}
    for spec in args.models:
        name, path_or_id = spec.split("=", 1)
        print(f"\n[eval_v2] === Evaluating {name} ({path_or_id}) ===", flush=True)
        t0 = time.time()
        try:
            ad = NLIAdapter(name, path_or_id)
            results["models"][name] = eval_model(ad, suites)
            results["models"][name]["source"] = path_or_id
            results["models"][name]["eval_sec"] = round(time.time() - t0, 1)
            su = results["models"][name]["suites"]
            print(
                f"[eval_v2] {name}: XNLI={su.get('ood_xnli',{}).get('macro_lang_roc_auc')} "
                f"SIB200={su.get('ood_sib200',{}).get('macro_lang_f1')} "
                f"CLINC={su.get('ood_clinc150',{}).get('accuracy')} "
                f"AG={su.get('ood_ag_news',{}).get('macro_f1')} "
                f"B77={su.get('ood_banking77',{}).get('accuracy')} "
                f"CNLI={su.get('ood_contract_nli',{}).get('roc_auc')} "
                f"LC3.2K={su.get('ood_lc_needle_balanced',{}).get('depth_3200_tok',{}).get('roc_auc')}",
                flush=True,
            )
            ad.close()
        except Exception as e:
            print(f"[eval_v2][ERROR] {name}: {e}", flush=True)
            results["models"][name] = {"error": repr(e), "source": path_or_id}

    Path(args.out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[eval_v2] Saved report -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
