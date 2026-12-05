"""Unified 7-Model Evaluation Suite for Tamarillo/factcheck-gate-guard (Family #8).

Benchmarks head-to-head on the SAME GPU across 100% dataset-disjoint real-world OOD suites:
  - ood_real_mixed (SimpleQA + FRAMES vs HumanEvalPack + GSM8K test — zero train/val overlap!)
  - ood_coding_math_false_trigger (HumanEvalPack + MBPP test + GSM8K test — cost-waste FPR!)
  - ood_hard_factual_recall (SimpleQA + FRAMES — missed-verification recall!)
  - ood_multilingual_routing (TyDiQA non-EN factual vs MGSM/Aya non-EN math/creative!)
  - ood_hybrid_boundary_audit (Anti-topic-shortcut diagnostic: API-version coding vs entity-rich creative!)
  - ood_long_multiturn_truncation (1,500-2,048 tok multi-turn agent payload test!)
  - id_vllmsr_official_test (vllm-sr/fact-check-classification-dataset official test — explicitly tagged ID!)
  - id_vllmsr_test_stripped (with Reddit [ WP ] prefix shortcuts removed!)

Handles native loading for:
  - Tamarillo models (zero trust_remote_code)
  - vllm-sr/mmbert32k-factcheck-classifier-merged (trust_remote_code=True)
  - vllm-sr/halugate-sentinel (PEFT LoRA adapter on answerdotai/ModernBERT-base)
  - Zero-shot NLI baselines (MoritzLaurer/deberta-v3-base-zeroshot-v2.0, Tamarillo/zeroshot-policy-guard-small)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _tpr_at_fpr(y: np.ndarray, p: np.ndarray, target: float) -> tuple[float, float]:
    fpr, tpr, thr = roc_curve(y, p)
    idxs = np.where(fpr <= target)[0]
    if len(idxs) == 0:
        return 0.0, 1.0
    bi = int(idxs[-1])
    return float(tpr[bi]), float(thr[bi])


def _score_binary(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    yi = y.astype(int)
    pred = (p >= 0.5).astype(int)
    pos_m, neg_m = (yi == 1), (yi == 0)
    auc = float(roc_auc_score(yi, p)) if (pos_m.any() and neg_m.any()) else None
    mf1 = float(f1_score(yi, pred, average="macro", zero_division=0)) if (pos_m.any() and neg_m.any()) else None
    acc = float((pred == yi).mean())
    recall = float((pred[pos_m] == 1).mean()) if pos_m.any() else None
    fpr50 = float((pred[neg_m] == 1).mean()) if neg_m.any() else None
    t5, thr5 = _tpr_at_fpr(yi, p, 0.05) if (pos_m.any() and neg_m.any()) else (None, None)
    brier = float(np.mean((p - yi) ** 2))
    bins = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (p >= b0) & (p < b1 if b1 < 1.0 else p <= b1)
        if np.any(m):
            ece += (m.sum() / len(yi)) * abs(float(p[m].mean()) - float(yi[m].mean()))
    return {
        "n": int(len(yi)),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "macro_f1": round(mf1, 4) if mf1 is not None else None,
        "accuracy": round(acc, 4),
        "recall_at_050": round(recall, 4) if recall is not None else None,
        "fpr_at_050": round(fpr50, 4) if fpr50 is not None else None,
        "tpr_at_5fpr": round(t5, 4) if t5 is not None else None,
        "thr_5fpr": round(thr5, 4) if thr5 is not None else None,
        "ece": round(ece, 4),
        "brier": round(brier, 4),
    }


NLI_HYPOTHESIS = "This user request requires checking external real-world facts or knowledge to answer accurately."


class GateAdapter:
    """Returns P(FACT_CHECK_NEEDED) in [0, 1]."""

    def __init__(self, name: str, path_or_id: str) -> None:
        self.name = name
        self.path_or_id = path_or_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        low = path_or_id.lower()
        self.is_zeroshot = ("zeroshot" in low) or ("nli" in low)
        trc = "mmbert32k" in low

        self.mode = "zeroshot_nli" if self.is_zeroshot else "seq_cls"
        self.cfg = AutoConfig.from_pretrained(path_or_id, trust_remote_code=trc)
        if hasattr(self.cfg, "reference_compile"):
            self.cfg.reference_compile = False
        self.tok = AutoTokenizer.from_pretrained(path_or_id, use_fast=True, trust_remote_code=trc)
        mtype = str(getattr(self.cfg, "model_type", "")).lower()
        self.is_deberta = "deberta" in mtype
        try:
            if not self.is_deberta:
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    path_or_id, config=self.cfg, trust_remote_code=trc, attn_implementation="eager"
                )
            else:
                self.model = AutoModelForSequenceClassification.from_pretrained(path_or_id, config=self.cfg, trust_remote_code=trc)
        except Exception:
            self.model = AutoModelForSequenceClassification.from_pretrained(path_or_id, config=self.cfg, trust_remote_code=trc)
        mpe = int(getattr(self.cfg, "max_position_embeddings", 512) or 512)
        self.native_max_len = 512 if mpe in (512, 514) else min(8192, mpe)
        id2l = {int(k): str(v).lower() for k, v in (self.cfg.id2label or {}).items()}
        if self.is_zeroshot:
            self.pos_idx = 0
            for k, v in id2l.items():
                if "entail" in v and "not" not in v:
                    self.pos_idx = k
                    break
        else:
            self.pos_idx = 1
            for k, v in id2l.items():
                if "fact_check_needed" in v and "no_" not in v:
                    self.pos_idx = k
                    break
        print(f"[eval] {name}: mode={self.mode}, trc={trc}, id2label={id2l}, pos_idx={self.pos_idx}, max_len={self.native_max_len}", flush=True)

        self.model.to(self.device).eval()
        self.param_count = sum(p.numel() for p in self.model.parameters())

    def predict(self, texts: list[str], batch_size: int = 32, max_length: int = 2048) -> np.ndarray:
        n = len(texts)
        out = np.zeros(n, dtype=np.float32)
        ml = min(max_length, self.native_max_len)
        use_amp = self.device == "cuda" and not self.is_deberta
        dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

        for i in range(0, n, batch_size):
            ch = texts[i : i + batch_size]
            if self.is_zeroshot:
                enc = self.tok(ch, [NLI_HYPOTHESIS] * len(ch), padding=True, truncation=True, max_length=ml, return_token_type_ids=False, return_tensors="pt")
            else:
                enc = self.tok(ch, padding=True, truncation=True, max_length=ml, return_token_type_ids=False, return_tensors="pt")
            tin = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=dtype) if use_amp else torch.no_grad():
                    logits = self.model(**tin).logits.float()
                    probs = torch.softmax(logits, dim=-1)[:, self.pos_idx].cpu().numpy()
            out[i : i + len(ch)] = probs
        return out

    def bench_gpu_latency(self, seq_len: int, n_runs: int = 20) -> dict[str, Any] | None:
        if self.device != "cuda":
            return None
        eff = min(seq_len, self.native_max_len)
        txt = "When was the Treaty of Westphalia signed and what territories changed hands in 1648? " * 80
        if self.is_zeroshot:
            enc = self.tok([txt], [NLI_HYPOTHESIS], padding="max_length", truncation=True, max_length=eff, return_token_type_ids=False, return_tensors="pt")
        else:
            enc = self.tok([txt], padding="max_length", truncation=True, max_length=eff, return_token_type_ids=False, return_tensors="pt")
        tin = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        use_amp = not self.is_deberta
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.no_grad():
            for _ in range(6):
                with torch.amp.autocast("cuda", dtype=dtype) if use_amp else torch.no_grad():
                    _ = self.model(**tin)
            torch.cuda.synchronize()
            ts = []
            for _ in range(n_runs):
                t0 = time.perf_counter()
                with torch.amp.autocast("cuda", dtype=dtype) if use_amp else torch.no_grad():
                    _ = self.model(**tin)
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000.0)
        ts.sort()
        return {
            "requested_seq_len": seq_len,
            "effective_seq_len": eff,
            "p50_ms": round(statistics.median(ts), 2),
            "p95_ms": round(ts[int(0.95 * (len(ts) - 1))], 2),
            "gpu_name": torch.cuda.get_device_name(0),
        }

    def close(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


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
    suite_names = (
        "ood_real_mixed",
        "ood_coding_math_false_trigger",
        "ood_hard_factual_recall",
        "ood_multilingual_routing",
        "ood_hybrid_boundary_audit",
        "ood_long_multiturn_truncation",
        "id_vllmsr_official_test",
        "id_vllmsr_test_stripped",
    )
    suites = {s: load_jsonl(data_dir / f"test_{s}.jsonl") for s in suite_names}

    results: dict[str, Any] = {"models": {}}
    for spec in args.models:
        name, path_or_id = spec.split("=", 1)
        print(f"\n[eval] === Evaluating {name} ({path_or_id}) ===", flush=True)
        t0 = time.time()
        try:
            ad = GateAdapter(name, path_or_id)
            cal_path = Path(path_or_id) / "calibration.json"
            cal_info = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else None
            entry: dict[str, Any] = {
                "params_m": round(ad.param_count / 1e6, 2),
                "native_max_length": ad.native_max_len,
                "mode": ad.mode,
                "calibration": cal_info,
                "suites": {},
            }
            for sname in suite_names:
                rows = suites.get(sname) or []
                if not rows:
                    continue
                bs = 8 if "long_multiturn" in sname else 32
                p = ad.predict([r["text"] for r in rows], batch_size=bs, max_length=2048)
                y = np.array([r["label"] for r in rows], dtype=np.int32)
                entry["suites"][sname] = _score_binary(y, p)

            entry["gpu_latency_64"] = ad.bench_gpu_latency(64, n_runs=20)
            entry["gpu_latency_512"] = ad.bench_gpu_latency(512, n_runs=20)
            entry["gpu_latency_2048"] = ad.bench_gpu_latency(2048, n_runs=20)
            entry["source"] = path_or_id
            entry["eval_sec"] = round(time.time() - t0, 1)
            results["models"][name] = entry
            ad.close()
        except Exception as e:
            print(f"[eval][ERROR] {name}: {e}", flush=True)
            results["models"][name] = {"error": repr(e), "source": path_or_id}

    Path(args.out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[eval] Saved report -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
