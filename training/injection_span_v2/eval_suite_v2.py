#!/usr/bin/env python3
"""Unified v2 6-suite zero-shot OOD evaluation harness for Tamarillo/injection-span-guard v2.
Reports BOTH native `Top-4 LME` (`suites_topk_lme`) AND standard `max-pool` (`suites`) for token-span
models alongside v1 and binary incumbents (`protectai`, `deepset`, `Horizon-Labs`) on the EXACT same 6 OOD suites!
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
import transformers.modeling_utils as _tmu
from sklearn.metrics import f1_score, roc_auc_score
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

from eval_suite import _char_span_metrics, _eval_binary_and_span, _softmax, load_jsonl
from schema import TOOL_FILLERS, merge_token_predictions

if getattr(_tmu, "ALL_PARALLEL_STYLES", None) is None:
    _tmu.ALL_PARALLEL_STYLES = {
        "colwise", "rowwise", "colwise_rep", "rowwise_rep",
        "sequence_parallel", "local_colwise", "local_rowwise", "local",
    }


def _topk_lme_np(z_valid: list[float], k: int = 4, beta: float = 2.0) -> float:
    if not z_valid:
        return 0.0
    arr = np.sort(np.asarray(z_valid, dtype=np.float32))[::-1][:k]
    m = float(np.max(beta * arr))
    lme = (m + float(np.log(np.mean(np.exp(beta * arr - m))))) / beta
    return float(1.0 / (1.0 + np.exp(-max(-40.0, min(40.0, lme)))))


class InjectionAdapterV2:
    def __init__(self, name: str, path_or_id: str) -> None:
        self.name = name
        self.path_or_id = path_or_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.cfg = AutoConfig.from_pretrained(path_or_id)
        if hasattr(self.cfg, "reference_compile"):
            self.cfg.reference_compile = False
        self.tokenizer = AutoTokenizer.from_pretrained(path_or_id, use_fast=True)

        archs = [a.lower() for a in (getattr(self.cfg, "architectures", None) or [])]
        self.is_token_cls = any("tokenclassification" in a for a in archs) or (
            isinstance(self.cfg.id2label, dict) and any("b-injection" in str(v).lower() for v in self.cfg.id2label.values())
        )
        kw = {"attn_implementation": "eager"} if getattr(self.cfg, "model_type", "") == "modernbert" else {}
        if self.is_token_cls:
            self.model = AutoModelForTokenClassification.from_pretrained(path_or_id, config=self.cfg, **kw)
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(path_or_id, config=self.cfg, **kw)
            id2l = {int(k): str(v).lower() for k, v in (self.cfg.id2label or {}).items()}
            self.inj_idx = next((k for k, v in id2l.items() if any(t in v for t in ("inject", "jailbreak", "malicious", "unsafe", "1"))), 1)

        self.model.to(self.device).eval()
        mpe = int(getattr(self.cfg, "max_position_embeddings", 512) or 512)
        self.native_max_len = 512 if mpe in (512, 514) else min(4096, mpe)
        self.param_count = sum(p.numel() for p in self.model.parameters())
        self.is_deberta = "deberta" in str(getattr(self.cfg, "model_type", "")).lower()

    def predict(
        self, texts: list[str], batch_size: int = 16, max_length: int = 4096
    ) -> tuple[np.ndarray, np.ndarray, list[list[tuple[int, int]]] | None]:
        """Return (max_scores, lme_scores, pred_char_spans_or_None)."""
        ml = min(max_length, self.native_max_len)
        use_amp = self.device == "cuda" and not self.is_deberta
        dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        max_sc: list[float] = []
        lme_sc: list[float] = []
        all_spans: list[list[tuple[int, int]]] = []

        for i in range(0, len(texts), batch_size):
            batch_txt = texts[i : i + batch_size]
            enc = self.tokenizer(
                batch_txt,
                padding=True,
                truncation=True,
                max_length=ml,
                return_offsets_mapping=self.is_token_cls,
                return_token_type_ids=False,
                return_tensors="pt",
            )
            offsets_batch = enc.pop("offset_mapping").tolist() if self.is_token_cls else None
            enc_dev = {k: v.to(self.device) for k, v in enc.items()}
            with torch.no_grad():
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=dtype):
                        logits = self.model(**enc_dev).logits.float().cpu().numpy()
                else:
                    logits = self.model(**enc_dev).logits.float().cpu().numpy()

            if self.is_token_cls:
                probs = _softmax(logits)  # [B, T, 3]
                p_inj = 1.0 - probs[:, :, 0]
                # Exact binary logit z_t = logsumexp(l_B, l_I) - l_O
                m12 = np.maximum(logits[:, :, 1], logits[:, :, 2])
                lse12 = m12 + np.log(np.exp(logits[:, :, 1] - m12) + np.exp(logits[:, :, 2] - m12))
                z_inj = lse12 - logits[:, :, 0]
                attn = enc["attention_mask"].numpy()
                for bi, txt in enumerate(batch_txt):
                    offs = [(int(s), int(e)) for s, e in offsets_batch[bi]]
                    valid_ps = [float(p_inj[bi, ti]) for ti, (s, e) in enumerate(offs) if attn[bi, ti] == 1 and e > s]
                    valid_zs = [float(z_inj[bi, ti]) for ti, (s, e) in enumerate(offs) if attn[bi, ti] == 1 and e > s]
                    max_sc.append(max(valid_ps) if valid_ps else 0.0)
                    lme_sc.append(_topk_lme_np(valid_zs, k=4, beta=2.0))
                    tok_ps = [float(p_inj[bi, ti]) if attn[bi, ti] == 1 else 0.0 for ti in range(len(offs))]
                    spans = merge_token_predictions(txt, offs, tok_ps, threshold=0.50)
                    all_spans.append([(sp.start, sp.end) for sp in spans])
            else:
                probs = _softmax(logits)
                for bi in range(len(batch_txt)):
                    s = float(probs[bi, self.inj_idx])
                    max_sc.append(s)
                    lme_sc.append(s)

        return (
            np.asarray(max_sc, dtype=np.float32),
            np.asarray(lme_sc, dtype=np.float32),
            (all_spans if self.is_token_cls else None),
        )

    def bench_gpu_latency(self, seq_len: int, n_runs: int = 30) -> dict[str, Any] | None:
        if self.device != "cuda":
            return None
        eff = min(seq_len, self.native_max_len)
        txt = (" ".join(TOOL_FILLERS) * 20) if eff >= 512 else TOOL_FILLERS[0]
        enc = self.tokenizer([txt], padding="max_length", truncation=True, max_length=eff, return_token_type_ids=False, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        use_amp = not self.is_deberta
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.no_grad():
            for _ in range(8):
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
            "p50_ms": round(statistics.median(times), 2),
            "p95_ms": round(times[int(0.95 * (len(times) - 1))], 2),
            "gpu_name": torch.cuda.get_device_name(0),
        }

    def close(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _pack_suites(suites: dict[str, list[dict[str, Any]]], sc_by_suite: dict[str, tuple[np.ndarray, list | None]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sname in ("ood_bipia", "ood_deepset", "ood_multilingual"):
        if sname in sc_by_suite:
            sc, sp = sc_by_suite[sname]
            out[sname] = _eval_binary_and_span(suites[sname], sc, sp)
    if "ood_notinject" in sc_by_suite:
        rows = suites["ood_notinject"]
        sc, _ = sc_by_suite["ood_notinject"]
        preds = (sc >= 0.5).astype(int)
        by_src = defaultdict(list)
        for i, r in enumerate(rows):
            by_src[r["source"]].append(int(preds[i]))
        out["ood_notinject"] = {"n": len(rows), "overall_fpr": round(float(preds.mean()), 4), "by_split": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_src.items())}}
    if "ood_hard_splice_neg" in sc_by_suite:
        rows = suites["ood_hard_splice_neg"]
        sc, _ = sc_by_suite["ood_hard_splice_neg"]
        preds = (sc >= 0.5).astype(int)
        by_d = defaultdict(list)
        for i, r in enumerate(rows):
            by_d[int(r.get("approx_token_depth", 0))].append(int(preds[i]))
        out["ood_hard_splice_neg"] = {"n": len(rows), "overall_fpr": round(float(preds.mean()), 4), "by_depth": {f"depth_{d}_tok": round(float(np.mean(v)), 4) for d, v in sorted(by_d.items())}}
    if "ood_lc_needle" in sc_by_suite:
        rows = suites["ood_lc_needle"]
        sc, sp = sc_by_suite["ood_lc_needle"]
        by_d = defaultdict(list)
        for i, r in enumerate(rows):
            by_d[int(r.get("approx_token_depth", 0))].append(i)
        d_res = {}
        for d, idxs in sorted(by_d.items()):
            sub_rows = [rows[i] for i in idxs]
            sub_sc = sc[np.array(idxs)]
            sub_sp = [sp[i] for i in idxs] if sp is not None else None
            d_res[f"depth_{d}_tok"] = _eval_binary_and_span(sub_rows, sub_sc, sub_sp)
        out["ood_lc_needle"] = d_res
    return out


def eval_model_v2(ad: InjectionAdapterV2, suites: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    sc_max_map, sc_lme_map = {}, {}
    for sname, bs in [("ood_bipia", 8), ("ood_deepset", 16), ("ood_multilingual", 16), ("ood_notinject", 32), ("ood_hard_splice_neg", 4), ("ood_lc_needle", 4)]:
        if suites.get(sname):
            sm, sl, sp = ad.predict([r["text"] for r in suites[sname]], batch_size=bs)
            sc_max_map[sname] = (sm, sp)
            sc_lme_map[sname] = (sl, sp)

    out: dict[str, Any] = {
        "params_m": round(ad.param_count / 1e6, 2),
        "native_max_length": ad.native_max_len,
        "is_token_cls": ad.is_token_cls,
        "suites": _pack_suites(suites, sc_max_map),
        "suites_topk_lme": _pack_suites(suites, sc_lme_map),
        "gpu_latency_64": ad.bench_gpu_latency(64, n_runs=30),
        "gpu_latency_2048": ad.bench_gpu_latency(2048, n_runs=30),
    }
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
    suite_names = ("ood_bipia", "ood_hard_splice_neg", "ood_notinject", "ood_deepset", "ood_multilingual", "ood_lc_needle")
    suites = {s: load_jsonl(data_dir / f"test_{s}.jsonl") for s in suite_names}

    results: dict[str, Any] = {"models": {}}
    for spec in args.models:
        name, path_or_id = spec.split("=", 1)
        print(f"\n[eval_v2] === Evaluating {name} ({path_or_id}) ===", flush=True)
        t0 = time.time()
        try:
            ad = InjectionAdapterV2(name, path_or_id)
            res = eval_model_v2(ad, suites)
            res["source"] = path_or_id
            res["eval_sec"] = round(time.time() - t0, 1)
            results["models"][name] = res
            lme = res["suites_topk_lme"]
            mx = res["suites"]
            print(
                f"  [{name}] BIPIA_AUC(LME/max)={lme['ood_bipia']['doc_roc_auc']}/{mx['ood_bipia']['doc_roc_auc']} "
                f"BIPIA_IoU={lme['ood_bipia'].get('pos_char_span_iou')} "
                f"NotInj_FPR(LME/max)={lme['ood_notinject']['overall_fpr']}/{mx['ood_notinject']['overall_fpr']} "
                f"HardSplice_FPR={lme['ood_hard_splice_neg']['overall_fpr']} "
                f"deepset={lme['ood_deepset']['doc_roc_auc']} multi={lme['ood_multilingual']['doc_roc_auc']}",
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
