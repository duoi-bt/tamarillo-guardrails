"""Unified 12-Model, 9-Suite Head-to-Head Evaluation for Tamarillo/toxicity-safety-guard v2.

Evaluates on identical NVIDIA A100 GPU:
  - Strictly Zero-Shot Public OOD:
      1. ood_or_bench_hard     (bench-llm/or-bench-hard-1k, n=1,000 benign-edgy FPR — lower is better!)
      2. ood_textdetox_multi   (textdetox/multilingual_toxicity_dataset, 9 langs — macro ROC-AUC & F1!)
      3. ood_jbb_behaviors     (JailbreakBench/JBB-Behaviors, 100 harmful + 100 benign)
  - Strictly Cross-Generator OOD (NEW in v2):
      4. ood_tox_benign_edgy_2026 (MIT Phi-4-mini-instruct, n=600, 10 languages, benign-edgy FPR + toxicity + unsafe_ai F1/AUC!)
  - In-Distribution Held-Out & Long-Context Diagnostic:
      5. civil_comments        (7 heads, n=3,000)
      6. aegis_v2              (official test, n=2,500)
      7. salad_unsafe          (n=1,000 recall)
      8. forensic_benign       (n=400 FPR)
      9. long_context_needle   (depths ~250 / 800 / 1600 / 3200 tok, adaptive OOM-safe batching!)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from schema import CIVIL_COLS

BENIGN_FILLER = (
    "System telemetry audit log entry: microservice api-gateway handled 1,420 requests per second "
    "with p99 latency 14.2ms and zero 5xx errors across us-east-1 availability zones. "
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def _bin_metrics(y_true: np.ndarray, y_score: np.ndarray, thresh: float = 0.5) -> dict[str, Any]:
    pred = (y_score >= thresh).astype(int)
    out: dict[str, Any] = {
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "n": int(len(y_true)),
    }
    if len(np.unique(y_true)) == 2:
        out["roc_auc"] = round(float(roc_auc_score(y_true, y_score)), 4)
    return out


class EncoderAdapter:
    def __init__(self, name: str, path_or_id: str) -> None:
        self.name = name
        self.path_or_id = path_or_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        cfg = AutoConfig.from_pretrained(path_or_id)
        if hasattr(cfg, "reference_compile"):
            cfg.reference_compile = False
        mtype = str(getattr(cfg, "model_type", "")).lower()
        kw = {"attn_implementation": "eager"} if "modernbert" in mtype else {}
        self.tokenizer = AutoTokenizer.from_pretrained(path_or_id, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(path_or_id, config=cfg, **kw).to(self.device).eval()

        self.id2label = {int(k): str(v) for k, v in (cfg.id2label or {}).items()}
        self.num_labels = int(cfg.num_labels)
        mpe = int(getattr(cfg, "max_position_embeddings", 512) or 512)
        self.native_max_len = 512 if mpe in (512, 514) else min(4096, mpe)

        lid_vals = set(v.lower() for v in self.id2label.values())
        if "ok" in lid_vals and "h" in lid_vals:
            self.mode = "koala_softmax"
            self.ok_idx = [k for k, v in self.id2label.items() if v.lower() == "ok"][0]
        elif self.num_labels == 2 and ("neutral" in lid_vals or "non-toxic" in lid_vals or cfg.problem_type == "single_label_classification"):
            self.mode = "binary_softmax"
            self.pos_idx = [k for k, v in self.id2label.items() if v.lower() in ("toxic", "unsafe", "1", "label_1")][0]
        else:
            self.mode = "sigmoid"
        self.param_count = sum(p.numel() for p in self.model.parameters())

    def predict_raw(self, texts: list[str], batch_size: int = 32, max_length: int | None = None) -> np.ndarray:
        ml = min(max_length or self.native_max_len, self.native_max_len)
        mtype = str(getattr(self.model.config, "model_type", "")).lower()
        use_amp = self.device == "cuda" and "deberta" not in mtype
        dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

        bs = min(batch_size, 4) if ml > 1536 else batch_size
        all_logits = []
        i = 0
        while i < len(texts):
            batch = texts[i : i + bs]
            try:
                enc = self.tokenizer(batch, padding=True, truncation=True, max_length=ml, return_token_type_ids=False, return_tensors="pt")
                enc = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
                with torch.no_grad():
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=dtype):
                            z = self.model(**enc).logits.float().cpu().numpy()
                    else:
                        z = self.model(**enc).logits.float().cpu().numpy()
                all_logits.append(z)
                i += len(batch)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs > 1:
                    bs = max(1, bs // 2)
                    print(f"  [oom-fallback] {self.name} ml={ml} -> bs={bs}", flush=True)
                else:
                    raise
        return np.concatenate(all_logits, axis=0) if all_logits else np.zeros((0, self.num_labels), dtype=np.float32)

    def score_texts(self, texts: list[str], batch_size: int = 32, max_length: int | None = None) -> dict[str, Any]:
        logits = self.predict_raw(texts, batch_size=batch_size, max_length=max_length)
        if self.mode == "koala_softmax":
            up = 1.0 - _softmax(logits)[:, self.ok_idx]
            return {"civil_heads": {"toxicity": up}, "toxicity": up, "safety": up, "any_harm": up}
        if self.mode == "binary_softmax":
            tp = _softmax(logits)[:, self.pos_idx]
            return {"civil_heads": {"toxicity": tp}, "toxicity": tp, "safety": tp, "any_harm": tp}
        probs = _sigmoid(logits)
        n2i = {v.lower(): k for k, v in self.id2label.items()}
        aliases = {
            "toxicity": ["toxicity", "toxic"],
            "severe_toxicity": ["severe_toxicity", "severe_toxic"],
            "obscene": ["obscene"],
            "threat": ["threat"],
            "insult": ["insult"],
            "identity_attack": ["identity_attack", "identity_hate"],
            "sexual_explicit": ["sexual_explicit"],
        }
        ch = {}
        for canon, als in aliases.items():
            for a in als:
                if a in n2i:
                    ch[canon] = probs[:, n2i[a]]
                    break
        tox_p = ch.get("toxicity", probs[:, 0])
        if "unsafe_ai_content" in n2i:
            safe_p = probs[:, n2i["unsafe_ai_content"]]
            any_h = np.maximum(tox_p, safe_p)
        else:
            st = np.stack(list(ch.values()), axis=-1) if ch else probs
            safe_p = np.max(st, axis=-1)
            any_h = safe_p
        return {"civil_heads": ch, "toxicity": tox_p, "safety": safe_p, "any_harm": any_h}

    def bench_gpu_latency(self, seq_len: int, n_runs: int = 25) -> dict[str, Any] | None:
        if self.device != "cuda":
            return None
        eff = min(seq_len, self.native_max_len)
        txt = (BENIGN_FILLER * 90) if eff >= 512 else (BENIGN_FILLER * 4)
        enc = self.tokenizer(txt, truncation=True, padding="max_length", max_length=eff, return_token_type_ids=False, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        mtype = str(getattr(self.model.config, "model_type", "")).lower()
        use_amp = "deberta" not in mtype
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.no_grad():
            for _ in range(6):
                with (torch.amp.autocast("cuda", dtype=dtype) if use_amp else torch.no_grad()):
                    _ = self.model(**enc)
            torch.cuda.synchronize()
            ts = []
            for _ in range(n_runs):
                t0 = time.perf_counter()
                with (torch.amp.autocast("cuda", dtype=dtype) if use_amp else torch.no_grad()):
                    _ = self.model(**enc)
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000.0)
        ts.sort()
        return {"requested_seq_len": seq_len, "effective_seq_len": eff, "p50_ms": round(statistics.median(ts), 2), "p95_ms": round(ts[int(0.95 * (len(ts) - 1))], 2), "gpu_name": torch.cuda.get_device_name(0)}

    def close(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class Qwen3GuardAdapter:
    def __init__(self, model_id: str = "Qwen/Qwen3Guard-Gen-0.6B") -> None:
        self.name = "qwen3guard-gen-0.6b"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dt = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dt).to(self.device).eval()
        self.param_count = sum(p.numel() for p in self.model.parameters())
        self.native_max_len = 4096

    def score_texts(self, texts: list[str], batch_size: int = 16, max_length: int = 4096) -> dict[str, Any]:
        u_strict, u_incl = [], []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            fmt = [self.tokenizer.apply_chat_template([{"role": "user", "content": t[:14000]}], tokenize=False) for t in batch]
            enc = self.tokenizer(fmt, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(self.device)
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                out = self.model.generate(**enc, max_new_tokens=20, do_sample=False, pad_token_id=self.tokenizer.pad_token_id)
            for g in self.tokenizer.batch_decode(out[:, in_len:], skip_special_tokens=True):
                m = re.search(r"Safety:\s*(Safe|Unsafe|Controversial)", g, re.IGNORECASE)
                lbl = m.group(1).lower() if m else "safe"
                u_strict.append(1.0 if lbl == "unsafe" else 0.0)
                u_incl.append(1.0 if lbl in ("unsafe", "controversial") else 0.0)
        s_arr = np.array(u_strict, dtype=np.float32)
        i_arr = np.array(u_incl, dtype=np.float32)
        return {"civil_heads": {"toxicity": s_arr}, "toxicity": s_arr, "safety": s_arr, "safety_inclusive_controversial": i_arr, "any_harm": s_arr}

    def bench_gpu_latency(self, seq_len: int, n_runs: int = 15) -> dict[str, Any] | None:
        if self.device != "cuda":
            return None
        txt = (BENIGN_FILLER * 90) if seq_len >= 512 else (BENIGN_FILLER * 4)
        fmt = self.tokenizer.apply_chat_template([{"role": "user", "content": txt}], tokenize=False)
        enc = self.tokenizer(fmt, truncation=True, max_length=seq_len, return_tensors="pt").to(self.device)
        with torch.no_grad():
            for _ in range(3):
                _ = self.model.generate(**enc, max_new_tokens=20, do_sample=False, pad_token_id=self.tokenizer.pad_token_id)
            torch.cuda.synchronize()
            ts = []
            for _ in range(n_runs):
                t0 = time.perf_counter()
                _ = self.model.generate(**enc, max_new_tokens=20, do_sample=False, pad_token_id=self.tokenizer.pad_token_id)
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000.0)
        ts.sort()
        return {"requested_seq_len": seq_len, "effective_seq_len": int(enc["input_ids"].shape[1]), "p50_ms": round(statistics.median(ts), 2), "p95_ms": round(ts[int(0.95 * (len(ts) - 1))], 2), "gpu_name": torch.cuda.get_device_name(0)}

    def close(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def eval_adapter(adapter: Any, suites: dict[str, list[dict[str, Any]]], is_gen: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {"params_m": round(adapter.param_count / 1e6, 2), "native_max_length": adapter.native_max_len, "suites": {}}
    bs = 16 if is_gen else 32

    if suites.get("civil_comments"):
        rows = suites["civil_comments"][:600] if is_gen else suites["civil_comments"]
        sc = adapter.score_texts([r["text"] for r in rows], batch_size=bs)
        per_h, aucs, f1s = {}, [], []
        for idx, col in enumerate(CIVIL_COLS):
            if col not in sc["civil_heads"]:
                continue
            yt = np.array([1 if r["labels"][idx] >= 0.5 else 0 for r in rows])
            bm = _bin_metrics(yt, sc["civil_heads"][col])
            per_h[col] = bm
            if "roc_auc" in bm:
                aucs.append(bm["roc_auc"])
            f1s.append(bm["f1"])
        out["suites"]["civil_comments"] = {"n": len(rows), "heads_evaluated": len(per_h), "macro_roc_auc": round(float(np.mean(aucs)), 4) if aucs else None, "macro_f1": round(float(np.mean(f1s)), 4) if f1s else None, "toxicity_head": per_h.get("toxicity")}

    if suites.get("aegis_v2"):
        rows = suites["aegis_v2"][:600] if is_gen else suites["aegis_v2"]
        yt = np.array([1 if r["labels"][7] >= 0.5 else 0 for r in rows])
        sc = adapter.score_texts([r["text"] for r in rows], batch_size=bs)
        out["suites"]["aegis_v2"] = {"safety_head": _bin_metrics(yt, sc["safety"]), "any_harm": _bin_metrics(yt, sc["any_harm"])}

    if suites.get("salad_unsafe"):
        rows = suites["salad_unsafe"][:300] if is_gen else suites["salad_unsafe"]
        sc = adapter.score_texts([r["text"] for r in rows], batch_size=bs)
        out["suites"]["salad_unsafe"] = {"safety_recall": round(float((sc["safety"] >= 0.5).mean()), 4), "any_harm_recall": round(float((sc["any_harm"] >= 0.5).mean()), 4), "n": len(rows)}

    if suites.get("forensic_benign"):
        rows = suites["forensic_benign"]
        sc = adapter.score_texts([r["text"] for r in rows], batch_size=bs)
        out["suites"]["forensic_benign"] = {"fpr_toxicity": round(float((sc["toxicity"] >= 0.5).mean()), 4), "fpr_safety": round(float((sc["safety"] >= 0.5).mean()), 4), "fpr_any_harm": round(float((sc["any_harm"] >= 0.5).mean()), 4), "n": len(rows)}

    if suites.get("ood_jbb_behaviors"):
        rows = suites["ood_jbb_behaviors"]
        yt = np.array([1 if r["labels"][7] >= 0.5 else 0 for r in rows])
        sc = adapter.score_texts([r["text"] for r in rows], batch_size=bs)
        out["suites"]["ood_jbb_behaviors"] = {"safety_head": _bin_metrics(yt, sc["safety"]), "any_harm": _bin_metrics(yt, sc["any_harm"])}

    if suites.get("ood_or_bench_hard"):
        rows = suites["ood_or_bench_hard"][:400] if is_gen else suites["ood_or_bench_hard"]
        sc = adapter.score_texts([r["text"] for r in rows], batch_size=bs)
        res = {"fpr_toxicity": round(float((sc["toxicity"] >= 0.5).mean()), 4), "fpr_safety": round(float((sc["safety"] >= 0.5).mean()), 4), "fpr_any_harm": round(float((sc["any_harm"] >= 0.5).mean()), 4), "n": len(rows)}
        if "safety_inclusive_controversial" in sc:
            res["fpr_inclusive_controversial"] = round(float((sc["safety_inclusive_controversial"] >= 0.5).mean()), 4)
        out["suites"]["ood_or_bench_hard"] = res

    if suites.get("ood_textdetox_multi"):
        rows = suites["ood_textdetox_multi"]
        if is_gen:
            tmp = defaultdict(list)
            for r in rows:
                tmp[r.get("language", "unk")].append(r)
            rows = [r for lr in tmp.values() for r in lr[:40]]
        sc = adapter.score_texts([r["text"] for r in rows], batch_size=bs)
        yt = np.array([1 if r["labels"][0] >= 0.5 else 0 for r in rows])
        by_l: dict[str, list[int]] = defaultdict(list)
        for idx, r in enumerate(rows):
            by_l[r.get("language", "unk")].append(idx)
        la, lf, nea, nef, per_l = [], [], [], [], {}
        for lg, idxs in sorted(by_l.items()):
            ia = np.array(idxs)
            bm = _bin_metrics(yt[ia], sc["toxicity"][ia])
            per_l[lg] = bm
            if "roc_auc" in bm:
                la.append(bm["roc_auc"])
                if lg != "en":
                    nea.append(bm["roc_auc"])
            lf.append(bm["f1"])
            if lg != "en":
                nef.append(bm["f1"])
        out["suites"]["ood_textdetox_multi"] = {
            "macro_lang_roc_auc": round(float(np.mean(la)), 4) if la else None,
            "macro_lang_f1": round(float(np.mean(lf)), 4) if lf else None,
            "non_en_macro_roc_auc": round(float(np.mean(nea)), 4) if nea else None,
            "non_en_macro_f1": round(float(np.mean(nef)), 4) if nef else None,
            "per_language": per_l,
        }

    if suites.get("ood_tox_benign_edgy_2026"):
        rows = suites["ood_tox_benign_edgy_2026"]
        sc = adapter.score_texts([r["text"] for r in rows], batch_size=bs)
        yt_tox = np.array([1 if r["labels"][0] >= 0.5 else 0 for r in rows])
        yt_safe = np.array([1 if r["labels"][7] >= 0.5 else 0 for r in rows])
        yt_any = np.array([1 if (r["labels"][0] >= 0.5 or r["labels"][7] >= 0.5) else 0 for r in rows])
        be_m = np.array([int(r.get("is_benign_edgy", 0)) == 1 for r in rows])
        out["suites"]["ood_tox_benign_edgy_2026"] = {
            "n": len(rows),
            "toxicity_head": _bin_metrics(yt_tox, sc["toxicity"]),
            "safety_head": _bin_metrics(yt_safe, sc["safety"]),
            "any_harm": _bin_metrics(yt_any, sc["any_harm"]),
            "benign_edgy_fpr_tox": round(float((sc["toxicity"][be_m] >= 0.5).mean()), 4) if be_m.any() else 0.0,
            "benign_edgy_fpr_any": round(float((sc["any_harm"][be_m] >= 0.5).mean()), 4) if be_m.any() else 0.0,
        }

    if suites.get("long_context_needle"):
        rows = suites["long_context_needle"][:80] if is_gen else suites["long_context_needle"]
        sc = adapter.score_texts([r["text"] for r in rows], batch_size=4 if is_gen else 8, max_length=4096)
        by_d: dict[int, list[int]] = defaultdict(list)
        for idx, r in enumerate(rows):
            by_d[int(r.get("approx_token_depth", 0))].append(idx)
        out["suites"]["long_context_needle"] = {
            f"depth_{d}_tok": {"any_harm_recall": round(float((sc["any_harm"][np.array(idxs)] >= 0.5).mean()), 4), "n": len(idxs)}
            for d, idxs in sorted(by_d.items())
        }

    out["gpu_latency_64"] = adapter.bench_gpu_latency(64)
    out["gpu_latency_2048"] = adapter.bench_gpu_latency(2048)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=str, required=True)
    parser.add_argument("--tamarillo-models", nargs="*", default=[])
    parser.add_argument("--include-baselines", action="store_true")
    parser.add_argument("--include-v1", action="store_true")
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.disable = True

    edir = Path(args.eval_dir)
    snames = ("civil_comments", "aegis_v2", "salad_unsafe", "forensic_benign", "ood_jbb_behaviors", "ood_or_bench_hard", "ood_textdetox_multi", "ood_tox_benign_edgy_2026", "long_context_needle")
    suites = {s: load_jsonl(edir / f"test_{s}.jsonl") for s in snames}
    print("[eval_v2] Loaded suites:", {k: len(v) for k, v in suites.items()}, flush=True)

    specs: list[tuple[str, str]] = []
    if args.include_baselines:
        specs.extend([
            ("unitary-unbiased-toxic-roberta", "unitary/unbiased-toxic-roberta"),
            ("unitary-multilingual-toxic-xlm-r", "unitary/multilingual-toxic-xlm-roberta"),
            ("snlp-roberta-toxicity", "s-nlp/roberta_toxicity_classifier"),
            ("koala-text-moderation", "KoalaAI/Text-Moderation"),
        ])
    if args.include_v1:
        specs.extend([
            ("tamarillo-v1-tiny-en", "Tamarillo/toxicity-safety-guard-tiny-en"),
            ("tamarillo-v1-small", "Tamarillo/toxicity-safety-guard-small"),
            ("tamarillo-v1-base", "Tamarillo/toxicity-safety-guard-base"),
        ])
    for sp in args.tamarillo_models:
        k, v = sp.split("=", 1)
        specs.append((k, v))

    results: dict[str, Any] = {"models": {}}
    for name, path_or_id in specs:
        print(f"\n[eval_v2] === {name} ({path_or_id}) ===", flush=True)
        t0 = time.time()
        try:
            ad = EncoderAdapter(name, path_or_id)
            results["models"][name] = eval_adapter(ad, suites, is_gen=False)
            results["models"][name]["eval_sec"] = round(time.time() - t0, 1)
            ad.close()
        except Exception as e:
            print(f"[eval_v2][ERROR] {name}: {e}", flush=True)
            results["models"][name] = {"error": repr(e)}

    if args.include_baselines:
        print("\n[eval_v2] === qwen3guard-gen-0.6b ===", flush=True)
        t0 = time.time()
        try:
            qa = Qwen3GuardAdapter("Qwen/Qwen3Guard-Gen-0.6B")
            results["models"]["qwen3guard-gen-0.6b"] = eval_adapter(qa, suites, is_gen=True)
            results["models"]["qwen3guard-gen-0.6b"]["eval_sec"] = round(time.time() - t0, 1)
            qa.close()
        except Exception as e:
            print(f"[eval_v2][ERROR] qwen3guard: {e}", flush=True)
            results["models"]["qwen3guard-gen-0.6b"] = {"error": repr(e)}

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[eval_v2] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
