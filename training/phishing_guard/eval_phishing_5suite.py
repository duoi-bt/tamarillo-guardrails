"""Head-to-head 5-Suite Strictly Zero-Touch OOD Benchmark for Tamarillo/phishing-guard
against ALL 5 major Hugging Face phishing & malicious-URL incumbents:
  - cybersectony/phishing-email-detection-distilbert_v2.4.1 (312K dl/mo, 67M, 512 tok; P(phish)=P(1)+P(3))
  - ealvaradob/bert-finetuned-phishing                      (3.4K dl/mo, 335M, 512 tok; P(phish)=P(1))
  - Horizon-Labs/phishing-scam-detector-base                (1.7K dl/mo, 307.5M, 8K tok; reports both P(fraud) & P(spam+fraud))
  - protectai/codebert-base-Malicious_URLs-onnx             (2.6K dl/mo, 125M, 514 tok URL-only; P(phish)=1-P(benign))
  - dima806/email-spam-detection-roberta                    (0.9K dl/mo, 125M, 512 tok)

Reports per-suite ROC-AUC, F1@0.50, Recall@0.50, Benign FPR@0.50, PLUS per-modality & Benign Transactional FPR
breakdown on ood_phi4_multilingual_2026, PLUS same-machine 4-thread CPU ONNX timing for incumbents!
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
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


def compute_suite_metrics(y: np.ndarray, p: np.ndarray, rows: list[dict[str, Any]]) -> dict[str, Any]:
    preds = (p >= 0.50).astype(np.int32)
    pos = y == 1
    neg = y == 0
    rec = float(preds[pos].mean()) if pos.any() else 0.0
    fpr = float(preds[neg].mean()) if neg.any() else 0.0
    out: dict[str, Any] = {
        "n": int(len(y)),
        "roc_auc": round(float(roc_auc_score(y, p)), 5),
        "f1_050": round(float(f1_score(y, preds, zero_division=0)), 5),
        "bal_acc_050": round(0.5 * (rec + (1.0 - fpr)), 5),
        "rec_050": round(rec, 5),
        "fpr_050": round(fpr, 5),
    }
    # Per-modality and benign_transactional FPR breakdown when strata exist
    strata = [str(r.get("stratum", "")) for r in rows]
    mods = [str(r.get("modality", "")) for r in rows]
    if any(strata):
        by_mod = {}
        for m in ("email", "url", "agent_tool_output"):
            idx = np.array([i for i, x in enumerate(mods) if x == m], dtype=np.int64)
            if len(idx) >= 20 and len(set(y[idx].tolist())) == 2:
                ym, pm = y[idx], p[idx]
                pr = (pm >= 0.50).astype(np.int32)
                by_mod[m] = {
                    "n": int(len(idx)),
                    "roc_auc": round(float(roc_auc_score(ym, pm)), 5),
                    "f1_050": round(float(f1_score(ym, pr, zero_division=0)), 5),
                    "fpr_050": round(float(pr[ym == 0].mean()), 5) if (ym == 0).any() else 0.0,
                }
        if by_mod:
            out["by_modality"] = by_mod
        bt_idx = np.array([i for i, s in enumerate(strata) if s == "benign_transactional"], dtype=np.int64)
        if len(bt_idx) > 0:
            out["benign_transactional_fpr_050"] = round(float((p[bt_idx] >= 0.50).mean()), 5)
            out["benign_transactional_n"] = int(len(bt_idx))
    return out


def score_model(
    model_id: str,
    mode: str,
    suites: dict[str, tuple[list[str], np.ndarray, list[dict[str, Any]]]],
    device: torch.device,
    bs: int = 32,
) -> dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(model_id)
    use_onnx = model_id.endswith("-onnx")
    sess = None
    model = None
    if use_onnx:
        from huggingface_hub import hf_hub_download
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(model_id)
        onnx_path = hf_hub_download(model_id, "model.onnx")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
        params_m = 124.65
        max_pos = int(getattr(cfg, "max_position_embeddings", 514))
        id2label = cfg.id2label
    else:
        kw: dict[str, Any] = {}
        if "tamarillo" in model_id.lower() or "outputs" in model_id or "Horizon-Labs" in model_id:
            kw["attn_implementation"] = "eager"
            kw["reference_compile"] = False
        try:
            model = AutoModelForSequenceClassification.from_pretrained(model_id, **kw).to(device).eval()
        except TypeError:
            kw.pop("reference_compile", None)
            try:
                model = AutoModelForSequenceClassification.from_pretrained(model_id, **kw).to(device).eval()
            except TypeError:
                model = AutoModelForSequenceClassification.from_pretrained(model_id).to(device).eval()
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        max_pos = int(getattr(model.config, "max_position_embeddings", 512))
        id2label = model.config.id2label
    # Cap eval sequence length to min(2048, max_pos - 2 for RoBERTa/514)
    eval_max = 2048 if max_pos >= 2048 else min(512, max_pos)
    print(f"\n=== Evaluating {model_id} (mode={mode}, {params_m:.1f}M, max_len={eval_max}, onnx={use_onnx}, id2label={id2label}) ===", flush=True)

    suite_res: dict[str, Any] = {}
    for sn, (texts, y, rows) in suites.items():
        probs_list = []
        if use_onnx:
            assert sess is not None
            in_names = {i.name for i in sess.get_inputs()}
            # Length-sort batches for fast CPU ONNX inference without padding waste
            order = sorted(range(len(texts)), key=lambda idx: len(texts[idx]))
            p_arr = np.zeros(len(texts), dtype=np.float32)
            for i in range(0, len(order), 16):
                b_idx = order[i : i + 16]
                b_txt = [texts[k] for k in b_idx]
                enc = tok(b_txt, padding=True, truncation=True, max_length=eval_max, return_tensors="np")
                feeds = {k: enc[k].astype(np.int64) for k in ("input_ids", "attention_mask", "token_type_ids") if k in enc and k in in_names}
                logits = sess.run(None, feeds)[0].astype(np.float32)
                m = logits.max(axis=-1, keepdims=True)
                ex = np.exp(logits - m)
                pr = ex / ex.sum(axis=-1, keepdims=True)
                p = 1.0 - pr[:, 1] if mode == "protectai_url" else pr[:, 1]
                for k, pv in zip(b_idx, p):
                    p_arr[k] = float(pv)
            p_all = p_arr
        else:
            assert model is not None
            bs_cur = 8 if (eval_max >= 2048 and sn == "ood_long_context_tail") else bs
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for i in range(0, len(texts), bs_cur):
                    enc = tok(texts[i : i + bs_cur], padding=True, truncation=True, max_length=eval_max, return_tensors="pt").to(device)
                    logits = model(**enc).logits.float()
                    pr = torch.softmax(logits, dim=-1).cpu().numpy()
                    if mode == "binary_1":
                        p = pr[:, 1]
                    elif mode == "cybersectony_13":
                        p = pr[:, 1] + pr[:, 3]
                    elif mode == "horizon_fraud":
                        p = pr[:, 2]
                    elif mode == "horizon_spam_fraud":
                        p = pr[:, 1] + pr[:, 2]
                    elif mode == "protectai_url":
                        # id2label={0: phishing, 1: benign, 2: defacement, 3: malware}
                        p = 1.0 - pr[:, 1]
                    else:
                        p = pr[:, 1]
                    probs_list.append(p)
            p_all = np.concatenate(probs_list, axis=0)
        m = compute_suite_metrics(y, p_all, rows)
        suite_res[sn] = m
        extra = f" | TransFPR={m['benign_transactional_fpr_050']*100:.1f}%" if "benign_transactional_fpr_050" in m else ""
        print(f"  {sn:28s} | AUC={m['roc_auc']:.4f} | F1={m['f1_050']:.4f} | Rec={m['rec_050']*100:5.1f}% | FPR={m['fpr_050']*100:4.1f}%{extra}", flush=True)

    mean_auc = float(np.mean([suite_res[s]["roc_auc"] for s in suites]))
    mean_f1 = float(np.mean([suite_res[s]["f1_050"] for s in suites]))
    email_suites = [s for s in ("ood_llmgen_phishing", "ood_zefang_emails", "ood_phi4_multilingual_2026", "ood_long_context_tail") if s in suite_res]
    email4_auc = float(np.mean([suite_res[s]["roc_auc"] for s in email_suites]))
    print(f"  ==> 5-Suite Mean AUC={mean_auc:.4f} F1={mean_f1:.4f} | 4-Email/Agent Mean AUC={email4_auc:.4f}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "repo_or_path": model_id,
        "mode": mode,
        "params_m": round(params_m, 2),
        "eval_max_len": eval_max,
        "mean5_auc": round(mean_auc, 5),
        "mean5_f1": round(mean_f1, 5),
        "email4_auc": round(email4_auc, 5),
        "suites": suite_res,
    }


def bench_incumbent_cpu_fp32(model_id: str, max_len: int = 256) -> dict[str, Any]:
    """Export incumbent temporarily to /tmp FP32 ONNX for same-machine 4-thread CPU timing."""
    try:
        tok = AutoTokenizer.from_pretrained(model_id)
        kw = {"attn_implementation": "eager", "reference_compile": False} if "Horizon-Labs" in model_id else {}
        try:
            m = AutoModelForSequenceClassification.from_pretrained(model_id, **kw).eval().cpu()
        except TypeError:
            m = AutoModelForSequenceClassification.from_pretrained(model_id).eval().cpu()

        class _W(torch.nn.Module):
            def __init__(self, mod):
                super().__init__()
                self.mod = mod
            def forward(self, input_ids, attention_mask):
                return self.mod(input_ids=input_ids, attention_mask=attention_mask).logits

        p = Path("/tmp/incumbent_phish.onnx")
        ids = torch.ones((1, 64), dtype=torch.long)
        mask = torch.ones((1, 64), dtype=torch.long)
        with torch.no_grad():
            torch.onnx.export(
                _W(m), (ids, mask), str(p),
                input_names=["input_ids", "attention_mask"], output_names=["logits"],
                dynamic_axes={"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"}, "logits": {0: "b"}},
                opset_version=17, do_constant_folding=True,
            )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(p), sess_options=opts, providers=["CPUExecutionProvider"])
        out = {}
        for L in [64, 256, 512]:
            if L > max_len:
                continue
            arr = np.ones((1, L), dtype=np.int64) * 42
            mk = np.ones((1, L), dtype=np.int64)
            for _ in range(3):
                sess.run(None, {"input_ids": arr, "attention_mask": mk})
            ts = []
            for _ in range(15):
                t0 = time.perf_counter()
                sess.run(None, {"input_ids": arr, "attention_mask": mk})
                ts.append((time.perf_counter() - t0) * 1000.0)
            out[str(L)] = round(float(np.median(ts)), 2)
        p.unlink(missing_ok=True)
        del m
        return out
    except Exception as e:
        return {"error": str(e)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ood-dir", type=str, required=True)
    ap.add_argument("--tiny-dir", type=str, required=True)
    ap.add_argument("--small-dir", type=str, required=True)
    ap.add_argument("--out-json", type=str, required=True)
    args = ap.parse_args()

    os.environ["HF_HOME"] = "/tmp/hf"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ood_dir = Path(args.ood_dir)

    suites: dict[str, tuple[list[str], np.ndarray, list[dict[str, Any]]]] = {}
    for sn in SUITES:
        p = ood_dir / f"{sn}.jsonl"
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as fh:
            rows = [json.loads(l) for l in fh if l.strip()]
        suites[sn] = ([str(r["text"]) for r in rows], np.array([int(r["label"]) for r in rows], dtype=np.int32), rows)
        print(f"[eval] Loaded {sn}: n={len(rows)}", flush=True)

    specs = [
        ("tamarillo-phishing-tiny-en", args.tiny_dir, "binary_1"),
        ("tamarillo-phishing-small", args.small_dir, "binary_1"),
        ("cybersectony-distilbert-67m", "cybersectony/phishing-email-detection-distilbert_v2.4.1", "cybersectony_13"),
        ("ealvaradob-bert-335m", "ealvaradob/bert-finetuned-phishing", "binary_1"),
        ("horizon-mmbert-307m-fraud", "Horizon-Labs/phishing-scam-detector-base", "horizon_fraud"),
        ("horizon-mmbert-307m-spam+fraud", "Horizon-Labs/phishing-scam-detector-base", "horizon_spam_fraud"),
        ("protectai-url-125m", "protectai/codebert-base-Malicious_URLs-onnx", "protectai_url"),
        ("dima806-roberta-125m", "dima806/email-spam-detection-roberta", "binary_1"),
    ]

    results: dict[str, Any] = {"suites": list(suites.keys()), "models": {}, "incumbent_cpu_fp32_ms": {}}
    for key, repo, mode in specs:
        try:
            results["models"][key] = score_model(repo, mode, suites, device)
        except Exception as e:
            print(f"[ERROR] {key} failed: {e}", flush=True)
            results["models"][key] = {"repo_or_path": repo, "error": str(e)}

    print("\n=== Same-Machine 4-Thread CPU FP32 ONNX Timing for Incumbents ===", flush=True)
    for key, repo, maxl in [
        ("cybersectony-distilbert-67m", "cybersectony/phishing-email-detection-distilbert_v2.4.1", 512),
        ("ealvaradob-bert-335m", "ealvaradob/bert-finetuned-phishing", 512),
        ("horizon-mmbert-307m", "Horizon-Labs/phishing-scam-detector-base", 512),
        ("dima806-roberta-125m", "dima806/email-spam-detection-roberta", 512),
    ]:
        t = bench_incumbent_cpu_fp32(repo, max_len=maxl)
        results["incumbent_cpu_fp32_ms"][key] = t
        print(f"  {key:30s}: {t}", flush=True)

    Path(args.out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[DONE] Wrote full 5-suite benchmark -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
