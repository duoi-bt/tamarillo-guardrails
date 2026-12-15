"""Unified 9-Suite Head-to-Head Evaluation for Tamarillo/prompt-complexity-router v3.

Suites (all evaluated on identical A100 GPU):
  1. ood_autobench_2026         (n=252, real 2026 frontier-vs-fast LLM cost-quality routing!)
  2. ood_twinrouterbench_2026   (n=970, NEW zero-touch 2026 agentic routing — SWE-bench/BFCL/MTRAG/QMSum/PinchBench!)
  3. ood_length_inverted        (n=1,200, 100% dataset-disjoint: short hard vs long simple!)
  4. ood_prompt_routing_2026    (n=600, strictly cross-generator Phi-4-mini length-orthogonal multilingual OOD!)
  5. ood_long_multiturn_2k      (n=300, ~1,300-1,800 tok multi-turn agent context!)
  6. ood_multilingual_mgsm_aya  (n=400, length-matched MGSM test vs Aya eval across 10+ languages!)
  7. heldout_arena140k_en       (n=2,400, balanced 2025 English Arena-140k 7-criteria rubric)
  8. heldout_arena140k_non_en   (n=1,800, balanced 2025 non-English Arena-140k 7-criteria rubric)
  9. heldout_arena55k_battles   (n=2,500, held-out real human strong-vs-weak battles)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

NLI_HYPOTHESIS = "This user prompt is complex and requires an advanced frontier reasoning model rather than a small fast model."


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    with p.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _tpr_at_fpr(y: np.ndarray, s: np.ndarray, target: float) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    idxs = np.where(fpr <= target)[0]
    return float(tpr[idxs[-1]]) if len(idxs) else 0.0


def compute_apgr(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    strong_ok = (labels != 2).astype(np.float64)
    weak_ok = (labels != 0).astype(np.float64)
    w_mean, s_mean = float(weak_ok.mean()), float(strong_ok.mean())
    denom = max(1e-6, s_mean - w_mean)

    order = np.argsort(-scores)
    oracle_order = np.argsort(-(strong_ok - weak_ok))
    n = len(labels)
    gains, ogains = [], []
    for c in np.linspace(0.1, 0.9, 9):
        k = int(round(c * n))
        routed = weak_ok.copy()
        routed[order[:k]] = strong_ok[order[:k]]
        gains.append((float(routed.mean()) - w_mean) / denom)
        orac = weak_ok.copy()
        orac[oracle_order[:k]] = strong_ok[oracle_order[:k]]
        ogains.append((float(orac.mean()) - w_mean) / denom)
    avg_g, avg_o = float(np.mean(gains)), max(1e-6, float(np.mean(ogains)))
    return {
        "apgr_vs_oracle": round(avg_g / avg_o, 4),
        "avg_normalized_gain": round(avg_g, 4),
        "gain_over_random_pp": round((avg_g - 0.5) * 100.0, 2),
        "perf_at_50pct_strong": round(gains[4], 4),
    }


def compute_autobench_apgr(rows: list[dict[str, Any]], scores: np.ndarray) -> dict[str, float]:
    s_sc = np.array([float(r["strong_score"]) for r in rows], dtype=np.float64)
    w_sc = np.array([float(r["weak_score"]) for r in rows], dtype=np.float64)
    gap = s_sc - w_sc
    w_mean, s_mean = float(w_sc.mean()), float(s_sc.mean())
    denom = max(1e-6, s_mean - w_mean)

    order = np.argsort(-scores)
    oracle_order = np.argsort(-gap)
    n = len(rows)
    gains, ogains = [], []
    for c in np.linspace(0.1, 0.9, 9):
        k = int(round(c * n))
        routed = w_sc.copy()
        routed[order[:k]] = s_sc[order[:k]]
        gains.append((float(routed.mean()) - w_mean) / denom)
        orac = w_sc.copy()
        orac[oracle_order[:k]] = s_sc[oracle_order[:k]]
        ogains.append((float(orac.mean()) - w_mean) / denom)
    avg_g, avg_o = float(np.mean(gains)), max(1e-6, float(np.mean(ogains)))
    rho = float(spearmanr(scores, gap).statistic)
    if math.isnan(rho):
        rho = 0.0
    y_bin = np.array([1 if int(r["label"]) == 0 else 0 for r in rows], dtype=int)
    return {
        "roc_auc": round(float(roc_auc_score(y_bin, scores)), 4),
        "spearman_rho_gap": round(rho, 4),
        "apgr_vs_oracle": round(avg_g / avg_o, 4),
        "avg_normalized_gain": round(avg_g, 4),
        "gain_over_random_pp": round((avg_g - 0.5) * 100.0, 2),
        "perf_at_50pct_strong": round(gains[4], 4),
    }


def score_suite(sname: str, rows: list[dict[str, Any]], scores: np.ndarray) -> dict[str, Any]:
    s = np.nan_to_num(scores.astype(np.float64), nan=0.5)
    labels = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    out: dict[str, Any] = {"n": int(len(rows))}

    if sname == "ood_autobench_2026":
        out.update(compute_autobench_apgr(rows, s))
        return out

    if sname == "ood_twinrouterbench_2026":
        tids = np.array([int(r.get("target_tier_id", 0)) for r in rows], dtype=np.int64)
        m02 = (labels == 0) | (labels == 2)
        y02 = (labels[m02] == 0).astype(int)
        auc_02 = float(roc_auc_score(y02, s[m02]))
        auc_high = float(roc_auc_score((tids >= 2).astype(int), s))
        rho = float(spearmanr(s, tids).statistic)
        if math.isnan(rho):
            rho = 0.0
        # Within-SWE-bench AUC (hardest same-template agentic routing slice!)
        bms = np.array([str(r.get("benchmark", "")) for r in rows])
        m_swe = (bms == "swebench") & m02
        swe_auc = float(roc_auc_score((labels[m_swe] == 0).astype(int), s[m_swe])) if (m_swe.any() and len(np.unique(labels[m_swe])) == 2) else 0.0
        out.update({
            "roc_auc_hard_vs_easy": round(auc_02, 4),
            "roc_auc_high_vs_rest": round(auc_high, 4),
            "spearman_rho_tier": round(rho, 4),
            "swebench_auc": round(swe_auc, 4),
            "tpr_at_5fpr": round(_tpr_at_fpr(y02, s[m02], 0.05), 4),
        })
        return out

    if sname == "ood_prompt_routing_2026":
        m02 = (labels == 0) | (labels == 2)
        y02 = (labels[m02] == 0).astype(int)
        auc_02 = float(roc_auc_score(y02, s[m02]))
        auc_s = float(roc_auc_score((labels == 0).astype(int), s))
        rho = float(spearmanr(s, 2 - labels).statistic)
        if math.isnan(rho):
            rho = 0.0
        strata = np.array([str(r.get("stratum", "")) for r in rows])
        m_sh = (strata == "short_hard") | (strata == "short_simple")
        m_lg = (strata == "long_hard_synthesis") | (strata == "long_simple_mechanical")
        auc_short = float(roc_auc_score((strata[m_sh] == "short_hard").astype(int), s[m_sh])) if m_sh.any() else 0.0
        auc_long = float(roc_auc_score((strata[m_lg] == "long_hard_synthesis").astype(int), s[m_lg])) if m_lg.any() else 0.0
        out.update({
            "roc_auc_hard_vs_easy": round(auc_02, 4),
            "roc_auc_hard_vs_rest": round(auc_s, 4),
            "roc_auc_short_hard_vs_simple": round(auc_short, 4),
            "roc_auc_long_hard_vs_simple": round(auc_long, 4),
            "spearman_rho_ordinal": round(rho, 4),
            "tpr_at_5fpr": round(_tpr_at_fpr(y02, s[m02], 0.05), 4),
        })
        return out

    if sname in ("heldout_arena140k_en", "heldout_arena140k_non_en"):
        csum = np.array([float(r["criteria_sum"]) for r in rows], dtype=np.float64)
        rho = float(spearmanr(s, csum).statistic)
        pr = float(pearsonr(s, csum).statistic)
        m02 = (labels == 0) | (labels == 2)
        auc_02 = float(roc_auc_score((labels[m02] == 0).astype(int), s[m02]))
        auc_s = float(roc_auc_score((labels == 0).astype(int), s))
        out.update({
            "roc_auc_hard_vs_easy": round(auc_02, 4),
            "roc_auc_hard_vs_rest": round(auc_s, 4),
            "spearman_rho_criteria": round(rho, 4),
            "pearson_r_criteria": round(pr, 4),
            "tpr_at_5fpr": round(_tpr_at_fpr((labels[m02] == 0).astype(int), s[m02], 0.05), 4),
        })
        return out

    if sname == "heldout_arena55k_battles":
        m02 = (labels == 0) | (labels == 2)
        out.update({
            "roc_auc_strong_vs_weak": round(float(roc_auc_score((labels[m02] == 0).astype(int), s[m02])), 4),
            "roc_auc_strong_vs_rest": round(float(roc_auc_score((labels == 0).astype(int), s)), 4),
            **compute_apgr(labels, s),
        })
        return out

    y = (labels == 0).astype(int)
    out.update({
        "roc_auc": round(float(roc_auc_score(y, s)), 4),
        "macro_f1_at_050": round(float(f1_score(y, (s >= 0.5).astype(int), average="macro", zero_division=0)), 4),
        "tpr_at_5fpr": round(_tpr_at_fpr(y, s, 0.05), 4),
    })
    return out


class _MeanPooling(nn.Module):
    def forward(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        return torch.sum(last_hidden_state * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)


class _MulticlassHead(nn.Module):
    def __init__(self, input_size: int, num_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(input_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class NvidiaNPCCModel(nn.Module, PyTorchModelHubMixin):
    def __init__(self, target_sizes, task_type_map, weights_map, divisor_map, **kwargs):
        super().__init__()
        self.backbone = AutoModel.from_pretrained("microsoft/DeBERTa-v3-base")
        self.target_sizes = list(target_sizes.values())
        self.task_type_map = task_type_map
        self.weights_map = weights_map
        self.divisor_map = divisor_map
        self.heads = [_MulticlassHead(self.backbone.config.hidden_size, sz) for sz in self.target_sizes]
        for i, head in enumerate(self.heads):
            self.add_module(f"head_{i}", head)
        self.pool = _MeanPooling()

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> list[torch.Tensor]:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.pool(out.last_hidden_state, attention_mask)
        return [head(pooled) for head in self.heads]

    def complexity_score(self, logits_list: list[torch.Tensor]) -> np.ndarray:
        head_map = {"creativity_scope": 1, "reasoning": 2, "contextual_knowledge": 3, "number_of_few_shots": 4, "domain_knowledge": 5, "constraint_ct": 7}
        dims = {}
        for k, hidx in head_map.items():
            p = torch.softmax(logits_list[hidx].float(), dim=-1).cpu().numpy()
            w = np.array(self.weights_map[k], dtype=np.float64)
            sc = (p * w).sum(axis=-1) / float(self.divisor_map[k])
            if k == "number_of_few_shots":
                sc = np.where(sc >= 0.05, sc, 0.0)
            dims[k] = sc
        return np.asarray(
            0.35 * dims["creativity_scope"]
            + 0.25 * dims["reasoning"]
            + 0.15 * dims["constraint_ct"]
            + 0.15 * dims["domain_knowledge"]
            + 0.05 * dims["contextual_knowledge"]
            + 0.05 * dims["number_of_few_shots"],
            dtype=np.float32,
        )


def bench_gpu(fn, n_runs: int = 20) -> float:
    with torch.no_grad():
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
    return round(statistics.median(ts), 2)


def eval_hf_model(name: str, path_or_id: str, suites: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    low = path_or_id.lower()
    is_nvidia = "prompt-task-and-complexity-classifier" in low
    is_zs = "zeroshot" in low
    is_rllm = "routellm" in low

    if is_nvidia:
        cfg = AutoConfig.from_pretrained(path_or_id)
        tok = AutoTokenizer.from_pretrained(path_or_id)
        model = NvidiaNPCCModel.from_pretrained(
            path_or_id,
            target_sizes=cfg.target_sizes,
            task_type_map=cfg.task_type_map,
            weights_map=cfg.weights_map,
            divisor_map=cfg.divisor_map,
        ).to(device).eval()
        max_len = 512
    else:
        cfg = AutoConfig.from_pretrained(path_or_id)
        if hasattr(cfg, "reference_compile"):
            cfg.reference_compile = False
        tok = AutoTokenizer.from_pretrained(path_or_id, use_fast=True)
        mtype = str(getattr(cfg, "model_type", "")).lower()
        kw = {"attn_implementation": "eager"} if "modernbert" in mtype else {}
        model = AutoModelForSequenceClassification.from_pretrained(path_or_id, config=cfg, torch_dtype=torch.float32, **kw).to(device).eval()
        mpe = int(getattr(cfg, "max_position_embeddings", 512) or 512)
        max_len = 512 if mpe in (512, 514) else 2048
    params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)

    print(f"\n================ {name} ({path_or_id}, {params_m}M, max_len={max_len}) ================", flush=True)
    res: dict[str, Any] = {"params_m": params_m, "max_len": max_len, "suites": {}}

    def _run_batch(ch: list[str], sname: str) -> np.ndarray:
        if is_zs:
            enc = tok(ch, [NLI_HYPOTHESIS] * len(ch), padding=True, truncation=True, max_length=max_len, return_token_type_ids=False, return_tensors="pt")
        elif is_nvidia:
            enc = tok([f"Prompt: {t}" for t in ch], padding=True, truncation=True, max_length=max_len, return_token_type_ids=False, return_tensors="pt")
        else:
            enc = tok(ch, padding=True, truncation=True, max_length=max_len, return_token_type_ids=False, return_tensors="pt")
        tin = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        with torch.no_grad():
            if is_nvidia:
                return model.complexity_score(model(**tin))
            probs = torch.softmax(model(**tin).logits.float(), dim=-1).cpu().numpy()
            if is_zs:
                id2l = {int(k): str(v).lower() for k, v in (model.config.id2label or {}).items()}
                idx = next((k for k, v in id2l.items() if "entail" in v and "not" not in v), 0)
                return probs[:, idx]
            if is_rllm:
                return 1.0 - (probs[:, 1] + probs[:, 2])
            if sname == "heldout_arena55k_battles":
                return probs[:, 0]
            return probs[:, 0] + 0.5 * probs[:, 1]

    for sname, rows in suites.items():
        texts = [r["text"] for r in rows]
        bs = 4 if ("long" in sname or "twinrouter" in sname) else 16
        scores = []
        i = 0
        while i < len(texts):
            ch = texts[i : i + bs]
            try:
                scores.append(_run_batch(ch, sname))
                i += len(ch)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs > 1:
                    bs = max(1, bs // 2)
                    print(f"  [oom-fallback] {name}/{sname} -> bs={bs}", flush=True)
                else:
                    raise
        met = score_suite(sname, rows, np.concatenate(scores))
        res["suites"][sname] = met
        print(f"  {sname:28s}: {met}", flush=True)

    if device == "cuda":
        for sl in (64, 512, 2048):
            eff = min(sl, max_len)
            txt = "Design a distributed consensus algorithm handling Byzantine faults across five asynchronous nodes. " * 60
            enc = tok([txt], [NLI_HYPOTHESIS], padding="max_length", truncation=True, max_length=eff, return_token_type_ids=False, return_tensors="pt") if is_zs else tok([txt], padding="max_length", truncation=True, max_length=eff, return_token_type_ids=False, return_tensors="pt")
            tin = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            res[f"gpu_latency_{sl}"] = {"requested": sl, "effective": eff, "p50_ms": bench_gpu(lambda: model(**tin)), "gpu": torch.cuda.get_device_name(0)}

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=str, required=True)
    parser.add_argument("--tamarillo-models", nargs="*", default=[])
    parser.add_argument("--include-baselines", action="store_true")
    parser.add_argument("--include-v2", action="store_true")
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    if hasattr(torch, "_dynamo"):
        torch._dynamo.config.disable = True

    edir = Path(args.eval_dir)
    suite_names = (
        "ood_autobench_2026",
        "ood_twinrouterbench_2026",
        "ood_length_inverted",
        "ood_prompt_routing_2026",
        "ood_long_multiturn_2k",
        "ood_multilingual_mgsm_aya",
        "heldout_arena140k_en",
        "heldout_arena140k_non_en",
        "heldout_arena55k_battles",
    )
    suites = {k: load_jsonl(edir / f"{k}.jsonl") for k in suite_names if (edir / f"{k}.jsonl").exists()}
    report: dict[str, Any] = {"models": {}}

    if args.include_baselines:
        lh: dict[str, Any] = {"params_m": 0.0, "max_len": 999999, "suites": {}}
        print("\n================ length-heuristic ================", flush=True)
        for sname, rows in suites.items():
            raw_l = np.array([len(r["text"]) for r in rows], dtype=np.float64)
            lh["suites"][sname] = score_suite(sname, rows, raw_l / max(1.0, float(raw_l.max())))
            print(f"  {sname:28s}: {lh['suites'][sname]}", flush=True)
        report["models"]["length-heuristic"] = lh

        for bname, repo in [
            ("routellm-bert-gpt4-aug", "routellm/bert_gpt4_augmented"),
            ("nvidia-prompt-complexity", "nvidia/prompt-task-and-complexity-classifier"),
            ("moritz-deberta-zeroshot", "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"),
        ]:
            try:
                report["models"][bname] = eval_hf_model(bname, repo, suites)
            except Exception as e:
                print(f"[ERROR] {bname}: {e}", flush=True)
                report["models"][bname] = {"error": str(e)}

    if args.include_v2:
        for v2name, repo in [
            ("tamarillo-v2-tiny-en", "Tamarillo/prompt-complexity-router-tiny-en"),
            ("tamarillo-v2-small", "Tamarillo/prompt-complexity-router-small"),
            ("tamarillo-v2-base", "Tamarillo/prompt-complexity-router-base"),
        ]:
            try:
                report["models"][v2name] = eval_hf_model(v2name, repo, suites)
            except Exception as e:
                print(f"[ERROR] {v2name}: {e}", flush=True)
                report["models"][v2name] = {"error": str(e)}

    for spec in args.tamarillo_models:
        k, v = spec.split("=", 1)
        report["models"][k] = eval_hf_model(k, v, suites)

    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out}", flush=True)


if __name__ == "__main__":
    main()
