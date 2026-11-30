"""Unified Evaluation Suite v2 for Tamarillo/ai-text-forensics-guard (Family #7 v2).

Evaluates all 9 benchmarks head-to-head on the SAME GPU:
  1. ood_humanizer_2026 (NEW! Strictly unseen MIT Phi-4-mini-instruct clean + 2nd-pass LLM-humanized vs disjoint human)
       -> also breaks out `ood_humanizer_2026_clean` vs `ood_humanizer_2026_humanized`!
  2. ood_frontier_2026 (DeepSeek-R1-Distill-Llama-8B [strictly unseen] + Qwen3-4B [same-family sibling, explicitly broken out!])
       -> also breaks out `ood_frontier_2026_clean`, `ood_frontier_2026_adv`, `ood_frontier_2026_flat`, per-generator, and `ood_long_context_tail_stress`!
  3. ood_raid_unseen_models (gpt4 + mistral-chat)
  4. ood_raid_unseen_domains (recipes + poetry)
  5. ood_raid_unseen_attacks (number + perplexity_misspelling)
  6. ood_raid_long_docs (>= 450 words)
  7. ood_dmitva (CC-BY-4.0 external human/AI essays)
  8. ood_esl_human (chillies/ielts-writing-task2-essays non-native English human FPR audit)
  9. id_mage_test (yaful/MAGE official test split — explicitly tagged ID for Tamarillo)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from eval_suite import DesklibAIDetectionModel, DetectorAdapter, _score_binary, load_jsonl


class DetectorAdapterV2(DetectorAdapter):
    """Same as DetectorAdapter, forcing `attn_implementation='eager'` on ModernBERT for clean A100 stability."""

    def __init__(self, name: str, path_or_id: str) -> None:
        self.name = name
        self.path_or_id = path_or_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        low = path_or_id.lower()

        self.cfg = AutoConfig.from_pretrained(path_or_id)
        if hasattr(self.cfg, "reference_compile"):
            self.cfg.reference_compile = False
        self.tok = AutoTokenizer.from_pretrained(path_or_id, use_fast=True)
        mtype = str(getattr(self.cfg, "model_type", "")).lower()
        self.is_deberta = "deberta" in mtype

        if "desklib/ai-text-detector" in low:
            self.mode = "desklib_custom"
            self.model = DesklibAIDetectionModel.from_pretrained(path_or_id, config=self.cfg)
            self.native_max_len = 768
            self.ai_idx = 0
        else:
            self.mode = "seq_cls"
            load_kw: dict[str, Any] = {"config": self.cfg}
            if "modernbert" in mtype:
                load_kw["attn_implementation"] = "eager"
            self.model = AutoModelForSequenceClassification.from_pretrained(path_or_id, **load_kw)
            mpe = int(getattr(self.cfg, "max_position_embeddings", 512) or 512)
            self.native_max_len = 512 if mpe in (512, 514) else min(4096, mpe)
            id2l = {int(k): str(v).lower() for k, v in (self.cfg.id2label or {}).items()}
            self.ai_idx = None
            for k, v in id2l.items():
                if any(tok in v for tok in ("ai", "fake", "machine", "generated", "gpt", "bot")):
                    self.ai_idx = k
                    break
            if self.ai_idx is None:
                self.ai_idx = 0 if ("radar" in low or "openai-detector" in low) else 1
            print(f"[eval_v2] {name}: mode={self.mode}, id2label={id2l}, ai_idx={self.ai_idx}, max_len={self.native_max_len}", flush=True)

        self.model.to(self.device).eval()
        self.param_count = sum(p.numel() for p in self.model.parameters())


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
        "ood_humanizer_2026",
        "ood_frontier_2026",
        "ood_raid_unseen_models",
        "ood_raid_unseen_domains",
        "ood_raid_unseen_attacks",
        "ood_raid_long_docs",
        "ood_dmitva",
        "ood_esl_human",
        "id_mage_test",
    )
    suites = {s: load_jsonl(data_dir / f"test_{s}.jsonl") for s in suite_names}

    results: dict[str, Any] = {"version": "v2", "models": {}}
    for spec in args.models:
        name, path_or_id = spec.split("=", 1)
        print(f"\n[eval_v2] === Evaluating {name} ({path_or_id}) ===", flush=True)
        t0 = time.time()
        try:
            ad = DetectorAdapterV2(name, path_or_id)
            entry: dict[str, Any] = {
                "params_m": round(ad.param_count / 1e6, 2),
                "native_max_length": ad.native_max_len,
                "mode": ad.mode,
                "suites": {},
            }
            cal_path = Path(path_or_id) / "calibration.json"
            cal_info = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else None
            val_thr_5fpr = float(cal_info["thr_5fpr_val"]) if (cal_info and "thr_5fpr_val" in cal_info) else None
            cal_temp = float(cal_info["temperature"]) if (cal_info and "temperature" in cal_info) else None
            entry["calibration"] = cal_info

            thr_ref = 0.5
            cached_esl_p: np.ndarray | None = None
            cached_hum_rows: list[dict[str, Any]] | None = None
            cached_hum_p: np.ndarray | None = None
            for sname in suite_names:
                rows = suites.get(sname) or []
                if not rows:
                    continue
                p = ad.predict([r["text"] for r in rows], batch_size=16, max_length=2048)
                y = np.array([r["label"] for r in rows], dtype=np.int32)
                if sname == "ood_humanizer_2026":
                    cached_hum_rows = rows
                    cached_hum_p = p
                if sname == "ood_esl_human":
                    cached_esl_p = p
                    esl_d: dict[str, Any] = {
                        "n": int(len(rows)),
                        "fpr_at_050": round(float((p >= 0.5).mean()), 4),
                        "fpr_at_ref_5fpr_thr": round(float((p >= thr_ref).mean()), 4),
                        "ref_thr_used": round(float(thr_ref), 4),
                        "mean_p_ai": round(float(p.mean()), 4),
                    }
                    if val_thr_5fpr is not None:
                        esl_d["fpr_at_val_5fpr_thr"] = round(float((p >= val_thr_5fpr).mean()), 4)
                        esl_d["val_5fpr_thr_used"] = round(val_thr_5fpr, 4)
                    entry["suites"][sname] = esl_d
                    if cached_hum_rows is not None and cached_hum_p is not None:
                        ai_hum_m = np.array([r.get("label") == 1 and r.get("attack", "none") == "llm_humanizer_paraphrase" for r in cached_hum_rows])
                        ai_all_m = np.array([r.get("label") == 1 for r in cached_hum_rows])
                        if ai_hum_m.any():
                            p_comb = np.concatenate([cached_hum_p[ai_hum_m], cached_esl_p])
                            y_comb = np.concatenate([np.ones(int(ai_hum_m.sum()), dtype=np.int32), np.zeros(len(cached_esl_p), dtype=np.int32)])
                            entry["suites"]["ood_humanized_ai_vs_esl_ielts"] = _score_binary(y_comb, p_comb)
                        if ai_all_m.any():
                            p_comb2 = np.concatenate([cached_hum_p[ai_all_m], cached_esl_p])
                            y_comb2 = np.concatenate([np.ones(int(ai_all_m.sum()), dtype=np.int32), np.zeros(len(cached_esl_p), dtype=np.int32)])
                            entry["suites"]["ood_phi4_all_vs_esl_ielts"] = _score_binary(y_comb2, p_comb2)
                else:
                    sc = _score_binary(y, p)
                    if cal_temp is not None and cal_temp > 0:
                        eps = 1e-6
                        pc = np.clip(p, eps, 1.0 - eps)
                        z = np.log(pc / (1.0 - pc))
                        p_cal = 1.0 / (1.0 + np.exp(-np.clip(z / cal_temp, -40.0, 40.0)))
                        sc_cal = _score_binary(y, p_cal)
                        sc["cal_ece"] = sc_cal["ece"]
                        sc["cal_brier"] = sc_cal["brier"]
                    entry["suites"][sname] = sc
                    if sname == "ood_raid_unseen_models" and sc.get("thr_5fpr") is not None:
                        thr_ref = float(sc["thr_5fpr"])

                    if sname == "ood_humanizer_2026":
                        clean_m = np.array([r.get("label") == 0 or r.get("attack", "none") == "none" for r in rows])
                        hum_m = np.array([r.get("label") == 0 or r.get("attack", "none") == "llm_humanizer_paraphrase" for r in rows])
                        entry["suites"]["ood_humanizer_2026_clean"] = _score_binary(y[clean_m], p[clean_m])
                        entry["suites"]["ood_humanizer_2026_humanized"] = _score_binary(y[hum_m], p[hum_m])

                    if sname == "ood_frontier_2026":
                        clean_m = np.array([r.get("attack", "none") == "none" for r in rows])
                        adv_m = np.array([r.get("label") == 0 or r.get("attack", "none") != "none" for r in rows])
                        entry["suites"]["ood_frontier_2026_clean"] = _score_binary(y[clean_m], p[clean_m])
                        entry["suites"]["ood_frontier_2026_adv"] = _score_binary(y[adv_m], p[adv_m])
                        flat_txts = [" ".join(r["text"].split()) for r in rows]
                        p_flat = ad.predict(flat_txts, batch_size=16, max_length=2048)
                        entry["suites"]["ood_frontier_2026_flat"] = _score_binary(y, p_flat)
                        gens = sorted({str(r.get("generator") or r.get("model") or "") for r in rows if r.get("label") == 1 and (r.get("generator") or r.get("model"))})
                        for gen in gens:
                            gm_all = np.array([r.get("label") == 0 or ((r.get("generator") or r.get("model")) == gen) for r in rows])
                            gm_cln = np.array([r.get("label") == 0 or ((r.get("generator") or r.get("model")) == gen and r.get("attack", "none") == "none") for r in rows])
                            if int((y[gm_all] == 1).sum()) >= 20:
                                entry["suites"][f"ood_frontier_2026_{gen}_all"] = _score_binary(y[gm_all], p[gm_all])
                            if int((y[gm_cln] == 1).sum()) >= 20:
                                entry["suites"][f"ood_frontier_2026_{gen}_clean"] = _score_binary(y[gm_cln], p[gm_cln])
                        hum_rows = [r["text"] for r in rows if r.get("label") == 0]
                        ai_clean_rows = [r["text"] for r in rows if r.get("label") == 1 and r.get("attack", "none") == "none"]
                        if len(hum_rows) >= 600 and len(ai_clean_rows) >= 200:
                            lc_txts, lc_y = [], []
                            for idx_lc in range(200):
                                pfx = "\n\n".join(hum_rows[(idx_lc * 3 + k) % 400] for k in range(3))
                                h_tail = hum_rows[400 + (idx_lc % (len(hum_rows) - 400))]
                                a_tail = ai_clean_rows[idx_lc % len(ai_clean_rows)]
                                lc_txts.append(pfx + "\n\n" + h_tail)
                                lc_y.append(0)
                                lc_txts.append(pfx + "\n\n" + a_tail)
                                lc_y.append(1)
                            p_lc = ad.predict(lc_txts, batch_size=8, max_length=2048)
                            entry["suites"]["ood_long_context_tail_stress"] = _score_binary(np.array(lc_y, dtype=np.int32), p_lc)

            entry["gpu_latency_64"] = ad.bench_gpu_latency(64, n_runs=20)
            entry["gpu_latency_512"] = ad.bench_gpu_latency(512, n_runs=20)
            entry["gpu_latency_2048"] = ad.bench_gpu_latency(2048, n_runs=20)
            entry["source"] = path_or_id
            entry["eval_sec"] = round(time.time() - t0, 1)
            results["models"][name] = entry
            ad.close()
        except Exception as e:
            print(f"[eval_v2][ERROR] {name}: {e}", flush=True)
            results["models"][name] = {"error": repr(e), "source": path_or_id}

    Path(args.out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[eval_v2] Saved report -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
