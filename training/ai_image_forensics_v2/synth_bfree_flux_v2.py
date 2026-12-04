"""Family #12 v2 Step 1: Synthesize Tamarillo/ai-image-forensics-bfree-2026 (10th Open Apache-2.0 Dataset)
& v2 training archive ($OUTPUT_DIR/bfree_flux_v2.tar) on strictly commercial COCO-2017 train2017 photos
(license in {4, 7, 8}: CC-BY-2.0 / Public Domain, disjoint from v1's matched_2026_pairs.tar image_ids!).

100% OpenFake- & Synthbuster-Disjoint Apache-2.0 / MIT Sources:
  Part A — B-Free (CVPR 2025) Multi-VAE Self-Conditioned Reconstructions (6,000 real -> VAE pairs, ZERO semantic bias!):
    1. unsloth/FLUX.1-schnell (subfolder='vae', 16-ch AutoencoderKL, Apache-2.0)             : 2,400 pairs
    2. mit-han-lab/dc-ae-f32c32-sana-1.1-diffusers (32-ch AutoencoderDC, MIT)                : 1,400 pairs
    3. Alpha-VLLM/Lumina-Image-2.0 (subfolder='vae', 16-ch AutoencoderKL, Apache-2.0)        : 1,200 pairs
    4. madebyollin/sdxl-vae-fp16-fix (4-ch AutoencoderKL, MIT)                               : 1,000 pairs
  Part B — Full-Diffusion 1:1 Caption- & Aspect-Matched Apache-2.0 Rectified-Flow DiT Fakes (2,400 pairs):
    5. unsloth/FLUX.1-schnell (4-step 16-ch DiT, Apache-2.0, TRAIN)                          : 1,800 pairs
    6. shuttleai/shuttle-3-diffusion (4-step 16-ch DiT, Apache-2.0, CROSS-GEN OOD TEST ONLY) :   600 pairs

Outputs:
  1. $OUTPUT_DIR/bfree_flux_v2.tar             (for v2 model training & OOD Shuttle-3 eval)
  2. $OUTPUT_DIR/hf_dataset_parquet/           (compact Parquet shards with embedded JPEG bytes for HF Hub!)
  3. $OUTPUT_DIR/synth_v2_summary.json
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
import random
import shutil
import tarfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from diffusers import AutoencoderDC, AutoencoderKL, FluxPipeline
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
COMMERCIAL_COCO_LICENSES = {4, 7, 8}

STYLE_PREFIXES = [
    "",
    "",
    "",
    "",
    "",
    "candid smartphone photograph of ",
    "natural daylight photo, ",
    "casual handheld camera shot of ",
    "documentary photograph of ",
    "slightly grainy film photo of ",
]


def _bucket_for_aspect(w: int, h: int) -> tuple[str, int, int]:
    ratio = w / max(h, 1)
    if ratio >= 1.18:
        return "land", 768, 512
    if ratio <= 0.85:
        return "port", 512, 768
    return "sq", 640, 640


def _decode_pil_bytes(val: Any) -> Image.Image | None:
    if isinstance(val, Image.Image):
        return val
    if isinstance(val, dict) and val.get("bytes"):
        return Image.open(io.BytesIO(val["bytes"]))
    if isinstance(val, (bytes, bytearray)):
        return Image.open(io.BytesIO(val))
    return None


def load_excluded_coco_ids(prev_tar: str) -> set[int]:
    if not prev_tar or not Path(prev_tar).exists():
        return set()
    ids: set[int] = set()
    with tarfile.open(prev_tar, "r") as tf:
        f = tf.extractfile("manifest.jsonl")
        if f is not None:
            for line in f.read().decode("utf-8").splitlines():
                if line.strip():
                    ids.add(int(json.loads(line)["image_id"]))
    print(f"[exclude] Loaded {len(ids)} COCO image_ids from {prev_tar} to guarantee strict disjointness", flush=True)
    return ids


def collect_commercial_coco(work_dir: Path, n_total: int, exclude_ids: set[int], seed: int = 2026) -> list[dict[str, Any]]:
    t0 = time.time()
    repo = "srishti-kaushik/COCO-2017"
    cap_pq = hf_hub_download(repo_id=repo, filename="data/captions/train2017/train2017.parquet", repo_type="dataset")
    tbl = pq.read_table(cap_pq, columns=["image_id", "license", "width", "height", "captions"])
    cap_map: dict[int, dict[str, Any]] = {}
    for row in tbl.to_pylist():
        iid = int(row["image_id"])
        if iid in exclude_ids:
            continue
        lic = int(row.get("license", -1))
        if lic not in COMMERCIAL_COCO_LICENSES:
            continue
        caps = row.get("captions") or []
        if not caps:
            continue
        first_cap = caps[0]["caption"] if isinstance(caps[0], dict) else str(caps[0])
        first_cap = " ".join(first_cap.strip().split())
        if len(first_cap) < 12:
            continue
        w, h = int(row.get("width", 640)), int(row.get("height", 480))
        cap_map[iid] = {"image_id": iid, "license": lic, "width": w, "height": h, "caption": first_cap}

    all_ids = list(cap_map.keys())
    rng = random.Random(seed)
    rng.shuffle(all_ids)
    target_ids = set(all_ids[: int(n_total * 1.25)])
    print(f"[coco] Found {len(cap_map)} disjoint commercial captions; targeting {len(target_ids)} IDs ({time.time()-t0:.1f}s)...", flush=True)

    api = HfApi()
    img_shards = sorted(f for f in api.list_repo_files(repo, repo_type="dataset") if f.startswith("data/images/train2017/") and f.endswith(".parquet"))
    rng.shuffle(img_shards)

    real_dir = work_dir / "real_coco"
    real_dir.mkdir(parents=True, exist_ok=True)
    matched: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    for sh in img_shards:
        local_pq = hf_hub_download(repo_id=repo, filename=sh, repo_type="dataset")
        blob = Path(os.path.realpath(local_pq))
        try:
            pf = pq.ParquetFile(local_pq)
            for batch in pf.iter_batches(batch_size=256, columns=["image_id", "image"]):
                d = batch.to_pydict()
                for iid_raw, img_raw in zip(d["image_id"], d["image"]):
                    iid = int(iid_raw)
                    if iid not in target_ids or iid in seen_ids:
                        continue
                    im = _decode_pil_bytes(img_raw)
                    if im is None:
                        continue
                    try:
                        rgb = im.convert("RGB")
                        if min(rgb.size) < 256:
                            continue
                        w, h = rgb.size
                        # Resize cleanly to multiple of 32px in [512, 768] so real & VAE reconstruction have exact pixel geometry!
                        _, tw, th = _bucket_for_aspect(w, h)
                        rgb_fit = rgb.resize((tw, th), Image.Resampling.LANCZOS)
                        rel = f"real_coco/coco_{iid}.jpg"
                        rgb_fit.save(work_dir / rel, format="JPEG", quality=95)
                        info = cap_map[iid]
                        matched.append({
                            "image_id": iid,
                            "coco_license": info["license"],
                            "caption": info["caption"],
                            "real_rel": rel,
                            "width": tw,
                            "height": th,
                        })
                        seen_ids.add(iid)
                        if len(matched) >= n_total:
                            break
                    except Exception:
                        continue
                if len(matched) >= n_total:
                    break
        finally:
            try:
                Path(local_pq).unlink(missing_ok=True)
                blob.unlink(missing_ok=True)
            except Exception:
                pass
        if len(matched) >= n_total:
            break

    print(f"[coco] Collected {len(matched)} disjoint commercial real photos in {time.time()-t0:.1f}s", flush=True)
    return matched


def run_bfree_vae_reconstructions(
    work_dir: Path,
    items: list[dict[str, Any]],
    gen_name: str,
    repo_id: str,
    subfolder: str | None,
    is_dc: bool,
    device: torch.device,
    batch_size: int = 8,
) -> list[dict[str, Any]]:
    """B-Free (CVPR 2025) self-conditioned VAE reconstruction of real photos."""
    t0 = time.time()
    print(f"\n[bfree-vae] {gen_name} ({repo_id} subfolder={subfolder}) | n={len(items)}...", flush=True)
    cls = AutoencoderDC if is_dc else AutoencoderKL
    kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16}
    if subfolder:
        kwargs["subfolder"] = subfolder
    vae = cls.from_pretrained(repo_id, **kwargs).to(device).eval()

    # Group by (width, height) so we can batch cleanly at full native pixel geometry!
    by_shape: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for it in items:
        by_shape.setdefault((it["width"], it["height"]), []).append(it)

    out_sub = work_dir / f"fake_{gen_name}"
    out_sub.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    with torch.no_grad():
        for (tw, th), grp in sorted(by_shape.items()):
            for i in range(0, len(grp), batch_size):
                chunk = grp[i : i + batch_size]
                arrs = []
                for it in chunk:
                    im = Image.open(work_dir / it["real_rel"]).convert("RGB")
                    if im.size != (tw, th):
                        im = im.resize((tw, th), Image.Resampling.LANCZOS)
                    a = (np.asarray(im, dtype=np.float32) / 127.5) - 1.0
                    arrs.append(np.transpose(a, (2, 0, 1)))
                x = torch.from_numpy(np.stack(arrs, axis=0)).to(device=device, dtype=torch.bfloat16)
                enc = vae.encode(x)
                z = enc.latent_dist.sample() if hasattr(enc, "latent_dist") else enc.latent
                dec = vae.decode(z)
                rec_t = dec.sample if hasattr(dec, "sample") else dec[0]
                rec_np = ((rec_t.float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
                for it, rimg in zip(chunk, rec_np):
                    rel = f"fake_{gen_name}/{gen_name}_{it['image_id']}.jpg"
                    Image.fromarray(rimg).save(work_dir / rel, format="JPEG", quality=95)
                    records.append({
                        **it,
                        "generator": gen_name,
                        "model_id": repo_id,
                        "synthesis_kind": "bfree_vae_reconstruction",
                        "split": "train",
                        "fake_rel": rel,
                    })
                if len(records) % 400 < batch_size:
                    print(f"  [{gen_name}] {len(records)}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)

    del vae
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[bfree-vae] {gen_name} DONE: {len(records)} pairs in {time.time()-t0:.1f}s", flush=True)
    return records


def run_flux_generator(
    work_dir: Path,
    items: list[dict[str, Any]],
    gen_name: str,
    repo_id: str,
    split_name: str,
    batch_size: int = 4,
    num_steps: int = 4,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    t0 = time.time()
    device = torch.device("cuda")
    print(f"\n[flux-gen] {gen_name} ({repo_id}) | n={len(items)} split={split_name} bs={batch_size} steps={num_steps} (zero-offload pre-encoded prompts)...", flush=True)
    pipe = FluxPipeline.from_pretrained(repo_id, torch_dtype=torch.bfloat16)
    pipe.set_progress_bar_config(disable=True)

    # 1. Pre-encode ALL prompts on GPU with CLIP-L + T5-XXL (~15s), then free text encoders completely!
    rng = random.Random(seed)
    prompts_all = [rng.choice(STYLE_PREFIXES) + it["caption"] for it in items]
    pipe.text_encoder.to(device)
    pipe.text_encoder_2.to(device)
    pe_list: list[torch.Tensor] = []
    ppe_list: list[torch.Tensor] = []
    with torch.no_grad():
        for i in range(0, len(prompts_all), 32):
            sub = prompts_all[i : i + 32]
            pe, ppe, _ = pipe.encode_prompt(
                prompt=sub,
                prompt_2=sub,
                device=device,
                max_sequence_length=256,
            )
            pe_list.append(pe.cpu())
            ppe_list.append(ppe.cpu())
    pe_all = torch.cat(pe_list, dim=0)
    ppe_all = torch.cat(ppe_list, dim=0)
    del pe_list, ppe_list
    pipe.text_encoder.to("cpu")
    pipe.text_encoder_2.to("cpu")
    del pipe.text_encoder, pipe.text_encoder_2
    pipe.text_encoder = None
    pipe.text_encoder_2 = None
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  [{gen_name}] Pre-encoded {len(prompts_all)} prompts in {time.time()-t0:.1f}s; moving transformer+VAE permanently to CUDA...", flush=True)

    # 2. Keep transformer (~24GB) + VAE (~0.2GB) permanently resident on A100-40GB -> ~10x faster than CPU offload!
    pipe.transformer.to(device)
    pipe.vae.to(device)

    by_shape: dict[tuple[int, int], list[int]] = {}
    for idx, it in enumerate(items):
        by_shape.setdefault((it["width"], it["height"]), []).append(idx)

    out_sub = work_dir / f"fake_{gen_name}"
    out_sub.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    t_gen = time.time()

    with torch.no_grad():
        for (tw, th), idx_grp in sorted(by_shape.items()):
            for i in range(0, len(idx_grp), batch_size):
                c_idx = idx_grp[i : i + batch_size]
                pe_b = pe_all[c_idx].to(device=device, dtype=torch.bfloat16)
                ppe_b = ppe_all[c_idx].to(device=device, dtype=torch.bfloat16)
                gens = [torch.Generator(device=device).manual_seed(seed + int(items[j]["image_id"])) for j in c_idx]
                out = pipe(
                    prompt_embeds=pe_b,
                    pooled_prompt_embeds=ppe_b,
                    width=tw,
                    height=th,
                    num_inference_steps=num_steps,
                    guidance_scale=0.0,
                    generator=gens,
                ).images
                for j, img in zip(c_idx, out):
                    it = items[j]
                    rel = f"fake_{gen_name}/{gen_name}_{it['image_id']}.jpg"
                    img.convert("RGB").save(work_dir / rel, format="JPEG", quality=95)
                    records.append({
                        **it,
                        "prompt_used": prompts_all[j],
                        "generator": gen_name,
                        "model_id": repo_id,
                        "synthesis_kind": "full_diffusion_t2i",
                        "split": split_name,
                        "fake_rel": rel,
                    })
                if len(records) % 100 < batch_size or len(records) == len(items):
                    elapsed = time.time() - t_gen
                    rate = len(records) / max(elapsed, 1e-3)
                    print(f"  [{gen_name}] {len(records)}/{len(items)} ({rate:.2f} img/s, gen_elapsed={elapsed/60:.1f}m)", flush=True)

    del pipe, pe_all, ppe_all
    gc.collect()
    torch.cuda.empty_cache()
    hf_hub = Path(os.environ.get("HF_HOME", "/tmp/hf")) / "hub"
    slug = "models--" + repo_id.replace("/", "--")
    shutil.rmtree(hf_hub / slug, ignore_errors=True)
    print(f"[flux-gen] {gen_name} DONE: {len(records)} pairs in {(time.time()-t0)/60:.1f}m", flush=True)
    return records


def export_hf_parquet(work_dir: Path, manifest: list[dict[str, Any]], out_pq_dir: Path) -> dict[str, int]:
    """Export compact HF-Datasets-compatible Parquet files with embedded JPEG bytes (image column as struct{bytes,path})."""
    out_pq_dir.mkdir(parents=True, exist_ok=True)
    img_struct = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    schema = pa.schema([
        ("image", img_struct),
        ("label", pa.int64()),
        ("label_text", pa.string()),
        ("pair_id", pa.int64()),
        ("generator", pa.string()),
        ("model_id", pa.string()),
        ("synthesis_kind", pa.string()),
        ("coco_license", pa.int64()),
        ("width", pa.int64()),
        ("height", pa.int64()),
        ("caption", pa.string()),
    ])

    def _write_split(split_rows: list[dict[str, Any]], prefix: str, shard_rows: int = 2000) -> int:
        expanded: list[dict[str, Any]] = []
        for r in split_rows:
            # 1:1 paired real + synthetic!
            rb = (work_dir / r["real_rel"]).read_bytes()
            fb = (work_dir / r["fake_rel"]).read_bytes()
            expanded.append({
                "image": {"bytes": rb, "path": Path(r["real_rel"]).name},
                "label": 1,
                "label_text": "human",
                "pair_id": int(r["image_id"]),
                "generator": "coco_real",
                "model_id": "MS-COCO-2017-Commercial",
                "synthesis_kind": "authentic_photo",
                "coco_license": int(r["coco_license"]),
                "width": int(r["width"]),
                "height": int(r["height"]),
                "caption": str(r["caption"]),
            })
            expanded.append({
                "image": {"bytes": fb, "path": Path(r["fake_rel"]).name},
                "label": 0,
                "label_text": "artificial",
                "pair_id": int(r["image_id"]),
                "generator": str(r["generator"]),
                "model_id": str(r["model_id"]),
                "synthesis_kind": str(r["synthesis_kind"]),
                "coco_license": int(r["coco_license"]),
                "width": int(r["width"]),
                "height": int(r["height"]),
                "caption": str(r["caption"]),
            })
        random.Random(2026).shuffle(expanded)
        n_shards = max(1, (len(expanded) + shard_rows - 1) // shard_rows)
        for si in range(n_shards):
            chunk = expanded[si * shard_rows : (si + 1) * shard_rows]
            tbl = pa.Table.from_pylist(chunk, schema=schema)
            pq.write_table(tbl, out_pq_dir / f"{prefix}-{si:05d}-of-{n_shards:05d}.parquet", compression="zstd")
        return len(expanded)

    tr = [r for r in manifest if r["split"] == "train"]
    te = [r for r in manifest if r["split"] == "ood_shuttle3_test"]
    counts = {
        "train_images": _write_split(tr, "train"),
        "ood_shuttle3_test_images": _write_split(te, "ood_shuttle3_test"),
    }
    print(f"[parquet] Exported {counts} to {out_pq_dir}", flush=True)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prev-tar", type=str, default="")
    ap.add_argument("--work-dir", type=str, default="/tmp/bfree_flux_work")
    ap.add_argument("--out-tar", type=str, required=True)
    ap.add_argument("--out-parquet-dir", type=str, required=True)
    ap.add_argument("--n-flux-vae", type=int, default=2400)
    ap.add_argument("--n-dcae-vae", type=int, default=1400)
    ap.add_argument("--n-lumina-vae", type=int, default=1200)
    ap.add_argument("--n-sdxl-vae", type=int, default=1000)
    ap.add_argument("--n-flux1-gen", type=int, default=1400)
    ap.add_argument("--n-shuttle3-ood", type=int, default=400)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda")
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    n_total = args.n_flux_vae + args.n_dcae_vae + args.n_lumina_vae + args.n_sdxl_vae + args.n_flux1_gen + args.n_shuttle3_ood
    excl = load_excluded_coco_ids(args.prev_tar)
    pool = collect_commercial_coco(work, n_total=n_total, exclude_ids=excl, seed=2026)
    assert len(pool) >= n_total, f"Only collected {len(pool)}/{n_total} disjoint commercial COCO images!"

    c = 0
    s_flux_vae = pool[c : c + args.n_flux_vae]; c += args.n_flux_vae
    s_dcae_vae = pool[c : c + args.n_dcae_vae]; c += args.n_dcae_vae
    s_lum_vae = pool[c : c + args.n_lumina_vae]; c += args.n_lumina_vae
    s_sdxl_vae = pool[c : c + args.n_sdxl_vae]; c += args.n_sdxl_vae
    s_flux_gen = pool[c : c + args.n_flux1_gen]; c += args.n_flux1_gen
    s_shut_ood = pool[c : c + args.n_shuttle3_ood]; c += args.n_shuttle3_ood

    manifest: list[dict[str, Any]] = []
    manifest.extend(run_bfree_vae_reconstructions(work, s_flux_vae, "bfree_flux1_vae", "unsloth/FLUX.1-schnell", "vae", False, device))
    manifest.extend(run_bfree_vae_reconstructions(work, s_dcae_vae, "bfree_dcae32", "mit-han-lab/dc-ae-f32c32-sana-1.1-diffusers", None, True, device))
    manifest.extend(run_bfree_vae_reconstructions(work, s_lum_vae, "bfree_lumina_vae", "Alpha-VLLM/Lumina-Image-2.0", "vae", False, device))
    manifest.extend(run_bfree_vae_reconstructions(work, s_sdxl_vae, "bfree_sdxl_vae", "madebyollin/sdxl-vae-fp16-fix", None, False, device))
    manifest.extend(run_flux_generator(work, s_flux_gen, "flux1_schnell", "unsloth/FLUX.1-schnell", "train", batch_size=4, num_steps=4, seed=2026))
    manifest.extend(run_flux_generator(work, s_shut_ood, "shuttle3_ood", "shuttleai/shuttle-3-diffusion", "ood_shuttle3_test", batch_size=4, num_steps=4, seed=3026))

    man_p = work / "manifest.jsonl"
    man_p.write_text("\n".join(json.dumps(r) for r in manifest) + "\n", encoding="utf-8")

    # Package tar archive for fast v2 training
    out_tar = Path(args.out_tar)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n[tar] Archiving {len(manifest)} pairs to {out_tar}...", flush=True)
    with tarfile.open(out_tar, "w") as tf:
        tf.add(man_p, arcname="manifest.jsonl")
        seen_rel: set[str] = set()
        for r in manifest:
            for k in ("real_rel", "fake_rel"):
                rel = r[k]
                if rel not in seen_rel:
                    tf.add(work / rel, arcname=rel)
                    seen_rel.add(rel)

    pq_counts = export_hf_parquet(work, manifest, Path(args.out_parquet_dir))
    summary = {
        "n_pairs": len(manifest),
        "by_generator": dict(Counter(r["generator"] for r in manifest)),
        "by_split": dict(Counter(r["split"] for r in manifest)),
        "by_kind": dict(Counter(r["synthesis_kind"] for r in manifest)),
        "parquet_counts": pq_counts,
        "tar_mb": round(out_tar.stat().st_size / 1e6, 2),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    (out_tar.parent / "synth_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] synth_bfree_flux_v2 complete: {json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
