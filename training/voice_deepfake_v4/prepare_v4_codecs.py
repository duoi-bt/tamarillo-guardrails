#!/usr/bin/env python3
"""Prepare deterministic real-ffmpeg codec splits for Tamarillo/voice-deepfake-guard v4:
  1. `val_codec_v4.jsonl`: Held-out codec validation split (6 real codecs x 200 clips = 1,200 clips)
     generated strictly from `val.jsonl` (zero train leakage), fixing the Xenoah/Muse #065 0-codec val bug.
  2. `train_extra_lowbitrate_v4.jsonl`: Extra low-bitrate training clips (`opus_12k`, `mp3_32k`, `opus_8k`)
     generated strictly from clean `train.jsonl` clips to eliminate Opus 12k / MP3 32k EER degradation.
  3. `ood_kokoro_balanced800.jsonl`: Exact 400 fake + 400 real balanced Kokoro-82M OOD split matching
     published `Tamarillo/voice-deepfake-codecs-2026` `ood_kokoro_test` parquet 1:1.
  4. Real-ffmpeg codec stress tests on `ood_kokoro_balanced800` (`opus_12k`, `mp3_32k`, `mulaw_8k`).
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import soundfile as sf

SR = 16000

CODEC_SPECS: dict[str, tuple[str, list[str]]] = {
    "mulaw_8k": (".wav", ["-af", "highpass=f=300,lowpass=f=3400", "-ar", "8000", "-ac", "1", "-c:a", "pcm_mulaw"]),
    "alaw_8k": (".wav", ["-af", "highpass=f=300,lowpass=f=3400", "-ar", "8000", "-ac", "1", "-c:a", "pcm_alaw"]),
    "opus_8k": (".ogg", ["-ar", "16000", "-ac", "1", "-c:a", "libopus", "-b:a", "8k", "-vbr", "off"]),
    "opus_12k": (".ogg", ["-ar", "16000", "-ac", "1", "-c:a", "libopus", "-b:a", "12k", "-vbr", "off"]),
    "mp3_32k": (".mp3", ["-ar", "16000", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "32k"]),
    "aac_32k": (".m4a", ["-ar", "16000", "-ac", "1", "-c:a", "aac", "-b:a", "32k"]),
    "g722": (".g722", ["-ar", "16000", "-ac", "1", "-c:a", "g722"]),
}


def transcode_one(src_path: Path, dst_path: Path, codec: str) -> bool:
    ext, enc_args = CODEC_SPECS[codec]
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
        mid = Path(tf.name)
    try:
        r1 = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src_path), *enc_args, str(mid)],
            capture_output=True,
            timeout=30,
        )
        if r1.returncode != 0:
            raise RuntimeError(f"ffmpeg encode {codec} failed: {r1.stderr.decode(errors='ignore')}")
        r2 = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mid), "-ar", str(SR), "-ac", "1", "-c:a", "flac", str(dst_path)],
            capture_output=True,
            timeout=30,
        )
        if r2.returncode != 0:
            raise RuntimeError(f"ffmpeg decode {codec} failed: {r2.stderr.decode(errors='ignore')}")
        w, sr = sf.read(str(dst_path), dtype="float32")
        if sr != SR or len(w) < int(0.1 * SR):
            raise RuntimeError(f"Invalid transcoded audio: sr={sr}, len={len(w)}")
        return True
    finally:
        mid.unlink(missing_ok=True)


def run_batch(tasks: list[tuple[dict[str, Any], Path, Path, str]], workers: int = 16) -> list[dict[str, Any]]:
    def _work(item: tuple[dict[str, Any], Path, Path, str]) -> dict[str, Any]:
        row, src_p, dst_p, codec = item
        transcode_one(src_p, dst_p, codec)
        return row

    out = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_work, tasks):
            out.append(res)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="/tmp/audio_cache_v2")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ddir = Path(args.data_dir)
    rng = random.Random(args.seed)

    # 1. Held-out codec validation split strictly from val.jsonl
    val_rows = [json.loads(l) for l in (ddir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_fakes = [r for r in val_rows if int(r["label"]) == 0]
    val_reals = [r for r in val_rows if int(r["label"]) == 1]
    rng.shuffle(val_fakes)
    rng.shuffle(val_reals)

    val_codecs = ["mulaw_8k", "alaw_8k", "opus_12k", "mp3_32k", "aac_32k", "g722"]
    val_tasks = []
    for ci, codec in enumerate(val_codecs):
        # 100 fake + 100 real per codec = 1,200 held-out codec val clips (distinct clean val clips per codec where possible)
        sub_f = val_fakes[(ci * 100) % len(val_fakes) : (ci * 100) % len(val_fakes) + 100]
        if len(sub_f) < 100:
            sub_f = sub_f + val_fakes[: 100 - len(sub_f)]
        sub_r = val_reals[(ci * 100) % len(val_reals) : (ci * 100) % len(val_reals) + 100]
        if len(sub_r) < 100:
            sub_r = sub_r + val_reals[: 100 - len(sub_r)]
        for idx, r in enumerate(sub_f + sub_r):
            src_p = Path(r["path"]) if "path" in r else (ddir / r["rel_path"])
            rel = f"val_codec_v4/{codec}_{idx:04d}.flac"
            dst_p = ddir / rel
            new_r = dict(r)
            new_r.pop("path", None)
            new_r["rel_path"] = rel
            new_r["codec"] = codec
            val_tasks.append((new_r, src_p, dst_p, codec))

    val_codec_rows = run_batch(val_tasks, workers=args.workers)
    assert len(val_codec_rows) == 1200, f"Expected 1200 val codec rows, got {len(val_codec_rows)}"
    (ddir / "val_codec_v4.jsonl").write_text("\n".join(json.dumps(r) for r in val_codec_rows) + "\n", encoding="utf-8")
    print(f"[prep-v4] Wrote val_codec_v4.jsonl: {len(val_codec_rows)} rows | codecs={dict(Counter(r['codec'] for r in val_codec_rows))}", flush=True)

    # 2. Extra low-bitrate training clips strictly from clean train.jsonl
    train_rows = [json.loads(l) for l in (ddir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    clean_train = [r for r in train_rows if str(r.get("codec", "clean")) == "clean"]
    tr_fakes = [r for r in clean_train if int(r["label"]) == 0]
    tr_reals = [r for r in clean_train if int(r["label"]) == 1]
    rng.shuffle(tr_fakes)
    rng.shuffle(tr_reals)

    tr_codecs = ["opus_12k", "mp3_32k", "opus_8k"]
    tr_tasks = []
    for ci, codec in enumerate(tr_codecs):
        # 600 fake + 600 real per low-bitrate codec = +3,600 clips
        sub_f = tr_fakes[ci * 600 : (ci + 1) * 600]
        sub_r = tr_reals[ci * 600 : (ci + 1) * 600]
        for idx, r in enumerate(sub_f + sub_r):
            src_p = Path(r["path"]) if "path" in r else (ddir / r["rel_path"])
            rel = f"train_lowbr_v4/{codec}_{idx:04d}.flac"
            dst_p = ddir / rel
            new_r = dict(r)
            new_r.pop("path", None)
            new_r["rel_path"] = rel
            new_r["codec"] = codec
            tr_tasks.append((new_r, src_p, dst_p, codec))

    tr_extra_rows = run_batch(tr_tasks, workers=args.workers)
    (ddir / "train_extra_lowbitrate_v4.jsonl").write_text("\n".join(json.dumps(r) for r in tr_extra_rows) + "\n", encoding="utf-8")
    print(f"[prep-v4] Wrote train_extra_lowbitrate_v4.jsonl: {len(tr_extra_rows)} rows | codecs={dict(Counter(r['codec'] for r in tr_extra_rows))}", flush=True)

    # 3. Exact 800-clip balanced Kokoro OOD split matching published Tamarillo/voice-deepfake-codecs-2026 parquet
    kokoro_rows = [json.loads(l) for l in (ddir / "ood_kokoro_2026.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    k_fake = [r for r in kokoro_rows if int(r["label"]) == 0][:400]
    k_real = [r for r in kokoro_rows if int(r["label"]) == 1][:400]
    assert len(k_fake) == 400 and len(k_real) == 400, f"Unexpected Kokoro counts: fake={len(k_fake)}, real={len(k_real)}"
    k_bal = k_fake + k_real
    (ddir / "ood_kokoro_balanced800.jsonl").write_text("\n".join(json.dumps(r) for r in k_bal) + "\n", encoding="utf-8")
    print(f"[prep-v4] Wrote ood_kokoro_balanced800.jsonl: n={len(k_bal)} (400 fake + 400 real)", flush=True)

    # 4. Real-ffmpeg codec stress versions of ood_kokoro_balanced800 (matching Xenoah/Muse #065 probes!)
    for codec in ("opus_12k", "mp3_32k", "mulaw_8k"):
        st_tasks = []
        for idx, r in enumerate(k_bal):
            src_p = Path(r["path"]) if "path" in r else (ddir / r["rel_path"])
            rel = f"ood_kokoro_{codec}/{idx:04d}.flac"
            dst_p = ddir / rel
            new_r = dict(r)
            new_r.pop("path", None)
            new_r["rel_path"] = rel
            new_r["codec"] = codec
            st_tasks.append((new_r, src_p, dst_p, codec))
        st_rows = run_batch(st_tasks, workers=args.workers)
        (ddir / f"ood_kokoro_{codec}.jsonl").write_text("\n".join(json.dumps(r) for r in st_rows) + "\n", encoding="utf-8")
        print(f"[prep-v4] Wrote ood_kokoro_{codec}.jsonl: n={len(st_rows)}", flush=True)


if __name__ == "__main__":
    main()
