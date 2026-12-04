"""Build ONE frozen shared v2 audio training/eval cache (`$OUTPUT_DIR/audio_cache_v2.tar`)
AND export our 11th Open Apache-2.0 Dataset (`Tamarillo/voice-deepfake-codecs-2026`) as Zstd Parquet shards!

Key v2 Forensic Data Upgrades over v1:
  1. ZERO silence-trimming train/eval mismatch: 50% untrimmed natural speech + 50% trimmed speech
     identically across real & fake (v1 trimmed 100% of train while OOD suites were untrimmed!).
  2. Drops mismatched `CFAD` on multilingual base (which caused v1 base to regress to 12.44% EER
     on zero-touch Chinese `DECRO_zh` vs small-en 2.38%!) and adds clean multilingual `Qwen3-TTS-1.7B`
     (EN/ZH/DE/FR) + `Bark-Small` (EnCodec) + existing `Qwen3-TTS-0.6B`/`Chatterbox-Turbo`/`ChatterboxVC`
     paired 1:1 with commercial-license real speech!
  3. Heavy 100% symmetric real `ffmpeg` telephony & VoIP codecs (`opus_8k`, `opus_12k`, `opus_16k`,
     `g722`, `mulaw_8k`, `alaw_8k`, `mp3_32k`, `aac_32k`) — 16,000 transcoded training clips!
  4. Identical frozen 6 Zero-Touch Public OOD Suites (seeds 101-105 + full garystafford n=1,866 + DECRO zh)
     PLUS strictly held-out cross-generator `ood_kokoro_2026` (`hexgrad/Kokoro-82M` vs disjoint LibriSpeech val).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import subprocess
import tarfile
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from datasets import Audio, load_dataset
from huggingface_hub import hf_hub_download

SR = 16000


def _to_16k_mono(arr: np.ndarray, sr: int, max_sec: float = 5.0, trim_sil: bool = False) -> np.ndarray | None:
    wav = np.asarray(arr, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1 if wav.shape[-1] <= 4 else 0)
    if sr != SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR).astype(np.float32)
    if trim_sil and len(wav) > SR:
        trimmed, _ = librosa.effects.trim(wav, top_db=30)
        if len(trimmed) >= int(0.8 * SR):
            wav = trimmed
    if len(wav) < int(0.8 * SR):
        return None
    if len(wav) > int(max_sec * SR):
        wav = wav[: int(max_sec * SR)]
    peak = float(np.abs(wav).max())
    if not np.isfinite(peak) or peak < 1e-4:
        return None
    return (wav / max(peak, 1e-4) * 0.92).astype(np.float32)


def _save_clip(wav: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), wav, SR, format="FLAC")


def _ffmpeg_transcode(src_flac: Path, dst_flac: Path, codec_name: str) -> bool:
    try:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            if codec_name == "opus_8k":
                mid = tdp / "mid.ogg"
                c1 = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src_flac), "-ac", "1", "-ar", "16000", "-c:a", "libopus", "-b:a", "8k", str(mid)]
            elif codec_name == "opus_12k":
                mid = tdp / "mid.ogg"
                c1 = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src_flac), "-ac", "1", "-ar", "16000", "-c:a", "libopus", "-b:a", "12k", str(mid)]
            elif codec_name == "opus_16k":
                mid = tdp / "mid.ogg"
                c1 = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src_flac), "-ac", "1", "-ar", "16000", "-c:a", "libopus", "-b:a", "16k", str(mid)]
            elif codec_name == "g722":
                mid = tdp / "mid.g722"
                c1 = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src_flac), "-ac", "1", "-ar", "16000", "-c:a", "g722", str(mid)]
            elif codec_name == "mulaw_8k":
                mid = tdp / "mid.wav"
                c1 = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src_flac), "-ac", "1", "-ar", "8000", "-af", "highpass=f=300,lowpass=f=3400", "-c:a", "pcm_mulaw", str(mid)]
            elif codec_name == "alaw_8k":
                mid = tdp / "mid.wav"
                c1 = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src_flac), "-ac", "1", "-ar", "8000", "-af", "highpass=f=300,lowpass=f=3400", "-c:a", "pcm_alaw", str(mid)]
            elif codec_name == "mp3_32k":
                mid = tdp / "mid.mp3"
                c1 = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src_flac), "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "32k", str(mid)]
            elif codec_name == "aac_32k":
                mid = tdp / "mid.m4a"
                c1 = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src_flac), "-ac", "1", "-ar", "16000", "-c:a", "aac", "-b:a", "32k", str(mid)]
            else:
                return False
            subprocess.run(c1, check=True, timeout=20)
            c2 = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mid), "-ac", "1", "-ar", "16000", str(dst_flac)]
            subprocess.run(c2, check=True, timeout=20)
            return dst_flac.exists() and dst_flac.stat().st_size > 200
    except Exception:
        return False


def _load_asv5_protocols(proto_tar_path: str) -> dict[str, tuple[str, int, str]]:
    mapping: dict[str, tuple[str, int, str]] = {}
    with tarfile.open(proto_tar_path, "r:*") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            name = m.name.lower()
            if not any(k in name for k in ("train", "dev")) or not name.endswith((".tsv", ".txt")):
                continue
            if "eval" in name:
                continue
            raw = tf.extractfile(m).read().decode("utf-8", errors="ignore")
            for line in raw.splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                if "bonafide" in parts:
                    lbl = 1
                elif "spoof" in parts:
                    lbl = 0
                else:
                    continue
                mapping[parts[1]] = (parts[0], lbl, parts[-2] if len(parts) >= 6 else "unknown")
    print(f"[asv5-proto] Parsed {len(mapping)} train/dev entries", flush=True)
    return mapping


def _extract_asv5_tar(
    tar_filename: str,
    proto_map: dict[str, tuple[str, int, str]],
    out_dir: Path,
    n_real: int,
    n_fake: int,
    tag: str,
    seed: int,
    root: Path,
) -> list[dict[str, Any]]:
    print(f"[asv5] Downloading jungjee/asvspoof5/{tar_filename}...", flush=True)
    local_tar = hf_hub_download(repo_id="jungjee/asvspoof5", filename=tar_filename, repo_type="dataset")
    out_dir.mkdir(parents=True, exist_ok=True)
    reals, fakes = [], []
    rng = random.Random(seed)
    with tarfile.open(local_tar, "r:*") as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".flac")]
        rng.shuffle(members)
        for m in members:
            if len(reals) >= n_real and len(fakes) >= n_fake:
                break
            info = proto_map.get(Path(m.name).stem)
            if info is None:
                continue
            spk, lbl, atk = info
            if (lbl == 1 and len(reals) >= n_real) or (lbl == 0 and len(fakes) >= n_fake):
                continue
            try:
                buf = tf.extractfile(m).read()
                arr, sr = sf.read(io.BytesIO(buf), dtype="float32")
                # 50% untrimmed / 50% trimmed symmetrically across real & fake!
                idx = len(reals) + len(fakes)
                wav = _to_16k_mono(arr, sr, max_sec=5.0, trim_sil=(idx % 2 == 0))
                if wav is None:
                    continue
            except Exception:
                continue
            fp = out_dir / f"{tag}_{idx:05d}.flac"
            _save_clip(wav, fp)
            rec = {
                "rel_path": str(fp.relative_to(root)),
                "label": lbl,
                "source": f"asvspoof5_{tag}",
                "group": f"asv5_{spk}",
                "attack": atk,
                "codec": "clean",
                "lang": "en",
                "dur_s": round(len(wav) / float(SR), 2),
            }
            (reals if lbl == 1 else fakes).append(rec)
    try:
        Path(local_tar).unlink(missing_ok=True)
    except Exception:
        pass
    print(f"  asvspoof5 {tag}: real={len(reals)}, fake={len(fakes)}", flush=True)
    return reals + fakes


def _stream_balanced_sasb(ds_name: str, out_dir: Path, n_per_class: int, seed: int, root: Path, mixed_trim: bool = False) -> list[dict[str, Any]]:
    print(f"[stream] {ds_name} (target {n_per_class}/class, mixed_trim={mixed_trim})...", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(ds_name, split="test", streaming=True)
    ds = ds.cast_column("audio", Audio(sampling_rate=SR)).shuffle(seed=seed, buffer_size=400)
    rows_real, rows_fake = [], []
    seen = 0
    for row in ds:
        seen += 1
        raw_lbl = row["label"]
        is_spoof = (raw_lbl == 1) if isinstance(raw_lbl, int) else (str(raw_lbl).lower() in ("spoof", "fake", "1"))
        target_lbl = 0 if is_spoof else 1
        if (target_lbl == 1 and len(rows_real) >= n_per_class) or (target_lbl == 0 and len(rows_fake) >= n_per_class):
            continue
        idx = len(rows_real) + len(rows_fake)
        try:
            au = row["audio"]
            wav = _to_16k_mono(au["array"], au["sampling_rate"], max_sec=5.0, trim_sil=(mixed_trim and idx % 2 == 0))
            if wav is None:
                continue
        except Exception:
            continue
        fp = out_dir / f"clip_{idx:05d}.flac"
        _save_clip(wav, fp)
        rec = {
            "rel_path": str(fp.relative_to(root)),
            "label": target_lbl,
            "source": ds_name,
            "orig_path": str(row.get("path", "")),
            "notes": str(row.get("notes", ""))[:200],
            "codec": "clean",
            "lang": "en",
            "dur_s": round(len(wav) / float(SR), 2),
        }
        (rows_real if target_lbl == 1 else rows_fake).append(rec)
        if len(rows_real) >= n_per_class and len(rows_fake) >= n_per_class:
            break
        if seen >= n_per_class * 45:
            break
    out = rows_real + rows_fake
    random.Random(seed).shuffle(out)
    print(f"  {ds_name}: real={len(rows_real)}, fake={len(rows_fake)} (scanned {seen})", flush=True)
    return out


def _export_hf_dataset_parquet(
    pub_train_rows: list[dict[str, Any]],
    pub_ood_rows: list[dict[str, Any]],
    root: Path,
    out_ds_dir: Path,
) -> dict[str, Any]:
    """Write 11th Open Apache-2.0 Dataset (Tamarillo/voice-deepfake-codecs-2026) as clean HF Parquet shards."""
    out_ds_dir.mkdir(parents=True, exist_ok=True)
    audio_struct = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    schema = pa.schema([
        ("id", pa.string()),
        ("audio", audio_struct),
        ("label", pa.int64()),
        ("label_text", pa.string()),
        ("generator", pa.string()),
        ("codec", pa.string()),
        ("language", pa.string()),
        ("duration_s", pa.float32()),
        ("source_license", pa.string()),
    ])

    def _write_split(rows: list[dict[str, Any]], split_name: str, shard_size: int = 1200) -> list[str]:
        files = []
        for s_idx in range(0, len(rows), shard_size):
            chunk = rows[s_idx : s_idx + shard_size]
            ids, audios, labels, ltxts, gens, codecs, langs, durs, lics = [], [], [], [], [], [], [], [], []
            for j, r in enumerate(chunk):
                fp = root / r["rel_path"]
                if not fp.exists():
                    continue
                raw = fp.read_bytes()
                ids.append(f"{split_name}_{s_idx + j:05d}")
                audios.append({"bytes": raw, "path": fp.name})
                lbl = int(r["label"])
                labels.append(lbl)
                ltxts.append("fake" if lbl == 0 else "real")
                gens.append(str(r.get("generator") or r.get("source", "unknown")))
                codecs.append(str(r.get("codec", "clean")))
                langs.append(str(r.get("lang", "en")))
                durs.append(float(r.get("dur_s", 3.0)))
                lics.append(str(r.get("license", "apache-2.0")))
            tbl = pa.Table.from_arrays(
                [
                    pa.array(ids, type=pa.string()),
                    pa.array(audios, type=audio_struct),
                    pa.array(labels, type=pa.int64()),
                    pa.array(ltxts, type=pa.string()),
                    pa.array(gens, type=pa.string()),
                    pa.array(codecs, type=pa.string()),
                    pa.array(langs, type=pa.string()),
                    pa.array(durs, type=pa.float32()),
                    pa.array(lics, type=pa.string()),
                ],
                schema=schema,
            )
            shard_fn = f"{split_name}-{s_idx // shard_size:05d}.parquet"
            pq.write_table(tbl, out_ds_dir / shard_fn, compression="zstd")
            files.append(shard_fn)
        return files

    tr_files = _write_split(pub_train_rows, "train", shard_size=1200)
    od_files = _write_split(pub_ood_rows, "ood_kokoro_test", shard_size=1200)
    meta = {
        "train_rows": len(pub_train_rows),
        "ood_kokoro_test_rows": len(pub_ood_rows),
        "train_shards": tr_files,
        "ood_shards": od_files,
        "train_by_label": dict(Counter(r["label"] for r in pub_train_rows)),
        "train_by_generator": dict(Counter(r.get("generator") or r.get("source") for r in pub_train_rows)),
        "train_by_codec": dict(Counter(r.get("codec", "clean") for r in pub_train_rows)),
        "ood_by_label": dict(Counter(r["label"] for r in pub_ood_rows)),
    }
    (out_ds_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[hf-ds] Exported Tamarillo/voice-deepfake-codecs-2026: {json.dumps(meta, indent=2)}", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1a-tar", type=str, required=True)
    ap.add_argument("--extra-synth-dir", type=str, default="/tmp/synth_v2")
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    os.environ["HF_HOME"] = "/tmp/hf"
    root = Path("/tmp/audio_cache_v2")
    clips_dir = root / "clips"
    ood_dir = root / "ood"
    clips_dir.mkdir(parents=True, exist_ok=True)
    ood_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2026)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    pub_train_clean: list[dict[str, Any]] = []

    def _is_val(key: str, frac: float = 0.10) -> bool:
        return (int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF) < frac

    # 1. Official ASVspoof5 Train (A01-A08) & Dev (A09-A16) [ODC-BY, 100% disjoint from Eval A17-A32]
    proto_tar = hf_hub_download(repo_id="jungjee/asvspoof5", filename="ASVspoof5_protocols.tar", repo_type="dataset")
    proto_map = _load_asv5_protocols(proto_tar)
    train_rows.extend(_extract_asv5_tar("flac_T_aa.tar", proto_map, clips_dir / "asv5_tr", 6000, 6000, "train", 42, root))
    asv5_dev = _extract_asv5_tar("flac_D_aa.tar", proto_map, clips_dir / "asv5_dv", 2000, 2000, "dev", 43, root)
    for r in asv5_dev:
        (val_rows if _is_val(r["group"], 0.40) else train_rows).append(r)

    # 2. CD-ADD (CC-BY-4.0)
    cd_rows = _stream_balanced_sasb("SpeechAntiSpoofingBenchmarks/CD-ADD", clips_dir / "cd_add", 3500, 55, root, mixed_trim=True)
    for r in cd_rows:
        r["group"] = f"cdadd_{Path(r['orig_path']).stem.split('_')[0]}"
        (val_rows if _is_val(r["group"], 0.12) else train_rows).append(r)

    # 3. CVoiceFake_small (CC-BY-4.0, multilingual EN/DE/FR/IT/ES/JA/ZH — NO CFAD!)
    print("[train] Streaming CVoiceFake_small (multilingual, mixed_trim=True)...", flush=True)
    ds_cvf = load_dataset("SpeechAntiSpoofingBenchmarks/CVoiceFake_small", split="test", streaming=True)
    ds_cvf = ds_cvf.cast_column("audio", Audio(sampling_rate=SR)).shuffle(seed=42, buffer_size=500)
    tgt_cvf = 3600
    cvf_r, cvf_f = 0, 0
    for row in ds_cvf:
        if cvf_r >= tgt_cvf and cvf_f >= tgt_cvf:
            break
        is_spoof = (row["label"] == 1)
        if (not is_spoof and cvf_r >= tgt_cvf) or (is_spoof and cvf_f >= tgt_cvf):
            continue
        p_str = str(row.get("path", ""))
        lang_tag = p_str.split("/")[0] if "/" in p_str and len(p_str.split("/")[0]) <= 5 else "en"
        idx = cvf_r + cvf_f
        try:
            wav = _to_16k_mono(row["audio"]["array"], row["audio"]["sampling_rate"], max_sec=5.0, trim_sil=(idx % 2 == 0))
            if wav is None:
                continue
        except Exception:
            continue
        lbl = 0 if is_spoof else 1
        fp = clips_dir / "cvoicefake" / f"cvf_{idx:05d}.flac"
        _save_clip(wav, fp)
        rec = {
            "rel_path": str(fp.relative_to(root)),
            "label": lbl,
            "source": "cvoicefake_multi",
            "group": f"cvf_{Path(p_str).stem.split('.')[0]}",
            "codec": "clean",
            "lang": lang_tag,
            "dur_s": round(len(wav) / float(SR), 2),
        }
        (val_rows if _is_val(rec["group"], 0.10) else train_rows).append(rec)
        if lbl == 1:
            cvf_r += 1
        else:
            cvf_f += 1
    print(f"  CVoiceFake: real={cvf_r}, fake={cvf_f}", flush=True)

    # 4A. Existing Step 1A 2026 Clones (Qwen3-TTS-0.6B, Chatterbox-Turbo, ChatterboxVC)
    s1a_dir = clips_dir / "synth_s1a"
    s1a_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.s1a_tar, "r") as tf:
        tf.extractall(s1a_dir)
    s1a_counts = Counter()
    for line in (s1a_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        fp = s1a_dir / r["rel_path"]
        if not fp.exists():
            continue
        s1a_counts[r["ref_source"]] += 1
        lic = "apache-2.0" if "qwen" in r["generator"] else "mit"
        rec = {
            "rel_path": str(fp.relative_to(root)),
            "label": 0,
            "source": r["generator"],
            "generator": r["generator"],
            "group": f"s1a_{r['ref_source']}_{r['ref_speaker']}",
            "codec": "clean",
            "lang": "en",
            "dur_s": r.get("dur_s", 3.0),
            "license": lic,
        }
        (val_rows if _is_val(rec["group"], 0.12) else train_rows).append(rec)
        pub_train_clean.append(rec)

    # 4B. New 2026 Synth (Qwen3-TTS-1.7B multilingual + Bark-Small EnCodec)
    extra_dir = Path(args.extra_synth_dir)
    n_extra_en, n_extra_multi = 0, 0
    for mf_name in ("manifest_qwen17.jsonl", "manifest_bark.jsonl"):
        mp = extra_dir / mf_name
        if not mp.exists():
            continue
        for j, line in enumerate(mp.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            r = json.loads(line)
            src_fp = extra_dir / r["rel_path"]
            if not src_fp.exists():
                continue
            dst_fp = clips_dir / "synth_v2" / Path(r["rel_path"])
            dst_fp.parent.mkdir(parents=True, exist_ok=True)
            dst_fp.write_bytes(src_fp.read_bytes())
            lang = r.get("language", "en")
            if lang == "en":
                n_extra_en += 1
            else:
                n_extra_multi += 1
            rec = {
                "rel_path": str(dst_fp.relative_to(root)),
                "label": 0,
                "source": r["generator"],
                "generator": r["generator"],
                "group": f"sv2_{r['generator']}_{r.get('speaker', 's')}_{j % 30}",
                "codec": "clean",
                "lang": lang,
                "dur_s": r.get("dur_s", 3.0),
                "license": r.get("license", "apache-2.0"),
            }
            (val_rows if _is_val(rec["group"], 0.12) else train_rows).append(rec)
            pub_train_clean.append(rec)
    print(f"  2026 Synth added: s1a={sum(s1a_counts.values())}, extra_en={n_extra_en}, extra_multi={n_extra_multi}", flush=True)

    # 4C. Exact 1:1 Matched Commercial-License Real Speech for ALL 2026 Synth Clips!
    n_libri_tgt = s1a_counts.get("librispeech", 425) + n_extra_en
    n_ami_tgt = s1a_counts.get("ami", 310) + max(n_extra_multi // 2, 100)
    n_minds_tgt = s1a_counts.get("minds14", 255) + max(n_extra_multi - n_extra_multi // 2, 100)
    for ds_id, cfg, sp, n_tgt, tag, lic in (
        ("edinburghcstr/ami", "ihm", "train", n_ami_tgt, "ami_ihm", "cc-by-4.0"),
        ("openslr/librispeech_asr", "clean", "train.100", n_libri_tgt, "librispeech", "cc-by-4.0"),
        ("PolyAI/minds14", "en-US", "train", n_minds_tgt, "minds14_8k", "cc-by-4.0"),
    ):
        ds = load_dataset(ds_id, cfg, split=sp, streaming=True, trust_remote_code=(ds_id != "openslr/librispeech_asr"))
        ds = ds.cast_column("audio", Audio(sampling_rate=SR))
        got = 0
        for row in ds:
            if got >= n_tgt:
                break
            try:
                wav = _to_16k_mono(row["audio"]["array"], row["audio"]["sampling_rate"], max_sec=5.0, trim_sil=(got % 2 == 0))
                if wav is None:
                    continue
            except Exception:
                continue
            fp = clips_dir / "matched_real" / f"{tag}_{got:04d}.flac"
            _save_clip(wav, fp)
            spk = str(row.get("speaker_id") or got)
            rec = {
                "rel_path": str(fp.relative_to(root)),
                "label": 1,
                "source": f"matched_{tag}",
                "generator": f"human_{tag}",
                "group": f"m_{tag}_{spk}",
                "codec": "clean",
                "lang": "en",
                "dur_s": round(len(wav) / float(SR), 2),
                "license": lic,
            }
            (val_rows if _is_val(rec["group"], 0.12) else train_rows).append(rec)
            pub_train_clean.append(rec)
            got += 1
        print(f"  Matched real {tag}: {got}/{n_tgt}", flush=True)

    # 5. Heavy 100% Symmetric Real ffmpeg Telephony & VoIP Codecs (16,000 clips across real & fake!)
    codec_dir = root / "clips_codec"
    codec_dir.mkdir(parents=True, exist_ok=True)
    all_codecs = ["mulaw_8k", "alaw_8k", "opus_8k", "opus_12k", "opus_16k", "g722", "mp3_32k", "aac_32k"]

    jobs = []
    for label_val in (0, 1):
        sub = [r for r in train_rows if r["label"] == label_val]
        rng.shuffle(sub)
        n_c = min(len(sub), 8000)
        for i, r in enumerate(sub[:n_c]):
            cn = all_codecs[i % len(all_codecs)]
            jobs.append((r, codec_dir / f"c_{label_val}_{i:05d}_{cn}.flac", cn))

    # Also transcode 50% of pub_train_clean for the Open Apache-2.0 Dataset!
    pub_jobs = []
    pub_sub = list(pub_train_clean)
    rng.shuffle(pub_sub)
    for i, r in enumerate(pub_sub[: min(len(pub_sub), 1600)]):
        cn = all_codecs[i % len(all_codecs)]
        pub_jobs.append((r, codec_dir / f"pub_{i:05d}_{cn}.flac", cn))

    print(f"[codec] Transcoding {len(jobs)} train + {len(pub_jobs)} open-dataset clips through real ffmpeg codecs...", flush=True)

    def _run_job(item):
        r, dst, cn = item
        if _ffmpeg_transcode(root / r["rel_path"], dst, cn):
            nr = dict(r)
            nr["rel_path"] = str(dst.relative_to(root))
            nr["codec"] = cn
            return nr
        return None

    with ThreadPoolExecutor(max_workers=8) as ex:
        added_train = [res for res in ex.map(_run_job, jobs) if res is not None]
        added_pub = [res for res in ex.map(_run_job, pub_jobs) if res is not None]
    train_rows.extend(added_train)
    pub_train_all = pub_train_clean + added_pub
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(pub_train_all)
    print(f"  Added codec clips: train={len(added_train)}, open_dataset={len(added_pub)}", flush=True)

    # 6. Frozen 6 Zero-Touch Public OOD Suites (IDENTICAL seeds & untrimmed audio to v1!)
    ood_suites: dict[str, list[dict[str, Any]]] = {}
    print("[ood] Loading garystafford/deepfake-audio-detection (FULL n=1,866)...", flush=True)
    gs_dir = ood_dir / "ood_commercial_tts"
    gs_dir.mkdir(parents=True, exist_ok=True)
    ds_gs = load_dataset("garystafford/deepfake-audio-detection", split="train").cast_column("audio", Audio(sampling_rate=SR))
    gs_rows = []
    for i, row in enumerate(ds_gs):
        lbl = 1 if int(row["label"]) == 0 else 0
        try:
            au = row["audio"]
            wav = _to_16k_mono(au["array"], au["sampling_rate"], max_sec=6.0, trim_sil=False)
            if wav is None:
                continue
            orig_p = str(au.get("path") or f"gs_{i}")
        except Exception:
            continue
        fp = gs_dir / f"gs_{i:04d}.flac"
        _save_clip(wav, fp)
        gs_rows.append({"rel_path": str(fp.relative_to(root)), "label": lbl, "source": "garystafford/deepfake-audio-detection", "orig_path": orig_p, "dur_s": round(len(wav)/float(SR), 2)})
    ood_suites["ood_commercial_tts"] = gs_rows

    ood_suites["ood_asvspoof5"] = _stream_balanced_sasb("SpeechAntiSpoofingBenchmarks/ASVspoof5", ood_dir / "ood_asvspoof5", 1000, 101, root, mixed_trim=False)
    ood_suites["ood_asvspoof2021_la"] = _stream_balanced_sasb("SpeechAntiSpoofingBenchmarks/ASVspoof2021_LA", ood_dir / "ood_asvspoof2021_la", 1000, 102, root, mixed_trim=False)
    ood_suites["ood_dfadd_diffusion"] = _stream_balanced_sasb("SpeechAntiSpoofingBenchmarks/DFADD", ood_dir / "ood_dfadd_diffusion", 1000, 103, root, mixed_trim=False)
    ood_suites["ood_in_the_wild"] = _stream_balanced_sasb("SpeechAntiSpoofingBenchmarks/InTheWild", ood_dir / "ood_in_the_wild", 1000, 104, root, mixed_trim=False)

    # Zero-touch Chinese OOD DECRO
    print("[ood] Streaming zero-touch Chinese OOD SpeechAntiSpoofingBenchmarks/DECRO...", flush=True)
    decro_dir = ood_dir / "ood_decro_zh"
    decro_dir.mkdir(parents=True, exist_ok=True)
    ds_dec = load_dataset("SpeechAntiSpoofingBenchmarks/DECRO", split="test", streaming=True).cast_column("audio", Audio(sampling_rate=SR)).shuffle(seed=105, buffer_size=400)
    dr, df = [], []
    for row in ds_dec:
        if len(dr) >= 800 and len(df) >= 800:
            break
        p_s, n_s = str(row.get("path", "")).lower(), str(row.get("notes", "")).lower()
        if not ("ch_" in p_s or "/ch/" in p_s or '"zh"' in n_s or '"ch"' in n_s or "chinese" in n_s):
            continue
        is_sp = (row["label"] == 1)
        if (not is_sp and len(dr) >= 800) or (is_sp and len(df) >= 800):
            continue
        try:
            wav = _to_16k_mono(row["audio"]["array"], row["audio"]["sampling_rate"], max_sec=5.0, trim_sil=False)
            if wav is None:
                continue
        except Exception:
            continue
        lbl = 0 if is_sp else 1
        fp = decro_dir / f"dec_{len(dr)+len(df):05d}.flac"
        _save_clip(wav, fp)
        (dr if lbl == 1 else df).append({"rel_path": str(fp.relative_to(root)), "label": lbl, "source": "SpeechAntiSpoofingBenchmarks/DECRO", "orig_path": str(row.get("path", "")), "dur_s": round(len(wav)/float(SR), 2)})
    dec_all = dr + df
    random.Random(105).shuffle(dec_all)
    ood_suites["ood_decro_zh"] = dec_all
    print(f"  ood_decro_zh: real={len(dr)}, fake={len(df)}", flush=True)

    # 7. Strictly HELD-OUT Cross-Generator `ood_kokoro_2026` (Kokoro-82M vs disjoint LibriSpeech validation!)
    kokoro_mp = extra_dir / "manifest_kokoro_ood.jsonl"
    kok_rows = []
    if kokoro_mp.exists():
        kdir = ood_dir / "ood_kokoro_2026"
        kdir.mkdir(parents=True, exist_ok=True)
        for line in kokoro_mp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            sfp = extra_dir / r["rel_path"]
            if not sfp.exists():
                continue
            dfp = kdir / Path(r["rel_path"]).name
            dfp.write_bytes(sfp.read_bytes())
            kok_rows.append({
                "rel_path": str(dfp.relative_to(root)),
                "label": 0,
                "source": "kokoro_82m",
                "generator": "kokoro_82m",
                "codec": "clean",
                "lang": "en",
                "dur_s": r.get("dur_s", 3.0),
                "license": "apache-2.0",
            })
        # Pair 1:1 with disjoint LibriSpeech validation real speech
        ds_lv = load_dataset("openslr/librispeech_asr", "clean", split="validation", streaming=True).cast_column("audio", Audio(sampling_rate=SR))
        got_r = 0
        for row in ds_lv:
            if got_r >= len(kok_rows):
                break
            try:
                wav = _to_16k_mono(row["audio"]["array"], row["audio"]["sampling_rate"], max_sec=6.0, trim_sil=False)
                if wav is None:
                    continue
            except Exception:
                continue
            dfp = kdir / f"real_lv_{got_r:05d}.flac"
            _save_clip(wav, dfp)
            kok_rows.append({
                "rel_path": str(dfp.relative_to(root)),
                "label": 1,
                "source": "librispeech_val",
                "generator": "human_librispeech_val",
                "codec": "clean",
                "lang": "en",
                "dur_s": round(len(wav) / float(SR), 2),
                "license": "cc-by-4.0",
            })
            got_r += 1
        random.Random(202607).shuffle(kok_rows)
        ood_suites["ood_kokoro_2026"] = kok_rows
        print(f"  ood_kokoro_2026 (held-out cross-gen): total={len(kok_rows)}", flush=True)

    # Write manifests (using rel_path so cache tar unpacks anywhere!)
    (root / "train.jsonl").write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    (root / "val.jsonl").write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")
    for sn, srows in ood_suites.items():
        (root / f"{sn}.jsonl").write_text("\n".join(json.dumps(r) for r in srows) + "\n", encoding="utf-8")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Export 11th Open Apache-2.0 Dataset Parquet shards!
    ds_meta = _export_hf_dataset_parquet(pub_train_all, kok_rows, root, out_dir / "hf_dataset_v2")

    # Pack uncompressed tar for blazing-fast sequential GCS FUSE read by parallel training jobs!
    tar_path = out_dir / "audio_cache_v2.tar"
    print(f"[pack] Packing frozen v2 audio cache -> {tar_path}...", flush=True)
    with tarfile.open(tar_path, "w") as tf:
        tf.add(root, arcname=".")
    sz_gb = tar_path.stat().st_size / 1e9
    summary = {
        "train_n": len(train_rows),
        "val_n": len(val_rows),
        "train_by_label": dict(Counter(r["label"] for r in train_rows)),
        "train_by_source": dict(Counter(r["source"] for r in train_rows)),
        "train_by_codec": dict(Counter(r["codec"] for r in train_rows)),
        "val_by_label": dict(Counter(r["label"] for r in val_rows)),
        "ood_counts": {k: {"n": len(v), "by_label": dict(Counter(r["label"] for r in v))} for k, v in ood_suites.items()},
        "cache_tar_gb": round(sz_gb, 3),
        "hf_dataset_meta": ds_meta,
    }
    (out_dir / "cache_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Frozen v2 cache ({sz_gb:.2f} GB) + Open Dataset Parquet ready!\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
