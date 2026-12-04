"""Synthesize fresh Apache-2.0 / MIT 2025-2026 neural-codec TTS clips for voice-deepfake-guard v2
and our 11th Open Apache-2.0 Dataset (Tamarillo/voice-deepfake-codecs-2026):
  - Mode `qwen17`: Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice (Apache-2.0, multilingual EN/ZH/DE/FR, 12Hz RVQ)
  - Mode `bark`:   suno/bark-small (MIT, EnCodec 24kHz RVQ neural codec, native transformers)
  - Mode `kokoro`: hexgrad/Kokoro-82M (Apache-2.0, iSTFTNet/StyleTTS2 vocoder — HELD-OUT cross-generator OOD test split ONLY!)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

SR = 16000

EN_SENTENCES = [
    "Good morning, this is an urgent verification call regarding your corporate treasury transfer.",
    "Please confirm the six digit authorization code shown on your hardware security token right now.",
    "I am calling from the IT helpdesk to reset your single sign on credentials before the maintenance window.",
    "Could you wire forty five thousand dollars to the new vendor account before five o'clock today?",
    "Our quarterly audit uncovered an anomaly in the settlement ledger that requires immediate sign off.",
    "Hi Sarah, it is David from finance, I am stuck at the airport and need you to approve that invoice.",
    "The customer reported unauthorized login attempts from an unfamiliar IP address earlier this morning.",
    "Please read back the routing number and account balance so we can complete your identity check.",
    "Your package delivery has been paused pending customs verification at the regional sorting facility.",
    "We updated the production firewall policy and need voice confirmation from the on call engineer.",
    "Hey there, can we move the afternoon architecture review to three thirty so the security team can join?",
    "I just reviewed the pull request and left two comments about memory bounds in the audio decoder.",
    "Weather across the northern coast will remain clear through Tuesday with light evening winds.",
    "Remember to archive the encrypted backups to cold storage before shutting down the staging cluster.",
    "The pharmacy confirmed your prescription will be ready for pickup after two in the afternoon.",
    "Let us double check the latency benchmarks on four CPU threads before tagging the release candidate.",
    "When the sensor detects abnormal vibration, the controller automatically drops into safe fallback mode.",
    "Thank you for calling support; your estimated wait time is less than two minutes.",
    "We need to validate that both speakers consent to recording before starting the compliance interview.",
    "The flight from Chicago landed fifteen minutes early at terminal three gate twenty four.",
    "Please verify your date of birth and postal code to unlock access to the brokerage portal.",
    "Could you send the signed non disclosure agreement to legal before noon tomorrow?",
    "Our monitoring dashboard flagged an unexpected spike in failed webhook retries over the past hour.",
    "I spoke with the regional director and she approved the revised budget for next quarter.",
    "Do not share one time verification codes with anyone who contacts you unexpectedly by phone.",
    "The conference keynote starts at nine sharp in the main auditorium on the second floor.",
    "Let me pull up your recent transactions to see why the international card charge was declined.",
    "We migrated the database replica overnight with zero downtime and verified all row checksums.",
    "Can you confirm whether the courier already picked up the signed hardware manifests?",
    "After reviewing the forensic logs, we confirmed the call originated from a spoofed VoIP gateway.",
    "Please hold while I transfer you to a specialist who handles multi currency wire settlements.",
    "The laboratory team finished calibrating the acoustic microphones for tomorrow's field test.",
]

ZH_SENTENCES = [
    "您好，这里是财务部，请您在下午三点前确认一下这笔供应商转账的审批状态。",
    "系统检测到您的企业账号存在异地登录风险，请立即核对短信验证码。",
    "你好，我是技术支持工程师，正在为您排查今天上午出现的语音网关延迟问题。",
    "请把最新的合同扫描件发送到法务邮箱，我们会在一小时内完成复核。",
    "今天的项目评审会改到下午四点举行，请大家提前查看测试报告。",
    "请问您方便确认一下订单编号和收货地址吗？我们需要重新安排配送。",
    "根据最新的安全审计要求，所有生产环境密钥必须在月底前完成轮换。",
    "明天气温将明显下降，出门记得多穿一件外套并注意道路湿滑。",
    "您好，您的银行卡刚刚有一笔境外消费请求，如果不是本人操作请立即冻结。",
    "我们已经完成了音频检测模型的量化测试，目前在边缘设备上的延迟低于三十毫秒。",
    "麻烦您核对一下发票抬头和税号，确认无误后我们马上安排开票。",
    "客户反馈语音客服在嘈杂环境下识别率偏低，我们正在补充电话信道样本。",
]

DE_SENTENCES = [
    "Guten Tag, hier spricht die Finanzabteilung bezüglich einer dringenden Freigabe für die Überweisung.",
    "Bitte bestätigen Sie den sechsstelligen Sicherheitscode, um den Zugriff auf Ihr Konto freizuschalten.",
    "Wir haben eine ungewöhnliche Anmeldung festgestellt und benötigen eine kurze telefonische Verifizierung.",
    "Könnten wir das heutige Architekturmeeting um dreißig Minuten nach hinten verschieben?",
    "Die neuen Messwerte zeigen eine deutliche Verbesserung der Latenz auf Standardprozessoren.",
    "Vielen Dank für Ihren Anruf beim Kundenservice, ein Mitarbeiter ist gleich für Sie da.",
]

FR_SENTENCES = [
    "Bonjour, je vous appelle du service financier pour valider un virement urgent avant dix sept heures.",
    "Veuillez confirmer le code de sécurité à six chiffres afin de débloquer votre accès administrateur.",
    "Nous avons détecté une tentative de connexion inhabituelle depuis un réseau externe ce matin.",
    "Pouvons nous décaler la réunion technique à quinze heures afin que toute l'équipe soit présente ?",
    "Les derniers tests confirment que le modèle fonctionne en temps réel sur un processeur classique.",
    "Merci d'avoir contacté le support technique, votre dossier est actuellement en cours d'analyse.",
]


def _save_16k(wav: np.ndarray, sr: int, path: Path) -> float | None:
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1 if wav.shape[-1] <= 4 else 0)
    if sr != SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR).astype(np.float32)
    dur = len(wav) / float(SR)
    peak = float(np.abs(wav).max()) if len(wav) > 0 else 0.0
    if dur < 1.0 or not np.isfinite(peak) or peak < 1e-4:
        return None
    wav = wav[: 7 * SR]
    wav = (wav / max(peak, 1e-4) * 0.92).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav, SR, format="FLAC")
    return round(len(wav) / float(SR), 2)


def run_qwen17(out_root: Path, target_n: int, max_secs: int) -> None:
    from qwen_tts import Qwen3TTSModel

    out_dir = out_root / "qwen3_tts_17b"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = out_root / "manifest_qwen17.jsonl"

    print(f"[qwen17] Loading Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice (target={target_n}, cap={max_secs}s)...", flush=True)
    model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )

    # Plan: ~60% EN, ~20% ZH, ~10% DE, ~10% FR across diverse speakers + natural style instructions
    en_speakers = ["Ryan", "Aiden", "Vivian", "Serena"]
    zh_speakers = ["Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric"]
    eu_speakers = ["Ryan", "Aiden", "Vivian", "Serena"]
    styles = [
        "",
        "Speak naturally at a calm conversational pace.",
        "Speak quickly and urgently as on a phone call.",
        "Speak warmly and clearly like a customer support representative.",
        "Speak in a serious formal tone.",
    ]

    rng = random.Random(2026)
    items = []
    for i in range(target_n):
        r = i / max(target_n, 1)
        if r < 0.60:
            lang, iso = "English", "en"
            txt = rng.choice(EN_SENTENCES)
            spk = rng.choice(en_speakers)
        elif r < 0.80:
            lang, iso = "Chinese", "zh"
            txt = rng.choice(ZH_SENTENCES)
            spk = rng.choice(zh_speakers)
        elif r < 0.90:
            lang, iso = "German", "de"
            txt = rng.choice(DE_SENTENCES)
            spk = rng.choice(eu_speakers)
        else:
            lang, iso = "French", "fr"
            txt = rng.choice(FR_SENTENCES)
            spk = rng.choice(eu_speakers)
        items.append((txt, lang, iso, spk, rng.choice(styles)))
    rng.shuffle(items)

    t0 = time.time()
    n_ok, n_err = 0, 0
    bs = 6
    with manifest_p.open("w", encoding="utf-8") as mf:
        for st in range(0, len(items), bs):
            if (time.time() - t0) >= max_secs:
                break
            batch = items[st : st + bs]
            try:
                wavs, sr = model.generate_custom_voice(
                    text=[b[0] for b in batch],
                    language=[b[1] for b in batch],
                    speaker=[b[3] for b in batch],
                    instruct=[b[4] for b in batch],
                )
                for b, w in zip(batch, wavs):
                    rel = f"qwen3_tts_17b/q17_{n_ok:05d}.flac"
                    dur = _save_16k(w, sr, out_root / rel)
                    if dur is None:
                        continue
                    mf.write(json.dumps({
                        "rel_path": rel,
                        "label": 0,
                        "generator": "qwen3_tts_1.7b_custom",
                        "attack_type": "neural_codec_tts_12hz_rvq",
                        "language": b[2],
                        "speaker": b[3],
                        "dur_s": dur,
                        "license": "apache-2.0",
                    }) + "\n")
                    n_ok += 1
            except Exception as e:
                n_err += 1
                if n_err <= 5:
                    print(f"  [qwen17 WARN] batch err: {type(e).__name__}: {str(e)[:160]}", flush=True)
                # Fallback single-item if batch fails
                for b in batch:
                    if (time.time() - t0) >= max_secs:
                        break
                    try:
                        wavs, sr = model.generate_custom_voice(text=b[0], language=b[1], speaker=b[3])
                        rel = f"qwen3_tts_17b/q17_{n_ok:05d}.flac"
                        dur = _save_16k(wavs[0], sr, out_root / rel)
                        if dur is not None:
                            mf.write(json.dumps({
                                "rel_path": rel,
                                "label": 0,
                                "generator": "qwen3_tts_1.7b_custom",
                                "attack_type": "neural_codec_tts_12hz_rvq",
                                "language": b[2],
                                "speaker": b[3],
                                "dur_s": dur,
                                "license": "apache-2.0",
                            }) + "\n")
                            n_ok += 1
                    except Exception:
                        pass
            if n_ok > 0 and n_ok % 60 < bs:
                mf.flush()
                el = time.time() - t0
                print(f"  [qwen17] {n_ok}/{target_n} ({el:.1f}s, {n_ok/max(el,1):.2f} clips/s, errs={n_err})", flush=True)
    print(f"[qwen17] DONE: {n_ok} clips in {time.time()-t0:.1f}s (errs={n_err})", flush=True)


def run_bark(out_root: Path, target_n: int, max_secs: int) -> None:
    from transformers import AutoProcessor, BarkModel

    out_dir = out_root / "bark_encodec"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = out_root / "manifest_bark.jsonl"

    print(f"[bark] Loading suno/bark-small (EnCodec 24kHz RVQ, target={target_n}, cap={max_secs}s)...", flush=True)
    proc = AutoProcessor.from_pretrained("suno/bark-small")
    model = BarkModel.from_pretrained("suno/bark-small", torch_dtype=torch.float16).to("cuda")
    model.eval()
    sr = int(model.generation_config.sample_rate)

    presets = [f"v2/en_speaker_{i}" for i in range(10)]
    rng = random.Random(303)
    t0 = time.time()
    n_ok, n_err = 0, 0
    bs = 4
    with manifest_p.open("w", encoding="utf-8") as mf:
        while n_ok < target_n and (time.time() - t0) < max_secs:
            txts = [rng.choice(EN_SENTENCES) for _ in range(bs)]
            prs = [rng.choice(presets) for _ in range(bs)]
            try:
                inputs = proc(txts, voice_preset=prs[0], return_tensors="pt").to("cuda")
                with torch.no_grad():
                    out_wavs = model.generate(**inputs, do_sample=True, fine_temperature=0.4, coarse_temperature=0.8)
                arr = out_wavs.float().cpu().numpy()
                for k in range(arr.shape[0]):
                    if n_ok >= target_n:
                        break
                    rel = f"bark_encodec/bark_{n_ok:05d}.flac"
                    dur = _save_16k(arr[k], sr, out_root / rel)
                    if dur is None:
                        continue
                    mf.write(json.dumps({
                        "rel_path": rel,
                        "label": 0,
                        "generator": "bark_small_encodec",
                        "attack_type": "neural_codec_tts_encodec",
                        "language": "en",
                        "speaker": prs[0],
                        "dur_s": dur,
                        "license": "mit",
                    }) + "\n")
                    n_ok += 1
            except Exception as e:
                n_err += 1
                if n_err <= 5:
                    print(f"  [bark WARN] {type(e).__name__}: {str(e)[:160]}", flush=True)
                if n_err > 20 and n_ok == 0:
                    raise
            if n_ok > 0 and n_ok % 40 < bs:
                mf.flush()
                el = time.time() - t0
                print(f"  [bark] {n_ok}/{target_n} ({el:.1f}s, {n_ok/max(el,1):.2f} clips/s, errs={n_err})", flush=True)
    print(f"[bark] DONE: {n_ok} clips in {time.time()-t0:.1f}s (errs={n_err})", flush=True)


def run_kokoro_ood(out_root: Path, target_n: int, max_secs: int) -> None:
    """Strictly HELD-OUT cross-generator 2026 OOD test split using hexgrad/Kokoro-82M (Apache-2.0)."""
    from kokoro import KPipeline

    out_dir = out_root / "kokoro_ood"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = out_root / "manifest_kokoro_ood.jsonl"

    print(f"[kokoro-ood] Initializing hexgrad/Kokoro-82M (Apache-2.0, HELD-OUT OOD ONLY, target={target_n})...", flush=True)
    pipe_us = KPipeline(lang_code="a")
    pipe_uk = KPipeline(lang_code="b")
    voices_us = ["af_heart", "af_bella", "af_nicole", "af_sarah", "am_adam", "am_michael"]
    voices_uk = ["bf_emma", "bf_isabella", "bm_george", "bm_lewis"]

    # Stream 400 clean English transcripts from LibriSpeech dev-clean (disjoint from train.100!)
    from datasets import load_dataset
    ds = load_dataset("openslr/librispeech_asr", "clean", split="validation", streaming=True)
    texts = []
    for row in ds:
        t = str(row.get("text", "")).strip()
        if 35 <= len(t) <= 180:
            texts.append(t.capitalize() + ".")
        if len(texts) >= target_n * 2:
            break
    if len(texts) < target_n:
        texts = (EN_SENTENCES * 20)[: target_n * 2]

    rng = random.Random(202607)
    rng.shuffle(texts)
    t0 = time.time()
    n_ok, n_err = 0, 0
    with manifest_p.open("w", encoding="utf-8") as mf:
        for txt in texts:
            if n_ok >= target_n or (time.time() - t0) >= max_secs:
                break
            use_uk = (n_ok % 3 == 0)
            pipe = pipe_uk if use_uk else pipe_us
            v = rng.choice(voices_uk if use_uk else voices_us)
            spd = round(rng.uniform(0.90, 1.12), 2)
            try:
                chunks = [audio for _, _, audio in pipe(txt, voice=v, speed=spd)]
                if not chunks:
                    continue
                wav = np.concatenate([np.asarray(c, dtype=np.float32) for c in chunks])
                rel = f"kokoro_ood/kokoro_{n_ok:05d}.flac"
                dur = _save_16k(wav, 24000, out_root / rel)
                if dur is None:
                    continue
                mf.write(json.dumps({
                    "rel_path": rel,
                    "label": 0,
                    "generator": "kokoro_82m",
                    "attack_type": "styletts2_istftnet_tts",
                    "language": "en",
                    "speaker": v,
                    "dur_s": dur,
                    "license": "apache-2.0",
                }) + "\n")
                n_ok += 1
            except Exception as e:
                n_err += 1
                if n_err <= 5:
                    print(f"  [kokoro WARN] {type(e).__name__}: {str(e)[:160]}", flush=True)
            if n_ok > 0 and n_ok % 100 == 0:
                mf.flush()
                print(f"  [kokoro-ood] {n_ok}/{target_n} ({time.time()-t0:.1f}s)", flush=True)
    print(f"[kokoro-ood] DONE: {n_ok} clips in {time.time()-t0:.1f}s (errs={n_err})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["qwen17", "bark", "kokoro"], required=True)
    ap.add_argument("--out-root", type=str, default="/tmp/synth_v2")
    ap.add_argument("--target-n", type=int, default=600)
    ap.add_argument("--max-secs", type=int, default=720)
    args = ap.parse_args()

    os.environ["HF_HOME"] = "/tmp/hf"
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    if args.mode == "qwen17":
        run_qwen17(out_root, args.target_n, args.max_secs)
    elif args.mode == "bark":
        run_bark(out_root, args.target_n, args.max_secs)
    elif args.mode == "kokoro":
        run_kokoro_ood(out_root, args.target_n, args.max_secs)


if __name__ == "__main__":
    main()
