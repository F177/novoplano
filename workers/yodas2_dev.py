"""Frases pt-BR do YODAS2 com transcrição nossa (2026-11-08). Venv `dados` (faster-whisper).

YODAS2 (espnet/yodas2, CC BY 3.0) traz o áudio inteiro de cada vídeo a 24 kHz. A legenda "pt" do
YODAS às vezes é tradução de vídeo em outra língua (o primeiro vídeo do pt000 é em inglês com
legenda em português), então aqui a língua é conferida no áudio e o texto é do nosso Whisper:

1. língua: o Whisper detecta a língua em 3 janelas de 30 s; fica o vídeo com português nas três;
2. transcrição com tempo por palavra; frases cortadas no fim de frase ou em pausa > 0,6 s,
   de 2 a 12 s e ao menos 3 palavras;
3. variante: marcas de pt-BR e de pt-PT do perfil do idioma sobre a transcrição do vídeo;
4. medidas por frase (triagem): velocidade, variação de tom (semitons entre os percentis 10 e 90
   do F0) e variação de energia (desvio padrão em dB dos quadros com voz).

Saída: um wav 24 kHz por frase e `manifest.jsonl` (compatível com `yodas_dev.emotion`).
"""

from __future__ import annotations

import io
import json
import tarfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from packages.pipeline.lines import ends_sentence
from workers.yodas_dev import dialect_counts, keep_video

ASR = "large-v3-turbo"
MIN_S, MAX_S, PAUSE_S = 2.0, 12.0, 0.6
LANG_WINDOWS = 3
MIN_PT_PROB = 0.8


def sentences_from_words(words: list[tuple[str, float, float]], min_s: float = MIN_S,
                         max_s: float = MAX_S, pause_s: float = PAUSE_S,
                         min_words: int = 3) -> list[tuple[float, float, str]]:
    """Frases a partir das palavras do ASR: fecha no fim de frase, em pausa longa ou no teto."""
    out: list[tuple[float, float, str]] = []
    cur: list[tuple[str, float, float]] = []

    def close() -> None:
        if cur and min_s <= cur[-1][2] - cur[0][1] <= max_s and len(cur) >= min_words:
            out.append((cur[0][1], cur[-1][2], " ".join(w for w, _, _ in cur)))
        cur.clear()

    for w in words:
        if cur and (w[1] - cur[-1][2] > pause_s or w[2] - cur[0][1] > max_s):
            close()
        cur.append(w)
        if ends_sentence(w[0]):
            close()
    close()
    return out


def prosody(x: Any, sr: int) -> dict[str, float]:
    """Variação de tom (semitons p10–p90) e de energia (dB) dos quadros com voz."""
    import librosa
    import numpy as np

    y = librosa.resample(x, orig_sr=sr, target_sr=16000)
    f0 = librosa.yin(y, fmin=65, fmax=500, sr=16000, frame_length=1024)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    db = 20 * np.log10(rms + 1e-9)
    voiced = db > db.max() - 30
    n = min(len(f0), len(voiced))
    f0v = f0[:n][voiced[:n]]
    f0v = f0v[(f0v > 70) & (f0v < 480)]
    rng = 12 * np.log2(np.percentile(f0v, 90) / np.percentile(f0v, 10)) if len(f0v) > 10 else 0.0
    return {"tom_semitons": round(float(rng), 2),
            "energia_db_std": round(float(db[voiced].std()), 2) if voiced.any() else 0.0,
            "f0_mediano": round(float(np.median(f0v)), 1) if len(f0v) else 0.0}


def prep(raw_dir: Path, out_dir: Path, profile_path: Path, shards: list[str] | None = None,
         max_videos: int | None = None) -> None:
    import librosa
    import numpy as np
    import soundfile as sf
    from faster_whisper import WhisperModel

    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    asr = WhisperModel(ASR, device="cuda", compute_type="float16")
    (out_dir / "wav").mkdir(parents=True, exist_ok=True)
    stats: dict[str, float] = defaultdict(float)
    done = 0
    with (out_dir / "manifest.jsonl").open("a", encoding="utf-8") as manifest:
        for tar_path in sorted((raw_dir / "audio").glob("*.tar.gz")):
            shard = tar_path.name.split(".")[0]
            if shards and shard not in shards:
                continue
            with tarfile.open(tar_path, "r:gz") as tar:
                for member in tar:
                    if not member.isfile() or not member.name.endswith(".wav"):
                        continue
                    if max_videos and done >= max_videos:
                        break
                    t0 = time.perf_counter()
                    video = Path(member.name).stem
                    audio, sr = sf.read(io.BytesIO(tar.extractfile(member).read()),
                                        dtype="float32")
                    audio = audio if audio.ndim == 1 else audio.mean(axis=1)
                    x16 = librosa.resample(audio, orig_sr=sr, target_sr=16000)
                    done += 1
                    stats["videos"] += 1
                    stats["horas_brutas"] += len(audio) / sr / 3600
                    span = len(x16) // (LANG_WINDOWS + 1)
                    langs = []
                    for k in range(1, LANG_WINDOWS + 1):
                        win = x16[k * span - 240000:k * span + 240000] if span > 240000 else x16
                        _, info = asr.transcribe(win, language=None, vad_filter=True)
                        langs.append((info.language, info.language_probability))
                    if not all(lang == "pt" and p >= MIN_PT_PROB for lang, p in langs):
                        stats["videos_fora_lingua"] += 1
                        continue
                    segs, _ = asr.transcribe(x16, language="pt", word_timestamps=True,
                                             vad_filter=True, condition_on_previous_text=False)
                    words = [(w.word.strip(), w.start, w.end)
                             for seg in segs for w in (seg.words or [])]
                    own, other = dialect_counts([w for w, _, _ in words], profile)
                    if not keep_video(own, other):
                        stats["videos_fora_variante"] += 1
                        continue
                    stats["videos_ptbr"] += 1
                    vdir = out_dir / "wav" / video
                    vdir.mkdir(exist_ok=True)
                    for i, (a, b, text) in enumerate(sentences_from_words(words)):
                        clip = audio[int(a * sr):int(b * sr)]
                        if len(clip) < MIN_S * sr or not np.isfinite(clip).all():
                            continue
                        path = vdir / f"{video}_{i:04d}.wav"
                        sf.write(path, clip, sr)
                        row = {"id": f"{video}_{i:04d}", "video": video, "shard": shard,
                               "wav": str(path), "texto": text, "inicio": round(a, 2),
                               "segundos": round(b - a, 2),
                               "chars_por_s": round(len(text) / max(b - a, 0.1), 1),
                               **prosody(clip, sr)}
                        manifest.write(json.dumps(row, ensure_ascii=False) + "\n")
                        stats["frases"] += 1
                        stats["horas"] += (b - a) / 3600
                    elapsed = round(time.perf_counter() - t0, 1)
                    print(json.dumps({"video": video, "segundos": elapsed,
                                      **{k: round(v, 2) for k, v in stats.items()}}), flush=True)
