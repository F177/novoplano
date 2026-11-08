"""A3: banco de atuação sintético por voz pronta do KittenTTS 2 (2026-11-08). Venv `tts-kitten`.

Consequência do E1 (a atuação vem da referência; a qualidade vem junto com ela): em vez de gravar
pessoas, cada voz pronta gera os próprios trechos de referência, limpos, em três tons (neutro,
animado `[excited]`, bravo `[angry]`), e as falas de teste são sintetizadas clonando cada trecho.

Medidas por clipe (triagem, não decisão): erro de caracteres do Whisper (pronúncia), probabilidade
de português (sotaque) e ativação = variação de tom/6 + variação de energia/3, a combinação que
concordou com o fundador em 17 de 21 pares do E1-a. A pergunta automática é: com a referência
animada ou brava, a ativação das falas sobe em relação à referência neutra, sem perder pronúncia?
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

VOICES = ["Portuguese", "PortugueseBeach", "PortugueseBusiness", "PortugueseGrandpaFarm",
          "PortugueseNewsAnchor", "PortugueseFado"]
STYLE_TAGS = {"neutro": "", "animado": "[excited] ", "bravo": "[angry] "}
REF_TEXT = ("Então, deixa eu te contar o que aconteceu ontem. Eu cheguei em casa, abri a porta "
            "e não acreditei no que eu vi. Sério, você não vai acreditar.")


def activation(feats: dict[str, float]) -> float:
    return feats["tom_semitons"] / 6 + feats["energia_db_std"] / 3


def run(out: Path, lines: list[tuple[str, str]], voices: list[str] | None = None) -> None:
    import librosa
    import numpy as np
    import soundfile as sf
    from faster_whisper import WhisperModel
    from kittenml import KittenTTS

    from workers.kitten_eval_dev import cer
    from workers.yodas2_dev import prosody

    tts = KittenTTS("KittenML/kitten-tts-2")
    asr = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
    out.mkdir(parents=True, exist_ok=True)

    def measure(wav: Any, text: str) -> dict[str, Any]:
        x16 = librosa.resample(wav, orig_sr=tts.sample_rate, target_sr=16000)
        _, info = asr.transcribe(x16, language=None, condition_on_previous_text=False)
        segs, _ = asr.transcribe(x16, language="pt", condition_on_previous_text=False)
        heard = " ".join(s.text for s in segs).strip()
        f = prosody(wav, tts.sample_rate)
        return {"cer": round(cer(text, heard), 3),
                "p_pt": round(dict(info.all_language_probs or []).get("pt", 0.0), 3),
                "ativacao": round(activation(f), 2), "f0": f["f0_mediano"],
                "segundos": round(len(wav) / tts.sample_rate, 2), "ouvido": heard}

    results = []
    for voice in voices or VOICES:
        t0 = time.perf_counter()
        vdir = out / voice
        vdir.mkdir(exist_ok=True)
        refs = {}
        for style, tag in STYLE_TAGS.items():
            wav = np.asarray(tts.generate(tag + REF_TEXT, voice=voice, normalize=False,
                                          preset="expressive"), dtype=np.float32)
            path = vdir / f"ref_{style}.wav"
            sf.write(path, wav, tts.sample_rate)
            refs[style] = {"wav": str(path), **measure(wav, REF_TEXT)}
        clips = {}
        for style, ref in refs.items():
            for name, text in lines:
                wav = np.asarray(tts.generate(text, reference=ref["wav"], reference_text=REF_TEXT,
                                              normalize=False), dtype=np.float32)
                path = vdir / f"{name}_{style}.wav"
                sf.write(path, wav, tts.sample_rate)
                clips[(style, name)] = {"wav": str(path), **measure(wav, text)}
        for name, text in lines:  # linha de base: a voz pronta direto, sem referência nossa
            wav = np.asarray(tts.generate(text, voice=voice, normalize=False), dtype=np.float32)
            path = vdir / f"{name}_pronta.wav"
            sf.write(path, wav, tts.sample_rate)
            clips[("pronta", name)] = {"wav": str(path), **measure(wav, text)}
        summary = {"voz": voice, "f0_mediano": refs["neutro"]["f0"],
                   "referencias": {s: {k: r[k] for k in ("cer", "p_pt", "ativacao")}
                                   for s, r in refs.items()}}
        for style in ("pronta", *STYLE_TAGS):
            cs = [c for (s, _), c in clips.items() if s == style]
            summary[style] = {"cer": round(sum(c["cer"] for c in cs) / len(cs), 3),
                              "p_pt": round(sum(c["p_pt"] for c in cs) / len(cs), 3),
                              "ativacao": round(sum(c["ativacao"] for c in cs) / len(cs), 2)}
        summary["segundos"] = round(time.perf_counter() - t0, 1)
        results.append({"resumo": summary, "clipes": {f"{s}/{n}": c for (s, n), c in clips.items()},
                        "referencias": refs})
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    (out / "a3.json").write_text(json.dumps(results, ensure_ascii=False, indent=1),
                                 encoding="utf-8")
