"""Avaliação automática do KittenTTS 2 por configuração (2026-11-07). Venv `tts-kitten`.

O fundador ouviu sotaque chinês e qualidade ruim nas dublagens com o Kitten, pior com LoRA. Em
vez de gastar ouvido em cada combinação, cada configuração (voz pronta ou clone de um trecho,
com ou sem etiquetas de emoção, com ou sem LoRA) sintetiza as falas de um Short e é medida por
um Whisper (faster-whisper large-v3-turbo):

- `cer`: erro de caracteres da transcrição em português contra o texto pedido (pronúncia);
- `p_pt`: probabilidade de o Whisper detectar português no áudio (sotaque estrangeiro derruba);
- `chars_por_s`: velocidade da fala.

Triagem para escolher o que o humano ouve, nunca para decidir sozinha (CLAUDE.md).
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from pathlib import Path

ASR = "large-v3-turbo"


def _plain(text: str) -> str:
    text = re.sub(r"\[[^\]]*\]|<[^>]*>", " ", text.casefold())
    text = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def cer(ref: str, hyp: str) -> float:
    """Erro de caracteres (Levenshtein / tamanho da referência), sem acento, caixa nem pontuação."""
    a, b = _plain(ref), _plain(hyp)
    if not a:
        return 0.0 if not b else 1.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / len(a)


def run(work: Path, script_tag: str, short: str, voices: dict[str, str], out: Path,
        emotions: Path | None = None, lora_dirs: list[Path] | None = None) -> None:
    """`voices`: nome → "builtin:<voz>" ou caminho de um trecho de referência.

    Para cada voz: sem etiquetas; com etiquetas (se `emotions`); e com cada LoRA carregado de
    `lora_dirs` (o LoRA de voz só para a voz da mesma pasta; o de estilo para todas).
    """
    import librosa
    import numpy as np
    import soundfile as sf
    from faster_whisper import WhisperModel
    from kittenml import KittenTTS

    from packages.ptbr.normalize import normalize
    from workers.kitten_lora_dev import _activate, load_adapters
    from workers.slice_dub import heard_text, kitten_voice_id

    lines = json.loads((work / "lines" / f"{short}.lines.json").read_text(
        encoding="utf-8"))["lines"]
    script = json.loads((work / "script" / script_tag / f"{short}.script.json").read_text(
        encoding="utf-8"))["script"]["lines"]
    heard = (json.loads((emotions / f"{short}.emotion.json").read_text(encoding="utf-8"))["falas"]
             if emotions else {})
    texts = {ln["id"]: normalize(s["normal"]) for ln, s in zip(lines, script, strict=True)}

    tts = KittenTTS("KittenML/kitten-tts-2")
    adapters: list[str] = []
    for d in lora_dirs or []:
        adapters += load_adapters(tts.model, d)
    asr = WhisperModel(ASR, device="cuda", compute_type="float16")

    configs = []
    for name, spec in voices.items():
        kwargs = ({"voice": spec.split(":", 1)[1]} if spec.startswith("builtin:")
                  else {"reference": spec})
        own = None if spec.startswith("builtin:") else kitten_voice_id(Path(spec))
        loras = [None] + [a for a in adapters if a == own or a.startswith("kitten_estilo")]
        for lora in loras:
            for tags in ([False, True] if heard else [False]):
                label = name + ("+etiquetas" if tags else "") + (f"+{lora}" if lora else "")
                configs.append((label, kwargs, tags, lora))

    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, kwargs, tags, lora in configs:
        t0 = time.perf_counter()
        _activate(tts.model, lora)
        (out / label).mkdir(exist_ok=True)
        per_line = []
        for lid, text in texts.items():
            prompt = heard_text(text, heard[lid]) if tags else text
            wav = np.asarray(tts.generate(prompt, normalize=False, **kwargs), dtype=np.float32)
            sf.write(out / label / f"{lid}.wav", wav, tts.sample_rate)
            x16 = librosa.resample(wav, orig_sr=tts.sample_rate, target_sr=16000)
            _, info = asr.transcribe(x16, language=None, condition_on_previous_text=False)
            p_pt = dict(info.all_language_probs or []).get("pt", 0.0)
            segs, _ = asr.transcribe(x16, language="pt", condition_on_previous_text=False)
            hyp = " ".join(s.text for s in segs)
            per_line.append({"id": lid, "cer": round(cer(text, hyp), 3), "p_pt": round(p_pt, 3),
                             "lingua": info.language, "chars_por_s": round(
                                 len(_plain(text)) / max(len(wav) / tts.sample_rate, 0.1), 1),
                             "texto": text, "ouvido": hyp.strip()})
        n = len(per_line)
        row = {"config": label, "cer": round(sum(r["cer"] for r in per_line) / n, 3),
               "p_pt": round(sum(r["p_pt"] for r in per_line) / n, 3),
               "falas_nao_pt": sum(r["lingua"] != "pt" for r in per_line),
               "chars_por_s": round(sum(r["chars_por_s"] for r in per_line) / n, 1),
               "segundos": round(time.perf_counter() - t0, 1)}
        rows.append(row)
        (out / label / "falas.json").write_text(json.dumps(per_line, ensure_ascii=False,
                                                           indent=1), encoding="utf-8")
        print(json.dumps(row, ensure_ascii=False), flush=True)
    _activate(tts.model, None)
    (out / "resumo.json").write_text(json.dumps(
        {"short": short, "asr": ASR, "configs": sorted(rows, key=lambda r: r["cer"])},
        ensure_ascii=False, indent=1), encoding="utf-8")
