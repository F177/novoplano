"""Motor "atuação" (2026-11-08): atuação de trechos reais + voz fixa por personagem.

Evidência (escutas cegas do fundador): a energia da referência passa para a fala sintetizada
(E1-a, 11 de 12 com referência animada clara); a conversão de voz do Chatterbox para uma voz
limpa melhora a qualidade sem perder a emoção (E1-e: qualidade 6×0, expressividade 3×4).

Por fala: escolhe no banco (frases do YODAS2 com medidas de prosódia) um trecho do mesmo gênero
cuja ativação relativa (z dentro do banco) é a mais próxima da ativação relativa da fala original
(z dentro do Short); o Chatterbox V3 pt-BR diz o texto clonando esse trecho; a conversão de voz
troca o timbre para a voz-alvo do personagem (saída de uma voz pronta do KittenTTS 2).
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

MIN_S, MAX_S = 4.0, 12.0
FEMALE_P25_HZ = 165.0  # por vídeo: o tom de gente animada engana o F0 de um trecho só


def zscores(values: list[float]) -> list[float]:
    mu = statistics.fmean(values) if values else 0.0
    sd = statistics.pstdev(values) if len(values) > 1 else 0.0
    return [(v - mu) / sd if sd else 0.0 for v in values]


def load_bank(manifest: Path) -> dict[str, list[dict[str, Any]]]:
    """Banco por gênero, com a ativação relativa (z) de cada trecho dentro do seu gênero."""
    from workers.a3_dev import activation

    rows = [json.loads(x) for x in manifest.read_text(encoding="utf-8").splitlines()]
    f0s: dict[str, list[float]] = {}
    for r in rows:
        if r["f0_mediano"] > 0:
            f0s.setdefault(r["video"], []).append(r["f0_mediano"])
    gender = {v: "f" for v, fs in f0s.items()
              if sorted(fs)[len(fs) // 4] > FEMALE_P25_HZ}
    bank: dict[str, list[dict[str, Any]]] = {"m": [], "f": []}
    for r in rows:
        if MIN_S <= r["segundos"] <= MAX_S and r.get("valid", True) and r["video"] in f0s:
            bank[gender.get(r["video"], "m")].append(
                {**r, "ativacao": activation(r)})
    for clips in bank.values():
        for c, z in zip(clips, zscores([c["ativacao"] for c in clips]), strict=True):
            c["z"] = z
    return bank


def choose(bank: list[dict[str, Any]], z: float, avoid: set[str]) -> dict[str, Any]:
    """Trecho de ativação relativa mais próxima de `z`, evitando os já usados em sequência."""
    pool = [c for c in bank if c["id"] not in avoid] or bank
    return min(pool, key=lambda c: abs(c["z"] - z))


TARGET_TEXT = ("Olha, eu vou te falar uma coisa: ontem eu cheguei em casa tarde, cansado, e ainda "
               "tive que resolver um monte de problema. Mas tudo bem, amanhã é outro dia.")


def make_targets(out: Path) -> None:
    """Uma gravação limpa de cada voz pronta pt do KittenTTS 2: o timbre-alvo da conversão.
    Venv `tts-kitten`. (Saída do modelo; a licença Stellon dá a posse da saída ao usuário.)"""
    import numpy as np
    import soundfile as sf
    from kittenml import KittenTTS

    from workers.slice_dub import KITTEN_READY

    tts = KittenTTS("KittenML/kitten-tts-2")
    out.mkdir(parents=True, exist_ok=True)
    for voice in [v for pool in KITTEN_READY.values() for v in pool]:
        wav = np.asarray(tts.generate(TARGET_TEXT, voice=voice), dtype=np.float32)
        sf.write(out / f"{voice}.wav", wav, tts.sample_rate)
        print(json.dumps({"alvo": voice, "segundos": round(len(wav) / tts.sample_rate, 1)}),
              flush=True)


def engine(targets: Path) -> tuple[Any, dict[str, Any]]:
    """Motor para `slice_dub`: Chatterbox V3 pt-BR clona o trecho de atuação de cada fala e a
    conversão de voz leva ao timbre-alvo do personagem. Venv `tts-cbv3`."""
    import os
    import sys
    import tempfile

    import soundfile as sf

    sys.path.insert(0, os.environ.get("CHATTERBOX_V3_SRC", "/workspace/cbv3_space"))
    from chatterbox.src.chatterbox.tts import ChatterboxTTS
    from chatterbox.src.chatterbox.vc import ChatterboxVC

    from workers.slice_dub import KITTEN_READY

    tts = ChatterboxTTS.from_pretrained("cuda")
    vc = ChatterboxVC.from_pretrained("cuda")

    def synth(vid: str, texts: list[str], styles: list[dict[str, Any]]) -> tuple[list[Any], int]:
        outs = []
        with tempfile.TemporaryDirectory() as tmp:
            for i, (text, st) in enumerate(zip(texts, styles, strict=True)):
                wav = tts.generate(text, audio_prompt_path=st["ref"], language_id="pt",
                                   exaggeration=0.5, cfg_weight=0.5, temperature=0.8)
                path = Path(tmp) / f"{i}.wav"
                sf.write(path, wav.squeeze(0).cpu().numpy(), tts.sr)
                outs.append(vc.generate(str(path), target_voice_path=str(targets / f"{vid}.wav"))
                            .squeeze(0).numpy())
        return outs, vc.sr

    return synth, {"tts": "Chatterbox V3 pt-BR (atuação) + ChatterboxVC (timbre)",
                   "alvos": str(targets), "pools": {g: list(v) for g, v in KITTEN_READY.items()}}
