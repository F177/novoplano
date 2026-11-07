"""Referências candidatas para a biblioteca de vozes (achado da fatia T1.2b, 2026-11-06).

As vozes desenhadas pelo Qwen3-TTS VoiceDesign soaram artificiais, e toda fala clonada herda o
timbre da referência. Aqui geramos candidatas em outros modelos de licença comercial para o
fundador escolher de ouvido:
- `voxcpm`: VoxCPM2 (Apache-2.0, 48 kHz), voz desenhada por descrição entre parênteses; venv
  `tts-voxcpm`;
- `chatterbox`: Chatterbox Multilingual (MIT), voz própria em português; venv `tts-chatterbox`.
Nenhuma voz de pessoa real é usada como referência (CLAUDE.md).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

TEXTS = {
    "conversa": "Cara, sério, eu não acreditei quando ele me contou. A gente tava ali parado, "
                "e do nada o negócio começou a dar errado.",
    "animado": "Gente, vocês não têm noção! Hoje foi o melhor dia da minha vida, olha isso aqui!",
}
VOICES = {  # id: descrição em português para o VoxCPM2
    "m_jovem": "homem brasileiro de 25 anos, voz média, descontraído, sotaque paulista",
    "m_adulto": "homem brasileiro de 45 anos, voz grave e calorosa, fala calma e firme",
    "m_extra": "homem brasileiro de 35 anos, voz levemente rouca, fala rápida e expressiva",
    "f_jovem": "mulher brasileira de 23 anos, voz clara e animada, tom descontraído",
    "f_adulta": "mulher brasileira de 42 anos, voz firme e acolhedora, fala clara",
    "f_extra": "mulher brasileira de 32 anos, voz expressiva e levemente rouca, sotaque carioca",
}
TAKES = 2


def run_voxcpm(out_dir: Path) -> None:
    import soundfile as sf
    from voxcpm import VoxCPM

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2")
    sr = model.tts_model.sample_rate
    for vid, desc in VOICES.items():
        for style, text in TEXTS.items():
            for take in range(TAKES):
                wav = model.generate(text=f"({desc}){text}")
                sf.write(out_dir / f"voxcpm_{vid}_{style}_{take}.wav", wav, sr)
    print(json.dumps({"modelo": "openbmb/VoxCPM2", "sr": sr,
                      "segundos": round(time.perf_counter() - t0, 1)}), flush=True)


def run_chatterbox(out_dir: Path) -> None:
    import soundfile as sf
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    model = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    for style, text in TEXTS.items():
        for exaggeration in (0.5, 0.8):
            wav = model.generate(text, language_id="pt", exaggeration=exaggeration)
            sf.write(out_dir / f"chatterbox_padrao_{style}_exag{exaggeration}.wav",
                     wav.squeeze(0).cpu().numpy(), model.sr)
    print(json.dumps({"modelo": "ResembleAI/chatterbox multilingual", "sr": model.sr,
                      "segundos": round(time.perf_counter() - t0, 1)}), flush=True)
