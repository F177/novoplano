"""A3b: qual gerador varia a atuação mantendo a voz? (2026-11-08)

O A3 mostrou que as etiquetas do KittenTTS 2 não mudam a ativação (tom + energia) das vozes
prontas. Aqui cada gerador fala o mesmo texto de referência em vários tons, com os controles que
tem, e mede ativação, pronúncia (Whisper) e cara de português. Critério escrito antes: fica o
gerador cuja ativação sobe com o tom pedido e cujo erro de caracteres fica abaixo de 5%.

- `chatterbox` (venv `tts-cbv3`): voz padrão do Chatterbox V3 pt-BR, exaggeration × cfg_weight;
- `voxcpm` (venv `tts-voxcpm`): voz desenhada fixa + instrução de estilo entre parênteses.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from workers.a3_dev import REF_TEXT

CHATTERBOX_GRID = [(0.3, 0.5), (0.5, 0.5), (0.8, 0.4), (1.1, 0.3), (1.5, 0.3)]
VOXCPM_VOICE = "Homem brasileiro de 30 anos, voz média, sotaque paulista"
VOXCPM_STYLES = {"calmo": "calmo e tranquilo", "normal": "conversa natural",
                 "animado": "muito animado e empolgado, falando alto",
                 "bravo": "muito bravo, irritado, gritando",
                 "triste": "triste e cansado, falando baixo"}
TAKES = 2


def _measure(asr: Any, wav: Any, sr: int) -> dict[str, Any]:
    import librosa

    from workers.a3_dev import activation
    from workers.kitten_eval_dev import cer
    from workers.yodas2_dev import prosody

    x16 = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    _, info = asr.transcribe(x16, language=None, condition_on_previous_text=False)
    segs, _ = asr.transcribe(x16, language="pt", condition_on_previous_text=False)
    heard = " ".join(s.text for s in segs).strip()
    return {"cer": round(cer(REF_TEXT, heard), 3),
            "p_pt": round(dict(info.all_language_probs or []).get("pt", 0.0), 3),
            "ativacao": round(activation(prosody(wav, sr)), 2),
            "segundos": round(len(wav) / sr, 2)}


def run(engine: str, out: Path) -> None:
    import os
    import sys

    import numpy as np
    import soundfile as sf
    import torch
    from faster_whisper import WhisperModel

    asr = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    if engine == "chatterbox":
        sys.path.insert(0, os.environ.get("CHATTERBOX_V3_SRC", "/workspace/cbv3_space"))
        from chatterbox.src.chatterbox.tts import ChatterboxTTS

        model = ChatterboxTTS.from_pretrained("cuda")
        settings = [(f"ex{e}_cfg{c}", {"exaggeration": e, "cfg_weight": c})
                    for e, c in CHATTERBOX_GRID]

        def gen(kw: dict[str, Any]) -> tuple[Any, int]:
            return model.generate(REF_TEXT, language_id="pt", **kw).squeeze(0).cpu().numpy(), \
                model.sr
    else:
        from voxcpm import VoxCPM

        model = VoxCPM.from_pretrained("openbmb/VoxCPM2")
        settings = [(name, {"instr": f"{VOXCPM_VOICE}, {style}"})
                    for name, style in VOXCPM_STYLES.items()]

        def gen(kw: dict[str, Any]) -> tuple[Any, int]:
            return model.generate(text=f"({kw['instr']}){REF_TEXT}"), model.tts_model.sample_rate

    for name, kw in settings:
        for take in range(TAKES):
            torch.manual_seed(take)
            wav, sr = gen(kw)
            wav = np.asarray(wav, dtype=np.float32)
            path = out / f"{engine}_{name}_{take}.wav"
            sf.write(path, wav, sr)
            rows.append({"motor": engine, "tom": name, "take": take, "wav": str(path),
                         **_measure(asr, wav, sr)})
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    (out / f"{engine}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
