"""Realce de fala na voz dublada antes da mixagem (2026-11-08).

- `resemble` (venv `enh-re`): Resemble Enhance (MIT), redução de ruído + restauração de banda
  e distorção, treinado em fala de estúdio a 44,1 kHz;
- `lava` (venv `enh-lava`): LavaSR (Apache-2.0), restauração e super-resolução para 48 kHz.

Só a faixa de voz é realçada; o fundo (M&E) fica intacto. A marca d'água pode não sobreviver ao
realce: uso de escuta interna.
"""

from __future__ import annotations

import json
import time
from pathlib import Path


def run(model: str, wavs: list[Path], out: Path) -> None:
    import soundfile as sf
    import torch

    out.mkdir(parents=True, exist_ok=True)
    if model == "resemble":
        import torchaudio
        from resemble_enhance.enhancer.inference import enhance

        for w in wavs:
            t0 = time.perf_counter()
            x, sr = torchaudio.load(str(w))
            y, new_sr = enhance(x.mean(dim=0), sr, "cuda", nfe=64, solver="midpoint",
                                lambd=0.5, tau=0.5)
            sf.write(out / f"{w.stem}.resemble.wav", y.cpu().numpy(), new_sr, subtype="FLOAT")
            print(json.dumps({"arquivo": w.name, "sr": new_sr,
                              "segundos": round(time.perf_counter() - t0, 1)}), flush=True)
    else:
        from LavaSR.model import LavaEnhance2

        lava = LavaEnhance2("YatharthS/LavaSR", "cuda")
        for w in wavs:
            t0 = time.perf_counter()
            x, _ = lava.load_audio(str(w))
            with torch.no_grad():
                y = lava.enhance(x, denoise=True).cpu().numpy().squeeze()
            sf.write(out / f"{w.stem}.lava.wav", y, 48000, subtype="FLOAT")
            print(json.dumps({"arquivo": w.name, "sr": 48000,
                              "segundos": round(time.perf_counter() - t0, 1)}), flush=True)
