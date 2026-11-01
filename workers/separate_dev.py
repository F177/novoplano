"""Separação provisória para a fatia ponta a ponta (T1.2b): htdemucs, voz × resto. Venv `asr`.

A escolha de verdade (diálogo × M&E, Bandit v2 × RoFormer × htdemucs) é a T2.1. Entrada: wav
44,1 kHz estéreo por Short. Saída: `<short>.vocals.wav` e `<short>.mne.wav`, mesma taxa.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

MODEL = "htdemucs"


def run(audio_dir: Path, out_dir: Path) -> None:
    import soundfile as sf
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    out_dir.mkdir(parents=True, exist_ok=True)
    model = get_model(MODEL).cuda().eval()
    vocals_idx = model.sources.index("vocals")
    for wav in sorted(audio_dir.glob("*.wav")):
        t0 = time.perf_counter()
        audio, sr = sf.read(wav, dtype="float32", always_2d=True)
        if sr != model.samplerate:
            raise ValueError(f"{wav.name}: {sr} Hz, o htdemucs espera {model.samplerate}")
        mix = torch.from_numpy(audio.T).cuda()
        ref = mix.mean(0)
        scale = ref.std() + 1e-8
        with torch.inference_mode():
            sources = apply_model(model, ((mix - ref.mean()) / scale)[None], device="cuda",
                                  split=True, overlap=0.25)[0] * scale + ref.mean()
        vocals = sources[vocals_idx]
        rest = sources.sum(0) - vocals
        sf.write(out_dir / f"{wav.stem}.vocals.wav", vocals.cpu().numpy().T, sr)
        sf.write(out_dir / f"{wav.stem}.mne.wav", rest.cpu().numpy().T, sr)
        print(json.dumps({"short": wav.stem, "modelo": MODEL,
                          "segundos": round(time.perf_counter() - t0, 2)}), flush=True)
