"""Separação provisória para a fatia ponta a ponta (T1.2b): voz × resto.

- `htdemucs` (MIT), venv `asr`: a primeira versão; deixa inglês no fundo (achado herdado).
- `roformer` (2026-11-07), venv `sep`: Mel-Band RoFormer vocals de Kimberley Jensen (tag MIT,
  https://huggingface.co/KimberleyJSN/melbandroformer), pelo pacote audio-separator (MIT). Os
  ajustes de terceiros da mesma família (unwa, gabox, viperx) ficam fora: licença não declarada.

A escolha de verdade (diálogo × M&E, Bandit v2 × RoFormer × htdemucs) é a T2.1. Entrada: wav
44,1 kHz estéreo por Short. Saída: `<short>.vocals.wav` e `<short>.mne.wav`, mesma taxa.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

MODEL = "htdemucs"
ROFORMER = "vocals_mel_band_roformer.ckpt"


def run(audio_dir: Path, out_dir: Path, model_name: str = "htdemucs") -> None:
    if model_name == "roformer":
        return run_roformer(audio_dir, out_dir)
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


def run_roformer(audio_dir: Path, out_dir: Path) -> None:
    import tempfile

    import soundfile as sf
    from audio_separator.separator import Separator

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        separator = Separator(output_dir=tmp, output_format="WAV", sample_rate=44100)
        separator.load_model(model_filename=ROFORMER)
        for wav in sorted(audio_dir.glob("*.wav")):
            t0 = time.perf_counter()
            _, sr = sf.read(wav, frames=1)
            outputs = [Path(tmp) / Path(p).name for p in separator.separate(str(wav))]
            vocals = next(p for p in outputs if "(vocals)" in p.name.lower())
            other = next(p for p in outputs if p != vocals)
            for src, kind in ((vocals, "vocals"), (other, "mne")):
                audio, out_sr = sf.read(src, dtype="float32", always_2d=True)
                if out_sr != sr:
                    raise ValueError(f"{src.name}: {out_sr} Hz, entrada em {sr} Hz")
                sf.write(out_dir / f"{wav.stem}.{kind}.wav", audio, sr)
                src.unlink()
            print(json.dumps({"short": wav.stem, "modelo": ROFORMER,
                              "segundos": round(time.perf_counter() - t0, 2)}), flush=True)
