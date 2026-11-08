"""E2 — escada de qualidade: o que cada etapa faz com o som (2026-11-08). Venv `tts-kitten`.

Para algumas falas, a mesma síntese passa etapa por etapa (cru → corte de silêncio → stretch de
12% → marca d'água → nível e reamostragem para 44,1 kHz) e cada etapa é gravada e medida contra a
anterior: pico e amostras cortadas, banda útil (99% da energia), e — para a marca d'água, que é
somada ao sinal — a relação sinal/marca em dB (marca audível se ficar perto do sinal).
Os arquivos ficam para escuta: `<fala>_<n>_<etapa>.wav`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def band99(x: Any, sr: int) -> int:
    import numpy as np
    from scipy import signal

    f, _, z = signal.stft(x, fs=sr, nperseg=2048)
    p = (np.abs(z) ** 2).mean(axis=1)
    c = np.cumsum(p) / (p.sum() + 1e-12)
    return int(f[np.searchsorted(c, 0.99)])


def run(texts: list[str], out: Path, voice: str = "Portuguese") -> None:
    import librosa
    import numpy as np
    import soundfile as sf
    from audioseal import AudioSeal
    from kittenml import KittenTTS

    from workers.slice_dub import OUT_SR, WATERMARK_MODEL, _stretch, _trim, _watermark

    tts = KittenTTS("KittenML/kitten-tts-2")
    marker = AudioSeal.load_generator(WATERMARK_MODEL).cuda().eval()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for n, text in enumerate(texts):
        sr = tts.sample_rate
        raw = np.asarray(tts.generate(text, voice=voice, normalize=False), dtype=np.float32)
        trimmed = _trim(raw)
        stretched = _stretch(trimmed, sr, 1.12)
        marked = _watermark(marker, stretched, sr)
        wm = marked - stretched
        final = librosa.resample(marked, orig_sr=sr, target_sr=OUT_SR)
        stages = [("1_cru", raw, sr), ("2_corte", trimmed, sr), ("3_stretch12", stretched, sr),
                  ("4_marca", marked, sr), ("5_44k", final, OUT_SR)]
        row: dict[str, Any] = {"fala": n, "texto": text}
        for name, x, rate in stages:
            sf.write(out / f"fala{n}_{name}.wav", x, rate, subtype="FLOAT")
            row[name] = {"pico": round(float(np.abs(x).max()), 3),
                         "cortadas": int((np.abs(x) > 0.999).sum()), "banda99_hz": band99(x, rate)}
        sig = float(np.mean(stretched ** 2)) + 1e-12
        row["marca_snr_db"] = round(10 * np.log10(sig / (float(np.mean(wm ** 2)) + 1e-12)), 1)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    (out / "e2.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
