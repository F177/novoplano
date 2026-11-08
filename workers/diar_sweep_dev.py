"""A1: número de locutores da diarização × rótulo humano (2026-11-08). Venv `asr`.

A diarização (pyannote Community-1, CC-BY-4.0) acertou o número de locutores em 6 dos 20 Shorts
de dev, quase sempre para menos. Aqui o mesmo pipeline roda com vários parâmetros do agrupamento
(limiar e Fa/Fb do VBx; Fb menor = mais locutores) e grava, por Short e combinação, os locutores
com ao menos `MIN_SPEECH_S` de fala. A escolha é feita fora, contra `locutores` de
`evals/sets/shorts40.json` (só dev).
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

MODEL = "pyannote/speaker-diarization-community-1"
MIN_SPEECH_S = 1.0


def run(audio_dir: Path, out: Path, settings: list[str], hf_token: str) -> None:
    """`settings`: combinações "chave=valor,chave=valor" do agrupamento (threshold, Fa, Fb)."""
    import torch
    from pyannote.audio import Pipeline

    pipe = Pipeline.from_pretrained(MODEL, token=hf_token).to(torch.device("cuda"))
    base = pipe.parameters(instantiated=True)
    result: dict[str, dict[str, object]] = {"modelo": MODEL, "padrao": base, "shorts": {}}
    t0 = time.perf_counter()
    for wav in sorted(audio_dir.glob("*.wav")):
        per: dict[str, object] = {}
        for t in [None, *settings]:
            params = copy.deepcopy(base)
            for kv in (t.split(",") if t else []):
                key, value = kv.split("=")
                params["clustering"][key] = float(value)
            pipe.instantiate(params)
            output = pipe(str(wav))
            ann = getattr(output, "speaker_diarization", output)
            talk: dict[str, float] = {}
            for seg, _, spk in ann.itertracks(yield_label=True):
                talk[spk] = talk.get(spk, 0.0) + seg.duration
            per["padrao" if t is None else t] = {
                "locutores": sum(v >= MIN_SPEECH_S for v in talk.values()),
                "fala_por_locutor": {k: round(v, 1) for k, v in talk.items()}}
        result["shorts"][wav.stem] = per
        print(json.dumps({"short": wav.stem, **{k: v["locutores"] for k, v in per.items()},
                          "segundos": round(time.perf_counter() - t0, 1)}), flush=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
