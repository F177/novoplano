"""Nota automática de naturalidade/qualidade por clipe (2026-11-08). Venv `mos`.

- UTMOSv2 (sarulab-speech, MIT): MOS previsto de 1 a 5.
- Audiobox Aesthetics (Meta, CC-BY-4.0, atribuição): CE (prazer), CU (utilidade), PC
  (complexidade), PQ (qualidade de produção), de 1 a 10.

Só triagem, e só depois de validada contra as notas cegas do fundador (CLAUDE.md: métrica
automática nunca decide).
"""

from __future__ import annotations

import json
from pathlib import Path


def run(wavs: list[Path], out: Path) -> None:
    import utmosv2
    from audiobox_aesthetics.infer import initialize_predictor

    utmos = utmosv2.create_model(pretrained=True)
    aes = initialize_predictor()
    rows = {}
    for i in range(0, len(wavs), 16):
        batch = wavs[i:i + 16]
        scores = aes.forward([{"path": str(p)} for p in batch])
        for p, s in zip(batch, scores, strict=True):
            rows[str(p)] = {"utmos": round(float(utmos.predict(input_path=str(p))), 3),
                            **{k: round(float(v), 3) for k, v in s.items()}}
        print(json.dumps({"feitos": len(rows), "total": len(wavs)}), flush=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
