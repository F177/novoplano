"""A1b: locutor por fala inteira, agrupando a voz de cada frase (2026-11-08). Venv `tts-cbv3`.

A diarização palavra a palavra troca a pessoa no meio da conversa (o fundador: "constante troca
de vozes no Short"), e mexer nos parâmetros do pyannote não ajudou (A1). Aqui cada fala vira um
embedding de locutor (VoiceEncoder do Chatterbox, MIT) tirado do stem de voz, e as falas são
agrupadas por similaridade (aglomerativo, cosseno, ligação média) em `k` locutores. Em dev, `k` é o
número rotulado pelo fundador (oráculo, só para isolar a pergunta "agrupar por frase resolve?");
em produção, `k` terá de ser estimado. Voz de telefone tem embedding próprio e tende a virar grupo.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

MIN_CLIP_S = 0.6  # fala mais curta que isto herda o locutor da fala vizinha mais parecida no tempo


def relabel(groups: list[int], order: list[int]) -> list[str]:
    """Rótulos SPEAKER_00, 01… pela ordem em que cada grupo aparece."""
    names: dict[int, str] = {}
    out = []
    for i in order:
        g = groups[i]
        names.setdefault(g, f"SPEAKER_{len(names):02d}")
        out.append(names[g])
    return out


def run(work: Path, out_dir: Path, counts: dict[str, int]) -> None:
    import librosa
    import numpy as np
    from sklearn.cluster import AgglomerativeClustering

    sys.path.insert(0, os.environ.get("CHATTERBOX_V3_SRC", "/workspace/cbv3_space"))
    from chatterbox.src.chatterbox.tts import ChatterboxTTS

    ve = ChatterboxTTS.from_pretrained("cuda").ve
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    for path in sorted((work / "lines").glob("*.lines.json")):
        short = path.name.removesuffix(".lines.json")
        rec = json.loads(path.read_text(encoding="utf-8"))
        lines = rec["lines"]
        vocals, sr = librosa.load(str(work / "stems" / f"{short}.vocals.wav"), sr=16000)
        embs, ok = [], []
        for ln in lines:
            clip = vocals[int(ln["start"] * sr):int(ln["end"] * sr)]
            if len(clip) >= MIN_CLIP_S * sr:
                v = ve.embeds_from_wavs([clip], sample_rate=16000)[0]
                embs.append(v / (np.linalg.norm(v) + 1e-8))
                ok.append(True)
            else:
                embs.append(None)
                ok.append(False)
        idx = [i for i, o in enumerate(ok) if o]
        k = max(1, min(counts.get(short, 2), len(idx)))
        groups = [0] * len(lines)
        if len(idx) >= 2 and k >= 2:
            labels = AgglomerativeClustering(n_clusters=k, metric="cosine",
                                             linkage="average").fit_predict(
                np.stack([embs[i] for i in idx]))
            for i, g in zip(idx, labels, strict=True):
                groups[i] = int(g)
        for i, o in enumerate(ok):  # fala curta: herda da fala com voz medida mais próxima
            if not o and idx:
                near = min(idx, key=lambda j: abs(lines[j]["start"] - lines[i]["start"]))
                groups[i] = groups[near]
        new = relabel(groups, list(range(len(lines))))
        changed = sum(a != b["speaker"] for a, b in zip(new, lines, strict=True))
        for ln, spk in zip(lines, new, strict=True):
            ln["speaker_diarizacao"] = ln["speaker"]
            ln["speaker"] = spk
        rec["locutor_por_fala"] = {"k": k, "metodo": "VoiceEncoder Chatterbox + aglomerativo"}
        (out_dir / path.name).write_text(json.dumps(rec, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
        report[short] = {"falas": len(lines), "k": k, "falas_com_locutor_trocado": changed,
                         "diarizacao_locutores": len({ln["speaker_diarizacao"] for ln in lines})}
        print(json.dumps({"short": short, **report[short]}), flush=True)
    (out_dir / "relatorio.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
