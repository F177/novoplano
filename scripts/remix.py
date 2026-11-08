"""Remixa uma dublagem da fatia com a mixagem casada ao original, nesta máquina (sem GPU).

    python -m scripts.remix --work .cache/slice3 --short mS13Z_za4t0 \\
        --report <...report.json> --mix <...mix.wav> --out <saida.mp4>

Parte do mix que o Pod gerou (M&E + fala dublada) e do relatório com o tempo de cada fala, e
aplica `packages.pipeline.mix`: timbre do microfone igualado por locutor, filtro de telefone onde
a fala original soa como telefone, fala que é só interjeição ("Ugh.") com o som original, e
risadas/suspiros/respirações do original de volta onde não há fala dublada.

A marca d'água foi aplicada na síntese; EQ e filtro de telefone podem enfraquecê-la. Uso de
escuta interna; para sair daqui, a marca é reaplicada depois da mixagem (invariante 9).
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from packages.pipeline.mix import (
    apply_eq,
    average_spectrum_db,
    eq_curve,
    fade,
    is_phone,
    nonverbal_spans,
    phone_filter,
)

ROOT = Path(__file__).resolve().parents[1]
EN_PROFILE = ROOT / "evals" / "languages" / "en.json"


def is_interjection(text: str, interjections: set[str]) -> bool:
    bare = re.sub(r"[^\w\s'-]", "", text.casefold()).strip()
    return bare in interjections


def remix(work: Path, short: str, report_path: Path, mix_path: Path, words_path: Path,
          out: Path, eq: bool = True, phone: bool = True, interjections: bool = True,
          nonverbal: bool = True, phone_speakers: list[str] | None = None,
          original_db: float | None = None, voice_track: Path | None = None) -> dict[str, Any]:
    import soundfile as sf

    from workers.slice_dub import _loudnorm_mux

    mne, sr = sf.read(work / "stems" / f"{short}.mne.wav", dtype="float32", always_2d=True)
    voc, _ = sf.read(work / "stems" / f"{short}.vocals.wav", dtype="float32", always_2d=True)
    voc = voc.mean(axis=1)
    mix, mix_sr = sf.read(mix_path, dtype="float32", always_2d=True)
    if mix_sr != sr:
        raise ValueError(f"mix em {mix_sr} Hz, stems em {sr} Hz")
    n = min(len(mix), len(mne))
    dub = (mix[:n] - mne[:n]).mean(axis=1)
    if voice_track is not None:  # voz dublada substituta (ex.: depois de um realce de fala)
        import librosa

        alt, alt_sr = sf.read(voice_track, dtype="float32", always_2d=True)
        alt = alt.mean(axis=1)
        if alt_sr != sr:
            alt = librosa.resample(alt, orig_sr=alt_sr, target_sr=sr)
        dub = np.pad(alt, (0, max(0, n - len(alt))))[:n]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    lines = {ln["id"]: ln for ln in json.loads(
        (work / "lines" / f"{short}.lines.json").read_text(encoding="utf-8"))["lines"]}
    inter = set(json.loads(EN_PROFILE.read_text(encoding="utf-8"))["interjeicoes"])

    def span(a: float, b: float) -> slice:
        return slice(max(0, int(a * sr)), min(n, int(b * sr)))

    placed = {}
    for r in report["linhas"]:
        length = r["duracoes"][r["variante"]] / r["stretch"]
        placed[r["id"]] = (r["inicio"], r["inicio"] + length)
    kind: dict[str, str] = {}
    for r in report["linhas"]:
        ln = lines[r["id"]]
        orig = voc[span(ln["start"], ln["end"])]
        if interjections and is_interjection(ln["source_text"], inter):
            kind[r["id"]] = "interjeicao"
        elif phone and (r["speaker"] in phone_speakers if phone_speakers
                        else is_phone(orig, sr)):
            kind[r["id"]] = "telefone"
        else:
            kind[r["id"]] = "normal"

    out_dub = dub.copy()
    curves = {}
    if eq:
        for speaker in sorted({r["speaker"] for r in report["linhas"]}):
            ids = [r["id"] for r in report["linhas"]
                   if r["speaker"] == speaker and kind[r["id"]] == "normal"]
            if not ids:
                continue
            src = np.concatenate([dub[span(*placed[i])] for i in ids])
            tgt = np.concatenate([voc[span(lines[i]["start"], lines[i]["end"])] for i in ids])
            curve = eq_curve(average_spectrum_db(src, sr), average_spectrum_db(tgt, sr), sr)
            curves[speaker] = {"max_db": round(float(np.max(np.abs(curve))), 1)}
            for i in ids:
                s = span(*placed[i])
                out_dub[s] = apply_eq(dub[s], sr, curve)
    for i, k in kind.items():
        s = span(*placed[i])
        if k == "telefone":
            out_dub[s] = phone_filter(dub[s], sr)
        elif k == "interjeicao":
            out_dub[s] = 0.0
            o = span(lines[i]["start"], lines[i]["end"])
            out_dub[o] += fade(voc[o], sr)

    restored = []
    if nonverbal:
        words = [(w["start"], w["end"]) for w in json.loads(
            words_path.read_text(encoding="utf-8"))["words"]]
        busy = list(placed.values()) + [(ln["start"], ln["end"]) for ln in lines.values()]
        for a, b in nonverbal_spans(voc[:n], sr, words):
            if any(a < y and x < b for x, y in busy):
                continue
            s = span(a, b)
            out_dub[s] += fade(voc[s], sr)
            restored.append((a, b))

    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "mix.wav"
        bed = out_dub.copy()
        if original_db is not None:  # voice-over: a voz original fica audível por baixo
            bed = bed + voc[:n] * float(10 ** (original_db / 20))
        sf.write(wav, mne[:n] + bed[:, None], sr, subtype="FLOAT")
        loud = _loudnorm_mux(work / "video" / f"{short}.mp4", wav, out)
    summary = {"origem": str(mix_path), "eq_por_locutor": curves,
               "telefone": [i for i, k in kind.items() if k == "telefone"],
               "interjeicao_original": [i for i, k in kind.items() if k == "interjeicao"],
               "nao_verbais_devolvidos": restored,
               "loudness_entrada": {k: v for k, v in loud.items() if k.startswith("input")}}
    out.with_suffix(".remix.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                              encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Remixa a dublagem casada ao original")
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--short", required=True)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--mix", required=True, type=Path)
    parser.add_argument("--words", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    for flag in ("eq", "telefone", "interjeicao", "nao-verbal"):
        parser.add_argument(f"--sem-{flag}", action="store_true")
    parser.add_argument("--voz", type=Path, help="voz dublada substituta (wav)")
    parser.add_argument("--original-db", type=float,
                        help="voice-over: soma a voz original neste nível (ex.: -12)")
    parser.add_argument("--telefone-locutor", action="append",
                        help="filtro de telefone só nas falas deste locutor (em vez de detectar)")
    args = parser.parse_args(argv)
    words = args.words or ROOT / ".cache" / "t12" / "words" / f"{args.short}.words.json"
    summary = remix(args.work, args.short, args.report, args.mix, words, args.out,
                    eq=not args.sem_eq, phone=not args.sem_telefone,
                    interjections=not args.sem_interjeicao, nonverbal=not args.sem_nao_verbal,
                    phone_speakers=args.telefone_locutor, original_db=args.original_db,
                    voice_track=args.voz)
    print(json.dumps({k: v for k, v in summary.items() if k != "loudness_entrada"},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
