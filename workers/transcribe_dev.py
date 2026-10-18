"""Transcrição provisória para a Fase 1 (T1.2): WhisperX large-v3 + pyannote Community-1.

Não é a T2.2: roda no áudio original (sem separação), sem Parakeet e sem flags. Grava por Short
as palavras com tempo e locutor, no formato de `packages.pipeline.lines.Word`. Roda no venv `asr`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

ASR_MODEL = "large-v3"
DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"


def _fill_gaps(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """WhisperX deixa sem tempo palavras que o alinhador não acha (números, siglas): herdam do
    vizinho. Sem locutor, herdam o locutor da anterior (ou da seguinte, no começo)."""
    for i, w in enumerate(words):
        if "start" not in w:
            prev_end = words[i - 1].get("end") if i else None
            nxt = next((x["start"] for x in words[i + 1:] if "start" in x), None)
            start = prev_end if prev_end is not None else (nxt or 0.0)
            w["start"], w["end"] = start, max(start, nxt if nxt is not None else start)
    known = [w.get("speaker") for w in words]
    first = next((s for s in known if s), "SPEAKER_00")
    current = first
    for w in words:
        current = w.get("speaker") or current
        w["speaker"] = current
    return words


def run(audio_paths: list[Path], out_dir: Path, hf_token: str) -> None:
    import torch
    import whisperx
    from whisperx.diarize import DiarizationPipeline

    device = "cuda"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    asr = whisperx.load_model(ASR_MODEL, device, compute_type="float16", language="en",
                              asr_options={"condition_on_previous_text": False})
    align_model, align_meta = whisperx.load_align_model(language_code="en", device=device)
    diarize = DiarizationPipeline(model_name=DIARIZATION_MODEL, token=hf_token, device=device)
    load_s = time.perf_counter() - t0

    for path in audio_paths:
        t1 = time.perf_counter()
        audio = whisperx.load_audio(str(path))
        result = asr.transcribe(audio, batch_size=16, language="en")
        result = whisperx.align(result["segments"], align_model, align_meta, audio, device,
                                return_char_alignments=False)
        result = whisperx.assign_word_speakers(diarize(audio), result)
        words = _fill_gaps([dict(w) for seg in result["segments"] for w in seg.get("words", [])])
        record = {
            "short": path.stem,
            "words": [{"text": w["word"], "start": round(w["start"], 3),
                       "end": round(w["end"], 3), "speaker": w["speaker"],
                       "confidence": w.get("score")} for w in words if w.get("word", "").strip()],
            "audio_seconds": round(len(audio) / 16000, 2),
            "meta": {"asr": f"whisperx {ASR_MODEL}", "diarization": DIARIZATION_MODEL,
                     "condition_on_previous_text": False,
                     "torch": torch.__version__, "segundos": round(time.perf_counter() - t1, 2),
                     "carga_modelos_s": round(load_s, 2)},
        }
        (out_dir / f"{path.stem}.words.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({"short": path.stem, "palavras": len(record["words"]),
                          "segundos": record["meta"]["segundos"]}), flush=True)
