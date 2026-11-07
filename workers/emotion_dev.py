"""Emoção de cada fala ouvida no áudio original em inglês (2026-11-07). Venv `llm` (vLLM).

As notas de entrega do roteiro vêm só do texto e deram etiquetas fracas. Aqui um modelo que ouve
recebe o trecho de voz original de cada fala (stem de voz) e a transcrição, e diz como a fala é
dita: uma das emoções que o KittenTTS 2 reconhece, a intensidade e se há risada.
Saída por Short: `<short>.emotion.json` com {id: {emotion, intensity, laugh, why}}.
"""

from __future__ import annotations

import base64
import io
import json
import re
import time
from pathlib import Path
from typing import Any

EMOTIONS = ("angry", "contemplative", "excited", "joyful", "mundane", "nervous", "sad", "stern",
            "surprised", "tender")
PROMPT = (
    "You hear one speaker in a clip from a social media video. Transcript: \"{text}\"\n"
    "Judge HOW it is said (tone of voice, energy, pitch, speed), not what the words mean.\n"
    "Pick one emotion from: " + ", ".join(EMOTIONS) + " (mundane = neutral, everyday tone).\n"
    "Intensity: 1 = slight, 2 = clear, 3 = strong. laugh = true only if the speaker laughs.\n"
    'Answer only JSON: {{"emotion": "...", "intensity": 1, "laugh": false, "why": "few words"}}'
)
PAD_S = 0.15


def parse_answer(raw: str) -> dict[str, Any]:
    """Lê a resposta do modelo; emoção fora da lista vira `mundane`, intensidade fica em 1–3."""
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        data = {}
    emotion = str(data.get("emotion", "")).strip().lower()
    try:
        intensity = int(data.get("intensity", 1))
    except (TypeError, ValueError):
        intensity = 1
    return {"emotion": emotion if emotion in EMOTIONS else "mundane",
            "intensity": min(3, max(1, intensity)), "laugh": data.get("laugh") is True,
            "why": str(data.get("why", ""))[:80], "valid": emotion in EMOTIONS}


def _clip_b64(vocals: Any, sr: int, start: float, end: float) -> str:
    import librosa
    import soundfile as sf

    a, b = max(0, int((start - PAD_S) * sr)), int((end + PAD_S) * sr)
    mono = librosa.resample(vocals[a:b].mean(axis=1), orig_sr=sr, target_sr=16000)
    buf = io.BytesIO()
    sf.write(buf, mono, 16000, format="WAV")
    return base64.b64encode(buf.getvalue()).decode()


def run(work_dir: Path, out_dir: Path, model: str) -> None:
    import soundfile as sf
    from vllm import LLM, SamplingParams

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    llm = LLM(model, max_model_len=4096, gpu_memory_utilization=0.9, max_num_seqs=32,
              limit_mm_per_prompt={"audio": 1})
    params = SamplingParams(temperature=0.0, max_tokens=120)
    for short in json.loads((work_dir / "shorts.json").read_text(encoding="utf-8")):
        lines = json.loads((work_dir / "lines" / f"{short}.lines.json").read_text(
            encoding="utf-8"))["lines"]
        vocals, sr = sf.read(work_dir / "stems" / f"{short}.vocals.wav", dtype="float32",
                             always_2d=True)
        convs = [[{"role": "user", "content": [
            {"type": "audio_url", "audio_url": {
                "url": "data:audio/wav;base64," + _clip_b64(vocals, sr, ln["start"], ln["end"])}},
            {"type": "text", "text": PROMPT.format(text=ln["source_text"])}]}] for ln in lines]
        outs = llm.chat(convs, params)
        result = {ln["id"]: {**parse_answer(o.outputs[0].text), "text": ln["source_text"]}
                  for ln, o in zip(lines, outs, strict=True)}
        (out_dir / f"{short}.emotion.json").write_text(json.dumps(
            {"modelo": model, "parametros": {"temperature": 0.0}, "falas": result},
            ensure_ascii=False, indent=1), encoding="utf-8")
        counts: dict[str, int] = {}
        for r in result.values():
            counts[r["emotion"]] = counts.get(r["emotion"], 0) + 1
        print(json.dumps({"short": short, "emocoes": counts,
                          "invalidas": sum(not r["valid"] for r in result.values()),
                          "segundos": round(time.perf_counter() - t0, 1)}), flush=True)
