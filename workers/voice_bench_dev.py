"""Benchmark de timbre com as vozes embutidas de cada modelo (2026-11-06).

As vozes desenhadas (Qwen3-TTS VoiceDesign, VoxCPM2) foram reprovadas de ouvido, então cada modelo
fala com as próprias vozes de português. Mesmas falas para todos; o fundador dá nota cega.
Cada engine roda no seu venv:
- `kitten`: KittenTTS 2, voz `Portuguese` (normal e preset expressivo); venv `tts-kitten`;
- `kokoro`: Kokoro 82M, vozes pt-BR `pf_dora`, `pm_alex`, `pm_santa`; venv `tts-kokoro`;
- `qwen`: Qwen3-TTS 1.7B CustomVoice, `Ryan` e `Serena` falando português; venv `tts`;
- `chatterbox`: Chatterbox Multilingual, voz própria em português; venv `tts-chatterbox`.
Saída: `<engine>__<voz>__<nn>.wav` e uma linha JSON por engine com modelo e tempo.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


def _save(out_dir: Path, engine: str, voice: str, idx: int, wav: Any, sr: int) -> None:
    import numpy as np
    import soundfile as sf

    sf.write(out_dir / f"{engine}__{voice}__{idx:02d}.wav", np.asarray(wav, dtype=np.float32), sr)


def _kitten(texts: list[str], out_dir: Path) -> str:
    from kittenml import KittenTTS

    model = KittenTTS("KittenML/kitten-tts-2")
    for i, text in enumerate(texts):
        _save(out_dir, "kitten", "portuguese", i,
              model.generate(text, voice="Portuguese", normalize=False), model.sample_rate)
        _save(out_dir, "kitten", "portuguese-expressivo", i,
              model.generate(text, voice="Portuguese", preset="expressive", normalize=False),
              model.sample_rate)
    return "KittenML/kitten-tts-2"


def _kokoro(texts: list[str], out_dir: Path) -> str:
    import numpy as np
    from kokoro import KPipeline

    pipe = KPipeline(lang_code="p", repo_id="hexgrad/Kokoro-82M")
    for voice in ("pf_dora", "pm_alex", "pm_santa"):
        for i, text in enumerate(texts):
            chunks = [np.asarray(audio) for _, _, audio in pipe(text, voice=voice)]
            _save(out_dir, "kokoro", voice, i, np.concatenate(chunks), 24000)
    return "hexgrad/Kokoro-82M"


def _qwen(texts: list[str], out_dir: Path) -> str:
    import torch
    from qwen_tts import Qwen3TTSModel

    name = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    model = Qwen3TTSModel.from_pretrained(name, device_map="cuda:0", dtype=torch.bfloat16,
                                          attn_implementation="sdpa")
    for speaker in ("Ryan", "Serena"):
        wavs, sr = model.generate_custom_voice(text=texts, language=["Portuguese"] * len(texts),
                                               speaker=[speaker] * len(texts))
        for i, wav in enumerate(wavs):
            _save(out_dir, "qwen", speaker.lower(), i, wav, sr)
    return name


def _chatterbox(texts: list[str], out_dir: Path) -> str:
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    model = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    for i, text in enumerate(texts):
        wav = model.generate(text, language_id="pt")
        _save(out_dir, "chatterbox", "padrao-pt", i, wav.squeeze(0).cpu().numpy(), model.sr)
    return "ResembleAI/chatterbox (multilingual)"


def _kitten_clone(texts: list[str], out_dir: Path, refs: list[Path]) -> str:
    from kittenml import KittenTTS

    model = KittenTTS("KittenML/kitten-tts-2")
    for ref in refs:
        for i, text in enumerate(texts):
            _save(out_dir, "kitten", f"clone-{ref.stem}", i,
                  model.generate(text, reference=str(ref), normalize=False), model.sample_rate)
    return "KittenML/kitten-tts-2"


def _chatterbox_clone(texts: list[str], out_dir: Path, refs: list[Path]) -> str:
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    model = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    for ref in refs:
        for i, text in enumerate(texts):
            wav = model.generate(text, language_id="pt", audio_prompt_path=str(ref))
            _save(out_dir, "chatterbox", f"clone-{ref.stem}", i, wav.squeeze(0).cpu().numpy(),
                  model.sr)
    return "ResembleAI/chatterbox (multilingual)"


ENGINES = {"kitten": _kitten, "kokoro": _kokoro, "qwen": _qwen, "chatterbox": _chatterbox}
CLONE_ENGINES = {"kitten-clone": _kitten_clone, "chatterbox-clone": _chatterbox_clone}


def run(engine: str, texts_path: Path, out_dir: Path, refs: list[Path] | None = None) -> None:
    texts = json.loads(texts_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if engine in CLONE_ENGINES:
        if not refs:
            raise SystemExit(f"{engine} precisa de --ref")
        model = CLONE_ENGINES[engine](texts, out_dir, refs)
    else:
        model = ENGINES[engine](texts, out_dir)
    print(json.dumps({"engine": engine, "modelo": model, "falas": len(texts),
                      "segundos": round(time.perf_counter() - t0, 1)}), flush=True)
