"""Dublagem da fatia ponta a ponta (T1.2b). Venv `tts`.

Componentes provisórios, um por etapa, para ouvir onde está o gargalo:
- vozes: Qwen3-TTS VoiceDesign cria uma referência por voz; a síntese clona essa referência com o
  Qwen3-TTS Base (sem estilos por emoção ainda);
- casting: gênero de cada locutor pelo F0 mediano no stem de voz; vozes distintas por Short;
- timing: `packages.pipeline.timing.plan_line`, uma fala por vez, stretch ≤ 12%, estouro medido;
- marca d'água AudioSeal em toda fala sintetizada (invariante 9);
- mix: fala com o nível do original sobre o stem sem voz; −14 LUFS / −1 dBTP no remux (ffmpeg).
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

from packages.pipeline.timing import plan_line
from packages.ptbr.normalize import normalize

DESIGN_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
CLONE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
WATERMARK_MODEL = "audioseal_wm_16bits"
LANGUAGE = "Portuguese"
# Quartil inferior do F0: fala agitada sobe a mediana de homens para 170–185 Hz (achado na
# fatia, 2026-11-06). Não calibrado; a T2.3 troca isto por classificador de gênero.
FEMALE_F0_P25_HZ = 170.0
REF_TEXT = ("Fala, galera! Hoje eu vou contar uma história que aconteceu comigo semana passada, "
            "e vocês não vão acreditar no final.")
VOICES = [  # (id, gênero, descrição para o VoiceDesign)
    ("m_jovem", "m", "Young Brazilian man in his twenties from São Paulo, casual and energetic, "
                     "clear medium-pitched voice, natural Brazilian Portuguese accent."),
    ("m_adulto", "m", "Brazilian man in his forties, deep warm voice, confident and calm, "
                      "natural Brazilian Portuguese accent from Rio de Janeiro."),
    ("m_extra", "m", "Brazilian man in his thirties, slightly raspy voice, expressive and fast "
                     "talking, natural Brazilian Portuguese accent."),
    ("f_jovem", "f", "Young Brazilian woman in her twenties from São Paulo, bright and lively "
                     "voice, casual tone, natural Brazilian Portuguese accent."),
    ("f_adulta", "f", "Brazilian woman in her forties, warm and firm voice, clear diction, "
                      "natural Brazilian Portuguese accent."),
    ("f_extra", "f", "Brazilian woman in her thirties, expressive and slightly husky voice, "
                     "natural Brazilian Portuguese accent from Minas Gerais."),
]
OUT_SR = 44100


def _speaker_genders(lines: list[dict[str, Any]], vocals: Any, sr: int) -> dict[str, str]:
    import librosa
    import numpy as np

    mono = vocals.mean(axis=1)
    f0s: dict[str, list[float]] = {}
    for ln in lines:
        seg = mono[int(ln["start"] * sr):int(ln["end"] * sr)]
        if len(seg) < sr // 10:
            continue
        f0, voiced, _ = librosa.pyin(librosa.resample(seg, orig_sr=sr, target_sr=16000),
                                     fmin=65, fmax=400, sr=16000)
        f0s.setdefault(ln["speaker"], []).extend(f0[voiced & ~np.isnan(f0)].tolist())
    speakers = {ln["speaker"] for ln in lines}
    return {s: "f" if f0s.get(s) and float(np.percentile(f0s[s], 25)) > FEMALE_F0_P25_HZ else "m"
            for s in speakers}


def _cast(genders: dict[str, str]) -> dict[str, str]:
    pools = {g: [v for v, vg, _ in VOICES if vg == g] for g in ("m", "f")}
    cast = {}
    for speaker in sorted(genders):
        pool = pools[genders[speaker]] or pools["m" if genders[speaker] == "f" else "f"]
        cast[speaker] = pool.pop(0)
    return cast


def _trim(wav: Any) -> Any:
    import librosa

    trimmed, _ = librosa.effects.trim(wav, top_db=35)
    return trimmed


def _rms(x: Any) -> float:
    import numpy as np

    frames = x[: len(x) // 1024 * 1024].reshape(-1, 1024)
    if not len(frames):
        return 0.0
    energy = np.sqrt((frames ** 2).mean(axis=1))
    loud = energy[energy > energy.max() * 0.1] if energy.max() > 0 else energy
    return float(np.sqrt((loud ** 2).mean())) if len(loud) else 0.0


def run(work_dir: Path, script_tag: str, out_dir: Path) -> None:
    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    from audioseal import AudioSeal
    from qwen_tts import Qwen3TTSModel

    out_dir.mkdir(parents=True, exist_ok=True)
    voice_dir = out_dir / "voices"
    voice_dir.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    kwargs = {"device_map": "cuda:0", "dtype": torch.bfloat16, "attn_implementation": "sdpa"}

    if not all((voice_dir / f"{v}.wav").exists() for v, _, _ in VOICES):
        designer = Qwen3TTSModel.from_pretrained(DESIGN_MODEL, **kwargs)
        wavs, sr = designer.generate_voice_design(
            text=[REF_TEXT] * len(VOICES), language=[LANGUAGE] * len(VOICES),
            instruct=[desc for _, _, desc in VOICES])
        for (vid, _, _), wav in zip(VOICES, wavs, strict=True):
            sf.write(voice_dir / f"{vid}.wav", wav, sr)
        del designer
        torch.cuda.empty_cache()

    cloner = Qwen3TTSModel.from_pretrained(CLONE_MODEL, **kwargs)
    prompts = {}
    for vid, _, _ in VOICES:
        ref, ref_sr = sf.read(voice_dir / f"{vid}.wav", dtype="float32")
        prompts[vid] = cloner.create_voice_clone_prompt(ref_audio=(ref, ref_sr), ref_text=REF_TEXT,
                                                        x_vector_only_mode=False)
    marker = AudioSeal.load_generator(WATERMARK_MODEL).cuda().eval()
    load_s = time.perf_counter() - t0

    for short in json.loads((work_dir / "shorts.json").read_text(encoding="utf-8")):
        t1 = time.perf_counter()
        lines = json.loads((work_dir / "lines" / f"{short}.lines.json").read_text(
            encoding="utf-8"))["lines"]
        script = json.loads((work_dir / "script" / script_tag / f"{short}.script.json")
                            .read_text(encoding="utf-8"))["script"]["lines"]
        vocals, sr = sf.read(work_dir / "stems" / f"{short}.vocals.wav", dtype="float32",
                             always_2d=True)
        mne, _ = sf.read(work_dir / "stems" / f"{short}.mne.wav", dtype="float32",
                         always_2d=True)
        cast = _cast(_speaker_genders(lines, vocals, sr))

        synth: dict[tuple[str, str], Any] = {}
        tts_sr = 24000
        for vid in set(cast.values()):
            todo = [(ln["id"], v, normalize(out[v])) for ln, out in zip(lines, script, strict=True)
                    if cast[ln["speaker"]] == vid for v in ("normal", "short")]
            if not todo:
                continue
            wavs, tts_sr = cloner.generate_voice_clone(
                text=[t for _, _, t in todo], language=[LANGUAGE] * len(todo),
                voice_clone_prompt=prompts[vid], max_new_tokens=600)
            for (lid, v, _), wav in zip(todo, wavs, strict=True):
                synth[(lid, v)] = _trim(np.asarray(wav, dtype=np.float32))

        dub = np.zeros(len(mne), dtype=np.float32)
        report = []
        for ln in lines:
            durations = {v: len(synth[(ln["id"], v)]) / tts_sr for v in ("normal", "short")}
            p = plan_line(ln["start"], ln["window_start"], ln["window_end"], durations)
            wav = synth[(ln["id"], p.variant)]
            if p.stretch > 1.0:
                wav = librosa.effects.time_stretch(wav, rate=p.stretch)
            with torch.inference_mode():
                x = torch.from_numpy(wav)[None, None].cuda()
                wav = (x + marker.get_watermark(x, sample_rate=tts_sr))[0, 0].cpu().numpy()
            wav = librosa.resample(wav, orig_sr=tts_sr, target_sr=OUT_SR)
            original = vocals[int(ln["start"] * sr):int(ln["end"] * sr)].mean(axis=1)
            gain = _rms(original) / max(_rms(wav), 1e-6)
            wav = wav * float(np.clip(gain, 10 ** (-10 / 20), 10 ** (10 / 20)))
            at = int(p.start * OUT_SR)
            end = min(len(dub), at + len(wav))
            dub[at:end] += wav[: end - at]
            report.append({"id": ln["id"], "speaker": ln["speaker"], "voz": cast[ln["speaker"]],
                           "variante": p.variant, "inicio": round(p.start, 3),
                           "stretch": round(p.stretch, 3), "estouro_s": round(p.overflow_s, 3),
                           "duracoes": {k: round(v, 3) for k, v in durations.items()},
                           "passou_do_fim_do_video_s": round((at + len(wav) - end) / OUT_SR, 3)})

        mix = mne + dub[:, None]
        mix_path = out_dir / f"{short}.mix.wav"
        sf.write(mix_path, mix, OUT_SR)
        video = work_dir / "video" / f"{short}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-i", str(mix_path),
                        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a",
                        "192k", "-af", "loudnorm=I=-14:TP=-1:LRA=11",
                        str(out_dir / f"{short}.dub.mp4")], check=True)
        summary = {
            "short": short, "roteiro": script_tag, "elenco": cast,
            "falas": len(report), "falas_com_estouro": sum(r["estouro_s"] > 0 for r in report),
            "estouro_total_s": round(sum(r["estouro_s"] for r in report), 2),
            "variante_curta": sum(r["variante"] == "short" for r in report),
            "com_stretch": sum(r["stretch"] > 1.0 for r in report),
            "modelos": {"design": DESIGN_MODEL, "clone": CLONE_MODEL, "marca": WATERMARK_MODEL,
                        "separacao": "htdemucs"},
            "segundos": round(time.perf_counter() - t1, 2), "carga_s": round(load_s, 2),
            "linhas": report,
        }
        (out_dir / f"{short}.report.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({k: summary[k] for k in ("short", "falas", "falas_com_estouro",
                                                  "estouro_total_s", "segundos")}), flush=True)
