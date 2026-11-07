"""Dublagem da fatia ponta a ponta (T1.2b). Venv `tts` (Qwen3-TTS) ou `tts-kitten`.

Componentes provisórios, um por etapa, para ouvir onde está o gargalo:
- vozes: Qwen3-TTS VoiceDesign cria uma referência por voz; a síntese clona essa referência com o
  Qwen3-TTS Base (sem estilos por emoção ainda);
- casting: gênero de cada locutor pelo F0 mediano no stem de voz; vozes distintas por Short;
- timing: `packages.pipeline.timing.plan_line`, uma fala por vez, stretch ≤ 12% pelo Rubber Band
  com preservação de formantes (invariante 2), estouro medido;
- marca d'água AudioSeal em toda fala sintetizada, calculada a 16 kHz (invariante 9);
- mix: fala com o nível do original sobre o stem sem voz; −14 LUFS / −1 dBTP por loudnorm
  linear em duas passadas, sem compressão (o modo dinâmico esmagou o fundo na 1ª escuta).

Com `engine="kitten"` (benchmark de timbre de 2026-11-06): homem → voz embutida
`Portuguese` do KittenTTS 2; mulher → clonagem pelo KittenTTS 2 de `female_ref`.

Com `engine="chatterbox"` (venv `tts-chatterbox`, 2026-11-07): Chatterbox Multilingual clona
`male_ref`/`female_ref`; a emoção ouvida no original vira `exaggeration`/`cfg_weight` por fala
(as etiquetas do KittenTTS mudaram pouco a entrega).
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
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


KITTEN_MODEL = "KittenML/kitten-tts-2"
# Nota de entrega do roteiro (pt-BR, texto livre) → etiqueta de emoção do KittenTTS 2. Provisório
# para a fatia (2026-11-07): a ordem decide empates; a T2.4 troca isto por emoção medida no áudio.
DELIVERY_TAGS = [  # o LLM escreve a nota em inglês ou português; as duas listas valem
    ("[angry]", ("raiva", "irrit", "brav", "furios", "indign", "agressiv", "grit",
                 "angry", "anger", "annoyed", "frustrat", "furious", "yell", "shout", "outraged")),
    ("[surprised]", ("surpres", "choc", "incrédul", "incredul", "espant",
                     "surpris", "shock", "disbeliev", "disbelief", "astonish", "stunned")),
    ("[excited]", ("animad", "empolg", "eufór", "eufor", "energ", "entusias", "hype",
                   "excit", "energetic", "enthusias", "eager", "pumped")),
    ("[joyful]", ("alegr", "feliz", "divert", "brincalh", "rindo", "risad",
                  "happy", "joy", "amused", "playful", "laugh", "cheer")),
    ("[nervous]", ("nervos", "ansios", "insegur", "hesit", "gaguej", "constrang", "confus",
                   "nervous", "anxious", "unsure", "hesitant", "awkward", "confused", "clueless",
                   "uncertain", "defensive")),
    ("[sad]", ("trist", "desanim", "desesper", "derrot", "lament", "chatead",
               "sad", "desperate", "defeated", "resigned", "hopeless", "exhausted")),
    ("[stern]", ("firme", "séri", "seri", "autorit", "imperativ", "mandando", "cobran",
                 "stern", "serious", "firm", "warning", "command", "demand", "skeptic", "judg",
                 "insist", "confront")),
    ("[contemplative]", ("reflex", "pensativ", "calm", "filosóf", "filosof", "ponderad",
                         "reflective", "thoughtful", "contemplat", "philosoph", "calm")),
    ("[tender]", ("carinh", "suave", "afetu", "doce", "acolhed",
                  "tender", "gentle", "soft", "warm", "kind")),
]
LAUGH_HINTS = ("rindo", "risad", "rir ", "laugh", "chuckl", "giggl")


def delivery_to_tags(note: str) -> tuple[str | None, bool]:
    """Etiqueta de emoção e se a fala começa com risada, a partir da nota de entrega."""
    low = note.casefold()
    words = re.findall(r"\w+", low)

    def has(keys: tuple[str, ...]) -> bool:  # só no começo das palavras: "firm" ≠ "confirming"
        return any(w.startswith(k.strip()) for w in words for k in keys)

    if has(("neutral", "neutro", "neutra")) and not has(("but", "mas")):
        return None, has(LAUGH_HINTS)
    tag = next((t for t, keys in DELIVERY_TAGS if has(keys)), None)
    return tag, has(LAUGH_HINTS)


def heard_tag(heard: dict[str, Any]) -> str | None:
    """Etiqueta a partir da emoção ouvida no original; tom neutro (`mundane`) fica sem etiqueta."""
    emotion = heard.get("emotion", "mundane")
    return None if emotion == "mundane" else f"[{emotion}]"


def heard_text(text: str, heard: dict[str, Any]) -> str:
    laugh = "<laugh>" if heard.get("laugh") else None
    return " ".join(x for x in (heard_tag(heard), laugh, text) if x)


CHATTERBOX_MODEL = "ResembleAI/chatterbox (multilingual)"
# Emoção ouvida no original → controles do Chatterbox. Padrão do modelo: 0,5 / 0,5. Exagero alto
# acelera a fala; o cfg_weight menor compensa (recomendação da Resemble). Não calibrado.
CHATTERBOX_BASE = {"exaggeration": 0.55, "cfg_weight": 0.5}
CHATTERBOX_BY_INTENSITY = {1: {"exaggeration": 0.75, "cfg_weight": 0.4},
                           2: {"exaggeration": 1.0, "cfg_weight": 0.35},
                           3: {"exaggeration": 1.3, "cfg_weight": 0.3}}
CALM_EMOTIONS = ("contemplative", "tender", "sad")  # emoção contida: exagero para baixo


def chatterbox_style(heard: dict[str, Any] | None) -> dict[str, float]:
    """Controles do Chatterbox para uma fala, pela emoção e intensidade ouvidas no original."""
    if not heard or heard.get("emotion", "mundane") == "mundane":
        return dict(CHATTERBOX_BASE)
    style = dict(CHATTERBOX_BY_INTENSITY[min(3, max(1, int(heard.get("intensity", 1))))])
    if heard["emotion"] in CALM_EMOTIONS:
        style["exaggeration"] = min(style["exaggeration"], CHATTERBOX_BASE["exaggeration"])
    return style


def tag_text(text: str, note: str) -> str:
    tag, laugh = delivery_to_tags(note)
    return " ".join(x for x in (tag, "<laugh>" if laugh else None, text) if x)


def _stretch(wav: Any, sr: int, factor: float) -> Any:
    """Acelera `factor` vezes com Rubber Band R3 preservando formantes."""
    import soundfile as sf

    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.wav", Path(tmp) / "out.wav"
        sf.write(src, wav, sr)
        subprocess.run(["rubberband", "-q", "-3", "-F", "-T", f"{factor:.4f}", str(src), str(dst)],
                       check=True)
        out, _ = sf.read(dst, dtype="float32")
    return out


def _watermark(marker: Any, wav: Any, sr: int) -> Any:
    """Marca AudioSeal calculada a 16 kHz (taxa do modelo) e somada ao áudio na taxa original."""
    import librosa
    import numpy as np
    import torch

    x16 = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    with torch.inference_mode():
        wm = marker.get_watermark(torch.from_numpy(x16)[None, None].cuda())[0, 0].cpu().numpy()
    wm = librosa.resample(wm, orig_sr=16000, target_sr=sr)
    return (wav + np.pad(wm, (0, max(0, len(wav) - len(wm))))[: len(wav)]).astype(np.float32)


def _loudnorm_mux(video: Path, mix: Path, out: Path) -> dict[str, Any]:
    """Remux com loudnorm linear em duas passadas: -14 LUFS, -1 dBTP, sem compressão."""
    probe = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(mix), "-af",
                            "loudnorm=I=-14:TP=-1:LRA=20:print_format=json", "-f", "null", "-"],
                           capture_output=True, text=True, check=True).stderr
    m = json.loads(probe[probe.rindex("{"):probe.rindex("}") + 1])
    af = (f"loudnorm=I=-14:TP=-1:LRA=20:linear=true:measured_I={m['input_i']}:"
          f"measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:"
          f"measured_thresh={m['input_thresh']}:offset={m['target_offset']}")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-i", str(mix), "-map", "0:v",
                    "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                    "-af", af, str(out)], check=True)
    return m


def _qwen_engine(out_dir: Path) -> tuple[Any, dict[str, Any]]:
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    voice_dir = out_dir / "voices"
    voice_dir.mkdir(parents=True, exist_ok=True)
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

    def synth(vid: str, texts: list[str], _styles: Any = None) -> tuple[list[Any], int]:
        wavs, sr = cloner.generate_voice_clone(text=texts, language=[LANGUAGE] * len(texts),
                                               voice_clone_prompt=prompts[vid], max_new_tokens=600)
        return list(wavs), sr

    return synth, {"design": DESIGN_MODEL, "clone": CLONE_MODEL,
                   "pools": {g: [v for v, vg, _ in VOICES if vg == g] for g in ("m", "f")}}


def _kitten_engine(female_ref: Path | None,
                   male_ref: Path | None = None) -> tuple[Any, dict[str, Any]]:
    from kittenml import KittenTTS

    model = KittenTTS(KITTEN_MODEL)
    voices: dict[str, dict[str, str]] = {"kitten_portuguese": {"voice": "Portuguese"}}
    pools: dict[str, list[str]] = {"m": ["kitten_portuguese"], "f": []}
    if male_ref is not None:
        voices["kitten_clone_m1"] = {"reference": str(male_ref)}
        pools["m"].insert(0, "kitten_clone_m1")
    if female_ref is not None:
        voices["kitten_clone_f1"] = {"reference": str(female_ref)}
        pools["f"].append("kitten_clone_f1")

    def synth(vid: str, texts: list[str], _styles: Any = None) -> tuple[list[Any], int]:
        return [model.generate(t, normalize=False, **voices[vid]) for t in texts], model.sample_rate

    return synth, {"tts": KITTEN_MODEL, "vozes": voices, "pools": pools}


def _chatterbox_engine(female_ref: Path | None,
                       male_ref: Path | None) -> tuple[Any, dict[str, Any]]:
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    model = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    voices: dict[str, dict[str, str]] = {"cb_padrao": {}}
    pools: dict[str, list[str]] = {"m": ["cb_padrao"], "f": ["cb_padrao"]}
    for vid, ref, g in (("cb_clone_m1", male_ref, "m"), ("cb_clone_f1", female_ref, "f")):
        if ref is not None:
            voices[vid] = {"audio_prompt_path": str(ref)}
            pools[g].insert(0, vid)

    def synth(vid: str, texts: list[str],
              styles: list[dict[str, float]] | None = None) -> tuple[list[Any], int]:
        styles = styles or [dict(CHATTERBOX_BASE)] * len(texts)
        return [model.generate(t, language_id="pt", **voices[vid], **st).squeeze(0).cpu().numpy()
                for t, st in zip(texts, styles, strict=True)], model.sr

    return synth, {"tts": CHATTERBOX_MODEL, "vozes": voices, "pools": pools}


def run(work_dir: Path, script_tag: str, out_dir: Path, engine: str = "qwen",
        female_ref: Path | None = None, only: list[str] | None = None,
        male_ref: Path | None = None, tags: bool = False, suffix: str = "",
        emotions_dir: Path | None = None) -> None:
    import librosa
    import numpy as np
    import soundfile as sf
    from audioseal import AudioSeal

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    synth, meta = (_kitten_engine(female_ref, male_ref) if engine == "kitten"
                   else _chatterbox_engine(female_ref, male_ref) if engine == "chatterbox"
                   else _qwen_engine(out_dir))
    plain = engine == "chatterbox"  # sem etiquetas no texto; a emoção vai pelos controles
    marker = AudioSeal.load_generator(WATERMARK_MODEL).cuda().eval()
    load_s = time.perf_counter() - t0

    shorts = json.loads((work_dir / "shorts.json").read_text(encoding="utf-8"))
    for short in [s for s in shorts if not only or s in only]:
        t1 = time.perf_counter()
        lines = json.loads((work_dir / "lines" / f"{short}.lines.json").read_text(
            encoding="utf-8"))["lines"]
        script = json.loads((work_dir / "script" / script_tag / f"{short}.script.json")
                            .read_text(encoding="utf-8"))["script"]["lines"]
        vocals, sr = sf.read(work_dir / "stems" / f"{short}.vocals.wav", dtype="float32",
                             always_2d=True)
        mne, _ = sf.read(work_dir / "stems" / f"{short}.mne.wav", dtype="float32",
                         always_2d=True)
        heard = {}
        if emotions_dir is not None:
            heard = json.loads((emotions_dir / f"{short}.emotion.json").read_text(
                encoding="utf-8"))["falas"]
        genders = _speaker_genders(lines, vocals, sr)
        pools = {g: list(v) for g, v in meta["pools"].items()}
        cast = {}
        for speaker in sorted(genders):
            pool = pools[genders[speaker]] or pools["m" if genders[speaker] == "f" else "f"]
            cast[speaker] = pool.pop(0) if pool else meta["pools"]["m"][0]

        synth_out: dict[tuple[str, str], Any] = {}
        tts_sr = 24000
        for vid in set(cast.values()):
            todo = [(ln["id"], v,
                     normalize(out[v]) if plain
                     else heard_text(normalize(out[v]), heard[ln["id"]]) if heard
                     else tag_text(normalize(out[v]), out.get("delivery", "")) if tags
                     else normalize(out[v]))
                    for ln, out in zip(lines, script, strict=True)
                    if cast[ln["speaker"]] == vid for v in ("normal", "short")]
            if not todo:
                continue
            styles = [chatterbox_style(heard.get(lid)) for lid, _, _ in todo]
            wavs, tts_sr = synth(vid, [t for _, _, t in todo], styles)
            for (lid, v, _), wav in zip(todo, wavs, strict=True):
                synth_out[(lid, v)] = _trim(np.asarray(wav, dtype=np.float32))

        dub = np.zeros(len(mne), dtype=np.float32)
        report = []
        for ln in lines:
            durations = {v: len(synth_out[(ln["id"], v)]) / tts_sr for v in ("normal", "short")}
            p = plan_line(ln["start"], ln["window_start"], ln["window_end"], durations)
            wav = synth_out[(ln["id"], p.variant)]
            if p.stretch > 1.0005:
                wav = _stretch(wav, tts_sr, p.stretch)
            wav = _watermark(marker, wav, tts_sr)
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
                           "passou_do_fim_do_video_s": round((at + len(wav) - end) / OUT_SR, 3),
                           "estilo": chatterbox_style(heard.get(ln["id"])) if plain else None})

        tag = f"{short}.{engine}{suffix}"
        mix_path = out_dir / f"{tag}.mix.wav"
        sf.write(mix_path, mne + dub[:, None], OUT_SR)
        loud = _loudnorm_mux(work_dir / "video" / f"{short}.mp4", mix_path,
                             out_dir / f"{tag}.dub.mp4")
        summary = {
            "short": short, "roteiro": script_tag, "engine": engine, "elenco": cast,
            "etiquetas_de_emocao": "audio" if heard else tags,
            "etiquetas": ({lid: heard_tag(h) for lid, h in heard.items()} if heard else
                          {ln["id"]: delivery_to_tags(out.get("delivery", ""))[0]
                           for ln, out in zip(lines, script, strict=True)} if tags else None),
            "generos": genders, "falas": len(report),
            "falas_com_estouro": sum(r["estouro_s"] > 0 for r in report),
            "estouro_total_s": round(sum(r["estouro_s"] for r in report), 2),
            "variante_curta": sum(r["variante"] == "short" for r in report),
            "com_stretch": sum(r["stretch"] > 1.0005 for r in report),
            "modelos": {**{k: v for k, v in meta.items() if k != "pools"},
                        "marca": WATERMARK_MODEL, "separacao": "htdemucs",
                        "stretch": "rubberband R3 com formantes"},
            "loudness_entrada": {k: v for k, v in loud.items() if k.startswith("input")},
            "segundos": round(time.perf_counter() - t1, 2), "carga_s": round(load_s, 2),
            "linhas": report,
        }
        (out_dir / f"{tag}.report.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({k: summary[k] for k in ("short", "engine", "elenco", "falas",
                                                  "falas_com_estouro", "estouro_total_s",
                                                  "segundos")}), flush=True)
