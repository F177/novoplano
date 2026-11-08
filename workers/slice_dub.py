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

Benchmark de motores expressivos (2026-11-07), mesmas vozes clonadas:
- `chatterbox-v3`: Chatterbox Multilingual V3, ajuste pt-BR (MIT), código do Space oficial em
  `CHATTERBOX_V3_SRC`; venv `tts-cbv3`; mesmos controles de emoção do `chatterbox`;
- `voxcpm`: VoxCPM2 (Apache-2.0) clona a referência e recebe uma instrução de estilo por fala,
  da emoção ouvida e da nota de entrega do roteiro; venv `tts-voxcpm`;
- `moss`: MOSS-TTSD v1.0 (Apache-2.0) gera o diálogo inteiro do Short de uma vez, com contexto
  entre falas; o Whisper transcreve o resultado e `align_lines` recorta cada fala. Venv `tts-moss`.

Experimento B (decisão de 2026-11-07, fora do caminho de produção): `chatterbox-v3-orig` condiciona
os tokens de fala do T3 no trecho original em inglês de cada fala (ritmo, entonação, emoção) e
mantém a identidade de locutor do T3 e o timbre do S3Gen na voz da biblioteca.
"""

from __future__ import annotations

import json
import os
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


VOXCPM_EMOTION = {"angry": "angry", "contemplative": "thoughtful", "excited": "excited",
                  "joyful": "cheerful", "nervous": "nervous and hesitant", "sad": "sad",
                  "stern": "stern and serious", "surprised": "surprised", "tender": "tender"}
VOXCPM_INTENSITY = {1: "slightly ", 2: "", 3: "very "}


def voxcpm_instruction(heard: dict[str, Any] | None, delivery: str) -> str:
    """Instrução de estilo do VoxCPM2: emoção ouvida no original + nota de entrega do roteiro."""
    parts = ["natural spontaneous conversation"]
    if heard and heard.get("emotion", "mundane") in VOXCPM_EMOTION:
        level = VOXCPM_INTENSITY[min(3, max(1, int(heard.get("intensity", 1))))]
        parts.append(f"{level}{VOXCPM_EMOTION[heard['emotion']]}")
    if delivery.strip():
        parts.append(delivery.strip().rstrip("."))
    return ", ".join(parts)


def _norm_word(w: str) -> str:
    import unicodedata

    w = unicodedata.normalize("NFD", w.casefold())
    return "".join(c for c in w if c.isalnum())


def align_lines(line_texts: list[str], words: list[tuple[str, float, float]],
                total_s: float) -> list[tuple[float, float] | None]:
    """Recorte de cada fala num áudio de diálogo contínuo, pelas palavras transcritas.

    Casa a sequência de palavras do roteiro com a transcrição (difflib); cada fala vai do meio da
    pausa anterior ao meio da pausa seguinte, com folga máxima de 0,15 s antes e 0,25 s depois.
    Fala sem nenhuma palavra casada fica `None`.
    """
    from difflib import SequenceMatcher

    script = [(i, n) for i, t in enumerate(line_texts) for w in t.split() if (n := _norm_word(w))]
    heard = [_norm_word(w) for w, _, _ in words]
    matcher = SequenceMatcher(None, [n for _, n in script], heard, autojunk=False)
    spans: list[list[int]] = [[] for _ in line_texts]
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            spans[script[block.a + k][0]].append(block.b + k)
    raw = [(words[min(ix)][1], words[max(ix)][2]) if ix else None for ix in spans]
    found = [(i, r) for i, r in enumerate(raw) if r is not None]
    cuts: list[tuple[float, float] | None] = [None] * len(raw)
    for n, (i, (start, end)) in enumerate(found):
        prev_end = found[n - 1][1][1] if n else None
        next_start = found[n + 1][1][0] if n + 1 < len(found) else None
        a = max(start - 0.15, (prev_end + start) / 2 if prev_end is not None else 0.0)
        b = min(end + 0.25, (end + next_start) / 2 if next_start is not None else total_s)
        cuts[i] = (max(0.0, a), min(total_s, b))
    return cuts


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


LIMIT_LINEAR = 0.891  # −1 dBFS


def _loudnorm_mux(video: Path, mix: Path, out: Path) -> dict[str, Any]:
    """Remux em −14 LUFS: ganho linear medido em uma passada + limitador de picos em −1 dBFS.

    O mix chega em ponto flutuante (sem teto). Antes de 2026-11-08 ele era gravado em 16 bits
    depois de somar fundo e voz no nível de um original já masterizado alto (−10 LUFS): 1.270 a
    14.661 amostras cortadas por vídeo, distorção gravada antes da normalização.
    """
    probe = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(mix), "-af",
                            "loudnorm=I=-14:TP=-1:LRA=20:print_format=json", "-f", "null", "-"],
                           capture_output=True, text=True, check=True).stderr
    m = json.loads(probe[probe.rindex("{"):probe.rindex("}") + 1])
    gain_db = -14.0 - float(m["input_i"])
    af = (f"volume={gain_db:.2f}dB,"
          f"alimiter=limit={LIMIT_LINEAR}:attack=5:release=50:level=false")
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


def kitten_voice_id(ref: Path) -> str:
    """Nome da voz clonada pela pasta da gravação (`.cache/voz_m2/ref_00.wav` → `kitten_voz_m2`);
    é também o nome do LoRA dessa voz."""
    return f"kitten_{Path(ref).parent.name}"


def _kitten_engine(female_ref: Path | None, male_ref: Path | None = None,
                   lora_dir: Path | None = None) -> tuple[Any, dict[str, Any]]:
    from kittenml import KittenTTS

    model = KittenTTS(KITTEN_MODEL)
    adapters: list[str] = []
    if lora_dir is not None:  # LoRA por voz (workers/kitten_lora_dev.py)
        from workers.kitten_lora_dev import _activate, load_adapters

        adapters = load_adapters(model.model, lora_dir)
    voices: dict[str, dict[str, str]] = {"kitten_portuguese": {"voice": "Portuguese"}}
    pools: dict[str, list[str]] = {"m": ["kitten_portuguese"], "f": []}
    if male_ref is not None:
        voices[kitten_voice_id(male_ref)] = {"reference": str(male_ref)}
        pools["m"].insert(0, kitten_voice_id(male_ref))
    if female_ref is not None:
        voices[kitten_voice_id(female_ref)] = {"reference": str(female_ref)}
        pools["f"].append(kitten_voice_id(female_ref))

    def synth(vid: str, texts: list[str], _styles: Any = None) -> tuple[list[Any], int]:
        if adapters:  # LoRA da voz; sem ele, o LoRA de estilo pt-BR, se houver
            style = next((a for a in adapters if a.startswith("kitten_estilo")), None)
            _activate(model.model, vid if vid in adapters else style)
        return [model.generate(t, normalize=False, **voices[vid]) for t in texts], model.sample_rate

    return synth, {"tts": KITTEN_MODEL, "vozes": voices, "pools": pools,
                   "lora": {"dir": str(lora_dir), "vozes": adapters} if lora_dir else None}


def _chatterbox_engine(female_ref: Path | None, male_ref: Path | None,
                       v3: bool = False) -> tuple[Any, dict[str, Any]]:
    import torch

    split = None
    if v3:
        import os
        import sys

        sys.path.insert(0, os.environ.get("CHATTERBOX_V3_SRC", "/workspace/cbv3_space"))
        from chatterbox.src.chatterbox.models.t3.modules.cond_enc import T3Cond
        from chatterbox.src.chatterbox.tts import ChatterboxTTS, Conditionals  # Space oficial

        model = ChatterboxTTS.from_pretrained("cuda")
        library: dict[str, Any] = {}

        def split(text: str, voice_ref: str, emotion_ref: str, st: dict[str, float]) -> Any:
            """Tokens de fala guiados pelo trecho original; locutor e timbre da biblioteca."""
            if voice_ref not in library:
                model.prepare_conditionals(voice_ref)
                library[voice_ref] = model.conds
            lib = library[voice_ref]
            model.prepare_conditionals(emotion_ref)
            model.conds = Conditionals(T3Cond(
                speaker_emb=lib.t3.speaker_emb,
                cond_prompt_speech_tokens=model.conds.t3.cond_prompt_speech_tokens,
                emotion_adv=st["exaggeration"] * torch.ones(1, 1, 1)).to(device="cuda"), lib.gen)
            return model.generate(text, language_id="pt", **st)
    else:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        model = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    voices: dict[str, dict[str, str]] = {"cb_padrao": {}}
    pools: dict[str, list[str]] = {"m": ["cb_padrao"], "f": ["cb_padrao"]}
    for vid, ref, g in (("cb_clone_m1", male_ref, "m"), ("cb_clone_f1", female_ref, "f")):
        if ref is not None:
            voices[vid] = {"audio_prompt_path": str(ref)}
            pools[g].insert(0, vid)

    def one(vid: str, text: str, st: dict[str, Any]) -> Any:
        st = dict(st)
        emotion_ref = st.pop("emotion_ref", None)
        if emotion_ref is not None and split is not None and "audio_prompt_path" in voices[vid]:
            return split(text, voices[vid]["audio_prompt_path"], emotion_ref, st)
        return model.generate(text, language_id="pt", **voices[vid], **st)

    def synth(vid: str, texts: list[str],
              styles: list[dict[str, Any]] | None = None) -> tuple[list[Any], int]:
        styles = styles or [dict(CHATTERBOX_BASE)] * len(texts)
        return [one(vid, t, st).squeeze(0).cpu().numpy()
                for t, st in zip(texts, styles, strict=True)], model.sr

    name = "ResembleAI/Chatterbox-Multilingual-pt-br (V3)" if v3 else CHATTERBOX_MODEL
    return synth, {"tts": name, "vozes": voices, "pools": pools}


def _clone_pools(prefix: str, female_ref: Path | None,
                 male_ref: Path | None) -> tuple[dict[str, Path], dict[str, list[str]]]:
    if female_ref is None or male_ref is None:
        raise SystemExit("este motor precisa de --male-ref e --female-ref")
    return ({f"{prefix}_clone_m1": male_ref, f"{prefix}_clone_f1": female_ref},
            {"m": [f"{prefix}_clone_m1"], "f": [f"{prefix}_clone_f1"]})


def _voxcpm_engine(female_ref: Path | None, male_ref: Path | None) -> tuple[Any, dict[str, Any]]:
    from voxcpm import VoxCPM

    model = VoxCPM.from_pretrained("openbmb/VoxCPM2")
    refs, pools = _clone_pools("vox", female_ref, male_ref)

    def synth(vid: str, texts: list[str], styles: list[str] | None = None) -> tuple[list[Any], int]:
        styles = styles or [""] * len(texts)
        return ([model.generate(text=f"({st}){t}" if st else t,
                                reference_wav_path=str(refs[vid]))
                 for t, st in zip(texts, styles, strict=True)], model.tts_model.sample_rate)

    return synth, {"tts": "openbmb/VoxCPM2", "vozes": {v: str(r) for v, r in refs.items()},
                   "pools": pools}


# Vozes prontas pt do KittenTTS 2 por gênero, em ordem de escolha (A3, 2026-11-08: pronúncia
# 0–4% de erro e Whisper 0,97–1,0 de português; F0 mediano entre parênteses). PortugueseFado
# fica fora: pt-PT pelo texto da referência.
KITTEN_READY = {"m": ["Portuguese", "PortugueseNewsAnchor", "PortugueseGrandpaFarm"],  # 143/124/172
                "f": ["PortugueseBeach", "PortugueseBusiness"]}  # 239/202 Hz


def _kitten_ready_engine() -> tuple[Any, dict[str, Any]]:
    """Só vozes prontas (sem clonar gravação), texto sem etiquetas: as etiquetas não mudam a
    entrega (A3)."""
    from kittenml import KittenTTS

    model = KittenTTS(KITTEN_MODEL)

    def synth(vid: str, texts: list[str], _styles: Any = None) -> tuple[list[Any], int]:
        return [model.generate(t, voice=vid, normalize=False) for t in texts], model.sample_rate

    return synth, {"tts": KITTEN_MODEL, "vozes": "prontas",
                   "pools": {g: list(v) for g, v in KITTEN_READY.items()}}


MOSS_MODEL = "OpenMOSS-Team/MOSS-TTSD-v1.0"
SPLIT_ASR = "large-v3-turbo"  # faster-whisper


def _moss_engine(female_ref: Path | None, male_ref: Path | None) -> tuple[Any, dict[str, Any]]:
    import librosa
    import numpy as np
    import torch
    import torchaudio
    from faster_whisper import WhisperModel
    from transformers import AutoModel, AutoProcessor

    torch.backends.cuda.enable_cudnn_sdp(False)  # recomendação do model card
    refs, pools = _clone_pools("moss", female_ref, male_ref)
    processor = AutoProcessor.from_pretrained(MOSS_MODEL, trust_remote_code=True)
    processor.audio_tokenizer = processor.audio_tokenizer.to("cuda")
    model = AutoModel.from_pretrained(MOSS_MODEL, trust_remote_code=True,
                                      attn_implementation="sdpa",
                                      torch_dtype=torch.bfloat16).to("cuda").eval()
    sr = int(processor.model_config.sampling_rate)
    # faster-whisper: o pipeline de ASR do transformers 5.0 quebra com tempo por palavra.
    asr = WhisperModel(SPLIT_ASR, device="cuda", compute_type="float16")

    def words_of(wav: Any, wav_sr: int) -> list[tuple[str, float, float]]:
        x16 = librosa.resample(np.asarray(wav, dtype=np.float32), orig_sr=wav_sr, target_sr=16000)
        segments, _ = asr.transcribe(x16, language="pt", word_timestamps=True,
                                     condition_on_previous_text=False)
        return [(w.word.strip(), float(w.start), float(w.end))
                for seg in segments for w in (seg.words or [])]

    ref_wavs, ref_texts = {}, {}
    for vid, path in refs.items():
        wav, wsr = torchaudio.load(str(path))
        wav = torchaudio.functional.resample(wav.mean(dim=0, keepdim=True), wsr, sr)
        ref_wavs[vid] = wav
        ref_texts[vid] = " ".join(w for w, _, _ in words_of(wav[0].numpy(), sr))

    def synth(lines: list[dict[str, Any]], texts: dict[tuple[str, str], str],
              cast: dict[str, str]) -> tuple[dict[tuple[str, str], Any], int, dict[str, Any]]:
        vids = sorted(set(cast.values()))
        tag = {v: f"[S{i + 1}]" for i, v in enumerate(vids)}
        ref_codes = processor.encode_audios_from_wav([ref_wavs[v] for v in vids], sampling_rate=sr)
        prompt = processor.encode_audios_from_wav(
            [torch.cat([ref_wavs[v] for v in vids], dim=-1)], sampling_rate=sr)[0]
        prefix = " ".join(f"{tag[v]} {ref_texts[v]}" for v in vids)
        out: dict[tuple[str, str], Any] = {}
        info: dict[str, Any] = {"falas_nao_alinhadas": {}}
        for variant in ("normal", "short"):
            dialogue = " ".join(f"{tag[cast[ln['speaker']]]} {texts[(ln['id'], variant)]}"
                                for ln in lines)
            conv = [[processor.build_user_message(text=f"{prefix} {dialogue}", reference=ref_codes),
                     processor.build_assistant_message(audio_codes_list=[prompt])]]
            batch = processor(conv, mode="continuation")
            with torch.no_grad():
                gen = model.generate(input_ids=batch["input_ids"].to("cuda"),
                                     attention_mask=batch["attention_mask"].to("cuda"),
                                     max_new_tokens=2000)
            audio = next(iter(processor.decode(gen))).audio_codes_list[0]
            audio = audio.float().cpu().numpy().reshape(-1)
            cuts = align_lines([texts[(ln["id"], variant)] for ln in lines], words_of(audio, sr),
                               len(audio) / sr)
            info["falas_nao_alinhadas"][variant] = [
                ln["id"] for ln, c in zip(lines, cuts, strict=True) if c is None]
            for ln, cut in zip(lines, cuts, strict=True):
                if cut is not None:
                    out[(ln["id"], variant)] = audio[int(cut[0] * sr):int(cut[1] * sr)]
        for ln in lines:  # fala sem recorte numa variante usa a outra; sem nenhuma, silêncio curto
            for v, other in (("normal", "short"), ("short", "normal")):
                if (ln["id"], v) not in out:
                    out[(ln["id"], v)] = out.get((ln["id"], other), np.zeros(sr // 10, np.float32))
        return out, sr, info

    return synth, {"tts": MOSS_MODEL, "recorte": SPLIT_ASR,
                   "vozes": {v: str(r) for v, r in refs.items()}, "pools": pools,
                   "transcricao_das_referencias": ref_texts}


ORIG_PAD_S = 0.1
ORIG_MIN_S = 1.5  # trecho original curto demais dá poucos tokens de condicionamento


def original_clip_bounds(start: float, end: float, total_s: float) -> tuple[float, float]:
    """Trecho da fala original que guia a entrega: a fala com folga, alargado até 1,5 s."""
    a, b = start - ORIG_PAD_S, end + ORIG_PAD_S
    if b - a < ORIG_MIN_S:
        grow = (ORIG_MIN_S - (b - a)) / 2
        a, b = a - grow, b + grow
    return max(0.0, a), min(total_s, b)


def line_style(engine: str, heard: dict[str, Any] | None, delivery: str) -> Any:
    """Controle de entrega de uma fala no formato do motor (None: o motor não tem controle)."""
    if engine in ("chatterbox", "chatterbox-v3", "chatterbox-v3-orig"):
        return chatterbox_style(heard)
    if engine == "voxcpm":
        return voxcpm_instruction(heard, delivery)
    return None


def run(work_dir: Path, script_tag: str, out_dir: Path, engine: str = "qwen",
        female_ref: Path | None = None, only: list[str] | None = None,
        male_ref: Path | None = None, tags: bool = False, suffix: str = "",
        emotions_dir: Path | None = None, cfg_weight: float | None = None,
        lora_dir: Path | None = None, gender_override: dict[str, str] | None = None) -> None:
    import librosa
    import numpy as np
    import soundfile as sf
    from audioseal import AudioSeal

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    engines = {"kitten": lambda: _kitten_engine(female_ref, male_ref, lora_dir),
               "kitten-pronta": _kitten_ready_engine,
               "atuacao": lambda: __import__("workers.atuacao_dev", fromlist=["engine"]).engine(
                   Path(os.environ.get("ATUACAO_ALVOS", "/workspace/alvos"))),
               "chatterbox": lambda: _chatterbox_engine(female_ref, male_ref),
               "chatterbox-v3": lambda: _chatterbox_engine(female_ref, male_ref, v3=True),
               "chatterbox-v3-orig": lambda: _chatterbox_engine(female_ref, male_ref, v3=True),
               "voxcpm": lambda: _voxcpm_engine(female_ref, male_ref),
               "moss": lambda: _moss_engine(female_ref, male_ref),
               "qwen": lambda: _qwen_engine(out_dir)}
    synth, meta = engines[engine]()
    # Sem etiquetas do Kitten no texto; a emoção vai pelos controles ou pela instrução do motor.
    plain = engine in ("chatterbox", "chatterbox-v3", "chatterbox-v3-orig", "voxcpm", "moss",
                       "kitten-pronta", "atuacao")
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
        # Gênero informado por humano vence o F0: voz de telefone engana o F0 (o pai ao telefone
        # do vídeo da dívida saiu "f", 2026-11-08).
        genders.update({k: v for k, v in (gender_override or {}).items() if k in genders})
        pools = {g: list(v) for g, v in meta["pools"].items()}
        cast = {}
        for speaker in sorted(genders):
            pool = pools[genders[speaker]] or pools["m" if genders[speaker] == "f" else "f"]
            cast[speaker] = pool.pop(0) if pool else meta["pools"]["m"][0]

        synth_out: dict[tuple[str, str], Any] = {}
        tts_sr = 24000
        delivery = {ln["id"]: out.get("delivery", "")
                    for ln, out in zip(lines, script, strict=True)}
        styles_by_id = {lid: line_style(engine, heard.get(lid), d) for lid, d in delivery.items()}
        if engine == "atuacao":  # trecho real de atuação por fala, pela ativação da original
            from workers.a3_dev import activation
            from workers.atuacao_dev import choose, load_bank, zscores
            from workers.yodas2_dev import prosody

            bank = load_bank(Path(os.environ.get(
                "ATUACAO_BANCO", "/workspace/yodas2/prep/manifest_emocao.jsonl")))
            acts = []
            for ln in lines:
                seg = vocals[int(ln["start"] * sr):int(ln["end"] * sr)].mean(axis=1)
                acts.append(activation(prosody(seg, sr)) if len(seg) > 0.6 * sr else None)
            known = [a for a in acts if a is not None]
            zs = dict(zip([i for i, a in enumerate(acts) if a is not None], zscores(known),
                          strict=True))
            last: dict[str, str] = {}
            for i, ln in enumerate(lines):
                clip = choose(bank[genders[ln["speaker"]]], zs.get(i, 0.0),
                              avoid={last.get(ln["speaker"], "")})
                last[ln["speaker"]] = clip["id"]
                styles_by_id[ln["id"]] = {"ref": clip["wav"], "ref_id": clip["id"],
                                          "ativacao_ref": round(clip["ativacao"], 3),
                                          "z_original": round(zs.get(i, 0.0), 2),
                                          "z_trecho": round(clip["z"], 2)}
        if engine == "chatterbox-v3-orig":  # experimento B: trecho original de cada fala
            orig_dir = Path(tempfile.mkdtemp(prefix=f"orig_{short}_"))
            for ln in lines:
                a, b = original_clip_bounds(ln["start"], ln["end"], len(vocals) / sr)
                clip = orig_dir / f"{ln['id']}.wav"
                sf.write(clip, vocals[int(a * sr):int(b * sr)].mean(axis=1), sr)
                styles_by_id[ln["id"]] = {**styles_by_id[ln["id"]], "emotion_ref": str(clip)}
                if cfg_weight is not None:
                    styles_by_id[ln["id"]]["cfg_weight"] = cfg_weight
        dialogue_info: dict[str, Any] = {}
        if engine == "moss":  # diálogo inteiro de uma vez, recortado por fala
            texts = {(ln["id"], v): normalize(out[v])
                     for ln, out in zip(lines, script, strict=True) for v in ("normal", "short")}
            wavs_by_key, tts_sr, dialogue_info = synth(lines, texts, cast)
            synth_out = {k: _trim(np.asarray(w, dtype=np.float32)) for k, w in wavs_by_key.items()}
        for vid in set(cast.values()) if engine != "moss" else ():
            todo = [(ln["id"], v,
                     normalize(out[v]) if plain
                     else heard_text(normalize(out[v]), heard[ln["id"]]) if heard
                     else tag_text(normalize(out[v]), out.get("delivery", "")) if tags
                     else normalize(out[v]))
                    for ln, out in zip(lines, script, strict=True)
                    if cast[ln["speaker"]] == vid for v in ("normal", "short")]
            if not todo:
                continue
            styles = [styles_by_id[lid] for lid, _, _ in todo]
            wavs, tts_sr = synth(vid, [t for _, _, t in todo], styles)
            for (lid, v, _), wav in zip(todo, wavs, strict=True):
                synth_out[(lid, v)] = _trim(np.asarray(wav, dtype=np.float32))

        dub = np.zeros(len(mne), dtype=np.float32)
        report = []
        for ln in lines:
            durations = {v: len(synth_out[(ln["id"], v)]) / tts_sr for v in ("normal", "short")}
            p = plan_line(ln["start"], ln["window_start"], ln["window_end"], durations)
            wav = synth_out[(ln["id"], p.variant)]
            # Folga antes do stretch e da marca: o TTS sai com pico ~0,99 e o Rubber Band passava
            # do teto (E2, 2026-11-08: até 106 amostras cortadas por fala). O nível é casado
            # com o original logo abaixo, então a folga não muda o volume final.
            wav = wav * (0.7 / max(float(np.abs(wav).max()), 0.7))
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
                           "estilo": ({k: v for k, v in styles_by_id[ln["id"]].items()
                                       if k != "emotion_ref"}
                                      if isinstance(styles_by_id[ln["id"]], dict)
                                      else styles_by_id[ln["id"]])})

        tag = f"{short}.{engine}{suffix}"
        mix_path = out_dir / f"{tag}.mix.wav"
        sf.write(mix_path, mne + dub[:, None], OUT_SR, subtype="FLOAT")  # sem teto: nada cortado
        sf.write(out_dir / f"{tag}.voz.wav", dub, OUT_SR, subtype="FLOAT")
        loud = _loudnorm_mux(work_dir / "video" / f"{short}.mp4", mix_path,
                             out_dir / f"{tag}.dub.mp4")
        summary = {
            "short": short, "roteiro": script_tag, "engine": engine, "elenco": cast,
            "etiquetas_de_emocao": "audio" if heard else tags,
            "etiquetas": ({lid: heard_tag(h) for lid, h in heard.items()} if heard else
                          {ln["id"]: delivery_to_tags(out.get("delivery", ""))[0]
                           for ln, out in zip(lines, script, strict=True)} if tags else None),
            "generos": genders, "falas": len(report), "dialogo": dialogue_info or None,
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
