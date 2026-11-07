"""LoRA por voz no modelo de linguagem do KittenTTS 2 (experimento, 2026-11-07). Venv `tts-kitten`.

O LM do KittenTTS 2 é um Qwen3 de ~1,7B que prevê tokens do codec S3 a partir do texto, com a
referência (transcrição + tokens de áudio) e o embedding de locutor como condição. O treino
reproduz o prompt da inferência (`kittenml.kittentts2.prompt`) e ensina o LM a prever os tokens
de áudio de cada trecho da gravação da voz.

- Dados: a gravação inteira da voz (`full.wav`) é transcrita (faster-whisper) e cortada em trechos
  de 3 a 10 s. Cada trecho usa como referência uma das gravações `ref_*.wav` da voz que não se
  sobrepõe a ele; trecho e referência iguais ensinariam o LM a copiar a referência.
- Um LoRA por voz (CLAUDE.md, biblioteca fixa), guardado na época de menor perda no trecho de
  validação.

Licença: Stellon Labs Community License permite "fine tune" e "low-rank adaptation"; o LoRA é obra
derivada (atribuição "Powered by KittenML" e registro para uso comercial continuam valendo).
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

KITTEN_MODEL = "KittenML/kitten-tts-2"
SEGMENT_ASR = "large-v3-turbo"  # faster-whisper
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MIN_CHUNK_S, MAX_CHUNK_S = 3.0, 10.0


def chunk_segments(segments: list[tuple[float, float, str]], min_s: float = MIN_CHUNK_S,
                   max_s: float = MAX_CHUNK_S) -> list[tuple[float, float, str]]:
    """Junta segmentos consecutivos do ASR em trechos de `min_s` a `max_s` segundos.

    Segmento sozinho mais longo que `max_s` é descartado (sem tempo por palavra para cortar).
    """
    chunks: list[tuple[float, float, str]] = []
    cur: list[tuple[float, float, str]] = []
    for seg in segments:
        if seg[1] - seg[0] > max_s:
            if cur and cur[-1][1] - cur[0][0] >= min_s:
                chunks.append((cur[0][0], cur[-1][1], " ".join(s[2] for s in cur)))
            cur = []
            continue
        if cur and seg[1] - cur[0][0] > max_s:
            if cur[-1][1] - cur[0][0] >= min_s:
                chunks.append((cur[0][0], cur[-1][1], " ".join(s[2] for s in cur)))
            cur = []
        cur.append(seg)
    if cur and cur[-1][1] - cur[0][0] >= min_s:
        chunks.append((cur[0][0], cur[-1][1], " ".join(s[2] for s in cur)))
    return [(a, b, " ".join(t.split())) for a, b, t in chunks]


def overlaps(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _segments(voice_dir: Path, work: Path) -> list[dict[str, Any]]:
    """Trechos da gravação inteira com transcrição, gravados em `work`."""
    import librosa
    import soundfile as sf
    from faster_whisper import WhisperModel

    from packages.ptbr.normalize import normalize

    audio, sr = librosa.load(str(voice_dir / "full.wav"), sr=None, mono=True)
    asr = WhisperModel(SEGMENT_ASR, device="cuda", compute_type="float16")
    segs, _ = asr.transcribe(librosa.resample(audio, orig_sr=sr, target_sr=16000),
                             language="pt", vad_filter=True, condition_on_previous_text=False)
    chunks = chunk_segments([(s.start, s.end, s.text.strip()) for s in segs])
    work.mkdir(parents=True, exist_ok=True)
    out = []
    for i, (a, b, text) in enumerate(chunks):
        path = work / f"chunk_{i:03d}.wav"
        sf.write(path, audio[int(a * sr):int(b * sr)], sr)
        out.append({"wav": str(path), "inicio": a, "fim": b, "texto": normalize(text)})
    del asr
    return out


def _activate(lm: Any, name: str | None) -> None:
    """Liga só o LoRA `name` (None desliga todos)."""
    from peft.tuners.lora import LoraLayer

    for module in lm.modules():
        if isinstance(module, LoraLayer):
            module.enable_adapters(name is not None)
            if name is not None:
                module.set_adapter(name)


def load_adapters(lm: Any, lora_dir: Path) -> list[str]:
    """Injeta no LM os LoRAs salvos em `lora_dir/<voz>/`; devolve os nomes."""
    from peft import LoraConfig, inject_adapter_in_model, set_peft_model_state_dict
    from safetensors.torch import load_file

    names = []
    for d in sorted(p for p in lora_dir.iterdir() if (p / "adapter.safetensors").exists()):
        cfg = LoraConfig(**json.loads((d / "config.json").read_text(encoding="utf-8")))
        inject_adapter_in_model(cfg, lm, adapter_name=d.name)
        set_peft_model_state_dict(lm, load_file(str(d / "adapter.safetensors")),
                                  adapter_name=d.name)
        names.append(d.name)
    _activate(lm, None)
    return names


def train(voices: dict[str, Path], out_dir: Path, epochs: int = 30, lr: float = 1e-4,
          rank: int = 16, seed: int = 0) -> None:
    import torch
    from kittenml import KittenTTS
    from kittenml.kittentts2 import text as text_utils
    from kittenml.kittentts2.prompt import build_generation_prompt
    from peft import LoraConfig, get_peft_model_state_dict, inject_adapter_in_model
    from safetensors.torch import save_file

    random.seed(seed)
    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = {vid: _segments(vdir, out_dir / "dados" / vid) for vid, vdir in voices.items()}
    tts = KittenTTS(KITTEN_MODEL)
    lm, tm = tts.model, tts.token_map

    for vid, vdir in voices.items():
        t0 = time.perf_counter()
        meta = json.loads((vdir / "meta.json").read_text(encoding="utf-8"))
        refs = [(vdir / r["arquivo"], (r["inicio"], r["fim"])) for r in meta["trechos"]]
        ref_cache = {str(p): tts._clone_reference(str(p)) for p, _ in refs}
        examples = []
        for ch in data[vid]:
            free = [str(p) for p, span in refs if not overlaps(span, (ch["inicio"], ch["fim"]))]
            if not free:
                continue
            text = text_utils.normalize_text(ch["texto"], normalize=False)
            audio = tts.codec.encode_reference(ch["wav"])
            examples.append({"texto": text, "audio": audio, "refs": free,
                             "segundos": ch["fim"] - ch["inicio"]})
        random.shuffle(examples)
        val, trn = examples[:1], examples[1:]

        cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05,
                         target_modules=TARGET_MODULES)
        inject_adapter_in_model(cfg, lm, adapter_name=vid)
        _activate(lm, vid)
        params = []
        for n, p in lm.named_parameters():
            p.requires_grad = "lora_" in n and f".{vid}." in n
            if p.requires_grad:
                p.data = p.data.float()
                params.append(p)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

        def loss_of(ex: dict[str, Any], ref_path: str,
                    cache: dict[str, Any] = ref_cache) -> Any:
            ref = cache[ref_path]
            prompt = build_generation_prompt(
                tm, tts.tokenizer.encode(ex["texto"], add_special_tokens=False),
                reference_prefix=ref["prefix"])
            target = [tm.audio_id_base + t for t in ex["audio"]] + [tm.speech_end_id]
            ids = torch.tensor([prompt + target], device=tts.device)
            labels = torch.tensor([[-100] * len(prompt) + target], device=tts.device)
            lm._pending_speaker_embedding = ref["embedding"]
            try:
                return lm(input_ids=ids, labels=labels).loss
            finally:
                lm._pending_speaker_embedding = None

        history, best = [], (float("inf"), None, -1)
        for epoch in range(epochs):
            lm.train()
            random.shuffle(trn)
            losses = []
            for ex in trn:
                loss = loss_of(ex, random.choice(ex["refs"]))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                losses.append(float(loss))
            lm.eval()
            with torch.no_grad():
                v = sum(float(loss_of(ex, ex["refs"][0])) for ex in val) / max(len(val), 1)
            history.append({"epoca": epoch, "treino": round(sum(losses) / len(losses), 4),
                            "validacao": round(v, 4)})
            if v < best[0]:
                state = get_peft_model_state_dict(lm, adapter_name=vid)
                best = (v, {k: t.detach().to(torch.bfloat16).cpu().clone()
                            for k, t in state.items()}, epoch)
            print(json.dumps({"voz": vid, **history[-1]}), flush=True)

        for p in params:
            p.requires_grad = False
        vout = out_dir / vid
        vout.mkdir(parents=True, exist_ok=True)
        save_file(best[1], str(vout / "adapter.safetensors"))
        (vout / "config.json").write_text(json.dumps(
            {"r": rank, "lora_alpha": 2 * rank, "lora_dropout": 0.05,
             "target_modules": TARGET_MODULES}), encoding="utf-8")
        (vout / "report.json").write_text(json.dumps({
            "voz": vid, "modelo_base": KITTEN_MODEL, "trechos_treino": len(trn),
            "trechos_validacao": len(val), "segundos_treino": round(sum(e["segundos"]
                                                                        for e in trn), 1),
            "melhor_epoca": best[2], "melhor_validacao": round(best[0], 4),
            "parametros": {"epocas": epochs, "lr": lr, "rank": rank, "seed": seed},
            "historico": history, "segundos": round(time.perf_counter() - t0, 1),
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        _activate(lm, None)
