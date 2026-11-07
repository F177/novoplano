"""LoRA por voz no modelo de linguagem do KittenTTS 2 (experimento, 2026-11-07). Venv `tts-kitten`.

O LM do KittenTTS 2 é um Qwen3 de ~1,7B que prevê tokens do codec S3 a partir do texto, com a
referência (transcrição + tokens de áudio) e o embedding de locutor como condição. O treino
reproduz o prompt da inferência (`kittenml.kittentts2.prompt`) e ensina o LM a prever os tokens
de áudio de cada trecho da gravação da voz.

- Dados: a gravação inteira da voz (`full.wav`) é transcrita (faster-whisper) e cortada em trechos
  de 3 a 10 s. Cada trecho usa como referência uma das gravações `ref_*.wav` da voz que não se
  sobrepõe a ele; trecho e referência iguais ensinariam o LM a copiar a referência.
- Um LoRA por voz (CLAUDE.md, biblioteca fixa), guardado na época de menor perda nos trechos de
  validação (~10%).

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


def _fit(tts: Any, name: str, trn: list[dict[str, Any]], val: list[dict[str, Any]],
         refs: dict[str, dict[str, Any]], out_dir: Path, epochs: int, lr: float, rank: int,
         eval_every: int | None = None, report: dict[str, Any] | None = None) -> None:
    """Treina o LoRA `name` e guarda o estado de menor perda na validação.

    Cada exemplo traz `texto`, `audio` (tokens S3), `refs` (chaves de `refs`, que guardam o
    prefixo de referência e o embedding de locutor) e, opcional, `emocao` (prefixa o controle
    de emoção do checkpoint, como a inferência faz quando o texto tem etiqueta).
    """
    import torch
    from kittenml.kittentts2.prompt import build_generation_prompt
    from peft import LoraConfig, get_peft_model_state_dict, inject_adapter_in_model
    from safetensors.torch import save_file

    t0 = time.perf_counter()
    lm, tm = tts.model, tts.token_map
    emotion_ids = tts.tokenizer.encode(tts.emotion_control, add_special_tokens=False)
    cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05,
                     target_modules=TARGET_MODULES)
    inject_adapter_in_model(cfg, lm, adapter_name=name)
    _activate(lm, name)
    params = []
    for n, p in lm.named_parameters():
        p.requires_grad = "lora_" in n and f".{name}." in n
        if p.requires_grad:
            p.data = p.data.float()
            params.append(p)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    def loss_of(ex: dict[str, Any], ref_key: str) -> Any:
        ref = refs[ref_key]
        prompt = build_generation_prompt(
            tm, tts.tokenizer.encode(ex["texto"], add_special_tokens=False),
            reference_prefix=ref["prefix"], emotion_ids=emotion_ids if ex.get("emocao") else None)
        target = [tm.audio_id_base + t for t in ex["audio"]] + [tm.speech_end_id]
        ids = torch.tensor([prompt + target], device=tts.device)
        labels = torch.tensor([[-100] * len(prompt) + target], device=tts.device)
        lm._pending_speaker_embedding = ref["embedding"]
        try:
            return lm(input_ids=ids, labels=labels).loss
        finally:
            lm._pending_speaker_embedding = None

    every = eval_every or len(trn)
    history: list[dict[str, Any]] = []
    best: tuple[float, Any, int] = (float("inf"), None, -1)
    losses: list[float] = []
    step = 0
    for _ in range(epochs):
        random.shuffle(trn)
        for ex in trn:
            lm.train()
            loss = loss_of(ex, random.choice(ex["refs"]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(float(loss))
            step += 1
            if step % every and step != epochs * len(trn):
                continue
            lm.eval()
            with torch.no_grad():
                v = sum(float(loss_of(e, e["refs"][0])) for e in val) / max(len(val), 1)
            history.append({"passo": step, "treino": round(sum(losses) / len(losses), 4),
                            "validacao": round(v, 4)})
            losses = []
            if v < best[0]:
                state = get_peft_model_state_dict(lm, adapter_name=name)
                best = (v, {k: t.detach().to(torch.bfloat16).cpu().clone()
                            for k, t in state.items()}, step)
            print(json.dumps({"lora": name, **history[-1]}), flush=True)

    for p in params:
        p.requires_grad = False
    out = out_dir / name
    out.mkdir(parents=True, exist_ok=True)
    save_file(best[1], str(out / "adapter.safetensors"))
    (out / "config.json").write_text(json.dumps(
        {"r": rank, "lora_alpha": 2 * rank, "lora_dropout": 0.05,
         "target_modules": TARGET_MODULES}), encoding="utf-8")
    (out / "report.json").write_text(json.dumps({
        "lora": name, "modelo_base": KITTEN_MODEL, "trechos_treino": len(trn),
        "trechos_validacao": len(val),
        "segundos_treino": round(sum(e["segundos"] for e in trn), 1),
        "melhor_passo": best[2], "melhor_validacao": round(best[0], 4),
        "parametros": {"epocas": epochs, "lr": lr, "rank": rank}, **(report or {}),
        "historico": history, "segundos": round(time.perf_counter() - t0, 1),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    _activate(lm, None)


def train(voices: dict[str, Path], out_dir: Path, epochs: int = 30, lr: float = 1e-4,
          rank: int = 16, seed: int = 0) -> None:
    """Um LoRA por voz, da gravação inteira de cada voz (pasta com full.wav e meta.json)."""
    import torch
    from kittenml import KittenTTS
    from kittenml.kittentts2 import text as text_utils

    random.seed(seed)
    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = {vid: _segments(vdir, out_dir / "dados" / vid) for vid, vdir in voices.items()}
    tts = KittenTTS(KITTEN_MODEL)
    for vid, vdir in voices.items():
        meta = json.loads((vdir / "meta.json").read_text(encoding="utf-8"))
        spans = {str(vdir / r["arquivo"]): (r["inicio"], r["fim"]) for r in meta["trechos"]}
        refs = {path: tts._clone_reference(path) for path in spans}
        examples = []
        for ch in data[vid]:
            free = [p for p, span in spans.items() if not overlaps(span, (ch["inicio"], ch["fim"]))]
            if free:
                examples.append({"texto": text_utils.normalize_text(ch["texto"], normalize=False),
                                 "audio": tts.codec.encode_reference(ch["wav"]), "refs": free,
                                 "segundos": ch["fim"] - ch["inicio"]})
        random.shuffle(examples)
        n_val = max(1, len(examples) // 10)  # ~10% para validação, ao menos um trecho
        _fit(tts, vid, examples[n_val:], examples[:n_val], refs, out_dir, epochs, lr, rank,
             report={"seed": seed})


def train_style(manifest: Path, out_dir: Path, name: str = "kitten_estilo_ptbr",
                epochs: int = 1, lr: float = 1e-4, rank: int = 32, neutral_ratio: float = 1.0,
                max_examples: int | None = None, min_sim: float = 0.7, eval_every: int = 500,
                seed: int = 0, max_per_emotion: int | None = 600) -> None:
    """LoRA de estilo: fala espontânea pt-BR de muitos locutores (YODAS), emoção etiquetada.

    A referência de cada frase é outra frase do mesmo vídeo com a voz mais parecida (cosseno do
    embedding de locutor ≥ `min_sim`), para não misturar locutores no mesmo exemplo. Frase
    emotiva entra com a etiqueta (`[angry] …`) e o controle de emoção, como na inferência. A
    validação usa vídeos inteiros separados, para não vazar locutor.
    """
    from collections import defaultdict

    import numpy as np
    import torch
    from kittenml import KittenTTS
    from kittenml.kittentts2 import text as text_utils
    from kittenml.kittentts2.prompt import build_reference_prefix

    from packages.ptbr.normalize import normalize
    from workers.yodas_dev import select_style

    random.seed(seed)
    torch.manual_seed(seed)
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    picked = select_style(rows, neutral_ratio, max_examples, seed, max_per_emotion)
    tts = KittenTTS(KITTEN_MODEL)
    tm = tts.token_map
    videos = {r["video"] for r in picked}
    by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["video"] in videos and r["segundos"] >= 3.0:
            by_video[r["video"]].append(r)
    def speaker(path: str) -> Any:
        try:  # trecho que fica vazio depois do corte de silêncio quebra o codificador
            return np.asarray(tts.speaker_encoder(path), np.float32)
        except RuntimeError:
            return None

    raw = {r["id"]: speaker(r["wav"]) for rs in by_video.values() for r in rs}
    raw.update({r["id"]: speaker(r["wav"]) for r in picked if r["id"] not in raw})
    def spoken(r: dict[str, Any]) -> str | None:
        try:  # legenda que o normalizador do projeto não cobre (ex.: ordinal > 1000) fica fora
            return text_utils.normalize_text(normalize(r["texto"]), normalize=False)
        except ValueError:
            return None

    texts = {r["id"]: spoken(r) for rs in by_video.values() for r in rs}
    texts.update({r["id"]: spoken(r) for r in picked if r["id"] not in texts})
    raw = {k: v for k, v in raw.items() if v is not None and texts.get(k)}
    unit = {k: v / (np.linalg.norm(v) + 1e-8) for k, v in raw.items()}
    picked = [r for r in picked if r["id"] in unit]
    by_video = {v: [r for r in rs if r["id"] in unit] for v, rs in by_video.items()}

    def text_of(r: dict[str, Any]) -> str:
        return texts[r["id"]]

    refs: dict[str, dict[str, Any]] = {}
    examples, skipped = [], 0
    for r in picked:
        cands = [(float(unit[r["id"]] @ unit[c["id"]]), c) for c in by_video.get(r["video"], [])
                 if c["id"] != r["id"]]
        if not cands or max(cands, key=lambda x: x[0])[0] < min_sim:
            skipped += 1
            continue
        ref = max(cands, key=lambda x: x[0])[1]
        if ref["id"] not in refs:
            refs[ref["id"]] = {
                "prefix": build_reference_prefix(
                    tm, tts.tokenizer.encode(text_of(ref), add_special_tokens=False),
                    tts.codec.encode_reference(ref["wav"])),
                "embedding": tts._speaker_embedding(raw[ref["id"]])}
        tagged = r["emotion"] != "mundane"
        examples.append({"texto": (f"[{r['emotion']}] " if tagged else "") + text_of(r),
                         "emocao": tagged, "audio": tts.codec.encode_reference(r["wav"]),
                         "refs": [ref["id"]], "segundos": r["segundos"], "video": r["video"],
                         "emotion": r["emotion"]})
    vids = sorted({e["video"] for e in examples})
    random.shuffle(vids)
    val_vids: set[str] = set()
    target = min(200, max(20, len(examples) // 50))
    for v in vids:
        if sum(e["video"] in val_vids for e in examples) >= target:
            break
        val_vids.add(v)
    val = [e for e in examples if e["video"] in val_vids][:200]
    trn = [e for e in examples if e["video"] not in val_vids]
    counts: dict[str, int] = defaultdict(int)
    for e in trn:
        counts[e["emotion"]] += 1
    print(json.dumps({"exemplos": len(examples), "treino": len(trn), "validacao": len(val),
                      "sem_referencia": skipped, "emocoes": counts}), flush=True)
    _fit(tts, name, trn, val, refs, out_dir, epochs, lr, rank, eval_every=eval_every,
         report={"dados": str(manifest), "emocoes_treino": counts, "sem_referencia": skipped,
                 "min_sim": min_sim, "neutras_por_emotiva": neutral_ratio, "seed": seed,
                 "max_por_emocao": max_per_emotion,
                 "videos_treino": len({e["video"] for e in trn})})
