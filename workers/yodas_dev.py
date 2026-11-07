"""Dados de fala espontânea pt-BR do YODAS para o LoRA de estilo do KittenTTS 2 (2026-11-07).

YODAS (espnet/yodas, CC BY 3.0: só vídeos do YouTube com licença Creative Commons) traz legendas
curtas por vídeo (`<vídeo>-<nº>-<início>-<fim> texto`, tempos em centésimos). Três etapas:

- `prep` (venv `tts-kitten`): fica com os vídeos em pt-BR pelas marcas do perfil do idioma
  (`dialeto` em `evals/languages/pt-BR.json`), junta legendas contíguas até o fim da frase
  (no máximo 12 s; as legendas cortam frase no meio) e grava um wav por frase + `manifest.jsonl`;
- `emotion` (venv `llm`): o Gemma ouve cada frase e diz emoção e intensidade (mesmo prompt de
  `emotion_dev`), em `manifest_emocao.jsonl`;
- `select_style`: frases emotivas (intensidade ≥ 2) mais uma parte de neutras, para o LoRA.

Nenhuma voz do YODAS vira voz da biblioteca: o LoRA de estilo mistura muitos locutores e só
ensina o jeito de falar; a identidade vem das vozes com consentimento.
"""

from __future__ import annotations

import base64
import io
import json
import random
import re
import tarfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from packages.pipeline.lines import ends_sentence

UTT = re.compile(r"^(?P<video>.{11})-(?P<idx>\d{5})-(?P<start>\d{8})-(?P<end>\d{8})$")
NOT_SPEECH = re.compile(r"[\[\]()♪♫*#]|https?://")
MAX_CHUNK_S, MIN_CHUNK_S, GAP_S = 12.0, 2.0, 0.05


def parse_text_line(line: str) -> dict[str, Any] | None:
    """Uma linha do texto do YODAS; None se o formato não bate ou o texto é vazio."""
    utt, _, text = line.strip().partition(" ")
    m = UTT.match(utt)
    if not m or not text.strip():
        return None
    return {"utt": utt, "video": m["video"], "idx": int(m["idx"]),
            "start": int(m["start"]) / 100, "end": int(m["end"]) / 100, "text": text.strip()}


def merge_sentences(segs: list[dict[str, Any]], max_s: float = MAX_CHUNK_S,
                    gap_s: float = GAP_S) -> list[dict[str, Any]]:
    """Junta legendas contíguas de um vídeo até fechar frase, sem passar de `max_s`."""
    chunks: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = []

    def close() -> None:
        if cur:
            chunks.append({"video": cur[0]["video"], "start": cur[0]["start"],
                           "end": cur[-1]["end"], "text": " ".join(s["text"] for s in cur),
                           "utts": [s["utt"] for s in cur]})
            cur.clear()

    for seg in sorted(segs, key=lambda s: s["idx"]):
        if cur and (seg["start"] - cur[-1]["end"] > gap_s or seg["end"] - cur[0]["start"] > max_s):
            close()
        cur.append(seg)
        if ends_sentence(seg["text"].split()[-1]):
            close()
    close()
    return chunks


def dialect_counts(texts: list[str], profile: dict[str, Any]) -> tuple[int, int]:
    """Quantas marcas da variante do perfil e da outra variante aparecem nos textos."""
    own = [re.compile(p) for p in profile["dialeto"]["marcas"]]
    other = [re.compile(p) for p in profile["dialeto"]["marcas_de_outra_variante"]]
    low = " ".join(texts).casefold()
    return (sum(len(r.findall(low)) for r in own), sum(len(r.findall(low)) for r in other))


def keep_video(own: int, other: int, min_own: int = 2) -> bool:
    """Vídeo fica se tem marcas suficientes da variante e nenhuma da outra. Não calibrado."""
    return other == 0 and own >= min_own


def keep_chunk(chunk: dict[str, Any], min_s: float = MIN_CHUNK_S,
               max_s: float = MAX_CHUNK_S) -> bool:
    dur = chunk["end"] - chunk["start"]
    return (min_s <= dur <= max_s and len(chunk["text"].split()) >= 3
            and not NOT_SPEECH.search(chunk["text"]))


def prep(raw_dir: Path, out_dir: Path, profile_path: Path) -> None:
    import numpy as np
    import soundfile as sf

    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    (out_dir / "wav").mkdir(parents=True, exist_ok=True)
    stats: dict[str, float] = defaultdict(float)
    with (out_dir / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
        for text_file in sorted((raw_dir / "text").glob("*.txt")):
            t0 = time.perf_counter()
            shard = text_file.stem
            by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for line in text_file.read_text(encoding="utf-8").splitlines():
                seg = parse_text_line(line)
                if seg:
                    by_video[seg["video"]].append(seg)
            chunks = []
            for segs in by_video.values():
                own, other = dialect_counts([s["text"] for s in segs], profile)
                stats["videos"] += 1
                if not keep_video(own, other):
                    stats["videos_fora_" + ("outra_variante" if other else "poucas_marcas")] += 1
                    continue
                stats["videos_ptbr"] += 1
                chunks += [c for c in merge_sentences(segs) if keep_chunk(c)]
            need = {u for c in chunks for u in c["utts"]}
            audio: dict[str, Any] = {}
            with tarfile.open(raw_dir / "audio" / f"{shard}.tar.gz", "r:gz") as tar:
                for member in tar:
                    utt = Path(member.name).stem
                    if member.isfile() and utt in need:
                        data, sr = sf.read(io.BytesIO(tar.extractfile(member).read()),
                                           dtype="float32")
                        audio[utt] = data if data.ndim == 1 else data.mean(axis=1)
            for c in chunks:
                if not all(u in audio for u in c["utts"]):
                    continue
                cid = c["utts"][0]
                path = out_dir / "wav" / c["video"] / f"{cid}.wav"
                path.parent.mkdir(exist_ok=True)
                wav = np.concatenate([audio[u] for u in c["utts"]])
                sf.write(path, wav, sr)
                seconds = len(wav) / sr
                manifest.write(json.dumps({"id": cid, "video": c["video"], "shard": shard,
                                           "wav": str(path), "texto": c["text"],
                                           "segundos": round(seconds, 2)},
                                          ensure_ascii=False) + "\n")
                stats["frases"] += 1
                stats["horas"] += seconds / 3600
            print(json.dumps({"shard": shard, **{k: round(v, 2) for k, v in stats.items()},
                              "segundos": round(time.perf_counter() - t0, 1)}), flush=True)


def emotion(manifest: Path, out: Path, model: str) -> None:
    from vllm import LLM, SamplingParams

    from workers.emotion_dev import PROMPT, parse_answer

    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    llm = LLM(model, max_model_len=4096, gpu_memory_utilization=0.9, max_num_seqs=64,
              limit_mm_per_prompt={"audio": 1})
    params = SamplingParams(temperature=0.0, max_tokens=120)
    t0 = time.perf_counter()
    with out.open("w", encoding="utf-8") as f:
        for i in range(0, len(rows), 1024):
            batch = rows[i:i + 1024]
            convs = [[{"role": "user", "content": [
                {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64," +
                                                    base64.b64encode(Path(r["wav"]).read_bytes())
                                                    .decode()}},
                {"type": "text", "text": PROMPT.format(text=r["texto"])}]}] for r in batch]
            for r, o in zip(batch, llm.chat(convs, params), strict=True):
                f.write(json.dumps({**r, **parse_answer(o.outputs[0].text)},
                                   ensure_ascii=False) + "\n")
            print(json.dumps({"feitas": i + len(batch), "total": len(rows),
                              "segundos": round(time.perf_counter() - t0, 1)}), flush=True)
    (out.parent / f"{out.stem}.meta.json").write_text(json.dumps(
        {"modelo": model, "parametros": {"temperature": 0.0}}), encoding="utf-8")


def select_style(rows: list[dict[str, Any]], neutral_ratio: float = 1.0,
                 max_examples: int | None = None, seed: int = 0,
                 max_per_emotion: int | None = None) -> list[dict[str, Any]]:
    """Frases emotivas (intensidade ≥ 2), no máximo `max_per_emotion` por emoção, mais
    `neutral_ratio` vezes esse número de neutras.

    O teto por emoção evita que a emoção mais comum domine: no YODAS pt, "contemplative"
    (narração calma) teve 1.668 frases e "angry", 50 (2026-11-07).
    """
    rng = random.Random(seed)
    by_emotion: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("valid") and r["emotion"] != "mundane" and r["intensity"] >= 2:
            by_emotion[r["emotion"]].append(r)
    expressive = []
    for group in by_emotion.values():
        rng.shuffle(group)
        expressive += group[:max_per_emotion] if max_per_emotion else group
    neutral = [r for r in rows if r.get("valid") and r["emotion"] == "mundane"]
    rng.shuffle(neutral)
    picked = expressive + neutral[:int(len(expressive) * neutral_ratio)]
    rng.shuffle(picked)
    return picked[:max_examples] if max_examples else picked
