"""T1.2d — E1: a atuação da referência passa para a síntese? Venv `tts-cbv3`.

Protocolo em `docs/t12d_e1_protocolo.md`. Duas etapas:

- `select`: para cada vídeo do YODAS2, um trecho calmo e um emotivo da mesma voz (embedding de
  locutor do Chatterbox, cosseno ≥ `MIN_SIM`), 5–12 s. "Ativação" de um trecho = variação de tom
  + variação de energia, em desvios padrão relativos ao próprio vídeo. Emotivo: emoção ≠ neutra,
  intensidade ≥ 2, ativação > 0; calmo: neutro, ativação < 0. Ficam os `n` vídeos com a maior
  diferença de ativação no par.
- `synth`: Chatterbox V3 pt-BR com parâmetros fixos e a mesma semente dentro de cada par.
  E1-a clona o próprio trecho; E1-b usa o timbre da voz do fundador e a atuação do trecho
  (tokens de condicionamento do T3), como no experimento B.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

MIN_SIM = 0.75
MIN_S, MAX_S = 5.0, 12.0
PARAMS = {"exaggeration": 0.5, "cfg_weight": 0.5, "temperature": 0.8}
LINES = [  # roteiros reais dos Shorts de dev (gemma-4-31B-it-FP8-dynamic)
    ("bronca", "Por que a gente tá dando milhares de dólares de crédito pra ela em vez de ela "
               "crescer e arrumar um emprego?"),
    ("indignacao", "Como assim? Você acabou de dizer que ela gastou milhares de dólares!"),
    ("empolgacao", "Que rugido da torcida! Hamilton completa uma recuperação incrível pra entrar "
                   "no top três."),
    ("neutra", "Quanto de dívida você tem?"),
    ("curta", "Liga pro seu pai agora."),
    ("riso", "É a mesma coisa que ter cagado no forno da pessoa."),
]


def activation(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Ativação de cada trecho: z do tom + z da energia, relativos aos trechos do mesmo vídeo."""
    import statistics

    out = {}
    for key in ("tom_semitons", "energia_db_std"):
        vals = [r[key] for r in rows]
        mu = statistics.fmean(vals)
        sd = statistics.pstdev(vals) or 1.0
        for r in rows:
            out[r["id"]] = out.get(r["id"], 0.0) + (r[key] - mu) / sd
    return out


def pick_pair(rows: list[dict[str, Any]], sim: Any) -> tuple[dict, dict, float] | None:
    """Par (calmo, emotivo, diferença de ativação) de um vídeo, ou None.

    `sim(a, b)` devolve o cosseno entre os embeddings de locutor de dois trechos.
    """
    act = activation(rows)
    long_enough = [r for r in rows if MIN_S <= r["segundos"] <= MAX_S and r.get("valid", True)]
    emo = [r for r in long_enough if r["emotion"] != "mundane" and r["intensity"] >= 2
           and act[r["id"]] > 0]
    calm = [r for r in long_enough if r["emotion"] == "mundane" and act[r["id"]] < 0]
    best = None
    for e in sorted(emo, key=lambda r: -act[r["id"]])[:10]:
        for c in sorted(calm, key=lambda r: act[r["id"]])[:10]:
            diff = act[e["id"]] - act[c["id"]]
            if (best is None or diff > best[2]) and sim(c, e) >= MIN_SIM:
                best = (c, e, diff)
    return best


def _model() -> Any:
    sys.path.insert(0, os.environ.get("CHATTERBOX_V3_SRC", "/workspace/cbv3_space"))
    from chatterbox.src.chatterbox.tts import ChatterboxTTS

    return ChatterboxTTS.from_pretrained("cuda")


def select(manifest: Path, out: Path, n: int = 4) -> None:
    import librosa
    import numpy as np

    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    by_video: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_video.setdefault(r["video"], []).append(r)
    model = _model()
    cache: dict[str, Any] = {}

    def emb(r: dict[str, Any]) -> Any:
        if r["id"] not in cache:
            wav, _ = librosa.load(r["wav"], sr=16000)
            v = model.ve.embeds_from_wavs([wav], sample_rate=16000)[0]
            cache[r["id"]] = v / (np.linalg.norm(v) + 1e-8)
        return cache[r["id"]]

    pairs = []
    for video, rs in by_video.items():
        if len(rs) < 10:
            continue
        p = pick_pair(rs, lambda a, b: float(emb(a) @ emb(b)))
        if p:
            pairs.append((video, *p))
    pairs.sort(key=lambda x: -x[3])
    out.mkdir(parents=True, exist_ok=True)
    chosen = []
    for k, (video, c, e, diff) in enumerate(pairs[:n]):
        item = {"locutor": k, "video": video, "diferenca_ativacao": round(diff, 2)}
        for kind, r in (("calmo", c), ("emotivo", e)):
            dst = out / f"{k}_{video}_{kind}.wav"
            shutil.copy(r["wav"], dst)
            item[kind] = {"wav": str(dst), "texto": r["texto"], "emocao": r["emotion"],
                          "intensidade": r["intensity"], "segundos": r["segundos"],
                          "tom_semitons": r["tom_semitons"],
                          "energia_db_std": r["energia_db_std"]}
        chosen.append(item)
    (out / "pares.json").write_text(json.dumps(
        {"candidatos": len(pairs), "pares": chosen}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(json.dumps({"videos_com_par": len(pairs), "escolhidos": len(chosen)}), flush=True)


def synth(pairs_path: Path, founder_ref: Path, out: Path) -> None:
    import soundfile as sf
    import torch

    sys.path.insert(0, os.environ.get("CHATTERBOX_V3_SRC", "/workspace/cbv3_space"))
    from chatterbox.src.chatterbox.models.t3.modules.cond_enc import T3Cond
    from chatterbox.src.chatterbox.tts import Conditionals

    pairs = json.loads(pairs_path.read_text(encoding="utf-8"))["pares"]
    model = _model()
    model.prepare_conditionals(str(founder_ref), exaggeration=PARAMS["exaggeration"])
    founder = model.conds

    def split(perf_wav: str) -> Any:
        model.prepare_conditionals(perf_wav, exaggeration=PARAMS["exaggeration"])
        return Conditionals(T3Cond(
            speaker_emb=founder.t3.speaker_emb,
            cond_prompt_speech_tokens=model.conds.t3.cond_prompt_speech_tokens,
            emotion_adv=PARAMS["exaggeration"] * torch.ones(1, 1, 1)).to(device="cuda"),
            founder.gen)

    meta = []
    for p in pairs:
        k = p["locutor"]
        for j, (name, text) in enumerate(LINES):
            for exp in ("e1a", "e1b"):
                (out / exp).mkdir(parents=True, exist_ok=True)
                for kind in ("calmo", "emotivo"):
                    ref = p[kind]["wav"]
                    torch.manual_seed(1000 * k + j)  # mesma semente dentro do par
                    if exp == "e1a":
                        wav = model.generate(text, audio_prompt_path=ref, language_id="pt",
                                             **PARAMS)
                    else:
                        model.conds = split(ref)
                        wav = model.generate(text, language_id="pt", **PARAMS)
                    path = out / exp / f"{k}_{name}_{kind}.wav"
                    sf.write(path, wav.squeeze(0).cpu().numpy(), model.sr)
                    meta.append({"exp": exp, "locutor": k, "fala": name, "ref": kind,
                                 "wav": str(path)})
        print(json.dumps({"locutor": k, "clipes": len(meta)}), flush=True)
    (out / "clipes.json").write_text(json.dumps(
        {"modelo": "ResembleAI/Chatterbox-Multilingual-pt-br (V3)", "parametros": PARAMS,
         "timbre_e1b": str(founder_ref), "clipes": meta}, ensure_ascii=False, indent=1),
        encoding="utf-8")


def synth_d(pairs_path: Path, out: Path, keep: list[int] | None = None) -> None:
    """E1-d: atuação (T3) do trecho emotivo; som (S3Gen) do emotivo ("inteira") ou do calmo e
    limpo da mesma pessoa ("separada"). Mesma semente dentro do par."""
    import soundfile as sf
    import torch

    sys.path.insert(0, os.environ.get("CHATTERBOX_V3_SRC", "/workspace/cbv3_space"))
    from chatterbox.src.chatterbox.tts import Conditionals

    pairs = [p for p in json.loads(pairs_path.read_text(encoding="utf-8"))["pares"]
             if not keep or p["locutor"] in keep]
    model = _model()
    (out / "e1d").mkdir(parents=True, exist_ok=True)
    meta = []
    for p in pairs:
        k = p["locutor"]
        model.prepare_conditionals(p["emotivo"]["wav"], exaggeration=PARAMS["exaggeration"])
        emo = model.conds
        model.prepare_conditionals(p["calmo"]["wav"], exaggeration=PARAMS["exaggeration"])
        calm = model.conds
        conds = {"inteira": emo, "separada": Conditionals(emo.t3, calm.gen)}
        for j, (name, text) in enumerate(LINES):
            for kind, c in conds.items():
                model.conds = c
                torch.manual_seed(1000 * k + j)
                wav = model.generate(text, language_id="pt", **PARAMS)
                path = out / "e1d" / f"{k}_{name}_{kind}.wav"
                sf.write(path, wav.squeeze(0).cpu().numpy(), model.sr)
                meta.append({"exp": "e1d", "locutor": k, "fala": name, "ref": kind,
                             "wav": str(path)})
        print(json.dumps({"locutor": k, "clipes": len(meta)}), flush=True)
    (out / "clipes_e1d.json").write_text(json.dumps(
        {"modelo": "ResembleAI/Chatterbox-Multilingual-pt-br (V3)", "parametros": PARAMS,
         "lados": ["inteira", "separada"], "clipes": meta}, ensure_ascii=False, indent=1),
        encoding="utf-8")


def run_e(clips_path: Path, out: Path, skip: list[int] | None = None) -> None:
    """E1-e: converte os clipes do E1-a (atuação clonada de trechos reais) para a voz pronta do
    Chatterbox (conversão de voz do próprio Chatterbox, MIT) e mede, antes e depois, ativação,
    pronúncia e cara de português. Passa se a diferença de ativação emotivo − calmo sobreviver
    e o erro de caracteres ficar abaixo de 5%."""
    import librosa
    import numpy as np
    import soundfile as sf
    from faster_whisper import WhisperModel

    sys.path.insert(0, os.environ.get("CHATTERBOX_V3_SRC", "/workspace/cbv3_space"))
    from chatterbox.src.chatterbox.vc import ChatterboxVC

    from workers.a3_dev import activation
    from workers.kitten_eval_dev import cer
    from workers.yodas2_dev import prosody

    clips = [c for c in json.loads(clips_path.read_text(encoding="utf-8"))["clipes"]
             if c["exp"] == "e1a" and c["locutor"] not in (skip or [])]
    texts = dict(LINES)
    vc = ChatterboxVC.from_pretrained("cuda")
    asr = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
    (out / "e1e").mkdir(parents=True, exist_ok=True)

    def measure(path: str, text: str) -> dict[str, float]:
        x, sr = librosa.load(path, sr=None)
        x16 = librosa.resample(x, orig_sr=sr, target_sr=16000)
        _, info = asr.transcribe(x16, language=None, condition_on_previous_text=False)
        segs, _ = asr.transcribe(x16, language="pt", condition_on_previous_text=False)
        return {"ativacao": activation(prosody(x, sr)),
                "cer": cer(text, " ".join(s.text for s in segs)),
                "p_pt": dict(info.all_language_probs or []).get("pt", 0.0)}

    rows, meta = [], []
    for c in clips:
        src = str(out / "e1a" / Path(c["wav"]).name)
        dst = out / "e1e" / Path(c["wav"]).name
        sf.write(dst, vc.generate(src).squeeze(0).numpy(), vc.sr)
        before, after = measure(src, texts[c["fala"]]), measure(str(dst), texts[c["fala"]])
        rows.append({**c, "antes": before, "depois": after})
        meta.append({**c, "exp": "e1e", "wav": str(dst)})
    summary = {}
    for stage in ("antes", "depois"):
        emo = [r[stage]["ativacao"] for r in rows if r["ref"] == "emotivo"]
        calm = [r[stage]["ativacao"] for r in rows if r["ref"] == "calmo"]
        gap = float(np.mean(emo) - np.mean(calm))
        summary[stage] = {"ativacao_emotivo_menos_calmo": round(gap, 2),
                          "cer": round(float(np.mean([r[stage]["cer"] for r in rows])), 3),
                          "p_pt": round(float(np.mean([r[stage]["p_pt"] for r in rows])), 3)}
    (out / "e1e.json").write_text(json.dumps({"resumo": summary, "clipes": rows},
                                             ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "clipes_e1e.json").write_text(json.dumps({"clipes": meta}, ensure_ascii=False,
                                                    indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
