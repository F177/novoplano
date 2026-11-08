"""Entrada dos workers de GPU: `python -m workers <subcomando>` no venv da etapa.

    python -m workers smoke tts --out x.wav     # venv tts (Qwen3-TTS)
    python -m workers smoke asr --audio x.wav   # venv asr (faster-whisper, whisperx, pyannote)
    python -m workers smoke llm                 # venv llm (vLLM)

Cada smoke imprime uma linha JSON com modelo, revisão, parâmetros e tempo, no formato do
metadado de job (CLAUDE.md). Bibliotecas pesadas são importadas só dentro do subcomando.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

SMOKE_TEXT_PT = "Fala, galera! Hoje a gente vai testar a dublagem."
TTS_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
ASR_MODEL = "large-v3"
LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def _report(venv: str, model: str, params: dict[str, Any], t0: float, **out: Any) -> None:
    import torch

    line = {"smoke": venv, "modelo": model, "parametros": params,
            "segundos": round(time.perf_counter() - t0, 2), "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, **out}
    print(json.dumps(line, ensure_ascii=False), flush=True)


def smoke_tts(args: argparse.Namespace) -> None:
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    t0 = time.perf_counter()
    params = {"speaker": "Ryan", "language": "Portuguese", "attn": "sdpa"}
    model = Qwen3TTSModel.from_pretrained(TTS_MODEL, device_map="cuda:0", dtype=torch.bfloat16,
                                          attn_implementation="sdpa")
    wavs, sr = model.generate_custom_voice(text=SMOKE_TEXT_PT, language="Portuguese",
                                           speaker="Ryan")
    sf.write(args.out, wavs[0], sr)
    _report("tts", TTS_MODEL, params, t0, sr=sr, duracao_s=round(len(wavs[0]) / sr, 2))


def smoke_tts_chatterbox(args: argparse.Namespace) -> None:
    import soundfile as sf
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    t0 = time.perf_counter()
    model = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    wav = model.generate(SMOKE_TEXT_PT, language_id="pt")
    sf.write(args.out, wav.squeeze(0).cpu().numpy(), model.sr)
    _report("tts-chatterbox", "ResembleAI/chatterbox (multilingual)", {"language_id": "pt"},
            t0, sr=model.sr)


def smoke_tts_voxcpm(args: argparse.Namespace) -> None:
    import soundfile as sf
    from voxcpm import VoxCPM

    t0 = time.perf_counter()
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2")
    wav = model.generate(text=SMOKE_TEXT_PT)
    sr = model.tts_model.sample_rate
    sf.write(args.out, wav, sr)
    _report("tts-voxcpm", "openbmb/VoxCPM2", {}, t0, sr=sr)


def smoke_asr(args: argparse.Namespace) -> None:
    import pyannote.audio  # noqa: F401 (só confirma que importa)
    import whisperx  # noqa: F401
    from faster_whisper import WhisperModel

    t0 = time.perf_counter()
    params = {"compute_type": "float16", "language": "pt", "condition_on_previous_text": False}
    model = WhisperModel(ASR_MODEL, device="cuda", compute_type="float16")
    segments, _ = model.transcribe(args.audio, language="pt", condition_on_previous_text=False)
    text = " ".join(s.text.strip() for s in segments)
    if not text:
        raise SystemExit("smoke asr: transcrição vazia")
    _report("asr", f"faster-whisper {ASR_MODEL}", params, t0, texto=text)


def smoke_llm(args: argparse.Namespace) -> None:
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    params = {"temperature": 0.0, "max_tokens": 40, "gpu_memory_utilization": 0.3}
    llm = LLM(LLM_MODEL, gpu_memory_utilization=0.3)
    messages = [{"role": "user", "content": "Translate to Brazilian Portuguese, spoken "
                 "register. Reply with the translation only: What are you talking about?"}]
    out = llm.chat(messages, SamplingParams(temperature=0.0, max_tokens=40))
    text = out[0].outputs[0].text.strip()
    if not text:
        raise SystemExit("smoke llm: resposta vazia")
    _report("llm", LLM_MODEL, params, t0, resposta=text)


SMOKES: dict[str, Callable[[argparse.Namespace], None]] = {
    "tts": smoke_tts, "tts-chatterbox": smoke_tts_chatterbox, "tts-voxcpm": smoke_tts_voxcpm,
    "asr": smoke_asr, "llm": smoke_llm,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m workers")
    sub = parser.add_subparsers(dest="comando", required=True)
    smoke = sub.add_parser("smoke", help="teste rápido do venv")
    smoke.add_argument("venv", choices=sorted(SMOKES))
    smoke.add_argument("--out", default="/root/smoke.wav", help="wav de saída (TTS)")
    smoke.add_argument("--audio", help="wav de entrada (ASR)")

    tr = sub.add_parser("dev-transcribe", help="WhisperX + pyannote nos wavs (venv asr, T1.2)")
    tr.add_argument("--audio-dir", required=True, type=Path)
    tr.add_argument("--out", required=True, type=Path)

    sc = sub.add_parser("script", help="roteiro por LLM via vLLM (venv llm, T1.2)")
    sc.add_argument("--inputs", required=True, type=Path)
    sc.add_argument("--out", required=True, type=Path)
    sc.add_argument("--model", required=True)
    sc.add_argument("--kv-cache-dtype", default="auto")
    sc.add_argument("--max-model-len", type=int, default=16384)
    sc.add_argument("--gpu-memory-utilization", type=float, default=0.9)

    sp = sub.add_parser("separate-dev",
                        help="separação provisória (htdemucs: venv asr; roformer: venv sep)")
    sp.add_argument("--audio-dir", required=True, type=Path)
    sp.add_argument("--out", required=True, type=Path)
    sp.add_argument("--model", choices=["htdemucs", "roformer"], default="htdemucs")

    kl = sub.add_parser("kitten-lora", help="LoRA por voz no KittenTTS 2 (venv tts-kitten)")
    kl.add_argument("--voice", action="append", required=True,
                    help="<nome da voz>=<pasta com full.wav, meta.json e ref_*.wav>")
    kl.add_argument("--out", required=True, type=Path)
    kl.add_argument("--epochs", type=int, default=30)
    kl.add_argument("--lr", type=float, default=1e-4)
    kl.add_argument("--rank", type=int, default=16)

    yp = sub.add_parser("yodas-prep", help="frases pt-BR do YODAS (venv tts-kitten)")
    yp.add_argument("--raw", required=True, type=Path, help="pasta do shard (audio/, text/)")
    yp.add_argument("--out", required=True, type=Path)
    yp.add_argument("--profile", type=Path, default=Path("evals/languages/pt-BR.json"))
    ye = sub.add_parser("yodas-emotion", help="emoção de cada frase do YODAS (venv llm)")
    ye.add_argument("--manifest", required=True, type=Path)
    ye.add_argument("--out", required=True, type=Path)
    ye.add_argument("--model", default="google/gemma-4-12B-it")
    ks = sub.add_parser("kitten-lora-style", help="LoRA de estilo pt-BR (venv tts-kitten)")
    ks.add_argument("--manifest", required=True, type=Path)
    ks.add_argument("--out", required=True, type=Path)
    ks.add_argument("--name", default="kitten_estilo_ptbr")
    ks.add_argument("--epochs", type=int, default=1)
    ks.add_argument("--lr", type=float, default=1e-4)
    ks.add_argument("--rank", type=int, default=32)
    ks.add_argument("--neutral-ratio", type=float, default=1.0)
    ks.add_argument("--max-examples", type=int)
    ks.add_argument("--eval-every", type=int, default=500)
    ks.add_argument("--max-per-emotion", type=int, default=600)

    ke = sub.add_parser("kitten-eval", help="mede pronúncia e sotaque do Kitten (venv tts-kitten)")
    ke.add_argument("--work", required=True, type=Path)
    ke.add_argument("--script", required=True)
    ke.add_argument("--short", required=True)
    ke.add_argument("--voice", action="append", required=True,
                    help="<nome>=builtin:<voz> ou <nome>=<trecho.wav>")
    ke.add_argument("--emotions", type=Path)
    ke.add_argument("--lora", action="append", type=Path, help="pasta com LoRAs")
    ke.add_argument("--out", required=True, type=Path)

    y2 = sub.add_parser("yodas2-prep", help="frases pt-BR do YODAS2, Whisper nosso (venv dados)")
    y2.add_argument("--raw", required=True, type=Path, help="pasta com audio/, text/")
    y2.add_argument("--out", required=True, type=Path)
    y2.add_argument("--profile", type=Path, default=Path("evals/languages/pt-BR.json"))
    y2.add_argument("--shard", action="append")
    y2.add_argument("--max-videos", type=int)

    e1 = sub.add_parser("e1", help="T1.2d E1: atuação pela referência (venv tts-cbv3)")
    e1.add_argument("etapa", choices=["select", "synth", "synth-d", "run-e"])
    e1.add_argument("--manifest", type=Path, help="select: manifest_emocao.jsonl")
    e1.add_argument("--pairs", type=Path, help="synth: pares.json")
    e1.add_argument("--founder-ref", type=Path, help="synth: trecho da voz do fundador")
    e1.add_argument("--out", required=True, type=Path)
    e1.add_argument("-n", type=int, default=4)
    e1.add_argument("--locutor", action="append", type=int, help="synth-d: só estes")

    ds = sub.add_parser("diar-sweep", help="A1: limiar de agrupamento do pyannote (venv asr)")
    ds.add_argument("--audio-dir", required=True, type=Path)
    ds.add_argument("--out", required=True, type=Path)
    ds.add_argument("--set", action="append", required=True, help="threshold=0.5,Fb=0.3")

    a3 = sub.add_parser("a3", help="A3: banco de atuação sintético (venv tts-kitten)")
    a3.add_argument("--out", required=True, type=Path)
    a3.add_argument("--voice", action="append")

    mo = sub.add_parser("mos", help="UTMOSv2 + Audiobox Aesthetics por clipe (venv mos)")
    mo.add_argument("--dir", required=True, type=Path, help="pasta com .wav (recursivo)")
    mo.add_argument("--out", required=True, type=Path)

    ju = sub.add_parser("judge", help="juiz de naturalidade pt-BR (real × sintético)")
    ju.add_argument("etapa", choices=["synth-kitten", "synth-chatterbox", "train", "score"])
    ju.add_argument("--manifest", type=Path, help="frases reais do YODAS2")
    ju.add_argument("--synth", action="append", type=Path, help="train: manifests sintéticos")
    ju.add_argument("--dir", type=Path, help="score: pasta com .wav (recursivo)")
    ju.add_argument("--model", type=Path, help="score: pasta do juiz")
    ju.add_argument("--out", required=True, type=Path)

    a3b = sub.add_parser("a3b", help="A3b: gerador que varia a atuação mantendo a voz")
    a3b.add_argument("motor", choices=["chatterbox", "voxcpm"])
    a3b.add_argument("--out", required=True, type=Path)

    lsp = sub.add_parser("line-speakers", help="A1b: locutor por fala inteira (venv tts-cbv3)")
    lsp.add_argument("--work", required=True, type=Path)
    lsp.add_argument("--out", required=True, type=Path)
    lsp.add_argument("--counts", required=True, type=Path, help="json {short: nº de locutores}")

    al = sub.add_parser("alvos", help="vozes-alvo da conversão (venv tts-kitten)")
    al.add_argument("--out", required=True, type=Path)

    e2 = sub.add_parser("e2", help="escada de qualidade por etapa (venv tts-kitten)")
    e2.add_argument("--out", required=True, type=Path)

    en = sub.add_parser("enhance", help="realce da voz dublada (venv enh-re ou enh-lava)")
    en.add_argument("modelo", choices=["resemble", "lava"])
    en.add_argument("--wav", action="append", required=True, type=Path)
    en.add_argument("--out", required=True, type=Path)

    sd = sub.add_parser("slice-dub", help="dublagem da fatia ponta a ponta (venv tts, T1.2b)")
    sd.add_argument("--work", required=True, type=Path)
    sd.add_argument("--script", required=True, help="tag do roteiro em <work>/script/")
    sd.add_argument("--out", required=True, type=Path)
    sd.add_argument("--engine", default="qwen",
                    choices=["qwen", "kitten", "kitten-pronta", "atuacao", "chatterbox",
                             "chatterbox-v3", "chatterbox-v3-orig", "voxcpm", "moss"])
    sd.add_argument("--female-ref", type=Path, help="voz feminina (kitten, chatterbox)")
    sd.add_argument("--only", action="append", help="só estes Shorts")
    sd.add_argument("--male-ref", type=Path, help="voz masculina (kitten, chatterbox)")
    sd.add_argument("--tags", action="store_true", help="emoção pela nota (kitten)")
    sd.add_argument("--suffix", default="", help="sufixo do arquivo de saída")
    sd.add_argument("--emotions", type=Path, help="pasta com <short>.emotion.json")
    sd.add_argument("--cfg-weight", type=float, help="cfg_weight fixo (chatterbox-v3-orig)")
    sd.add_argument("--lora", type=Path, help="pasta com um LoRA por voz (kitten)")
    sd.add_argument("--genero", action="append", default=[],
                    help="SPEAKER_02=m: gênero informado vence o F0")

    vr = sub.add_parser("voice-refs", help="referências de voz candidatas (venv tts-voxcpm ou "
                        "tts-chatterbox)")
    vr.add_argument("model", choices=["voxcpm", "chatterbox"])
    vr.add_argument("--out", required=True, type=Path)

    vb = sub.add_parser("voice-bench", help="benchmark de timbre com vozes embutidas")
    vb.add_argument("engine", choices=["kitten", "kokoro", "qwen", "chatterbox",
                                       "kitten-clone", "chatterbox-clone"])
    vb.add_argument("--ref", type=Path, action="append", help="referência para clonagem")
    vb.add_argument("--texts", required=True, type=Path)
    vb.add_argument("--out", required=True, type=Path)

    em = sub.add_parser("emotion", help="emoção ouvida no áudio original (venv llm)")
    em.add_argument("--work", required=True, type=Path)
    em.add_argument("--out", required=True, type=Path)
    em.add_argument("--model", default="google/gemma-4-12B-it")

    op = sub.add_parser("opus", help="braço OPUS-MT por fala (venv llm, T1.3)")
    op.add_argument("--inputs", required=True, type=Path)
    op.add_argument("--out", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.comando == "dev-transcribe":
        from workers import transcribe_dev

        token = os.environ.get("HF_TOKEN")
        if not token:
            sys.exit("dev-transcribe precisa de HF_TOKEN (termos do pyannote aceitos)")
        transcribe_dev.run(sorted(args.audio_dir.glob("*.wav")), args.out, token)
    elif args.comando == "script":
        from workers import script_llm

        script_llm.run(args.inputs, args.out, args.model, kv_cache_dtype=args.kv_cache_dtype,
                       gpu_memory_utilization=args.gpu_memory_utilization,
                       max_model_len=args.max_model_len)
    elif args.comando == "separate-dev":
        from workers import separate_dev

        separate_dev.run(args.audio_dir, args.out, args.model)
    elif args.comando == "kitten-lora":
        from workers import kitten_lora_dev

        voices = dict(v.split("=", 1) for v in args.voice)
        kitten_lora_dev.train({k: Path(v) for k, v in voices.items()}, args.out,
                              epochs=args.epochs, lr=args.lr, rank=args.rank)
    elif args.comando == "yodas-prep":
        from workers import yodas_dev

        yodas_dev.prep(args.raw, args.out, args.profile)
    elif args.comando == "yodas-emotion":
        from workers import yodas_dev

        yodas_dev.emotion(args.manifest, args.out, args.model)
    elif args.comando == "kitten-lora-style":
        from workers import kitten_lora_dev

        kitten_lora_dev.train_style(args.manifest, args.out, name=args.name, epochs=args.epochs,
                                    lr=args.lr, rank=args.rank, neutral_ratio=args.neutral_ratio,
                                    max_examples=args.max_examples, eval_every=args.eval_every,
                                    max_per_emotion=args.max_per_emotion)
    elif args.comando == "kitten-eval":
        from workers import kitten_eval_dev

        kitten_eval_dev.run(args.work, args.script, args.short,
                            dict(v.split("=", 1) for v in args.voice), args.out,
                            emotions=args.emotions, lora_dirs=args.lora)
    elif args.comando == "yodas2-prep":
        from workers import yodas2_dev

        yodas2_dev.prep(args.raw, args.out, args.profile, shards=args.shard,
                        max_videos=args.max_videos)
    elif args.comando == "e1":
        from workers import e1_dev

        if args.etapa == "select":
            e1_dev.select(args.manifest, args.out, args.n)
        elif args.etapa == "synth":
            e1_dev.synth(args.pairs, args.founder_ref, args.out)
        elif args.etapa == "synth-d":
            e1_dev.synth_d(args.pairs, args.out, args.locutor)
        else:
            e1_dev.run_e(args.out / "clipes.json", args.out, skip=[6])
    elif args.comando == "diar-sweep":
        from workers import diar_sweep_dev

        diar_sweep_dev.run(args.audio_dir, args.out, args.set, os.environ["HF_TOKEN"])
    elif args.comando == "a3":
        from workers import a3_dev
        from workers.e1_dev import LINES

        a3_dev.run(args.out, LINES, args.voice)
    elif args.comando == "mos":
        from workers import mos_dev

        mos_dev.run(sorted(args.dir.rglob("*.wav")), args.out)
    elif args.comando == "judge":
        from workers import judge_dev

        if args.etapa == "synth-kitten":
            judge_dev.synth_kitten(args.manifest, args.out)
        elif args.etapa == "synth-chatterbox":
            judge_dev.synth_chatterbox(args.manifest, args.out)
        elif args.etapa == "train":
            judge_dev.train(args.manifest, args.synth, args.out)
        else:
            judge_dev.score(args.model, sorted(args.dir.rglob("*.wav")), args.out)
    elif args.comando == "a3b":
        from workers import a3b_dev

        a3b_dev.run(args.motor, args.out)
    elif args.comando == "line-speakers":
        from workers import line_speakers_dev

        line_speakers_dev.run(args.work, args.out,
                              json.loads(args.counts.read_text(encoding="utf-8")))
    elif args.comando == "alvos":
        from workers import atuacao_dev

        atuacao_dev.make_targets(args.out)
    elif args.comando == "e2":
        from workers import e2_dev
        from workers.e1_dev import LINES

        e2_dev.run([text for _, text in LINES[:4]], args.out)
    elif args.comando == "enhance":
        from workers import enhance_dev

        enhance_dev.run(args.modelo, args.wav, args.out)
    elif args.comando == "slice-dub":
        from workers import slice_dub

        slice_dub.run(args.work, args.script, args.out, engine=args.engine,
                      female_ref=args.female_ref, only=args.only,
                      male_ref=args.male_ref, tags=args.tags, suffix=args.suffix,
                      emotions_dir=args.emotions, cfg_weight=args.cfg_weight,
                      lora_dir=args.lora,
                      gender_override=dict(g.split("=", 1) for g in args.genero))
    elif args.comando == "voice-refs":
        from workers import voice_refs_dev

        {"voxcpm": voice_refs_dev.run_voxcpm,
         "chatterbox": voice_refs_dev.run_chatterbox}[args.model](args.out)
    elif args.comando == "voice-bench":
        from workers import voice_bench_dev

        voice_bench_dev.run(args.engine, args.texts, args.out, args.ref)
    elif args.comando == "emotion":
        from workers import emotion_dev

        emotion_dev.run(args.work, args.out, args.model)
    elif args.comando == "opus":
        from workers import opus_mt

        opus_mt.run(args.inputs, args.out)
    else:
        if args.venv == "asr" and not args.audio:
            sys.exit("smoke asr precisa de --audio")
        SMOKES[args.venv](args)


if __name__ == "__main__":
    main()
