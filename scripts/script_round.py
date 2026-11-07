"""Rodada de roteiro da Fase 1 (T1.2/T1.3), orquestrada desta máquina via Pod.

    python -m scripts.script_round prepare            # wav 16 kHz dos Shorts de dev (local)
    python -m scripts.script_round transcribe         # WhisperX + pyannote no Pod (venv asr)
    python -m scripts.script_round lines              # palavras → falas (local, lines.py)
    python -m scripts.script_round script --model M   # roteiro por LLM no Pod (venv llm)
    python -m scripts.script_round opus               # braço OPUS-MT no Pod (venv llm)

Tudo fica em `.cache/t12/`. Precisa de POD_* e HF_TOKEN no `.env`. Diga o custo antes de rodar.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any

from packages.pipeline.lines import Word, build_lines
from packages.pipeline.script import extract_proper_nouns
from scripts.pod_runner import PodConfig, download_from_pod, run_on_pod, upload_to_pod

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".cache" / "t12"
SET_PATH = ROOT / "evals" / "sets" / "shorts40.json"
REMOTE = ".cache/t12"
# Fala já em curso nos primeiros ~100 ms: o começo foi cortado de propósito (TASKS.md, T1.2).
PARTIAL_FIRST_WORD_S = 0.1


def load_env(path: Path = ROOT / ".env") -> None:
    """Carrega o `.env` no ambiente sem sobrescrever o que já está definido."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            if value.strip():
                os.environ.setdefault(key.strip(), value.strip())


def dev_shorts(split: str = "dev") -> list[dict[str, Any]]:
    data = json.loads(SET_PATH.read_text(encoding="utf-8"))
    return [s for s in data["shorts"] if s["split"] == split]


def safe_id(short_id: str) -> str:
    return re.sub(r"[^\w-]", "_", short_id)


def lines_record(words_record: dict[str, Any]) -> dict[str, Any]:
    """Palavras com locutor → falas, nomes próprios e marca de corte inicial."""
    words = [Word(**w) for w in words_record["words"]]
    lines = build_lines(words, audio_end=words_record.get("audio_seconds"))
    return {
        "short": words_record["short"],
        "lines": [ln.model_dump(exclude={"words"}) for ln in lines],
        "proper_nouns": extract_proper_nouns(lines),
        "partial_first_word": bool(words) and min(w.start for w in words) < PARTIAL_FIRST_WORD_S,
    }


def _pod() -> PodConfig:
    load_env()
    return PodConfig.from_env()


def _upload_code(config: PodConfig) -> None:
    for path in ("packages", "workers", "evals/languages"):
        run_on_pod(config, f"mkdir -p {shlex.quote(str(Path(path).parent.as_posix()))}")
        upload_to_pod(config, path, path)
    run_on_pod(config, "find packages workers -name __pycache__ -prune -exec rm -rf {} +")


def _run_in_venv(config: PodConfig, venv: str, args: str, env: dict[str, str]) -> None:
    py = {"asr": config.python_asr, "llm": config.python_llm, "tts": config.python_tts}[venv]
    bin_dir = str(Path(py).parent.as_posix())
    extra = {"HF_HOME": config.hf_home, **env}
    if venv == "asr":
        extra["LD_LIBRARY_PATH"] = config.ld_library_path_asr
    run_on_pod(config, f"PATH={bin_dir}:$PATH {py} -m workers {args}", env=extra)


def cmd_prepare(_: argparse.Namespace) -> None:
    out = WORK / "audio"
    out.mkdir(parents=True, exist_ok=True)
    for s in dev_shorts():
        wav = out / f"{safe_id(s['id'])}.wav"
        if not wav.exists():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(ROOT / s["arquivo"]),
                            "-ac", "1", "-ar", "16000", str(wav)], check=True)
    print(f"{len(list(out.glob('*.wav')))} wavs em {out}")


def cmd_transcribe(_: argparse.Namespace) -> None:
    config = _pod()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN ausente no .env (aceite os termos do pyannote no HF)")
    _upload_code(config)
    run_on_pod(config, f"mkdir -p {REMOTE}")
    upload_to_pod(config, str(WORK / "audio"), f"{REMOTE}/audio")
    _run_in_venv(config, "asr", f"dev-transcribe --audio-dir {REMOTE}/audio --out {REMOTE}/words",
                 {"HF_TOKEN": token})
    download_from_pod(config, f"{REMOTE}/words", str(WORK / "words"))


def cmd_lines(_: argparse.Namespace) -> None:
    out = WORK / "lines"
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted((WORK / "words").glob("*.words.json")):
        record = lines_record(json.loads(path.read_text(encoding="utf-8")))
        (out / f"{record['short']}.lines.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{record['short']}: {len(record['lines'])} falas, "
              f"{len({ln['speaker'] for ln in record['lines']})} locutores, "
              f"corte inicial={record['partial_first_word']}")


def _model_tag(model: str) -> str:
    return re.sub(r"[^\w.-]", "_", model.split("/")[-1])


def cmd_script(args: argparse.Namespace) -> None:
    config = _pod()
    _upload_code(config)
    run_on_pod(config, f"mkdir -p {REMOTE}")
    upload_to_pod(config, str(WORK / "lines"), f"{REMOTE}/lines")
    tag = _model_tag(args.model)
    _run_in_venv(config, "llm", f"script --inputs {REMOTE}/lines --out {REMOTE}/script/{tag} "
                 f"--model {shlex.quote(args.model)} --kv-cache-dtype {args.kv_cache_dtype} "
                 f"--gpu-memory-utilization {args.gpu_memory_utilization} "
                 f"--max-model-len {args.max_model_len}", {})
    (WORK / "script").mkdir(parents=True, exist_ok=True)
    download_from_pod(config, f"{REMOTE}/script/{tag}", str(WORK / "script" / tag))


def cmd_opus(_: argparse.Namespace) -> None:
    config = _pod()
    _upload_code(config)
    run_on_pod(config, f"mkdir -p {REMOTE}")
    upload_to_pod(config, str(WORK / "lines"), f"{REMOTE}/lines")
    _run_in_venv(config, "llm", f"opus --inputs {REMOTE}/lines --out {REMOTE}/opus", {})
    download_from_pod(config, f"{REMOTE}/opus", str(WORK / "opus"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Rodada de roteiro da Fase 1 (T1.2/T1.3)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "transcribe", "lines", "opus"):
        sub.add_parser(name)
    sc = sub.add_parser("script")
    sc.add_argument("--model", required=True)
    sc.add_argument("--kv-cache-dtype", default="auto", help="fp8 dobra o contexto que cabe")
    sc.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    sc.add_argument("--max-model-len", type=int, default=16384)
    args = parser.parse_args(argv)
    {"prepare": cmd_prepare, "transcribe": cmd_transcribe, "lines": cmd_lines,
     "script": cmd_script, "opus": cmd_opus}[args.cmd](args)


if __name__ == "__main__":
    main()
