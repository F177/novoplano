"""Fatia ponta a ponta (T1.2b), orquestrada desta máquina via Pod.

    python -m scripts.slice prepare --script <tag>   # áudio 44,1 kHz, vídeo, falas e roteiro
    python -m scripts.slice run                       # separação (asr) + dublagem (tts) no Pod

`<tag>` é um diretório de `.cache/t12/script/`. Saída em `.cache/slice/out/`: `<short>.dub.mp4`,
`<short>.report.json` e as referências das vozes. Diga o custo antes de rodar.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess

from scripts.pod_runner import download_from_pod, run_on_pod, upload_to_pod
from scripts.script_round import ROOT, SET_PATH, _pod, _run_in_venv, _upload_code, safe_id

WORK = ROOT / ".cache" / "slice"
REMOTE = ".cache/slice"
# Os 2 rápidos do dev, o streamer, o bodycam com música alta e um rotulado na linha de base.
SLICE_SHORTS = ["cw9QIm9AyVY", "eeMf_dtaqDo", "mS13Z_za4t0", "4IjtPGvBWPA", "qSZWnmCwlyo"]


def cmd_prepare(args: argparse.Namespace) -> None:
    shorts = {s["id"]: s for s in json.loads(SET_PATH.read_text(encoding="utf-8"))["shorts"]}
    for sub in ("audio", "video", "lines", f"script/{args.script}"):
        (WORK / sub).mkdir(parents=True, exist_ok=True)
    names = []
    for sid in SLICE_SHORTS:
        name = safe_id(sid)
        names.append(name)
        src = ROOT / shorts[sid]["arquivo"]
        shutil.copyfile(src, WORK / "video" / f"{name}.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-ac", "2", "-ar", "44100",
                        str(WORK / "audio" / f"{name}.wav")], check=True)
        for kind, sub in (("lines", "lines"), ("script", f"script/{args.script}")):
            shutil.copyfile(ROOT / ".cache" / "t12" / sub / f"{name}.{kind}.json",
                            WORK / sub / f"{name}.{kind}.json")
    (WORK / "shorts.json").write_text(json.dumps(names), encoding="utf-8")
    (WORK / "script_tag.txt").write_text(args.script, encoding="utf-8")
    print(f"{len(names)} Shorts prontos em {WORK}")


def cmd_run(_: argparse.Namespace) -> None:
    config = _pod()
    tag = (WORK / "script_tag.txt").read_text(encoding="utf-8").strip()
    _upload_code(config)
    run_on_pod(config, "mkdir -p .cache")
    upload_to_pod(config, str(WORK), REMOTE)
    _run_in_venv(config, "asr", f"separate-dev --audio-dir {REMOTE}/audio --out {REMOTE}/stems",
                 {})
    _run_in_venv(config, "tts", f"slice-dub --work {REMOTE} --script {tag} --out {REMOTE}/out",
                 {})
    download_from_pod(config, f"{REMOTE}/out", str(WORK / "out"))
    print(f"MP4s em {WORK / 'out'}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fatia ponta a ponta (T1.2b)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare").add_argument("--script", required=True)
    sub.add_parser("run")
    args = parser.parse_args(argv)
    {"prepare": cmd_prepare, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
