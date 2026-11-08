"""Escuta cega do E1 da T1.2d (protocolo em `docs/t12d_e1_protocolo.md`).

    python -m scripts.e1_listen <pasta com e1a/, e1b/ e clipes.json> [--port 8768]
    python -m scripts.e1_listen <pasta> --resultado

Cada par é a mesma fala na mesma voz, com referência calma e emotiva, em ordem sorteada; a
página só mostra "1" e "2". Pergunta: qual soa mais expressiva (ou empate). No E1-b, também se
cada clipe ainda é a voz do Felipe. Rótulos em `evals/human_labels/e1/<pasta>.jsonl`; reabrir
retoma de onde parou. `--resultado` aplica a regra de decisão do protocolo.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from scripts.listen import byte_range
from scripts.sign_test import decide

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "evals" / "human_labels" / "e1"
PAGE = Path(__file__).with_name("e1_listen_page.html")
CHOICES = ("1", "2", "empate")


def build_pairs(clips: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Um par por (experimento, locutor, fala), lados e ordem sorteados."""
    rng = random.Random(seed)
    groups: dict[tuple[str, int, str], dict[str, str]] = {}
    for c in clips:
        groups.setdefault((c["exp"], c["locutor"], c["fala"]), {})[c["ref"]] = c["wav"]
    pairs = []
    for (exp, k, fala), refs in sorted(groups.items()):
        if len(refs) != 2:
            continue
        sides = sorted(refs)  # calmo/emotivo (E1-a, E1-b) ou inteira/separada (E1-d)
        rng.shuffle(sides)
        pairs.append({"exp": exp, "locutor": k, "fala": fala,
                      "lados": {"1": sides[0], "2": sides[1]},
                      "wav": {"1": refs[sides[0]], "2": refs[sides[1]]}})
    rng.shuffle(pairs)
    for i, p in enumerate(pairs):
        p["i"] = i
    return pairs


def _count(pairs: dict[int, dict[str, Any]], labels: list[dict[str, Any]], exp: str,
           question: str, side: str) -> dict[str, Any]:
    wins = losses = ties = 0
    for lab in labels:
        p = pairs[lab["i"]]
        if p["exp"] != exp or not lab.get(question):
            continue
        if lab[question] == "empate":
            ties += 1
        elif p["lados"][lab[question]] == side:
            wins += 1
        else:
            losses += 1
    verdict = decide(wins, losses, ties)
    return {f"{side}_vence": wins, "outro_vence": losses, "empates": ties,
            "veredito": verdict.status, "p": round(verdict.p, 4) if verdict.p is not None else None}


def summarize_d(pairs: list[dict[str, Any]], labels: list[dict[str, Any]]) -> dict[str, Any]:
    """E1-d: a separada ganha em qualidade? A inteira ganha em expressividade?"""
    by_i = {p["i"]: p for p in pairs}
    return {"qualidade": _count(by_i, labels, "e1d", "qualidade", "separada"),
            "expressiva": _count(by_i, labels, "e1d", "expressiva", "inteira")}


def summarize(pairs: list[dict[str, Any]], labels: list[dict[str, Any]]) -> dict[str, Any]:
    """Vitórias do clipe de referência emotiva e "ainda é a voz do Felipe" por experimento."""
    by_i = {p["i"]: p for p in pairs}
    out: dict[str, Any] = {}
    if any(p["exp"] == "e1d" for p in pairs):
        out["e1d"] = summarize_d(pairs, labels)
    if any(p["exp"] == "e1ae" for p in pairs):  # direto × convertido (E1-e)
        by_i = {p["i"]: p for p in pairs}
        out["e1ae"] = {"qualidade": _count(by_i, labels, "e1ae", "qualidade", "convertido"),
                       "expressiva": _count(by_i, labels, "e1ae", "expressiva", "direto")}
    for exp in ("e1a", "e1b"):
        wins = losses = ties = 0
        voice_yes = voice_n = 0
        for lab in labels:
            p = by_i[lab["i"]]
            if p["exp"] != exp:
                continue
            if lab["expressiva"] == "empate":
                ties += 1
            elif p["lados"][lab["expressiva"]] == "emotivo":
                wins += 1
            else:
                losses += 1
            for side, ans in (lab.get("voz_felipe") or {}).items():
                if p["lados"][side] == "emotivo":
                    voice_n += 1
                    voice_yes += ans == "sim"
        verdict = decide(wins, losses, ties)
        out[exp] = {"emotivo_vence": wins, "calmo_vence": losses, "empates": ties,
                    "veredito": verdict.status,
                    "p": round(verdict.p, 4) if verdict.p is not None else None,
                    "voz_felipe_nos_emotivos": (round(voice_yes / voice_n, 2)
                                                if voice_n else None)}
    return out


class Session:
    def __init__(self, folder: Path, seed: int = 0, exps: list[str] | None = None,
                 exclude: list[int] | None = None, name: str | None = None,
                 clips_file: str = "clipes.json") -> None:
        self.folder = folder
        clips = json.loads((folder / clips_file).read_text(encoding="utf-8"))["clipes"]
        clips = [c for c in clips if (not exps or c["exp"] in exps)
                 and c["locutor"] not in (exclude or [])]
        for c in clips:  # o Pod grava caminhos dele; aqui valem os da pasta local
            if not Path(c["wav"]).exists():
                c["wav"] = str(folder / c["exp"] / Path(c["wav"]).name)
        self.pairs = build_pairs(clips, seed)
        LABELS.mkdir(parents=True, exist_ok=True)
        name = name or folder.name
        self.labels_path = LABELS / f"{name}.jsonl"
        (LABELS / f"{name}.mapping.json").write_text(json.dumps(
            [{k: v for k, v in p.items() if k != "wav"} for p in self.pairs],
            ensure_ascii=False, indent=1), encoding="utf-8")

    def labels(self) -> list[dict[str, Any]]:
        if not self.labels_path.exists():
            return []
        return [json.loads(x) for x in self.labels_path.read_text(encoding="utf-8").splitlines()]

    def save(self, payload: dict[str, Any]) -> None:
        if payload.get("expressiva") not in CHOICES:
            raise ValueError("expressiva precisa ser 1, 2 ou empate")
        if payload.get("qualidade") not in (None, *CHOICES):
            raise ValueError("qualidade precisa ser 1, 2 ou empate")
        rec = {"i": int(payload["i"]), "expressiva": payload["expressiva"],
               "qualidade": payload.get("qualidade"),
               "voz_felipe": payload.get("voz_felipe"), "rotulador": "humano",
               "em": datetime.now().isoformat(timespec="seconds")}
        with self.labels_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def make_handler(session: Session) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 (nome exigido pelo http.server)
            if self.path == "/":
                done = {lab["i"] for lab in session.labels()}
                data = [{"i": p["i"], "exp": p["exp"]} for p in session.pairs]
                html = PAGE.read_text(encoding="utf-8").replace(
                    "__DATA__", json.dumps({"pares": data, "feitos": sorted(done)}))
                return self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            m = re.fullmatch(r"/audio/(\d+)/([12])", self.path)
            if not m:
                return self._send(404, b"nao encontrado", "text/plain")
            path = Path(session.pairs[int(m.group(1))]["wav"][m.group(2)])
            size = path.stat().st_size
            rng = byte_range(self.headers.get("Range"), size)
            start, end = rng or (0, size - 1)
            with path.open("rb") as f:
                f.seek(start)
                body = f.read(end - start + 1)
            self.send_response(206 if rng else 200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(body)))
            if rng:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                session.save(body)
            except (ValueError, KeyError) as e:
                return self._send(400, str(e).encode("utf-8"), "text/plain; charset=utf-8")
            self._send(200, b"{}", "application/json")

        def log_message(self, *args: Any) -> None:
            pass

    return Handler


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Escuta cega do E1 (T1.2d)")
    parser.add_argument("pasta", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--resultado", action="store_true")
    parser.add_argument("--exp", action="append", help="só estes experimentos (e1a, e1b)")
    parser.add_argument("--sem-locutor", action="append", type=int, default=[])
    parser.add_argument("--sessao", help="nome da sessão (padrão: nome da pasta)")
    parser.add_argument("--clipes", default="clipes.json")
    args = parser.parse_args(argv)
    session = Session(args.pasta, exps=args.exp, exclude=args.sem_locutor, name=args.sessao,
                      clips_file=args.clipes)
    if args.resultado:
        print(json.dumps(summarize(session.pairs, session.labels()), ensure_ascii=False,
                         indent=1))
        return
    server = ThreadingHTTPServer((args.host, args.port), make_handler(session))
    print(f"E1 em http://{args.host}:{args.port} (Ctrl+C encerra)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
