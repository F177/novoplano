"""Escuta cega em pares de Shorts inteiros (ferramenta de dev, T0.4).

    python -m scripts.listen pares <sessao> --a <dir> --b <dir> [--original <dir>]
        [--host 0.0.0.0] [--port 8765] [--seed N]

Cada diretório de versão tem `<short>.mp4` e, opcional, `<short>.lines.json` (lista de
`{"id", "start", "end", "text"}`) para escolher a fala do pior lado. O nome do diretório
é o nome da versão. A página só vê "1" e "2"; qual é qual fica em
`<sessao>.mapping.json`, ao lado dos rótulos, que vão para `<sessao>.jsonl` em
`evals/human_labels/<par>/pares/`. Por sessão, um par é repetido com os lados trocados,
sem aviso, para medir consistência. Reabrir a mesma sessão retoma de onde parou.
Com `--host 0.0.0.0` a página abre no celular pela rede local.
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

ROOT = Path(__file__).resolve().parents[1]
TAXONOMY = ROOT / "evals" / "taxonomy.json"
HUMAN_LABELS = ROOT / "evals" / "human_labels"
TIE = "empate"
# Rótulo de publicação (decisão de 2026-11-01): o portão conta "direto" e "revisao".
PUBLISH_LABELS = ("direto", "revisao", "nao")
MIN_DUPLICATE_GAP = 5
_RANGE = re.compile(r"bytes=(\d*)-(\d*)")


def build_session(
    shorts: list[str], version_a: str, version_b: str, seed: int
) -> list[dict[str, Any]]:
    """Pares em ordem sorteada, lados sorteados, e um par duplicado com os lados trocados."""
    if not shorts:
        raise ValueError("nenhum Short presente nas duas versões")
    rng = random.Random(seed)
    order = sorted(shorts)
    rng.shuffle(order)
    pairs: list[dict[str, Any]] = []
    for i, short in enumerate(order):
        left, right = (version_a, version_b) if rng.random() < 0.5 else (version_b, version_a)
        pairs.append({"par": i, "short": short, "esquerda": left, "direita": right,
                      "duplicado": False, "par_original": None})
    src = rng.randrange(max(1, len(pairs) - MIN_DUPLICATE_GAP))
    first_slot = min(src + 1 + MIN_DUPLICATE_GAP, len(pairs))
    slot = rng.randint(first_slot, len(pairs))
    orig = pairs[src]
    pairs.insert(slot, {"par": len(order), "short": orig["short"], "esquerda": orig["direita"],
                        "direita": orig["esquerda"], "duplicado": True, "par_original": src})
    return pairs


def label_record(session: str, pair: dict[str, Any], payload: dict[str, Any],
                 classes: set[str]) -> dict[str, Any]:
    """Traduz a resposta da página (lados "1"/"2") para nomes de versão."""
    side = {"1": pair["esquerda"], "2": pair["direita"]}
    pref = payload.get("preferido")
    if pref not in ("1", "2", TIE):
        raise ValueError(f"preferido inválido: {pref!r}")
    publish = payload.get("publicaria") or {}
    if set(publish) != {"1", "2"} or not all(v in PUBLISH_LABELS for v in publish.values()):
        raise ValueError(f"publicaria precisa de {'/'.join(PUBLISH_LABELS)} para os dois lados")
    worst = None
    if pref != TIE:
        reason = payload.get("classe") or None
        if reason is not None and reason not in classes:
            raise ValueError(f"classe fora da taxonomia: {reason!r}")
        worst = {"versao": side["2" if pref == "1" else "1"],
                 "fala": payload.get("fala") or None, "classe": reason}
    return {
        "sessao": session, "par": pair["par"], "short": pair["short"],
        "esquerda": pair["esquerda"], "direita": pair["direita"],
        "preferido": TIE if pref == TIE else side[pref],
        "publicaria": {side[k]: v for k, v in publish.items()},
        "pior": worst, "duplicado": pair["duplicado"], "par_original": pair["par_original"],
        "rotulador": "humano", "em": datetime.now().isoformat(timespec="seconds"),
    }


def byte_range(header: str | None, size: int) -> tuple[int, int] | None:
    """Intervalo [início, fim] de um cabeçalho Range (iOS só toca vídeo com 206)."""
    if not header:
        return None
    m = _RANGE.fullmatch(header.strip())
    if not m or not (m.group(1) or m.group(2)):
        return None
    if m.group(1):
        start, end = int(m.group(1)), int(m.group(2) or size - 1)
    else:
        start, end = max(size - int(m.group(2)), 0), size - 1
    end = min(end, size - 1)
    return (start, end) if start <= end else None


class Session:
    def __init__(self, name: str, dirs: dict[str, Path], original: Path | None,
                 out_dir: Path, seed: int) -> None:
        self.name, self.dirs, self.original = name, dirs, original
        self.labels = out_dir / f"{name}.jsonl"
        mapping = out_dir / f"{name}.mapping.json"
        out_dir.mkdir(parents=True, exist_ok=True)
        if mapping.exists():
            self.pairs = json.loads(mapping.read_text(encoding="utf-8"))["pares"]
        else:
            a, b = dirs
            stems = [{p.stem for p in dirs[v].glob("*.mp4")} for v in (a, b)]
            common = stems[0] & stems[1]
            self.pairs = build_session(sorted(common), a, b, seed)
            mapping.write_text(json.dumps({"seed": seed, "pares": self.pairs}, ensure_ascii=False,
                                          indent=2), encoding="utf-8")
        taxonomy = json.loads(TAXONOMY.read_text(encoding="utf-8"))
        self.classes = set(taxonomy["classes"])

    def done(self) -> set[int]:
        if not self.labels.exists():
            return set()
        lines = self.labels.read_text(encoding="utf-8").splitlines()
        return {json.loads(line)["par"] for line in lines if line.strip()}

    def media(self, index: int, slot: str) -> Path | None:
        pair = self.pairs[index]
        if slot == "o":
            return self.original / f"{pair['short']}.mp4" if self.original else None
        version = pair["esquerda" if slot == "1" else "direita"]
        return self.dirs[version] / f"{pair['short']}.mp4"

    def lines(self, index: int, slot: str) -> list[dict[str, Any]]:
        path = self.media(index, slot)
        side = path.with_suffix(".lines.json") if path else None
        return json.loads(side.read_text(encoding="utf-8")) if side and side.exists() else []

    def page_data(self) -> dict[str, Any]:
        done = self.done()
        return {
            "sessao": self.name, "classes": sorted(self.classes), "original": bool(self.original),
            "pares": [{"i": i, "feito": p["par"] in done, "falas": {s: self.lines(i, s)
                       for s in ("1", "2")}} for i, p in enumerate(self.pairs)],
        }

    def save(self, index: int, payload: dict[str, Any]) -> None:
        record = label_record(self.name, self.pairs[index], payload, self.classes)
        with self.labels.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


PAGE = (Path(__file__).with_name("listen_page.html"))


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
                data = json.dumps(session.page_data(), ensure_ascii=False)
                html = PAGE.read_text(encoding="utf-8").replace("__DATA__", data)
                return self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            m = re.fullmatch(r"/media/(\d+)/([12o])", self.path)
            path = session.media(int(m.group(1)), m.group(2)) if m and int(m.group(1)) < len(
                session.pairs) else None
            if not path or not path.exists():
                return self._send(404, b"nao encontrado", "text/plain")
            size = path.stat().st_size
            rng = byte_range(self.headers.get("Range"), size)
            start, end = rng or (0, size - 1)
            with path.open("rb") as f:
                f.seek(start)
                body = f.read(end - start + 1)
            self.send_response(206 if rng else 200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(body)))
            if rng:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            m = re.fullmatch(r"/rotulo/(\d+)", self.path)
            if not m or int(m.group(1)) >= len(session.pairs):
                return self._send(404, b"nao encontrado", "text/plain")
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                session.save(int(m.group(1)), payload)
            except ValueError as e:
                return self._send(400, str(e).encode("utf-8"), "text/plain; charset=utf-8")
            self._send(200, b"ok", "text/plain")

        def log_message(self, *args: Any) -> None:
            pass

    return Handler


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Escuta cega em pares (T0.4)")
    sub = parser.add_subparsers(dest="modo", required=True)
    pares = sub.add_parser("pares")
    pares.add_argument("sessao")
    pares.add_argument("--a", required=True, type=Path)
    pares.add_argument("--b", required=True, type=Path)
    pares.add_argument("--original", type=Path)
    pares.add_argument("--par", default="en-pt-BR")
    pares.add_argument("--host", default="127.0.0.1")
    pares.add_argument("--port", type=int, default=8765)
    pares.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)
    if args.a.name == args.b.name:
        parser.error("as duas versões precisam de nomes de diretório diferentes")
    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2**31)
    session = Session(args.sessao, {args.a.name: args.a, args.b.name: args.b}, args.original,
                      HUMAN_LABELS / args.par / "pares", seed)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(session))
    url = f"http://{args.host}:{args.port}"
    print(f"{len(session.pairs)} pares em {url} (Ctrl+C encerra)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
