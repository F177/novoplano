"""Escuta cega do benchmark de timbre (2026-11-06).

    python -m scripts.voice_bench serve      # página em http://127.0.0.1:8767
    python -m scripts.voice_bench results    # média por voz, depois de ouvir

Por fala, as versões de todos os modelos aparecem em ordem sorteada, sem nome. Nota de 1 a 5 para
o timbre (soa como uma pessoa brasileira real?). As notas vão para
`evals/human_labels/voicebench/<sessao>.jsonl`; o mapa clipe → voz fica só no servidor.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / ".cache" / "voicebench"
LABELS = ROOT / "evals" / "human_labels" / "voicebench"
PAGE = Path(__file__).with_name("voice_bench_page.html")
_CLIP = re.compile(r"^(?P<engine>[a-z]+)__(?P<voice>[\w-]+)__(?P<idx>\d+)\.wav$")


def build_items(names: list[str], seed: int) -> list[dict[str, Any]]:
    """Agrupa os clipes por fala e sorteia a ordem dentro de cada fala."""
    rng = random.Random(seed)
    by_text: dict[int, list[str]] = defaultdict(list)
    for name in names:
        m = _CLIP.match(name)
        if m:
            by_text[int(m["idx"])].append(name)
    items = []
    for idx in sorted(by_text):
        clips = sorted(by_text[idx])
        rng.shuffle(clips)
        items.append({"fala": idx, "clipes": clips})
    return items


def voice_of(name: str) -> str:
    m = _CLIP.match(name)
    if not m:
        raise ValueError(f"nome de clipe inválido: {name}")
    return f"{m['engine']}/{m['voice']}"


def summarize(records: list[dict[str, Any]]) -> list[tuple[str, float, int]]:
    """Média de nota por voz, da maior para a menor (última nota de cada clipe vale)."""
    last = {r["clipe"]: r["nota"] for r in records}
    scores: dict[str, list[int]] = defaultdict(list)
    for clip, note in last.items():
        scores[voice_of(clip)].append(note)
    rows = [(v, sum(n) / len(n), len(n)) for v, n in scores.items()]
    return sorted(rows, key=lambda r: -r[1])


def _handler(items: list[dict[str, Any]], texts: list[str], labels: Path,
             tokens: dict[str, str], audio_dir: Path) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 (nome exigido pelo http.server)
            if self.path == "/":
                done = set()
                if labels.exists():
                    done = {json.loads(x)["clipe"] for x in labels.read_text(
                        encoding="utf-8").splitlines() if x.strip()}
                rev = {v: k for k, v in tokens.items()}
                data = [{"fala": it["fala"], "texto": texts[it["fala"]],
                         "clipes": [{"id": rev[c], "feito": c in done} for c in it["clipes"]]}
                        for it in items]
                html = PAGE.read_text(encoding="utf-8").replace(
                    "__DATA__", json.dumps(data, ensure_ascii=False))
                return self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            m = re.fullmatch(r"/audio/(\w+)", self.path)
            if m and m[1] in tokens:
                return self._send(200, (audio_dir / tokens[m[1]]).read_bytes(), "audio/wav")
            self._send(404, b"nao encontrado", "text/plain")

        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            note, clip = body.get("nota"), tokens.get(body.get("id", ""))
            if clip is None or note not in (1, 2, 3, 4, 5):
                return self._send(400, b"nota invalida", "text/plain")
            labels.parent.mkdir(parents=True, exist_ok=True)
            with labels.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"clipe": clip, "nota": note, "rotulador": "humano",
                                    "em": datetime.now().isoformat(timespec="seconds")},
                                   ensure_ascii=False) + "\n")
            self._send(200, b"ok", "text/plain")

        def log_message(self, *args: Any) -> None:
            pass

    return Handler


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Escuta cega do benchmark de timbre")
    parser.add_argument("cmd", choices=["serve", "results"])
    parser.add_argument("--sessao", default="timbre-2026-11-06")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--audio", default="audio", help="subpasta de .cache/voicebench")
    args = parser.parse_args(argv)
    labels = LABELS / f"{args.sessao}.jsonl"
    if args.cmd == "results":
        records = [json.loads(x) for x in labels.read_text(encoding="utf-8").splitlines() if x]
        for voice, mean, n in summarize(records):
            print(f"{mean:4.2f}  ({n:2d} notas)  {voice}")
        return
    audio_dir = BENCH / args.audio
    names = sorted(p.name for p in audio_dir.glob("*.wav"))
    rng = random.Random(f"{args.sessao}-tokens")
    tokens = {f"c{rng.randrange(16**8):08x}": n for n in names}
    items = build_items(names, seed=hash(args.sessao) & 0xFFFF)
    texts = json.loads((BENCH / "texts.json").read_text(encoding="utf-8"))
    server = ThreadingHTTPServer(("127.0.0.1", args.port),
                                 _handler(items, texts, labels, tokens, audio_dir))
    print(f"{len(names)} clipes em http://127.0.0.1:{args.port} (Ctrl+C encerra)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
