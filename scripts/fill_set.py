"""Página local para preencher os campos do conjunto Shorts-40 (T0.3).

    python -m scripts.fill_set [--host 0.0.0.0] [--port 8766]

Mostra cada Short com o vídeo e botões para `locutores`, `velocidade`, `musica` e
`sotaque`. Cada resposta grava na hora em `evals/sets/shorts40.json`. O painel do topo
mostra o aceite da T0.3 nos Shorts de dev (≥ 8 com 2+ locutores, ≥ 6 rápidos).
"""

from __future__ import annotations

import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from scripts.listen import byte_range

ROOT = Path(__file__).resolve().parents[1]
SET_PATH = ROOT / "evals" / "sets" / "shorts40.json"
PAGE = Path(__file__).with_name("fill_set_page.html")
SPEEDS = {"lenta", "media", "rapida"}
MUSIC = {"nenhuma", "baixa", "alta"}


def apply_fields(data: dict[str, Any], short_id: str, fields: dict[str, Any]) -> dict[str, Any]:
    """Valida e aplica os campos de um Short; devolve o Short atualizado."""
    short = next((s for s in data["shorts"] if s["id"] == short_id), None)
    if short is None:
        raise ValueError(f"Short desconhecido: {short_id}")
    for key, value in fields.items():
        if value is None:
            short[key] = None
        elif key == "locutores":
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError("locutores precisa ser inteiro ≥ 1")
            short[key] = value
        elif key == "velocidade" and value in SPEEDS or key == "musica" and value in MUSIC:
            short[key] = value
        elif key == "sotaque" and isinstance(value, str) and value.strip():
            short[key] = value.strip()
        else:
            raise ValueError(f"valor inválido para {key}: {value!r}")
    return short


def acceptance(data: dict[str, Any]) -> dict[str, int]:
    dev = [s for s in data["shorts"] if s["split"] == "dev"]
    keys = ("locutores", "velocidade", "musica", "sotaque")
    return {
        "dev": len(dev),
        "dev_completos": sum(all(s.get(k) is not None for k in keys) for s in dev),
        "dev_multilocutor": sum((s.get("locutores") or 0) >= 2 for s in dev),
        "dev_rapidos": sum(s.get("velocidade") == "rapida" for s in dev),
        "completos": sum(all(s.get(k) is not None for k in keys) for s in data["shorts"]),
        "total": len(data["shorts"]),
    }


def load(path: Path = SET_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save(data: dict[str, Any], path: Path = SET_PATH) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def make_handler(path: Path) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: Any) -> None:
            self._send(200, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802 (nome exigido pelo http.server)
            data = load(path)
            if self.path == "/":
                page = {"shorts": data["shorts"], "aceite": acceptance(data)}
                html = PAGE.read_text(encoding="utf-8").replace(
                    "__DATA__", json.dumps(page, ensure_ascii=False))
                return self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            m = re.fullmatch(r"/video/([\w-]+)", self.path)
            short = next((s for s in data["shorts"] if m and s["id"] == m.group(1)), None)
            video = ROOT / short["arquivo"] if short else None
            if not video or not video.exists():
                return self._send(404, b"nao encontrado", "text/plain")
            size = video.stat().st_size
            rng = byte_range(self.headers.get("Range"), size)
            start, end = rng or (0, size - 1)
            with video.open("rb") as f:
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
            m = re.fullmatch(r"/short/([\w-]+)", self.path)
            if not m:
                return self._send(404, b"nao encontrado", "text/plain")
            fields = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            data = load(path)
            try:
                short = apply_fields(data, m.group(1), fields)
            except ValueError as e:
                return self._send(400, str(e).encode("utf-8"), "text/plain; charset=utf-8")
            save(data, path)
            self._json({"short": short, "aceite": acceptance(data)})

        def log_message(self, *args: Any) -> None:
            pass

    return Handler


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Preencher o Shorts-40 (T0.3)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args(argv)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(SET_PATH))
    print(f"Shorts-40 em http://{args.host}:{args.port} (Ctrl+C encerra)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
