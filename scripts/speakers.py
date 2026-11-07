"""Página local para corrigir à mão quem fala cada palavra em inglês (diarização humana).

    python -m scripts.speakers [--host 127.0.0.1] [--port 8767]   # página
    python -m scripts.speakers lines              # falas com os locutores corrigidos

A página mostra o vídeo e as palavras do ASR (`.cache/t12/words/`) coloridas pelo locutor da
diarização, e onde cada frase termina (o Whisper às vezes devolve fala rápida sem pontuação, e aí
o `lines.py` só corta na troca de locutor). Cada mudança grava em
`evals/human_labels/speakers/<short>.json`. O comando `lines` refaz as falas com os locutores e os
fins de frase corrigidos em `.cache/t12/lines_humano/`, sem tocar nas originais.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from packages.pipeline.lines import ends_sentence
from scripts.listen import byte_range
from scripts.script_round import lines_record, safe_id

ROOT = Path(__file__).resolve().parents[1]
SET_PATH = ROOT / "evals" / "sets" / "shorts40.json"
WORDS_DIR = ROOT / ".cache" / "t12" / "words"
LABELS_DIR = ROOT / "evals" / "human_labels" / "speakers"
LINES_OUT = ROOT / ".cache" / "t12" / "lines_humano"
PAGE = Path(__file__).with_name("speakers_page.html")
MAX_SPEAKERS = 5
LABEL = re.compile(rf"^L[1-{MAX_SPEAKERS}]$")


def initial_labels(words: list[dict[str, Any]]) -> list[str]:
    """Locutores da diarização renomeados L1, L2… pela ordem em que aparecem."""
    order: dict[str, str] = {}
    for w in words:
        order.setdefault(w["speaker"], f"L{min(len(order) + 1, MAX_SPEAKERS)}")
    return [order[w["speaker"]] for w in words]


def validate_labels(labels: Any, n_words: int) -> list[str]:
    if not isinstance(labels, list) or len(labels) != n_words:
        raise ValueError(f"esperava {n_words} rótulos")
    if not all(isinstance(x, str) and LABEL.fullmatch(x) for x in labels):
        raise ValueError(f"rótulo inválido; use L1 a L{MAX_SPEAKERS}")
    return labels


def initial_ends(words: list[dict[str, Any]]) -> list[bool]:
    """Fim de frase pela pontuação do ASR (o mesmo critério do `lines.py`)."""
    return [ends_sentence(w["text"]) for w in words]


def validate_ends(ends: Any, n_words: int) -> list[bool]:
    if not isinstance(ends, list) or len(ends) != n_words or not all(
            isinstance(x, bool) for x in ends):
        raise ValueError(f"esperava {n_words} marcas de fim de frase")
    return ends


def label_record(short: str, words: list[dict[str, Any]], labels: list[str],
                 done: bool, ends: list[bool] | None = None) -> dict[str, Any]:
    start = initial_labels(words)
    start_ends = initial_ends(words)
    ends = ends if ends is not None else start_ends
    return {
        "short": short, "rotulador": "humano", "em": datetime.now().isoformat(timespec="seconds"),
        "concluido": done, "locutores": len(set(labels)),
        "locutores_diarizacao": len(set(start)),
        "palavras_corrigidas": sum(a != b for a, b in zip(labels, start, strict=True)),
        "fins_corrigidos": sum(a != b for a, b in zip(ends, start_ends, strict=True)),
        "palavras": [{"text": w["text"], "start": w["start"], "end": w["end"],
                      "diarizacao": w["speaker"], "locutor": lab, "fim_de_frase": end}
                     for w, lab, end in zip(words, labels, ends, strict=True)],
    }


_TRAILING_END = re.compile(r"[.!?…]+(?=[\"'”’)\]]*$)")


def _with_end(text: str, end: bool) -> str:
    """Põe ou tira o fim de frase de uma palavra, mantendo o resto da pontuação."""
    if end == ends_sentence(text):
        return text
    if end:
        return text.rstrip(",;:") + "."
    return _TRAILING_END.sub("", text) or text


def corrected_words(words_record: dict[str, Any], labels: dict[str, Any]) -> dict[str, Any]:
    """Registro de palavras com o locutor e os fins de frase humanos."""
    if len(labels["palavras"]) != len(words_record["words"]):
        raise ValueError(f"{words_record['short']}: rótulos não batem com as palavras do ASR")
    words = [{**w, "speaker": f"SPEAKER_{int(lab['locutor'][1:]) - 1:02d}",
              "text": _with_end(w["text"], lab.get("fim_de_frase", ends_sentence(w["text"])))}
             for w, lab in zip(words_record["words"], labels["palavras"], strict=True)]
    return {**words_record, "words": words,
            "meta": {**words_record.get("meta", {}), "diarization": "humano"}}


def _video_paths() -> dict[str, Path]:
    data = json.loads(SET_PATH.read_text(encoding="utf-8"))
    return {safe_id(s["id"]): ROOT / s["arquivo"] for s in data["shorts"]}


def _shorts() -> list[dict[str, Any]]:
    out = []
    for path in sorted(WORDS_DIR.glob("*.words.json")):
        short = path.name.removesuffix(".words.json")
        saved = LABELS_DIR / f"{short}.json"
        rec = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else None
        out.append({"short": short, "concluido": bool(rec and rec["concluido"]),
                    "iniciado": rec is not None})
    return out


def make_handler() -> type[BaseHTTPRequestHandler]:
    videos = _video_paths()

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
            if self.path == "/":
                html = PAGE.read_text(encoding="utf-8").replace(
                    "__DATA__", json.dumps({"shorts": _shorts(), "max": MAX_SPEAKERS}))
                return self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            m = re.fullmatch(r"/short/([\w-]+)", self.path)
            if m and (WORDS_DIR / f"{m.group(1)}.words.json").exists():
                words = json.loads((WORDS_DIR / f"{m.group(1)}.words.json").read_text(
                    encoding="utf-8"))["words"]
                saved = LABELS_DIR / f"{m.group(1)}.json"
                rec = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else None
                labels = ([p["locutor"] for p in rec["palavras"]] if rec
                          else initial_labels(words))
                ends = ([p.get("fim_de_frase", e) for p, e in zip(
                    rec["palavras"], initial_ends(words), strict=True)] if rec
                        else initial_ends(words))
                return self._json({"words": words, "labels": labels,
                                   "inicial": initial_labels(words), "fins": ends,
                                   "fins_inicial": initial_ends(words),
                                   "concluido": bool(rec and rec["concluido"])})
            m = re.fullmatch(r"/video/([\w-]+)", self.path)
            video = videos.get(m.group(1)) if m else None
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
            words_path = WORDS_DIR / f"{m.group(1)}.words.json" if m else None
            if not m or not words_path or not words_path.exists():
                return self._send(404, b"nao encontrado", "text/plain")
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            words = json.loads(words_path.read_text(encoding="utf-8"))["words"]
            try:
                labels = validate_labels(body.get("labels"), len(words))
                ends = validate_ends(body.get("fins", initial_ends(words)), len(words))
            except ValueError as e:
                return self._send(400, str(e).encode("utf-8"), "text/plain; charset=utf-8")
            rec = label_record(m.group(1), words, labels, bool(body.get("concluido")), ends)
            LABELS_DIR.mkdir(parents=True, exist_ok=True)
            tmp = LABELS_DIR / f"{m.group(1)}.tmp"
            tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            tmp.replace(LABELS_DIR / f"{m.group(1)}.json")
            self._json({k: rec[k] for k in ("locutores", "palavras_corrigidas", "fins_corrigidos",
                                            "concluido")})

        def log_message(self, *args: Any) -> None:
            pass

    return Handler


def cmd_lines() -> None:
    LINES_OUT.mkdir(parents=True, exist_ok=True)
    for saved in sorted(LABELS_DIR.glob("*.json")):
        labels = json.loads(saved.read_text(encoding="utf-8"))
        words_record = json.loads((WORDS_DIR / f"{labels['short']}.words.json").read_text(
            encoding="utf-8"))
        record = lines_record(corrected_words(words_record, labels))
        (LINES_OUT / f"{labels['short']}.lines.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{labels['short']}: {len(record['lines'])} falas, {labels['locutores']} locutores "
              f"(diarização: {labels['locutores_diarizacao']}), "
              f"{labels['palavras_corrigidas']} palavras corrigidas, "
              f"{labels.get('fins_corrigidos', 0)} fins de frase corrigidos"
              + ("" if labels["concluido"] else " [não concluído]"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Corrigir locutores à mão")
    parser.add_argument("cmd", nargs="?", choices=["serve", "lines"], default="serve")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args(argv)
    if args.cmd == "lines":
        return cmd_lines()
    server = ThreadingHTTPServer((args.host, args.port), make_handler())
    print(f"Locutores em http://{args.host}:{args.port} (Ctrl+C encerra)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
