"""Página estática com o que entra no TTS em cada fala de um Short (inspeção humana).

    python -m scripts.inputs_page --work .cache/slice2 --short mS13Z_za4t0 \\
        --report .cache/slice3/out/<short>.<versao>.report.json [--out .cache/inputs]

Por fala: locutor, tempos e janela, texto original, variantes pt-BR do roteiro, nota de entrega
do LLM, emoção ouvida no inglês (Gemma), o que cada motor recebe (texto com etiqueta no Kitten,
exagero/cfg no Chatterbox, instrução no VoxCPM2) e, do relatório, a variante escolhida, o início,
o stretch e o estouro. Clicar no tempo leva o vídeo àquele ponto.
"""

from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path
from typing import Any

from packages.ptbr.normalize import normalize
from workers.slice_dub import chatterbox_style, heard_text, voxcpm_instruction

ROOT = Path(__file__).resolve().parents[1]


def rows(work: Path, short: str, script_tag: str, report: dict[str, Any] | None
         ) -> list[dict[str, Any]]:
    lines = json.loads((work / "lines" / f"{short}.lines.json").read_text(
        encoding="utf-8"))["lines"]
    script = json.loads((work / "script" / script_tag / f"{short}.script.json").read_text(
        encoding="utf-8"))["script"]["lines"]
    emo_path = work / "emotion" / f"{short}.emotion.json"
    heard = (json.loads(emo_path.read_text(encoding="utf-8"))["falas"]
             if emo_path.exists() else {})
    placed = {r["id"]: r for r in (report or {}).get("linhas", [])}
    out = []
    for ln, s in zip(lines, script, strict=True):
        h = heard.get(ln["id"])
        variant = placed.get(ln["id"], {}).get("variante", "normal")
        text = normalize(s[variant])
        out.append({"ln": ln, "s": s, "heard": h, "variant": variant, "placed":
                    placed.get(ln["id"]), "kitten": heard_text(text, h) if h else text,
                    "chatterbox": chatterbox_style(h), "voxcpm":
                    voxcpm_instruction(h, s.get("delivery", ""))})
    return out


def render(short: str, video: Path, data: list[dict[str, Any]], out: Path,
           report_name: str) -> str:
    e = html.escape
    video_src = os.path.relpath(video, out.parent).replace("\\", "/")
    trs = []
    for d in data:
        ln, s, h, p = d["ln"], d["s"], d["heard"], d["placed"]
        emo = (f"{e(h['emotion'])} {h['intensity']}"
               + (" <i>(risada)</i>" if h.get("laugh") else "")
               + f"<div class=m>{e(h.get('why', ''))}</div>") if h else "—"
        cb = d["chatterbox"]
        place = (f"início {p['inicio']:.2f}s · {d['variant']} · stretch {p['stretch']:.2f}"
                 + (f" · <b class=bad>estoura {p['estouro_s']:.2f}s</b>" if p["estouro_s"] else "")
                 ) if p else "—"
        variants = "".join(
            f"<div class='v{' on' if k == d['variant'] else ''}'><span>{k}</span>{e(s[k])}</div>"
            for k in ("short", "normal", "loose"))
        trs.append(f"""<tr>
<td><a href="#" data-t="{ln['start']}">{ln['start']:.2f}–{ln['end']:.2f}</a>
  <div class=m>janela {ln['window_start']:.2f}–{ln['window_end']:.2f}<br>{ln['id']} · {e(ln['speaker'])}</div></td>
<td class=en>{e(ln['source_text'])}</td>
<td>{variants}<div class=m>nota do LLM: {e(s.get('delivery', ''))}</div></td>
<td>{emo}</td>
<td><div class=k>Kitten: <code>{e(d['kitten'])}</code></div>
  <div class=k>Chatterbox: exagero {cb['exaggeration']} · cfg {cb['cfg_weight']}</div>
  <div class=k>VoxCPM2: <code>({e(d['voxcpm'])})</code></div></td>
<td>{place}</td></tr>""")
    return f"""<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Entradas {e(short)}</title>
<style>
body{{font-family:system-ui,sans-serif;margin:0;background:#f6f6f6;color:#222}}
header{{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:8px 12px;display:flex;gap:12px;align-items:center;z-index:2}}
video{{height:220px;background:#000;border-radius:6px}}
table{{border-collapse:collapse;width:100%;font-size:13px;background:#fff}}
th,td{{border-bottom:1px solid #eee;padding:6px 8px;vertical-align:top;text-align:left}}
th{{background:#fafafa;position:sticky;top:237px}}
.m{{color:#777;font-size:11.5px;margin-top:3px}} .en{{color:#333;max-width:220px}}
.v{{margin:2px 0;color:#999}} .v.on{{color:#111;font-weight:600}} .v span{{display:inline-block;width:52px;font-size:11px;color:#888;font-weight:400}}
code{{background:#f1f1f1;padding:1px 4px;border-radius:3px}} .k{{margin:2px 0}} .bad{{color:#c53030}}
a{{color:#2b6cb0}}
</style></head><body>
<header><video id=v controls src="{e(video_src)}"></video>
<div><b>{e(short)}</b><div class=m>{len(data)} falas · posicionamento de: {e(report_name)}</div>
<div class=m>Clique no tempo para ouvir o original naquele ponto.</div></div></header>
<table><tr><th>Tempo</th><th>Original (EN)</th><th>Roteiro pt-BR (escolhida em negrito)</th>
<th>Emoção ouvida no EN</th><th>O que cada motor recebe</th><th>Posição na dublagem</th></tr>
{''.join(trs)}</table>
<script>document.addEventListener("click",ev=>{{const a=ev.target.closest("a[data-t]");if(!a)return;
ev.preventDefault();const v=document.getElementById("v");v.currentTime=+a.dataset.t;v.play();}});</script>
</body></html>"""


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Página com as entradas do TTS por fala")
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--short", required=True)
    parser.add_argument("--script", default="gemma-4-31B-it-FP8-dynamic")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / ".cache" / "inputs")
    args = parser.parse_args(argv)
    report = json.loads(args.report.read_text(encoding="utf-8")) if args.report else None
    video = args.video or ROOT / ".cache" / "slice" / "video" / f"{args.short}.mp4"
    out = args.out / f"{args.short}.html"
    args.out.mkdir(parents=True, exist_ok=True)
    data = rows(args.work, args.short, args.script, report)
    out.write_text(render(args.short, video, data, out,
                          args.report.name if args.report else "—"), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
