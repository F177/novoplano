"""Braço de comparação da T1.3: OPUS-MT por fala, sem contexto. Roda no venv `llm`.

Mesmo modelo e tag do repo anterior (`Helsinki-NLP/opus-mt-tc-big-en-pt`, `>>pob<<` = pt-BR),
mas sobre as falas novas: uma tradução por fala, beam search, sem escolha por orçamento.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

MODEL = "Helsinki-NLP/opus-mt-tc-big-en-pt"
TARGET_TAG = ">>pob<<"


def run(inputs_dir: Path, out_dir: Path) -> None:
    import torch
    from huggingface_hub import HfApi
    from transformers import MarianMTModel, MarianTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = MarianTokenizer.from_pretrained(MODEL)
    model = MarianMTModel.from_pretrained(MODEL).to("cuda").eval()
    revision = HfApi().model_info(MODEL).sha
    params = {"num_beams": 5, "max_new_tokens": 256, "tag": TARGET_TAG}
    for path in sorted(inputs_dir.glob("*.lines.json")):
        t0 = time.perf_counter()
        data = json.loads(path.read_text(encoding="utf-8"))
        texts = [f"{TARGET_TAG} {ln['source_text']}" for ln in data["lines"]]
        with torch.inference_mode():
            batch = tok(texts, return_tensors="pt", padding=True, truncation=True).to("cuda")
            out = model.generate(**batch, num_beams=5, max_new_tokens=256)
        translations = tok.batch_decode(out, skip_special_tokens=True)
        record = {
            "short": data["short"],
            "model": {"nome": MODEL, "revisao": revision, "parametros": params},
            "lines": [{"id": ln["id"], "text": t} for ln, t in zip(data["lines"], translations,
                                                                    strict=True)],
            "segundos": round(time.perf_counter() - t0, 2),
        }
        (out_dir / f"{data['short']}.opus.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"modelo": MODEL, "shorts": len(list(inputs_dir.glob('*.lines.json')))}),
          flush=True)
