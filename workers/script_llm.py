"""Roteiro por LLM via vLLM (T1.2). Roda no venv `llm`.

Entrada: `<short>.lines.json` (falas, nomes próprios, corte inicial). Todos os Shorts vão num
lote só ao vLLM; os que voltam com problema recebem um reparo, também em lote. Saída por Short:
tentativas (resposta crua e problemas), roteiro final, sílabas e metadados do modelo.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from packages.pipeline.lines import Line
from packages.pipeline.script import (
    TargetLanguage,
    build_messages,
    hard_problems,
    repair_messages,
    review,
    syllable_counts,
)
from packages.ptbr.syllables import count_syllables

LANGS = Path(__file__).resolve().parents[1] / "evals" / "languages"
SAMPLING = {"temperature": 0.3, "top_p": 0.9, "max_tokens": 8192}


def _load_inputs(inputs_dir: Path) -> list[dict[str, Any]]:
    items = []
    for path in sorted(inputs_dir.glob("*.lines.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        data["lines"] = [Line.model_validate(ln) for ln in data["lines"]]
        items.append(data)
    return items


def run(inputs_dir: Path, out_dir: Path, model: str, target_code: str = "pt-BR",
        max_model_len: int = 16384, kv_cache_dtype: str = "auto",
        gpu_memory_utilization: float = 0.9) -> None:
    from huggingface_hub import HfApi
    from vllm import LLM, SamplingParams

    target = TargetLanguage.from_profile(
        json.loads((LANGS / f"{target_code}.json").read_text(encoding="utf-8")))
    source_profanity = json.loads((LANGS / "en.json").read_text(encoding="utf-8"))["palavroes"]
    items = _load_inputs(inputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    # Lote de um Short por sequência: 32 basta e cabe no cache dos modelos híbridos (Qwen3.8).
    llm = LLM(model, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
              max_num_seqs=32, kv_cache_dtype=kv_cache_dtype)
    load_s = time.perf_counter() - t0
    revision = HfApi().model_info(model).sha
    chat_kwargs = {"chat_template_kwargs": {"enable_thinking": False}}

    convs = [build_messages(it["lines"], it["proper_nouns"], target,
                            partial_first_word=it.get("partial_first_word", False))
             for it in items]
    state = [{"attempts": [], "script": None} for _ in items]
    pending = list(range(len(items)))
    for attempt in range(2):  # resposta + no máximo um reparo
        t1 = time.perf_counter()
        # Limite de saída por pedido: o que sobra do contexto depois do prompt. Se não sobra o
        # bastante, a resposta sai truncada e conta como falha ("não coube").
        tokenizer = llm.get_tokenizer()
        per_request = []
        for i in pending:
            prompt_len = len(tokenizer.apply_chat_template(
                convs[i], tokenize=True, add_generation_prompt=True,
                **chat_kwargs["chat_template_kwargs"]))
            room = max(1, min(SAMPLING["max_tokens"], max_model_len - prompt_len - 8))
            per_request.append(SamplingParams(**{**SAMPLING, "max_tokens": room}))
        outs = llm.chat([convs[i] for i in pending], per_request, **chat_kwargs)
        batch_s = time.perf_counter() - t1
        retry = []
        for i, out in zip(pending, outs, strict=True):
            raw = out.outputs[0].text
            it = items[i]
            script, problems = review(raw, it["lines"], it["proper_nouns"], target,
                                      source_profanity)
            state[i]["attempts"].append({"raw": raw, "problems": [str(p) for p in problems],
                                         "hard": [str(p) for p in hard_problems(problems)],
                                         "tokens_out": len(out.outputs[0].token_ids),
                                         "lote_s": round(batch_s, 2)})
            if script is not None:
                state[i]["script"] = script
            if hard_problems(problems) and attempt == 0:
                convs[i] = repair_messages(convs[i], raw, hard_problems(problems))
                retry.append(i)
        pending = retry
        if not pending:
            break

    for it, st in zip(items, state, strict=True):
        script = st["script"]
        record = {
            "short": it["short"],
            "model": {"nome": model, "revisao": revision, "parametros": SAMPLING,
                      "max_model_len": max_model_len, "max_num_seqs": 32,
                      "kv_cache_dtype": kv_cache_dtype,
                      "gpu_memory_utilization": gpu_memory_utilization,
                      "carga_s": round(load_s, 2)},
            "attempts": st["attempts"],
            "script": script.model_dump() if script else None,
            "syllables": syllable_counts(script, count_syllables) if script else None,
            "ok": bool(script) and not st["attempts"][-1]["hard"],
        }
        (out_dir / f"{it['short']}.script.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    ok = sum(1 for st in state if st["script"] and not st["attempts"][-1]["hard"])
    print(json.dumps({"modelo": model, "shorts": len(items), "ok": ok,
                      "reparos": sum(len(st["attempts"]) - 1 for st in state),
                      "segundos_total": round(time.perf_counter() - t0, 2)}), flush=True)
