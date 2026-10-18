"""Roteiro do Short (T1.2): prompt, esquema JSON, validação e reparo. Puro: sem modelo.

Um contexto de LLM por Short (CLAUDE.md). Por fala, o modelo devolve três variantes:
`short` (claramente mais curta, mesmo sentido), `normal` (cabe na janela) e `loose` (a mais
natural, pode passar do tempo), mais uma nota de entrega e os termos mantidos do original.

O idioma é dado: regras, formas proibidas e palavrões vêm do perfil em
`evals/languages/<código>.json` (seção `roteiro`), lido por quem chama.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from packages.pipeline.lines import Line, ends_sentence

VARIANTS = ("short", "normal", "loose")
# Pronomes e contrações que começam com maiúscula sem ser nome próprio.
_NOT_NAMES = frozenset({"i", "i'm", "i've", "i'll", "i'd", "ok", "okay", "oh", "yeah", "no",
                        "so", "yes", "everyone", "everybody", "god", "lord", "sir", "mom",
                        "dad", "bro", "dude", "man", "guys"})
# Avisos: registrados para a leitura humana, mas não pedem reparo nem reprovam o roteiro. Nome
# sai da heurística de maiúsculas e às vezes deve ser traduzido ("United States").
SOFT_KINDS = frozenset({"nome"})
_TOKEN_STRIP = "\"'“”‘’()[]{}.,!?;:…-—"


class TargetLanguage(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: str
    name: str
    prompt_rules: tuple[str, ...]
    forbidden_forms: tuple[str, ...]
    forbidden_chars: str
    profanity: tuple[str, ...]
    syllables_per_second: float

    @classmethod
    def from_profile(cls, profile: dict[str, Any]) -> TargetLanguage:
        rules = profile["roteiro"]
        return cls(
            code=profile["codigo"], name=profile["nome"],
            prompt_rules=tuple(rules["regras_prompt"]),
            forbidden_forms=tuple(rules["formas_proibidas"]),
            forbidden_chars=rules["caracteres_proibidos"],
            profanity=tuple(rules["palavroes"]),
            syllables_per_second=rules["silabas_por_segundo"],
        )


class LineScript(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    short: str = Field(min_length=1)
    normal: str = Field(min_length=1)
    loose: str = Field(min_length=1)
    delivery: str = ""
    keep: tuple[str, ...] = ()

    def variants(self) -> dict[str, str]:
        return {v: getattr(self, v) for v in VARIANTS}


class ShortScript(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    lines: tuple[LineScript, ...]


@dataclass(frozen=True)
class Problem:
    line_id: str | None
    kind: str
    detail: str

    def __str__(self) -> str:
        where = f"fala {self.line_id}" if self.line_id else "resposta"
        return f"{where}: {self.kind} — {self.detail}"


def syllable_budget(line: Line, syllables_per_second: float) -> int:
    """Sílabas que cabem na janela da fala na velocidade de fala do alvo (não calibrado)."""
    return max(1, round(line.window_duration * syllables_per_second))


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def extract_proper_nouns(lines: Sequence[Line]) -> list[str]:
    """Nomes próprios por heurística: palavras em maiúscula fora do início de frase.

    Palavras em maiúscula seguidas viram um nome só ("Buda Baker"). Nome citado só no início
    de frase escapa; a lista é completada pela legenda e pelo glossário do canal (T3.6).
    """
    found: list[str] = []
    run: list[str] = []

    def flush() -> None:
        name = " ".join(run)
        if name and name not in found:
            found.append(name)
        run.clear()

    for line in lines:
        tokens = line.source_text.split()
        for i, raw in enumerate(tokens):
            word = re.sub(r"['’]s$", "", raw.strip(_TOKEN_STRIP))  # possessivo: "Sean's"
            starts_sentence = i == 0 or ends_sentence(tokens[i - 1])
            if word[:1].isupper() and word.lower() not in _NOT_NAMES and (
                    run or not starts_sentence):
                run.append(word)
                if raw.rstrip(_TOKEN_STRIP) != raw:  # pontuação depois do nome encerra o nome
                    flush()
            else:
                flush()
        flush()
    return found


def build_messages(lines: Sequence[Line], proper_nouns: Sequence[str], target: TargetLanguage,
                   *, partial_first_word: bool = False) -> list[dict[str, str]]:
    """Mensagens de chat para o roteiro do Short inteiro."""
    rules = "\n".join(f"- {r}" for r in target.prompt_rules)
    system = (
        f"You write the dubbing script of a short video into {target.name} ({target.code}).\n"
        "For every line, return three versions with the same meaning, humor and tone:\n"
        "- short: clearly shorter than normal, for when time is tight;\n"
        "- normal: fits within max_syllables when spoken;\n"
        "- loose: the most natural way a native speaker would say it, may run longer.\n"
        "Also return delivery (a few words on how to say it: emotion, energy, irony, laughing) "
        "and keep (names of people, nicknames and brands kept as in the original).\n"
        "proper_nouns lists capitalized words found automatically: it may include places, "
        "languages or nationalities, which you translate the usual way.\n"
        "Translate each line by itself but read the whole video first: who speaks to whom, "
        "names, running jokes. Never merge, split, drop or reorder lines.\n"
        "A line marked starts_mid_word begins in the middle of a word or sentence because the "
        "clip was cut on purpose: translate what can be understood, never invent the start.\n"
        f"Rules for {target.name}:\n{rules}\n"
        'Answer with JSON only: {"lines": [{"id": ..., "short": ..., "normal": ..., '
        '"loose": ..., "delivery": ..., "keep": [...]}]}'
    )
    payload = {
        "proper_nouns": list(proper_nouns),
        "lines": [
            {"id": ln.id, "speaker": ln.speaker, "text": ln.source_text,
             "seconds": round(ln.window_duration, 2),
             "max_syllables": syllable_budget(ln, target.syllables_per_second),
             **({"starts_mid_word": True} if partial_first_word and i == 0 else {})}
            for i, ln in enumerate(lines)
        ],
    }
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def extract_json(raw: str) -> Any:
    """Tira cercas de código e texto em volta; levanta ValueError se não houver JSON."""
    text = re.sub(r"^\s*```(?:json)?|```\s*$", "", raw.strip(), flags=re.IGNORECASE).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("nenhum objeto JSON na resposta")
    return json.loads(text[start:end + 1])


def parse_script(raw: str, lines: Sequence[Line]) -> tuple[ShortScript | None, list[Problem]]:
    """Valida a forma da resposta: JSON, esquema e uma entrada por fala, na ordem."""
    try:
        script = ShortScript.model_validate(extract_json(raw))
    except (ValueError, ValidationError) as e:
        return None, [Problem(None, "json", str(e).splitlines()[0])]
    got = [ln.id for ln in script.lines]
    want = [ln.id for ln in lines]
    if got != want:
        missing = [i for i in want if i not in got]
        extra = [i for i in got if i not in want]
        detail = f"faltam {missing}; sobram {extra}; esperado na ordem {want}"
        return None, [Problem(None, "falas", detail)]
    return script, []


def check_script(script: ShortScript, lines: Sequence[Line], proper_nouns: Sequence[str],
                 target: TargetLanguage, source_profanity: Sequence[str]) -> list[Problem]:
    """Regras do conteúdo: caracteres e formas proibidas, nomes mantidos, palavrão mantido."""
    problems: list[Problem] = []
    for line, out in zip(lines, script.lines, strict=True):
        source = _fold(line.source_text)
        names = [n for n in proper_nouns if _fold(n) in source]
        needs_profanity = any(re.search(p, line.source_text, re.IGNORECASE)
                              for p in source_profanity)
        for variant, text in out.variants().items():
            if re.search(target.forbidden_chars, text):
                problems.append(Problem(line.id, "caractere", f"{variant}: {text!r}"))
            for pattern in target.forbidden_forms:
                if m := re.search(pattern, text, re.IGNORECASE):
                    problems.append(Problem(line.id, "forma", f"{variant}: {m.group(0)!r}"))
            for name in names:
                if _fold(name) not in _fold(text):
                    problems.append(Problem(line.id, "nome", f"{variant} sem {name!r}"))
            if needs_profanity and not any(re.search(p, text, re.IGNORECASE)
                                           for p in target.profanity):
                problems.append(Problem(line.id, "palavrao", f"{variant} suavizou: {text!r}"))
    return problems


def hard_problems(problems: Sequence[Problem]) -> list[Problem]:
    """Problemas que pedem reparo e reprovam o roteiro (exclui os avisos de SOFT_KINDS)."""
    return [p for p in problems if p.kind not in SOFT_KINDS]


def review(raw: str, lines: Sequence[Line], proper_nouns: Sequence[str],
           target: TargetLanguage, source_profanity: Sequence[str]
           ) -> tuple[ShortScript | None, list[Problem]]:
    script, problems = parse_script(raw, lines)
    if script is None:
        return None, problems
    return script, check_script(script, lines, proper_nouns, target, source_profanity)


def repair_messages(messages: Sequence[dict[str, str]], raw: str,
                    problems: Sequence[Problem]) -> list[dict[str, str]]:
    """Pede ao modelo a resposta inteira de novo, corrigindo só os problemas apontados."""
    listing = "\n".join(f"- {p}" for p in problems)
    return [*messages, {"role": "assistant", "content": raw},
            {"role": "user", "content": "Fix only these problems and answer again with the "
                                        f"complete JSON for all lines:\n{listing}"}]


def syllable_counts(script: ShortScript, count: Callable[[str], int]
                    ) -> dict[str, dict[str, int]]:
    """Sílabas por fala e variante, pelo contador do idioma-alvo."""
    return {ln.id: {v: count(t) for v, t in ln.variants().items()} for ln in script.lines}
