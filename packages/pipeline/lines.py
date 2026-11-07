"""Tipos centrais, palavra (ASR + diarização) e fala, e a montagem das falas (T1.1).

A fala é a unidade atômica do pipeline (CLAUDE.md): roteiro, síntese,
revisão e edição acontecem por fala. Uma fala se fecha em fim de frase; não há
duração mínima nem fusão por duração.

Troca de locutor no meio da frase só abre fala nova se o outro locutor disser
pelo menos `MIN_TURN_WORDS` palavras. Trocas mais curtas são tratadas como erro
da diarização (2026-11-07: "I / don't even know…" e "Here / you go" partidos
entre duas pessoas no vídeo da dívida) e as palavras ficam com quem fala o
resto da frase; numa frase só de trechos curtos, com quem fala mais tempo.
Interjeição de verdade costuma vir pontuada pelo ASR ("Yeah.") e fica separada.
Fala rápida que o ASR devolve sem pontuação continua cortada nas trocas longas.

A janela de uma fala vai do fim da fala anterior que a bloqueia até o início
da próxima que a bloqueia. Bloqueia: qualquer fala do mesmo locutor, e fala de
outro locutor que não se sobrepõe a ela no original. Fala de outro locutor que
já começa por cima desta (um "yeah" no meio da frase) não bloqueia, porque no
original as duas já tocam juntas.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, model_validator


class Word(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    start: float
    end: float
    speaker: str
    confidence: float | None = None


class Line(BaseModel):
    """Linha de diálogo de um locutor.

    `start`/`end` delimitam a fala original; `window_start`/`window_end`, o
    intervalo em que a fala dublada pode tocar (original + silêncio vizinho).
    """

    model_config = ConfigDict(frozen=True)

    id: str
    speaker: str
    start: float
    end: float
    window_start: float
    window_end: float
    source_text: str
    words: tuple[Word, ...] = ()

    @model_validator(mode="after")
    def _check_times(self) -> Line:
        if not self.start < self.end:
            raise ValueError(f"fala {self.id}: start deve ser menor que end")
        if not (self.window_start <= self.start and self.end <= self.window_end):
            raise ValueError(f"fala {self.id}: a janela deve conter a fala")
        return self

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def window_duration(self) -> float:
        return self.window_end - self.window_start


# Abreviações inglesas que terminam em ponto sem fechar frase (minúsculas, sem o ponto final).
_ABBREVIATIONS = frozenset({
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "u.s", "u.k",
    "mt", "no", "approx", "dept", "inc", "ltd", "co",
})
_SENTENCE_END = re.compile(r"[.!?…]+[\"'”’)\]]*$")
# Garante start < end numa fala de uma palavra com tempo degenerado vindo do ASR.
MIN_LINE_SECONDS = 0.01
# Menos palavras que isto de outro locutor no meio da frase = erro da diarização. Não calibrado.
MIN_TURN_WORDS = 3


def ends_sentence(text: str) -> bool:
    """A palavra fecha frase? Pontuação final, exceto abreviação conhecida ("Mr.")."""
    token = text.strip()
    if not _SENTENCE_END.search(token):
        return False
    if token.endswith("."):
        bare = token.rstrip(".\"'”’)]").lower()
        if bare in _ABBREVIATIONS:
            return False
    return True


def _sentences(words: Sequence[Word]) -> list[list[Word]]:
    sentences: list[list[Word]] = []
    for word in sorted(words, key=lambda w: (w.start, w.end)):
        if not sentences or ends_sentence(sentences[-1][-1].text):
            sentences.append([word])
        else:
            sentences[-1].append(word)
    return sentences


def _relabel(words: Sequence[Word], speaker: str) -> list[Word]:
    return [w if w.speaker == speaker else w.model_copy(update={"speaker": speaker})
            for w in words]


def _turns(sentence: list[Word]) -> list[list[Word]]:
    """Divide uma frase nas trocas de locutor longas; trechos curtos ficam com o vizinho."""
    runs: list[list[Word]] = []
    for word in sentence:
        if runs and runs[-1][-1].speaker == word.speaker:
            runs[-1].append(word)
        else:
            runs.append([word])
    if len(runs) == 1:
        return runs
    if all(len(r) < MIN_TURN_WORDS for r in runs):
        talk: dict[str, float] = {}
        for w in sentence:
            talk[w.speaker] = talk.get(w.speaker, 0.0) + w.end - w.start
        return [_relabel(sentence, max(talk, key=lambda s: talk[s]))]
    turns: list[list[Word]] = []
    pending: list[Word] = []  # trecho curto antes do primeiro trecho longo
    for run in runs:
        if len(run) >= MIN_TURN_WORDS:
            if turns and turns[-1][0].speaker == run[0].speaker:
                turns[-1].extend(run)
            else:
                turns.append(_relabel(pending, run[0].speaker) + run)
            pending = []
        elif turns:
            turns[-1].extend(_relabel(run, turns[-1][0].speaker))
        else:
            pending.extend(run)
    return turns


def _group_words(words: Sequence[Word]) -> list[list[Word]]:
    return [turn for sentence in _sentences(words) for turn in _turns(sentence)]


def build_lines(words: Sequence[Word], audio_end: float | None = None) -> list[Line]:
    """Monta as falas de um Short a partir das palavras com tempo e locutor.

    `audio_end` limita a janela da última fala; sem ele, a janela termina no fim da fala.
    """
    groups = _group_words(words)
    spans = []
    for g in groups:
        start = g[0].start
        end = max(max(w.end for w in g), start + MIN_LINE_SECONDS)
        spans.append((g[0].speaker, start, end))

    tail_limit = audio_end if audio_end is not None else 0.0
    lines = []
    for i, (group, (speaker, start, end)) in enumerate(zip(groups, spans, strict=True)):
        others = [span for j, span in enumerate(spans) if j != i]
        # Bloqueia quem não se sobrepõe a esta fala no original.
        window_start = max((e for _, _, e in others if e <= start), default=0.0)
        window_end = min((s for _, s, _ in others if s >= end), default=max(tail_limit, end))
        lines.append(Line(
            id=f"l{i:04d}", speaker=speaker, start=start, end=end,
            window_start=window_start, window_end=window_end,
            source_text=" ".join(w.text.strip() for w in group), words=tuple(group),
        ))
    return lines
