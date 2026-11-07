"""Timing das falas dubladas.

Hoje só a regra provisória da fatia ponta a ponta (T1.2b): cada fala é posicionada sozinha. O
solver global, que olha o Short inteiro de uma vez, é a T2.7 e substitui `plan_line`.

Invariante 2 (CLAUDE.md): nunca cortar fala. Se nada cabe, a fala sai inteira no stretch máximo e
o estouro é medido e sinalizado.

Regra do fundador (2026-11-07): a fala dublada começa sempre no início da original; terminar antes
não importa, desde que não entre na próxima fala. Nada de antecipar o início para o silêncio
anterior nem de esticar fala curta para preencher.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

MAX_STRETCH = 1.12
PREFERENCE = ("normal", "short")


@dataclass(frozen=True)
class Placement:
    variant: str
    start: float
    stretch: float  # > 1 acelera; a duração final é duração / stretch
    overflow_s: float  # quanto passa do fim da janela; 0 quando cabe

    @property
    def fits(self) -> bool:
        return self.overflow_s == 0.0


def plan_line(start: float, window_start: float, window_end: float,
              durations: Mapping[str, float], preference: Sequence[str] = PREFERENCE,
              max_stretch: float = MAX_STRETCH) -> Placement:
    """Escolhe variante e stretch de uma fala, sempre no início original.

    O espaço vai do início da fala até o fim da janela (início da próxima fala). Se a variante
    preferida não cabe, acelera até `max_stretch`; depois tenta a próxima variante. Se nenhuma
    cabe, usa a mais curta no stretch máximo e devolve o estouro. `window_start` só valida a
    entrada: o silêncio anterior não é usado.
    """
    if not window_start <= start < window_end:
        raise ValueError("o início da fala precisa estar dentro da janela")
    candidates = [v for v in preference if v in durations]
    if not candidates:
        raise ValueError("nenhuma variante com duração")
    room = window_end - start
    for variant in candidates:
        natural = durations[variant]
        if natural <= room * max_stretch:
            return Placement(variant, start, max(1.0, natural / room), 0.0)
    variant = min(candidates, key=lambda v: durations[v])
    final = durations[variant] / max_stretch
    return Placement(variant, start, max_stretch, final - room)
