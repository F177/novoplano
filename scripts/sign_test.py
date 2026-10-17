"""Regra de decisão dos pares cegos (CLAUDE.md, "Avaliação de qualidade").

    python -m scripts.sign_test <rotulos.jsonl> [...] --nova <versao>

Empates saem da conta. Com 20 pares sem empate, a versão nova vence com 15 ou mais
(teste do sinal unilateral, p ≈ 0,02) e 12 a 14 é inconclusivo. Com outro número de
pares sem empate, vale o mesmo p: vence se p ≤ p(15 de 20), inconclusivo se
p ≤ p(12 de 20). O par duplicado oculto não conta; serve para medir consistência.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from math import comb
from pathlib import Path
from typing import Any

TIE = "empate"


def sign_test_p(wins: int, n: int) -> float:
    """P(X ≥ wins) para X ~ Binomial(n, 1/2)."""
    if not 0 <= wins <= n:
        raise ValueError(f"vitórias fora de 0..{n}: {wins}")
    return sum(comb(n, i) for i in range(wins, n + 1)) / 2**n


P_WIN = sign_test_p(15, 20)
P_INCONCLUSIVE = sign_test_p(12, 20)
_EPS = 1e-12


@dataclass(frozen=True)
class Verdict:
    status: str  # vence | inconclusivo | nao_vence | sem_dados
    wins: int
    losses: int
    ties: int
    p: float | None


def decide(wins: int, losses: int, ties: int = 0) -> Verdict:
    n = wins + losses
    if n == 0:
        return Verdict("sem_dados", wins, losses, ties, None)
    p = sign_test_p(wins, n)
    if p <= P_WIN + _EPS:
        status = "vence"
    elif p <= P_INCONCLUSIVE + _EPS:
        status = "inconclusivo"
    else:
        status = "nao_vence"
    return Verdict(status, wins, losses, ties, p)


@dataclass(frozen=True)
class Tally:
    verdict: Verdict
    duplicates_consistent: int
    duplicates_total: int


def tally(records: list[dict[str, Any]], new: str) -> Tally:
    """Conta as preferências da versão `new` contra a outra, sem os pares duplicados."""
    wins = losses = ties = 0
    by_pair: dict[int, str] = {}
    for rec in records:
        versions = {rec["esquerda"], rec["direita"]}
        if new not in versions or len(versions) != 2:
            raise ValueError(f"par {rec.get('par')}: versões {sorted(versions)} sem {new!r}")
        if rec.get("duplicado"):
            continue
        by_pair[rec["par"]] = rec["preferido"]
        if rec["preferido"] == TIE:
            ties += 1
        elif rec["preferido"] == new:
            wins += 1
        else:
            losses += 1
    duplicates = [r for r in records if r.get("duplicado") and r.get("par_original") in by_pair]
    consistent = sum(1 for r in duplicates if r["preferido"] == by_pair[r["par_original"]])
    return Tally(decide(wins, losses, ties), consistent, len(duplicates))


def load_records(paths: list[Path]) -> list[dict[str, Any]]:
    records = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Regra 15 de 20 dos pares cegos")
    parser.add_argument("labels", nargs="+", type=Path)
    parser.add_argument("--nova", required=True, help="nome da versão nova")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    result = tally(load_records(args.labels), args.nova)
    v = result.verdict
    p = "—" if v.p is None else f"{v.p:.4f}"
    sys.stdout.write(
        f"{args.nova}: {v.wins} vitórias, {v.losses} derrotas, {v.ties} empates; p={p}\n"
        f"veredito: {v.status}\n"
        f"par duplicado consistente: {result.duplicates_consistent}/{result.duplicates_total}\n"
    )
    n = v.wins + v.losses
    if n < 20:
        sys.stdout.write(f"aviso: só {n} pares sem empate; a regra foi pensada para 20\n")
    if v.status == "inconclusivo":
        sys.stdout.write("inconclusivo: só fica se for mais barato ou mais simples\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
