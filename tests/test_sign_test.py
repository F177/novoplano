import pytest

from scripts.sign_test import decide, sign_test_p, tally


def test_p_value_of_15_of_20_is_about_002() -> None:
    assert sign_test_p(15, 20) == pytest.approx(0.0207, abs=1e-4)


@pytest.mark.parametrize(("wins", "status"), [
    (20, "vence"), (15, "vence"), (14, "inconclusivo"), (12, "inconclusivo"),
    (11, "nao_vence"), (5, "nao_vence"),
])
def test_rule_on_20_pairs(wins: int, status: str) -> None:
    assert decide(wins, 20 - wins).status == status


def test_ties_are_excluded() -> None:
    # 14 vitórias, 3 derrotas, 3 empates: 14 de 17 sem empate é mais forte que 15 de 20.
    assert decide(14, 3, ties=3).status == "vence"
    assert decide(0, 0, ties=20).status == "sem_dados"


def _rec(par: int, pref: str, *, dup: bool = False, orig: int | None = None) -> dict:
    return {"par": par, "esquerda": "base", "direita": "nova", "preferido": pref,
            "duplicado": dup, "par_original": orig}


def test_tally_ignores_duplicate_and_checks_consistency() -> None:
    records = [_rec(i, "nova") for i in range(15)] + [_rec(i, "base") for i in range(15, 20)]
    records.append(_rec(20, "base", dup=True, orig=0))
    result = tally(records, "nova")
    assert (result.verdict.wins, result.verdict.losses) == (15, 5)
    assert result.verdict.status == "vence"
    assert (result.duplicates_consistent, result.duplicates_total) == (0, 1)


def test_tally_rejects_records_without_the_new_version() -> None:
    with pytest.raises(ValueError):
        tally([_rec(0, "nova")], "outra")
