import pytest

from workers.kitten_eval_dev import cer


@pytest.mark.parametrize(("ref", "hyp", "expected"), [
    ("Quanto de dívida você tem?", "quanto de divida voce tem", 0.0),
    ("[angry] Liga pro seu pai!", "liga pro seu pai", 0.0),
    ("abc", "abd", 1 / 3),
    ("", "", 0.0),
])
def test_cer_ignores_case_accents_punctuation_and_tags(ref: str, hyp: str, expected: float) -> None:
    assert cer(ref, hyp) == pytest.approx(expected)
