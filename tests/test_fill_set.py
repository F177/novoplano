import json
from pathlib import Path

import pytest

from scripts.fill_set import acceptance, apply_fields, load, save


def _data() -> dict:
    shorts = [{"id": f"x{i}", "split": "dev" if i < 3 else "holdout", "locutores": None,
               "velocidade": None, "musica": None, "sotaque": None} for i in range(4)]
    return {"par": "en-pt-BR", "shorts": shorts}


def test_apply_valid_fields() -> None:
    data = _data()
    short = apply_fields(data, "x0", {"locutores": 2, "velocidade": "rapida",
                                      "musica": "baixa", "sotaque": " britanico "})
    assert (short["locutores"], short["velocidade"], short["sotaque"]) == (2, "rapida", "britanico")


@pytest.mark.parametrize("fields", [
    {"locutores": 0}, {"locutores": "2"}, {"locutores": True}, {"velocidade": "rapido"},
    {"musica": "muita"}, {"sotaque": "  "}, {"split": "dev"},
])
def test_invalid_fields_are_rejected(fields: dict) -> None:
    with pytest.raises(ValueError):
        apply_fields(_data(), "x0", fields)


def test_unknown_short_is_rejected() -> None:
    with pytest.raises(ValueError):
        apply_fields(_data(), "nao-existe", {"locutores": 1})


def test_acceptance_counts_only_dev() -> None:
    data = _data()
    apply_fields(data, "x0", {"locutores": 2, "velocidade": "rapida", "musica": "alta",
                              "sotaque": "americano"})
    apply_fields(data, "x3", {"locutores": 3, "velocidade": "rapida"})
    a = acceptance(data)
    assert (a["dev"], a["dev_completos"], a["dev_multilocutor"], a["dev_rapidos"]) == (3, 1, 1, 1)
    assert (a["completos"], a["total"]) == (1, 4)


def test_save_round_trips_and_keeps_accents(tmp_path: Path) -> None:
    path = tmp_path / "set.json"
    data = _data()
    apply_fields(data, "x1", {"sotaque": "não nativo"})
    save(data, path)
    assert load(path) == data
    assert "não nativo" in path.read_text(encoding="utf-8")
    assert json.loads(path.read_text(encoding="utf-8"))["shorts"][1]["sotaque"] == "não nativo"
