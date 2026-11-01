import json
from pathlib import Path

import pytest

from scripts.listen import MIN_DUPLICATE_GAP, Session, build_session, byte_range, label_record

SHORTS = [f"s{i:02d}" for i in range(20)]
CLASSES = {"sentido.literal", "timing.ritmo"}


def test_session_has_every_short_once_plus_one_hidden_duplicate() -> None:
    pairs = build_session(SHORTS, "A", "B", seed=1)
    originals = [p for p in pairs if not p["duplicado"]]
    dups = [p for p in pairs if p["duplicado"]]
    assert sorted(p["short"] for p in originals) == SHORTS
    assert len(dups) == 1
    for p in pairs:
        assert {p["esquerda"], p["direita"]} == {"A", "B"}


def test_duplicate_swaps_sides_and_comes_later() -> None:
    for seed in range(50):
        pairs = build_session(SHORTS, "A", "B", seed=seed)
        dup_pos = next(i for i, p in enumerate(pairs) if p["duplicado"])
        dup = pairs[dup_pos]
        src_pos = next(i for i, p in enumerate(pairs) if p["par"] == dup["par_original"])
        src = pairs[src_pos]
        assert dup["short"] == src["short"]
        assert (dup["esquerda"], dup["direita"]) == (src["direita"], src["esquerda"])
        assert dup_pos - src_pos > MIN_DUPLICATE_GAP


def test_draw_is_reproducible_and_varies_with_seed() -> None:
    assert build_session(SHORTS, "A", "B", 7) == build_session(SHORTS, "A", "B", 7)
    orders = {tuple(p["short"] for p in build_session(SHORTS, "A", "B", s)) for s in range(10)}
    assert len(orders) > 1


def test_sides_are_balanced_over_many_seeds() -> None:
    sessions = [build_session(SHORTS, "A", "B", s) for s in range(200)]
    left_a = sum(p["esquerda"] == "A" for pairs in sessions for p in pairs)
    total = 200 * (len(SHORTS) + 1)
    assert 0.45 < left_a / total < 0.55


def test_short_input_still_gets_a_duplicate() -> None:
    pairs = build_session(["x"], "A", "B", seed=3)
    assert [p["duplicado"] for p in pairs] == [False, True]


def test_empty_session_is_rejected() -> None:
    with pytest.raises(ValueError):
        build_session([], "A", "B", seed=0)


PAIR = {"par": 3, "short": "s03", "esquerda": "B", "direita": "A",
        "duplicado": False, "par_original": None}


def test_label_maps_page_sides_to_versions() -> None:
    rec = label_record("t", PAIR, {"preferido": "1", "publicaria": {"1": "direto", "2": "nao"},
                                   "fala": "L4", "classe": "timing.ritmo"}, CLASSES)
    assert rec["preferido"] == "B"
    assert rec["publicaria"] == {"B": "direto", "A": "nao"}
    assert rec["pior"] == {"versao": "A", "fala": "L4", "classe": "timing.ritmo"}


def test_tie_has_no_worst_side() -> None:
    rec = label_record("t", PAIR, {"preferido": "empate",
                                   "publicaria": {"1": "nao", "2": "revisao"}}, CLASSES)
    assert rec["preferido"] == "empate" and rec["pior"] is None


@pytest.mark.parametrize("payload", [
    {"preferido": "3", "publicaria": {"1": "direto", "2": "direto"}},
    {"preferido": "1", "publicaria": {"1": "direto"}},
    {"preferido": "1", "publicaria": {"1": True, "2": "sim"}},
    {"preferido": "2", "publicaria": {"1": "nao", "2": "nao"}, "classe": "inventada"},
])
def test_invalid_labels_are_rejected(payload: dict) -> None:
    with pytest.raises(ValueError):
        label_record("t", PAIR, payload, CLASSES)


def test_byte_range() -> None:
    assert byte_range(None, 100) is None
    assert byte_range("bytes=0-", 100) == (0, 99)
    assert byte_range("bytes=10-19", 100) == (10, 19)
    assert byte_range("bytes=-10", 100) == (90, 99)
    assert byte_range("bytes=50-500", 100) == (50, 99)
    assert byte_range("bytes=200-", 100) is None
    assert byte_range("lixo", 100) is None


def test_session_resumes_from_mapping_and_labels(tmp_path: Path) -> None:
    dirs = {}
    for name in ("A", "B"):
        dirs[name] = tmp_path / name
        dirs[name].mkdir()
        for s in ("s1", "s2", "s3"):
            (dirs[name] / f"{s}.mp4").write_bytes(b"x")
    out = tmp_path / "out"
    first = Session("t", dirs, None, out, seed=5)
    first.save(0, {"preferido": "empate", "publicaria": {"1": "revisao", "2": "revisao"}})
    again = Session("t", dirs, None, out, seed=999)
    assert again.pairs == first.pairs
    assert again.done() == {first.pairs[0]["par"]}
    assert (out / "t.mapping.json").exists()
    rec = json.loads((out / "t.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert rec["rotulador"] == "humano"
