from workers.e1_dev import activation, pick_pair


def _row(i: int, emotion: str, tom: float, energia: float, intensity: int = 2,
         seconds: float = 6.0) -> dict:
    return {"id": f"c{i}", "emotion": emotion, "intensity": intensity, "segundos": seconds,
            "tom_semitons": tom, "energia_db_std": energia}


def test_activation_is_relative_to_the_video() -> None:
    rows = [_row(0, "mundane", 2.0, 4.0), _row(1, "angry", 10.0, 9.0), _row(2, "mundane", 6.0, 6.5)]
    act = activation(rows)
    assert act["c1"] > act["c2"] > act["c0"]


def test_pick_pair_prefers_biggest_contrast_with_same_voice() -> None:
    rows = [_row(0, "mundane", 2.0, 4.0, 1), _row(1, "mundane", 5.0, 5.0, 1),
            _row(2, "angry", 12.0, 10.0, 3), _row(3, "excited", 9.0, 8.0),
            _row(4, "angry", 14.0, 11.0, 3, seconds=3.0)]  # curto demais
    same_voice = {"c0", "c1", "c3"}
    pair = pick_pair(rows, lambda a, b: 1.0 if {a["id"], b["id"]} <= same_voice else 0.0)
    assert pair is not None and (pair[0]["id"], pair[1]["id"]) == ("c0", "c3")


def test_pick_pair_none_without_contrast() -> None:
    rows = [_row(0, "mundane", 2.0, 4.0, 1), _row(1, "mundane", 3.0, 4.5, 1)]
    assert pick_pair(rows, lambda a, b: 1.0) is None
