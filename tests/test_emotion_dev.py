from workers.emotion_dev import parse_answer
from workers.slice_dub import heard_tag, heard_text


def test_parse_valid_answer_with_prose() -> None:
    raw = 'Sure. {"emotion": "Angry", "intensity": 3, "laugh": false, "why": "shouting"}'
    assert parse_answer(raw) == {"emotion": "angry", "intensity": 3, "laugh": False,
                                 "why": "shouting", "valid": True}


def test_parse_bad_answers_fall_back_to_mundane() -> None:
    assert parse_answer("no json")["emotion"] == "mundane"
    bad = parse_answer('{"emotion": "furious", "intensity": 9}')
    assert (bad["emotion"], bad["intensity"], bad["valid"]) == ("mundane", 3, False)


def test_heard_emotion_becomes_kitten_tags() -> None:
    assert heard_text("Sai daqui!", {"emotion": "angry", "laugh": False}) == "[angry] Sai daqui!"
    assert heard_text("Ok.", {"emotion": "mundane", "laugh": True}) == "<laugh> Ok."
    assert heard_tag({"emotion": "mundane"}) is None
