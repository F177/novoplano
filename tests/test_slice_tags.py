import pytest

from workers.slice_dub import chatterbox_style, delivery_to_tags, tag_text


@pytest.mark.parametrize(("note", "tag"), [
    ("Irritado, cobrando resposta.", "[angry]"),
    ("Surpresa, incrédulo.", "[surprised]"),
    ("Animado e rápido.", "[excited]"),
    ("Inseguro, hesitante, tentando lembrar.", "[nervous]"),
    ("Tom de quem desistiu, desesperado.", "[sad]"),
    ("Firme, imperativo.", "[stern]"),
    ("Reflexivo, calmo.", "[contemplative]"),
    ("Neutro.", None),
    ("", None),
])
def test_delivery_note_maps_to_kitten_emotion(note: str, tag: str | None) -> None:
    assert delivery_to_tags(note)[0] == tag


def test_laughing_note_adds_laugh_event() -> None:
    assert tag_text("Que isso!", "Rindo, divertido.") == "[joyful] <laugh> Que isso!"
    assert tag_text("Tá bom.", "Neutro.") == "Tá bom."


@pytest.mark.parametrize(("note", "tag"), [
    ("unsure, hesitant", "[nervous]"),
    ("serious, warning", "[stern]"),
    ("skeptical, judging", "[stern]"),
    ("annoyed, frustrated", "[angry]"),
    ("direct, questioning", None),
])
def test_english_delivery_notes(note: str, tag: str | None) -> None:
    assert delivery_to_tags(note)[0] == tag


def test_substrings_inside_words_do_not_match() -> None:
    assert delivery_to_tags("neutral, confirming")[0] is None
    assert delivery_to_tags("disbelieving")[0] == "[surprised]"


def test_chatterbox_style_follows_heard_intensity() -> None:
    base = chatterbox_style(None)
    assert chatterbox_style({"emotion": "mundane", "intensity": 3}) == base
    mild = chatterbox_style({"emotion": "angry", "intensity": 1})
    strong = chatterbox_style({"emotion": "angry", "intensity": 3})
    assert base["exaggeration"] < mild["exaggeration"] < strong["exaggeration"]
    assert strong["cfg_weight"] < base["cfg_weight"]


def test_chatterbox_style_keeps_calm_emotions_low() -> None:
    calm = chatterbox_style({"emotion": "sad", "intensity": 3})
    assert calm["exaggeration"] <= chatterbox_style(None)["exaggeration"]
