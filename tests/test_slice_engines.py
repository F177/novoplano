from workers.slice_dub import align_lines, line_style, voxcpm_instruction


def test_voxcpm_instruction_combines_heard_emotion_and_delivery_note() -> None:
    text = voxcpm_instruction({"emotion": "angry", "intensity": 3}, "fast, outraged.")
    assert text == "natural spontaneous conversation, very angry, fast, outraged"
    assert voxcpm_instruction({"emotion": "mundane", "intensity": 2}, "") == (
        "natural spontaneous conversation")


def test_line_style_depends_on_engine() -> None:
    heard = {"emotion": "surprised", "intensity": 2}
    assert isinstance(line_style("chatterbox-v3", heard, ""), dict)
    assert "surprised" in line_style("voxcpm", heard, "")
    assert line_style("kitten", heard, "") is None


def _words(spec: list[tuple[str, float]]) -> list[tuple[str, float, float]]:
    return [(w, t, t + 0.3) for w, t in spec]


def test_align_lines_cuts_each_line_between_pauses() -> None:
    words = _words([("Quanto", 0.0), ("de", 0.3), ("dívida?", 0.6),
                    ("Uns", 2.0), ("vinte", 2.3), ("mil.", 2.6)])
    cuts = align_lines(["Quanto de dívida?", "Uns vinte mil."], words, total_s=3.5)
    assert cuts[0] is not None and cuts[1] is not None
    assert cuts[0][0] == 0.0 and abs(cuts[0][1] - 1.15) < 1e-9  # 0,9 + folga de 0,25
    assert abs(cuts[1][0] - 1.85) < 1e-9 and abs(cuts[1][1] - 3.15) < 1e-9


def test_align_lines_tolerates_asr_differences_and_flags_missing_lines() -> None:
    words = _words([("quanto", 0.0), ("de", 0.3), ("divida", 0.6),
                    ("vinte", 2.3), ("mil", 2.6)])
    cuts = align_lines(["Quanto de dívida?", "Hum.", "Uns vinte mil."], words, total_s=3.5)
    assert cuts[0] is not None and cuts[1] is None and cuts[2] is not None
    assert cuts[0][1] <= cuts[2][0]


def test_original_clip_pads_and_widens_short_lines() -> None:
    from workers.slice_dub import original_clip_bounds

    assert original_clip_bounds(2.0, 5.0, 60.0) == (1.9, 5.1)
    a, b = original_clip_bounds(10.0, 10.4, 60.0)
    assert abs((b - a) - 1.5) < 1e-9 and a < 10.0 and b > 10.4
    assert original_clip_bounds(0.1, 0.3, 60.0)[0] == 0.0


def test_kitten_voice_id_comes_from_the_recording_folder() -> None:
    from pathlib import Path

    from workers.slice_dub import kitten_voice_id

    assert kitten_voice_id(Path(".cache/voz_m2/ref_00.wav")) == "kitten_voz_m2"


def test_interjection_lines_are_recognized_without_punctuation() -> None:
    from scripts.remix import is_interjection

    inter = {"ugh", "oh my god", "uh-huh"}
    assert is_interjection("Ugh.", inter) and is_interjection("Oh my God!", inter)
    assert is_interjection("Uh-huh.", inter)
    assert not is_interjection("Ugh, call your dad.", inter)
