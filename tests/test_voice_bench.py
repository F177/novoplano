import pytest

from scripts.voice_bench import build_items, summarize, voice_of

NAMES = [f"{e}__{v}__{i:02d}.wav" for e, v in [("kokoro", "pf_dora"), ("qwen", "ryan")]
         for i in range(3)] + ["lixo.txt"]


def test_items_group_by_line_and_shuffle_reproducibly() -> None:
    items = build_items(NAMES, seed=1)
    assert [it["fala"] for it in items] == [0, 1, 2]
    assert all(len(it["clipes"]) == 2 for it in items)
    assert build_items(NAMES, seed=1) == items


def test_voice_of() -> None:
    assert voice_of("kitten__portuguese-expressivo__07.wav") == "kitten/portuguese-expressivo"
    with pytest.raises(ValueError):
        voice_of("lixo.wav")


def test_summary_keeps_last_note_per_clip_and_sorts() -> None:
    records = [{"clipe": "qwen__ryan__00.wav", "nota": 5},
               {"clipe": "qwen__ryan__00.wav", "nota": 1},
               {"clipe": "kokoro__pf_dora__00.wav", "nota": 4},
               {"clipe": "kokoro__pf_dora__01.wav", "nota": 2}]
    assert summarize(records) == [("kokoro/pf_dora", 3.0, 2), ("qwen/ryan", 1.0, 1)]
