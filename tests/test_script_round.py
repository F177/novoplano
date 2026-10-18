from pathlib import Path

from scripts.script_round import PARTIAL_FIRST_WORD_S, lines_record, load_env, safe_id
from workers.transcribe_dev import _fill_gaps


def _words(first_start: float) -> dict:
    return {"short": "x", "audio_seconds": 5.0, "words": [
        {"text": "ing", "start": first_start, "end": first_start + .2, "speaker": "S0"},
        {"text": "now.", "start": .5, "end": .8, "speaker": "S0"},
        {"text": "Call", "start": 1.0, "end": 1.2, "speaker": "S1"},
        {"text": "Buda", "start": 1.2, "end": 1.4, "speaker": "S1"},
        {"text": "Baker.", "start": 1.4, "end": 1.8, "speaker": "S1"},
    ]}


def test_lines_record_builds_lines_names_and_cut_flag() -> None:
    rec = lines_record(_words(0.0))
    assert [ln["source_text"] for ln in rec["lines"]] == ["ing now.", "Call Buda Baker."]
    assert rec["lines"][-1]["window_end"] == 5.0
    assert rec["proper_nouns"] == ["Buda Baker"]
    assert rec["partial_first_word"] is True
    assert lines_record(_words(PARTIAL_FIRST_WORD_S + .2))["partial_first_word"] is False


def test_fill_gaps_inherits_time_and_speaker() -> None:
    words = _fill_gaps([{"word": "I", "start": 0.0, "end": 0.1, "speaker": "S0"},
                        {"word": "20"},
                        {"word": "go", "start": 0.6, "end": 0.9}])
    assert (words[1]["start"], words[1]["end"]) == (0.1, 0.6)
    assert [w["speaker"] for w in words] == ["S0", "S0", "S0"]


def test_safe_id_and_env_loading(tmp_path: Path, monkeypatch) -> None:
    assert safe_id("ab-C_9/x") == "ab-C_9_x"
    env = tmp_path / ".env"
    env.write_text("# comentario\nPOD_X=/workspace/a\nVAZIO=\n", encoding="utf-8")
    monkeypatch.delenv("POD_X", raising=False)
    load_env(env)
    import os
    assert os.environ["POD_X"] == "/workspace/a" and "VAZIO" not in os.environ
