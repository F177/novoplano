import pytest

from scripts.speakers import corrected_words, initial_labels, label_record, validate_labels


def _words(speakers: list[str]) -> list[dict]:
    return [{"text": f"w{i}", "start": i * 0.5, "end": i * 0.5 + 0.3, "speaker": s}
            for i, s in enumerate(speakers)]


def test_initial_labels_follow_order_of_appearance() -> None:
    words = _words(["SPEAKER_01", "SPEAKER_01", "SPEAKER_00", "SPEAKER_01", "SPEAKER_02"])
    assert initial_labels(words) == ["L1", "L1", "L2", "L1", "L3"]


@pytest.mark.parametrize("labels", [["L1"], ["L1", "L6"], ["L1", "x"], "L1L2", ["L1", None]])
def test_invalid_labels_are_rejected(labels: object) -> None:
    with pytest.raises(ValueError):
        validate_labels(labels, 2)


def test_label_record_counts_corrections_against_diarization() -> None:
    words = _words(["SPEAKER_00", "SPEAKER_00", "SPEAKER_00"])
    rec = label_record("s1", words, ["L1", "L2", "L2"], done=True)
    assert (rec["locutores"], rec["locutores_diarizacao"], rec["palavras_corrigidas"]) == (2, 1, 2)
    assert rec["palavras"][1] == {"text": "w1", "start": 0.5, "end": 0.8,
                                  "diarizacao": "SPEAKER_00", "locutor": "L2"}


def test_corrected_words_replace_speaker_and_keep_times() -> None:
    words = _words(["SPEAKER_00", "SPEAKER_00"])
    rec = label_record("s1", words, ["L1", "L2"], done=False)
    out = corrected_words({"short": "s1", "words": words, "meta": {"asr": "x"}}, rec)
    assert [w["speaker"] for w in out["words"]] == ["SPEAKER_00", "SPEAKER_01"]
    assert out["words"][1]["start"] == 0.5 and out["meta"]["diarization"] == "humano"


def test_corrected_words_refuse_mismatched_asr() -> None:
    rec = label_record("s1", _words(["SPEAKER_00"]), ["L1"], done=False)
    with pytest.raises(ValueError):
        corrected_words({"short": "s1", "words": _words(["SPEAKER_00"] * 2)}, rec)
