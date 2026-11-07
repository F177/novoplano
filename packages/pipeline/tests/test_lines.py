import pytest
from pydantic import ValidationError

from packages.pipeline.lines import Line, Word, build_lines, ends_sentence


def _line(**overrides: object) -> Line:
    fields: dict[str, object] = {
        "id": "l0000",
        "speaker": "A",
        "start": 1.0,
        "end": 2.5,
        "window_start": 0.8,
        "window_end": 3.0,
        "source_text": "Are you ready?",
    }
    fields.update(overrides)
    return Line(**fields)


def test_line_durations() -> None:
    line = _line()
    assert line.duration == pytest.approx(1.5)
    assert line.window_duration == pytest.approx(2.2)


def test_line_carries_words() -> None:
    words = (
        Word(text="Are", start=1.0, end=1.2, speaker="A", confidence=0.9),
        Word(text="you", start=1.2, end=1.4, speaker="A"),
    )
    line = _line(words=words)
    assert [w.text for w in line.words] == ["Are", "you"]
    assert line.words[1].confidence is None


def test_line_rejects_non_positive_duration() -> None:
    with pytest.raises(ValidationError):
        _line(start=2.0, end=2.0)


def test_line_rejects_window_that_does_not_contain_line() -> None:
    with pytest.raises(ValidationError):
        _line(window_start=1.2)
    with pytest.raises(ValidationError):
        _line(window_end=2.0)


def test_line_window_may_equal_line() -> None:
    line = _line(window_start=1.0, window_end=2.5)
    assert line.window_duration == line.duration


def test_line_is_immutable() -> None:
    line = _line()
    with pytest.raises(ValidationError):
        line.source_text = "changed"  # type: ignore[misc]



def _w(text: str, start: float, end: float, speaker: str) -> Word:
    return Word(text=text, start=start, end=end, speaker=speaker)


def _dialogue(gap: float) -> list[Word]:
    """A: "Are you ready?" / B: "Yes." / A: "Then let's go", com `gap` s entre turnos."""
    t = 0.5
    words = []
    for text, spk, dur in [("Are", "A", .2), ("you", "A", .2), ("ready?", "A", .4)]:
        words.append(_w(text, t, t + dur, spk))
        t += dur
    t += gap
    words.append(_w("Yes.", t, t + .3, "B"))
    t += .3 + gap
    for text, dur in [("Then", .2), ("let's", .2), ("go", .3)]:
        words.append(_w(text, t, t + dur, "A"))
        t += dur
    return words


def test_aba_dialogue_becomes_three_lines_with_yes_in_b() -> None:
    lines = build_lines(_dialogue(gap=0.0))
    assert [(ln.speaker, ln.source_text) for ln in lines] == [
        ("A", "Are you ready?"), ("B", "Yes."), ("A", "Then let's go")]


def test_short_line_is_never_merged() -> None:
    lines = build_lines(_dialogue(gap=0.0))
    assert lines[1].duration == pytest.approx(0.3)


def _seq(spec: str, t0: float = 0.0, dur: float = 0.2) -> list[Word]:
    """'A:I B:don't B:know.' → palavras seguidas de `dur` s."""
    out = []
    for i, tok in enumerate(spec.split()):
        spk, text = tok.split(":", 1)
        out.append(_w(text, t0 + i * dur, t0 + (i + 1) * dur, spk))
    return out


def test_short_speaker_flip_inside_a_sentence_is_absorbed() -> None:
    # Vídeo da dívida: a diarização deu "I" a outra pessoa no meio da frase.
    lines = build_lines(_seq("A:I B:don't B:even B:know B:how B:to B:pay."))
    assert [(ln.speaker, ln.source_text) for ln in lines] == [
        ("B", "I don't even know how to pay.")]
    assert {w.speaker for w in lines[0].words} == {"B"}


def test_short_flip_in_the_middle_goes_to_the_previous_speaker() -> None:
    lines = build_lines(_seq("A:so A:then A:wait B:what A:now A:we A:go."))
    assert [(ln.speaker, ln.source_text) for ln in lines] == [
        ("A", "so then wait what now we go.")]


def test_sentence_of_short_runs_goes_to_who_talks_longest() -> None:
    words = [_w("Here", 0.0, 0.2, "B"), _w("you", 0.2, 0.5, "A"), _w("go.", 0.5, 0.9, "A")]
    assert [(ln.speaker, ln.source_text) for ln in build_lines(words)] == [("A", "Here you go.")]


def test_long_speaker_change_without_punctuation_still_splits() -> None:
    # Fala rápida que o ASR devolveu sem pontuação: a troca longa continua cortando.
    lines = build_lines(_seq("A:she's A:paying A:for A:that B:what B:are B:you B:talking"))
    assert [(ln.speaker, ln.source_text) for ln in lines] == [
        ("A", "she's paying for that"), ("B", "what are you talking")]
    for ln in lines:
        assert {w.speaker for w in ln.words} == {ln.speaker}


def test_punctuated_interjection_stays_its_own_line() -> None:
    lines = build_lines(_seq("A:So A:I A:said. B:Yeah. A:And A:then A:left."))
    assert [(ln.speaker, ln.source_text) for ln in lines] == [
        ("A", "So I said."), ("B", "Yeah."), ("A", "And then left.")]


def test_same_speaker_splits_at_sentence_end() -> None:
    words = [_w("Hello.", 0, .4, "A"), _w("How", .5, .7, "A"), _w("are", .7, .8, "A"),
             _w("you?", .8, 1.0, "A")]
    assert [ln.source_text for ln in build_lines(words)] == ["Hello.", "How are you?"]


def test_windows_without_pause_equal_the_lines() -> None:
    lines = build_lines(_dialogue(gap=0.0))
    for ln in lines[1:]:
        assert ln.window_start == pytest.approx(ln.start)
    for ln in lines[:-1]:
        assert ln.window_end == pytest.approx(ln.end)


def test_windows_with_pause_take_the_neighbouring_silence() -> None:
    lines = build_lines(_dialogue(gap=0.6), audio_end=10.0)
    a1, b, a2 = lines
    assert a1.window_start == pytest.approx(0.0)
    assert a1.window_end == pytest.approx(b.start)
    assert (b.window_start, b.window_end) == (pytest.approx(a1.end), pytest.approx(a2.start))
    assert a2.window_start == pytest.approx(b.end)
    assert a2.window_end == pytest.approx(10.0)


def test_last_window_ends_at_line_without_audio_end() -> None:
    last = build_lines(_dialogue(gap=0.6))[-1]
    assert last.window_end == pytest.approx(last.end)


def test_overlapping_interjection_does_not_block_the_window() -> None:
    words = [_w("I", 0, .2, "A"), _w("was", .2, .4, "A"), _w("saying.", .4, 1.0, "A"),
             _w("Yeah.", .6, .8, "B"), _w("Next.", 2.0, 2.5, "A")]
    a1, yeah, a2 = build_lines(words)
    assert yeah.speaker == "B"
    # O "Yeah." de B começa por cima de A: não encurta a janela de A, que vai até "Next.".
    assert a1.window_end == pytest.approx(2.0)
    assert a2.window_start == pytest.approx(1.0)


def test_words_are_sorted_and_degenerate_times_are_fixed() -> None:
    words = [_w("go.", 1.0, 1.0, "A"), _w("Ok.", 0.0, 0.5, "B")]
    lines = build_lines(words)
    assert [ln.source_text for ln in lines] == ["Ok.", "go."]
    assert lines[1].end > lines[1].start


def test_empty_input() -> None:
    assert build_lines([]) == []


@pytest.mark.parametrize(("token", "expected"), [
    ("ready?", True), ("go!", True), ("done.", True), ('said."', True), ("wait…", True),
    ("Mr.", False), ("Dr.", False), ("U.S.", False), ("e.g.", False), ("3.5", False),
    ("ok", False), ("so,", False),
])
def test_ends_sentence(token: str, expected: bool) -> None:
    assert ends_sentence(token) is expected
