import json
from pathlib import Path

import pytest

from packages.pipeline.lines import Line
from packages.pipeline.script import (
    LineScript,
    ShortScript,
    TargetLanguage,
    build_messages,
    check_script,
    extract_json,
    extract_proper_nouns,
    hard_problems,
    parse_script,
    repair_messages,
    review,
    syllable_budget,
    syllable_counts,
)
from packages.ptbr.syllables import count_syllables

LANGS = Path(__file__).resolve().parents[3] / "evals" / "languages"
PT = TargetLanguage.from_profile(json.loads((LANGS / "pt-BR.json").read_text(encoding="utf-8")))
EN_PROFANITY = json.loads((LANGS / "en.json").read_text(encoding="utf-8"))["palavroes"]


def _line(i: int, text: str, start: float = 0.0, dur: float = 1.0) -> Line:
    return Line(id=f"l{i:04d}", speaker="A", start=start, end=start + dur,
                window_start=start, window_end=start + dur + 0.5, source_text=text)


def _script(*rows: tuple[str, str, str, str]) -> ShortScript:
    return ShortScript(lines=tuple(LineScript(id=i, short=s, normal=n, loose=lo)
                                   for i, s, n, lo in rows))


def _raw(script: ShortScript) -> str:
    return script.model_dump_json()


LINES = [_line(0, "What are you talking about?"), _line(1, "Call Buda Baker now.", 2.0)]


def test_profile_loads_as_data() -> None:
    assert PT.code == "pt-BR" and PT.prompt_rules and PT.syllables_per_second > 0


def test_messages_carry_every_line_budget_and_names() -> None:
    msgs = build_messages(LINES, ["Buda Baker"], PT)
    assert msgs[0]["role"] == "system" and PT.name in msgs[0]["content"]
    assert all(rule in msgs[0]["content"] for rule in PT.prompt_rules)
    payload = json.loads(msgs[1]["content"])
    assert [ln["id"] for ln in payload["lines"]] == ["l0000", "l0001"]
    assert payload["lines"][0]["max_syllables"] == syllable_budget(LINES[0], 6.0) == 9
    assert payload["proper_nouns"] == ["Buda Baker"]


def test_partial_first_word_marks_only_the_first_line() -> None:
    plain = json.loads(build_messages(LINES, [], PT)[1]["content"])["lines"]
    cut = json.loads(build_messages(LINES, [], PT, partial_first_word=True)[1]["content"])["lines"]
    assert all("starts_mid_word" not in ln for ln in plain)
    assert cut[0]["starts_mid_word"] is True and "starts_mid_word" not in cut[1]


def test_extract_json_strips_fences_and_prose() -> None:
    assert extract_json('Claro!\n```json\n{"lines": []}\n```') == {"lines": []}
    with pytest.raises(ValueError):
        extract_json("sem json aqui")


GOOD = _script(("l0000", "Que papo é esse?", "Do que cê tá falando?", "Que porra de papo é esse?"),
               ("l0001", "Liga pro Buda Baker.", "Liga pro Buda Baker agora.",
                "Liga agora pro Buda Baker."))


def test_valid_script_passes() -> None:
    script, problems = review(_raw(GOOD), LINES, ["Buda Baker"], PT, EN_PROFANITY)
    assert script == GOOD and problems == []


@pytest.mark.parametrize("raw", [
    "não é json",
    json.dumps({"lines": [{"id": "l0000", "short": "", "normal": "a", "loose": "b"}]}),
    json.dumps({"lines": [{"id": "l0000", "short": "a", "normal": "b", "loose": "c",
                           "extra": 1}]}),
])
def test_malformed_answers_are_rejected(raw: str) -> None:
    script, problems = parse_script(raw, LINES)
    assert script is None and problems[0].kind == "json"


def test_missing_extra_or_reordered_lines_are_rejected() -> None:
    a, b = GOOD.lines
    for lines in [(a,), (b, a), (a, b, LineScript(id="l9999", short="x", normal="y", loose="z"))]:
        script, problems = parse_script(_raw(ShortScript(lines=lines)), LINES)
        assert script is None and problems[0].kind == "falas"


@pytest.mark.parametrize(("text", "kind"), [
    ("Do que cê tá 显而易见?", "caractere"),
    ("Do que estás a falar?", "forma"),
    ("Eu estou a fazer isso.", "forma"),
    ("Do que vc tá falando?", "forma"),
    ("Pq cê tá falando isso?", "forma"),
])
def test_forbidden_content_is_flagged(text: str, kind: str) -> None:
    script = _script(("l0000", text, "Do que cê tá falando?", "Que papo é esse?"))
    problems = check_script(script, LINES[:1], [], PT, EN_PROFANITY)
    assert {p.kind for p in problems} == {kind}


def test_spoken_brazilian_forms_are_not_flagged() -> None:
    script = _script(("l0000", "Cê tá doido?", "Você tá falando do quê?", "Que que cê tá falando?"))
    assert check_script(script, LINES[:1], [], PT, EN_PROFANITY) == []


def test_proper_noun_must_survive_in_every_variant_ignoring_accents() -> None:
    lines = [_line(0, "Welcome to America, guys.")]
    ok = _script(("l0000", "Bem-vindos à América.", "Bem-vindos à América, galera.",
                  "Galera, bem-vindos à América."))
    bad = _script(("l0000", "Bem-vindos aos EUA.", "Bem-vindos à América, galera.",
                   "Galera, bem-vindos."))
    assert check_script(ok, lines, ["America"], PT, EN_PROFANITY) == []
    assert [p.detail.split()[0] for p in check_script(bad, lines, ["America"], PT,
                                                      EN_PROFANITY)] == ["short", "loose"]


PROFANITY = [
    ("This is bullshit.", "Isso é palhaçada.", "Isso é uma merda."),
    ("What the fuck?", "Que isso?", "Que porra é essa?"),
    ("Shut the fuck up.", "Fica quieto.", "Cala a porra da boca."),
    ("He's an asshole.", "Ele é chato.", "Ele é um babaca."),
    ("Holy shit, look at that.", "Nossa, olha isso.", "Puta merda, olha isso."),
    ("You little bitch.", "Seu chato.", "Seu filho da puta."),
    ("I don't give a shit.", "Não ligo.", "Tô cagando, foda-se."),
    ("Motherfucker took my car.", "O cara levou meu carro.", "O filho da puta levou meu carro."),
    ("Fuck this game.", "Que jogo ruim.", "Foda-se esse jogo."),
    ("Get the fuck out.", "Sai daqui.", "Vai se foder, sai daqui."),
]


@pytest.mark.parametrize(("source", "softened", "faithful"), PROFANITY)
def test_ten_profanity_lines_softening_is_caught(source: str, softened: str,
                                                 faithful: str) -> None:
    lines = [_line(0, source)]
    soft = _script(("l0000", softened, faithful, faithful))
    kept = _script(("l0000", faithful, faithful, faithful))
    assert [p.kind for p in check_script(soft, lines, [], PT, EN_PROFANITY)] == ["palavrao"]
    assert check_script(kept, lines, [], PT, EN_PROFANITY) == []


def test_mild_source_words_do_not_demand_profanity() -> None:
    lines = [_line(0, "Damn, that's crazy.")]
    script = _script(("l0000", "Nossa, que doideira.", "Caramba, que loucura.", "Nossa, doideira."))
    assert check_script(script, lines, [], PT, EN_PROFANITY) == []


def test_repair_keeps_history_and_lists_problems() -> None:
    msgs = build_messages(LINES, [], PT)
    script = _script(("l0000", "Do que vc tá falando?", "a", "b"), ("l0001", "c", "d", "e"))
    _, problems = review(_raw(script), LINES, [], PT, EN_PROFANITY)
    fixed = repair_messages(msgs, "RAW", problems)
    assert fixed[:2] == msgs and fixed[2] == {"role": "assistant", "content": "RAW"}
    assert "vc" in fixed[3]["content"]


def test_proper_noun_heuristic() -> None:
    lines = [_line(0, "I talked to Buda Baker yesterday, and Manning said no."),
             _line(1, "Mr. Smith is here. Yeah, I'm sure. Hurts has time.")]
    assert extract_proper_nouns(lines) == ["Buda Baker", "Manning", "Smith"]


def test_syllable_counts_use_the_target_counter() -> None:
    counts = syllable_counts(GOOD, count_syllables)
    assert counts["l0000"]["normal"] == count_syllables("Do que cê tá falando?")
    assert set(counts["l0001"]) == {"short", "normal", "loose"}


def test_possessives_and_common_capitalized_words_are_not_names() -> None:
    lines = [_line(0, "That was Sean's car, no. Everyone's here, so God's plan.")]
    assert extract_proper_nouns(lines) == ["Sean"]


def test_name_problems_are_warnings_but_profanity_is_hard() -> None:
    lines = [_line(0, "Sean said this is bullshit.")]
    script = _script(("l0000", "Ele disse que é palhaçada.", "O Sean disse que é uma merda.",
                      "O Sean falou que é uma merda."))
    problems = check_script(script, lines, ["Sean"], PT, EN_PROFANITY)
    assert {p.kind for p in problems} == {"nome", "palavrao"}
    assert {p.kind for p in hard_problems(problems)} == {"palavrao"}
