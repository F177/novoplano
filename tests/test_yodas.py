import json
from pathlib import Path

from workers.yodas_dev import (
    dialect_counts,
    keep_chunk,
    keep_video,
    merge_sentences,
    parse_text_line,
    select_style,
)

PROFILE = json.loads(Path("evals/languages/pt-BR.json").read_text(encoding="utf-8"))


def _seg(idx: int, start: float, end: float, text: str) -> dict:
    utt = f"Y1ICGrB07VI-{idx:05d}-{round(start * 100):08d}-{round(end * 100):08d}"
    return parse_text_line(f"{utt} {text}")


def test_parse_text_line() -> None:
    seg = _seg(1, 7.08, 10.70, "Lembrem-se de que eu assisto")
    assert seg == {"utt": "Y1ICGrB07VI-00001-00000708-00001070", "video": "Y1ICGrB07VI",
                   "idx": 1, "start": 7.08, "end": 10.7, "text": "Lembrem-se de que eu assisto"}
    assert parse_text_line("sem formato") is None


def test_contiguous_captions_merge_until_sentence_end() -> None:
    segs = [_seg(0, 2.78, 7.08, "E aqui está a análise."),
            _seg(1, 7.08, 10.70, "Lembrem-se que eu"),
            _seg(2, 10.70, 14.30, "assisto os primeiros episódios."),
            _seg(3, 20.0, 22.0, "Outra coisa.")]
    texts = [c["text"] for c in merge_sentences(segs)]
    assert texts == ["E aqui está a análise.", "Lembrem-se que eu assisto os primeiros episódios.",
                     "Outra coisa."]


def test_merge_stops_at_gap_and_max_duration() -> None:
    segs = [_seg(0, 0.0, 5.0, "um dois"), _seg(1, 5.0, 10.0, "três quatro"),
            _seg(2, 10.0, 14.0, "cinco seis")]
    chunks = merge_sentences(segs, max_s=12.0)
    assert [c["utts"] for c in chunks] == [[segs[0]["utt"], segs[1]["utt"]], [segs[2]["utt"]]]


def test_dialect_markers_keep_brazilian_and_drop_european() -> None:
    br = dialect_counts(["Você tá vendo, né? A gente tá fazendo o vídeo."], PROFILE)
    pt = dialect_counts(["Estou a fazer o vídeo no autocarro, estás a ver?"], PROFILE)
    assert keep_video(*br) and not keep_video(*pt)
    assert not keep_video(*dialect_counts(["O vídeo de hoje."], PROFILE))


def test_keep_chunk_drops_music_and_tiny_text() -> None:
    assert keep_chunk({"start": 0.0, "end": 4.0, "text": "isso aqui é muito bom"})
    assert not keep_chunk({"start": 0.0, "end": 4.0, "text": "[Música] isso aqui é bom"})
    assert not keep_chunk({"start": 0.0, "end": 4.0, "text": "oi gente"})
    assert not keep_chunk({"start": 0.0, "end": 1.0, "text": "isso aqui é muito bom"})


def test_select_style_balances_neutral_against_expressive() -> None:
    rows = ([{"emotion": "angry", "intensity": 3, "valid": True}] * 3
            + [{"emotion": "excited", "intensity": 1, "valid": True}] * 5
            + [{"emotion": "mundane", "intensity": 1, "valid": True}] * 10)
    picked = select_style(rows, neutral_ratio=1.0)
    assert sum(r["emotion"] == "angry" for r in picked) == 3
    assert sum(r["emotion"] == "mundane" for r in picked) == 3
    assert not any(r["emotion"] == "excited" for r in picked)


def test_select_style_caps_each_emotion() -> None:
    rows = ([{"emotion": "contemplative", "intensity": 2, "valid": True}] * 50
            + [{"emotion": "angry", "intensity": 3, "valid": True}] * 5
            + [{"emotion": "mundane", "intensity": 1, "valid": True}] * 100)
    picked = select_style(rows, neutral_ratio=0.5, max_per_emotion=10)
    assert sum(r["emotion"] == "contemplative" for r in picked) == 10
    assert sum(r["emotion"] == "angry" for r in picked) == 5
    assert sum(r["emotion"] == "mundane" for r in picked) == 7
