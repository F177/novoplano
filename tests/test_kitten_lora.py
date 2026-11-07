from workers.kitten_lora_dev import chunk_segments, overlaps


def test_short_segments_are_merged_up_to_the_limit() -> None:
    segs = [(0.0, 2.0, "a"), (2.1, 4.0, "b"), (4.2, 8.0, "c"), (8.1, 12.0, "d")]
    assert chunk_segments(segs) == [(0.0, 8.0, "a b c"), (8.1, 12.0, "d")]


def test_too_long_or_too_short_pieces_are_dropped() -> None:
    segs = [(0.0, 1.0, "oi"), (1.5, 13.0, "longo demais"), (13.5, 15.0, "fim")]
    assert chunk_segments(segs) == []


def test_overlaps() -> None:
    assert overlaps((0.0, 5.0), (4.0, 6.0))
    assert not overlaps((0.0, 5.0), (5.0, 6.0))
