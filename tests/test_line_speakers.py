from workers.line_speakers_dev import relabel


def test_relabel_names_groups_by_first_appearance() -> None:
    assert relabel([2, 2, 0, 2, 1], [0, 1, 2, 3, 4]) == [
        "SPEAKER_00", "SPEAKER_00", "SPEAKER_01", "SPEAKER_00", "SPEAKER_02"]
