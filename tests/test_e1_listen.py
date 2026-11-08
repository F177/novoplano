from scripts.e1_listen import build_pairs, summarize


def _clips() -> list[dict]:
    return [{"exp": exp, "locutor": k, "fala": f, "ref": ref, "wav": f"{exp}/{k}_{f}_{ref}.wav"}
            for exp in ("e1a", "e1b") for k in range(2) for f in ("a", "b")
            for ref in ("calmo", "emotivo")]


def test_build_pairs_one_per_group_with_random_sides() -> None:
    pairs = build_pairs(_clips(), seed=1)
    assert len(pairs) == 8 and sorted(p["i"] for p in pairs) == list(range(8))
    for p in pairs:
        assert set(p["lados"].values()) == {"calmo", "emotivo"}
        assert p["wav"]["1"].endswith(p["lados"]["1"] + ".wav")


def test_summarize_counts_wins_of_the_emotional_reference() -> None:
    pairs = build_pairs(_clips(), seed=1)
    labels = []
    for p in pairs:
        emo_side = "1" if p["lados"]["1"] == "emotivo" else "2"
        labels.append({"i": p["i"], "expressiva": emo_side,
                       "voz_felipe": {"1": "sim", "2": "sim"} if p["exp"] == "e1b" else None})
    out = summarize(pairs, labels)
    assert out["e1a"]["emotivo_vence"] == 4 and out["e1a"]["calmo_vence"] == 0
    assert out["e1b"]["voz_felipe_nos_emotivos"] == 1.0


def test_summarize_d_counts_quality_for_split_and_expressiveness_for_whole() -> None:
    from scripts.e1_listen import summarize_d

    clips = [{"exp": "e1d", "locutor": 0, "fala": f, "ref": ref, "wav": f"{f}_{ref}.wav"}
             for f in ("a", "b", "c") for ref in ("inteira", "separada")]
    pairs = build_pairs(clips, seed=2)
    labels = []
    for p in pairs:
        sep = "1" if p["lados"]["1"] == "separada" else "2"
        labels.append({"i": p["i"], "qualidade": sep, "expressiva": "empate"})
    out = summarize_d(pairs, labels)
    assert out["qualidade"]["separada_vence"] == 3 and out["expressiva"]["empates"] == 3
