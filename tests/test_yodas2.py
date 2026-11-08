from workers.yodas2_dev import sentences_from_words


def _w(text: str, start: float, dur: float = 0.3) -> tuple[str, float, float]:
    return (text, start, start + dur)


def test_sentences_close_at_punctuation_and_long_pauses() -> None:
    words = [_w("Olha", 0.0), _w("isso", 0.4), _w("aqui", 0.8), _w("agora.", 1.2),
             _w("Depois", 1.8), _w("eu", 2.2), _w("explico", 2.6), _w("tudo", 3.0),
             _w("de", 5.0), _w("novo", 5.4), _w("amanhã", 5.8), _w("cedo.", 6.2)]
    out = sentences_from_words(words, min_s=1.0)
    assert [t for _, _, t in out] == ["Olha isso aqui agora.", "Depois eu explico tudo",
                                      "de novo amanhã cedo."]


def test_sentences_respect_length_limits() -> None:
    short = [_w("Oi.", 0.0)]
    assert sentences_from_words(short) == []
    long = [_w(f"p{i}", i * 0.5) for i in range(40)]
    assert all(b - a <= 12.0 for a, b, _ in sentences_from_words(long))
