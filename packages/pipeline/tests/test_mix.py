import numpy as np
import pytest

from packages.pipeline.mix import (
    apply_eq,
    average_spectrum_db,
    band_shares,
    eq_curve,
    fade,
    is_phone,
    nonverbal_spans,
    phone_filter,
)

SR = 16000


def _tones(freqs: list[float], seconds: float = 1.0) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return sum(np.sin(2 * np.pi * f * t) for f in freqs).astype(np.float32) / len(freqs)


def test_voice_in_the_room_is_not_phone_but_band_limited_voice_is() -> None:
    room = _tones([120, 220, 900, 2500])
    phone = _tones([600, 1200, 2500])
    assert not is_phone(room, SR) and is_phone(phone, SR)
    assert not is_phone(phone[: SR // 10], SR)  # curto demais para decidir


def test_phone_filter_removes_bass_and_keeps_level() -> None:
    x = _tones([100, 1000])
    y = phone_filter(x, SR)
    low, _ = band_shares(y, SR)
    assert low < 0.05
    assert np.sqrt(np.mean(y ** 2)) == pytest.approx(np.sqrt(np.mean(x ** 2)), rel=0.05)


def test_eq_moves_source_towards_target_spectrum() -> None:
    from scipy import signal

    rng = np.random.default_rng(0)
    bright = rng.standard_normal(SR * 2).astype(np.float32)
    dark = signal.sosfilt(signal.butter(2, 1500, fs=SR, output="sos"), bright).astype(np.float32)
    curve = eq_curve(average_spectrum_db(bright, SR), average_spectrum_db(dark, SR), SR)
    assert np.max(np.abs(curve)) <= 12.0
    y = apply_eq(bright, SR, curve)
    assert len(y) == len(bright)
    _, high_before = band_shares(bright, SR)
    _, high_after = band_shares(y, SR)
    _, high_target = band_shares(dark, SR)
    assert high_target < high_after < high_before


def test_nonverbal_spans_skip_words_and_keep_short_sounds() -> None:
    x = np.zeros(SR * 4, dtype=np.float32)
    x[SR // 2: SR] = _tones([300], 0.5)            # palavra
    x[int(2.0 * SR): int(2.4 * SR)] = _tones([500], 0.4)  # risada curta, sem palavra
    x[int(3.0 * SR): int(3.05 * SR)] = 0.5         # estalo curto demais
    spans = nonverbal_spans(x, SR, words=[(0.5, 1.0)])
    assert len(spans) == 1 and spans[0][0] == pytest.approx(2.0, abs=0.02)
    assert spans[0][1] == pytest.approx(2.4, abs=0.02)


def test_fade_ramps_the_edges() -> None:
    y = fade(np.ones(SR, dtype=np.float32), SR)
    assert y[0] == 0.0 and y[-1] == 0.0 and y[SR // 2] == 1.0
