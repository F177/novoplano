import pytest

from packages.pipeline.timing import MAX_STRETCH, plan_line


def test_normal_fits_at_its_own_start() -> None:
    p = plan_line(2.0, 1.5, 5.0, {"normal": 2.5, "short": 1.5})
    assert (p.variant, p.start, p.stretch, p.fits) == ("normal", 2.0, 1.0, True)


def test_never_starts_early_even_with_silence_before() -> None:
    # Regra de 2026-11-07: começa no início original; acelera em vez de entrar no silêncio.
    p = plan_line(2.0, 1.0, 4.5, {"normal": 2.75})
    assert p.start == 2.0 and p.stretch == pytest.approx(1.1) and p.fits


def test_short_line_ends_early_without_slowing_down() -> None:
    p = plan_line(2.0, 1.0, 6.0, {"normal": 1.0})
    assert (p.start, p.stretch, p.fits) == (2.0, 1.0, True)


def test_overflow_also_starts_at_the_original_start() -> None:
    p = plan_line(2.0, 0.0, 3.0, {"normal": 2.0})
    assert p.start == 2.0 and p.overflow_s == pytest.approx(2.0 / MAX_STRETCH - 1.0)


def test_stretches_up_to_the_limit() -> None:
    p = plan_line(2.0, 2.0, 4.0, {"normal": 2.2, "short": 1.0})
    assert p.variant == "normal" and p.stretch == pytest.approx(1.1) and p.fits


def test_falls_back_to_short_variant() -> None:
    p = plan_line(2.0, 2.0, 4.0, {"normal": 2.5, "short": 2.1})
    assert p.variant == "short" and p.stretch == pytest.approx(1.05)


def test_overflow_is_measured_never_cut() -> None:
    p = plan_line(2.0, 2.0, 3.0, {"normal": 2.5, "short": 1.68})
    assert p.variant == "short" and p.stretch == MAX_STRETCH
    assert p.overflow_s == pytest.approx(1.68 / MAX_STRETCH - 1.0) and not p.fits


def test_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        plan_line(5.0, 1.0, 4.0, {"normal": 1.0})
    with pytest.raises(ValueError):
        plan_line(2.0, 1.0, 4.0, {"loose": 1.0})
