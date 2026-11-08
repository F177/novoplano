import json
from pathlib import Path

from workers.atuacao_dev import choose, load_bank, zscores


def test_zscores_center_and_scale() -> None:
    z = zscores([1.0, 2.0, 3.0])
    assert abs(sum(z)) < 1e-9 and z[0] < z[1] < z[2]
    assert zscores([5.0]) == [0.0]


def _row(i: int, video: str, f0: float, tom: float, sec: float = 6.0) -> dict:
    return {"id": f"{video}_{i}", "video": video, "segundos": sec, "f0_mediano": f0,
            "tom_semitons": tom, "energia_db_std": 5.0, "valid": True, "wav": "x.wav"}


def test_bank_splits_gender_by_video_and_choose_matches_activation(tmp_path: Path) -> None:
    rows = ([_row(i, "homem", 120 if i < 3 else 230, 4 + i) for i in range(4)]  # gamer gritando
            + [_row(i, "mulher", 220, 6 + i) for i in range(4)]
            + [_row(9, "homem", 120, 30, sec=2.0)])  # curto demais
    manifest = tmp_path / "m.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    bank = load_bank(manifest)
    assert {c["video"] for c in bank["m"]} == {"homem"} and len(bank["m"]) == 4
    assert {c["video"] for c in bank["f"]} == {"mulher"}
    hot = choose(bank["m"], 2.0, avoid=set())
    assert hot["tom_semitons"] == max(c["tom_semitons"] for c in bank["m"])
    assert choose(bank["m"], 2.0, avoid={hot["id"]})["id"] != hot["id"]


def test_critic_prefers_clear_portuguese_close_to_reference_energy() -> None:
    from workers.atuacao_dev import critic_score

    good = critic_score(cer=0.02, p_pt=0.99, act=5.0, act_ref=5.2)
    accent = critic_score(cer=0.02, p_pt=0.60, act=5.0, act_ref=5.2)
    mumbled = critic_score(cer=0.30, p_pt=0.99, act=5.0, act_ref=5.2)
    flat = critic_score(cer=0.02, p_pt=0.99, act=3.0, act_ref=5.2)
    assert good < flat < accent and good < mumbled
