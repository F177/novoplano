import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from workers.__main__ import SMOKES, build_parser, main

ROOT = Path(__file__).resolve().parents[1]


def test_every_setup_venv_has_a_smoke() -> None:
    script = (ROOT / "scripts" / "pod_setup.sh").read_text(encoding="utf-8")
    for venv in SMOKES:
        assert f"setup_{venv.replace('-', '_')}()" in script
        assert f"smoke {venv}" in script


def test_unknown_venv_is_rejected() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["smoke", "gpu"])


def test_asr_smoke_requires_audio() -> None:
    with pytest.raises(SystemExit, match="--audio"):
        main(["smoke", "asr"])


def test_help_runs_without_gpu_libraries() -> None:
    result = subprocess.run([sys.executable, "-m", "workers", "--help"], cwd=ROOT,
                            capture_output=True, text=True, check=True)
    assert "smoke" in result.stdout


BASH = shutil.which("bash")


@pytest.mark.skipif(BASH is None, reason="sem bash")
def test_pod_setup_is_valid_bash() -> None:
    assert BASH is not None
    subprocess.run([BASH, "-n", "scripts/pod_setup.sh"], cwd=ROOT, check=True)
