"""건너뛴 시험이 실패로 바뀌는지 — 시험 안·꾸밈표·파일 전체로 건너뛴 것과, 돌리지 않고 '아는 문제'로 적은 것 모두."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
INSIDE = "import pytest\ndef test_one():\n    pytest.importorskip('no_such_tool')\n"
MARKED = "import pytest\n@pytest.mark.skip(reason='later')\ndef test_one():\n    pass\n"
WHOLE_FILE = "import pytest\npytest.importorskip('no_such_tool')\ndef test_one():\n    pass\n"
NOT_RUN = "import pytest\n@pytest.mark.xfail(run=False)\ndef test_one():\n    pass\n"
GIVEN_UP = "import pytest\ndef test_one():\n    pytest.xfail('later')\n"
KNOWN_BREAK = "import pytest\n@pytest.mark.xfail(strict=True)\ndef test_one():\n    assert False\n"


def _run_tests(folder: Path, code: str) -> subprocess.CompletedProcess:
    place = folder / "test_sample.py"
    place.write_text(code, encoding="utf-8")
    command = [sys.executable, "-X", "utf8", "-m", "pytest", "-q", "-p", "tests.fail_skipped_tests", str(place)]
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=False)


@pytest.mark.parametrize("code", [INSIDE, MARKED, WHOLE_FILE, NOT_RUN, GIVEN_UP])
def test_a_skipped_test_fails(tmp_path, code):
    done = _run_tests(tmp_path, code)
    assert done.returncode != 0
    assert "건너뛴 시험은 실패로 본다" in done.stdout
    assert "skipped" not in done.stdout.splitlines()[-1]


def test_a_known_break_is_not_a_skip(tmp_path):
    assert _run_tests(tmp_path, KNOWN_BREAK).returncode == 0
