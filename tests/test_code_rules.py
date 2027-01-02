"""코드 기준 검사 — docs/CONVENTIONS.md 를 기계로 지킨다. 찾는 방법은 code_rule_finders.py 에 있다.

old_rule_breaks.json 에는 기준을 정하기 전부터 어긋나 있던 것만 적혀 있다. 새 줄을 더하거나 수를 올리지 않는다.
고치면 그 줄을 지우고, 이름 그대로 다른 파일로 옮겼으면 그 줄의 경로만 바꾼다.
"""

from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path

import pytest

from tests import code_rule_finders as finders

OLD_BREAKS = Path(__file__).with_name("old_rule_breaks.json")
LENGTH_RULES = ("long_files", "long_functions")  # 목록의 수가 넘으면 안 되는 줄 수인 규칙
RULES = {
    "one_word_functions": (
        finders.find_one_word_functions,
        "함수 이름은 '무엇을 어떻게 하는지' 두 낱말 이상으로 짓는다",
    ),
    "long_functions": (finders.find_long_functions, f"{finders.LONGEST_FUNCTION}줄이 넘는 함수는 하는 일별로 나눈다"),
    "long_files": (finders.find_long_files, f"{finders.LONGEST_FILE}줄이 넘는 파일은 하는 일별로 나눈다"),
    "long_lines": (
        finders.find_long_lines,
        f"화면 파일의 한 줄이 {finders.LONGEST_LINE}칸(한글은 두 칸)을 넘는다. 한 줄에 한 가지 일만 적는다",
    ),
    "wrong_way_imports": (
        finders.find_wrong_way_imports,
        "기준 1절 표의 아랫줄 폴더를 가져다 쓴다. 함께 쓰는 것을 윗줄 폴더로 옮긴다",
    ),
    "circular_imports": (finders.find_circular_imports, "두 파일이 서로를 가져다 쓴다. 함께 쓰는 것을 따로 뺀다"),
    "swallowed_errors": (finders.find_swallowed_errors, "오류를 흔적 없이 삼킨다. 기록하거나 다시 던진다"),
    "duplicate_functions": (finders.find_duplicate_functions, "거의 같은 함수가 둘이다. 하나로 합친다"),
    "unused_names": (finders.find_unused_names, "아무도 쓰지 않는다. 지운다"),
}


def _read_old_breaks() -> dict[str, dict[str, int]]:
    return json.loads(OLD_BREAKS.read_text(encoding="utf-8"))


@pytest.mark.parametrize("rule", RULES)
def test_new_code_keeps_the_rule(rule):
    find, advice = RULES[rule]
    old, found = _read_old_breaks()[rule], find()
    new = {place: n for place, n in found.items() if n > old.get(place, 0)}
    assert not new, f"{advice}: {new}"
    gone = [place for place, n in old.items() if found.get(place, 0) < (1 if rule in LENGTH_RULES else n)]
    assert not gone, f"고쳐졌거나 옮겨졌다. {OLD_BREAKS.name} 에서 지우거나 경로를 바꾼다: {gone}"


def test_long_line_is_found_in_every_kind_of_screen_file(tmp_path):
    folder = tmp_path / "frontend"
    folder.mkdir()
    for kind in finders.SCREEN_FILES:
        (folder / f"wide{kind}").write_text("짧은 줄\n" + "가" * 61 + "\n" + "a" * 121 + "\n", encoding="utf-8")
        (folder / f"fits{kind}").write_text("가" * 60 + "\n" + "a" * 120 + "\n", encoding="utf-8")
    assert finders.find_long_lines(folder) == {f"frontend/wide{kind}": 2 for kind in finders.SCREEN_FILES}


def test_error_raised_only_sometimes_still_needs_a_trace(monkeypatch):
    sometimes = "try:\n    go()\nexcept Exception:\n    if last:\n        raise\n"
    files = {
        "빠짐.py": sometimes,
        "기록함.py": sometimes + "    log.info('again')\n",
        "늘 던짐.py": "try:\n    go()\nexcept Exception:\n    undo()\n    raise\n",
    }
    monkeypatch.setattr(finders, "_read_trees", lambda: {name: ast.parse(text) for name, text in files.items()})
    assert finders.find_swallowed_errors() == {"빠짐.py": 1}


def test_old_breaks_only_shrink():
    """main 에 있는 목록과 견준다."""
    place = f"origin/main:tests/{OLD_BREAKS.name}"
    shown = subprocess.run(["git", "show", place], cwd=finders.ROOT, capture_output=True, text=True, check=False)
    assert shown.returncode == 0, f"견줄 main 의 목록을 못 읽었다. git fetch origin main 을 먼저 한다: {shown.stderr}"
    before, now = json.loads(shown.stdout), _read_old_breaks()
    for rule, old in before.items():
        count = len if rule in LENGTH_RULES else lambda breaks: sum(breaks.values())
        assert count(now[rule]) <= count(old), f"{rule}: 옛 위반이 {count(old)}개에서 {count(now[rule])}개로 늘었다"
        raised = [p for p, n in now[rule].items() if n > old.get(p, n)]
        assert not raised, f"{rule}: 목록의 수를 올렸다: {raised}"
