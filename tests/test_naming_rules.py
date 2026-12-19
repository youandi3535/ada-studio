"""이름 규칙 검사 — docs/CONVENTIONS.md 의 "이름" 절을 기계로 지킨다.

허용 목록(ALLOWED_*)은 규칙을 만들기 전부터 있던 이름이다. 새 이름을 더하지 말고, 고치면 목록에서 뺀다.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("ada", "agents", "api", "frontend", "orchestrator", "outputs", "pipelines", "tools", "tests")

# 하는 일을 말해 주지 않는 낱말, 만든 순서·판 번호
VAGUE_FILE = re.compile(
    r"(^|_)(utils?|helpers?|common|misc|stubs?|new|old|tmp)(_|$)|_v\d+$|(day|phase|step|stage)\d+|(^|_)g\d(_|$)"
)
VAGUE_DEF = re.compile(r"(^|_)g\d(_|$)|_v\d+$|(day|phase|step)_?\d+(_|$)", re.IGNORECASE)

ALLOWED_FILES = {
    "agents/handlers/common",  # NY 코드가 import 한다
    "outputs/architect/skeleton_helpers.py",
}
# 다른 파일에서 import 하는 밑줄 이름
ALLOWED_PRIVATE_IMPORTS = {
    "ada.core.logger._pii_mask",
    "agents.handlers._base._auto_register_from_module",
    "agents.handlers.tabular.output_extras._try_reload_model_and_data",
    "agents.handlers.tabular.preprocessor._transform_only",
    "agents.preprocessing_strategist._plan_to_insights",
    "agents.training_executor._leakage_split_bounds",
    "agents.training_executor._split_xy",
    "orchestrator.runner._get_redis",
    "outputs.pptx_rendering.pptx_designer._draw_chart_callout",
}


def _py_files() -> list[Path]:
    return [p for pkg in PACKAGES for p in sorted((ROOT / pkg).rglob("*.py")) if "__pycache__" not in p.parts]


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def test_file_and_folder_names_say_what_they_do():
    paths = set(_py_files())
    paths |= {d for p in paths for d in p.parents if d != ROOT and ROOT in d.parents}
    bad = {_rel(p) for p in paths if VAGUE_FILE.search(p.stem)} - ALLOWED_FILES
    assert not bad, f"하는 일이 안 보이는 파일·폴더 이름: {sorted(bad)}"


def test_agent_in_file_name_means_real_agent():
    """파일 이름에 agent 가 있으면 그 파일에 에이전트 클래스(BaseAgent 계열)가 있어야 한다."""
    bad = []
    for path in _py_files():
        if path.parts[len(ROOT.parts)] == "tests" or "agent" not in path.stem:
            continue
        classes = [n for n in ast.walk(_tree(path)) if isinstance(n, ast.ClassDef)]
        if not any(c.name.endswith("Agent") and c.bases for c in classes):
            bad.append(_rel(path))
    assert not bad, f"진짜 에이전트가 아닌데 이름에 agent 가 있음: {bad}"


def test_functions_and_classes_have_no_gate_or_version_numbers():
    """게이트 번호(g2_)·판 번호(_v2)·일정(day3) 대신 하는 일을 이름에 쓴다."""
    bad = []
    for path in _py_files():
        for node in ast.walk(_tree(path)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and VAGUE_DEF.search(node.name):
                if _rel(path).startswith("tests/handlers/tabular/"):
                    continue  # NY 영역 시험
                # g1·g2 는 NY 핸들러의 기능 이름(_auto_register_from_module 이 이 이름으로 찾는다)
                if node.name not in ("g1", "g2"):
                    bad.append(f"{_rel(path)}:{node.lineno} {node.name}")
    assert not bad, f"번호가 들어간 이름: {bad}"


def test_private_names_are_not_imported_by_other_files():
    """밑줄 이름은 그 파일 안에서만 쓴다. 다른 파일이 쓰면 밑줄을 뗀다(시험 파일은 예외)."""
    found = set()
    for path in _py_files():
        if _rel(path).startswith("tests/"):
            continue
        for node in ast.walk(_tree(path)):
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in PACKAGES:
                names = [a.name for a in node.names if a.name.startswith("_") and not a.name.startswith("__")]
                found |= {f"{node.module}.{n}" for n in names}
    assert found - ALLOWED_PRIVATE_IMPORTS == set(), "밑줄 이름을 다른 파일에서 import 함"
    assert ALLOWED_PRIVATE_IMPORTS - found == set(), "이제 쓰지 않는 허용 목록 — 지우세요"
