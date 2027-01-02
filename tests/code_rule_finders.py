"""코드 기준(docs/CONVENTIONS.md)에 어긋난 곳을 찾는 함수들. 쓰는 곳은 tests/test_code_rules.py.

찾은 것은 모두 {자리: 수} 로 돌려준다. 수는 길이 규칙에서는 줄 수, 나머지에서는 그 자리에서 어긋난 횟수다.
"""

from __future__ import annotations

import ast
import re
import unicodedata
from collections import Counter
from collections.abc import Iterator
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]

# 폴더마다 가져다 써도 되는 폴더 (docs/CONVENTIONS.md 1절)
MAY_IMPORT = {
    "ada": set(),
    "tools": {"ada"},
    "pipelines": {"ada", "tools"},
    "outputs": {"ada", "tools"},
    "agents": {"ada", "tools", "pipelines", "outputs"},
    "orchestrator": {"ada", "tools", "pipelines", "outputs", "agents"},
    "api": {"ada", "tools", "pipelines", "outputs", "agents", "orchestrator"},
    "scripts": {"ada", "tools", "pipelines", "outputs", "agents", "orchestrator"},
    "frontend": set(),
}
LONGEST_FILE = 1000
LONGEST_FUNCTION = 100
LONGEST_LINE = 120  # 한글은 한 글자를 두 칸으로 센다(ruff 와 같다)
SMALLEST_BODY = 45  # 이보다 짧은 함수는 우연히 닮는다(낱말과 기호의 수)
SAME_ENOUGH = 0.9  # 낱말과 기호가 이만큼 같으면 같은 일을 두 번 적은 것으로 본다

SCREEN_FILES = (".css", ".html", ".js")  # 파이썬의 줄 길이는 ruff 가 본다
CODE_FILES = (".css", ".html", ".js", ".py", ".sh", ".sql")
TEXT_FILES = (".html", ".js", ".md", ".sh", ".toml", ".yml", ".yaml", ".ini")
# agents/handlers/_base.py 가 이 이름 그대로 찾아 등록한다. 바꾸면 오류 없이 빠진다
HANDLER_NAMES = {"apply", "assets", "build", "charts", "evaluate", "generate", "plan", "profile", "score"}

_PREPROCESSOR = "agents/handlers/tabular/preprocessor.py"
ONLY_LOOKS_ALIKE = {
    # 전처리 단계마다 이름·선행 단계·점수가 다른 설정표. 하나를 고쳐도 다른 것을 함께 고칠 일이 없다
    f"{_PREPROCESSOR}:_cd_plan | {_PREPROCESSOR}:_it_plan",
    f"{_PREPROCESSOR}:_cd_plan | {_PREPROCESSOR}:_vif_plan",
    f"{_PREPROCESSOR}:_it_plan | {_PREPROCESSOR}:_smote_plan",
    f"{_PREPROCESSOR}:_it_plan | {_PREPROCESSOR}:_vif_plan",
    # 잠그는 일과 푸는 일
    "ada/security/raw_error_crypto.py:decrypt_raw_error | ada/security/raw_error_crypto.py:encrypt_raw_error",
    # 이름으로 불리는 Celery 작업 둘. 하는 일은 서로 다른 에이전트에 맡긴다
    "orchestrator/runner.py:prefetch_eda_insights_task | orchestrator/runner.py:prefetch_preprocessing_plan_task",
}

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


class FunctionBody(NamedTuple):
    """함수 하나의 자리와, 견줄 낱말·기호."""

    label: str
    first_line: int
    last_line: int
    words: list[str]
    counts: Counter[str]


@lru_cache(maxsize=1)
def _read_sources() -> dict[str, str]:
    return {
        path.relative_to(ROOT).as_posix(): path.read_text(encoding="utf-8")
        for folder in MAY_IMPORT
        for path in sorted((ROOT / folder).rglob("*.py"))
        if "__pycache__" not in path.parts
    }


@lru_cache(maxsize=1)
def _read_trees() -> dict[str, ast.Module]:
    return {file: ast.parse(text) for file, text in _read_sources().items()}


def _walk_functions() -> Iterator[tuple[str, FunctionNode]]:
    for file, tree in _read_trees().items():
        for node in ast.walk(tree):
            if isinstance(node, FunctionNode):
                yield file, node


# ---------------------------------------------------------------------------
# 이름과 길이
# ---------------------------------------------------------------------------
def find_one_word_functions() -> Counter[str]:
    """한 낱말 함수 이름. 이름을 마음대로 정할 수 없는 것은 뺀다.

    부모가 있는 클래스의 메서드, 꾸밈표(@)가 붙은 것(@property 등), 자동 등록되는 핸들러 기능, 함수 안의 함수.
    """
    found: Counter[str] = Counter()
    for file, tree in _read_trees().items():
        free_classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and not n.bases]
        for node in (child for owner in (tree, *free_classes) for child in owner.body):
            if not isinstance(node, FunctionNode) or node.decorator_list or node.name.startswith("__"):
                continue
            is_handler = file.startswith("agents/handlers/") and node.name in HANDLER_NAMES
            if "_" not in node.name.strip("_") and not is_handler:
                found[f"{file}:{node.name}"] += 1
    return found


def find_long_functions() -> dict[str, int]:
    found: dict[str, int] = {}
    for file, node in _walk_functions():
        lines = (node.end_lineno or node.lineno) - node.lineno + 1
        if lines > LONGEST_FUNCTION:
            label = f"{file}:{node.name}"
            found[label] = max(lines, found.get(label, 0))
    return found


def find_long_files() -> dict[str, int]:
    lines = {
        path.relative_to(ROOT).as_posix(): len(path.read_text(encoding="utf-8").splitlines())
        for folder in (*MAY_IMPORT, "migrations", "tests")
        for path in (ROOT / folder).rglob("*")
        if path.suffix in CODE_FILES and "__pycache__" not in path.parts
    }
    return {file: n for file, n in lines.items() if n > LONGEST_FILE}


def _measure_width(line: str) -> int:
    return sum(2 if unicodedata.east_asian_width(letter) in "WF" else 1 for letter in line.expandtabs(4))


def find_long_lines(root: Path = ROOT / "frontend") -> Counter[str]:
    """화면 파일의 너무 긴 줄. 파일마다 몇 줄인지 센다."""
    found: Counter[str] = Counter()
    for path in sorted(p for p in root.rglob("*") if p.suffix.lower() in SCREEN_FILES):
        long = sum(_measure_width(line) > LONGEST_LINE for line in path.read_text(encoding="utf-8").splitlines())
        if long:
            found[path.relative_to(root.parent).as_posix()] = long
    return found


# ---------------------------------------------------------------------------
# 부르는 방향과 오류 처리
# ---------------------------------------------------------------------------
def _list_imports(tree: ast.Module) -> Iterator[str]:
    """함수 안에 적은 것까지, 가져다 쓰는 모듈과 이름의 온전한 경로."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield from (f"{node.module}.{a.name}" for a in node.names)


def find_wrong_way_imports() -> Counter[str]:
    found: Counter[str] = Counter()
    for file, tree in _read_trees().items():
        here = file.split("/")[0]
        for name in _list_imports(tree):
            there = name.split(".")[0]
            if there in MAY_IMPORT and there != here and there not in MAY_IMPORT[here]:
                found[f"{file} -> {name}"] += 1
    return found


def _find_file(name: str) -> str | None:
    """가져다 쓰는 이름이 든 파일. 함수·클래스 이름까지 적혀 있으면 마지막 낱말을 뗀다."""
    for path in (name, name.rpartition(".")[0]):
        for file in (f"{path.replace('.', '/')}.py", f"{path.replace('.', '/')}/__init__.py"):
            if file in _read_trees():
                return file
    return None


def find_circular_imports() -> dict[str, int]:
    """서로를 가져다 쓰는 두 파일. 여러 파일을 건너 도는 것은 부르는 방향 규칙이 대신 막는다."""
    used = {file: {_find_file(name) for name in _list_imports(tree)} for file, tree in _read_trees().items()}
    return {f"{a} <-> {b}": 1 for a, targets in used.items() for b in targets if b and a < b and a in used[b]}


def find_swallowed_errors() -> Counter[str]:
    """모든 오류를 잡고서 아무 흔적도 남기지 않는 곳. 다시 던지거나, 기록하거나, 오류 내용을 쓰면 괜찮다."""
    found: Counter[str] = Counter()
    for file, tree in _read_trees().items():
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            if node.type is not None and not re.search(r"\b(Base)?Exception\b", ast.unparse(node.type)):
                continue
            inside = [n for statement in node.body for n in ast.walk(statement)]
            # 조건에 따라 다시 던지면 던지지 않는 길에서 흔적이 사라진다
            leaves_trace = any(isinstance(statement, ast.Raise) for statement in node.body) or any(
                (isinstance(n, ast.Name) and node.name and n.id == node.name)
                or (isinstance(n, ast.Call) and re.search(r"\blog|print|record_failure", ast.unparse(n.func)))
                for n in inside
            )
            if not leaves_trace:
                found[file] += 1
    return found


# ---------------------------------------------------------------------------
# 중복과 안 쓰는 것
# ---------------------------------------------------------------------------
def _read_function(file: str, node: FunctionNode) -> FunctionBody:
    """설명문과 주석은 빼고 읽는다 — 글만 다르고 하는 일이 같은 함수도 찾는다."""
    statements = node.body[1:] if ast.get_docstring(node) else node.body
    words = re.findall(r"\w+|[^\w\s]", "\n".join(ast.unparse(s) for s in statements))
    return FunctionBody(f"{file}:{node.name}", node.lineno, node.end_lineno or node.lineno, words, Counter(words))


def _is_inside(one: FunctionBody, other: FunctionBody) -> bool:
    """한 함수가 다른 함수 안에 적힌 것인지. 안쪽 함수는 바깥 함수와 닮을 수밖에 없다."""
    same_file = one.label.rpartition(":")[0] == other.label.rpartition(":")[0]
    return same_file and (
        one.first_line <= other.first_line <= one.last_line or other.first_line <= one.first_line <= other.last_line
    )


def _is_same_work(one: FunctionBody, other: FunctionBody) -> bool:
    enough = SAME_ENOUGH * (len(one.words) + len(other.words)) / 2
    if sum((one.counts & other.counts).values()) < enough:  # 차례를 빼고 세어도 모자라면 견줄 것도 없다
        return False
    return SequenceMatcher(None, one.words, other.words, autojunk=False).ratio() >= SAME_ENOUGH


def find_duplicate_functions() -> dict[str, int]:
    functions = [_read_function(file, node) for file, node in _walk_functions()]
    functions = sorted((f for f in functions if len(f.words) >= SMALLEST_BODY), key=lambda f: len(f.words))
    longest_match = 2 / SAME_ENOUGH - 1  # 길이가 이보다 더 차이 나면 아무리 닮아도 기준에 못 미친다
    found = set()
    for i, one in enumerate(functions):
        for other in functions[i + 1 :]:
            if len(other.words) > len(one.words) * longest_match:
                break  # 짧은 것부터 늘어놓았으므로 뒤는 모두 더 길다
            if not _is_inside(one, other) and _is_same_work(one, other):
                found.add(" | ".join(sorted((one.label, other.label))))
    return dict.fromkeys(found - ONLY_LOOKS_ALIKE, 1)


def _list_definitions(tree: ast.Module) -> list[str]:
    """파일에 적힌 함수·클래스와 모듈 상수의 이름.

    꾸밈표(@)가 붙은 것과 부모가 있는 클래스의 메서드는 틀이 대신 부를 수 있으므로 뺀다.
    """
    inherited = {m for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.bases for m in n.body}
    names = []
    for node in ast.walk(tree):
        is_definition = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        if is_definition and not node.decorator_list and node not in inherited:
            names.append(node.name)
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
        names += [t.id for t in targets if isinstance(t, ast.Name)]
    return [n for n in names if not n.startswith("__")]


def find_unused_names() -> dict[str, int]:
    """저장소 어디에도(시험·문서·화면 포함) 이름이 다시 나오지 않는 것."""
    others = [p for p in (ROOT / "tests").rglob("*.py") if p != Path(__file__).resolve()]
    others += [
        p for folder in (*MAY_IMPORT, "docker", "docs") for p in (ROOT / folder).rglob("*") if p.suffix in TEXT_FILES
    ]
    mentions: Counter[str] = Counter()
    for text in (*_read_sources().values(), *(p.read_text(encoding="utf-8", errors="ignore") for p in others)):
        mentions.update(re.findall(r"\w+", text))
    return {f"{f}:{n}": 1 for f, tree in _read_trees().items() for n in _list_definitions(tree) if mentions[n] == 1}
