"""1단계 화면 파일이 앱 화면에 탈 없이 들어가는지 — 이름이 겹치거나 빠지면 화면이 조용히 깨진다."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
NAMES = ("_FLOW_HTML", "_DIAGNOSIS_FILES", "_with_diagnosis_screen")


@pytest.fixture(scope="module")
def app() -> dict:
    """app.py 는 불러오면 화면을 그리기 시작한다. 쓰는 것만 떼어 읽는다."""
    wanted = {"Path": Path, "__file__": str(FRONTEND / "app.py")}
    for node in ast.parse((FRONTEND / "app.py").read_text(encoding="utf-8")).body:
        targets = getattr(node, "targets", None) or [getattr(node, "target", None)]
        if getattr(node, "name", None) in NAMES or any(getattr(t, "id", None) in NAMES for t in targets):
            exec(compile(ast.Module([node], []), "app", "exec"), wanted)  # noqa: S102 — 우리 파일의 일부다
    return wanted


def _list_class_names(css: str) -> set[str]:
    return set(re.findall(r"\.([a-zA-Z][\w-]*)", re.sub(r"\{[^{}]*\}", "{}", css)))


def test_every_screen_file_is_put_into_the_page(app):
    page = app["_with_diagnosis_screen"](app["_FLOW_HTML"])
    assert "__DIAGNOSIS_" not in page
    for name in app["_DIAGNOSIS_FILES"]:
        for kind in ("css", "js"):
            assert (FRONTEND / f"{name}.{kind}").read_text(encoding="utf-8") in page
    assert page.index("const DiagnosisScreen = ") < page.index("function diagReset()")


def test_app_styles_do_not_leak_into_the_stage_one_screen(app):
    """app.py 의 카드·칩 모양과 이름이 같으면 단추가 카드로 그려진다. 아래는 모두 덮어써서 괜찮은 것이다."""
    html = app["_FLOW_HTML"]
    style = html[html.index("<style>") : html.index("/*__DIAGNOSIS_CSS__*/")]
    alone = {re.split(r"[\s:{,.]", x)[0] for x in re.findall(r"(?:^|[},])\s*\.([a-zA-Z][^{},]*)", style)}
    ours = "".join((FRONTEND / f"{n}.css").read_text(encoding="utf-8") for n in ("diagnosis_screen", "final_check"))
    shared = _list_class_names(ours) & alone
    assert shared <= {"btn", "res"}


def test_functions_named_in_buttons_exist(app):
    page = app["_with_diagnosis_screen"](app["_FLOW_HTML"])
    made = set(re.findall(r"function (\w+)\(", page))
    used = {
        name
        for call in re.findall(r'on(?:click|change|input)="([^"]*)"', page)
        for name in re.findall(r"^(\w+)\(", call)
    }
    assert used and used <= made, used - made
