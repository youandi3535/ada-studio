"""건너뛴 시험을 실패로 바꾼다 — 확인하지 않은 것이 통과처럼 보이지 않게 한다.

까닭이 도구가 없어서면 ``requirements/test.txt`` 를 설치한다. ``tests/conftest.py`` 가 이 고리들을 가져다 쓴다.
"""

from __future__ import annotations

import pytest

ADVICE = "건너뛴 시험은 실패로 본다. 도구가 없으면 pip install -r requirements/test.txt 를 한다."


def _turn_into_failure(report: pytest.TestReport | pytest.CollectReport) -> None:
    why = report.longrepr[2] if isinstance(report.longrepr, tuple) else report.longrepr
    report.outcome = "failed"
    report.longrepr = f"{ADVICE}\n{report.nodeid}: {why}"


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_makereport(call: pytest.CallInfo):
    report = yield
    if report.outcome != "skipped":
        return report
    if not hasattr(report, "wasxfail"):
        _turn_into_failure(report)
    elif isinstance(call.excinfo.value, pytest.xfail.Exception):  # '아는 문제'로 적고 돌리지 않았거나 도중에 그만두었다
        del report.wasxfail
        _turn_into_failure(report)
    return report  # 끝까지 돌려 본 '아는 문제'(xfail)는 그대로 둔다


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_make_collect_report():
    report = yield
    if report.outcome == "skipped":
        _turn_into_failure(report)
    return report
