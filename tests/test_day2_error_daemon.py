"""AutoErrorHandler 데몬 검증.

DoD:
    - scan_new_failures_async 가 새 FailureLog 를 모아 AutoErrorHandler.handle 호출
    - 결과 dict 에 scanned/auto_kb_matched/patches_queued 포함
    - register_error_handler_beat 가 30초 스케줄을 반환
"""

from __future__ import annotations

import asyncio
from typing import Any


# ----- 1) scan_new_failures_async — handler 호출 흐름 -----------------------------
def test_daemon_scan_calls_handler(monkeypatch):
    """FakeSession 의 결과 row 가 AutoErrorHandler.handle 로 전달되는지."""
    from ada.error_handler import daemon as daemon_mod

    class FakeRow:
        def __init__(self, id_: str, msg: str):
            self.id = id_
            self.error_message = msg
            self.stack_trace = ""
            self.auto_handled_by_kb = False
            self.error_kb_id = None
            self.classified_as = None  # 데몬이 시도 후 'attempted' 로 마킹 (무한 재처리 방지)

    class FakeScalarResult:
        def __init__(self, rows):
            self._rows = rows

        def all(self):
            return self._rows

    class FakeSession:
        async def scalars(self, *a, **k):
            return FakeScalarResult([FakeRow("1", "err A"), FakeRow("2", "err B")])

        async def commit(self):
            return None

        async def rollback(self):
            return None

    calls = []

    class FakeAutoHandler:
        def __init__(self, session):
            self.session = session

        async def handle(self, row):
            calls.append(row.id)
            return {"action": "auto_kb_match" if row.id == "1" else "patch_queued"}

    monkeypatch.setattr("ada.error_handler.auto_handler.AutoErrorHandler", FakeAutoHandler)

    result = asyncio.run(daemon_mod.scan_new_failures_async(FakeSession()))
    assert result["scanned"] == 2
    assert result["auto_kb_matched"] == 1
    assert result["patches_queued"] == 1
    assert sorted(calls) == ["1", "2"]


# ----- 2) handler 가 예외 던지면 errors 목록에 기록 -----------------------------
def test_daemon_collects_errors(monkeypatch):
    from ada.error_handler import daemon as daemon_mod

    class FakeRow:
        def __init__(self, id_):
            self.id = id_
            self.error_message = ""
            self.stack_trace = ""
            self.auto_handled_by_kb = False
            self.error_kb_id = None
            self.classified_as = None  # 데몬이 시도 후 'attempted' 로 마킹 (무한 재처리 방지)

    class FakeScalarResult:
        def all(self):
            return [FakeRow("X")]

    class FakeSession:
        async def scalars(self, *a, **k):
            return FakeScalarResult()

        async def commit(self):
            pass

        async def rollback(self):
            pass

    class CrashHandler:
        def __init__(self, session):
            pass

        async def handle(self, row):
            raise RuntimeError("kaboom")

    monkeypatch.setattr("ada.error_handler.auto_handler.AutoErrorHandler", CrashHandler)

    result = asyncio.run(daemon_mod.scan_new_failures_async(FakeSession()))
    assert result["scanned"] == 1
    assert len(result["errors"]) == 1
    assert "kaboom" in result["errors"][0]["error"]


# ----- 3) beat schedule 등록 -----------------------------------------------------
def test_beat_schedule_30s():
    from orchestrator.harness_tasks import register_error_handler_beat

    sched = register_error_handler_beat()
    assert "ada-error-handler-scan" in sched
    entry = sched["ada-error-handler-scan"]
    assert entry["task"] == "ada.error_handler.scan"
    assert entry["schedule"] == 30.0
    # 기존 스케줄 머지
    sched2 = register_error_handler_beat({"existing-task": {"task": "x", "schedule": 60}})
    assert "existing-task" in sched2
    assert "ada-error-handler-scan" in sched2


