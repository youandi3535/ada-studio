"""ada.failures.record — 실패 기록기 시험.

- fingerprint 정규화 (auto_handler 에서 옮겨 온 시험)
- record_failure 는 기록이 실패·지연돼도 예외를 내지 않고 None 을 돌려준다
- runner._finalize_failed 는 종료 표시를 기록보다 먼저 한다
"""

from __future__ import annotations

import asyncio


def test_fingerprint_different_python_versions_different_hash():
    """과대 정규화 (\\d+ 전체 제거) 회귀 방지."""
    from ada.failures.record import fingerprint

    fp_310 = fingerprint("ModuleNotFoundError in Python 3.10", "")
    fp_311 = fingerprint("ModuleNotFoundError in Python 3.11", "")
    assert fp_310["hash"] != fp_311["hash"]


def test_fingerprint_different_line_numbers_same_hash():
    """line 번호는 정규화 → 같은 코드 위치 변경에 안정."""
    from ada.failures.record import fingerprint

    fp_a = fingerprint(
        "ValueError: x",
        'File "foo.py", line 42, in bar\n    raise ValueError("x")',
    )
    fp_b = fingerprint(
        "ValueError: x",
        'File "foo.py", line 99, in bar\n    raise ValueError("x")',
    )
    assert fp_a["hash"] == fp_b["hash"]


def test_fingerprint_memory_addresses_normalized():
    from ada.failures.record import fingerprint

    fp_a = fingerprint("object at 0x7f1a2b3c4d", "")
    fp_b = fingerprint("object at 0xdeadbeef00", "")
    assert fp_a["hash"] == fp_b["hash"]


def test_fingerprint_uuids_normalized():
    from ada.failures.record import fingerprint

    fp_a = fingerprint("job 12345678-1234-5678-1234-567812345678 fail", "")
    fp_b = fingerprint("job abcdef12-3456-7890-abcd-ef1234567890 fail", "")
    assert fp_a["hash"] == fp_b["hash"]


def test_fingerprint_returns_signature_and_stack_top():
    from ada.failures.record import fingerprint

    fp = fingerprint("err", "f1\nf2\nf3\nf4\nf5\nf6\nf7\nf8")
    assert "hash" in fp
    assert "signature" in fp
    assert "stack_top" in fp
    # 6줄로 제한
    assert "f7" not in fp["stack_top"]


def test_record_failure_returns_none_and_logs_when_insert_fails(monkeypatch):
    import ada.failures.record as rec

    async def boom(*_a, **_k):
        raise ConnectionError("db down")

    lost = []
    monkeypatch.setattr(rec, "_insert", boom)
    monkeypatch.setattr(rec.log, "error", lambda event, **kw: lost.append((event, kw)))

    out = asyncio.run(rec.record_failure("ValueError: pw=hunter2 user=kim@example.com", job_id="j1"))
    assert out is None
    assert lost and lost[0][0] == "failure_record_lost"
    assert lost[0][1]["exc_type"] == "ConnectionError"
    assert "kim@example.com" not in lost[0][1]["message"]  # 로그에도 가린 메시지만


def test_record_failure_times_out_instead_of_hanging(monkeypatch):
    import ada.failures.record as rec

    async def slow(*_a, **_k):
        await asyncio.sleep(10)

    monkeypatch.setattr(rec, "_insert", slow)
    monkeypatch.setattr(rec.log, "error", lambda *_a, **_k: None)
    out = asyncio.run(rec.record_failure("x", timeout_sec=0.05))
    assert out is None


def test_finalize_failed_marks_job_before_recording(monkeypatch):
    import ada.failures.record as rec
    import orchestrator.runner as runner

    calls = []

    async def fake_terminal(job_id, status, error=None):
        calls.append(("terminal", status))

    async def fake_record(**kw):
        calls.append(("record", kw["source"]))
        return "fid-1"

    monkeypatch.setattr(runner, "_set_job_terminal", fake_terminal)
    monkeypatch.setattr(rec, "record_failure", fake_record)

    fid = asyncio.run(runner._finalize_failed("j1", "boom", "tb", "runner"))
    assert calls == [("terminal", "failed"), ("record", "runner")]
    assert fid == "fid-1"
    assert runner._failed_message("boom", fid) == "boom (오류 기록 ID: fid-1)"
    assert runner._failed_message("boom", None) == "boom"
