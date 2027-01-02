"""orchestrator.run_control — 실행 한 번의 출입 관리. 같은 답은 한 번만 쓰고, 자꾸 죽는 일은 멈추고, 취소를 듣는다."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

KEEP_SEC = 3 * 86400  # 답을 기다리는 동안 중간 결과를 지우지 않고 두는 시간
HOLD_SEC = 300  # 실행 잠금. 살아 있는 동안 계속 늘리므로, 프로그램이 죽으면 이 안에 풀린다
MAX_STARTS = 2  # 같은 일을 하다가 프로그램이 죽으면 한 번만 다시 해 본다

EXPIRED = "답을 기다리는 동안 보관 기간이 지나 중간 결과가 지워졌습니다. 같은 파일로 다시 시작해 주세요."
DIED_TWICE = (
    "분석하는 프로그램이 두 번 연속 멈췄습니다. 메모리가 모자랐을 수 있습니다. 행이나 열을 줄여 다시 올려 주세요."
)
CANCELLED = "사용자가 분석을 그만두었습니다."
STILL_RUNNING = "지금 분석하고 있어 받지 못했습니다. 하던 일이 끝나면 다시 눌러 주세요."


def new_turn() -> str:
    """사람의 답을 기다리는 차례 하나의 번호."""
    return uuid.uuid4().hex


def take_turn(r: Any, job_id: str, turn: str | None) -> bool:
    """이 차례의 답을 처음 받은 것이면 참. 두 번 눌렀거나 다른 창에서 다시 보낸 답이면 거짓."""
    if not turn:
        return True  # 차례 번호를 모르는 예전 화면
    key = f"ada:turns_used:{job_id}"
    first = bool(r.sadd(key, turn))
    r.expire(key, KEEP_SEC)
    return first


def give_back_turn(r: Any, job_id: str, turn: str | None) -> None:
    """받은 답을 실행하지 못했다 — 같은 답을 다시 보낼 수 있게 한다."""
    if turn:
        r.srem(f"ada:turns_used:{job_id}", turn)


def forget_turns(r: Any, job_id: str) -> None:
    """실행이 실패했다 — 같은 화면에서 다시 답할 수 있게 한다."""
    r.delete(f"ada:turns_used:{job_id}")


def enter(r: Any, job_id: str, task_id: str) -> bool:
    """작업 하나에 실행도 하나. 죽었다가 다시 온 같은 일은 들여보낸다."""
    key = f"ada:resume_lock:{job_id}"
    if r.set(key, task_id, nx=True, ex=HOLD_SEC):
        return True
    return _text(r.get(key)) == task_id


def stay(r: Any, job_id: str, task_id: str) -> None:
    """아직 실행 중이다 — 잠금을 늘린다."""
    key = f"ada:resume_lock:{job_id}"
    if _text(r.get(key)) == task_id:
        r.expire(key, HOLD_SEC)


def leave(r: Any, job_id: str, task_id: str) -> None:
    key = f"ada:resume_lock:{job_id}"
    if _text(r.get(key)) == task_id:
        r.delete(key)


def is_running(r: Any, job_id: str) -> bool:
    return bool(r.get(f"ada:resume_lock:{job_id}"))


def started_too_often(r: Any, task_id: str) -> bool:
    key = f"ada:starts:{task_id}"
    count = r.incr(key)
    r.expire(key, KEEP_SEC)
    return int(count or 0) > MAX_STARTS


def newest(r: Any, job_id: str) -> str:
    """이 작업에 새로 맡길 일의 번호를 만들어 적어 둔다."""
    task_id = str(uuid.uuid4())
    r.set(f"ada:newest_task:{job_id}", task_id, ex=KEEP_SEC)
    return task_id


def is_outdated(r: Any, job_id: str, task_id: str) -> bool:
    """뒤에 맡긴 일이 있는지. 프로그램이 죽어 한참 뒤에 다시 배달된 옛 답이 새 답의 결과를 덮지 않게 한다."""
    return _text(r.get(f"ada:newest_task:{job_id}")) not in ("", task_id)


def ask_to_cancel(r: Any, job_id: str) -> None:
    r.set(f"ada:cancel:{job_id}", "1", ex=KEEP_SEC)


def is_cancelled(r: Any, job_id: str) -> bool:
    return bool(r.get(f"ada:cancel:{job_id}"))


async def run_unless_cancelled(
    work: Awaitable[dict], cancelled: Callable[[], bool], every: float = 1.0
) -> dict[str, Any] | None:
    """일을 하면서 취소했는지 살핀다. 취소했으면 하던 일(AI 호출 포함)을 끊고 None 을 돌려준다."""
    task = asyncio.ensure_future(work)
    while not (await asyncio.wait({task}, timeout=every))[0]:
        if await asyncio.to_thread(cancelled):
            task.cancel()
            await asyncio.wait({task}, timeout=30)
            return None
    return task.result()


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value or "")
