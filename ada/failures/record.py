"""ada.failures.record — 실패 1건을 failure_logs 에 남긴다.

자동 수정(패치 생성·적용)은 하지 않는다. 사람이 원인을 찾을 수 있게 기록만 한다.

- 평문 컬럼에는 redactor 로 가린 메시지·스택만 넣고, 원문은 raw_error_encrypted 에 암호화해 둔다(R-103).
- 자기 세션으로 INSERT 후 바로 commit 한다. 호출자 트랜잭션과 독립이다.
- 시간 상한(timeout_sec) 안에 못 끝내거나 실패하면 예외를 밖으로 내지 않고 구조화 로그 한 줄을 남긴다.
  호출자는 작업을 failed 로 표시한 *뒤에* 이 함수를 부른다(기록 실패가 종료 표시를 막지 않게).
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import uuid

from ada.core.logger import get_logger

log = get_logger("failures")


def fingerprint(error_message: str, stack: str = "") -> dict[str, str]:
    """오류 시그니처 생성. 동일 패턴은 동일 hash.

    ADR-006 Phase 1.5 — 정규화 정밀화:
      - 메모리 주소 (0x...) → <ADDR>
      - UUID → <UUID>
      - ISO 타임스탬프 → <TS>
      - traceback line 번호 ("line 42") → "line <N>"  (코드 위치만)
      - venv 경로 (site-packages) → <sp>
      - ❌ 기존 `\\d+` 전체 치환 제거 — Python 3.10 vs 3.11, HTTP 200 vs 500
        같이 의미 있는 숫자까지 동일화되던 버그.

    Stack 의 상위 6 줄 (= 3 traceback 프레임, 프레임당 2 줄) 만 hash 에 반영해
    deep stack 변동을 무시한다.
    """
    # --- error_message 정규화 ---
    # 순서가 중요: UUID 먼저 (8-4-4-4-12 형태) → 메모리주소 → 타임스탬프 → IP → 포트 → line 번호
    clean = error_message
    clean = re.sub(
        r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
        r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
        "<UUID>",
        clean,
    )
    clean = re.sub(r"0x[0-9a-fA-F]+", "<ADDR>", clean)
    clean = re.sub(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})?",
        "<TS>",
        clean,
    )
    # IPv4 주소 (의미있는 숫자 - 호스트 식별자라 정규화)
    clean = re.sub(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", "<IP>", clean)
    # ADR-006 Phase 2-A: redactor 가 partial mask (`192.x.x.x`) 로 남긴 형태도 통합
    clean = re.sub(r"\b\d{1,3}\.x\.x\.x\b", "<IP>", clean)
    # 포트 번호 (콜론 뒤 숫자)
    clean = re.sub(r":(?:\d{2,5})\b", ":<PORT>", clean)
    # Python traceback line 번호
    clean = re.sub(r"line \d+", "line <N>", clean)

    # --- stack 정규화 ---
    norm_stack = stack
    norm_stack = re.sub(
        r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
        r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
        "<UUID>",
        norm_stack,
    )
    norm_stack = re.sub(r"0x[0-9a-fA-F]+", "<ADDR>", norm_stack)
    norm_stack = re.sub(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", "<IP>", norm_stack)
    norm_stack = re.sub(r"\b\d{1,3}\.x\.x\.x\b", "<IP>", norm_stack)
    norm_stack = re.sub(r"line \d+", "line <N>", norm_stack)
    norm_stack = re.sub(r"/[^/]+/site-packages/", "/<sp>/", norm_stack)
    # Windows 경로의 사용자명
    norm_stack = re.sub(r"[CD]:\\\\Users\\\\[^\\\\]+\\\\", r"C:\\\\Users\\\\<USER>\\\\", norm_stack)

    # stack 상위 6줄 = 3 traceback 프레임 (Python 1 frame = "File ..." + 코드 라인 2줄)
    stack_top = "\n".join(norm_stack.split("\n")[:6])
    composite = f"{clean}\n---\n{stack_top}"

    h = hashlib.sha256(composite.encode("utf-8")).hexdigest()
    return {
        "hash": h,
        "signature": clean[:500],
        "stack_top": stack_top[:1000],
    }


async def _insert(error_message: str, stack_trace: str, job_id: str | None, source: str) -> str:
    from ada.db.models import FailureLog
    from ada.db.session import AsyncSessionLocal
    from ada.security.raw_error_crypto import encrypt_raw_error
    from ada.security.redactor import redact

    clean_msg, msg_pii = redact(error_message)
    clean_stack, stack_pii = redact(stack_trace)
    if msg_pii or stack_pii:
        log.info("pii_redacted_capture", msg_types=msg_pii, stack_types=stack_pii, source=source)
    fp = fingerprint(clean_msg, clean_stack)

    job_uuid: uuid.UUID | None = None
    if job_id:
        try:
            job_uuid = uuid.UUID(job_id)
        except (ValueError, TypeError):
            job_uuid = None

    raw_blob = encrypt_raw_error(f"{error_message}\n---STACK---\n{stack_trace or ''}")
    async with AsyncSessionLocal() as session:
        row = FailureLog(
            job_id=job_uuid,
            error_hash=fp["hash"],
            error_message=clean_msg[:2000],
            stack_trace=clean_stack[:5000],
            error_category=source,
            raw_error_encrypted=raw_blob,
        )
        session.add(row)
        await session.commit()
        return str(row.id)


async def record_failure(
    error_message: str,
    stack_trace: str = "",
    job_id: str | None = None,
    source: str = "runner",
    timeout_sec: float = 5.0,
) -> str | None:
    """실패 1건을 기록하고 failure_logs.id 를 돌려준다. 실패하면 None (예외 없음).

    source 는 FailureLog.error_category 에 들어간다:
        runner · runner_timeout · runner_end_state · resume · runner_resume_end_state · api · guardian · graph_gate
        (guardian 은 예전 기록에 harness 로 남아 있다)
    """
    try:
        return await asyncio.wait_for(_insert(error_message or "", stack_trace or "", job_id, source), timeout_sec)
    except Exception as e:  # noqa: BLE001 — 기록 실패가 호출자를 깨뜨리면 안 된다
        from ada.security.redactor import redact

        snippet, _ = redact((error_message or "")[:200])
        log.error(
            "failure_record_lost",
            job_id=job_id,
            source=source,
            exc_type=type(e).__name__,
            message=snippet,
        )
        return None
