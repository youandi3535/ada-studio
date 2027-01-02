"""agents._progress — 에이전트 진행 상황(stage_partial)을 화면 쪽으로 보내는 공용 함수.

에이전트 11곳에 같은 본문으로 복사돼 있던 것을 한 곳으로 모았다.
"""

from __future__ import annotations

from ada.core.job_progress import publish_stage_partial


def safe_publish_stage_partial(job_id: str | None, partial: dict) -> None:
    """진행 상황을 발행한다. Redis 실패는 에이전트 흐름에 영향을 주지 않는다."""
    if not job_id or not isinstance(partial, dict) or not partial:
        return
    publish_stage_partial(job_id, partial)
