"""agents._progress — 에이전트 진행 상황(stage_partial)을 화면 쪽으로 보내는 공용 함수.

에이전트 11곳에 같은 본문으로 복사돼 있던 것을 한 곳으로 모았다.
orchestrator.runner 를 함수 안에서 import 하는 것은 순환 import 를 피하기 위해서다
(에이전트 → 오케스트레이터 역방향 의존이 이 파일 한 곳에만 남는다).
"""

from __future__ import annotations


def safe_publish_stage_partial(job_id: str | None, partial: dict) -> None:
    """진행 상황을 발행한다. import·Redis 실패는 에이전트 흐름에 영향을 주지 않게 삼킨다."""
    if not job_id or not isinstance(partial, dict) or not partial:
        return
    try:
        from orchestrator.runner import publish_stage_partial

        publish_stage_partial(job_id, partial)
    except Exception:  # noqa: BLE001
        pass
