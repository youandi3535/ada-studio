"""agents.handlers — 카테고리별 핸들러 패키지.

공유 에이전트(`agents/data_profiler.py` 등) 는 본 패키지의 핸들러로 dispatch.

서브 패키지:
    tabular/   ← 정형 머신러닝(tabular_ml)
    common/    ← 카테고리 무관 헬퍼
"""

from agents.handlers._base import (  # noqa: F401
    HANDLER_REGISTRY,
    HandlerProtocol,
    get_handler,
    register_handler,
)
