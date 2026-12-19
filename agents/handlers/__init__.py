"""agents.handlers — 카테고리별 핸들러 패키지.

공유 에이전트(`agents/eda_agent.py` 등) 는 본 패키지의 핸들러로 dispatch.

서브 패키지:
    tabular/   ← 정형 머신러닝(tabular_ml)
    table_and_chart_io.py ← 분석할 표 읽기와 차트 저장
"""

from agents.handlers._base import (  # noqa: F401
    HANDLER_REGISTRY,
    get_handler,
    register_handler,
)
