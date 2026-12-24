"""1단계를 5분 안에 마치기 위한 시간표(초).

앞에서 오래 걸리면 뒤의 일을 줄인다. 빠뜨린 것은 숨기지 않고 '시간 안에 마치려고' 라고 적는다.
자료가 보통 크기면 여기에 닿지 않는다.
"""

from __future__ import annotations

import time

MEANINGS_BRIEFLY = 80  # 이때까지 열의 뜻을 다 묻지 못했으면 나머지는 짧게 묻는다
MEANINGS_STOP = 130  # 이때까지도 남은 열은 모름으로 둔다
LOOK_UNTIL = 150  # 이때부터는 조사를 마무리한다 — 조사 한 차례가 길게는 40초쯤 걸린다
WRAP_UP = 180  # 이때부터는 덜 중요한 질문을 안전한 답으로 둔다
ONE_LOOK = 225  # 이때부터는 같은 것을 두 번 묻지 않는다
TOPICS_UNTIL = 265  # 이때를 넘기면 주제를 AI 에게 묻지 않고 정한 타겟으로 만든다
ONE_ANSWER = 120  # 답 하나를 기다리는 시간. 보통 5~40초 걸리므로, 이보다 길면 멈춘 것으로 본다
LAST_CALL = 255  # 이때까지는 모든 답을 받는다 — 그 뒤 계산과 마무리까지 5분 안에 끝나게 여유를 둔다
SHORTEST = 10  # 시간이 다 돼 가도 답 하나에 이만큼은 준다
ALREADY_KNOWN = 90  # 앞에서 파악한 것을 두고 다시 조사할 때, 이만큼은 이미 쓴 것으로 친다
OUT_OF_TIME = "5분 안에 마치려고 자세히 보지 못했습니다."


class Clock:
    """진단을 시작한 뒤 흐른 시간."""

    def __init__(self, spent: float = 0) -> None:
        self._from = time.monotonic() - spent

    def past(self, seconds: float) -> bool:
        return time.monotonic() - self._from >= seconds

    def for_one_answer(self) -> float:
        """답 하나를 기다려도 되는 시간."""
        return max(SHORTEST, min(ONE_ANSWER, LAST_CALL - (time.monotonic() - self._from)))
