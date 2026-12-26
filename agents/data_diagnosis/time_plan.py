"""1단계를 5분 안에 마치기 위한 시간표(초).

앞에서 오래 걸리면 뒤의 일을 줄인다. 빠뜨린 것은 숨기지 않고 '시간 안에 마치려고' 라고 적는다.
'흐른 시간'은 벽시계가 아니라 **AI 에게 보낸 글과 받은 답의 길이로 어림한 시간**이다 — 같은 표·같은 답이면
어느 때 돌려도 같은 곳에서 일을 줄인다(기계가 바쁜지에 따라 결정이 달라지지 않는다).
벽시계는 멈춘 것을 막는 안전장치로만 쓴다(HARD_STOP).
"""

from __future__ import annotations

import time

MEANINGS_BRIEFLY = 80  # 이때까지 열의 뜻을 다 묻지 못했으면 나머지는 짧게 묻는다
MEANINGS_STOP = 130  # 이때까지도 남은 열은 모름으로 둔다
LOOK_UNTIL = 150  # 이때부터는 조사를 마무리한다 — 조사 한 차례가 길게는 40초쯤 걸린다
WRAP_UP = 180  # 이때부터는 덜 중요한 질문을 안전한 답으로 둔다
ONE_LOOK = 225  # 이때부터는 같은 것을 두 번 묻지 않는다
TOPICS_UNTIL = 265  # 이때를 넘기면 주제를 AI 에게 묻지 않고 정한 타겟으로 만든다
ALREADY_KNOWN = 90  # 앞에서 파악한 것을 두고 다시 조사할 때, 이만큼은 이미 쓴 것으로 친다
ONE_ANSWER = 120  # 답 하나를 기다리는 시간. 보통 5~40초 걸리므로, 이보다 길면 멈춘 것으로 본다
HARD_STOP = 300  # 벽시계로 이만큼 지나면 더는 AI 에게 묻지 않는다 — 남은 질문은 안전한 답이나 사람에게
SHORTEST = 10  # 강제로 멈춘 뒤에도 이미 보낸 답 하나에 주는 시간
OUT_OF_TIME = "5분 안에 마치려고 자세히 보지 못했습니다."

# 호출 하나의 어림 시간(초) = 3.23 + 0.00222 × 보낸 토큰 + 0.0592 × 받은 토큰 — 지난 진단 1,535번 호출에 맞춘 값.
# 토큰은 글자로 어림한다(한글 한 자 ≈ 0.8, 그 밖의 글자 ≈ 0.28 토큰).
_PER_CALL, _PER_TOKEN_IN, _PER_TOKEN_OUT = 3.23, 0.00222, 0.0592
_HANGUL_TOKENS, _OTHER_TOKENS = 0.8, 0.28


def tokens(text: str) -> float:
    """글자 수로 어림한 토큰 수."""
    hangul = sum(1 for ch in text if "\uac00" <= ch <= "\ud7a3")
    return hangul * _HANGUL_TOKENS + (len(text) - hangul) * _OTHER_TOKENS


def call_seconds(sent: str, answer: str = "") -> float:
    """호출 하나의 어림 시간. 답이 없으면(실패) 보낸 쪽만 센다."""
    return _PER_CALL + _PER_TOKEN_IN * tokens(sent) + (_PER_TOKEN_OUT * tokens(answer) if answer else 0.0)


class Clock:
    """1단계를 시작한 뒤 쓴 시간 — 판단은 어림 시간(used)으로, 강제 멈춤만 벽시계로.

    1단계 전체에 시계는 하나다. 사람의 답을 듣고 다시 볼 때도 앞 차례에 쓴 시간에 이어서 센다(``resume``).
    step: 지금 일하는 고정 단계(diagnosis_steps.STEPS). AI 에게 물은 횟수와 시간을 단계마다 나눠 적는다.
    """

    def __init__(self, spent: float = 0, by_step: dict[str, list[float]] | None = None, total: float = 0) -> None:
        self.used = float(spent)
        self.total = max(float(total), self.used)  # 1단계를 시작한 뒤 모든 차례에 쓴 어림 시간(기록용)
        self._from = time.monotonic() - spent
        self.calls = 0
        self.time_cut = False
        self.step = ""
        self.by_step: dict[str, list[float]] = {k: list(v) for k, v in (by_step or {}).items()}

    @classmethod
    def resume(cls, saved: object) -> Clock:
        """앞 차례에 저장한 시계에 이어서 센다. 모양이 다르면 처음부터.

        쓴 시간과 단계별 기록은 모든 차례를 이어 센다. 다만 사람의 답을 듣고 다시 볼 때 일을 줄이는 기준은
        ALREADY_KNOWN 부터 센다 — 열의 뜻·조사처럼 이미 한 일은 다시 하지 않으므로, 앞 차례에 5분을 다 썼다고
        새로 생긴 질문을 AI 가 하나도 보지 못하면 그 질문이 모두 사람에게 간다. 벽시계(HARD_STOP)는 차례마다 센다.
        """
        if not isinstance(saved, dict):
            return cls()
        used, by_step = saved.get("used"), saved.get("by_step")
        good = isinstance(by_step, dict) and all(isinstance(v, list) and len(v) == 2 for v in by_step.values())
        total = float(used) if isinstance(used, (int, float)) else 0.0
        return cls(min(total, ALREADY_KNOWN), by_step if good else None, total)

    def saved(self) -> dict[str, object]:
        """다음 차례가 이어서 셀 수 있게 남길 것. used 는 모든 차례에 쓴 어림 시간이다."""
        steps = {k: [int(c), round(s, 1)] for k, (c, s) in self.by_step.items()}
        return {"used": round(self.total, 1), "by_step": steps}

    def spend(self, sent: str, answer: str = "") -> None:
        """AI 에게 한 번 물은 만큼 어림 시간을 더한다."""
        took = call_seconds(sent, answer)
        self.calls += 1
        self.used += took
        self.total += took
        mine = self.by_step.setdefault(self.step or "S6", [0, 0.0])
        mine[0], mine[1] = mine[0] + 1, mine[1] + took

    def stopped(self) -> bool:
        """벽시계로 HARD_STOP 이 지났다 — 더는 AI 에게 묻지 않는다."""
        if not self.time_cut and time.monotonic() - self._from >= HARD_STOP:
            self.time_cut = True
        return self.time_cut

    def past(self, seconds: float) -> bool:
        return self.stopped() or self.used >= seconds

    def for_one_answer(self) -> float:
        """답 하나를 기다려도 되는 시간 — 늘 같다(줄이면 답이 잘려 결과가 흔들린다). 강제로 멈춘 뒤에만 짧다."""
        return SHORTEST if self.stopped() else ONE_ANSWER
