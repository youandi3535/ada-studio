"""1단계가 쓴 시간을 적는 시계.

시간이 모자란다고 확인을 줄이거나 건너뛰지 않는다 — 해야 할 확인은 5분을 넘기더라도 끝까지 한다.
5분은 건너뛰어서가 아니라 빠르게 만들어서 맞춘다. 시계는 단계마다 AI 에게 몇 번 물었고 얼마나 걸렸는지만 적는다.
'어림 시간'은 AI 에게 보낸 글과 받은 답의 길이로 셈한 시간이다 — 기계가 바쁜지와 상관없이 늘 같다.
"""

from __future__ import annotations

import time

ONE_ANSWER = 120  # 답 하나를 기다리는 시간(초). 보통 5~40초 걸리므로, 이보다 길면 멈춘 것으로 보고 다시 묻는다
_READING, _SLOW_TOKEN = 60, 0.15  # 글을 읽는 데 주는 시간, 느린 기계가 답 한 토큰을 적는 데 걸리는 시간(초)

# 호출 하나의 어림 시간(초) = 3.23 + 0.00222 × 보낸 토큰 + 0.0592 × 받은 토큰 — 지난 진단 1,535번 호출에 맞춘 값.
# 토큰은 글자로 어림한다(한글 한 자 ≈ 0.8, 그 밖의 글자 ≈ 0.28 토큰).
# 글자로 센 토큰이 실제보다 적어 어림이 실제보다 늘 짧았다(처음 보는 표 101번 호출: 실제 합 ÷ 어림 합 = 1.23).
_PER_CALL, _PER_TOKEN_IN, _PER_TOKEN_OUT = 3.23, 0.00222, 0.0592
_ACTUAL_OVER_ESTIMATE = 1.23
_HANGUL_TOKENS, _OTHER_TOKENS = 0.8, 0.28


def count_tokens(text: str) -> float:
    """글자 수로 어림한 토큰 수."""
    hangul = sum(1 for ch in text if "\uac00" <= ch <= "\ud7a3")
    return hangul * _HANGUL_TOKENS + (len(text) - hangul) * _OTHER_TOKENS


def seconds_to_wait(max_tokens: int) -> float:
    """답 하나를 기다릴 시간. 길게 적어야 하는 답은 느린 기계에서도 다 적을 만큼 더 기다린다."""
    return max(ONE_ANSWER, _READING + _SLOW_TOKEN * max_tokens)


def call_seconds(sent: str, answer: str = "") -> float:
    """호출 하나의 어림 시간. 답이 없으면(실패) 보낸 쪽만 센다."""
    took = _PER_CALL + _PER_TOKEN_IN * count_tokens(sent) + (_PER_TOKEN_OUT * count_tokens(answer) if answer else 0.0)
    return took * _ACTUAL_OVER_ESTIMATE


class Clock:
    """1단계를 시작한 뒤 쓴 시간. 1단계 전체에 시계는 하나라, 사람의 답을 듣고 다시 볼 때도 이어서 센다(``resume``).

    step: 지금 일하는 고정 단계(diagnosis_steps.STEPS). AI 에게 물은 횟수와 시간을 단계마다 나눠 적는다.
    """

    def __init__(self, used: float = 0, by_step: dict[str, list[float]] | None = None, wall: float = 0) -> None:
        self.used = float(used)  # 모든 차례에 쓴 어림 시간
        self.wall_before = float(wall)  # 앞 차례들이 쓴 기계 시간(실제 초)
        self._from = time.monotonic()
        self.calls = 0
        self.step = ""
        self.by_step: dict[str, list[float]] = {k: list(v) for k, v in (by_step or {}).items()}

    @classmethod
    def resume_clock(cls, saved: object) -> Clock:
        """앞 차례에 저장한 시계에 이어서 센다. 모양이 다르면 처음부터."""
        if not isinstance(saved, dict):
            return cls()
        used, by_step, wall = saved.get("used"), saved.get("by_step"), saved.get("wall")
        good = isinstance(by_step, dict) and all(isinstance(v, list) and len(v) == 2 for v in by_step.values())
        return cls(
            float(used) if isinstance(used, (int, float)) else 0.0,
            by_step if good else None,
            float(wall) if isinstance(wall, (int, float)) else 0.0,
        )

    def save_clock(self) -> dict[str, object]:
        """다음 차례가 이어서 셀 수 있게 남길 것."""
        steps = {k: [int(c), round(s, 1)] for k, (c, s) in self.by_step.items()}
        return {"used": round(self.used, 1), "by_step": steps, "wall": round(self.measure_wall_time(), 1)}

    def measure_wall_time(self) -> float:
        """1단계를 시작한 뒤 모든 차례에 쓴 기계 시간(실제 초)."""
        return self.wall_before + time.monotonic() - self._from

    def spend_time(self, sent: str, answer: str = "") -> None:
        """AI 에게 한 번 물은 만큼 어림 시간을 더한다."""
        took = call_seconds(sent, answer)
        self.calls += 1
        self.used += took
        mine = self.by_step.setdefault(self.step or "S6", [0, 0.0])
        mine[0], mine[1] = mine[0] + 1, mine[1] + took
