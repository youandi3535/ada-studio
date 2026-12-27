"""1단계를 5분 안에 마치기 위한 시간표(초).

앞에서 오래 걸리면 뒤의 일을 줄인다. 빠뜨린 것은 숨기지 않고 '시간 안에 마치려고' 라고 적는다.
'흐른 시간'은 벽시계가 아니라 **AI 에게 보낸 글과 받은 답의 길이로 어림한 시간**이다 — 같은 표·같은 답이면
어느 때 돌려도 같은 곳에서 일을 줄인다(기계가 바쁜지에 따라 결정이 달라지지 않는다).
벽시계(HARD_STOP)는 1단계 전체의 상한이라, 그보다 조금 앞에서(ASK_UNTIL) AI 에게 묻기를 멈춘다.
사람의 답을 듣고 다시 볼 때도 앞 차례들이 쓴 기계 시간에 이어서 센다(사람이 생각한 시간은 세지 않는다).
상한에 가까우면 답 하나를 기다리는 시간도 남은 시간으로 줄인다.
시간 때문에 줄인 일(두 번 물을 것을 한 번만, 남은 열의 뜻을 모름으로)은 단계마다 적어 단계 기록에 드러낸다.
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
HARD_STOP = 300  # 1단계 전체의 상한(벽시계). 아래 두 줄은 이 안에 끝내려고 미리 멈추는 때다
# (새로 묻기를 멈추는 때, 이미 물은 답을 기다리는 끝). 멈춘 뒤 남은 질문은 사람에게 묻는다 —
# 멈춤을 '연결 끊김'으로 다루지 않는다
ASK_UNTIL, ANSWER_BY = 255, 275
# 주제와 영어 열 이름은 맨 끝에 꼭 해야 하는 일이라, 앞 단계가 쓰지 못하는 시간을 따로 남겨 둔다
LAST_STEPS, LAST_ASK_UNTIL, LAST_ANSWER_BY = ("S13", "S15"), 280, 293
# 영어 열 이름(S13)은 주제(S15)보다 먼저 한다. 주제를 고를 시간이 남게 조금 앞에서 멈춘다
NAMES_ASK_UNTIL, NAMES_ANSWER_BY = 268, 279
OUT_OF_TIME = "5분 안에 마치려고 자세히 보지 못했습니다."

# 호출 하나의 어림 시간(초) = 3.23 + 0.00222 × 보낸 토큰 + 0.0592 × 받은 토큰 — 지난 진단 1,535번 호출에 맞춘 값.
# 토큰은 글자로 어림한다(한글 한 자 ≈ 0.8, 그 밖의 글자 ≈ 0.28 토큰).
# 글자로 센 토큰이 실제보다 적어 어림이 실제보다 늘 짧았다(처음 보는 표 101번 호출: 실제 합 ÷ 어림 합 = 1.23).
_PER_CALL, _PER_TOKEN_IN, _PER_TOKEN_OUT = 3.23, 0.00222, 0.0592
_ACTUAL_OVER_ESTIMATE = 1.23
_HANGUL_TOKENS, _OTHER_TOKENS = 0.8, 0.28
_TOKENS_PER_NAME, _MOST_FOR_NAMES = 13, 35.0  # 영어 이름 하나를 답하는 데 드는 토큰, 열 이름에 떼어 둘 가장 긴 시간
_SLOWEST = 2.0  # 기계가 느릴 때 떼어 둘 시간을 늘리는 배율의 상한


def tokens(text: str) -> float:
    """글자 수로 어림한 토큰 수."""
    hangul = sum(1 for ch in text if "\uac00" <= ch <= "\ud7a3")
    return hangul * _HANGUL_TOKENS + (len(text) - hangul) * _OTHER_TOKENS


def seconds_for_names(count: int) -> float:
    """영어로 옮길 열 이름 수만큼 앞 단계에서 떼어 둘 시간(초). 옮길 것이 없으면 0."""
    if not count:
        return 0.0
    took = _PER_CALL + _PER_TOKEN_OUT * _TOKENS_PER_NAME * count
    return min(_MOST_FOR_NAMES, took * _ACTUAL_OVER_ESTIMATE)


def call_seconds(sent: str, answer: str = "") -> float:
    """호출 하나의 어림 시간. 답이 없으면(실패) 보낸 쪽만 센다."""
    took = _PER_CALL + _PER_TOKEN_IN * tokens(sent) + (_PER_TOKEN_OUT * tokens(answer) if answer else 0.0)
    return took * _ACTUAL_OVER_ESTIMATE


class Clock:
    """1단계를 시작한 뒤 쓴 시간 — 판단은 어림 시간(used)으로, 강제 멈춤만 벽시계로.

    1단계 전체에 시계는 하나다. 사람의 답을 듣고 다시 볼 때도 앞 차례에 쓴 시간에 이어서 센다(``resume``).
    step: 지금 일하는 고정 단계(diagnosis_steps.STEPS). AI 에게 물은 횟수와 시간을 단계마다 나눠 적는다.
    """

    def __init__(
        self,
        spent: float = 0,
        by_step: dict[str, list[float]] | None = None,
        total: float = 0,
        wall: float = 0,
        shortcuts: dict[str, list[str]] | None = None,
    ) -> None:
        self.used = float(spent)
        self.total = max(float(total), self.used)  # 1단계를 시작한 뒤 모든 차례에 쓴 어림 시간(기록용)
        self.wall_before = float(wall)  # 앞 차례들이 쓴 기계 시간(실제 초)
        self._from = time.monotonic()  # 벽시계는 실제 초만 센다 — 어림 시간(spent)은 넣지 않는다
        self.calls = 0
        self.time_cut = False
        self.step = ""
        self.kept = 0.0  # 영어 열 이름 몫으로 앞 단계가 쓰지 못하는 시간(seconds_for_names)
        self.finishing = False  # 주제까지 정해졌다 — 남은 일은 열 이름뿐이라 맨 끝까지 써도 된다
        self.by_step: dict[str, list[float]] = {k: list(v) for k, v in (by_step or {}).items()}
        # 시간 때문에 줄인 일 {단계: [time_cut | single_vote]} — 단계 기록에 그대로 드러낸다
        self.shortcuts: dict[str, list[str]] = {k: list(v) for k, v in (shortcuts or {}).items()}

    @classmethod
    def resume(cls, saved: object) -> Clock:
        """앞 차례에 저장한 시계에 이어서 센다. 모양이 다르면 처음부터.

        쓴 시간과 단계별 기록은 모든 차례를 이어 센다. 다만 사람의 답을 듣고 다시 볼 때 일을 줄이는 기준은
        ALREADY_KNOWN 부터 센다 — 열의 뜻·조사처럼 이미 한 일은 다시 하지 않으므로, 앞 차례에 5분을 다 썼다고
        새로 생긴 질문을 AI 가 하나도 보지 못하면 그 질문이 모두 사람에게 간다.
        벽시계(HARD_STOP)는 모든 차례를 이어 센다 — 1단계 전체의 상한이다.
        """
        if not isinstance(saved, dict):
            return cls()
        used, by_step, wall = saved.get("used"), saved.get("by_step"), saved.get("wall")
        good = isinstance(by_step, dict) and all(isinstance(v, list) and len(v) == 2 for v in by_step.values())
        total = float(used) if isinstance(used, (int, float)) else 0.0
        before = float(wall) if isinstance(wall, (int, float)) else 0.0
        cuts = saved.get("shortcuts")
        cuts = cuts if isinstance(cuts, dict) and all(isinstance(v, list) for v in cuts.values()) else None
        return cls(min(total, ALREADY_KNOWN), by_step if good else None, total, before, cuts)

    def saved(self) -> dict[str, object]:
        """다음 차례가 이어서 셀 수 있게 남길 것. used 는 모든 차례에 쓴 어림 시간이다."""
        steps = {k: [int(c), round(s, 1)] for k, (c, s) in self.by_step.items()}
        return {"used": round(self.total, 1), "by_step": steps, "wall": round(self.wall(), 1),
                "shortcuts": {k: sorted(set(v)) for k, v in self.shortcuts.items()}}  # fmt: skip

    def wall(self) -> float:
        """1단계를 시작한 뒤 모든 차례에 쓴 기계 시간(실제 초)."""
        return self.wall_before + time.monotonic() - self._from

    def note(self, kind: str, step: str | None = None) -> None:
        """시간 때문에 줄인 일을 단계에 적는다. kind: time_cut | single_vote."""
        mine = self.shortcuts.setdefault(step or self.step or "S6", [])
        if kind not in mine:
            mine.append(kind)

    def forget(self, kind: str, step: str) -> None:
        """줄였던 일을 뒤에 마저 했으면 적어 둔 것을 지운다."""
        left = [k for k in self.shortcuts.get(step, []) if k != kind]
        self.shortcuts = {k: v for k, v in {**self.shortcuts, step: left}.items() if v}

    def spend(self, sent: str, answer: str = "") -> None:
        """AI 에게 한 번 물은 만큼 어림 시간을 더한다."""
        took = call_seconds(sent, answer)
        self.calls += 1
        self.used += took
        self.total += took
        mine = self.by_step.setdefault(self.step or "S6", [0, 0.0])
        mine[0], mine[1] = mine[0] + 1, mine[1] + took

    def _kept_now(self) -> float:
        """열 이름 몫으로 지금 떼어 둘 시간 — 이 기계가 어림보다 느린 만큼 늘린다."""
        slow = self.wall() / self.total if self.total >= 30 else 1.0
        return min(_MOST_FOR_NAMES, self.kept * min(_SLOWEST, max(1.0, slow)))

    def _limits(self) -> tuple[float, float]:
        """지금 단계의 (새로 묻기를 멈추는 때, 답을 기다리는 끝)."""
        if self.step == "S13" and not self.finishing:
            return NAMES_ASK_UNTIL, NAMES_ANSWER_BY
        if self.step in LAST_STEPS:
            return LAST_ASK_UNTIL, LAST_ANSWER_BY
        kept = self._kept_now()
        return ASK_UNTIL - kept, ANSWER_BY - kept

    def stopped(self) -> bool:
        """쓸 시간을 다 썼다 — 더는 AI 에게 묻지 않는다."""
        over = self.wall() >= self._limits()[0]
        self.time_cut = self.time_cut or over
        return over

    def past(self, seconds: float) -> bool:
        return self.stopped() or self.used >= seconds

    def for_one_answer(self) -> float:
        """답 하나를 기다려도 되는 시간 — 보통은 늘 같다(줄이면 답이 잘려 결과가 흔들린다).

        1단계 전체의 남은 시간보다 길게는 기다리지 않는다. 멈춘 뒤에는 묻지 않으므로 늘 0 보다 크다.
        """
        ask_until, answer_by = self._limits()
        return max(answer_by - ask_until, min(ONE_ANSWER, answer_by - self.wall()))
