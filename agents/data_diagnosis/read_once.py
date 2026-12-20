"""AI 가 한 번 읽은 표 설명을 두 번 읽지 않게 질문을 다듬는다.

모델은 앞부분이 글자 그대로 같은 글이면 읽어 둔 것을 이어서 쓴다. 그래서 모든 질문을
[늘 같은 표 설명] → [질문마다 다른 표시] → [질문] 차례로 보낸다.
진단하는 동안 새로 알게 된 것은 앞의 글을 고치지 않고 표 설명 뒤에 덧붙인다.
"""

from __future__ import annotations

TABLE_START, TABLE_END = "[자료]\n", "\n[자료 끝]\n"
_LATER = "[새로 알게 된 것 — 위에 같은 항목이 있으면 이것이 맞습니다]"
_MARKS = "가나다라마바사아자차카타파하거너더러머버서어저처커터퍼허"  # 질문마다 바로 여기서 갈라지게 한다
_TOO_LONG = 2.5  # 덧붙인 것까지 새 설명의 이 배가 넘으면 처음부터 다시 적는다


def with_table(table: str, question: str) -> str:
    """표 설명이 앞에 오는 질문."""
    return f"{TABLE_START}{table}{TABLE_END}\n{question}"


class ReadOnce:
    """진단 한 번 동안 AI 에게 보인 표 설명을 기억한다."""

    def __init__(self) -> None:
        self._said = ""  # 지금까지 보인 글. 고치지 않고 뒤에 덧붙이기만 한다
        self._now: list[str] = []  # 지금 맞는 설명
        self._asked = 0

    def arrange(self, question: str) -> str:
        """표 설명으로 시작하는 질문이면 앞부분을 이미 보인 글과 똑같이 맞춘다. 내용은 빠지지 않는다."""
        table, end, rest = question.partition(TABLE_END)
        if not end or not table.startswith(TABLE_START):
            return question
        lines = table.removeprefix(TABLE_START).split("\n")
        news = [line for line in lines if line not in set(self._now)]
        gone = len(self._now) - (len(lines) - len(news))
        longer = "\n".join([self._said, _LATER, *news])
        if not self._said or gone > len(news) or len(longer) > _TOO_LONG * len(table):
            self._said = table  # 처음이거나, 없어진 줄이 있거나, 너무 길어졌다
        elif news:
            self._said = longer
        self._now = lines
        mark = _MARKS[self._asked % len(_MARKS)]
        self._asked += 1
        return f"{self._said}\n({mark}) {rest.lstrip(chr(10))}"
