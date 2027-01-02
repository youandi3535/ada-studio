"""AI 가 한 번 읽은 표 설명을 두 번 읽지 않게 질문을 다듬는다.

모델은 앞부분이 글자 그대로 같은 글이면 읽어 둔 것을 이어서 쓴다. 그래서 모든 질문을
[늘 같은 표 설명] → [질문마다 다른 표시] → [질문] 차례로 보낸다.
진단하는 동안 새로 알게 된 것은 앞의 글을 고치지 않고 표 설명 뒤에 덧붙인다.
"""

from __future__ import annotations

TABLE_START, TABLE_END = "[자료]\n", "\n[자료 끝]\n"
_LATER = "[새로 알게 된 것 — 위에 같은 항목이 있으면 이것이 맞습니다]"
SAME_SO_FAR = "\n[여기까지 같은 지시]\n"  # 목록만 바꿔 여러 번 묻는 질문에서 늘 같은 지시가 끝나는 자리
HEARD = '읽기만 합니다. 다 읽었으면 {"ok": 1} 이라고만 답하세요.'
_MARKS = "가나다라마바사아자차카타파하거너더러머버서어저처커터퍼허"  # 질문마다 바로 여기서 갈라지게 한다
_TOO_LONG = 2.5  # 덧붙인 것까지 새 설명의 이 배가 넘으면 처음부터 다시 적는다


def add_table_text(table: str, question: str) -> str:
    """표 설명이 앞에 오는 질문."""
    return f"{TABLE_START}{table}{TABLE_END}\n{question}"


def split_table(question: str) -> tuple[str, str]:
    """(표 설명, 질문). 표 설명으로 시작하지 않으면 표 설명은 빈 글."""
    table, end, rest = question.partition(TABLE_END)
    if not end or not table.startswith(TABLE_START):
        return "", question
    return table.removeprefix(TABLE_START), rest.lstrip("\n")


def split_instruction(question: str) -> tuple[str, str]:
    """(여러 번 되풀이되는 지시, 이번에만 다른 목록). 나눈 자리가 없으면 지시는 빈 글."""
    instruction, mark, rest = question.partition(SAME_SO_FAR)
    return (instruction, rest) if mark else ("", question)


def _is_other_table(gone: int, news: list[str], before: list[str]) -> bool:
    """덧붙이지 않고 처음부터 다시 읽힐 만큼 달라졌는지. 다른 시트로 바꾸면 앞 시트의 줄이 대부분 사라진다."""
    return gone > len(news) or 2 * gone > len(before)


class ReadOnce:
    """진단 한 번 동안 AI 에게 보인 표 설명을 기억한다."""

    def __init__(self) -> None:
        self._said = ""  # 지금까지 보인 글. 고치지 않고 뒤에 덧붙이기만 한다
        self._now: list[str] = []  # 지금 맞는 설명
        self._asked = 0

        self.turns: list[tuple[str, str]] = []  # 표를 읽히고 들은 답. 모든 질문이 이 자리에서 갈라진다
        self.instructions: dict[tuple[int, str], str] = {}  # {(읽힌 표 설명의 수, 지시): 들은 답}

    def get_unread_text(self, table: str) -> str:
        """이 표 설명에서 아직 읽히지 않은 것. 다 읽혔으면 빈 글.

        표 뒤에 질문을 바로 붙이면 모델은 갈라진 자리를 두 번째에야 기억해 표를 두 번 읽는다(3,000토큰이면 30초).
        표만 읽히고 답까지 들어 두면 그 자리부터는 다시 읽지 않고, 앞의 다른 질문과 답도 보이지 않는다.
        """
        lines = table.split("\n")
        news = [line for line in lines if line not in set(self._now)]
        gone, longer = len(self._now) - (len(lines) - len(news)), "\n".join([_LATER, *news])
        again = _is_other_table(gone, news, self._now) or len(self._said) + len(longer) > _TOO_LONG * len(table)
        self._now = lines
        if not self._said or again:
            self._said, self.turns, self.instructions = table, [], {}
            return f"{TABLE_START}{table}{TABLE_END}\n{HEARD}"
        if not news:
            return ""
        self._said += "\n" + longer
        return f"{longer}\n{HEARD}"

    def arrange_question(self, question: str) -> str:
        """표 설명으로 시작하는 질문이면 앞부분을 이미 보인 글과 똑같이 맞춘다. 내용은 빠지지 않는다."""
        table, end, rest = question.partition(TABLE_END)
        if not end or not table.startswith(TABLE_START):
            return question
        lines = table.removeprefix(TABLE_START).split("\n")
        news = [line for line in lines if line not in set(self._now)]
        gone = len(self._now) - (len(lines) - len(news))
        longer = "\n".join([self._said, _LATER, *news])
        if not self._said or _is_other_table(gone, news, self._now) or len(longer) > _TOO_LONG * len(table):
            self._said = table  # 처음이거나, 없어진 줄이 있거나, 너무 길어졌다
        elif news:
            self._said = longer
        self._now = lines
        mark = _MARKS[self._asked % len(_MARKS)]
        self._asked += 1
        return f"{self._said}\n({mark}) {rest.lstrip(chr(10))}"
