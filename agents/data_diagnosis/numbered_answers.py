"""'1) 2) 3)' 으로 늘어놓고 묻는 질문의 답 예시를 목록 길이에 맞추고, 번호마다 적은 답을 읽는다.

모델은 답 예시의 모양을 그대로 따라 적는다. 하나만 물으면서 예시에 둘째 번호와 '…' 를 보이면
있지도 않은 번호를 끝없이 세다가 답이 잘린다.
"""

from __future__ import annotations

import json
import re
from typing import Any

_ITEM = re.compile(r"^(?:[열줄]?(\d+)\)|\[질문 (\d+)\]) ", re.MULTILINE)
_NUMBER = re.compile(r'\s*"[열줄]?(\d+)"\s*:')
_KEY = re.compile(r'[\s,]*("(?:[^"\\]|\\.)*")\s*:\s*')
_AND_SO_ON = ("…", "...")


class UnreadableAnswerError(Exception):
    """AI 가 답했지만 잘렸거나 모양이 깨져 읽을 수 없다."""


def count_items(question: str) -> int:
    """질문에 마지막으로 늘어놓은 목록의 길이. 1번부터 차례로 적힌 것만 센다."""
    count = 0
    for m in _ITEM.finditer(question):
        number = int(m[1] or m[2])
        count = number if number in (1, count + 1) else count
    return count


def fit_example(question: str, count: int) -> str:
    """답 예시에서 목록에 없는 번호와, 더 적을 것이 없는데 적힌 '…' 를 뺀다."""
    if count < 1:
        return question
    out, at = [], 0
    for begin, end, parts in _find_outer_objects(question):
        shown = [int(m[1]) for p in parts if (m := _NUMBER.match(p))]
        if 1 not in shown:
            continue
        kept = [
            p
            for p in parts
            if not ((m := _NUMBER.match(p)) and int(m[1]) > count)
            and not (p.strip() in _AND_SO_ON and count <= max(shown))
        ]
        out += [question[at : begin + 1], ",".join(kept)]
        at = end
    return "".join(out) + question[at:]


def asks_by_number(rules: str, question: str) -> bool:
    """답을 번호마다 적게 하는 질문인지."""
    return any(
        _NUMBER.match(p) for text in (rules, question) for _, _, parts in _find_outer_objects(text) for p in parts
    )


def is_cut(text: str) -> bool:
    """답의 바깥 괄호가 닫히기 전에 끊겼는지. 이런 답에서는 안쪽 조각만 읽혀 다른 열의 답이 되기 쉽다."""
    start = text.find("{")
    return start >= 0 and _find_closing_brace(text, start) is None


def read_cut_answer(text: str, count: int) -> dict[str, Any] | None:
    """잘린 답에서 목록의 모든 번호를 끝까지 적었으면 적은 데까지의 답. 하나라도 모자라면 None.

    목록보다 큰 번호도 그대로 돌려준다 — 묶음을 풀어 답해 번호가 밀렸다는 표시다(by_column).
    """
    said, decode = {}, json.JSONDecoder().raw_decode
    at = text.find("{") + 1
    while m := _KEY.match(text, at):
        try:
            value, at = decode(text, m.end())
        except ValueError:
            break
        if not re.match(r"[\s,]", text[at:]) and not isinstance(value, str | dict | list):
            break  # 숫자 바로 뒤에서 끊겼으면 끝까지 적은 숫자인지 알 수 없다
        said[json.loads(m[1])] = value
    numbers = {int(m[1]) for k in said if (m := re.fullmatch(r"[열줄]?(\d+)", k))}
    return said if count and set(range(1, count + 1)) <= numbers else None


def ask_shorter(count: int) -> str:
    """답이 잘리거나 모양이 깨졌을 때 질문 뒤에 붙일 말. 같은 글로 다시 물으면 같은 답이 온다."""
    if count:
        return f"\n답은 1번부터 {count}번까지 {count}개만 적고 바로 괄호를 닫습니다."
    return "\n답은 JSON 객체 하나로 짧게 적고 바로 괄호를 닫습니다."


def _find_outer_objects(text: str) -> list[tuple[int, int, list[str]]]:
    """글에 적힌 가장 바깥 {...} 마다 (여는 자리, 닫는 자리, 쉼표로 나눈 속). 값에 든 홀로 있는 괄호는 건너뛴다."""
    out, at = [], 0
    while (begin := text.find("{", at)) >= 0:
        closing = _find_closing_brace(text, begin)
        if closing is None:
            at = begin + 1
            continue
        end, commas = closing
        cuts = [begin, *commas, end]
        out.append((begin, end, [text[a + 1 : b] for a, b in zip(cuts, cuts[1:], strict=False)]))
        at = end + 1
    return out


def _find_closing_brace(text: str, begin: int) -> tuple[int, list[int]] | None:
    """begin 에서 연 괄호가 닫히는 자리와, 그 안을 나누는 쉼표들의 자리. 닫히지 않으면 None."""
    depth, quoted, skip, commas = 0, False, False, []
    for i in range(begin, len(text)):
        ch = text[i]
        if quoted:
            quoted, skip = skip or ch != '"', ch == "\\" and not skip
        elif ch == '"':
            quoted = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return i, commas
        elif ch == "," and depth == 1:
            commas.append(i)
    return None
