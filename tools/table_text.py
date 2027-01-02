"""표에 적힌 글자를 읽는다 — 제목 줄을 찾고, 숫자로 바꾸고, 합계와 설명 줄을 가려낸다."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from typing import Any

from ada.security.pii_masking import hide_personal_headers, without_people
from tools.english_word_meanings import get_korean_words
from tools.number_spelling import (
    MONEY,
    european_amounts,
    limit_in,
    plain_spelling,
    plus_is_a_grade,
    points_are_thousands,
    says_a_number,
    signs_first,
    triangles_first,
    write_out_short_numbers,
)
from tools.table_finder import (
    is_status,
    looks_like_data,
)

# pandas 가 원래 빈 값으로 보는 글자 + 엑셀 수식 오류
_BLANK_TOKENS = {
    "", "na", "n/a", "#n/a", "#n/a n/a", "#na", "nan", "-nan", "null", "none", "<na>",
    "1.#ind", "1.#qnan", "-1.#ind", "-1.#qnan", "#div/0!", "#ref!", "#value!", "#name?", "#num!", "#null!",
    "-", "--", "---", "?", "??", ".", "n.a.", "nil", "\\n",
}  # fmt: skip


# 글자 열에서는 '보험 있음/없음' 처럼 실제 값일 수 있어, 숫자 열일 때만 빈 값으로 본다
_MAYBE_BLANK_TOKENS = {
    "없음", "미상", "모름", "알수없음", "알 수 없음", "해당없음", "해당 없음", "무응답",
    "미입력", "미기재", "미응답", "불명", "정보없음", "확인불가",
    "unknown", "missing", "n/d", "nd", "unk", "not available", "undefined",
}  # fmt: skip


_UNITS = (
    "억원|만원|천원|원|억|만|천|달러|usd|krw|유로|엔|%|퍼센트|kg|mg|g|톤|t|km/h|mph|km|cm|mm|m2|m|㎡|평|℃|°c|도|"
    "세|살|개월|개|명|건|회|시간|분|초|일|년|층|ml|l|lbs|lb|oz|in|ft|"
    f"eur|gbp|jpy|cny|inr|파운드|위안|{MONEY}"
)


_PLAIN = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?(?:[eE][-+]?\d+)?|[-+]?\.\d+(?:[eE][-+]?\d+)?"
_NUM = re.compile(rf"(?:{_PLAIN})\Z")


_PAREN_NUM = re.compile(r"\((\d[\d,]*(?:\.\d+)?)\)\Z")
_UNIT_NUM = re.compile(
    rf"(?P<pre>(?:[A-Z]{{0,2}}{MONEY}|(?:usd|eur|gbp|krw|jpy|cny|inr)(?=\s))?)\s*(?P<num>{_PLAIN})\s*(?P<suf>(?:{_UNITS})?)\Z",
    re.I,
)


_KOREAN_AMOUNT = re.compile(r"\d[\d,]*\s*(?:조|억|만|천)\s*\d[\d,]*\s*(?:억|만|천)?\s*원?\Z")  # 12억 3,000만
_DECIMAL_COMMA = re.compile(r"[-+]?\d+(?:,\d+)?\Z")


_TOTAL_CELL = re.compile(r"(?:합\s*계|소\s*계|총\s*계|총\s*합|누\s*계|^계|(?:^|\s)(?:sub|grand\s*)?total)\s*\Z", re.I)
_WHOLE_CELL = re.compile(
    r"(?:전체|전국|평균|average|avg|mean|all|overall)\s*\Z", re.I
)  # 숫자로 확인될 때만 합계 행으로 본다


# 뒤에 다른 말이 붙은 이름표 — 'Total Care' 같은 상품 이름일 수 있어 숫자로 확인될 때만 합계 행으로 본다
_MAYBE_TOTAL = re.compile(
    r"(?:(?:합\s*계|소\s*계|총\s*계|총\s*합|누\s*계)\s*[(\[\-:：]|(?:sub|grand\s*)?total\b)", re.I
)


_NOTE_CELL = re.compile(r"(?:※|\*\s|주\s*[:)]|자료\s*:|출처\s*:|비고\s*:|note\s*:|source\s*:)", re.I)


DATABASE_BLANK = re.compile(r"(?m)(?:^|(?<=[,;\t|]))\\N(?=[,;\t|\r\n]|\Z)")


_EXACT = 10**15  # 소수로 바꾸면 끝자리가 뭉개져 서로 다른 번호가 같아지는 크기
_DOTTED = re.compile(r"(\d{1,3})\.(\d{1,2})")


def _dotted_number(vals: list[str]) -> bool:
    """1.8 · 1.9 · 1.10 · 1.11 처럼 점 뒤를 하나씩 세어 가는 번호인지. 소수로 읽으면 1.10 과 1.1 이 같아진다."""
    parts = [_DOTTED.fullmatch(v) for v in set(vals)]
    if not 4 <= len(parts) <= 200 or not all(parts):
        return False
    after = {m[2] for m in parts if m}
    if any(len(a) > 1 and a[0] == "0" for a in after):
        return False
    steps = sorted(map(int, after))
    tens = [n for n in steps if n >= 10]
    # 잰 값이면 1.27 · 1.83 처럼 듬성듬성하고, 9 까지는 한 자리로 10 부터는 두 자리로 이어지지 않는다
    ones = [n for n in steps if n < 10]
    in_turn = steps == list(range(steps[0], steps[-1] + 1)) or len(parts) <= 12 and max(ones, default=0) >= 8
    return 10 in tens and bool(ones) and in_turn and tens == list(range(10, tens[-1] + 1))


_MARKED = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?\s?([*†‡#^~?!]{1,2}|[A-Za-z])")  # 숫자 뒤에 붙은 표시
_MIN_NUMERIC_SHARE = 0.95  # 이 비율 이상이 숫자면 숫자 열로 본다(나머지는 '섞인 값'으로 알린다)


def _is_number(text: str) -> bool:
    return bool(_NUM.match(text))


def _number_or_minus(text: str) -> bool:
    """숫자이거나 회계에서 적는 음수·돈·비율: (1,200) · △300 · (₩1,200) · (3.5%)."""
    return _is_number(text) or bool(re.fullmatch(rf"\(?\s*[△▲-]?\s*(?:{MONEY})?\s*\d[\d,]*(?:\.\d+)?\s*%?\s*\)?", text))


def _is_numbering_row(row: list[str]) -> bool:
    """제목 아래 (1) (2) (3) 처럼 칸의 차례를 적은 줄인지."""
    filled = [c.strip() for c in row if c.strip()]
    return len(filled) >= 3 and filled == [f"({i})" for i in range(1, len(filled) + 1)]


def _is_amount(text: str) -> bool:
    """숫자이거나, 돈·단위 표시가 붙은 숫자인지."""
    return _is_number(text) or bool(_UNIT_NUM.match(text))


def _is_money(text: str) -> bool:
    return bool(re.search(MONEY, text)) and _is_amount(text)


def _is_blank(text: str) -> bool:
    low = text.strip().lower()
    return low in _BLANK_TOKENS or low in _MAYBE_BLANK_TOKENS


def _header_from_numbers(row: list[str]) -> bool:
    """숫자만 있는 줄이 제목(0,1,2… 또는 연도 나열)인지."""
    try:
        vals = [int(c) for c in row]
    except ValueError:
        return False
    steps = [b - a for a, b in zip(vals, vals[1:], strict=False)]
    years = len(vals) >= 3 and all(1900 <= v <= 2100 for v in vals) and all(s > 0 for s in steps)
    return len(vals) >= 2 and (all(s == 1 for s in steps) or years)


def _in_order(numbers: list[str]) -> bool:
    try:
        vals = [float(v.replace(",", "")) for v in numbers]
    except ValueError:
        return False
    steps = [b - a for a, b in zip(vals, vals[1:], strict=False)]
    return len(vals) >= 3 and (all(s > 0 for s in steps) or all(s < 0 for s in steps))


def _evenly_spaced(numbers: list[str]) -> bool:
    """400,410,420 / 0.5,1.0,1.5 / 2023,2022,2021 — 제목으로 쓰는 숫자는 간격이 일정하다."""
    try:
        vals = [float(v.replace(",", "")) for v in numbers]
    except ValueError:
        return False
    steps = [b - a for a, b in zip(vals, vals[1:], strict=False)]
    return len(vals) >= 3 and steps[0] != 0 and all(abs(s - steps[0]) <= 1e-9 * max(1.0, abs(steps[0])) for s in steps)


_TOTAL_WORD = re.compile(r"(?i)^(?:합계|총계|소계|총합|합|계|전체|평균|(?:grand |sub)?total|sum|average|mean)$")


def _unlike_the_rows_below(cells: list[list[str]], numeric: list[int]) -> str | None:
    """첫 줄이 아래와 딴판인지. far(값은 0~1 인데 첫 줄만 400, 410) | even(첫 줄만 간격이나 차례가 고르다) | None."""
    top, below = cells[0], cells[1:]
    if len(below) < 5 or len(numeric) < 3 or any(_TOTAL_WORD.match(v) for v in top):
        return None  # '합계'로 시작하는 줄은 제목이 아니라 합계 행이다
    far = 0
    for j in numeric:
        values = [float(r[j].replace(",", "")) for r in below if _is_plain_number(r[j])]
        if len(values) >= 5 and _is_plain_number(top[j]):
            low, high, v = min(values), max(values), float(top[j].replace(",", ""))
            far += max(low - v, v - high) > high - low
    if far >= 0.8 * len(numeric) and len({top[j] for j in numeric}) == len(numeric):
        return "far"
    for enough, regular in ((4, _evenly_spaced), (6, _in_order)):
        if len(numeric) >= enough and regular([top[j] for j in numeric]):
            if not any(regular([r[j] for j in numeric]) for r in below):
                return "even"
    return None


def _is_plain_number(text: str) -> bool:
    try:
        return math.isfinite(float(text.replace(",", "")))
    except ValueError:
        return False


def _first_row_is_header(cells: list[list[str]], numeric: list[int], info: dict[str, Any] | None = None) -> bool:
    """첫 줄에 이미 숫자가 있을 때(연도가 제목인 표 등) 그 줄이 제목인지."""
    top = cells[0]
    index = [r[0] for r in cells[1:]]
    if 0 in numeric and len(numeric) > 1 and not top[0] and len(set(index)) == len(index):
        # 첫 열이 행 번호라 그 제목만 비어 있는 파일(판다스 to_csv) — 나머지 칸으로 판단한다
        if all(v.isdigit() for v in index):
            if _header_from_numbers(index) and index[0] in ("0", "1") and all(top[1:]):
                return True
            return _first_row_is_header([r[1:] for r in cells], [j - 1 for j in numeric if j], info)
    named = [j for j in numeric if not _is_number(top[j])]
    if any(_is_blank(top[j]) or any(r[j] == top[j] for r in cells[1:]) for j in named):
        return False  # 빈 값이거나 아래에서도 나오는 글자면 자료다
    numbers = [top[j] for j in numeric if _is_number(top[j])]
    if named and len(set(top)) == len(top):  # 숫자 열의 첫 줄에만 글자가 있다
        # 숫자가 더 많고 그 글자가 '측정불가' 같은 말이면 제목이 아니라 자료다. 400,410,420 처럼 차례대로면 제목이다
        if len(named) >= len(numbers) or not any(is_status(top[j]) for j in named) or _in_order(numbers):
            return True
    if (
        not named and len(numbers) >= 3
    ):  # 첫 줄이 아래와 딴판이거나, 분류 열의 첫 글자가 아래에 안 나오면 숫자 제목일 수 있다
        unlike = None if _header_from_numbers(numbers) else _unlike_the_rows_below(cells, numeric)
        clue = bool(unlike)
        for j in set(range(len(top))) - set(numeric):
            below = [r[j] for r in cells[1:]]
            clue = clue or (bool(top[j]) and top[j] not in below and len(set(below)) <= 0.5 * len(below))
        if (
            unlike == "far" or clue and unlike != "even" and _evenly_spaced(numbers)
        ):  # 400,410,420 처럼 고르면 제목으로 본다
            if info is not None:  # 짐작으로 정한 제목이다 — 사람이 확인하게 알린다
                info["header_guess"] = " ".join(top)[:80]
            return True
        if clue and info is not None and _in_order(numbers) and not _header_from_numbers([top[j] for j in numeric]):
            info["header_maybe"] = " ".join(top)[:80]  # 자료로 읽지만 제목일 수도 있다 — 사람이 확인하게 알린다
    header = _header_from_numbers([top[j] for j in numeric])
    if (
        header
        and info is not None
        and len(numeric) <= 6
        and all(any(r[j] == top[j] for r in cells[1:]) for j in numeric)
    ):
        info["header_guess"] = " ".join(top)[:80]  # 1,2,3 이 아래에도 흔한 값이면 우연히 차례대로인 자료일 수 있다
    return header


def _title_below(
    cells: list[list[str]], top: int, full: Callable[[list[str]], bool], body: list[list[str]]
) -> int | None:
    """자료처럼 생긴 줄(조회기간, 2024-01-01, 2024-12-31) 아래에 진짜 제목이 따로 있으면 그 위치. 없으면 None.

    제목은 모든 칸이 차 있고, 자료처럼 생기지 않았고, 그 이름들이 아래 자료에 값으로 다시 나오지 않는 줄이다.
    """
    for i in range(top + 1, min(top + 6, len(cells) - 1)):
        if full(cells[i]) and not looks_like_data(cells[i], body) and looks_like_data(cells[i + 1], body):
            rest = [r for r in body if r != cells[i]]  # 쪽마다 되풀이한 제목 줄은 자료가 아니다
            again = any(cells[i][j] == r[j] for r in rest for j in range(len(r)))
            return None if again else i
    return None


def _find_header(rows: list[list[str]], width: int, info: dict[str, Any] | None = None) -> int | None:
    """제목 줄의 위치. 제목 줄이 없으면 None.

    숫자 열이 있으면 '숫자가 시작되는 줄 바로 위에서, 모든 칸이 차 있고 서로 다른 줄'을 제목으로 본다.
    """
    if not rows:
        return None
    cells = [[str(c).strip() for c in (r + [""] * width)[:width]] for r in rows]
    # 엑셀에서 내보낸 표에는 처음부터 끝까지 빈 열이 오른쪽에 딸려 온다 — 이름이 없다고 제목 줄을 놓치지 않게 빼고 본다
    used = [j for j in range(width) if any(r[j] for r in cells[:30])]
    cells, width = [[r[j] for j in used] for r in cells], len(used)
    body = cells[min(10, len(cells) // 2) :]
    numeric = []
    for j in range(width):
        filled = [r[j] for r in body if not _is_blank(r[j])]
        if filled and sum(_is_number(v) for v in filled) / len(filled) > 0.8:
            numeric.append(j)

    def full(r: list[str]) -> bool:
        return all(r) and len(set(r)) == width

    sizes = sorted(sum(map(bool, r)) for r in body)
    usual = sizes[len(sizes) // 2] if sizes else 1  # 자료 한 줄에 보통 채워진 칸 수
    data = next(  # 날짜·번호가 시작되는 줄. '조회일, 2024-12-01' 처럼 표 위에 적은 설명은 칸이 적다
        (i for i, r in enumerate(cells[:30]) if sum(map(bool, r)) >= 0.6 * usual and looks_like_data(r, body)), None
    )
    title = None if data is None else _title_below(cells, data, full, body)
    if numeric:

        def starts(looks: Callable[[str], bool]) -> int | None:
            return next(
                (i for i, r in enumerate(cells[:30]) if sum(looks(r[j]) for j in numeric) / len(numeric) >= 0.5), None
            )

        # (1,200)·△300·(3.5%) 도 숫자다. 다만 맨 첫 줄의 (2024)·(2025) 는 제목일 수 있어 보통 숫자만으로 다시 본다
        first = starts(_number_or_minus) or starts(_is_number)
        if data is not None and (first is None or data < first):  # 숫자 열의 앞쪽이 비어 있는 자료다
            if title is not None:
                return title
            first = data
            if first == 0:
                return None
        if first is None:
            return 0
        if first == 0:
            return 0 if _first_row_is_header(cells, numeric, info) else None
        above = [i for i in range(first) if full(cells[i])]
        if above:
            last = above[-1]
            if len(above) > 1 and above[-2] == last - 1 and not _all_units(cells[last]):  # 꽉 찬 줄이 둘 이어진다
                low, up = cells[last], cells[last - 1]
                told = [j for j in numeric if is_status(low[j])]
                # 숫자 자리가 모두 숫자나 '미측정' 같은 말이면 첫 기록이다. '오류 / error' 처럼 둘 다 이름 같으면 묻는다
                if (
                    told
                    and all(j in told or _number_or_minus(low[j]) for j in numeric)
                    and not any(is_status(up[j]) for j in numeric)
                ):
                    # 글자 칸의 말이 아래에서도 나오면 틀림없는 기록이다. 아니면 '검출' 같은 이름일 수도 있어 묻는다
                    rows = cells[last + 1 :]
                    again = any(low[j] and any(r[j] == low[j] for r in rows) for j in range(len(low)) if j not in told)
                    if not again and info is not None:
                        info["header_up"] = _two_rows(cells, last)
                    return above[-2]
                if info is not None:
                    info["header_two"] = _two_rows(cells, last)
                    info["header_over"] = hide_personal_headers(up)
            return last
        # 빈 제목 칸이 있는 표 — 가장 많이 채워진 줄 중 숫자에 가장 가까운 줄
        counts = [sum(1 for c in cells[i] if c) for i in range(first)]
        best = max(counts)
        return max(i for i, n in enumerate(counts) if n == best)
    # 글자만 있는 표 — 첫 줄의 값이 아래에서도 반복되면 제목이 아니라 자료다
    if title is not None:
        return title
    if data == 0:
        return None
    start = next((i for i, r in enumerate(cells[:30]) if full(r)), None)
    if start is None:  # 이름이 빈 칸이 있는 제목 — 아래 줄들만큼 채워졌고 서로 다른 첫 줄
        start = next(
            (
                i
                for i, r in enumerate(cells[:30])
                if sum(map(bool, r)) >= max(2, usual) and len({c for c in r if c}) == sum(map(bool, r))
            ),
            0,
        )
    if data is not None and data <= start:  # 제목보다 위에서 이미 자료가 시작됐다
        return max(range(data), key=lambda i: sum(map(bool, cells[i])))
    below = cells[start + 1 :]
    named = [j for j in range(width) if cells[start][j]]
    # 쪽이 바뀌며 제목 줄이 드물게 다시 나왔다 — 그 이름들이 다른 줄에는 한 번도 값으로 나오지 않는다
    other = [r for r in below if sum(r[j] == cells[start][j] for j in named) < 2]
    if len(below) - len(other) <= 0.05 * len(below) and not any(r[j] == cells[start][j] for r in other for j in named):
        below = other
    if len(below) >= 5 and named:
        repeated = sum(any(r[j] == cells[start][j] for r in below) for j in named)
        if repeated >= max(1, (len(named) + 1) // 2):
            return None
    return start


_UNIT_WORDS = frozenset("원 천원 만원 백만원 억원 달러 세 명 개 건 회 % kg g cm mm m km ℃ 0/1 y/n".split())


def _only_units(rows: list[list[str]], k: int, width: int) -> bool:
    """제목 바로 아래 k 줄이 단위나 칸 번호만 적은 줄인지. 한 칸이라도 기록일 수 있으면 아니다."""
    if k + 1 >= len(rows) or not all(c.strip() for c in (rows[k - 1] + [""] * width)[:width]):
        return False
    if _is_numbering_row(rows[k]):
        return True
    cells = {j: c.strip() for j, c in enumerate(rows[k][:width]) if c.strip()}
    units = [j for j, c in cells.items() if _is_unit(c)]
    if len(units) < 2 or any(j not in units and c.lower() not in _UNIT_LABELS for j, c in cells.items()):
        return False
    below = [[r[j].strip() for r in rows[k + 1 : k + 20] if j < len(r) and r[j].strip()] for j in units]
    if any(_is_unit(c) for b in below for c in b):
        return False
    return any(b and sum(map(_is_number, b)) > 0.8 * len(b) for b in below)  # 단위는 숫자에 붙는다


def _all_units(row: list[str]) -> bool:
    """단위가 아닌 칸이 하나도 없는 줄인지('단위'라고 적은 칸은 괜찮다)."""
    filled = [c.strip() for c in row if c.strip()]
    return any(map(_is_unit, filled)) and all(_is_unit(c) or c.lower() in _UNIT_LABELS for c in filled)


_UNIT_LABELS = frozenset(("단위", "(단위)", "unit", "units", "-", "–", "구분", "코드", "문자", "글자", "날짜", "일자"))


def _is_unit(cell: str) -> bool:
    c = cell.strip()
    # (1,200) 은 단위가 아니라 회계에서 적는 음수다
    if is_status(c) or _number_or_minus(c) or c.strip("()[] ").lower() in _MAYBE_BLANK_TOKENS | _BLANK_TOKENS:
        return False  # (없음)·[미측정]·(N/A) 는 값을 적은 칸이다
    return bool(re.fullmatch(r"[(\[].{1,12}[)\]]", c)) or c.lower() in _UNIT_WORDS


def _two_rows(cells: list[list[str]], last: int) -> str:
    """이어진 두 줄을 질문에 보일 글로. 개인정보는 가린다."""
    low, up = cells[last], cells[last - 1]
    below = [[r[j] for r in cells[last + 1 :]] for j in range(len(low))]
    up = hide_personal_headers(up)
    shown = without_people(hide_personal_headers(low), up, below, column_word), up
    low_text, up_text = (" · ".join(map(str, x[:6])) for x in shown)
    return f"{low_text}' 와 그 윗줄 '{up_text}"


def _names_above_units(rows: list[list[str]], k: int, width: int, info: dict[str, Any]) -> list[str]:
    """제목 줄의 이름들. 바로 위에 진짜 제목이 있고 k 줄은 '(원)', '(세)' 같은 단위뿐이면 위 줄을 쓴다."""
    row = (rows[k] + [""] * width)[:width]
    filled = [c.strip() for c in row if c.strip()]
    if k > 0 and _all_units(filled):
        above = (rows[k - 1] + [""] * width)[:width]
        if all(c.strip() for c in above) and len(set(above)) == width:
            info["unit_row"] = " ".join(filled)[:80]
            return above
    return row


def _two_row_names(rows: list[list[str]], width: int) -> tuple[int, list[str]] | None:
    """'2023년' 아래 '매출·비용' 처럼 두 줄로 적은 제목. (아래 줄의 위치, 합친 이름들)."""
    cells = [[str(c).strip() for c in (r + [""] * width)[:width]] for r in rows[:30]]
    for i in range(min(6, len(cells) - 2)):
        top, sub = cells[i], cells[i + 1]
        groups = {c for c in top if c}
        if len(groups) < 2 or any(_is_number(c) or _is_blank(c) or _is_money(c) for c in sub if c):
            continue
        if looks_like_data(sub, cells[i + 2 :]):
            continue
        if all(sub) and len(set(sub)) == width:  # 아랫줄만으로 이름이 된다
            continue
        names, group = [], ""
        for a, b in zip(top, sub, strict=True):
            group = a or group
            names.append(a if not b or a == b else f"{group} {b}".strip())
        if not all(names) or len(set(names)) != width or sum(not a for a in top) + sum(not b for b in sub) == 0:
            continue
        below = cells[i + 2 :]
        filled = [[r[j] for r in below if not _is_blank(r[j])] for j in range(width)]
        numeric = [j for j, v in enumerate(filled) if len(v) >= 2 and sum(map(_is_amount, v)) > 0.8 * len(v)]
        if numeric and sum(bool(sub[j]) for j in numeric) >= 0.5 * len(numeric):
            return i + 1, names
    return None


def read_header(rows: list[list[str]], width: int, info: dict[str, Any]) -> tuple[int | None, list[str]]:
    """(제목 줄의 위치 — 없으면 None, 열 이름들)."""
    two = _two_row_names(rows, width)
    if two:
        top, below = ([c.strip() for c in (rows[i] + [""] * width)[:width]] for i in (two[0] - 1, two[0]))
        # 윗줄만으로 이름이 다 되면 아랫줄은 단위·형식을 덧붙인 줄이다
        info["two_row_header"] = {"units": [c for c in below if c][:4] if all(top) and len(set(top)) == width else []}
        skipped = rows[: two[0] - 1]
        k, names = two
    else:
        k = _find_header(rows, width, info)
        if k is not None and _only_units(rows, k + 1, width):  # 제목을 찾았고 바로 아래가 '(원)·(명)' 줄이다
            names, k = (rows[k] + [""] * width)[:width], k + 1
            info["unit_row"] = " ".join(c.strip() for c in rows[k] if c.strip())[:80]
        elif k is not None:
            names = _names_above_units(rows, k, width, info)
        else:
            names = [f"열{j + 1}" for j in range(width)]
        skipped = rows[: max(0, (k or 0) - bool(info.get("unit_row")))]
    info["skipped_lines"] = [" ".join(c for c in r if c.strip())[:80] for r in skipped][:5]
    names, info["renamed_columns"] = unique_names(names)
    return k, names


def names_for_short_header(header: list[str], rows: list[list[str]], width: int, info: dict[str, Any]) -> list[str]:
    """이름이 자료보다 하나 적다 — 첫 칸(줄 이름)의 이름이 없는 것인지, 마지막 칸의 이름이 빠진 것인지 가린다.

    R 같은 프로그램은 줄 이름을 적으면서 그 열의 이름은 적지 않는다. 그대로 읽으면 모든 이름이 한 칸씩 밀린다.
    """
    full = [r for r in rows if len(r) == width]
    first, last = [r[0].strip() for r in full], [r[-1].strip() for r in full]
    names = [c.strip() for c in header]
    if not any(last):  # 줄 끝에 구분 기호가 하나 더 있을 뿐이다
        return unique_names([*names, ""])[0]
    distinct = len(first) >= 3 and all(first) and len(set(first)) == len(first)
    numbered = distinct and all(v.isdigit() for v in first) and len({int(v) - i for i, v in enumerate(first)}) == 1
    starts_with_number_name = bool(
        re.search(r"(?i)(?:^|[_\s-])(?:id|no|num|index|idx|key)$|번호$|순번$|^(?:이름|name)$", names[0])
    )
    if distinct and not starts_with_number_name and (numbered or not all(_is_number(v) for v in first)):
        info["row_names" if numbered else "row_names_maybe"] = names[0]
        return unique_names(["줄 이름", *names])[0]
    info["last_name_missing"] = names[-1]
    return unique_names([*names, "이름 없는 열"])[0]


def unique_names(names: list[str]) -> tuple[list[str], list[str]]:
    seen: dict[str, int] = {}
    out, renamed = [], []
    for j, raw in enumerate(names):
        base = re.sub(r"\s+", " ", str(raw)).strip() or f"Unnamed: {j}"
        name = base
        while name in seen:
            seen[base] += 1
            name = f"{base}.{seen[base]}"
        seen.setdefault(base, 0)
        seen.setdefault(name, 0)
        if name != base:
            renamed.append(name)
        out.append(name)
    return out, renamed


def column_word(word: str) -> bool:
    """열 이름에 흔히 쓰는 영어 낱말인지(name · city · line)."""
    return get_korean_words(word) is not None


def _clean_number(text: str) -> str:
    m = _PAREN_NUM.match(text)
    return "-" + m.group(1).replace(",", "") if m else text.replace(",", "")


_OPEN_DATE = re.compile(r"9999[-/.]?12[-/.]?31(?:[ T].*)?\Z")
_LOOKS_DATE = re.compile(r"(?:19|20)\d\d[-/.]?\d{1,2}[-/.]?\d{1,2}(?:[ T].*)?\Z")


def _find_plain_numbers(vals: list[str]) -> Any:
    """값마다 그대로 수로 읽히는지."""
    import numpy as np
    import pandas as pd

    # 대부분은 한 번에 판별된다
    quick = pd.to_numeric(pd.Series(vals, dtype=object), errors="coerce").notna().to_numpy()
    return np.array(
        [
            q or _is_number(v) or bool(_PAREN_NUM.match(v)) or v.lower().lstrip("+-") in ("inf", "infinity")
            for v, q in zip(vals, quick, strict=False)
        ]
    )


def _convert_text(s: Any, *, decimal_comma: bool) -> tuple[Any, dict[str, Any]]:
    """글자 열 하나를 해석한다. 같은 값은 한 번만 계산한다(유일값 기준)."""
    import numpy as np
    import pandas as pd

    codes, uniques = pd.factorize(s, use_na_sentinel=False)
    vals = ["" if u is None or u is pd.NaT or (isinstance(u, float) and u != u) else str(u).strip() for u in uniques]
    counts = np.bincount(codes, minlength=len(vals))
    note: dict[str, Any] = {}
    blank = np.array([v.lower() in _BLANK_TOKENS for v in vals], dtype=bool)
    spaces = sum(int(n) for u, v, n in zip(uniques, vals, counts, strict=False) if not v and isinstance(u, str) and u)
    maybe = np.array([v.lower() in _MAYBE_BLANK_TOKENS or v == "none" for v in vals], dtype=bool)
    blank &= ~maybe  # 'None' 은 프로그램이 적은 빈 값, 소문자 'none' 은 사람이 적은 '없음'일 수 있다
    seen = [v if b or m else plain_spelling(v) for v, b, m in zip(vals, blank, maybe, strict=True)]
    others = [v for v, b, m in zip(vals, blank, maybe, strict=False) if not (b or m)]
    if others and not any(ch.isalnum() for v in others for ch in v):
        blank &= np.array([not v for v in vals], dtype=bool)  # '+'·'-' 로 적은 양성·음성 — '-' 는 빈 값이 아니다
    blank, vals = _take_open_dates(vals, blank, maybe, counts, note)
    hidden = {v: int(n) for v, n, b in zip(vals, counts, blank, strict=False) if b and v}
    if spaces:
        hidden["(빈칸 글자)"] = spaces
    real = ~(blank | maybe)
    total = int(counts[real].sum())

    def as_text() -> tuple[Any, dict[str, Any]]:
        if hidden:
            note["hidden_missing"] = hidden
        soft = {v: int(n) for v, n, m in zip(vals, counts, maybe, strict=False) if m}
        if soft:
            note["maybe_missing"] = soft
        table = np.array([np.nan if b else v for v, b in zip(written, blank, strict=False)], dtype=object)
        return pd.Series(table[codes], index=s.index, name=s.name, dtype=object), note

    if total == 0:
        if maybe.any():
            return as_text()
        if hidden:
            note["hidden_missing"] = hidden
        return pd.Series(np.nan, index=s.index, name=s.name, dtype=float), note

    low = {v.lower() for v, r in zip(vals, real, strict=False) if r}
    if low <= {"true", "false"} and not (blank | maybe).any():
        return pd.Series(np.array([v.lower() == "true" for v in vals])[codes], index=s.index, name=s.name), note

    def share(mask: np.ndarray) -> float:
        return float(counts[mask & real].sum()) / total

    written = vals
    vals = _usual_numbers(seen, real, note, european=decimal_comma)  # 글자로 남길 열은 적힌 그대로(written) 둔다
    plain = _find_plain_numbers(vals)
    # 10E0·12E3 처럼 부호도 소수점도 없이 E 가 낀 값은 제품 번호일 수 있다 — 10 이나 12000 으로 바꾸지 않는다
    scientific = re.compile(r"\d[eE][-+]|\.\d*[eE]")
    if any(re.fullmatch(r"\d+[eE]\d+", v) for v in vals) and not any(scientific.search(v) for v in vals):
        note["code_like"] = True
        return as_text()
    cleaned = [_clean_number(v) if p else None for v, p in zip(vals, plain, strict=False)]
    ready = _read_comma_decimals(decimal_comma, vals, share, plain, cleaned, note, as_text, counts, real)
    if ready is None:
        return as_text()
    plain, cleaned = ready
    ready = _read_limit_numbers(vals, plain, real, as_text, share, counts, cleaned, note)
    if ready is None:
        return as_text()
    cleaned, plain = ready
    ready = _read_numbers_with_units(share, plain, vals, counts, real, total, note, as_text, cleaned)
    if ready is None:
        return as_text()
    plain, cleaned = ready
    if _dotted_number([v for v, p in zip(vals, plain, strict=False) if p]):
        note["version_like"] = 1
    digits = [
        re.sub(r"\D", "", v) if p and re.fullmatch(r"[-+]?\d+", v) else "" for v, p in zip(vals, plain, strict=False)
    ]
    lead0 = np.array([len(d) > 1 and d[0] == "0" for d in digits])
    same_length = len({len(d) for d, r in zip(digits, real, strict=True) if r}) == 1
    if share(lead0) > 0.05 or (lead0 & real).any() and same_length and len(max(digits, key=len)) >= 3:
        note["leading_zero"] = True
        return as_text()
    if any(len(d) >= 16 for d in digits):
        note["long_number"] = True
        return as_text()

    _note_number_forms(real, plain, counts, written, note, codes, hidden, vals, maybe, decimal_comma)
    nums = pd.to_numeric(
        pd.Series([c if p else None for c, p in zip(cleaned, plain, strict=False)], dtype=object),
        errors="coerce",
    )
    if (
        nums.notna().all()
        and np.isfinite(nums).all()
        and all("." not in str(c) and "e" not in str(c).lower() for c in cleaned)
    ):
        nums = nums.astype("int64")
    return pd.Series(nums.to_numpy()[codes], index=s.index, name=s.name), note


def _note_number_forms(
    real: Any,
    plain: Any,
    counts: Any,
    written: Any,
    note: dict[str, Any],
    codes: Any,
    hidden: Any,
    vals: list[str],
    maybe: Any,
    decimal_comma: bool,
) -> None:
    """숫자로 읽지 못한 칸과 괄호 · 쉼표로 적은 숫자를 적어 둔다."""
    import numpy as np

    bad = real & ~plain
    if bad.any():
        note["bad_numbers"] = {
            "count": int(counts[bad].sum()),
            "examples": [v for v, b in zip(written, bad, strict=False) if b][:5],
        }
        spots = np.flatnonzero(bad[codes])  # 어느 행의 어떤 글자였는지 — 칸이 밀린 행인지는 이것을 보아야 안다
        note["bad_numbers"]["cells"] = {"rows": spots.tolist(), "texts": [written[k] for k in codes[spots]]}
    hidden.update({v: int(n) for v, n, m in zip(vals, counts, maybe, strict=False) if m})
    if hidden:
        note["hidden_missing"] = hidden
    if any(_PAREN_NUM.match(v) for v in vals) or any(v[:1] == "(" for v, p in zip(written, plain, strict=True) if p):
        note["paren_negative"] = True
    if any("," in v for v, p in zip(vals, plain, strict=False) if p) and not (
        note.get("decimal_comma") or note.get("decimal_mixed")
    ):
        note["thousands"] = True
        if decimal_comma and all(_DECIMAL_COMMA.match(v) for v in vals if "," in v):
            note["comma_unsure"] = True  # 쉼표 뒤가 모두 세 자리라 소수점인지 천 단위인지 알 수 없다


def _read_numbers_with_units(
    share: Callable[[Any], float],
    plain: Any,
    vals: list[str],
    counts: Any,
    real: Any,
    total: Any,
    note: dict[str, Any],
    as_text: Any,
    cleaned: Any,
) -> tuple[Any, Any] | None:
    """단위가 붙은 숫자(12kg)를 읽는다. 단위나 글자가 섞여 숫자로 읽을 수 없으면 없음."""
    import numpy as np

    if share(plain) < _MIN_NUMERIC_SHARE:
        units = [m if (m := _UNIT_NUM.match(v)) else None for v in vals]
        amount = np.array([bool(_KOREAN_AMOUNT.match(v)) for v in vals])
        has = np.array([m is not None for m in units]) | amount
        if share(has) >= 0.9:
            by_unit: dict[str, int] = {}
            for m, n, r in zip(units, counts, real, strict=False):
                if m is not None and r:
                    u = (m.group("pre") + m.group("suf")).lower()
                    by_unit[u] = by_unit.get(u, 0) + int(n)
            if share(amount):
                by_unit["억·만 섞어 쓴 금액"] = int(counts[amount & real].sum())
            major = {u: n for u, n in by_unit.items() if n / total > 0.05 or (u and n >= 5)}
            if len(major) == 1 and "" not in major:
                unit = next(iter(major))
                plain = np.array([m is not None and (m.group("pre") + m.group("suf")).lower() == unit for m in units])
                cleaned = [
                    m.group("num").replace(",", "") if m is not None and p else None
                    for m, p in zip(units, plain, strict=False)
                ]
                note["unit"] = unit
            elif len(major) > 1:
                note["mixed_units"] = {u or "(단위 없음)": n for u, n in sorted(major.items(), key=lambda kv: -kv[1])}
                return None
        if share(plain) < _MIN_NUMERIC_SHARE:
            n_num = int(counts[plain & real].sum())
            if n_num and share(plain) >= 0.3:  # 숫자와 글자가 크게 섞인 열
                note["mixed_types"] = {"number": n_num, "text": total - n_num}
                if any(p and "." in v for v, p in zip(vals, plain, strict=False)):
                    note["mixed_types"]["decimals"] = 1
                in_words = np.array([says_a_number(v) for v in vals]) & ~plain & real
                if in_words.any():
                    first = next(v for v, w in zip(vals, in_words, strict=True) if w)
                    note["mixed_types"] |= {"spelled": int(counts[in_words].sum()), "spelled_as": str(first)[:20]}
                marks = [_MARKED.fullmatch(str(v).strip()) if r and not p else None
                         for v, p, r in zip(vals, plain, real, strict=True)]  # fmt: skip
                kinds = {m[1] for m in marks if m}
                if kinds and len(kinds) <= 3:  # '712*' — 잰 수에 표시를 덧붙인 것이다. 번호가 아니다
                    has_mark = np.array([m is not None for m in marks])
                    first = next(v for v, m in zip(vals, marks, strict=True) if m)
                    note["mixed_types"] |= {"marked": int(counts[has_mark].sum()), "marked_as": str(first)[:20]}
            return None
    return plain, cleaned


def _read_limit_numbers(
    vals: list[str],
    plain: Any,
    real: Any,
    as_text: Any,
    share: Callable[[Any], float],
    counts: Any,
    cleaned: Any,
    note: dict[str, Any],
) -> tuple[Any, Any] | None:
    """숫자 사이에 낀 '<0.1' · '10+' 를 그 숫자로 읽고 적어 둔다. 분류로 적은 값이면 없음."""
    import numpy as np

    limits = [None if p or not r else limit_in(v) for v, p, r in zip(vals, plain, real, strict=True)]
    ends = np.array([x is not None for x in limits], dtype=bool)
    # 숫자 사이에 낀 '<0.1'·'10+' 는 빈 값이 아니라 그만큼 작거나 크다는 값이다. 모두 20+·30+ 이면 분류다
    if ends.any() and plus_is_a_grade([v for v, r in zip(vals, real, strict=True) if r]):
        return None
    if ends.any() and share(plain) >= 0.5 and share(plain | ends) >= _MIN_NUMERIC_SHARE:
        note["limits"] = {
            "count": int(counts[ends].sum()),
            "examples": [v for v, e in zip(vals, ends, strict=True) if e][:5],
            # 숫자로 읽은 것과 원래 글자. 같은 숫자로 읽은 칸이 또 있으면(0.05, >0.05) 읽은 값만으로는 되돌릴 수 없다
            "texts": {v: x for v, x, e in zip(vals, limits, ends, strict=True) if e},
            "also_plain": len(read := [float(x) for x in limits if x is not None]) > len(set(read))
            or bool(set(read) & {float(c) for c, p, e in zip(cleaned, plain, ends, strict=True) if p and not e}),
        }
        cleaned = [x if x is not None else c for x, c in zip(limits, cleaned, strict=True)]
        plain = plain | ends
    return cleaned, plain


def _read_comma_decimals(
    decimal_comma: bool,
    vals: list[str],
    share: Callable[[Any], float],
    plain: Any,
    cleaned: Any,
    note: dict[str, Any],
    as_text: Any,
    counts: Any,
    real: Any,
) -> tuple[Any, Any] | None:
    """쉼표로 적은 소수(312,4)를 숫자로 읽는다. 소수인지 목록인지 모르면 없음."""
    import numpy as np

    if decimal_comma:
        dc = np.array([bool(_DECIMAL_COMMA.match(v)) for v in vals])
        if share(dc | plain) >= _MIN_NUMERIC_SHARE and any(
            "," in v and len(v.rsplit(",", 1)[1]) != 3 for v, d in zip(vals, dc, strict=False) if d
        ):
            plain = plain | dc
            cleaned = [v.replace(",", ".") if d else c for v, d, c in zip(vals, dc, cleaned, strict=False)]
            note["decimal_comma"] = True

    elif share(plain) < _MIN_NUMERIC_SHARE:  # 쉼표로 칸을 나눈 파일에 5,12 — 소수(5.12)인지 5번과 12번인지 모른다
        dc = np.array([bool(_DECIMAL_COMMA.match(v)) for v in vals])
        if share(dc) >= 0.9 and share(np.array(["," in v and len(v.rsplit(",", 1)[1]) != 3 for v in vals])) >= 0.5:
            note["comma_or_list"] = True
            return None
        # 312.4 와 312,4 가 한 열에 섞였다. 천 단위 쉼표(1,234)가 하나도 없고 점으로 적은 소수가 있을 때만 소수로 읽는다
        mixed = np.array([d and "," in v and not p for v, d, p in zip(vals, dc, plain, strict=True)])
        grouped = any("," in v for v, p in zip(vals, plain, strict=True) if p)
        points = any(re.fullmatch(r"[-+]?\d+\.\d+", v) for v in vals)
        if mixed.any() and points and not grouped and share(plain | mixed) >= _MIN_NUMERIC_SHARE:
            cleaned = [v.replace(",", ".") if m else c for v, m, c in zip(vals, mixed, cleaned, strict=True)]
            plain = plain | mixed
            note["decimal_mixed"] = {
                "count": int(counts[mixed & real].sum()),
                "examples": [f"{v} → {v.replace(',', '.')}" for v, m in zip(vals, mixed, strict=True) if m][:3],
            }
    return plain, cleaned


def _take_open_dates(
    vals: list[str], blank: Any, maybe: Any, counts: Any, note: dict[str, Any]
) -> tuple[Any, list[str]]:
    """날짜 열의 9999-12-31 을 '아직 끝나지 않음' 표시로 읽어 빈 값으로 둔다."""
    import numpy as np

    endless = np.array([bool(_OPEN_DATE.match(v)) for v in vals], dtype=bool)
    if endless.any():  # 날짜 열의 9999-12-31 은 '아직 끝나지 않음' 표시다
        rest = [
            bool(_LOOKS_DATE.match(v)) for v, b, e in zip(vals, blank | maybe, endless, strict=False) if not (b or e)
        ]
        if not rest or sum(rest) >= 0.95 * len(rest):
            note["open_date"] = int(counts[endless].sum())
            blank |= endless
            vals = ["" if e else v for v, e in zip(vals, endless, strict=False)]
    return blank, vals


def _usual_numbers(texts: list[str], real: Any, note: dict[str, Any], *, european: bool) -> list[str]:
    """열 전체를 보아야 알 수 있는 숫자 표기를 흔한 표기로 바꾼다. 바꾼 것은 note 에 적는다."""
    values = [t for t, r in zip(texts, real, strict=True) if r]
    if not any(ch.isdigit() for t in values[:200] for ch in t):
        return texts
    for code, change in (
        ("triangle_sign", triangles_first),
        ("sign_last", signs_first),
        ("shortened", write_out_short_numbers),
        ("euro_amount", european_amounts),
    ):
        new = change(values)
        if new and sum(_is_number(t) for t in new) >= _MIN_NUMERIC_SHARE * len(new):
            values, note[code] = new, True
    points = points_are_thousands(values, european=european)
    if points == "yes":
        values, note["point_thousands"] = [t.replace(".", "") for t in values], True
    elif points:
        note["point_unsure"] = points.removeprefix("maybe_")
    back = iter(values)
    return [next(back) if r else t for t, r in zip(texts, real, strict=True)]


def convert_column(s: Any, *, decimal_comma: bool) -> tuple[Any, dict[str, Any]]:
    import datetime as dt
    from decimal import Decimal

    import numpy as np
    import pandas as pd

    if isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(s.dtype) and s.dtype != object:
        s = s.astype(object)
    if s.dtype != object:
        if pd.api.types.is_extension_array_dtype(s.dtype) and not isinstance(s.dtype, pd.DatetimeTZDtype):
            if pd.api.types.is_bool_dtype(s.dtype):
                return (s.astype(bool) if s.notna().all() else s.astype(object).where(s.notna(), np.nan)), {}
            if pd.api.types.is_integer_dtype(s.dtype) and s.isna().any() and (s.abs() >= _EXACT).any():
                return s.astype(object).map(str, na_action="ignore").astype(object), {"long_number": True}
            if pd.api.types.is_numeric_dtype(s.dtype):
                return s.astype("int64" if s.notna().all() and pd.api.types.is_integer_dtype(s.dtype) else float), {}
        if isinstance(s.dtype, pd.DatetimeTZDtype):
            return s.dt.tz_localize(None), {}
        return s, {}

    kinds = {type(v) for v in s if v is not None and not (isinstance(v, float) and v != v) and v is not pd.NaT}
    if kinds and not any(issubclass(k, str) for k in kinds):
        if all(issubclass(k, (bool, np.bool_)) for k in kinds):
            return (s.astype(bool) if s.notna().all() else s), {}
        whole = all(issubclass(k, (int, np.integer)) and not issubclass(k, bool) for k in kinds)
        if whole and any(abs(int(v)) >= _EXACT for v in s if isinstance(v, (int, np.integer))):
            return s.map(lambda v: str(int(v)) if isinstance(v, (int, np.integer)) else np.nan), {"long_number": True}
        if all(issubclass(k, (int, float, np.number, Decimal)) and not issubclass(k, bool) for k in kinds):
            return pd.to_numeric(s.map(lambda v: float(v) if isinstance(v, Decimal) else v), errors="coerce"), {}
        if all(issubclass(k, (dt.datetime, dt.date, np.datetime64)) for k in kinds):
            endless = int(s.map(lambda v: getattr(v, "year", 0) == 9999).sum())
            local = s.map(lambda v: v.replace(tzinfo=None) if getattr(v, "tzinfo", None) else v)  # 적힌 그곳의 시각
            return pd.to_datetime(local, errors="coerce"), {"open_date": endless} if endless else {}

    nested = any(issubclass(k, (list, dict, tuple, set, np.ndarray)) for k in kinds)
    if kinds - {str}:

        def txt(v: Any) -> Any:
            if v is None or (isinstance(v, float) and v != v) or v is pd.NaT:
                return ""
            if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
                return str(int(v))
            return str(v)

        s = s.map(txt)
    out, note = _convert_text(s, decimal_comma=decimal_comma)
    if nested:
        note["nested"] = True
    return out, note


def _adds_up(raw: Any, column: int, marked: Any, skip: Any) -> bool:
    """표시된 행의 숫자가 나머지 행들의 합이나 평균과 맞는지 — 바로 앞·뒤 묶음, 또는 다른 열이 같은 묶음끼리."""
    import numpy as np
    import pandas as pd

    n = len(raw)
    if n > 200_000:
        return False
    numbers, keys = [], []
    for j in range(raw.shape[1]):
        if j == column:
            continue
        s = raw.iloc[:, j]
        v = pd.to_numeric(s.astype(str).str.replace(",", "", regex=False), errors="coerce")
        if v.notna().mean() >= 0.8 and s.nunique() > 0.2 * n:
            numbers.append(v.to_numpy(dtype=float))
        elif 1 < s.nunique() <= n / 2:
            keys.append(j)
    if not numbers:
        return False
    use = ~skip
    spot = np.flatnonzero(marked & use)

    def close(a: Any, b: Any) -> Any:
        return np.abs(a - b) <= np.maximum(0.006 * np.abs(b), 0.06)

    def share(parts: Any, rows: Any) -> float:
        """parts: 행마다 묶음 번호(표시된 행은 자기가 맡은 묶음). 맞는 비율 — 숫자 열 가운데 가장 좋은 것."""
        best = 0.0
        for v in numbers:
            d = pd.DataFrame({"p": parts, "v": v, "m": marked})[use]
            g = d[~d["m"]].groupby("p")["v"].agg(["sum", "mean", "size"])
            goal = d[d["m"]].join(g, on="p")
            ok = (close(goal["sum"], goal["v"]) | close(goal["mean"], goal["v"])) & (goal["size"] >= 2)
            best = max(best, float(ok.sum()) / max(len(rows), 1))
        return best

    before = np.cumsum(np.r_[0, marked[:-1]])  # 소계가 묶음의 끝에 있는 표
    after = np.cumsum(marked)  # 소계가 묶음의 처음에 있는 표
    tries = [before, after, np.zeros(n, dtype=int)]
    if keys:
        tries.append(raw.iloc[:, keys].astype(str).groupby(list(raw.columns[keys]), sort=False).ngroup().to_numpy())
    return max(share(t, spot) for t in tries) >= 0.8


def find_total_and_note_rows(raw: Any) -> tuple[list[int], list[int], list[str]]:
    """이름표가 붙은 합계 행과 표 아래 각주 행의 위치, 합계처럼 적혔지만 숫자로 확인되지 않은 이름."""
    import numpy as np
    import pandas as pd

    n = len(raw)
    total = np.zeros(n, dtype=bool)
    filled = np.zeros(n, dtype=int)
    first_filled: Any = None
    unsure: list[str] = []
    # 맨 아래 줄을 볼 때 각주처럼 칸이 거의 빈 줄은 세지 않는다
    filled_rows = raw.notna().to_numpy() & (raw != "").to_numpy()
    filled_rows = filled_rows.sum(axis=1) >= 2
    if not filled_rows.any():
        filled_rows[:] = True
    for j, c in enumerate(raw.columns):
        s = raw[c]
        if s.dtype != object:
            filled += s.notna().to_numpy()
            continue
        codes, uniques = pd.factorize(s, use_na_sentinel=False)
        texts = ["" if u is None or (isinstance(u, float) and u != u) else str(u).strip() for u in uniques]
        filled += np.array([bool(t) for t in texts])[codes]
        labels = [t.rstrip(" :：.") for t in texts]  # '합계:' 도 '합계'다
        named = np.array([0 < len(t) < 20 and bool(_TOTAL_CELL.search(t)) for t in labels], dtype=bool)[codes]
        whole = np.array([0 < len(t) < 20 and bool(_WHOLE_CELL.search(t)) for t in texts], dtype=bool)[codes]
        if 0 < named.mean() <= 0.3:
            total |= named
        elif named.any():
            whole |= named  # 너무 많으면 소계인지 원래 있는 값인지 숫자로 확인한다
        whole &= ~total
        if whole.any() and whole.mean() <= 0.7:
            bottom = whole.sum() == 1 and int(np.flatnonzero(whole)[0]) == int(np.flatnonzero(~total & filled_rows)[-1])
            if bottom or _adds_up(raw, j, whole, total):
                total |= whole
        maybe = np.array([0 < len(t) < 40 and bool(_MAYBE_TOTAL.match(t)) for t in texts], dtype=bool)[codes] & ~total
        if maybe.any() and maybe.mean() <= 0.3:
            if _adds_up(raw, j, maybe, total):
                total |= maybe
            else:
                times = np.bincount(codes[maybe], minlength=len(texts))  # 여러 번 나오면 합계가 아니라 이름이다
                unsure += [t for t, n_rows in zip(texts, times, strict=True) if n_rows == 1]
        if j == 0:
            first_filled = np.array([bool(_NOTE_CELL.match(t)) for t in texts], dtype=bool)[codes]
    note = np.zeros(n, dtype=bool)
    if raw.shape[1] >= 3:
        lonely = (filled == 1) & ~total
        if lonely.mean() <= 0.05:
            note |= lonely
    if first_filled is not None and first_filled.mean() <= 0.05:
        note |= first_filled & (filled <= max(1, raw.shape[1] // 2))
    return np.flatnonzero(total).tolist(), np.flatnonzero(note).tolist(), unsure[:20]
