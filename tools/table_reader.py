"""tools.table_reader — 업로드한 표 파일을 '글자 그대로' 먼저 읽고, 해석한 내역을 함께 돌려준다.

1단계 데이터 진단의 ① 읽기. 원칙은 두 가지다.

- 멋대로 바꾸지 않는다: 앞자리 0(``00123``)·긴 번호·단위가 섞인 값은 글자로 남긴다.
- 바꿨으면 알린다: 인코딩·구분 기호·제목 줄·숨은 결측·천 단위 쉼표·단위 제거를 ``info`` 에 적는다.

모든 분석 단계가 ``tools.file_store`` 를 거쳐 이 결과를 쓰므로, 진단한 표와 학습한 표가 항상 같다.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import zipfile
from collections.abc import Callable
from typing import Any

from tools import table_size
from tools.file_bundle import read_manifest
from tools.number_spelling import (
    MONEY,
    european_amounts,
    lengthened,
    limit_in,
    plain_spelling,
    plus_is_a_grade,
    points_are_thousands,
    signs_first,
)
from tools.table_combine import (
    base_of,
    combine_name,
    join_one,
    label_of,
    offers_for,
    parse_combine,
    plain,
    stack_gap,
)
from tools.table_finder import (
    STATUS_WORD,
    UNDER,
    Part,
    drop_repeated_headers,
    has_second_header,
    has_titled_section,
    join_parts,
    looks_like_data,
    pick_table,
    split_grid,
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

_DATABASE_BLANK = re.compile(r"(?m)(?:^|(?<=[,;\t|]))\\N(?=[,;\t|\r\n]|\Z)")
_EXACT = 10**15  # 소수로 바꾸면 끝자리가 뭉개져 서로 다른 번호가 같아지는 크기
_MIN_NUMERIC_SHARE = 0.95  # 이 비율 이상이 숫자면 숫자 열로 본다(나머지는 '섞인 값'으로 알린다)
_EXCEL_ROW_LIMITS = (1_048_576, 65_536)


class TableReadError(ValueError):
    """표로 읽을 수 없는 파일. 메시지는 사용자에게 그대로 보여 준다. file: 여러 파일 가운데 문제인 파일."""

    def __init__(self, message: str = "", file: str | None = None) -> None:
        super().__init__(message)
        self.file = file


# ---------------------------------------------------------------------------
# 글자 해독
# ---------------------------------------------------------------------------
def _decode(body: bytes) -> tuple[str, str]:
    if body.startswith((b"\xff\xfe", b"\xfe\xff")):
        return body.decode("utf-16"), "utf-16"
    for enc in ("utf-8-sig", "cp949"):
        try:
            return _newlines(body.decode(enc)), enc.replace("-sig", "")
        except UnicodeDecodeError:
            continue
    text = body.decode("utf-8", errors="replace")
    if text.count("�") <= max(3, len(text) // 1000):  # 몇 글자만 깨진 utf-8
        return text, "utf-8(일부 깨짐)"
    try:
        import chardet

        enc = (chardet.detect(body[:65536]) or {}).get("encoding") or "latin-1"
        return body.decode(enc), f"{enc.lower()}(추정)"
    except Exception:  # noqa: BLE001
        return body.decode("latin-1"), "latin-1(추정)"


def _newlines(text: str) -> str:
    """줄바꿈이 CR 하나뿐인 옛 매킨토시 파일."""
    return text if "\n" in text else text.replace("\r", "\n")


def _is_number(text: str) -> bool:
    return bool(_NUM.match(text))


def _is_amount(text: str) -> bool:
    """숫자이거나, 돈·단위 표시가 붙은 숫자인지."""
    return _is_number(text) or bool(_UNIT_NUM.match(text))


def _is_money(text: str) -> bool:
    return bool(re.search(MONEY, text)) and _is_amount(text)


def _is_blank(text: str) -> bool:
    low = text.strip().lower()
    return low in _BLANK_TOKENS or low in _MAYBE_BLANK_TOKENS


# ---------------------------------------------------------------------------
# 제목 줄 찾기
# ---------------------------------------------------------------------------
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
        if len(named) >= len(numbers) or not any(STATUS_WORD.search(top[j]) for j in named) or _in_order(numbers):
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
        first = next(
            (i for i, r in enumerate(cells[:30]) if sum(_is_number(r[j]) for j in numeric) / len(numeric) >= 0.5), None
        )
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
            return above[-1]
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


def _names_above_units(rows: list[list[str]], k: int, width: int, info: dict[str, Any]) -> list[str]:
    """제목 줄의 이름들. 바로 위에 진짜 제목이 있고 k 줄은 '(원)', '(세)' 같은 단위뿐이면 위 줄을 쓴다."""
    row = (rows[k] + [""] * width)[:width]
    filled = [c.strip() for c in row if c.strip()]
    units = sum(bool(re.fullmatch(r"[(\[].{0,12}[)\]]", c)) or c.lower() in _UNIT_WORDS for c in filled)
    if k > 0 and filled and (units == len(filled) or (units >= 2 and units >= 0.5 * len(filled))):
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


def _header(rows: list[list[str]], width: int, info: dict[str, Any]) -> tuple[int | None, list[str]]:
    """(제목 줄의 위치 — 없으면 None, 열 이름들)."""
    two = _two_row_names(rows, width)
    if two:
        info["two_row_header"] = True
        skipped = rows[: two[0] - 1]
        k, names = two
    else:
        k = _find_header(rows, width, info)
        names = _names_above_units(rows, k, width, info) if k is not None else [f"열{j + 1}" for j in range(width)]
        skipped = rows[: max(0, (k or 0) - bool(info.get("unit_row")))]
    info["skipped_lines"] = [" ".join(c for c in r if c.strip())[:80] for r in skipped][:5]
    names, info["renamed_columns"] = _unique_names(names)
    return k, names


def _names_for_short_header(header: list[str], rows: list[list[str]], width: int, info: dict[str, Any]) -> list[str]:
    """이름이 자료보다 하나 적다 — 첫 칸(줄 이름)의 이름이 없는 것인지, 마지막 칸의 이름이 빠진 것인지 가린다.

    R 같은 프로그램은 줄 이름을 적으면서 그 열의 이름은 적지 않는다. 그대로 읽으면 모든 이름이 한 칸씩 밀린다.
    """
    full = [r for r in rows if len(r) == width]
    first, last = [r[0].strip() for r in full], [r[-1].strip() for r in full]
    names = [c.strip() for c in header]
    if not any(last):  # 줄 끝에 구분 기호가 하나 더 있을 뿐이다
        return _unique_names([*names, ""])[0]
    distinct = len(first) >= 3 and all(first) and len(set(first)) == len(first)
    numbered = distinct and all(v.isdigit() for v in first) and len({int(v) - i for i, v in enumerate(first)}) == 1
    starts_with_number_name = bool(
        re.search(r"(?i)(?:^|[_\s-])(?:id|no|num|index|idx|key)$|번호$|순번$|^(?:이름|name)$", names[0])
    )
    if distinct and not starts_with_number_name and (numbered or not all(_is_number(v) for v in first)):
        info["row_names" if numbered else "row_names_maybe"] = names[0]
        return _unique_names(["줄 이름", *names])[0]
    info["last_name_missing"] = names[-1]
    return _unique_names([*names, "이름 없는 열"])[0]


def _unique_names(names: list[str]) -> tuple[list[str], list[str]]:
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


# ---------------------------------------------------------------------------
# 형식별 읽기 → (글자 그대로의 표, 읽은 내역)
# ---------------------------------------------------------------------------
def _read_html(text: str, info: dict[str, Any]) -> Any:
    """웹 표. 사내 시스템이 '.xls' 이름으로 내주는 파일은 속이 웹 표인 경우가 많다."""
    import pandas as pd
    from lxml import html

    def cells(row: Any) -> list[str | None]:
        out: list[str | None] = []
        for c in row.xpath("./td|./th"):
            span = c.get("colspan") or "1"
            value = " ".join(c.text_content().split()) or None
            out += [value] * (min(int(span), 100) if span.isdigit() else 1)
        return out

    try:
        doc = html.fromstring(text.encode("utf-8"), parser=html.HTMLParser(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        raise TableReadError("웹 문서(HTML/XML)가 깨져 있어 읽을 수 없습니다.") from e
    tables = [[cells(r) for r in t.xpath("./tr|./thead/tr|./tbody/tr|./tfoot/tr")] for t in doc.iter("table")]
    if not any(tables):
        raise TableReadError("웹 문서(HTML/XML) 안에서 표를 찾지 못했습니다.")
    return _grid_to_table(pd.DataFrame(max(tables, key=lambda rows: sum(map(len, rows)))), info)


def _split_text(text: str, style: dict[str, Any], raw: Any, info: dict[str, Any], file_bytes: int) -> list[Part]:
    """쉼표로 나눈 파일 하나에 표가 여럿이면 나눈다. 그럴 낌새(칸 수가 다름·빈 열·중간의 제목 줄)가 있을 때만 본다."""
    import pandas as pd

    empty = any(str(c).startswith("Unnamed: ") and (raw.iloc[:, j] == "").all() for j, c in enumerate(raw.columns))
    section = has_second_header(raw) or has_titled_section(raw)
    if not (info.get("ragged_rows") or empty or section):
        return []
    if not table_size.can_split(len(raw), raw.shape[1], file_bytes):
        # 나누려면 표 전체를 한 벌 더 만들어야 한다. 칸 수가 다른 줄·빈 열(줄 끝 쉼표)만으로는 섞인 표라 할 수 없다
        if section:
            raise TableReadError(
                "한 파일에 표가 여러 개 섞여 있는 것 같지만, 파일이 커서 나눠 읽으면 메모리 범위를 넘습니다. "
                "표마다 따로 저장해 다시 올려 주세요."
            )
        return []
    rows = list(csv.reader(io.StringIO(text), delimiter=info["delimiter"], **style))
    width = max(map(len, rows))
    if width > 5000:
        return []
    grid = pd.DataFrame([[c if c.strip() else None for c in r] + [None] * (width - len(r)) for r in rows], dtype=object)
    blocks = split_grid(grid, info)
    return _grids_to_parts(blocks, "", "part", {k: info.get(k) for k in ("format", "encoding", "delimiter")})


def _grids_to_parts(blocks: list[Any], name: str, kind: str, base: dict[str, Any]) -> list[Part]:
    """격자마다 표 하나로 읽는다. 표로 읽히지 않는 덩어리는 뺀다."""
    if len(blocks) < 2:
        return []
    parts = []
    for block in blocks:
        info = {"sheets": [], "skipped_lines": [], "ragged_rows": 0, "truncated": None, **base}
        try:
            raw = drop_repeated_headers(_grid_to_table(block, info), info)
        except TableReadError:
            continue
        label = f"표 {len(parts) + 1}"
        parts.append(Part(f"{name}{UNDER}{label}" if name else label, kind, raw, info))
    return parts if len(parts) > 1 else []


_JSON_START = re.compile(r"\s*(?:\{\s*[\"}]|\[\s*[\[{])")


def _text_parts(body: bytes, info: dict[str, Any]) -> list[Part]:
    if _JSON_START.match(_decode(body)[0][:2000]):  # 이름만 CSV 이고 속은 JSON 인 파일
        info["format"] = "json"
        return _json_parts(body, info)
    raw = _read_text(body, info)
    parts = _split_text(info.pop("text"), info.pop("style"), raw, info, len(body)) if "text" in info else []
    return parts or [Part("", "file", drop_repeated_headers(raw, info), info)]


def _tabs_for_spaces(text: str) -> str | None:
    """빈칸으로 칸을 나눈 글이면 탭으로 바꾼 글. 줄마다 칸 수가 같아야 표로 본다 — 문장은 낱말 수가 제각각이다."""
    rows = [re.split(r"\s+", line.strip()) for line in text.splitlines() if line.strip()]
    sizes = [len(r) for r in rows]
    if len(rows) < 3 or "\t" in text:
        return None
    width = max(set(sizes), key=sizes.count)
    if width < 2 or sizes.count(width) < 0.95 * len(sizes) or max(sizes) > width:
        return None
    return "\n".join("\t".join(r) for r in rows)


_SETTING = re.compile(r"\s*(?:[\w.\-]+\s*=.*|\[[^\],]+\]\s*|[#;].*)\Z")


def _reject_settings(text: str) -> None:
    """``이름 = 값`` 이나 ``[묶음]`` 만 적힌 설정 파일인지 — 구분 기호가 우연히 맞아도 표가 아니다."""
    lines = [line for line in text[:50_000].splitlines() if line.strip()][:300]
    pairs = [line.split("=", 1)[0].strip() for line in lines if "=" in line]
    if len(lines) >= 3 and all(_SETTING.match(line) for line in lines) and len(pairs) >= 0.5 * len(lines):
        raise TableReadError("표가 아니라 설정을 적은 파일로 보입니다. 행과 열로 된 자료를 올려 주세요.")


def _first_lines(head: str, sep: str, style: dict[str, Any]) -> list[tuple[int, list[str]]]:
    """이 구분 기호로 나눠 본 앞쪽 줄들 [(파일의 몇째 줄인지, 칸들)]. 나눌 수 없으면 빈 목록."""
    reader, rows, prev = csv.reader(io.StringIO(head), delimiter=sep, **style), [], 0
    try:
        for r in reader:
            if any(c.strip() for c in r):
                rows.append((prev, r))
            prev = reader.line_num
            if len(rows) >= 400:
                break
    except csv.Error:
        return []
    return rows


def _all_fit(rows: list[tuple[int, list[str]]], width: int) -> bool:
    """제목 줄과 거의 모든 줄의 칸 수가 같은지."""
    return len(rows[0][1]) == width and sum(len(r) == width for _, r in rows) >= 0.95 * len(rows)


def _read_text(body: bytes, info: dict[str, Any]) -> Any:
    import pandas as pd

    text, info["encoding"] = _decode(body)
    if not text.strip():
        raise TableReadError("빈 파일입니다.")
    if re.match(r"\s*<(?:!doctype|!--|html|head|meta|body|table|\?xml)", text[:200], re.I):
        return _read_html(text, info)

    _reject_settings(text)
    if "\\N" in text:  # 데이터베이스가 빈 값으로 내보낸 \N — 역슬래시를 먼저 풀면 글자 'N'이 되어 버린다
        text = _DATABASE_BLANK.sub("", text)

    head = text[:200_000]
    if len(text) > len(head):
        head = head[: head.rfind("\n") + 1] or head
    csv.field_size_limit(10_000_000)
    best: tuple[float, str, int, list[tuple[int, list[str]]]] | None = None
    escape: dict[str, Any] = {}
    # 따옴표를 \\" 로 적은 파일인지는, 그렇게 읽을 때 줄마다 칸 수가 더 잘 맞는지로 안다
    styles: list[dict[str, Any]] = [{}]
    if '\\"' in head:
        styles.append({"escapechar": "\\"})
    if re.search(r'[,;\t|] +"', head):  # 구분 기호 뒤에 빈칸을 두고 따옴표를 연 파일
        styles.append({"skipinitialspace": True})
    if re.search(r"(?m)(?:^|[,;\t|])'[^'\n]*'(?=[,;\t|]|\r?$)", head):  # 작은따옴표로 묶은 파일
        styles.append({"quotechar": "'"})
    for sep, style in ((s, k) for s in ",;\t|" for k in styles):
        rows = _first_lines(head, sep, style)
        if not rows:
            continue
        sizes = [len(r) for _, r in rows]
        width = max(set(sizes), key=lambda w: (sizes.count(w), w))
        score = (sizes.count(width) / len(sizes)) * (1 + width**0.5) if width > 1 else 0.0
        fits = width > 1 and _all_fit(rows, width)
        better = bool(style) and fits and best is not None and best[1] == sep and not _all_fit(best[3], best[2])
        if best is None or score > best[0] or better:
            best, escape = (score, sep, width, rows), style
    if best is None or sum(len(r) == best[2] for _, r in best[3]) < 0.6 * len(best[3]):
        # 줄마다 칸 수가 제각각이다 — 문장 속 쉼표를 구분 기호로 잘못 본 것이고, 빈칸으로 나눈 파일일 수 있다
        spaced = _first_lines(head, " ", {"skipinitialspace": True})
        if spaced and len(spaced[0][1]) > 2 and _all_fit(spaced, len(spaced[0][1])):
            best, escape = (0.0, " ", len(spaced[0][1]), spaced), {"skipinitialspace": True}
    if best is None or best[2] < 2:
        tabbed = _tabs_for_spaces(text)
        if tabbed:
            return _read_text(tabbed.encode(), info)
        raise TableReadError("열이 하나뿐이거나 구분 기호를 찾을 수 없어 표로 읽을 수 없습니다.")
    _, sep, width, rows = best
    info["delimiter"] = sep

    lines = [r for _, r in rows]
    k, names = _header(lines, width, info)
    if k is not None and len(lines[k]) == width - 1 and not info.get("two_row_header"):
        names = _names_for_short_header(lines[k], lines[k + 1 :], width, info)
    start_line = rows[k][0] if k is not None else rows[0][0]
    info["header_row"] = start_line + 1 if k is not None else None
    data_line = rows[k + 1][0] if k is not None and k + 1 < len(rows) else (start_line if k is None else None)
    if data_line is None:
        raise TableReadError("제목 줄만 있고 자료가 없습니다.")

    body_text = text
    if data_line:
        pos = 0
        for _ in range(data_line):
            nxt = body_text.find("\n", pos)
            if nxt < 0:
                break
            pos = nxt + 1
        body_text = body_text[pos:]
    mark = escape.get("quotechar", '"')
    if (body_text.replace('\\"', "") if "escapechar" in escape else body_text).count(mark) % 2 and mark == '"':
        info["truncated"] = "따옴표가 닫히지 않은 채 끝나, 파일이 중간에 잘렸을 수 있습니다."
    try:
        raw = pd.read_csv(
            io.StringIO(body_text),
            sep=sep,
            header=None,
            dtype=str,
            keep_default_na=False,
            na_filter=False,
            index_col=False,
            **escape,
        )
        if raw.shape[1] != width:
            raise ValueError("폭 불일치")
        raw.columns = names
        # pandas 는 칸이 모자란 줄을 말없이 빈 값으로 채운다 — 구분 기호 수가 맞지 않을 때만 세어 알린다
        if '"' in body_text or body_text.count(sep) < len(raw) * (width - 1):
            if (raw.iloc[:, -1] == "").any():
                lines = csv.reader(io.StringIO(body_text), delimiter=sep, **escape)
                info["ragged_rows"] = sum(len(r) < width for r in lines if any(c.strip() for c in r))
    except Exception:  # noqa: BLE001 — 칸 수가 들쭉날쭉한 파일은 한 줄씩 읽는다
        fixed, ragged = [], 0
        for r in csv.reader(io.StringIO(body_text), delimiter=sep, **escape):
            if not any(c.strip() for c in r):
                continue
            ragged += len(r) != width
            fixed.append((r + [""] * width)[:width])
        raw = pd.DataFrame(fixed, columns=names, dtype=str)
        info["ragged_rows"] = ragged
    info["text"], info["style"] = text, escape
    return raw.fillna("") if raw.isna().any(axis=None) else raw  # 칸이 모자란 줄


def _grid_to_table(grid: Any, info: dict[str, Any]) -> Any:
    """엑셀 시트(제목 줄 위치를 모르는 격자) → 표."""
    import pandas as pd

    grid = grid.dropna(how="all").dropna(how="all", axis=1)
    if grid.empty:
        raise TableReadError("빈 시트입니다.")
    if grid.shape[1] < 2:
        raise TableReadError("열이 하나뿐이라 표로 읽을 수 없습니다.")

    def txt(v: Any) -> str:
        if v is None or (isinstance(v, float) and v != v) or v is pd.NaT:
            return ""
        return str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)

    sample = [[txt(v) for v in r] for r in grid.head(400).itertuples(index=False)]
    k, names = _header(sample, grid.shape[1], info)
    info["header_row"] = int(grid.index[k]) + 1 if k is not None else None
    out = grid.iloc[(k + 1) if k is not None else 0 :].reset_index(drop=True)
    out.columns = names
    return out


def _excel_parts(body: bytes, info: dict[str, Any]) -> list[Part]:
    """엑셀 파일 안의 모든 표 — 시트마다, 한 시트에 여러 표가 있으면 그 표마다."""
    import pandas as pd

    try:
        sheets = pd.read_excel(
            io.BytesIO(body), sheet_name=None, header=None, dtype=object, keep_default_na=False, na_values=[""]
        )
    except ImportError:
        raise  # 프로그램이 빠진 것이지 파일 탓이 아니다
    except Exception as e:  # noqa: BLE001
        raise TableReadError("엑셀 파일을 열 수 없습니다. 암호가 걸렸거나 파일이 깨졌습니다.") from e
    sizes = {str(n): s.dropna(how="all").dropna(how="all", axis=1).shape for n, s in sheets.items()}
    info["sheets"] = [{"name": n, "rows": r, "cols": c} for n, (r, c) in sizes.items()]
    layout = _sheet_layouts(body)
    parts: list[Part] = []
    problem: TableReadError | None = None
    for key, grid in sheets.items():
        name = str(key)
        hidden, xml = layout.get(name, (False, b""))
        own = {**info, "skipped_lines": [], "hidden_sheet": hidden, "hidden_rows": _hidden_rows(xml, len(grid))}
        own["merged_cells"], own["merged_numbers"] = _fill_merged(xml, grid)
        if len(grid) in _EXCEL_ROW_LIMITS:
            own["truncated"] = f"엑셀 한 시트의 최대 행 수({len(grid):,})와 같아, 자료가 잘렸을 수 있습니다."
        several = _grids_to_parts(split_grid(grid, own), name, "part", own)
        if not several:
            try:
                several = [Part(name, "sheet", drop_repeated_headers(_grid_to_table(grid, own), own), own)]
            except TableReadError as e:
                problem = problem or e
                continue
        for p in several:
            p.hidden = hidden
        parts += several
    if not parts:
        raise problem or TableReadError("빈 파일입니다.")
    return parts


def _sheet_layouts(body: bytes) -> dict[str, tuple[bool, bytes]]:
    """시트 이름 → (숨긴 시트인지, 시트의 모양을 적은 글). 옛 .xls 이거나 구조가 다른 파일은 빈 결과."""
    from xml.etree import ElementTree

    def tag(e: Any) -> str:
        return e.tag.rsplit("}", 1)[-1]

    out: dict[str, tuple[bool, bytes]] = {}
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as zf:
            book = ElementTree.fromstring(zf.read("xl/workbook.xml"))
            links = ElementTree.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            paths = {r.get("Id"): str(r.get("Target")).lstrip("/") for r in links}
            for s in book.iter():
                if tag(s) == "sheet":
                    path = paths[next(v for k, v in s.attrib.items() if k.endswith("}id"))]
                    xml = zf.read(path if path.startswith("xl/") else f"xl/{path}")
                    out[str(s.get("name"))] = s.get("state", "visible") != "visible", xml
    except Exception:  # noqa: BLE001
        return out
    return out


def _hidden_rows(xml: bytes, rows: int) -> int:
    found = {int(m[1]) for m in re.finditer(rb'<(?:\w+:)?row [^>]*?\br="(\d+)"[^>]*\bhidden="(?:1|true)"', xml)}
    return sum(r <= rows for r in found)


def _fill_merged(xml: bytes, grid: Any) -> tuple[int, int]:
    """세로로 병합된 칸은 첫 칸에만 값이 있다 — 아래 칸까지 같은 값으로 채운다. (채운 병합 수, 그중 숫자였던 수)."""

    def column(letters: str) -> int:
        n = 0
        for ch in letters:
            n = n * 26 + ord(ch) - 64
        return n - 1

    filled = numbers = 0
    for m in re.finditer(rb'<(?:\w+:)?mergeCell ref="([A-Z]+)(\d+):[A-Z]+(\d+)"', xml):
        col, top, bottom = column(m[1].decode()), int(m[2]) - 1, int(m[3])
        if bottom - top > 1 and top < len(grid) and col < grid.shape[1]:
            grid.iloc[top:bottom, col] = grid.iat[top, col]
            filled += 1
            numbers += isinstance(grid.iat[top, col], (int, float)) and grid.iat[top, col] == grid.iat[top, col]
    return filled, numbers


def _write_out_nested(df: Any) -> Any:
    """칸 안에 든 목록·묶음을 글자로 적는다. 그대로 두면 값을 셀 수도 견줄 수도 없다."""
    import numpy as np

    def text(v: Any) -> Any:
        v = v.tolist() if isinstance(v, np.ndarray) else list(v) if isinstance(v, (tuple, set)) else v
        if isinstance(v, list) and not any(isinstance(x, (list, dict)) for x in v):
            return ", ".join(str(x) for x in v) or None
        return json.dumps(v, ensure_ascii=False, default=str) if isinstance(v, (list, dict)) else v

    for i in range(df.shape[1]):
        s = df.iloc[:, i]
        if s.dtype == object and s.map(lambda v: isinstance(v, (list, dict, tuple, set, np.ndarray))).any():
            df.isetitem(i, s.map(text))
    return df


def _whole(digits: str) -> int | str:
    """긴 번호는 글자로 둔다 — 빈칸이 섞이면 소수로 바뀌면서 서로 다른 번호가 같아진다."""
    return digits if len(digits.lstrip("-")) >= 16 else int(digits)


_DEEPEST = 6  # JSON 안으로 들어가 보는 겹 수


def _record_lists(obj: dict[str, Any]) -> dict[str, list[Any]]:
    """{이름: 줄 목록}. 몇 겹 안쪽(``{"response": {"body": {"items": [...]}}}``)에 있어도 찾는다."""
    out: dict[str, list[Any]] = {}
    inside = [("", obj, 0)]
    while inside:
        path, box, deep = inside.pop(0)
        for name, v in box.items():
            where = f"{path}{name}"
            if isinstance(v, dict) and deep < _DEEPEST:
                inside.append((f"{where}.", v, deep + 1))
            elif isinstance(v, list) and any(isinstance(x, dict) for x in v[:50]):
                out[where] = [x for x in v if isinstance(x, dict)]
    return out


def _keyed_rows(obj: dict[str, Any]) -> list[dict[str, Any]] | None:
    """번호마다 한 줄인 모양(``{"A001": {...}, "A002": {...}}``)이면 줄 목록. 아니면 None."""
    rows = list(obj.values())
    if len(rows) < 10 or not all(isinstance(v, dict) and v for v in rows) or len(rows) <= len(rows[0]):
        return None
    alike = sum(v.keys() == rows[0].keys() for v in rows) >= 0.5 * len(rows)
    return [{"key": k, **v} for k, v in obj.items()] if alike else None


def _json_parts(body: bytes, info: dict[str, Any]) -> list[Part]:
    """JSON 안의 모든 표. 목록이 여럿이면 하나만 조용히 고르지 않고 모두 내놓는다."""
    text, info["encoding"] = _decode(body)
    try:
        obj = json.loads(text, parse_int=_whole)
    except json.JSONDecodeError:
        try:  # 한 줄에 하나씩 적은 JSON
            obj = [json.loads(line, parse_int=_whole) for line in text.splitlines() if line.strip()]
        except json.JSONDecodeError as e:
            raise TableReadError("JSON 형식이 깨져 있어 읽을 수 없습니다.") from e
    obj = (_keyed_rows(obj) or obj) if isinstance(obj, dict) else obj
    lists = _record_lists(obj) if isinstance(obj, dict) else {}
    if len(lists) > 1:
        return [Part(name, "part", _records_to_table(rows, own := dict(info)), own) for name, rows in lists.items()]
    return [Part("", "file", _records_to_table(next(iter(lists.values()), obj), info), info)]


def _records_to_table(obj: Any, info: dict[str, Any]) -> Any:
    import pandas as pd

    try:
        if isinstance(obj, list) and obj and all(isinstance(r, dict) for r in obj):
            df = pd.json_normalize(obj)
        else:
            df = pd.DataFrame(obj)
    except Exception as e:  # noqa: BLE001
        raise TableReadError("JSON 안에서 표 모양의 자료를 찾지 못했습니다.") from e
    df = df.reset_index(drop=True)
    df.columns, info["renamed_columns"] = _unique_names([str(c) for c in df.columns])
    return _write_out_nested(df)


_TABLE_FILES = (".csv", ".tsv", ".txt", ".xlsx", ".xls", ".json", ".parquet")


def _zip_parts(body: bytes) -> list[Part]:
    """압축 파일 안의 모든 표."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(body))
    except zipfile.BadZipFile as e:
        raise TableReadError("압축 파일이 깨져 있어 열 수 없습니다.") from e
    with zf:
        manifest = read_manifest(zf)
        if manifest is not None:  # 함께 올린 파일들 — 하나도 말없이 빼지 않는다
            return _bundle_parts(zf, manifest)
        members = [
            i for i in zf.infolist()
            if i.filename.lower().endswith(_TABLE_FILES) and not i.filename.startswith("__MACOSX")
        ]  # fmt: skip
        if not members:
            raise TableReadError("압축 파일 안에 표 파일(CSV·엑셀 등)이 없습니다.")
        members.sort(key=lambda i: -i.file_size)
        if members[0].file_size > 1_000_000_000:
            raise TableReadError("압축을 푼 크기가 너무 큽니다(1GB 초과).")
        read: list[Any] = []
        for m in members:  # 큰 것부터. 표는 풀면 파일의 몇 배가 되므로 모두 합쳐 100MB 까지만 연다
            if read and (len(read) >= 100 or sum(i.file_size for i in read) + m.file_size > 100_000_000):
                break
            read.append(m)
        short = [i.filename.rsplit("/", 1)[-1] for i in members]
        parts: list[Part] = []
        problem: TableReadError | None = None
        skipped = [i.filename for i in members[len(read) :]]
        used = 0
        for m in sorted(read, key=zf.infolist().index):
            base = m.filename.rsplit("/", 1)[-1]
            name = base if short.count(base) == 1 else m.filename
            try:
                data, ext = zf.read(m), m.filename.rsplit(".", 1)[-1]
                need = table_size.memory_before_reading(data, ext)
                if parts and used + need > table_size.MAX_MEMORY:  # 함께 읽으면 메모리 범위를 넘는 표는 열지 않는다
                    skipped.append(m.filename)
                    continue
                used += need
                inner = _find_parts(data, ext)
            except (RuntimeError, zipfile.BadZipFile) as e:  # RuntimeError = 암호가 걸린 압축
                raise TableReadError("압축 파일에 암호가 걸렸거나 깨져 있어 열 수 없습니다.") from e
            except TableReadError as e:
                problem = problem or e
                skipped.append(m.filename)
                continue
            for p in inner:
                p.info["member"] = m.filename
                if len(inner) == 1:
                    p.inner, p.name, p.kind = p.name, name, "file"
                else:
                    p.name = f"{name}{UNDER}{p.name}"
            parts += inner
    if not parts:
        raise problem or TableReadError("압축 파일 안에 표가 없습니다.")
    if len(members) == 1 and len(parts) == 1:
        parts[0].name = ""
    for p in parts:
        p.info.update(members=[i.filename for i in members], skipped_members=skipped)
    return parts


def _bundle_parts(zf: zipfile.ZipFile, manifest: dict[str, Any]) -> list[Part]:
    """함께 올린 파일 묶음 안의 모든 표. 읽을 수 없거나 범위를 넘는 파일이 있으면 이유와 함께 거절한다."""
    names = [str(f.get("name")) for f in manifest["files"]]
    have = set(zf.namelist())
    lost = [n for n in names if n not in have]
    if lost:
        raise TableReadError(f"함께 올린 파일을 찾을 수 없습니다: {', '.join(lost[:5])}. 다시 올려 주세요.")
    bodies, need = {}, []
    for n in names:
        bodies[n] = zf.read(n)
        need.append(table_size.memory_before_reading(bodies[n], n.rsplit(".", 1)[-1]))
    if table_size.bundle_memory(need) > table_size.MAX_MEMORY:
        raise TableReadError(
            "모든 파일을 읽어 합치려면 메모리가 약"
            f" {table_size.bundle_memory(need) / table_size.GIB:.2f} GiB 들 것으로 계산되어"
            f" 받을 수 있는 범위({table_size.MAX_MEMORY / table_size.GIB:.0f} GiB 이하)를 넘습니다."
        )
    parts: list[Part] = []
    for n in names:
        try:
            inner = _find_parts(bodies.pop(n), n.rsplit(".", 1)[-1])
        except TableReadError as e:
            raise TableReadError(f"'{n}' 을(를) 읽을 수 없습니다: {e}", file=n) from e
        for p in inner:
            p.info["member"] = n
            if len(inner) == 1:
                p.inner, p.name, p.kind = p.name, n, "file"
            else:
                p.name = f"{n}{UNDER}{p.name}"
            p.info["bundle"] = names
        parts += inner
    return parts


def _find_parts(body: bytes, fmt: str) -> list[Part]:
    """파일 안의 모든 표(값을 바꾸지 않은 그대로)."""
    import pandas as pd

    fmt = fmt.lower().lstrip(".")
    info: dict[str, Any] = {"format": fmt, "sheets": [], "skipped_lines": [], "ragged_rows": 0, "truncated": None}
    if fmt == "zip":
        return _zip_parts(body)
    table_size.check_before_reading(body, fmt, TableReadError)
    really_excel = body[:4] in (b"PK\x03\x04", b"\xd0\xcf\x11\xe0")
    if really_excel and fmt in ("csv", "tsv", "txt", "html"):  # 이름만 바꾼 엑셀 파일
        fmt = "xlsx"
    if fmt in ("csv", "tsv", "txt", "html") or (fmt in ("xlsx", "xls") and not really_excel):
        return _text_parts(body, info)  # 이름만 엑셀이고 속은 글자인 파일도 여기로
    if fmt in ("xlsx", "xls"):
        return _excel_parts(body, info)
    if fmt == "json":
        return _json_parts(body, info)
    elif fmt == "parquet":
        try:
            raw = pd.read_parquet(io.BytesIO(body))
            raw = raw.reset_index(drop=not any(n is not None for n in raw.index.names))  # 이름 있는 색인은 열이다
            raw = _write_out_nested(raw)
        except ImportError:
            raise  # 프로그램이 빠진 것이지 파일 탓이 아니다
        except Exception as e:  # noqa: BLE001
            raise TableReadError("parquet 파일을 열 수 없습니다. 파일이 깨졌거나 형식이 다릅니다.") from e
        raw.columns, info["renamed_columns"] = _unique_names([str(c) for c in raw.columns])
    else:
        raise TableReadError(f"표로 읽을 수 없는 파일 형식입니다: {fmt}")
    return [Part("", "file", raw, info)]


def read_raw(body: bytes, fmt: str, *, sheet: str | None = None) -> tuple[Any, dict[str, Any]]:
    """파일 → (값을 바꾸지 않은 표, 읽은 내역). sheet 는 고른 표의 이름 — 없으면 가장 큰 표를 읽는다.

    함께 올린 파일 묶음이면 sheet 는 기준 표 이름이거나 합치는 법(``tools.table_combine``)이다.
    """
    parts = _find_parts(body, fmt)
    if parts and parts[0].info.get("bundle"):
        raw, info = _pick_in_bundle(parts, sheet)
    else:
        raw, info = pick_table(parts, sheet, TableReadError)
    per_cell = info.get("format") in ("xlsx", "xls", "parquet") or fmt.lower().lstrip(".") == "zip"
    chosen = sheet is not None
    try:
        later = table_size.check_after_reading(raw, info, len(body), TableReadError, chosen=chosen, excel=per_cell)
    except TableReadError as e:
        if info.get("combined"):
            text = str(e).replace(" 다시 올려 주세요.", " 다시 올리거나, 잇는 표를 줄여 주세요.")
            raise TableReadError(f"표를 합치면 {text}") from e
        raise
    if later:  # 이 표는 열이 너무 많다 — 범위 안의 다른 표를 고르게 한다(고른 뒤 다시 본다)
        info["table_question"] = {**(info.get("table_question") or {}), "must": True}
        info["columns_unchecked"] = True
    return raw, info


def _not_tables(parts: list[Part], usable: list[Part]) -> list[str]:
    """함께 올린 파일 안에서 표로 읽지 못한 시트·조각 — 말없이 빼지 않고 알린다."""
    kept = {id(p) for p in usable}
    out = [p.name for p in parts if id(p) not in kept]
    inner: dict[str, list[str]] = {}
    for p in parts:
        inner.setdefault(str(p.info.get("member")), []).append(p.inner or p.name.split(UNDER, 1)[-1])
    for member, names in inner.items():
        sheets = next((p.info.get("sheets") or [] for p in parts if p.info.get("member") == member), [])
        for sh in sheets:
            n = str(sh.get("name"))
            if not any(x == n or x.startswith(n + UNDER) for x in names):
                out.append(f"{member}{UNDER}{n}")
    return sorted(set(out))


def _pick_in_bundle(parts: list[Part], sheet: str | None) -> tuple[Any, dict[str, Any]]:
    """함께 올린 파일들에서 기준 표를 고르고, 다른 표를 어떻게 이을 수 있는지 적는다. 합치는 법이면 그대로 합친다.

    AI 가 혼자 하는 것은 열 구성이 똑같은 표 이어 붙이기뿐이다. 다른 표를 잇는 것은 사람이 확인한다.
    """
    usable = [p for p in parts if p.raw.shape[1] >= 2 and len(p.raw)] or parts
    groups: dict[frozenset[str], list[Part]] = {}
    for p in usable:
        groups.setdefault(frozenset(plain(c) for c in p.raw.columns), []).append(p)
    # 같은 열인데 한쪽에서만 비어 있는 무리(평가용 파일의 맞힐 값)는 이어 붙인 표를 고를 거리로 내놓지 않는다 — 묻는다
    stacks = [g for g in groups.values() if len(g) >= 2 and not any(stack_gap(g[0].raw, p.raw, p.name) for p in g[1:])]
    tables = [
        {"name": p.name, "label": p.name, "kind": p.kind, "rows": len(p.raw), "cols": p.raw.shape[1],
         "hidden": p.hidden, "columns": [str(x)[:30] for x in p.raw.columns[:20]]}
        for p in usable
    ]  # fmt: skip
    for g in stacks:
        name = combine_name({"stack": [p.name for p in g]})
        tables.append({"name": name, "label": label_of(name) + " (이어 붙임)", "kind": "joined",
                       "rows": sum(len(p.raw) for p in g), "cols": g[0].raw.shape[1], "hidden": False,
                       "columns": [str(x)[:30] for x in g[0].raw.columns[:20]]})  # fmt: skip
    biggest = max(usable, key=lambda p: (not p.hidden, len(p.raw) * p.raw.shape[1]))
    whole = next((g for g in stacks if len(g) == len(usable)), None)
    if whole:  # 이어 붙이면 범위를 넘는다 — 묻지 않고 거절하지 말고, 하나를 고를 수 있게 한다(고른 표로 다시 본다)
        rows, cols = sum(len(p.raw) for p in whole), whole[0].raw.shape[1] + 1  # 출처 열 하나가 더해진다
        if rows > table_size.MAX_ROWS or rows * cols > table_size.MAX_CELLS:
            whole = None
    if sheet is None:  # 모든 파일의 열 구성이 똑같으면 묻지 않고 이어 붙인다
        sheet_used = combine_name({"stack": [p.name for p in whole]}) if whole else biggest.name
        must = whole is None
    else:
        sheet_used, must = sheet, False
    recipe = parse_combine(sheet_used) or {"stack": [sheet_used], "join": []}
    by_name = {p.name: p for p in parts}
    missing = [n for n in [*recipe["stack"], *(j["part"] for j in recipe["join"])] if n not in by_name]
    if missing:
        raise TableReadError("앞에서 고른 표를 이 파일에서 찾을 수 없습니다. 파일을 다시 올려 주세요.")
    mates = [by_name[n] for n in recipe["stack"]]
    others = [p for p in usable if p.name not in recipe["stack"]]
    if len(mates) > 1:
        raw, info = join_parts(mates)
    else:
        raw, info = mates[0].raw, dict(mates[0].info)
    totals = lambda df: sum(_find_total_and_note_rows(df)[:2], [])  # noqa: E731 — 붙는 표의 합계·설명 줄
    offers = offers_for(raw, [(p.name, p.raw) for p in others], totals)
    joined, undated = [], {}
    for j in recipe["join"]:
        offer = next(
            (o for o in offers if o["part"] == j["part"] and o["kind"] == "join" and o["key"] == j["key"]), None
        )
        if offer is None:
            raise TableReadError(
                f"'{j['part']}' 표를 '{j['key']}' 열로 이을 수 없게 되었습니다. 파일을 다시 올려 주세요."
            )
        try:
            raw, done = join_one(raw, by_name[j["part"]].raw, j["key"], j["part"], totals)
        except ValueError as e:
            raise TableReadError(str(e)) from e
        joined.append(done)
        if offer["undated"]:
            undated.update(dict.fromkeys(done["columns"], j["part"]))
    # 이은 표에서 칸 수가 맞지 않던 줄도 잊지 않는다 — 기준 표만 멀쩡하면 경고 없이 넘어간다
    info["ragged_rows"] = (info.get("ragged_rows") or 0) + sum(
        by_name[j["part"]].info.get("ragged_rows") or 0 for j in recipe["join"]
    )
    used = {*recipe["stack"], *(j["part"] for j in recipe["join"])}
    for o in offers:
        o["used"] = o["part"] in used
    n = len({p.info.get("member") for p in parts})
    info.update(
        sheet=sheet_used if len(mates) > 1 or recipe["join"] else mates[0].name,
        sheet_label=label_of(sheet_used),
        tables=tables,
        table_question={
            "must": must,
            "default": sheet_used,
            "why": f"파일 {n}개를 받았습니다. 맞힐 값(타겟)이 든 표를 기준으로 고르면,"
            " 나머지 표는 이을 수 있는지 하나씩"
            " 확인합니다.",
        },
        combine_offers=offers,
        combined={
            "base": base_of(sheet_used),
            "joined": joined,
            "unused": sorted(p.name for p in others if p.name not in used),
            "not_tables": _not_tables(parts, usable),  # 열이 하나뿐인 메모 시트 등
        },
        undated_columns=undated,
        bundle=parts[0].info.get("bundle"),
    )
    return raw.reset_index(drop=True), info


# ---------------------------------------------------------------------------
# 글자 → 숫자 해석 (바꾼 내역을 note 에 적는다)
# ---------------------------------------------------------------------------
def _clean_number(text: str) -> str:
    m = _PAREN_NUM.match(text)
    return "-" + m.group(1).replace(",", "") if m else text.replace(",", "")


_OPEN_DATE = re.compile(r"9999[-/.]?12[-/.]?31(?:[ T].*)?\Z")
_LOOKS_DATE = re.compile(r"(?:19|20)\d\d[-/.]?\d{1,2}[-/.]?\d{1,2}(?:[ T].*)?\Z")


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
    endless = np.array([bool(_OPEN_DATE.match(v)) for v in vals], dtype=bool)
    if endless.any():  # 날짜 열의 9999-12-31 은 '아직 끝나지 않음' 표시다
        rest = [
            bool(_LOOKS_DATE.match(v)) for v, b, e in zip(vals, blank | maybe, endless, strict=False) if not (b or e)
        ]
        if not rest or sum(rest) >= 0.95 * len(rest):
            note["open_date"] = int(counts[endless].sum())
            blank |= endless
            vals = ["" if e else v for v, e in zip(vals, endless, strict=False)]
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
    # 대부분은 한 번에 판별된다
    quick = pd.to_numeric(pd.Series(vals, dtype=object), errors="coerce").notna().to_numpy()
    plain = np.array(
        [
            q or _is_number(v) or bool(_PAREN_NUM.match(v)) or v.lower().lstrip("+-") in ("inf", "infinity")
            for v, q in zip(vals, quick, strict=False)
        ]
    )
    # 10E0·12E3 처럼 부호도 소수점도 없이 E 가 낀 값은 제품 번호일 수 있다 — 10 이나 12000 으로 바꾸지 않는다
    scientific = re.compile(r"\d[eE][-+]|\.\d*[eE]")
    if any(re.fullmatch(r"\d+[eE]\d+", v) for v in vals) and not any(scientific.search(v) for v in vals):
        note["code_like"] = True
        return as_text()
    cleaned = [_clean_number(v) if p else None for v, p in zip(vals, plain, strict=False)]
    if decimal_comma:
        dc = np.array([bool(_DECIMAL_COMMA.match(v)) for v in vals])
        if share(dc | plain) >= _MIN_NUMERIC_SHARE and any(
            "," in v and len(v.rsplit(",", 1)[1]) != 3 for v, d in zip(vals, dc, strict=False) if d
        ):
            plain = plain | dc
            cleaned = [v.replace(",", ".") if d else c for v, d, c in zip(vals, dc, cleaned, strict=False)]
            note["decimal_comma"] = True

    limits = [None if p or not r else limit_in(v) for v, p, r in zip(vals, plain, real, strict=True)]
    ends = np.array([x is not None for x in limits], dtype=bool)
    # 숫자 사이에 낀 '<0.1'·'10+' 는 빈 값이 아니라 그만큼 작거나 크다는 값이다. 모두 20+·30+ 이면 분류다
    if ends.any() and plus_is_a_grade([v for v, r in zip(vals, real, strict=True) if r]):
        return as_text()
    if ends.any() and share(plain) >= 0.5 and share(plain | ends) >= _MIN_NUMERIC_SHARE:
        note["limits"] = {
            "count": int(counts[ends].sum()),
            "examples": [v for v, e in zip(vals, ends, strict=True) if e][:5],
        }
        cleaned = [x if x is not None else c for x, c in zip(limits, cleaned, strict=True)]
        plain = plain | ends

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
                return as_text()
        if share(plain) < _MIN_NUMERIC_SHARE:
            n_num = int(counts[plain & real].sum())
            if n_num and share(plain) >= 0.3:  # 숫자와 글자가 크게 섞인 열
                note["mixed_types"] = {"number": n_num, "text": total - n_num}
                if any(p and "." in v for v, p in zip(vals, plain, strict=False)):
                    note["mixed_types"]["decimals"] = 1
            return as_text()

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
    if any("," in v for v, p in zip(vals, plain, strict=False) if p) and not note.get("decimal_comma"):
        note["thousands"] = True
        if decimal_comma and all(_DECIMAL_COMMA.match(v) for v in vals if "," in v):
            note["comma_unsure"] = True  # 쉼표 뒤가 모두 세 자리라 소수점인지 천 단위인지 알 수 없다
    nums = pd.to_numeric(
        pd.Series([c if p else None for c, p in zip(cleaned, plain, strict=False)], dtype=object), errors="coerce"
    )
    if (
        nums.notna().all()
        and np.isfinite(nums).all()
        and all("." not in str(c) and "e" not in str(c).lower() for c in cleaned)
    ):
        nums = nums.astype("int64")
    return pd.Series(nums.to_numpy()[codes], index=s.index, name=s.name), note


def _usual_numbers(texts: list[str], real: Any, note: dict[str, Any], *, european: bool) -> list[str]:
    """열 전체를 보아야 알 수 있는 숫자 표기를 흔한 표기로 바꾼다. 바꾼 것은 note 에 적는다."""
    values = [t for t, r in zip(texts, real, strict=True) if r]
    if not any(ch.isdigit() for t in values[:200] for ch in t):
        return texts
    for code, change in (("sign_last", signs_first), ("shortened", lengthened), ("euro_amount", european_amounts)):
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


def _convert_column(s: Any, *, decimal_comma: bool) -> tuple[Any, dict[str, Any]]:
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


def _find_total_and_note_rows(raw: Any) -> tuple[list[int], list[int], list[str]]:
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


def read_table(body: bytes, fmt: str, *, sheet: str | None = None) -> tuple[Any, dict[str, Any]]:
    """파일 → (해석한 표, 읽은 내역). 읽을 수 없으면 ``TableReadError``."""
    import pandas as pd

    raw, info = read_raw(body, fmt, sheet=sheet)
    if not len(raw):
        raise TableReadError("제목 줄만 있고 자료가 없습니다.")

    def empty(v: Any) -> bool:
        return v is None or (isinstance(v, float) and v != v) or v is pd.NaT or (isinstance(v, str) and not v.strip())

    def blank_cells(s: Any) -> Any:
        if not pd.api.types.is_object_dtype(s.dtype):
            return s.isna()
        if pd.api.types.infer_dtype(s, skipna=False) == "string":  # 값 종류마다 한 번만 본다
            return s.isin([u for u in s.unique() if not u.strip()])
        return s.map(empty).astype(bool)

    # 완전히 빈 줄과, 이름도 값도 없는 열은 표의 일부가 아니다(몇 개를 뺐는지 적는다)
    blank = pd.DataFrame({i: blank_cells(raw.iloc[:, i]) for i in range(raw.shape[1])})
    if len(raw):
        ghost = [i for i in range(raw.shape[1]) if str(raw.columns[i]).startswith("Unnamed: ") and blank[i].all()]
        rows_blank = blank.all(axis=1)
        info["blank_rows"], info["blank_columns"] = int(rows_blank.sum()), len(ghost)
        if ghost or rows_blank.any():  # 뺄 것이 있을 때만 복사한다(큰 파일에서는 사본 하나가 수백 MB)
            keep = [c for i, c in enumerate(raw.columns) if i not in ghost]
            raw = raw.loc[~rows_blank.to_numpy(), keep].reset_index(drop=True)
    if raw.shape[1] < 2:
        raise TableReadError("열이 하나뿐이라 표로 읽을 수 없습니다.")
    info["total_rows"], info["note_rows"], info["maybe_totals"] = _find_total_and_note_rows(raw)

    columns, notes, index = {}, {}, raw.index
    wide = raw.shape[1] > 300  # 하나씩 떼어 내면 메모리를 아끼지만, 열이 많으면 떼어 낼 때마다 표 전체를 손본다
    for i, c in enumerate(list(raw.columns)):
        s = raw.iloc[:, i] if wide else raw.pop(c)
        columns[c], note = _convert_column(s, decimal_comma=info.get("delimiter") == ";")
        cells = (note.get("bad_numbers") or {}).pop("cells", None)
        if cells:
            info.setdefault("blanked_text", {})[str(c)] = cells
        if note:
            notes[str(c)] = note
    info["columns"] = notes
    return pd.DataFrame(columns, index=index), info
