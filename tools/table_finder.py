"""tools.table_finder — 파일 하나에 든 표를 모두 찾고, 그중 고른 표 하나를 만든다.

엑셀 시트, 압축 파일 안의 파일, 한 시트에 위아래·옆으로 붙은 표를 '고를 수 있는 표'로 늘어놓는다. 모양을 바꿔야
분석할 수 있는 표는 바꾼 모양도 함께 내놓는다(이어 붙이기 · 행과 열 뒤집기 · 항목을 열로 펼치기).

고른 이름 하나로 언제나 같은 표가 다시 만들어진다. 진단한 표와 학습하는 표가 같아야 하기 때문이다.
여기서는 표를 나누고 모양만 바꾼다. 값의 해석은 ``tools.table_reader`` 가 한다.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ada.security.pii_masking import mask_text
from tools import table_size

AS_IS = "파일에 적힌 모양 그대로"
JOINED = "모두 이어 붙인 표"
TURNED = "행과 열을 뒤집은 표"
SPREAD = "항목을 열로 펼친 표"
UNDER = " › "

_MIN_ROWS, _MIN_COLS = 5, 2  # 이보다 작은 덩어리(결재란·범례)는 표로 치지 않는다
_SAME_NAMES = 0.8  # 열 이름이 이만큼 같으면 같은 모양의 표로 본다
_NUMBER = re.compile(r"[-+]?(?:[\d,]*\d|[\d,]*\.\d+)(?:[eE][-+]?\d+)?%?\Z")
_BLANK = {"", "-", "nan", "none", "null", "na", "n/a"}
# 칸 전체가 '값을 적지 못했다'는 말일 때만이다 — '오류건수'·'20세미만'·'error_cnt' 는 열 이름이다
_STATUS = re.compile(
    r"(?i)(?:측정|확인|판정|판독|산출|계산|입력|응답|분석)?\s*(?:불가|불능|없음|오류|미상|미정|결측|초과|미만)"
    r"|미측정|미확인|미입력|미응답|(?:미|불)?검출|검출\s*(?:한계)?\s*(?:미만|초과|안\s*됨)"
    r"|error|fail(?:ed)?|unknown|missing|invalid"
)
_ITEM_NAME = re.compile(
    r"(?i)^(?:검사|측정|시험|평가|분석|점검)?[_\s]?(?:항목|변수|지표|파라미터|속성|문항)(?:[_\s]?(?:명|이름|코드))?$"
    r"|^(?:variable|attribute|parameter|metric|measure|analyte|indicator|kpi|characteristic)(?:[_\s]?name)?$"
    r"|^(?:item|test|feature|field|tag)[_\s]?name$"
)
_VALUE_NAME = re.compile(
    r"(?i)^측정$|(?:^|측정|검사|결과|관측|점검|시험|평가|분석)[_\s]?(?:값|결과|수치|치)$|^(?:value|result|reading|val)$"
)
_UNIT_NAME = re.compile(r"(?i)^(?:단위|unit|units)$")
_SERIES_NAME = re.compile(r"(?:19|20)\d\d(?:\D.*)?|\d{1,2}\s*월|\d\s*분기|[qQ]\d|\d+(?:\.\d+)?")


@dataclass
class Part:
    """파일에 들어 있는 표 하나. 이름이 없는 파일(CSV 하나)이면 name 은 ''."""

    name: str
    kind: str  # sheet | file | part
    raw: pd.DataFrame
    info: dict[str, Any]
    hidden: bool = False
    inner: str = ""  # 압축 파일 안 엑셀의 시트 이름 — 예전에 저장한 답은 이 이름만 적었다


@dataclass
class Shape:
    """표 하나를 분석할 수 있게 바꾼 모양."""

    name: str
    kind: str  # turned | spread
    rows: int
    cols: int
    build: Callable[[], pd.DataFrame]


# ---------------------------------------------------------------------------
# 한 격자 안의 여러 표 나누기
# ---------------------------------------------------------------------------
def _convert_to_text(column: pd.Series) -> pd.Series:
    """칸을 글자로. 빈 값과 빈 값 표시는 ''. 같은 값은 한 번만 계산한다."""
    codes, uniques = pd.factorize(column, use_na_sentinel=True)
    words = [str(u).strip() for u in uniques]
    words = ["" if w.lower() in _BLANK else w for w in words] + [""]
    return pd.Series(np.array(words, dtype=object)[codes], index=column.index)


def _read_cells(grid: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(칸마다의 글자, 숫자인 칸)."""
    texts = pd.DataFrame({j: _convert_to_text(grid.iloc[:, j]) for j in range(grid.shape[1])})
    numbers = np.column_stack([texts[j].isin([u for u in texts[j].unique() if _NUMBER.match(u)]) for j in texts])
    return texts.to_numpy(dtype=object), numbers


def split_grid(grid: pd.DataFrame, info: dict[str, Any] | None = None) -> list[pd.DataFrame]:
    """제목 줄 위치를 모르는 격자 하나를 표마다 나눈다. 표가 하나면 그대로 돌려준다."""
    if grid.shape[0] < 2 * _MIN_ROWS or grid.shape[1] < _MIN_COLS:
        return [grid]
    texts, numbers = _read_cells(grid)
    found = _split_tables(
        texts, numbers, np.arange(grid.shape[0]), np.arange(grid.shape[1]), info if info is not None else {}
    )
    if len(found) <= 1 and not (found and len(found[0][0]) < grid.shape[0]):
        return [grid]
    return [grid.iloc[rows, cols] for rows, cols in found]


def _split_tables(
    texts: np.ndarray, numbers: np.ndarray, rows: np.ndarray, cols: np.ndarray, info: dict[str, Any]
) -> list[tuple[np.ndarray, np.ndarray]]:
    filled = texts[np.ix_(rows, cols)] != ""
    sides = _side_by_side(texts[np.ix_(rows, cols)], numbers[np.ix_(rows, cols)], filled, info)
    if len(sides) > 1:
        return [p for side in sides for p in _split_tables(texts, numbers, rows, cols[side], info)]
    blocks = _split_stacked(texts[np.ix_(rows, cols)], numbers[np.ix_(rows, cols)], filled)
    if len(blocks) == 1:
        return [(rows[blocks[0]], cols)]
    return [p for block in blocks for p in _split_tables(texts, numbers, rows[block], cols, info)]


def _find_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """True 가 이어진 구간들 [시작, 끝)."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))


def _side_by_side(texts: np.ndarray, numbers: np.ndarray, filled: np.ndarray, info: dict[str, Any]) -> list[np.ndarray]:
    """빈 열을 사이에 두고 옆으로 붙은 표. 보기 좋으라고 넣은 빈 열과 구별한다."""
    groups = _find_runs(filled.any(axis=0))
    whole = [np.arange(filled.shape[1])]
    if len(groups) < 2:
        return whole
    tables: list[dict[str, Any]] = []
    for a, b in groups:
        f = filled[:, a:b]
        width = b - a
        used = np.flatnonzero(f.sum(axis=1) >= max(1, 0.6 * width))
        top, bottom = (int(used[0]), int(used[-1])) if len(used) else (0, 0)
        inside = f[top : bottom + 1]
        tables.append(
            {
                "from": a, "to": b, "top": top, "bottom": bottom,
                "good": width >= _MIN_COLS and len(used) > _MIN_ROWS and inside.mean() >= 0.7
                and not numbers[top, a:b].any()
                and (numbers[top + 1 : bottom + 1, a:b].any() or _has_title_row(texts[top : bottom + 1, a:b])),
                "head": [t for t in texts[top, a:b] if t],
            }
        )  # fmt: skip
    cuts, near = [], False
    for left, right in zip(tables, tables[1:], strict=False):
        if not (left["good"] and right["good"]):
            continue
        tall = max(left["bottom"] - left["top"], right["bottom"] - right["top"])
        ends_apart = abs(left["bottom"] - right["bottom"]) > max(2, 0.02 * tall)
        other_height = ends_apart or abs(left["top"] - right["top"]) > 1
        repeated = len(set(left["head"]) & set(right["head"])) >= 2 or left["head"] == right["head"]
        if other_height or repeated or right["from"] - left["to"] >= 2:
            cuts.append(right["from"])
        else:
            near = True
    if near:
        info["side_by_side"] = True  # 한 표로 읽되, 나란한 두 표일 수 있다고 알린다
    if not cuts:
        return whole
    edges = [0, *cuts, filled.shape[1]]
    return [np.arange(a, b) for a, b in zip(edges, edges[1:], strict=False)]


def _has_title_row(texts: np.ndarray) -> bool:
    """글자뿐인 덩어리의 첫 줄이 제목인지 — 같은 열의 아래 칸에 다시 나오지 않고, 아래에는 되풀이되는 값이 있다."""
    head, body = texts[0], texts[1:]
    if (head == "").any() or len(set(head)) < len(head) or (body == head).any():
        return False
    return any(len(set(body[:, j])) < len(body) for j in range(body.shape[1]))


def _split_stacked(texts: np.ndarray, numbers: np.ndarray, filled: np.ndarray) -> list[np.ndarray]:
    """위아래로 이어진 표. 제목이 다른 표가 새로 시작될 때만 나눈다(부서 이름 줄·빈 줄로는 나누지 않는다)."""
    n = len(filled)
    blank = ~filled.any(axis=1)
    full = [(a, b) for a, b in _find_runs(~blank)]
    starts: list[int] = []
    small: set[int] = set()  # 짧아도 따로 떼는 표 — 제목 한 줄과 다른 열 이름으로 시작한다
    begin = full[0][0] if full else 0
    head = _first_header(texts, numbers, filled, begin, n)
    for a, b in full:
        if a > begin:
            row = _first_header(texts, numbers, filled, a, min(b, a + 4))
            if row is not None and _starts_new_table(texts, numbers, filled, head, row, begin):
                starts.append(a)
                begin, head = a, row
            elif row is not None and _titled_section(texts, filled, head, row, a, b):
                starts.append(a)
                small.add(a)
                begin, head = a, row
        for row in _odd_rows(numbers, filled, (head + 1) if head is not None else a, b):
            if row > (head if head is not None else a) and _starts_new_table(texts, numbers, filled, head, row, begin):
                starts.append(row)
                begin, head = row, row
    edges = [0, *starts, n]
    blocks = [np.arange(a, b) for a, b in zip(edges, edges[1:], strict=False)]
    big = [b for b in blocks if int((filled[b].sum(axis=1) >= _MIN_COLS).sum()) > _MIN_ROWS or b[0] in small]
    if not big or len(blocks) == 1:
        return [np.arange(n)]
    first = next(i for i, b in enumerate(blocks) if b is big[0])
    big[0] = np.concatenate(blocks[: first + 1])  # 앞의 작은 덩어리는 표 위의 설명 줄이다
    return big


def _titled_section(texts: np.ndarray, filled: np.ndarray, head: int | None, row: int, a: int, b: int) -> bool:
    """빈 줄 뒤에 '제목 한 칸' 줄과 앞 표와 너비가 다른 열 이름 줄로 시작하는 짧은 표인지(회의 · 출장 · 접대 내역).

    부서 이름 줄 아래의 자료와 헷갈리지 않게, 열 이름 줄의 칸 수가 앞 표 제목과 다르고 아래에 자료가 있어야 한다.
    """
    if head is None or row != a + 1 or int(filled[a].sum()) != 1 or row + 1 >= b:
        return False
    if _same_names(texts[head], texts[row]):
        return False
    # 열 이름이면 앞 표의 자료나 바로 아래 자료의 같은 열에 같은 글자가 다시 나오지 않는다(부서 아래 '과장')
    again = any((texts[head + 1 : b, j] == texts[row, j]).sum() > 1 for j in np.flatnonzero(filled[row]))
    if again or looks_like_data(texts[row], texts[row + 1 : b]):
        return False
    return int(filled[row].sum()) != int(filled[head].sum())


def _first_header(texts: np.ndarray, numbers: np.ndarray, filled: np.ndarray, a: int, b: int) -> int | None:
    """a 부터 b 앞까지에서 제목처럼 생긴 첫 줄 — 두 칸 이상이 서로 다른 글자이고 숫자가 없다."""
    for i in range(a, min(b, a + 30)):
        cells = texts[i][filled[i]]
        if len(cells) >= _MIN_COLS and not numbers[i].any() and len(set(cells)) == len(cells):
            return i
    return None


def _odd_rows(numbers: np.ndarray, filled: np.ndarray, a: int, b: int) -> list[int]:
    """숫자 열의 칸이 모두 글자인 줄(중간에 낀 제목 줄 후보)."""
    if b - a < 2 * _MIN_ROWS:
        return []
    out: list[int] = []
    start = a
    while start < b:
        head = slice(start, min(start + 50, b))
        share = numbers[head].sum(axis=0) / np.maximum(filled[head].sum(axis=0), 1)
        cols = np.flatnonzero(share > 0.8)
        if not len(cols):
            break
        text = filled[start:b][:, cols] & ~numbers[start:b][:, cols]
        hits = np.flatnonzero(text.all(axis=1) | ((text.sum(axis=1) >= 2) & ~numbers[start:b][:, cols].any(axis=1)))
        if not len(hits):
            break
        out.append(start + int(hits[0]))
        start = out[-1] + 1
        if len(out) > 200:
            break
    return out


def data_shape(text: str) -> str:
    """자료에서만 보이는 생김새 — 날짜 '9/9/9', 시각 '9:9', 번호 'K-9'. 보통 숫자나 글자뿐인 칸이면 ''."""
    if len(text) > 40 or _NUMBER.match(text):
        return ""
    shape = re.sub(r"\d+", "9", text)
    return shape if "9" in shape else ""


def looks_like_data(row: Any, below: Any) -> bool:
    """row 가 제목이 아니라 자료인지 — 날짜·번호처럼 생긴 칸이 아래 칸들과 똑같이 생겼다."""
    for j, text in enumerate(row):
        shape = data_shape(str(text))
        if shape:
            under = [str(r[j]) for r in below if str(r[j])]
            if len(under) >= 3 and sum(data_shape(v) == shape for v in under) > 0.5 * len(under):
                return True
    return False


def _starts_new_table(
    texts: np.ndarray, numbers: np.ndarray, filled: np.ndarray, head: int | None, row: int, begin: int
) -> bool:
    """row 줄이 앞 표와 다른 표의 제목인지."""
    here = filled[row]
    cells = texts[row][here]
    if len(cells) < _MIN_COLS or numbers[row].any() or len(set(cells)) != len(cells):
        return False
    below = slice(row + 1, min(row + 41, len(filled)))
    if int((filled[below].sum(axis=1) >= _MIN_COLS).sum()) < _MIN_ROWS:
        return False
    if head is not None and _same_names(texts[head], texts[row]):
        return False  # 같은 제목이 다시 나온 것 — 이어지는 같은 표다
    if looks_like_data(texts[row], texts[below]):
        return False  # 칸이 밀리거나 따옴표가 빠져 망가진 자료 줄이다
    above = slice(max((head if head is not None else begin) + 1, row - 1000), row)  # 가까운 줄만 봐도 안다
    if above.stop - above.start < 1:
        return False
    had = filled[above].mean(axis=0) >= 0.3
    has = filled[below].mean(axis=0) >= 0.3
    other_width = bool((had != has).any()) and abs(int(had.sum()) - int(has.sum())) >= 1
    was = numbers[above].sum(axis=0) / np.maximum(filled[above].sum(axis=0), 1) > 0.8
    now = numbers[below].sum(axis=0) / np.maximum(filled[below].sum(axis=0), 1) > 0.8
    titled = was & here  # 앞 표의 숫자 열에 글자가 왔다
    if was.any() and not titled.any() and not other_width:
        return False
    if any(is_status(t) for t in texts[row][titled]):
        return False
    # 자료 줄이라면 그 글자가 같은 열에 또 나온다
    again = [bool((texts[above][:, j] == texts[row][j]).any() or (texts[below][:, j] == texts[row][j]).any())
             for j in np.flatnonzero(here)]  # fmt: skip
    if any(again):
        return False
    if other_width or bool((was != now)[here].any()):
        return True
    always = (filled[above].mean(axis=0) >= 0.9) & (filled[below].mean(axis=0) >= 0.9)
    always[0] = False  # 줄 번호 열은 제목을 비워 두곤 한다
    named = filled[head] if head is not None else np.ones_like(here)  # 이름만 있고 늘 비어 있는 열
    never = ~filled[below].any(axis=0) & ~filled[above].any(axis=0) & ~named
    if filled[row - 1].any() and ((always & ~here).any() or (here & never).any()):
        return False  # 빈 줄도 없이 앞뒤가 같은 표인데 이 줄만 칸 수가 다르다 — 망가진 자료 줄이다
    return int(titled.sum()) >= 2 or (int(titled.sum()) == 1 and int(here.sum()) >= 2 and now.any())


def _plain_name(name: Any) -> str:
    return re.sub(r"\s+", "", str(name)).lower()


def _name_set(names: Any) -> frozenset[str]:
    return frozenset(_plain_name(v) for v in names if str(v).strip())


def _much_alike(x: frozenset[str], y: frozenset[str]) -> bool:
    return bool(x) and len(x & y) >= _SAME_NAMES * len(x | y)


def _same_names(a: Any, b: Any) -> bool:
    return _much_alike(_name_set(a), _name_set(b))


# ---------------------------------------------------------------------------
# 이름 붙인 표의 모양 — 반복된 제목 줄, 뒤집힌 표, 세로로 긴 표
# ---------------------------------------------------------------------------
def drop_repeated_headers(raw: pd.DataFrame, info: dict[str, Any]) -> pd.DataFrame:
    """파일을 이어 붙이거나 쪽마다 제목을 넣어, 자료 중간에 다시 나온 제목 줄을 뺀다."""
    names = [_plain_name(c) for c in raw.columns]
    hit = np.ones(len(raw), dtype=bool)
    for j, name in enumerate(names):
        s = raw.iloc[:, j]
        if s.dtype != object:
            return raw
        same = [u for u in s[hit].dropna().unique() if _plain_name(u) == name]
        hit &= s.isin(same).to_numpy()
        if not hit.any():
            return raw
    info["repeated_headers"] = int(hit.sum())
    return raw[~hit].reset_index(drop=True)


def has_titled_section(raw: pd.DataFrame) -> bool:
    """빈 줄 다음에 한 칸뿐인 줄과 두 칸 넘게 찬 줄이 이어지는지 — 짧은 표가 제목을 달고 뒤에 붙었을 낌새."""
    if len(raw) > 200_000 or len(raw) < 3:
        return False
    count = (raw.notna() & (raw.astype(str).apply(lambda c: c.str.strip()) != "")).sum(axis=1).to_numpy()
    return bool(((count[:-2] == 0) & (count[1:-1] == 1) & (count[2:] >= _MIN_COLS)).any())


def has_second_header(raw: pd.DataFrame) -> bool:
    """이름 붙인 표 중간에 다른 표의 제목 줄이 끼어 있는지(빈 줄 없이 이어 붙인 두 표)."""
    if len(raw) < 2 * _MIN_ROWS:
        return False
    texts = {}
    for j in range(raw.shape[1]):  # 숫자 열 하나만 봐도 후보가 거의 없어진다 — 큰 파일에서 모든 칸을 보지 않는다
        head = _convert_to_text(raw.iloc[:50, j])
        if (head.map(lambda t: bool(_NUMBER.match(t)))).mean() > 0.8:
            column = _convert_to_text(raw.iloc[:, j])
            odd = [u for u in column.unique() if u and not _NUMBER.match(u)]
            if not odd and j == 0 and str(raw.columns[0]).startswith("Unnamed: "):
                continue  # 줄 번호 열은 아래 표에서도 제목이 비어 있다
            texts[j] = column.isin(odd).to_numpy()
            if not odd:
                return False
            if len(texts) >= 2:
                break
    if not texts:
        return False
    rows = np.flatnonzero(np.logical_and.reduce(list(texts.values())))[:50]
    for i in rows:
        near = raw.iloc[max(0, i - 60) : i + 60]
        cells, numbers = _read_cells(near)
        filled = cells != ""
        at = int(i) - max(0, int(i) - 60)
        if at and _starts_new_table(cells, numbers, filled, None, at, -1):
            if not _same_names(raw.columns, cells[at]):
                return True
    return False


def other_shapes(raw: pd.DataFrame, info: dict[str, Any]) -> list[Shape]:
    """이 표를 분석하려면 바꿔 볼 만한 모양. 근거가 뚜렷할 때만 내놓는다."""
    if len(raw) < 3 or raw.shape[1] < 3:
        return []
    plan = _find_items(raw)
    if plan == "unclear":
        info["long_table"] = True
        return []
    if isinstance(plan, dict):
        rows, cols = plan.pop("size")
        return [Shape(SPREAD, "spread", rows, cols, lambda: _spread_items(raw, **plan))]
    lead = _turned_lead(raw)
    if lead:
        return [Shape(TURNED, "turned", raw.shape[1] - lead, len(raw) + 1, lambda: _turn_table(raw, lead))]
    return []


def _lead_columns(raw: pd.DataFrame) -> int:
    """뒤집을 때 이름표가 되는 앞쪽 열의 수(이름, 단위)."""
    lead = 1
    while lead < min(4, raw.shape[1]) and _UNIT_NAME.match(str(raw.columns[lead]).strip()):
        lead += 1
    return lead


def is_status(cell: str) -> bool:
    """칸 전체가 '미측정'·'(없음)'·'[오류]' 처럼 값 대신 적은 말인가."""
    return bool(_STATUS.fullmatch(cell.strip().strip("()[]<> ")))


def _turned_lead(raw: pd.DataFrame) -> int:
    """행과 열이 뒤바뀐 표면 앞쪽 이름표 열의 수, 아니면 0.

    바른 표는 한 열의 값이 같은 종류다. 뒤바뀐 표는 거꾸로 한 행의 값이 같은 종류다.
    """
    n, m = raw.shape
    if n > 500 or m < 8 or m * n > 2_000_000:
        return 0
    texts, numbers = _read_cells(raw)
    filled = texts != ""
    first = texts[:, 0]
    if not filled[:, 0].all() or numbers[:, 0].any() or len(set(first)) != n:
        return 0
    lead = _lead_columns(raw)
    body, seen = numbers[:, lead:], filled[:, lead:]
    if body.shape[1] < 6 or seen.mean() < 0.5:
        return 0

    def mixed(axis: int) -> np.ndarray:
        """숫자와 글자가 섞인 줄(열)."""
        share = (body & seen).sum(axis=axis) / np.maximum(seen.sum(axis=axis), 1)
        return (share > 0.02) & (share < 0.98)

    if mixed(1).mean() <= 0.05 and mixed(0).mean() >= 0.9:
        return lead
    names = [str(c).strip() for c in raw.columns[lead:]]
    timed = sum(bool(_SERIES_NAME.fullmatch(x)) for x in names) >= 0.8 * len(names)
    if mixed(0).any() or timed or body.shape[1] < 20:  # 날짜·파장이 펼쳐진 표는 뒤바뀐 것이 아니다
        return 0
    values = pd.DataFrame(texts[:, lead:]).apply(lambda s: pd.to_numeric(s.str.replace(",", ""), errors="coerce"))
    size = np.sign(values) * np.log1p(values.abs())
    total = float(np.nanvar(size.to_numpy()))
    if not total:
        return 0
    rows, cols = float(size.mean(axis=1).var()) / total, float(size.mean(axis=0).var()) / total
    return lead if rows >= 0.6 and cols <= 0.1 else 0


def _turn_table(raw: pd.DataFrame, lead: int) -> pd.DataFrame:
    names = _convert_to_text(raw.iloc[:, 0])
    names = pd.Series([x or f"이름 없는 줄 {i}" for i, x in enumerate(names, 1)], index=names.index)
    if lead > 1:
        unit = _convert_to_text(raw.iloc[:, 1])
        names = names + unit.map(lambda u: f"({u})" if u else "")
    body = raw.iloc[:, lead:].T
    body.columns = list(names)
    body.insert(0, "원래 열 이름", [str(c) for c in raw.columns[lead:]])
    return body.reset_index(drop=True).astype(object)


def _find_items(raw: pd.DataFrame) -> dict[str, Any] | str | None:
    """(대상, 항목, 값)으로 세로로 긴 표면 펼칠 방법. 펼치는 방법이 하나로 정해지지 않으면 'unclear'."""
    names = [str(c).strip() for c in raw.columns]
    items = [j for j, c in enumerate(names) if _ITEM_NAME.match(c)]
    if len(items) != 1:
        return None
    item = _convert_to_text(raw.iloc[:, items[0]])
    kinds = item.nunique()
    if kinds < 2 or len(raw) < 5 * kinds or (item == "").any():
        return None
    if item.map(lambda t: bool(_NUMBER.match(t))).mean() > 0.5:
        return None
    values = [j for j, c in enumerate(names) if _VALUE_NAME.search(c) and j not in items]
    texts = {j: _convert_to_text(raw.iloc[:, j]) for j in range(raw.shape[1]) if j != items[0]}
    if values:
        if len(values) > 1 or kinds > 50 or any(mask_text(t) != t for t in item.unique()):
            return "unclear"
        return _how_to_spread(texts, _owner_keys(texts, item, kinds), items[0], values[0], kinds) or "unclear"
    # 값 열의 이름이 흔한 말이 아니다 — 항목마다 크기가 다른 숫자 열이나, 대상 x 항목이 다 찬 숫자 열을 찾는다
    numeric = [j for j, t in texts.items() if _mostly_number(t)]
    owners = _owner_keys(texts, item, kinds)
    plans = [p for j in numeric if (p := _how_to_spread(texts, owners, items[0], j, kinds))]
    ready = [p for p in plans if isinstance(p, dict)]
    if len(ready) == 1 and kinds <= 50 and not any(mask_text(t) != t for t in item.unique()):
        return ready[0]
    return "unclear" if plans or any(_set_by_item(texts[j], item) for j in numeric) else None


def _mostly_number(t: pd.Series) -> bool:
    counts = t[t != ""].value_counts()
    return len(counts) > 0 and int(counts[[bool(_NUMBER.match(w)) for w in counts.index]].sum()) > 0.5 * counts.sum()


def _set_by_item(t: pd.Series, item: pd.Series) -> bool:
    """숫자의 크기가 대부분 항목에 따라 정해지는지(키·몸무게·혈압이 한 열에 섞인 것)."""
    v = pd.to_numeric(t.str.replace(",", ""), errors="coerce").dropna()
    size = np.sign(v) * np.log1p(v.abs())
    total = float(size.var())
    if len(size) < 2 * _MIN_ROWS or not total:
        return False
    means = size.groupby(item[size.index]).transform("mean")
    return float(means.var()) / total >= 0.6


def _owner_keys(texts: dict[int, pd.Series], item: pd.Series, kinds: int) -> list[tuple[list[int], np.ndarray]]:
    """(대상, 항목)이 한 번씩만 나오고 절반 이상 차 있는 대상 열(하나나 둘)과, 행마다의 대상 번호."""
    n = len(item)
    codes = {j: pd.factorize(t)[0].astype(np.int64) for j, t in texts.items()}
    sizes = {j: int(c.max()) + 1 for j, c in codes.items()}
    which = pd.factorize(item)[0]
    maybe = [j for j in codes if 5 <= sizes[j] * kinds <= 2 * n]  # 대상 수 x 항목 수가 행 수와 비슷해야 한다
    tries = [[j] for j in maybe if sizes[j] * kinds >= n]
    tries += [[a, b] for i, a in enumerate(maybe) for b in maybe[i + 1 :] if sizes[a] * sizes[b] * kinds >= n]
    out = []
    for keys in tries[:200]:
        owner = codes[keys[0]] if len(keys) == 1 else codes[keys[0]] * sizes[keys[1]] + codes[keys[1]]
        owner, names = pd.factorize(owner)
        if 5 <= len(names) and len(names) * kinds <= 2 * n and len(pd.unique(owner * kinds + which)) == n:
            out.append((keys, owner))
    return out


def _how_to_spread(
    texts: dict[int, pd.Series], owners: list[tuple[list[int], np.ndarray]], item_at: int, value_at: int, kinds: int
) -> dict[str, Any] | str | None:
    """값 열이 정해졌을 때 펼칠 방법. 대상 x 항목의 짜임이 없으면 None, 있지만 갈 곳 없는 열이 남으면 'unclear'."""
    found = next(((keys, owner) for keys, owner in owners if value_at not in keys), None)
    if found is None:
        return None
    keys, owner = found
    fixed = [j for j in texts if j != value_at and j not in keys]
    if any((texts[j].groupby(owner).nunique() > 1).any() for j in fixed):
        return "unclear"  # 항목마다 다른 열(항목별 판정 등)이 있어, 펼치면 그 값이 갈 곳이 없다
    size = (int(owner.max()) + 1, len(keys) + len(fixed) + kinds)
    return {"item": item_at, "keys": keys, "fixed": fixed, "value": value_at, "size": size}


def _spread_items(raw: pd.DataFrame, item: int, keys: list[int], fixed: list[int], value: int) -> pd.DataFrame:
    names = [str(c) for c in raw.columns]
    d = raw.copy()
    d.columns = range(d.shape[1])
    d[item] = d[item].astype(str).str.strip()
    for k in keys:
        d[k] = _convert_to_text(d[k])
    order = list(dict.fromkeys(d[item]))
    base = d.drop_duplicates(keys)[[*keys, *fixed]].set_index(keys)
    wide = d.set_index([*keys, item])[value].unstack(item).reindex(columns=order)
    table = pd.concat([base, wide], axis=1).reset_index()
    table.columns = [names[c] if isinstance(c, int) else str(c) for c in table.columns]
    return table.astype(object).where(table.notna(), None)


# ---------------------------------------------------------------------------
# 고르기
# ---------------------------------------------------------------------------
@dataclass
class _Choice:
    name: str
    kind: str
    rows: int
    cols: int
    hidden: bool
    part: Part | None = None
    shape: Shape | None = None


def pick_table(
    parts: list[Part], wanted: str | None, error: type[table_size.TableRefusedError]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """고른 이름의 표와 읽은 내역. 고를 수 있는 표가 둘 이상이면 목록과 추천을 내역에 적는다."""
    parts = [p for p in parts if p.raw.shape[1] >= _MIN_COLS and len(p.raw)] or parts
    choices: list[_Choice] = []
    for p in parts:
        rows, cols = p.raw.shape
        choices.append(_Choice(p.name or AS_IS, p.kind, rows, cols, p.hidden, p))
        for s in other_shapes(p.raw, p.info):
            name = f"{p.name}{UNDER}{s.name}" if p.name else s.name
            choices.append(_Choice(name, s.kind, s.rows, s.cols, p.hidden, p, s))
    mates = _same_shape(parts)
    if mates:
        names = {_plain_name(c) for p in mates for c in p.raw.columns}
        choices.append(_Choice(JOINED, "joined", sum(len(p.raw) for p in mates), len(names) + 1, False))

    biggest = max(parts, key=lambda p: (not p.hidden, len(p.raw) * p.raw.shape[1]))
    first = next(c for c in choices if c.part is biggest)
    if wanted is None:
        chosen = first
    else:
        same = [c for c in choices if c.name == wanted]
        # 압축 파일 안의 엑셀은 예전에 안쪽 시트 이름만 적었다
        same = same or [
            c for c in choices
            if c.name.endswith(UNDER + wanted) or not c.shape and c.part is not None and c.part.inner == wanted
        ]  # fmt: skip
        if not same and (turned := _turn_on_request(choices, wanted, error)):
            choices.append(turned)
            same = [turned]
        if len(same) != 1:
            raise error("앞에서 고른 표를 이 파일에서 찾을 수 없습니다. 파일을 다시 올려 주세요.")
        chosen = same[0]

    question = _ask_which_table(choices, first, mates, parts)  # 이어 붙이면 표가 비므로 그 전에 정한다
    if chosen.part is None:
        raw, info = join_parts(mates)
    else:
        raw, info = chosen.part.raw, dict(chosen.part.info)
    if chosen.shape:
        info.update(reshaped=[len(raw), raw.shape[1]], renamed_columns=[], long_table=False)
        raw = chosen.shape.build()
    if len(choices) > 1:
        info["tables"] = [
            {
                "name": c.name, "kind": c.kind, "rows": c.rows, "cols": c.cols, "hidden": c.hidden,
                "columns": [str(x)[:30] for x in c.part.raw.columns[:20]] if c.part and not c.shape else [],
            }
            for c in choices
        ]  # fmt: skip
        info["table_question"] = question
        info["sheet"] = chosen.name
    else:
        info["tables"], info["sheet"] = [], chosen.part.name or None if chosen.part else None
    return raw, info


def turned_name(sheet: str | None) -> str:
    """이 표를 뒤집은 표의 이름."""
    return f"{sheet}{UNDER}{TURNED}" if sheet and sheet != AS_IS else TURNED


def _turn_on_request(choices: list[_Choice], wanted: str, error: type[table_size.TableRefusedError]) -> _Choice | None:
    """저절로 알아보지 못했지만 사람이 뒤바뀌었다고 한 표를 뒤집는다."""
    base = next((c for c in choices if c.part and not c.shape and wanted == turned_name(c.name)), None)
    if base is None:
        return None
    raw = base.part.raw
    if len(raw) + 1 > table_size.MAX_COLUMNS:  # 뒤집으면 줄이 열이 된다. 뒤집어 보기 전에 안다
        table_size.check_shape(raw.shape[1] - 1, len(raw) + 1, 0, error)
    lead = _lead_columns(raw)
    shape = Shape(TURNED, "turned", raw.shape[1] - lead, len(raw) + 1, lambda: _turn_table(raw, lead))
    return _Choice(wanted, "turned", shape.rows, shape.cols, base.hidden, base.part, shape)


def _same_shape(parts: list[Part]) -> list[Part]:
    """열 이름이 거의 같은 표들 가운데 행이 가장 많은 무리(둘 이상)."""
    best: list[Part] = []
    shown = [p for p in parts if not p.hidden]
    names = {id(p): _name_set(p.raw.columns) for p in shown}
    for p in parts:
        if p.hidden or p.raw.shape[1] < _MIN_COLS:
            continue
        mates = [q for q in shown if _much_alike(names[id(p)], names[id(q)])]
        if len(mates) >= 2 and sum(len(q.raw) for q in mates) > sum(len(q.raw) for q in best):
            best = mates
    return best


def renamed_alike(base: pd.DataFrame, other: pd.DataFrame) -> dict[Any, Any]:
    """이름만 바뀐 같은 열 {other 의 열: base 의 열}(운행차량수 → 가동차량수). 하나라도 짝이 분명하지 않으면 빈 사전.

    나머지 열이 모두 같고, 남은 열이 한 쌍이거나 같은 자리에 있으며, 적힌 값의 모양과 크기도 비슷해야 한다.
    """
    ours, theirs = {_plain_name(c): c for c in base.columns}, {_plain_name(c): c for c in other.columns}
    a = [c for k, c in ours.items() if k not in theirs]
    b = [c for k, c in theirs.items() if k not in ours]
    if len(ours) != len(theirs) or not a or len(a) > max(1, len(ours) // 5) or len(ours) - len(a) < 3:
        return {}
    if len(a) > 1 and [list(base.columns).index(c) for c in a] != [list(other.columns).index(c) for c in b]:
        return {}
    pairs = dict(zip(b, a, strict=True))
    return pairs if all(_values_alike(base[x], other[y]) for y, x in pairs.items()) else {}


def _values_alike(a: pd.Series, b: pd.Series) -> bool:
    """두 열에 적힌 값이 같은 것을 적은 듯 닮았는지."""
    a, b = (_convert_to_text(s.iloc[:: len(s) // 5000 + 1]) for s in (a, b))  # 고르게 뽑아 본다
    a, b = a[a != ""], b[b != ""]
    if min(len(a), len(b)) < 10:  # 한쪽이 비어 있으면 견줄 수 없다(평가용 파일의 비워 둔 맞힐 값)
        return False
    x, y = (pd.to_numeric(s.str.replace(",", ""), errors="coerce") for s in (a, b))
    if x.notna().mean() > 0.9 and y.notna().mean() > 0.9:
        if all(s.is_unique and (s % 1 == 0).all() for s in (x, y)):  # 이어서 매긴 번호는 파일마다 범위가 다르다
            return True
        inside = lambda s, t: t.quantile(0.02) <= s.median() <= t.quantile(0.98)  # noqa: E731
        return bool(inside(x, y) and inside(y, x)) and (x % 1 != 0).any() == (y % 1 != 0).any()
    kinds, others = set(a), set(b)
    if max(len(kinds), len(others)) <= 50:
        return len(kinds & others) >= 0.5 * max(len(kinds), len(others))
    shape = lambda s: set(s.head(300).str.replace(r"\d+", "9", regex=True).str.replace(r"[^\W\d_]+", "a", regex=True))  # noqa: E731
    p, q = shape(a), shape(b)
    return len(p & q) >= 0.5 * max(len(p), len(q)) and (len(p) <= 20 or len(kinds & others) > 0)


def join_parts(mates: list[Part]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """같은 모양의 표를 이어 붙인다. 어느 시트·파일에서 왔는지는 열로 남긴다(그 이름이 달이나 정답일 수 있다)."""
    label = {"sheet": "시트", "file": "파일"}.get(mates[0].kind, "표")
    renamed = []
    for i, p in enumerate(mates):
        same = next((r for q in mates[:i] if (r := renamed_alike(q.raw, p.raw))), {})
        p.raw = p.raw.rename(columns=same)
        renamed += [{"part": p.name, "from": str(old), "to": str(new)} for old, new in same.items()]
    names = {_plain_name(c): str(c) for p in reversed(mates) for c in p.raw.columns}
    while _plain_name(label) in names:
        label += " 이름"
    info = dict(mates[0].info)
    tables = []
    for i, p in enumerate(mates):
        raw = p.raw.rename(columns={c: names[_plain_name(c)] for c in p.raw.columns}).astype(object)
        raw.insert(0, label, p.name)
        tables.append(raw)
        p.raw = p.raw.iloc[:0]  # 큰 파일을 두 벌 들고 있지 않는다
        if i:
            for key in ("merged_cells", "merged_numbers", "ragged_rows", "hidden_rows", "repeated_headers"):
                info[key] = (info.get(key) or 0) + (p.info.get(key) or 0)
            for key in ("truncated", "long_table", "side_by_side", "unit_row"):
                info[key] = info.get(key) or p.info.get(key)
    out = pd.concat(tables, ignore_index=True).astype(object, copy=False)
    tables.clear()
    info.update(joined=[p.name for p in mates], source_column=label, renamed_to_stack=renamed)
    return out.where(out.notna(), None), info


def _ask_which_table(choices: list[_Choice], first: _Choice, mates: list[Part], parts: list[Part]) -> dict[str, Any]:
    """어느 표를 분석할지 꼭 물어야 하는지와 추천."""
    shape = next((c for c in choices if c.shape and c.part is first.part), None)
    if shape:
        why = (
            "한 줄에 한 항목이 가로로 적혀 있어 행과 열이 뒤바뀐 표로 보입니다. 한 행이 한 대상이어야 합니다."
            if shape.kind == "turned"
            else "항목 이름이 한 열에 세로로 적혀 있습니다. 항목을 열로 펼쳐야 한 행이 한 대상이 됩니다."
        )
        return {"must": True, "default": shape.name, "why": why}
    sizes = sorted((len(p.raw) * p.raw.shape[1] for p in parts if not p.hidden), reverse=True)
    near = len(sizes) > 1 and sizes[1] >= 0.2 * sizes[0]
    what = {"sheet": "시트", "file": "파일"}.get(parts[0].kind, "표")
    what += "이" if what == "파일" else "가"
    why = f"{what} {len(parts)}개 있습니다. 한 번에 표 하나만 분석합니다."
    join = len(mates) >= 3 or bool(mates) and max(len(p.raw) for p in mates) < 100
    if join:
        why += f" 열 구성이 같은 {what} {len(mates)}개라 이어 붙이기를 권합니다."
    skipped = len(parts[0].info.get("skipped_members") or [])
    if skipped:
        why += f" 너무 크거나 읽을 수 없어 뺀 파일이 {skipped}개 있습니다."
    return {"must": near or bool(mates), "default": JOINED if join else first.name, "why": why}
