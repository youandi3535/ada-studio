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
import re
import zipfile
from typing import Any

# pandas 가 원래 빈 값으로 보는 글자 + 엑셀 수식 오류
_BLANK_TOKENS = {
    "", "na", "n/a", "#n/a", "#n/a n/a", "#na", "nan", "-nan", "null", "none", "<na>",
    "1.#ind", "1.#qnan", "-1.#ind", "-1.#qnan", "#div/0!", "#ref!", "#value!", "#name?", "#num!", "#null!",
    "-", "--", "---", "?", "??", ".", "n.a.", "nil",
}  # fmt: skip
# 글자 열에서는 '보험 있음/없음' 처럼 실제 값일 수 있어, 숫자 열일 때만 빈 값으로 본다
_MAYBE_BLANK_TOKENS = {
    "없음", "미상", "모름", "알수없음", "알 수 없음", "해당없음", "해당 없음", "무응답",
    "unknown", "missing", "n/d", "nd",
}  # fmt: skip

_UNITS = (
    "억원|만원|천원|원|억|만|천|달러|usd|krw|유로|엔|%|퍼센트|kg|mg|g|톤|t|km/h|mph|km|cm|mm|m2|m|㎡|평|℃|°c|도|"
    "세|살|개월|개|명|건|회|시간|분|초|일|년|층|ml|l|lbs|lb|oz|in|ft"
)
_PLAIN = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?(?:[eE][-+]?\d+)?|[-+]?\.\d+(?:[eE][-+]?\d+)?"
_NUM = re.compile(rf"(?:{_PLAIN})\Z")
_PAREN_NUM = re.compile(r"\((\d[\d,]*(?:\.\d+)?)\)\Z")
_UNIT_NUM = re.compile(rf"(?P<pre>[₩$€¥]?)\s*(?P<num>{_PLAIN})\s*(?P<suf>(?:{_UNITS})?)\Z", re.I)
_KOREAN_AMOUNT = re.compile(r"\d[\d,]*\s*(?:조|억|만|천)\s*\d[\d,]*\s*(?:억|만|천)?\s*원?\Z")  # 12억 3,000만
_DECIMAL_COMMA = re.compile(r"[-+]?\d+(?:,\d+)?\Z")

_TOTAL_CELL = re.compile(r"(?:합\s*계|소\s*계|총\s*계|총\s*합|누\s*계|^계|(?:^|\s)(?:sub|grand\s*)?total)\s*\Z", re.I)
_NOTE_CELL = re.compile(r"(?:※|\*\s|주\s*[:)]|자료\s*:|출처\s*:|비고\s*:|note\s*:|source\s*:)", re.I)

_MIN_NUMERIC_SHARE = 0.95  # 이 비율 이상이 숫자면 숫자 열로 본다(나머지는 '섞인 값'으로 알린다)
_EXCEL_ROW_LIMITS = (1_048_576, 65_536)


class TableReadError(ValueError):
    """표로 읽을 수 없는 파일. 메시지는 사용자에게 그대로 보여 준다."""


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


def _is_blank(text: str) -> bool:
    low = text.strip().lower()
    return low in _BLANK_TOKENS or low in _MAYBE_BLANK_TOKENS


# ---------------------------------------------------------------------------
# 제목 줄 찾기
# ---------------------------------------------------------------------------
_STATUS = re.compile(r"(?i)불가|없음|오류|미상|미정|미측정|결측|초과|미만|검출|error|fail|unknown|missing|invalid")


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
        if len(named) >= len(numbers) or not any(_STATUS.search(top[j]) for j in named) or _in_order(numbers):
            return True
    if not named and len(numbers) >= 3:  # 분류 열의 첫 글자가 아래에 안 나오면 숫자 제목일 수 있다
        clue = False
        for j in set(range(len(top))) - set(numeric):
            below = [r[j] for r in cells[1:]]
            clue = clue or (bool(top[j]) and top[j] not in below and len(set(below)) <= 0.5 * len(below))
        if clue and _evenly_spaced(numbers):  # 400,410,420 처럼 간격이 일정하면 제목으로 본다
            if info is not None:  # 짐작으로 정한 제목이다 — 사람이 확인하게 알린다
                info["header_guess"] = " ".join(top)[:80]
            return True
        if clue and info is not None and _in_order(numbers) and not _header_from_numbers([top[j] for j in numeric]):
            info["header_maybe"] = " ".join(top)[:80]  # 자료로 읽지만 제목일 수도 있다 — 사람이 확인하게 알린다
    return _header_from_numbers([top[j] for j in numeric])


def _find_header(rows: list[list[str]], width: int, info: dict[str, Any] | None = None) -> int | None:
    """제목 줄의 위치. 제목 줄이 없으면 None.

    숫자 열이 있으면 '숫자가 시작되는 줄 바로 위에서, 모든 칸이 차 있고 서로 다른 줄'을 제목으로 본다.
    """
    if not rows:
        return None
    cells = [[str(c).strip() for c in (r + [""] * width)[:width]] for r in rows]
    body = cells[min(10, len(cells) // 2) :]
    numeric = []
    for j in range(width):
        filled = [r[j] for r in body if not _is_blank(r[j])]
        if filled and sum(_is_number(v) for v in filled) / len(filled) > 0.8:
            numeric.append(j)

    def full(r: list[str]) -> bool:
        return all(r) and len(set(r)) == width

    if numeric:
        first = next(
            (i for i, r in enumerate(cells[:30]) if sum(_is_number(r[j]) for j in numeric) / len(numeric) >= 0.5), None
        )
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
    start = next((i for i, r in enumerate(cells[:30]) if full(r)), 0)
    below = cells[start + 1 :]
    if len(below) >= 5:
        repeated = sum(any(r[j] == cells[start][j] for r in below) for j in range(width))
        if repeated >= max(1, (width + 1) // 2):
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


def _read_text(body: bytes, info: dict[str, Any]) -> Any:
    import pandas as pd

    text, info["encoding"] = _decode(body)
    if not text.strip():
        raise TableReadError("빈 파일입니다.")
    if re.match(r"\s*<(?:!doctype|!--|html|head|meta|body|table|\?xml)", text[:200], re.I):
        return _read_html(text, info)

    head = text[:200_000]
    if len(text) > len(head):
        head = head[: head.rfind("\n") + 1] or head
    csv.field_size_limit(10_000_000)
    best: tuple[float, str, int, list[tuple[int, list[str]]]] | None = None
    for sep in ",;\t|":
        reader = csv.reader(io.StringIO(head), delimiter=sep)
        rows: list[tuple[int, list[str]]] = []
        prev = 0
        try:
            for r in reader:
                if any(c.strip() for c in r):
                    rows.append((prev, r))
                prev = reader.line_num
                if len(rows) >= 400:
                    break
        except csv.Error:
            continue
        if not rows:
            continue
        sizes = [len(r) for _, r in rows]
        width = max(set(sizes), key=lambda w: (sizes.count(w), w))
        score = (sizes.count(width) / len(sizes)) * (1 + width**0.5) if width > 1 else 0.0
        if best is None or score > best[0]:
            best = (score, sep, width, rows)
    if best is None or best[2] < 2:
        raise TableReadError("열이 하나뿐이거나 구분 기호를 찾을 수 없어 표로 읽을 수 없습니다.")
    _, sep, width, rows = best
    info["delimiter"] = sep

    k = _find_header([r for _, r in rows], width, info)
    start_line = rows[k][0] if k is not None else rows[0][0]
    info["header_row"] = start_line + 1 if k is not None else None
    info["skipped_lines"] = [" ".join(c for c in r if c.strip())[:80] for _, r in rows[: k or 0]][:5]
    head_rows = [r for _, r in rows]
    names = _names_above_units(head_rows, k, width, info) if k is not None else [f"열{j + 1}" for j in range(width)]
    if info.get("unit_row"):
        info["skipped_lines"] = info["skipped_lines"][: k - 1]
    names, info["renamed_columns"] = _unique_names(names)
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
    if body_text.count('"') % 2:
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
        )
        if raw.shape[1] != width:
            raise ValueError("폭 불일치")
        raw.columns = names
        # pandas 는 칸이 모자란 줄을 말없이 빈 값으로 채운다 — 구분 기호 수가 맞지 않을 때만 세어 알린다
        if '"' in body_text or body_text.count(sep) < len(raw) * (width - 1):
            if (raw.iloc[:, -1] == "").any():
                lines = csv.reader(io.StringIO(body_text), delimiter=sep)
                info["ragged_rows"] = sum(len(r) < width for r in lines if any(c.strip() for c in r))
    except Exception:  # noqa: BLE001 — 칸 수가 들쭉날쭉한 파일은 한 줄씩 읽는다
        fixed, ragged = [], 0
        for r in csv.reader(io.StringIO(body_text), delimiter=sep):
            if not any(c.strip() for c in r):
                continue
            ragged += len(r) != width
            fixed.append((r + [""] * width)[:width])
        raw = pd.DataFrame(fixed, columns=names, dtype=str)
        info["ragged_rows"] = ragged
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
    k = _find_header(sample, grid.shape[1], info)
    info["header_row"] = int(grid.index[k]) + 1 if k is not None else None
    info["skipped_lines"] = [" ".join(c for c in r if c)[:80] for r in sample[: k or 0]][:5]
    width = grid.shape[1]
    names = _names_above_units(sample, k, width, info) if k is not None else [f"열{j + 1}" for j in range(width)]
    if info.get("unit_row"):
        info["skipped_lines"] = info["skipped_lines"][: k - 1]
    names, info["renamed_columns"] = _unique_names(names)
    out = grid.iloc[(k + 1) if k is not None else 0 :].reset_index(drop=True)
    out.columns = names
    return out


def _read_excel(body: bytes, info: dict[str, Any], sheet: str | None) -> Any:
    import pandas as pd

    try:
        sheets = pd.read_excel(
            io.BytesIO(body), sheet_name=None, header=None, dtype=object, keep_default_na=False, na_values=[""]
        )
    except ImportError:
        raise  # 프로그램이 빠진 것이지 파일 탓이 아니다
    except Exception as e:  # noqa: BLE001
        raise TableReadError(f"엑셀 파일을 열 수 없습니다(암호가 걸렸거나 손상됨): {type(e).__name__}") from e
    sizes = {str(n): s.dropna(how="all").dropna(how="all", axis=1).shape for n, s in sheets.items()}
    info["sheets"] = [{"name": n, "rows": r, "cols": c} for n, (r, c) in sizes.items()]
    name = sheet if sheet in sizes else max(sizes, key=lambda n: sizes[n][0] * sizes[n][1])
    info["sheet"] = name
    grid = next(s for n, s in sheets.items() if str(n) == name)
    info["merged_cells"], info["merged_numbers"] = _fill_merged(body, name, grid)
    if len(grid) in _EXCEL_ROW_LIMITS:
        info["truncated"] = f"엑셀 한 시트의 최대 행 수({len(grid):,})와 같아, 자료가 잘렸을 수 있습니다."
    return _grid_to_table(grid, info)


def _fill_merged(body: bytes, sheet: str, grid: Any) -> tuple[int, int]:
    """세로로 병합된 칸은 첫 칸에만 값이 있다 — 아래 칸까지 같은 값으로 채운다. (채운 병합 수, 그중 숫자였던 수)."""
    from xml.etree import ElementTree

    def tag(e: Any) -> str:
        return e.tag.rsplit("}", 1)[-1]

    def column(letters: str) -> int:
        n = 0
        for ch in letters:
            n = n * 26 + ord(ch) - 64
        return n - 1

    try:
        with zipfile.ZipFile(io.BytesIO(body)) as zf:
            book = ElementTree.fromstring(zf.read("xl/workbook.xml"))
            links = ElementTree.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            rid = next(
                v for s in book.iter() if tag(s) == "sheet" and s.get("name") == sheet
                for k, v in s.attrib.items() if k.endswith("}id")
            )  # fmt: skip
            path = next(r.get("Target") for r in links if r.get("Id") == rid).lstrip("/")
            xml = zf.read(path if path.startswith("xl/") else f"xl/{path}")
    except Exception:  # noqa: BLE001 — 옛 .xls 이거나 구조가 다른 파일은 그대로 둔다
        return 0, 0
    filled = numbers = 0
    for m in re.finditer(rb'<(?:\w+:)?mergeCell ref="([A-Z]+)(\d+):[A-Z]+(\d+)"', xml):
        col, top, bottom = column(m[1].decode()), int(m[2]) - 1, int(m[3])
        if bottom - top > 1 and top < len(grid) and col < grid.shape[1]:
            grid.iloc[top:bottom, col] = grid.iat[top, col]
            filled += 1
            numbers += isinstance(grid.iat[top, col], (int, float)) and grid.iat[top, col] == grid.iat[top, col]
    return filled, numbers


def _read_json(body: bytes, info: dict[str, Any]) -> Any:
    import pandas as pd

    text, info["encoding"] = _decode(body)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        try:  # 한 줄에 하나씩 적은 JSON
            obj = [json.loads(line) for line in text.splitlines() if line.strip()]
        except json.JSONDecodeError as e:
            raise TableReadError("JSON 형식이 깨져 있어 읽을 수 없습니다.") from e
    if isinstance(obj, dict):
        lists = [v for v in obj.values() if isinstance(v, list) and v and isinstance(v[0], dict)]
        obj = max(lists, key=len) if lists else obj
    try:
        if isinstance(obj, list) and obj and all(isinstance(r, dict) for r in obj):
            df = pd.json_normalize(obj)
        else:
            df = pd.DataFrame(obj)
    except Exception as e:  # noqa: BLE001
        raise TableReadError("JSON 안에서 표 모양의 자료를 찾지 못했습니다.") from e
    df = df.reset_index(drop=True)
    df.columns, info["renamed_columns"] = _unique_names([str(c) for c in df.columns])
    return df


def read_raw(body: bytes, fmt: str, *, sheet: str | None = None) -> tuple[Any, dict[str, Any]]:
    """파일 → (값을 바꾸지 않은 표, 읽은 내역)."""
    import pandas as pd

    fmt = fmt.lower().lstrip(".")
    info: dict[str, Any] = {"format": fmt, "sheets": [], "skipped_lines": [], "ragged_rows": 0, "truncated": None}
    if fmt == "zip":
        try:
            zf = zipfile.ZipFile(io.BytesIO(body))
        except zipfile.BadZipFile as e:
            raise TableReadError("압축 파일이 깨져 있어 열 수 없습니다.") from e
        with zf:
            members = [
                i for i in zf.infolist()
                if i.filename.lower().endswith((".csv", ".tsv", ".txt", ".xlsx", ".xls", ".json", ".parquet"))
                and not i.filename.startswith("__MACOSX")
            ]  # fmt: skip
            if not members:
                raise TableReadError("압축 파일 안에 표 파일(CSV·엑셀 등)이 없습니다.")
            pick = max(members, key=lambda i: i.file_size)
            if pick.file_size > 1_000_000_000:
                raise TableReadError("압축을 푼 크기가 너무 큽니다(1GB 초과).")
            try:
                content = zf.read(pick)
            except (RuntimeError, zipfile.BadZipFile) as e:  # RuntimeError = 암호가 걸린 압축
                raise TableReadError("압축 파일에 암호가 걸렸거나 깨져 있어 열 수 없습니다.") from e
            raw, inner = read_raw(content, pick.filename.rsplit(".", 1)[-1], sheet=sheet)
        inner["members"] = [i.filename for i in members]
        inner["member"] = pick.filename
        return raw, inner
    really_excel = body[:4] in (b"PK\x03\x04", b"\xd0\xcf\x11\xe0")
    if really_excel and fmt in ("csv", "tsv", "txt", "html"):  # 이름만 바꾼 엑셀 파일
        fmt = "xlsx"
    if fmt in ("csv", "tsv", "txt", "html") or (fmt in ("xlsx", "xls") and not really_excel):
        raw = _read_text(body, info)  # 이름만 엑셀이고 속은 글자인 파일도 여기로
    elif fmt in ("xlsx", "xls"):
        raw = _read_excel(body, info, sheet)
    elif fmt == "json":
        raw = _read_json(body, info)
    elif fmt == "parquet":
        try:
            raw = pd.read_parquet(io.BytesIO(body))
            raw = raw.reset_index(drop=not any(n is not None for n in raw.index.names))  # 이름 있는 색인은 열이다
        except ImportError:
            raise  # 프로그램이 빠진 것이지 파일 탓이 아니다
        except Exception as e:  # noqa: BLE001
            raise TableReadError(f"parquet 파일을 열 수 없습니다: {type(e).__name__}") from e
        raw.columns, info["renamed_columns"] = _unique_names([str(c) for c in raw.columns])
    else:
        raise TableReadError(f"표로 읽을 수 없는 파일 형식입니다: {fmt}")
    return raw, info


# ---------------------------------------------------------------------------
# 글자 → 숫자 해석 (바꾼 내역을 note 에 적는다)
# ---------------------------------------------------------------------------
def _clean_number(text: str) -> str:
    m = _PAREN_NUM.match(text)
    return "-" + m.group(1).replace(",", "") if m else text.replace(",", "")


def _convert_text(s: Any, *, decimal_comma: bool) -> tuple[Any, dict[str, Any]]:
    """글자 열 하나를 해석한다. 같은 값은 한 번만 계산한다(유일값 기준)."""
    import numpy as np
    import pandas as pd

    codes, uniques = pd.factorize(s, use_na_sentinel=False)
    vals = ["" if u is None or u is pd.NaT or (isinstance(u, float) and u != u) else str(u).strip() for u in uniques]
    counts = np.bincount(codes, minlength=len(vals))
    note: dict[str, Any] = {}
    blank = np.array([v.lower() in _BLANK_TOKENS for v in vals], dtype=bool)
    maybe = np.array([v.lower() in _MAYBE_BLANK_TOKENS or v == "none" for v in vals], dtype=bool)
    blank &= ~maybe  # 'None' 은 프로그램이 적은 빈 값, 소문자 'none' 은 사람이 적은 '없음'일 수 있다
    others = [v for v, b, m in zip(vals, blank, maybe, strict=False) if not (b or m)]
    if others and not any(ch.isalnum() for v in others for ch in v):
        blank &= np.array([not v for v in vals], dtype=bool)  # '+'·'-' 로 적은 양성·음성 — '-' 는 빈 값이 아니다
    hidden = {v: int(n) for v, n, b in zip(vals, counts, blank, strict=False) if b and v}
    real = ~(blank | maybe)
    total = int(counts[real].sum())

    def as_text() -> tuple[Any, dict[str, Any]]:
        if hidden:
            note["hidden_missing"] = hidden
        soft = {v: int(n) for v, n, m in zip(vals, counts, maybe, strict=False) if m}
        if soft:
            note["maybe_missing"] = soft
        table = np.array([np.nan if b else v for v, b in zip(vals, blank, strict=False)], dtype=object)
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
            return as_text()

    digits = [
        re.sub(r"\D", "", v) if p and re.fullmatch(r"[-+]?\d+", v) else "" for v, p in zip(vals, plain, strict=False)
    ]
    lead0 = np.array([len(d) > 1 and d[0] == "0" for d in digits])
    if share(lead0) > 0.05:
        note["leading_zero"] = True
        return as_text()
    if any(len(d) >= 16 for d in digits):
        note["long_number"] = True
        return as_text()

    bad = real & ~plain
    if bad.any():
        note["bad_numbers"] = {
            "count": int(counts[bad].sum()),
            "examples": [v for v, b in zip(vals, bad, strict=False) if b][:5],
        }
    hidden.update({v: int(n) for v, n, m in zip(vals, counts, maybe, strict=False) if m})
    if hidden:
        note["hidden_missing"] = hidden
    if any(_PAREN_NUM.match(v) for v in vals):
        note["paren_negative"] = True
    if any("," in v for v, p in zip(vals, plain, strict=False) if p) and not note.get("decimal_comma"):
        note["thousands"] = True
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
            if pd.api.types.is_numeric_dtype(s.dtype):
                return s.astype("int64" if s.notna().all() and pd.api.types.is_integer_dtype(s.dtype) else float), {}
        if isinstance(s.dtype, pd.DatetimeTZDtype):
            return s.dt.tz_localize(None), {}
        return s, {}

    kinds = {type(v) for v in s if v is not None and not (isinstance(v, float) and v != v) and v is not pd.NaT}
    if kinds and not any(issubclass(k, str) for k in kinds):
        if all(issubclass(k, (bool, np.bool_)) for k in kinds):
            return (s.astype(bool) if s.notna().all() else s), {}
        if all(issubclass(k, (int, float, np.number, Decimal)) and not issubclass(k, bool) for k in kinds):
            return pd.to_numeric(s.map(lambda v: float(v) if isinstance(v, Decimal) else v), errors="coerce"), {}
        if all(issubclass(k, (dt.datetime, dt.date, np.datetime64)) for k in kinds):
            return pd.to_datetime(s, errors="coerce"), {}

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


def _find_total_and_note_rows(raw: Any) -> tuple[list[int], list[int]]:
    """이름표가 붙은 합계 행과 표 아래 각주 행의 위치."""
    import numpy as np
    import pandas as pd

    n = len(raw)
    total = np.zeros(n, dtype=bool)
    filled = np.zeros(n, dtype=int)
    first_filled: Any = None
    for j, c in enumerate(raw.columns):
        s = raw[c]
        if s.dtype != object:
            filled += s.notna().to_numpy()
            continue
        codes, uniques = pd.factorize(s, use_na_sentinel=False)
        texts = ["" if u is None or (isinstance(u, float) and u != u) else str(u).strip() for u in uniques]
        filled += np.array([bool(t) for t in texts])[codes]
        hit = np.array([0 < len(t) < 20 and bool(_TOTAL_CELL.search(t)) for t in texts], dtype=bool)[codes]
        if 0 < hit.mean() <= 0.3:
            total |= hit
        if j == 0:
            first_filled = np.array([bool(_NOTE_CELL.match(t)) for t in texts], dtype=bool)[codes]
    note = np.zeros(n, dtype=bool)
    if raw.shape[1] >= 3:
        lonely = (filled == 1) & ~total
        if lonely.mean() <= 0.05:
            note |= lonely
    if first_filled is not None and first_filled.mean() <= 0.05:
        note |= first_filled & (filled <= max(1, raw.shape[1] // 2))
    return np.flatnonzero(total).tolist(), np.flatnonzero(note).tolist()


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
    info["total_rows"], info["note_rows"] = _find_total_and_note_rows(raw)

    columns, notes, index = {}, {}, raw.index
    for c in list(raw.columns):
        columns[c], note = _convert_column(raw.pop(c), decimal_comma=info.get("delimiter") == ";")
        if note:
            notes[str(c)] = note
    info["columns"] = notes
    return pd.DataFrame(columns, index=index), info
