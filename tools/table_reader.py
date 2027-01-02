"""tools.table_reader — 업로드한 표 파일을 '글자 그대로' 먼저 읽고, 해석한 내역을 함께 돌려준다.

1단계 데이터 진단의 ① 읽기. 원칙은 두 가지다.

- 멋대로 바꾸지 않는다: 앞자리 0(``00123``)·긴 번호·단위가 섞인 값은 글자로 남긴다.
- 바꿨으면 알린다: 인코딩·구분 기호·제목 줄·숨은 결측·천 단위 쉼표·단위 제거를 ``info`` 에 적는다.

모든 분석 단계가 ``tools.file_store`` 를 거쳐 이 결과를 쓰므로, 진단한 표와 학습한 표가 항상 같다.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from dataclasses import dataclass
from typing import Any

from ada.core.logger import get_logger
from ada.security.pii_masking import hide_personal_headers, without_people
from tools import table_size
from tools.file_bundle import read_manifest
from tools.table_combine import (
    base_of,
    combine_name,
    copied_from,
    described_columns,
    join_one,
    label_of,
    offers_for,
    parse_combine,
    rewritten_rows,
    stack_gap,
    stacked_files,
)
from tools.table_finder import (
    UNDER,
    Part,
    drop_repeated_headers,
    has_second_header,
    has_titled_section,
    join_parts,
    pick_table,
    renamed_alike,
    split_grid,
)
from tools.table_keys import key_label, normalize_column_name
from tools.table_text import (
    DATABASE_BLANK,
    column_word,
    convert_column,
    find_total_and_note_rows,
    names_for_short_header,
    read_header,
    unique_names,
)

log = get_logger(__name__)

_EXCEL_ROW_LIMITS = (1_048_576, 65_536)


class TableReadError(table_size.TableRefusedError):
    """표로 읽을 수 없는 파일. 메시지는 사용자에게 그대로 보여 준다. file: 여러 파일 가운데 문제인 파일."""

    def __init__(self, message: str = "", file: str | None = None) -> None:
        super().__init__(message)
        self.file = file


def _decode_text(body: bytes) -> tuple[str, str]:
    if body.startswith((b"\xff\xfe", b"\xfe\xff")):
        return body.decode("utf-16"), "utf-16"
    for enc in ("utf-8-sig", "cp949"):
        try:
            return _fix_line_breaks(body.decode(enc)), enc.replace("-sig", "")
        except UnicodeDecodeError:
            continue
    text = body.decode("utf-8", errors="replace")
    if text.count("�") <= max(3, len(text) // 1000):  # 몇 글자만 깨진 utf-8
        return text, "utf-8(일부 깨짐)"
    try:
        import chardet

        enc = (chardet.detect(body[:65536]) or {}).get("encoding") or "latin-1"
        return body.decode(enc), f"{enc.lower()}(추정)"
    except (ImportError, LookupError, ValueError):  # 알아낸 이름이 모르는 글자표이거나 맞지 않는다
        return body.decode("latin-1"), "latin-1(추정)"


def _fix_line_breaks(text: str) -> str:
    """줄바꿈이 CR 하나뿐인 옛 매킨토시 파일."""
    return text if "\n" in text else text.replace("\r", "\n")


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
    if _JSON_START.match(_decode_text(body)[0][:2000]):  # 이름만 CSV 이고 속은 JSON 인 파일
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


@dataclass
class _Layout:
    """글자 파일이 칸을 나누는 방법: 구분 기호, 따옴표 쓰는 법, 칸 수, 앞부분의 줄들(줄 번호, 칸들)."""

    sep: str
    style: dict[str, Any]
    width: int
    rows: list[tuple[int, list[str]]]
    score: float = 0.0


def _list_quote_styles(head: str) -> list[dict[str, Any]]:
    """이 파일이 따옴표를 쓰는 법의 후보. 맞는 것은 그렇게 읽을 때 줄마다 칸 수가 더 잘 맞는지로 안다."""
    styles: list[dict[str, Any]] = [{}]
    if '\\"' in head:  # 따옴표를 \\" 로 적은 파일
        styles.append({"escapechar": "\\"})
    if re.search(r'[,;\t|] +"', head):  # 구분 기호 뒤에 빈칸을 두고 따옴표를 연 파일
        styles.append({"skipinitialspace": True})
    if re.search(r"(?m)(?:^|[,;\t|])'[^'\n]*'(?=[,;\t|]|\r?$)", head):  # 작은따옴표로 묶은 파일
        styles.append({"quotechar": "'"})
    return styles


def _find_layout(head: str) -> _Layout | None:
    """줄마다 칸 수가 가장 잘 맞는 구분 기호. 표로 읽을 만한 것이 없으면 None."""
    best: _Layout | None = None
    styles = _list_quote_styles(head)
    for sep, style in ((s, k) for s in ",;\t|" for k in styles):
        rows = _first_lines(head, sep, style)
        if not rows:
            continue
        sizes = [len(r) for _, r in rows]
        width = max(set(sizes), key=lambda w: (sizes.count(w), w))
        score = (sizes.count(width) / len(sizes)) * (1 + width**0.5) if width > 1 else 0.0
        fits = width > 1 and _all_fit(rows, width)
        better = bool(style) and fits and best is not None and best.sep == sep and not _all_fit(best.rows, best.width)
        if best is None or score > best.score or better:
            best = _Layout(sep, style, width, rows, score)
    if best is None or sum(len(r) == best.width for _, r in best.rows) < 0.6 * len(best.rows):
        # 줄마다 칸 수가 제각각이다 — 문장 속 쉼표를 구분 기호로 잘못 본 것이고, 빈칸으로 나눈 파일일 수 있다
        spaced = _first_lines(head, " ", {"skipinitialspace": True})
        if spaced and len(spaced[0][1]) > 2 and _all_fit(spaced, len(spaced[0][1])):
            best = _Layout(" ", {"skipinitialspace": True}, len(spaced[0][1]), spaced)
    return best if best and best.width >= 2 else None


def _find_names(layout: _Layout, info: dict[str, Any]) -> tuple[list[str], int]:
    """(열 이름, 자료가 시작하는 줄)."""
    rows, lines = layout.rows, [r for _, r in layout.rows]
    k, names = read_header(lines, layout.width, info)
    if k is None:
        info["header_row"] = None
        return names, rows[0][0]
    if len(lines[k]) == layout.width - 1 and not info.get("two_row_header"):
        names = names_for_short_header(lines[k], lines[k + 1 :], layout.width, info)
    info["header_row"] = rows[k][0] + 1
    if k + 1 >= len(rows):
        raise TableReadError("제목 줄만 있고 자료가 없습니다.")
    return names, rows[k + 1][0]


def _skip_lines(text: str, count: int) -> str:
    pos = 0
    for _ in range(count):
        end = text.find("\n", pos)
        if end < 0:
            break
        pos = end + 1
    return text[pos:]


def _read_rows(text: str, layout: _Layout, names: list[str], info: dict[str, Any]) -> Any:
    """제목 줄을 뺀 글 → 표. 칸 수가 들쭉날쭉하면 한 줄씩 읽어 맞춘다."""
    import pandas as pd

    sep, width, style = layout.sep, layout.width, layout.style
    try:
        raw = pd.read_csv(
            io.StringIO(text), sep=sep, header=None, dtype=str, keep_default_na=False, na_filter=False,
            index_col=False, **style,
        )  # fmt: skip
        if raw.shape[1] != width:
            raise ValueError("폭 불일치")
        raw.columns = names
        # pandas 는 칸이 모자란 줄을 말없이 빈 값으로 채운다 — 구분 기호 수가 맞지 않을 때만 세어 알린다
        if '"' in text or text.count(sep) < len(raw) * (width - 1):
            if (raw.iloc[:, -1] == "").any():
                lines = csv.reader(io.StringIO(text), delimiter=sep, **style)
                info["ragged_rows"] = sum(len(r) < width for r in lines if any(c.strip() for c in r))
        return raw
    except Exception as e:  # noqa: BLE001 — 칸 수가 들쭉날쭉한 파일은 한 줄씩 읽는다
        log.info("table_read_line_by_line", error=type(e).__name__)
    fixed, ragged = [], 0
    for r in csv.reader(io.StringIO(text), delimiter=sep, **style):
        if not any(c.strip() for c in r):
            continue
        ragged += len(r) != width
        fixed.append((r + [""] * width)[:width])
    info["ragged_rows"] = ragged
    return pd.DataFrame(fixed, columns=names, dtype=str)


def _read_text(body: bytes, info: dict[str, Any]) -> Any:
    text, info["encoding"] = _decode_text(body)
    if not text.strip():
        raise TableReadError("빈 파일입니다.")
    if re.match(r"\s*<(?:!doctype|!--|html|head|meta|body|table|\?xml)", text[:200], re.I):
        return _read_html(text, info)

    _reject_settings(text)
    if "\\N" in text:  # 데이터베이스가 빈 값으로 내보낸 \N — 역슬래시를 먼저 풀면 글자 'N'이 되어 버린다
        text = DATABASE_BLANK.sub("", text)

    head = text[:200_000]
    if len(text) > len(head):
        head = head[: head.rfind("\n") + 1] or head
    csv.field_size_limit(10_000_000)
    layout = _find_layout(head)
    if layout is None:
        tabbed = _tabs_for_spaces(text)
        if tabbed:
            return _read_text(tabbed.encode(), info)
        raise TableReadError("열이 하나뿐이거나 구분 기호를 찾을 수 없어 표로 읽을 수 없습니다.")
    info["delimiter"] = layout.sep

    names, data_line = _find_names(layout, info)
    body_text = _skip_lines(text, data_line)
    # 작은따옴표는 글 속의 어깻점일 수 있어 세지 않는다
    closed = body_text.replace('\\"', "") if "escapechar" in layout.style else body_text
    if "quotechar" not in layout.style and closed.count('"') % 2:
        info["truncated"] = "따옴표가 닫히지 않은 채 끝나, 파일이 중간에 잘렸을 수 있습니다."
    raw = _read_rows(body_text, layout, names, info)
    info["text"], info["style"] = text, layout.style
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
    k, names = read_header(sample, grid.shape[1], info)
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
        own["merged_cells"], own["merged_numbers"], own["merged_at"] = _fill_merged(xml, grid)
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
    except Exception as e:  # noqa: BLE001 — 숨긴 시트인지만 모른 채 읽는다
        log.info("sheet_layout_unknown", error=type(e).__name__)
    return out


def _hidden_rows(xml: bytes, rows: int) -> int:
    found = {int(m[1]) for m in re.finditer(rb'<(?:\w+:)?row [^>]*?\br="(\d+)"[^>]*\bhidden="(?:1|true)"', xml)}
    return sum(r <= rows for r in found)


def _fill_merged(xml: bytes, grid: Any) -> tuple[int, int, str]:
    """세로로 병합된 칸은 첫 칸에만 값이 있다 — 아래 칸까지 같은 값으로 채운다.

    (채운 병합 수, 그중 숫자였던 수, 숫자였던 곳).
    """

    def column(letters: str) -> int:
        n = 0
        for ch in letters:
            n = n * 26 + ord(ch) - 64
        return n - 1

    def title(col: int, top: int) -> str:
        # 가장 가까운 위쪽 글자가 그 표의 제목이다. '(분)'·'단위: 분' 은 제목이 아니다
        above = (str(x).strip() for x in grid.iloc[:top, col][::-1] if isinstance(x, str) and x.strip())
        return next((x for x in above if not re.match(r"[(\[]|단위", x)), "")[:30]

    filled = numbers = 0
    places: dict[str, str] = {}  # {제목: 엑셀 칸} — 어느 칸을 말하는지 알아야 답할 수 있다
    for m in re.finditer(rb'<(?:\w+:)?mergeCell ref="([A-Z]+)(\d+):[A-Z]+(\d+)"', xml):
        col, top, bottom = column(m[1].decode()), int(m[2]) - 1, int(m[3])
        if bottom - top > 1 and top < len(grid) and col < grid.shape[1]:
            grid.iloc[top:bottom, col] = grid.iat[top, col]
            filled += 1
            if isinstance(grid.iat[top, col], (int, float)) and grid.iat[top, col] == grid.iat[top, col]:
                numbers += 1
                letters = m[1].decode()
                places.setdefault(title(col, top) or f"{letters}열", f"{letters}{top + 1}~{letters}{bottom}")
    shown = [f"'{name}' 의 {cells}" for name, cells in list(places.items())[:3]]
    return filled, numbers, ", ".join(shown)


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


def _convert_long_number(digits: str) -> int | str:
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
    text, info["encoding"] = _decode_text(body)
    try:
        obj = json.loads(text, parse_int=_convert_long_number)
    except json.JSONDecodeError:
        try:  # 한 줄에 하나씩 적은 JSON
            obj = [json.loads(line, parse_int=_convert_long_number) for line in text.splitlines() if line.strip()]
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
    df.columns, info["renamed_columns"] = unique_names([str(c) for c in df.columns])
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
        raw.columns, info["renamed_columns"] = unique_names([str(c) for c in raw.columns])
    else:
        raise TableReadError(f"표로 읽을 수 없는 파일 형식입니다: {fmt}")
    return [Part("", "file", raw, info)]


def _hide_headers(raw: Any, info: dict[str, Any], key: bytes) -> None:
    """열 이름 자리에 적힌 개인정보를 가린다. 읽은 내역에 적어 둔 이름도 함께 바꾼다."""
    if not hasattr(raw, "columns"):
        return
    safe = hide_personal_headers(raw.columns, key)
    if info.get("header_two"):  # 첫 기록을 열 이름으로 읽었을 수 있다 — 사람 이름이 열 이름으로 나가지 않게
        below = [raw.iloc[:, i].dropna().unique()[:500] for i in range(raw.shape[1])]
        over = info.get("header_over") or []
        # 제목은 값이 있는 열에만 차례로 붙는다. 빈 열이 끼어 있어도 옆 열의 제목을 쓰지 않는다
        full = [any(str(x).strip() for x in v) for v in below]
        titles = iter(over if sum(full) == len(over) else [""] * len(safe))
        over = [next(titles) if f else "" for f in full]
        safe = without_people(safe, over, below, column_word)
    changed = {str(a): b for a, b in zip(raw.columns, safe, strict=True) if a != b}
    if changed:
        raw.columns = safe
        info["hidden_headers"] = (info.get("hidden_headers") or 0) + len(changed)
        renamed = info.get("renamed_columns")
        if isinstance(renamed, list):
            info["renamed_columns"] = [changed.get(str(x), x) if isinstance(x, str) else x for x in renamed]


def read_raw(body: bytes, fmt: str, *, sheet: str | None = None) -> tuple[Any, dict[str, Any]]:
    """파일 → (값을 바꾸지 않은 표, 읽은 내역). sheet 는 고른 표의 이름 — 없으면 가장 큰 표를 읽는다.

    함께 올린 파일 묶음이면 sheet 는 기준 표 이름이거나 합치는 법(``tools.table_combine``)이다.
    """
    parts = _find_parts(body, fmt)
    key = hashlib.sha256(body).digest()
    for p in parts:
        _hide_headers(p.raw, p.info, key)
    parts, meanings, told_in = _read_descriptions(parts)
    if parts and (parts[0].info.get("bundle") or _belong_together(parts, sheet)):
        raw, info = _pick_in_bundle(parts, sheet)
    else:
        raw, info = pick_table(parts, sheet, TableReadError)
    _hide_headers(raw, info, key)  # 뒤집은 표는 첫 열의 값이 열 이름이 된다
    per_cell = info.get("format") in ("xlsx", "xls", "parquet") or fmt.lower().lstrip(".") == "zip"
    chosen = sheet is not None
    try:
        later = table_size.check_after_reading(raw, info, len(body), TableReadError, chosen=chosen, excel=per_cell)
    except TableReadError as e:
        if info.get("combined"):
            text = str(e).replace(" 다시 올려 주세요.", " 다시 올리거나, 잇는 표를 줄여 주세요.")
            joined = TableReadError(f"표를 합치면 {text}")
            joined.size = e.size
            raise joined from e
        raise
    if meanings := {c: t for c, t in meanings.items() if c in set(map(str, raw.columns))}:
        info["described"] = {"files": told_in, "columns": meanings}
        if combined := info.get("combined"):
            combined["not_tables"] = [n for n in combined.get("not_tables") or [] if n not in told_in]
    if later:  # 이 표는 열이 너무 많다 — 범위 안의 다른 표를 고르게 한다(고른 뒤 다시 본다)
        info["table_question"] = {**(info.get("table_question") or {}), "must": True}
        info["columns_unchecked"] = True
    return raw, info


def _read_descriptions(parts: list[Part]) -> tuple[list[Part], dict[str, str], list[str]]:
    """열의 뜻을 적은 파일·시트를 가려낸다. (나머지 표, {열 이름: 적힌 뜻}, 설명표 이름). 기록이 아니라 잇지 않는다."""
    meanings: dict[str, str] = {}
    told_in: list[str] = []
    for p in sorted(parts, key=lambda p: len(p.raw)):
        rest = [q for q in parts if q is not p and q.name not in told_in and len(q.raw) >= len(p.raw)]
        found = described_columns(p.raw, [c for q in rest for c in q.raw.columns]) if rest else {}
        if found:
            meanings = {**found, **meanings}
            told_in.append(p.name)
    return [p for p in parts if p.name not in told_in], meanings, told_in


_LOOK_AT_SHEETS = 8  # 엑셀 시트끼리 이어지는지는 큰 것부터 이만큼만 견준다


def _belong_together(parts: list[Part], sheet: str | None) -> bool:
    """압축 파일이나 엑셀 한 권에 든 표들을 따로 올린 파일들처럼 다룰지.

    파일을 여럿 압축했으면 언제나 그렇다. 엑셀 시트는 서로 이어지는 표가 하나라도 있을 때다. 어느 표를 기준으로
    골랐는지에 따라 달라지면 안 된다 — 고른 표에 이을 열이 없다고 나머지를 말없이 버리게 된다.
    """
    if parse_combine(sheet):
        return True
    usable = [p for p in parts if p.kind in ("sheet", "file") and p.raw.shape[1] >= 2 and len(p.raw)]
    if len(usable) < 2 or len(usable) != len({p.name for p in usable}):
        return False
    if sheet and all(p.name != sheet for p in usable):  # 뒤집은 표나 이어 붙인 표를 골랐다
        return False
    if len({p.info.get("member") for p in usable}) >= 2:
        return True
    big = sorted(usable, key=lambda p: (p.hidden, -len(p.raw) * p.raw.shape[1]))[:_LOOK_AT_SHEETS]
    return any(
        o["kind"] in ("join", "child", "many", "format")
        for i, base in enumerate(big[:-1])
        for o in offers_for(base.raw, [(p.name, p.raw) for p in big[i + 1 :]], None, base.name)
    )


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
                out.append(n if member == "None" else f"{member}{UNDER}{n}")
    return sorted(set(out))


def _pick_in_bundle(parts: list[Part], sheet: str | None) -> tuple[Any, dict[str, Any]]:
    """함께 올린 파일들에서 기준 표를 고르고, 다른 표를 어떻게 이을 수 있는지 적는다. 합치는 법이면 그대로 합친다.

    AI 가 혼자 하는 것은 열 구성이 똑같은 표 이어 붙이기뿐이다. 다른 표를 잇는 것은 사람이 확인한다.
    """
    usable = [p for p in parts if p.raw.shape[1] >= 2 and len(p.raw)] or parts
    groups, copies = _group_same_columns(usable)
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
    biggest = max(
        (p for p in usable if p.name not in copies), key=lambda p: (not p.hidden, len(p.raw) * p.raw.shape[1])
    )
    whole = next((g for g in stacks if any(p is biggest for p in g)), None)  # 나뉘어 적힌 기준 표
    if whole:  # 이어 붙이면 범위를 넘는다 — 묻지 않고 거절하지 말고, 하나를 고를 수 있게 한다(고른 표로 다시 본다)
        rows, cols = sum(len(p.raw) for p in whole), whole[0].raw.shape[1] + 1  # 출처 열 하나가 더해진다
        if rows > table_size.MAX_ROWS or rows * cols > table_size.MAX_CELLS:
            whole = None
    if sheet is None:  # 모든 파일의 열 구성이 똑같으면 묻지 않고 이어 붙인다
        sheet_used = combine_name({"stack": [p.name for p in whole]}) if whole else biggest.name
        must = whole is None or len(whole) < len(usable)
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
        files, repeated = stacked_files(raw, info["source_column"])
        again = rewritten_rows(raw, info["source_column"])
    else:
        raw, info = mates[0].raw, dict(mates[0].info)
        files, repeated, again = [], 0, []
    totals = lambda df: sum(find_total_and_note_rows(df)[:2], [])  # noqa: E731 — 붙는 표의 합계·설명 줄
    base_name = " › ".join(recipe["stack"])
    offers = offers_for(raw, [(p.name, p.raw) for p in others], totals, base_name)
    joined, undated, raw, offers = _join_chosen_tables(recipe, offers, raw, by_name, totals, others, base_name)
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
            "why": (f"파일 {n}개를 받았습니다" if n > 1 else f"표가 {len(usable)}개 들어 있습니다")
            + ". 맞힐 값(타겟)이 든 표를 기준으로 고르면,"
            " 나머지 표는 이을 수 있는지 하나씩"
            " 확인합니다." + "".join(f" {t}" for t in copies.values()),
        },
        copies=copies,
        combine_offers=offers,
        stacked=files,
        stacked_again=repeated,
        stacked_rewritten=again,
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


def _join_chosen_tables(
    recipe: Any, offers: list[dict[str, Any]], raw: Any, by_name: Any, totals: Any, others: Any, base_name: Any
) -> tuple[list[dict[str, Any]], dict[str, str], Any, list[dict[str, Any]]]:
    """고른 대로 표를 하나씩 옆으로 잇는다."""
    joined, undated = [], {}
    # 다른 표를 거쳐 이어지는 표도 있다(주문 → 고객 → 할인). 이을 수 있는 것부터 잇고, 남은 표는 이은 표와 다시 견준다
    todo = list(recipe["join"])
    while todo:
        ready = {
            o["part"]: (o, j) for j in todo for o in offers
            if o["part"] == j["part"] and o["kind"] == "join" and o["key"] == j["key"]
        }  # fmt: skip
        if not ready:
            j = todo[0]
            raise TableReadError(
                f"'{j['part']}' 표를 '{key_label(j['key'])}' 열로 이을 수 없게 되었습니다. 파일을 다시 올려 주세요."
            )
        offer, j = next(iter(ready.values()))
        todo.remove(j)
        try:
            raw, done = join_one(
                raw,
                by_name[j["part"]].raw,
                j["key"],
                j["part"],
                totals,
                j.get("other_key"),
                j.get("zeros", False),
                j.get("once", False),
                j.get("period"),
            )
        except ValueError as e:
            raise TableReadError(str(e)) from e
        joined.append(done)
        if offer["undated"]:
            undated.update(dict.fromkeys(done["columns"], j["part"]))
        settled = {x["part"] for x in joined}
        rest = offers_for(raw, [(p.name, p.raw) for p in others if p.name not in settled], totals, base_name)
        again = {o["part"]: o for o in rest}
        # 먼저 정한 표와의 관계는 그대로 두고, 이을 길이 없던 표만 새로 본다
        offers = [again[o["part"]] if o["part"] in again and o["kind"] not in ("join", "stack") else o for o in offers]
    return joined, undated, raw, offers


def _group_same_columns(usable: list[str]) -> tuple[dict[frozenset[str], list[Part]], dict[str, str]]:
    """열 구성이 같은 파일끼리 묶고, 다른 파일에 모두 들어 있는 옛 파일을 가려낸다."""
    groups: dict[frozenset[str], list[Part]] = {}
    for p in usable:
        groups.setdefault(frozenset(normalize_column_name(c) for c in p.raw.columns), []).append(p)
    for names in sorted(groups, key=lambda k: -sum(len(p.raw) for p in groups[k])):  # 이름만 바뀐 열이 있는 파일
        for more in [k for k in groups if k != names and names in groups]:
            if renamed_alike(groups[names][0].raw, groups[more][0].raw):
                groups[names] += groups.pop(more)
    copies: dict[str, str] = {}  # 다른 파일에 줄이 모두 들어 있는 옛 파일 → 그 까닭. 이어 붙이면 두 번 세게 된다
    for names, g in groups.items():
        kept: list[Part] = []
        for p in sorted(g, key=lambda p: -len(p.raw)):
            why = next((t for k in kept if (t := copied_from(k.raw, p.raw, p.name, k.name))), "")
            if why:
                copies[p.name] = why
            else:
                kept.append(p)
        groups[names] = [p for p in g if p.name not in copies]
    return groups, copies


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
    info["total_rows"], info["note_rows"], info["maybe_totals"] = find_total_and_note_rows(raw)

    columns, notes, index = {}, {}, raw.index
    wide = raw.shape[1] > 300  # 하나씩 떼어 내면 메모리를 아끼지만, 열이 많으면 떼어 낼 때마다 표 전체를 손본다
    for i, c in enumerate(list(raw.columns)):
        s = raw.iloc[:, i] if wide else raw.pop(c)
        columns[c], note = convert_column(s, decimal_comma=info.get("delimiter") == ";")
        cells = (note.get("bad_numbers") or {}).pop("cells", None)
        if cells:
            info.setdefault("blanked_text", {})[str(c)] = cells
        if note:
            notes[str(c)] = note
    info["columns"] = notes
    return pd.DataFrame(columns, index=index), info
