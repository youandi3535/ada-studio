"""표를 다 읽기 전에 크기를 재서, 이 컴퓨터가 감당할 수 없는 표는 이유와 함께 거절한다.

받는 범위(경계값 포함, 1 GiB = 1,073,741,824 바이트):

- 열        2개 이상 ~ 100개 이하
- 행        1개 이상 ~ 500,000개 이하 (분석에 필요한 최소 행 수는 진단이 따로 본다)
- 칸(행×열)  2개 이상 ~ 4,000,000개 이하
- 예상 메모리 0 ~ 1 GiB 이하 — 실제로 쓰는 메모리를 1.5 GiB 이하로 두려고, 측정 오차 여유 0.5 GiB 를 뺐다
- 파일 크기는 업로드에서 막는다(``MAX_UPLOAD_SIZE_MB``, 100 MiB 이하)

메모리 식은 표 읽기 + 계산 진단 1번의 최대 메모리를 글자 파일 21개와 엑셀 4개로 잰 값에 맞췄다.
칸 수만으로는 모자라다 — 칸마다 글자가 길면 파일이 크고 읽는 동안 그 글자를 여러 벌 복사하며,
열이 많을수록 칸 하나에 드는 메모리도 늘어난다.
행·열 각각의 상한은 표를 고른 뒤에 본다 — 행과 열이 뒤바뀐 표(300열 × 9행)는 돌려 읽으면 받는 범위다.
"""

from __future__ import annotations

import csv
import io
import re
import zipfile
from typing import Any

from ada.core.logger import get_logger

log = get_logger(__name__)

GIB = 1 << 30
MAX_COLUMNS = 100
MAX_ROWS = 500_000
MAX_CELLS = 4_000_000
MAX_MEMORY = GIB  # 예상 메모리 상한(바이트)
MAX_FILE_BYTES = 100 * 1024 * 1024  # 파일 하나의 크기 상한(100 MiB)

# 바이트 = 기본 + 파일 바이트마다 + 칸마다 + 칸마다×열 수 (맥에서 잰 최대 상주 메모리에 맞춤)
_BASE = 219_400_000
_PER_FILE_BYTE = 8.01
_PER_CELL = 66.7
_PER_CELL_PER_COLUMN = 0.21
_PER_EXCEL_CELL = 150.0  # 엑셀은 압축 파일이라 파일 크기 대신 칸마다(시트를 파이썬 값으로 모두 읽는다)
_PER_EXCEL_TEXT_BYTE = 2.0  # 엑셀 안 글자(공유 문자열)는 한 번 읽혀 칸들이 같이 쓴다 — 추정, 긴 글 엑셀은 재지 않았다
_PER_SPLIT_CELL = 100.0  # 한 파일에 섞인 표를 나눌 때, 표 전체를 한 번 더 격자로 만드는 몫
_SLACK = 1.02  # 읽기 전에는 행 수를 줄바꿈으로 어림한다 — 제목·빈 줄 몫만큼 봐준다(읽은 뒤 정확히 다시 본다)


class TableRefusedError(ValueError):
    """받지 않은 표. 크기 때문이면 그 크기를 담는다 — 화면이 어느 기준을 넘었는지 그린다."""

    size: tuple[int, int, int, bool] | None = None  # (행, 열, 메모리, 어림인지)


class TableTooBigError(TableRefusedError):
    """받을 수 있는 범위를 넘는 표. 메시지는 사용자에게 그대로 보여 준다."""


def estimate_memory(rows: int, columns: int, file_bytes: int, *, excel: bool = False) -> int:
    """이 표를 읽고 진단할 때의 최대 메모리 예상(바이트)."""
    cells = rows * columns
    if excel:  # file_bytes = 엑셀 안 글자의 크기(읽기 전) 또는 압축 파일 크기(읽은 뒤)
        reading = _PER_EXCEL_CELL * cells + _PER_EXCEL_TEXT_BYTE * file_bytes
    else:
        reading = _PER_FILE_BYTE * file_bytes + _PER_CELL * cells
    return int(_BASE + reading + _PER_CELL_PER_COLUMN * cells * columns)


def can_split(rows: int, columns: int, file_bytes: int) -> bool:
    """섞인 표를 나누려고 표 전체를 한 벌 더 만들어도 메모리 범위 안인지."""
    extra = _PER_SPLIT_CELL * rows * columns
    return estimate_memory(rows, columns, file_bytes) + extra <= MAX_MEMORY


def fits_sides(rows: int, columns: int) -> bool:
    return rows <= MAX_ROWS and columns <= MAX_COLUMNS


def _with_size(e: TableRefusedError, rows: int, columns: int, memory: int, rough: bool) -> TableRefusedError:
    """크기 때문에 거절한 까닭에 그 크기를 붙인다."""
    e.size = (rows, columns, memory, rough)
    return e


def check_shape(
    rows: int,
    columns: int,
    file_bytes: int,
    error: type[TableRefusedError],
    *,
    excel: bool = False,
    rough: bool = False,
    sides: bool = True,
    memory: bool = True,
) -> None:
    """범위를 넘으면 ``error`` 를 어느 기준을 넘었는지·지금 값·줄이는 방법과 함께 던진다.

    rough — 읽기 전 어림값이다. 행·칸은 어림의 오차만큼 봐주고, 문구에 '약' 을 붙인다.
    sides — 열 수도 본다. 표를 돌려 읽을 수 있는지 모를 때(읽기 전)는 칸·메모리·행만 본다.
    """
    about = "약 " if rough else ""
    slack = _SLACK if rough else 1.0
    need = estimate_memory(rows, columns, file_bytes, excel=excel)

    def refuse(text: str) -> TableRefusedError:
        return _with_size(error(text), rows, columns, need, rough)

    if sides and columns > MAX_COLUMNS:
        raise refuse(
            f"열이 {about}{columns:,}개라, 받을 수 있는 범위(2~{MAX_COLUMNS}개)를 넘습니다. "
            "분석에 쓰지 않을 열을 빼고 다시 올려 주세요."
        )
    if rows > MAX_ROWS * slack:
        raise refuse(
            f"행이 {about}{rows:,}개라, 받을 수 있는 범위(최대 {MAX_ROWS:,}개)를 넘습니다. "
            "기간·대상을 좁히거나 행 일부를 뽑아 다시 올려 주세요."
        )
    cells = rows * columns
    if cells > MAX_CELLS * slack:
        raise refuse(
            f"칸이 {about}{cells:,}개(행 {rows:,} × 열 {columns:,})라, "
            f"받을 수 있는 범위(최대 {MAX_CELLS:,}칸)를 넘습니다. "
            "쓰지 않을 열을 빼거나 행을 줄여 다시 올려 주세요."
        )
    if memory and need > MAX_MEMORY * slack:
        raise refuse(
            f"이 표를 읽고 진단하려면 메모리가 약 {need / GIB:.2f} GiB 들 것으로 계산되어, "
            f"받을 수 있는 범위({MAX_MEMORY / GIB:.0f} GiB 이하)를 넘습니다. "
            "긴 글이 든 열을 빼거나 행을 줄여 다시 올려 주세요."
        )


# ---------------------------------------------------------------------------
# 읽기 전 어림 — 파일 크기·머리줄·줄바꿈 수, 엑셀은 시트에 적힌 크기
# ---------------------------------------------------------------------------
_HEAD = 1_000_000


def text_shape(body: bytes) -> tuple[int, int] | None:
    """쉼표·탭 등으로 나눈 글자 파일의 (행, 열) 어림. 표로 보이지 않으면 None — 판단은 표 읽기에 맡긴다.

    행 = 따옴표 안을 지운 뒤의 줄 수 − 빈 줄 − 제목 줄(칸 안의 줄바꿈은 행이 아니다).
    """
    if body.startswith((b"\xff\xfe", b"\xfe\xff")) or b"\n" not in body:
        return None  # 두 바이트 글자·CR 만 쓰는 파일은 읽은 뒤 정확히 본다
    head = body[:_HEAD].decode("utf-8", errors="replace")  # cp949 라도 구분 기호와 줄바꿈은 그대로다
    if re.match(r"\s*[<{\[]", head[:200]):  # 웹 문서·JSON
        return None
    if len(body) > _HEAD:
        head = head[: head.rfind("\n") + 1]
    best: tuple[float, int] | None = None
    for sep in ",;\t|":
        sizes = []
        try:
            for r in csv.reader(io.StringIO(head), delimiter=sep):
                if any(c.strip() for c in r):
                    sizes.append(len(r))
                if len(sizes) >= 2000:
                    break
        except csv.Error:
            continue
        if not sizes:
            continue
        width = max(set(sizes), key=lambda w: (sizes.count(w), w))
        score = sizes.count(width) / len(sizes) * (1 + width**0.5) if width > 1 else 0.0
        if best is None or score > best[0]:
            best = (score, width)
    if best is None or best[1] < 2:
        return None
    outside = _QUOTED.sub(b"", body) if b'"' in body else body
    lines = outside.count(b"\n") + (not outside.endswith(b"\n"))
    blank = len(re.findall(rb"(?<=\n)\r?(?=\n)", outside))
    return max(lines - blank - 1, 1), best[1]


_QUOTED = re.compile(rb'(?m)(?:^|(?<=[,;\t|]))"(?:[^"]|"")*"(?=[,;\t|\r\n]|$)')  # 칸 맨 앞에서 연 따옴표만(24" 는 아님)
_DIMENSION = re.compile(rb'<(?:\w+:)?dimension ref="([A-Z]+)?(\d+)?:?([A-Z]+)(\d+)"')


def _column_number(letters: bytes) -> int:
    n = 0
    for ch in letters:
        n = n * 26 + ch - 64
    return n


# 값·식이 든 칸. 서식만 칠한 칸은 값이 없다
_VALUE_CELL = re.compile(rb'<(?:\w+:)?c r="([A-Z]+)(\d+)"[^>]*?(?<!/)>\s*<(?:\w+:)?(?:v|is|f)\b')
_STRINGS = "xl/sharedStrings.xml"


def _scan_sheet(f: Any, first: bytes) -> tuple[int, int]:
    """시트 글을 흘려 읽으며 값이 든 칸의 가장 큰 (행 번호, 열 번호)."""
    rows = cols = 0
    tail, chunk = b"", first
    while chunk:
        for letters, number in _VALUE_CELL.findall(tail + chunk):
            rows, cols = max(rows, int(number)), max(cols, _column_number(letters))
        tail, chunk = chunk[-80:], f.read(1 << 20)
    return rows, cols


def excel_shapes(body: bytes) -> list[tuple[int, int]]:
    """xlsx 시트마다 (행, 열) 어림.

    시트 앞에 적힌 크기가 범위 안이면 그대로 쓰고, 아니면(서식만 칠한 행일 수 있다) 값이 든 칸을 흘려 읽으며 센다.
    """
    shapes = []
    try:
        zf = zipfile.ZipFile(io.BytesIO(body))
    except zipfile.BadZipFile:
        return []
    with zf:
        for item in zf.infolist():
            if not (item.filename.startswith("xl/worksheets/") and item.filename.endswith(".xml")):
                continue
            with zf.open(item) as f:
                start = f.read(4096)
                m = _DIMENSION.search(start)
                if m and m.group(4) and m.group(2):
                    rows = int(m.group(4)) - int(m.group(2)) + 1
                    cols = _column_number(m.group(3)) - _column_number(m.group(1) or b"A") + 1
                    if rows <= MAX_ROWS and rows * cols <= MAX_CELLS:
                        shapes.append((rows, cols))
                        continue
                shapes.append(_scan_sheet(f, start))
    return shapes


def excel_text_bytes(body: bytes) -> int:
    """엑셀 안 글자(공유 문자열)의 풀린 크기."""
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as zf:
            return zf.getinfo(_STRINGS).file_size
    except (zipfile.BadZipFile, KeyError):
        return 0


def parquet_shape(body: bytes) -> tuple[int, int] | None:
    try:
        import pyarrow.parquet as pq

        meta = pq.ParquetFile(io.BytesIO(body)).metadata
        return meta.num_rows, meta.num_columns
    except Exception as e:  # noqa: BLE001 — 프로그램이 없거나 깨진 파일은 표 읽기가 알린다
        log.info("parquet_size_unknown", error=type(e).__name__)
        return None


class _RoughSize:
    """읽기 전 어림: 분석할 표(가장 큰 표)의 행·열, 함께 읽는 모든 표의 (행, 열), 메모리 식에 넣을 바이트."""

    def __init__(self, rows: int, cols: int, every: list[tuple[int, int]], data_bytes: int, excel: bool) -> None:
        self.rows, self.cols, self.every, self.data_bytes, self.excel = rows, cols, every, data_bytes, excel

    def add_up_memory(self) -> int:
        cells = sum(_PER_CELL_PER_COLUMN * r * c * c for r, c in self.every)
        if self.excel:
            per = _PER_EXCEL_CELL * sum(r * c for r, c in self.every) + _PER_EXCEL_TEXT_BYTE * self.data_bytes
        else:
            per = _PER_FILE_BYTE * self.data_bytes + _PER_CELL * sum(r * c for r, c in self.every)
        return int(_BASE + per + cells)


def _measure_roughly(body: bytes, fmt: str) -> _RoughSize | None:
    """어림할 수 없는 형식(JSON·옛 엑셀·웹 문서·압축 파일)은 None — 읽은 뒤 정확히 본다."""
    fmt = fmt.lower().lstrip(".")
    if fmt == "zip":
        return None
    if body[:4] == b"PK\x03\x04":  # 엑셀은 압축 파일이라 파일 크기 대신 칸마다 센다. 모든 시트를 함께 읽는다
        shapes = excel_shapes(body)
        if not shapes:
            return None
        rows, cols = max(shapes, key=lambda s: s[0] * s[1])
        return _RoughSize(rows, cols, shapes, excel_text_bytes(body), True)
    if fmt == "parquet":
        shape = parquet_shape(body)
        return _RoughSize(*shape, [shape], len(body), True) if shape else None
    if fmt in ("csv", "tsv", "txt", "xls", "xlsx", "html") and body[:4] != b"\xd0\xcf\x11\xe0":
        shape = text_shape(body)
        return _RoughSize(*shape, [shape], len(body), False) if shape else None
    return None


def check_before_reading(body: bytes, fmt: str, error: type[TableRefusedError]) -> None:
    """표를 읽기 전에 파일만 보고 범위를 넘는 표를 거절한다. 열 수는 표를 고른 뒤에 본다(돌려 읽을 수 있다)."""
    rough = _measure_roughly(body, fmt)
    if rough is None:
        return
    check_shape(rough.rows, rough.cols, 0, error, rough=True, sides=False, memory=False)  # 행·칸
    need = rough.add_up_memory()
    if need > MAX_MEMORY * _SLACK:
        several = "엑셀의 모든 시트를 합쳐 " if len(rough.every) > 1 else ""
        raise _with_size(
            error(
                f"{several}이 표를 읽고 진단하려면 메모리가 약 {need / GIB:.2f} GiB 들 것으로 계산되어, "
                f"받을 수 있는 범위({MAX_MEMORY / GIB:.0f} GiB 이하)를 넘습니다. "
                + ("분석할 시트만 남겨 " if several else "긴 글이 든 열을 빼거나 행을 줄여 ")
                + "다시 올려 주세요."
            ),
            rough.rows,
            rough.cols,
            need,
            True,
        )


_JOIN_COPY = 1.35  # 여러 표를 읽어 합칠 때(모든 표 + 합친 표 한 벌). 실측 3가지 모양(맥): 추정 ≥ 실측 최고 메모리


def bundle_memory(each: list[int]) -> int:
    """함께 올린 파일들을 모두 읽어 합치는 데 드는 예상 메모리(바이트). each: 파일마다 ``memory_before_reading``."""
    return int(_BASE + _JOIN_COPY * sum(each))


def memory_before_reading(body: bytes, fmt: str) -> int:
    """읽기 전 메모리 어림에서 기본 몫을 뺀 것(바이트). 어림할 수 없으면 파일 크기만으로 본다."""
    rough = _measure_roughly(body, fmt)
    return rough.add_up_memory() - _BASE if rough else int(_PER_FILE_BYTE * len(body))


def _ghost_columns(raw: Any) -> int:
    """이름도 값도 없는 열(줄 끝 쉼표 등) 수 — 표 읽기가 곧 뺀다."""
    count = 0
    for j, name in enumerate(raw.columns):
        if str(name).startswith("Unnamed: "):
            s = raw.iloc[:, j]
            count += bool((s.isna() | (s.astype(str).str.strip() == "")).all())
    return count


def check_after_reading(
    raw: Any,
    info: dict[str, Any],
    file_bytes: int,
    error: type[TableRefusedError],
    *,
    chosen: bool,
    excel: bool = False,
) -> bool:
    """읽은 표의 정확한 행·열로 다시 본다(어림을 빠져나간 표와 JSON 처럼 어림할 수 없는 형식).

    chosen — 사람이(또는 AI 가) 고른 표다. 아직 고르지 않았고 고를 표 가운데 범위 안의 것이 있으면
    열 수는 고른 뒤에 본다(행과 열이 뒤바뀐 표는 돌려 읽은 쪽이 범위 안이다). 그렇게 미뤘으면 True.
    """
    rows, cols = raw.shape
    cols -= _ghost_columns(raw) if cols > MAX_COLUMNS else 0
    fits = [t for t in info.get("tables") or [] if fits_sides(int(t["rows"]), int(t["cols"]))]
    later = not chosen and cols > MAX_COLUMNS and bool(fits)
    check_shape(rows, cols, file_bytes, error, excel=excel, sides=not later)
    return later


def check_columns(raw: Any, error: type[TableRefusedError]) -> None:
    """분석할 표가 정해진 뒤 열 수를 본다(읽을 때 미룬 경우)."""
    cols = raw.shape[1] - (_ghost_columns(raw) if raw.shape[1] > MAX_COLUMNS else 0)
    if cols > MAX_COLUMNS:
        raise error(
            f"고른 표의 열이 {cols:,}개라, 받을 수 있는 범위(2~{MAX_COLUMNS}개)를 넘습니다. "
            "열이 적은 다른 표를 고르거나, 분석에 쓰지 않을 열을 빼고 다시 올려 주세요."
        )
