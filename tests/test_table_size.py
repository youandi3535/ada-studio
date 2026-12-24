"""tools.table_size — 이 컴퓨터가 감당할 수 없는 표는 읽기 전에 이유와 함께 거절한다(경계값은 받는다)."""

from __future__ import annotations

import io
import json
import re
import zipfile

import numpy as np
import pandas as pd
import pytest

from tools import table_size
from tools.table_finder import TURNED
from tools.table_reader import TableReadError, read_table
from tools.table_size import MAX_CELLS, MAX_COLUMNS, MAX_ROWS, TableTooBigError, check_shape


def _ok(rows: int, cols: int, file_bytes: int = 1000) -> None:
    check_shape(rows, cols, file_bytes, TableTooBigError)


def _refused(rows: int, cols: int, file_bytes: int = 1000) -> str:
    with pytest.raises(TableTooBigError) as e:
        check_shape(rows, cols, file_bytes, TableTooBigError)
    return str(e.value)


def test_boundaries_are_inside_the_range():
    _ok(MAX_ROWS, 8)  # 행 500,000 — 받는다
    _ok(40_000, MAX_COLUMNS, 24_000_000)  # 열 100, 칸 4,000,000 — 받는다
    assert "열이 101개" in _refused(10, MAX_COLUMNS + 1)
    assert "500,000" in _refused(MAX_ROWS + 1, 2)
    assert "4,000,000칸" in _refused(400_001, 10)


def test_long_text_is_refused_by_memory_even_when_cells_are_few():
    # 30만 행 × 10열(칸 300만)이라도 파일이 100MB 면 글자를 여러 벌 복사해 1 GiB 를 넘는다
    msg = _refused(300_000, 10, 100 * 1024 * 1024)
    assert "GiB" in msg and "긴 글" in msg
    _ok(300_000, 10, 20_000_000)


def test_rough_counts_get_a_small_allowance():
    check_shape(MAX_ROWS + 5000, 2, 1000, TableTooBigError, rough=True)  # 제목·빈 줄 몫(2%)은 봐준다
    with pytest.raises(TableTooBigError, match="약 "):
        check_shape(MAX_ROWS * 2, 2, 1000, TableTooBigError, rough=True)


def test_text_shape_counts_rows_without_reading_the_table():
    rows = ["id,note,v"] + [f'{i},"첫 줄\n둘째 줄",{i}' for i in range(1000)]  # 칸 안의 줄바꿈은 행이 아니다
    shape = table_size.text_shape("\n".join(rows).encode())
    assert shape is not None
    assert 990 <= shape[0] <= 1010 and shape[1] == 3


def test_too_many_columns_is_refused_with_the_reason():
    header = ",".join(f"c{i}" for i in range(120))
    body = "\n".join([header] + [",".join(["1"] * 120)] * 60).encode()
    with pytest.raises(TableReadError, match="열이 120개.*2~100개"):
        read_table(body, "csv")


def test_too_many_rows_is_refused_before_reading_and_at_upload():
    body = ("a,b\n" + "1,2\n" * 520_000).encode()
    with pytest.raises(TableReadError, match="행이 약 520,000개"):
        read_table(body, "csv")
    with pytest.raises(TableTooBigError, match="최대 500,000개"):  # 올리는 자리에서도 같은 이유로 돌려보낸다
        table_size.check_before_reading(body, ".csv", TableTooBigError)


def test_swapped_table_is_not_refused_for_its_columns():
    # 300열 × 9행은 행과 열이 뒤바뀐 표다 — 돌려 읽으면 300행 × 9열이라 받는 범위다
    g = np.random.default_rng(0)
    right = pd.DataFrame(g.normal(50, 10, (300, 8)).round(2), columns=[f"검사{i}" for i in range(8)])
    right["판정"] = g.choice(["양성", "음성"], 300)
    swapped = right.T.set_axis([f"S{i}" for i in range(300)], axis=1).reset_index(names="항목")
    _, info = read_table(swapped.to_csv(index=False).encode(), "csv")
    assert info["table_question"]["default"] == TURNED
    df, _ = read_table(swapped.to_csv(index=False).encode(), "csv", sheet=TURNED)
    assert len(df) == 300 and df.shape[1] <= MAX_COLUMNS


def test_small_but_very_wide_table_is_refused_with_the_reason():
    header = ",".join(f"g{i}" for i in range(402))
    body = "\n".join([header] + [",".join(["0.5"] * 402)] * 150).encode()
    with pytest.raises(TableReadError, match="열이 402개"):
        read_table(body, "csv")


def test_formats_without_a_rough_count_are_checked_after_reading():
    body = json.dumps([{f"c{i}": 1 for i in range(101)} for _ in range(60)]).encode()
    with pytest.raises(TableReadError, match="열이 101개"):
        read_table(body, "json")


def _xlsx(df: pd.DataFrame, drop_dimension: bool = False) -> bytes:
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    if not drop_dimension:
        return buf.getvalue()
    src, out = zipfile.ZipFile(io.BytesIO(buf.getvalue())), io.BytesIO()
    with zipfile.ZipFile(out, "w") as dst:
        for item in src.infolist():
            data = src.read(item)
            if item.filename.startswith("xl/worksheets/"):
                data = re.sub(rb"<dimension[^>]*/>", b"", data)
            dst.writestr(item, data)
    return out.getvalue()


@pytest.mark.parametrize("drop_dimension", [False, True])
def test_excel_size_is_read_from_the_sheet_without_opening_it(drop_dimension):
    df = pd.DataFrame({f"c{i}": range(70) for i in range(5)})
    assert table_size.excel_shapes(_xlsx(df, drop_dimension)) == [(71, 5)]  # 제목 줄 포함


def test_wide_excel_is_refused_with_the_reason():
    df = pd.DataFrame({f"c{i}": range(60) for i in range(110)})
    with pytest.raises(TableReadError, match="열이 110개"):
        read_table(_xlsx(df), "xlsx")


def _two_tables() -> bytes:
    top = ["지역,금액,건수"] + [f"서울{i},{i},{i % 7}" for i in range(60)]
    below = ["이름,나이,점수"] + [f"홍{i},{20 + i % 30},{i % 100}" for i in range(60)]
    return "\n".join(top + below).encode()


def test_big_mixed_tables_are_refused_rather_than_read_as_one(monkeypatch):
    monkeypatch.setattr(table_size, "can_split", lambda *a: False)  # 나누면 메모리 범위를 넘는 크기라고 치면
    with pytest.raises(TableReadError, match="섞여"):
        read_table(_two_tables(), "csv")


def test_big_file_with_a_few_short_lines_is_read_as_one_table(monkeypatch):
    monkeypatch.setattr(table_size, "can_split", lambda *a: False)
    rows = ["a,b,c"] + [f"{i},{i * 2},{i % 3}" for i in range(80)] + ["81,162"]
    df, info = read_table("\n".join(rows).encode(), "csv")
    assert len(df) == 81 and info["ragged_rows"] == 1


def test_zip_stops_opening_tables_once_memory_would_run_out(monkeypatch):
    buf = io.BytesIO()
    small = "a,b\n" + "\n".join(f"{i},{i}" for i in range(60))
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("one.csv", small)
        zf.writestr("two.csv", small + "\n61,61")
    monkeypatch.setattr(table_size, "memory_before_reading", lambda *a: table_size.MAX_MEMORY // 2 + 1)
    _, info = read_table(buf.getvalue(), "zip")
    assert len(info["skipped_members"]) == 1


def test_ranges_are_stated_with_exact_units():
    assert (MAX_COLUMNS, MAX_ROWS, MAX_CELLS, table_size.MAX_MEMORY) == (100, 500_000, 4_000_000, 1 << 30)


def test_line_breaks_inside_cells_after_the_first_part_are_not_rows():
    # 앞쪽 1MB 에는 칸 안 줄바꿈이 없고 그 뒤 행마다 하나씩 있다 — 행은 150,000개다
    plain = "".join(f"{i},abc,1\n" for i in range(100_000))
    broken = "".join(f'{i},"첫 줄\n둘째 줄",1\n' for i in range(50_000))
    rows, cols = table_size.text_shape(("id,note,v\n" + plain + broken).encode())
    assert rows == 150_000 and cols == 3


def test_blank_lines_are_not_rows():
    body = ("a,b\n" + "1,2\n\n" * 1000).encode()
    assert table_size.text_shape(body) == (1000, 2)


def test_rows_only_painted_in_excel_are_not_counted():
    from openpyxl import Workbook
    from openpyxl.styles import PatternFill

    wb = Workbook()
    ws = wb.active
    for r in range(1, 62):
        for c in range(1, 6):
            ws.cell(r, c, r * c)
    ws.cell(600_000, 1).fill = PatternFill("solid", fgColor="FFFF00")  # 값 없이 색만 칠한 칸
    buf = io.BytesIO()
    wb.save(buf)
    assert table_size.excel_shapes(buf.getvalue()) == [(61, 5)]
    table_size.check_before_reading(buf.getvalue(), ".xlsx", TableTooBigError)  # 거절하지 않는다


def test_empty_column_from_trailing_commas_is_not_counted():
    header = ",".join(f"c{i}" for i in range(100)) + ","
    body = "\n".join([header] + [",".join(["1"] * 100) + ","] * 60).encode()
    df, _ = read_table(body, "csv")
    assert df.shape[1] == 100


def test_text_inside_excel_counts_toward_memory():
    short = table_size.estimate_memory(100_000, 10, 1000, excel=True)
    long = table_size.estimate_memory(100_000, 10, 300_000_000, excel=True)
    assert long - short > 500_000_000


def test_too_wide_sheet_must_be_chosen_against_and_is_refused_when_chosen():
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as w:
        pd.DataFrame({f"c{i}": range(60) for i in range(120)}).to_excel(w, sheet_name="wide", index=False)
        pd.DataFrame({f"c{i}": range(60) for i in range(5)}).to_excel(w, sheet_name="small", index=False)
    _, info = read_table(buf.getvalue(), "xlsx")
    assert info["table_question"]["must"] and info["columns_unchecked"]  # 범위 안의 표를 고르게 한다
    with pytest.raises(TableReadError, match="열이 120개"):
        read_table(buf.getvalue(), "xlsx", sheet="wide")
    df, _ = read_table(buf.getvalue(), "xlsx", sheet="small")
    table_size.check_columns(df, TableReadError)
    with pytest.raises(TableReadError, match="고른 표의 열이 120개"):
        table_size.check_columns(pd.DataFrame(columns=[f"c{i}" for i in range(120)]), TableReadError)


def test_inch_marks_are_not_taken_as_quoted_cells():
    # 24" 같은 표시는 칸을 묶는 따옴표가 아니다 — 행을 줄여 세면 넘는 표가 빠져나간다
    body = ("모델,크기,값\n" + 'TV,24",1\n' * 1000).encode()
    assert table_size.text_shape(body) == (1000, 3)
