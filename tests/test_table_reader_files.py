"""엑셀·parquet 읽기 — openpyxl·pyarrow 가 있는 환경(컨테이너·CI)에서만 돈다."""

from __future__ import annotations

import io

import pandas as pd
import pytest

from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table
from tools.table_reader import read_table


def _good(n: int = 300) -> pd.DataFrame:
    score = [i * 7 % 101 for i in range(n)]
    return pd.DataFrame({"나이": range(n), "점수": score, "합격": [i % 2 for i in range(n)]})


def test_excel_with_title_and_several_sheets():
    pytest.importorskip("openpyxl")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        pd.DataFrame({"메모": ["설명"]}).to_excel(w, sheet_name="표지", index=False)
        _good().to_excel(w, sheet_name="2026", index=False, startrow=2)
        _good(280).to_excel(w, sheet_name="2025", index=False)
    df, info = read_table(buf.getvalue(), "xlsx")
    assert info["sheet"] == "2026" and df.shape == (300, 3)
    assert list(df.columns) == ["나이", "점수", "합격"]
    r = diagnose_table(df, info, target="합격")
    assert r["verdict"]["level"] == "hold" and any(q["id"] == "sheet" for q in r["questions"])  # 비슷한 크기 둘
    other, info2 = read_table(buf.getvalue(), "xlsx", sheet="2025")
    assert info2["sheet"] == "2025" and len(other) == 280
    assert diagnose_table(other, info2, target="합격", answers={"sheet": "2025"})["verdict"]["level"] != "hold"


def test_excel_dates_stay_dates():
    pytest.importorskip("openpyxl")
    df = _good().assign(날짜=pd.date_range("2026-01-01", periods=300))
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    got, _ = read_table(buf.getvalue(), "xlsx")
    assert got["점수"].tolist() == df["점수"].tolist()
    assert pd.to_datetime(got["날짜"]).tolist() == df["날짜"].tolist()


def test_parquet_keeps_types():
    pytest.importorskip("pyarrow")
    df = _good()
    buf = io.BytesIO()
    df.to_parquet(buf)
    got, _ = read_table(buf.getvalue(), "parquet")
    pd.testing.assert_frame_equal(got.reset_index(drop=True), df, check_dtype=False)


def test_web_table_saved_as_xls_is_still_read():
    pytest.importorskip("lxml")
    rows = "".join(f"<tr><td>지점{i}</td><td>00{i}</td><td>1,{i}00</td></tr>" for i in range(9))
    head = "<tr><th>지점</th><th>번호</th><th>금액</th></tr>"
    body = f"<html><body><table>{head}{rows}</table></body></html>".encode("cp949")
    df, _ = read_table(body, "xls")
    assert list(df.columns) == ["지점", "번호", "금액"] and len(df) == 9
    assert df["번호"][1] == "001" and df["금액"][1] == 1100


def test_vertically_merged_cells_are_filled():
    import io

    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append(["지역", "월", "매출"])
    for i in range(24):
        sheet.append([["서울", "부산"][i // 12] if i % 12 == 0 else None, i % 12 + 1, i * 10])
    sheet.merge_cells("A2:A13")
    sheet.merge_cells("A14:A25")
    out = io.BytesIO()
    book.save(out)
    df, info = read_table(out.getvalue(), "xlsx")
    assert info["merged_cells"] == 2 and df["지역"].value_counts().to_dict() == {"서울": 12, "부산": 12}


def test_a_merged_number_says_where_it_is():
    import io

    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append(["방", "층", "청소시간"])
    for i in range(24):
        sheet.append([f"R{i}", i % 5, i * 3 if i % 2 == 0 else None])
    sheet.merge_cells("C2:C3")
    out = io.BytesIO()
    book.save(out)
    _, info = read_table(out.getvalue(), "xlsx")
    assert info["merged_numbers"] == 1 and info["merged_at"] == "'청소시간' 의 C2~C3"


def test_named_parquet_index_is_kept_as_a_column():
    import io

    pytest.importorskip("pyarrow")
    out = io.BytesIO()
    pd.DataFrame({"v": range(5), "w": range(5)}, index=pd.Index(list("abcde"), name="customer")).to_parquet(out)
    df, _ = read_table(out.getvalue(), "parquet")
    assert list(df["customer"]) == list("abcde")
