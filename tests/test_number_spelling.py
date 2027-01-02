"""숫자와 날짜를 여러 방식으로 적은 열을 바르게 읽는다 — 읽을 수 없으면 글자로 두고 뭉개지 않는다."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from pipelines.tabular_ml.diagnosis.column_checks import parse_dates
from tools.number_spelling import plus_is_a_grade
from tools.table_reader import TableReadError, read_table

N = 60


def _read(write, head="v,x", kind="csv"):
    df, info = read_table((head + "\n" + "\n".join(write(i) for i in range(N))).encode(), kind)
    return df, info


@pytest.mark.parametrize(
    ("write", "first", "note"),
    [
        (lambda i: f'"${1 + i},{100 + i}.50",{i}', 1100.5, None),
        (lambda i: f"-${1 + i}.5,{i}", -1.5, None),
        (lambda i: f"{1 + i % 9}'{100 + i},{i}", 1100, None),
        (lambda i: f'"{1 + i % 9},{10 + i},{100 + i}",{i}', 110100, None),
        (lambda i: f"{100 + i}{'' if i % 2 else '-'},{i}", -100, "sign_last"),
        (lambda i: f"{1 + i % 9}.2{'M' if i % 2 else 'K'},{i}", 1200, "shortened"),
        (lambda i: f"{100 + i},{i}".translate(str.maketrans("0123456789", "０１２３４５６７８９")), 100, None),
    ],
    ids=["돈", "음수 돈", "스위스", "인도", "뒤 음수", "줄임", "전각"],
)
def test_numbers_written_in_other_ways(write, first, note):
    df, info = _read(write)
    assert df["v"].dtype.kind in "if" and df["v"].iloc[0] == first
    assert note is None or info["columns"]["v"][note]


def test_european_amounts_are_not_codes():
    df, info = _read(lambda i: f"{1 + i % 9}.{100 + i},25;{i}", head="v;x")
    assert df["v"].iloc[0] == 1100.25 and info["columns"]["v"]["euro_amount"]


def test_long_and_zero_led_codes_stay_text():
    df, _ = _read(lambda i: f"{1234567890123456789 + i if i else ''},{i:05d}", head="a,b")
    assert df["a"].dropna().nunique() == N - 1 and df["b"].iloc[3] == "00003"
    rows = [{"a": 1234567890123456789 + i, "b": i} for i in range(N)]
    df, _ = read_table(json.dumps(rows).encode(), "json")
    assert df["a"].nunique() == N and str(df["a"].iloc[0]) == "1234567890123456789"


def test_total_rows_are_found_but_product_names_are_not():
    rows = [f"{'가나다라마바'[i % 6]},{i + 1}" for i in range(N)]
    for label in ("합계:", "TOTAL:", "합계(서울)"):
        _, info = read_table("\n".join(["지점,매출", *rows, f"{label},{sum(range(1, N + 1))}"]).encode(), "csv")
        assert info["total_rows"] == [N], label
    _, info = _read(lambda i: f"{'Total Care' if i % 10 == 0 else 'Basic'},{i}")
    assert not info["total_rows"] and not info["maybe_totals"]
    _, info = read_table("\n".join(["지점,매출", *rows, "합계(서울),7"]).encode(), "csv")
    assert not info["total_rows"] and info["maybe_totals"] == ["합계(서울)"]


def test_header_one_name_short():
    df, info = _read(lambda i: f"{i + 1},{30 + i},{i % 2}", head="age,y")
    assert list(df.columns) == ["줄 이름", "age", "y"] and info["row_names"]
    df, info = _read(lambda i: f"row{i},{30 + i},{i % 2}", head="age,y")
    assert list(df.columns)[1:] == ["age", "y"] and info["row_names_maybe"]
    df, info = _read(lambda i: f"{30 + i % 7},{i % 2},{i % 5}", head="age,y")
    assert list(df.columns)[:2] == ["age", "y"] and info["last_name_missing"]


def test_quotes_escaped_with_a_backslash():
    df, _ = _read(lambda i: f'"he said \\"ok, {i}\\" then",{i}', head="memo,x")
    assert list(df.columns) == ["memo", "x"] and df["memo"].iloc[3] == 'he said "ok, 3" then'


def test_database_blank_is_not_the_letter_n():
    for memo in ('"he \\"a, 1\\" x"', "plain"):
        df, _ = _read(
            lambda i, memo=memo: f"{memo},{['Y', 'N', chr(92) + 'N'][i % 3]},{i if i % 4 else chr(92) + 'N'}", "m,yn,n"
        )
        assert df["yn"].value_counts().to_dict() == {"Y": N // 3, "N": N // 3}
        assert df["n"].dtype.kind in "if" and df["n"].isna().sum() == N // 4


def test_year_at_the_end_is_not_a_time_zone():
    for texts in (["13-04-2023", "25-12-2023"], ["04-13-2023", "12-25-2023"]):
        got = parse_dates(pd.Series(texts))[0]
        assert got.tolist() == [pd.Timestamp("2023-04-13"), pd.Timestamp("2023-12-25")]
    got = parse_dates(pd.Series(["2024-01-01T09:00Z", "2024-01-02T09:00+00"]))[0]
    assert got.notna().all()


def test_settings_file_is_not_a_table():
    with pytest.raises(TableReadError):
        read_table(b"[server]\nhost=localhost\nport=80\nname=a\n[db]\nuser=b\nsize=3\n", "txt")


def test_times_keep_the_local_clock():
    at = pd.date_range("2024-01-01 09:00", periods=N, freq="D", tz="Asia/Seoul")
    got = parse_dates(pd.Series([str(t) for t in at]))[0]
    assert got.iloc[0] == pd.Timestamp("2024-01-01 09:00")


@pytest.mark.parametrize("fmt", ["%d-%b-%y", "%b %d, %Y", "%y/%m/%d"])
def test_dates_with_month_names_and_short_years(fmt):
    days = pd.date_range("2023-11-20", periods=N)
    got = parse_dates(pd.Series([d.strftime(fmt) for d in days]))[0]
    assert (got == days).all()


def test_values_written_only_as_a_limit_stay_numbers():
    """'<0.1' 이나 '10+' 는 빈칸이 아니라 그만큼 작거나 크다는 값이다. 모두 그런 모양이면 나이대 같은 분류다."""
    df, info = _read(lambda i: f"{'<0.1' if i % 10 == 0 else '50+' if i % 10 == 1 else 0.5 + i},{i}")
    assert df["v"].dtype.kind == "f" and df["v"].isna().sum() == 0 and (df["v"].min(), df["v"][1]) == (0.1, 50)
    assert info["columns"]["v"]["limits"]["count"] == 12
    for write in (lambda i: f"{20 + i % 4 * 10}+,{i}", lambda i: f"{'ABC'[i % 3]}+,{i}"):
        assert not pd.api.types.is_numeric_dtype(_read(write)[0]["v"])


def test_a_plus_next_to_the_same_bare_number_is_a_grade():
    assert plus_is_a_grade(["1+", "1", "2"]) and not plus_is_a_grade([*map(str, range(10)), "10+"])


@pytest.mark.parametrize("one", ["£{}.50", "{},000 €", "₹{},500", "{} ₽", "US${}", "EUR {}", "R${}.25", "{} GBP"])
def test_money_of_any_country_is_a_number(one):
    body = "\n".join(["날짜,금액", *(f'0{i % 9 + 1}/01/2024,"{one.format(i + 10)}"' for i in range(60))])
    df, _ = read_table(body.encode(), "csv")
    assert pd.api.types.is_numeric_dtype(df["금액"]) and df["금액"].notna().all()


@pytest.mark.parametrize(
    ("write", "read_as"),
    [
        (lambda i: f"{140 + i}k,{i}" if i % 3 == 0 else f"{(140 + i) * 1000 + 37},{i}", 140_000),  # 142k 와 227400
        (lambda i: f"{12 + i % 7}만,{i}" if i % 3 == 0 else f"{(12 + i % 7) * 10000 + 500},{i}", 120_000),
        (
            lambda i: f"{5 + i % 4}K,{i}" if i % 3 == 0 else f"{40 + i},{i}",
            None,
        ),  # 크기가 맞지 않으면 다른 것을 적은 값이다
    ],
    ids=["k", "만", "크기가 안 맞음"],
)
def test_a_column_where_only_some_numbers_are_shortened(write, read_as):
    df, info = _read(write)
    if read_as is None:
        assert not info["columns"]["v"].get("shortened")
    else:
        assert df["v"].iloc[0] == read_as and df["v"].notna().all() and info["columns"]["v"]["shortened"]
