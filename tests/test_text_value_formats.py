"""글자로 적힌 열을 그대로 쓰면 무엇을 잃는지 — 읽는 꼴마다 한 번씩, 비슷하지만 아닌 것도 함께."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pipelines.tabular_ml.diagnosis.text_value_formats import explain_written_form
from tools.table_reader import read_table

N = 300


def _col(make):
    r = np.random.default_rng(2)
    return pd.Series([make(r, i) for i in range(N)])


DAYS = pd.date_range("2024-10-01", periods=N)
MONTHS = ["sau", "vas", "kov", "bal", "geg", "bir", "lie", "rgp", "rgs", "spa", "lap", "grd"]
OILS = ["팜유", "올리브유", "콩기름"]


def _mixed(r):
    return "+".join(r.permutation(OILS)[:2])


@pytest.mark.parametrize(
    ("make", "code"),
    [
        (lambda r, i: f"{DAYS[i]:%d/%m}", "no_year"),
        (lambda r, i: f"{DAYS[i].month}월 {DAYS[i].day}일", "no_year"),
        (lambda r, i: f"{DAYS[i]:%d-%b}", "no_year"),
        (lambda r, i: f"{r.integers(1, 20)}일 전", "ago"),
        (lambda r, i: f"색=빨강;무게={r.integers(1, 90)};폭={r.integers(1, 9)}", "packed"),
        (lambda r, i: r.choice(["1.8.0", "1.10.0", "1.10.2", "2.0.0"]), "version"),
        (lambda r, i: "<5" if r.random() < 0.2 else str(r.integers(5, 40)), "covered"),
        (lambda r, i: f"{DAYS[i].day}-{MONTHS[DAYS[i].month - 1]}-{DAYS[i].year}", "month_words"),
        (lambda r, i: _mixed(r), "same_mix"),
        (
            lambda r, i: f"{r.choice(['목', '무릎', '발목'])}-{r.choice(['손', '전기'])}-{r.choice([20, 30, 45])}",
            "pieces",
        ),
    ],
)
def test_text_that_loses_something_is_named(make, code):
    assert explain_written_form(_col(make))["code"] == code


@pytest.mark.parametrize(
    "make",
    [
        lambda r, i: f"{DAYS[i]:%Y-%m-%d}",
        lambda r, i: f"{DAYS[i]:%Y.%m.%d}",
        lambda r, i: f"{r.integers(1, 5)}/5",  # 다섯 가운데 몇
        lambda r, i: f"{r.integers(1, 40)}-{r.integers(1, 6)}",  # 좌석
        lambda r, i: r.choice(["서울", "부산", "대구"]),
        lambda r, i: "모름" if r.random() < 0.2 else str(r.integers(0, 40)),  # 가린 것이 아니라 모르는 것
        lambda r, i: "-".join(r.permutation(["서울", "강남", "부산"])[:2]),  # 떠난 곳과 닿은 곳. 차례에 뜻이 있다
        lambda r, i: f"A-{i:04d}",
        lambda r, i: f"문의: {r.integers(1, 90)}번 창구",
    ],
)
def test_ordinary_text_is_left_alone(make):
    assert explain_written_form(_col(make)) is None


def test_days_that_pass_the_new_year_are_said_to():
    assert "해가 바뀌어" in explain_written_form(_col(lambda r, i: f"{DAYS[i]:%d/%m}"))["text"]


def test_a_mark_after_a_number_is_counted_apart_from_text():
    rows = [f"{700 + i}{'*' if i % 9 == 0 else ''},{i % 3}" for i in range(200)]
    _, info = read_table("\n".join(["농도,반", *rows]).encode(), "csv")
    assert info["columns"]["농도"]["mixed_types"]["marked"] == 23
    assert info["columns"]["농도"]["mixed_types"]["marked_as"].endswith("*")


@pytest.mark.parametrize(
    ("seen", "told"), [(["1.8", "1.9", "1.10", "1.11"], True), (["1.8", "1.9", "2.0", "2.1"], False)]
)
def test_numbers_counted_after_the_dot_are_not_decimals(seen, told):
    _, info = read_table("\n".join(["판,v", *(f"{seen[i % 4]},{i}" for i in range(80))]).encode(), "csv")
    assert bool((info["columns"].get("판") or {}).get("version_like")) is told
