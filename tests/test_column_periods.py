"""열 이름에 적힌 때 — 맞힐 값보다 앞선 열인지, 같은 때인지, 가릴 수 없는지를 이름만으로 가린다."""

from __future__ import annotations

import pytest

from pipelines.tabular_ml.diagnosis.column_periods import compare_periods, compare_with_target_period, read_period


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("카드매출_202412", "absolute"),
        ("2023년매출", "absolute"),
        ("익년영업이익", "next_year"),
        ("내년 매출", "next_year"),
        ("next_year_sales", "next_year"),
        ("익월해지", "next_month"),
        ("전년매출", "last"),
        ("prev_month_visits", "last"),
    ],
)
def test_the_time_written_in_a_name_is_read(name, kind):
    assert read_period(name).kind == kind


@pytest.mark.parametrize(
    "name",
    ["fatal1517", "x2019", "last_name", "following", "yearID", "익년_2024매출", "자동차년식", "국내년도", "주차월정액"],
)
def test_names_without_one_clear_time_are_not_guessed(name):
    """번호 같은 숫자, 'last_name' 같은 낱말, 상대 때와 절대 때가 섞인 이름, 다른 한글 낱말 속에 든 말(자동차년식의
    '차년')은 때로 읽지 않는다."""
    assert read_period(name) is None


def test_a_month_of_the_only_year_comes_before_next_years_value():
    names = ["카드매출_202410", "카드매출_202412", "익년영업이익", "익년매출", "전년영업이익", "업종"]
    when = compare_periods("익년영업이익", names)
    assert when["카드매출_202412"] == "before" and when["전년영업이익"] == "before"
    assert when["익년매출"] == "same" and "업종" not in when and "익년영업이익" not in when


def test_the_latest_of_several_years_cannot_be_placed_before_next_year():
    """해가 둘 이상이면 '익년'이 어느 해의 다음 해인지 모른다 — 가장 최근 해는 가릴 수 없다."""
    names = ["매출_202312", "매출_202412", "익년영업이익"]
    assert compare_with_target_period("매출_202312", "익년영업이익", names) == "before"
    assert compare_with_target_period("매출_202412", "익년영업이익", names) == "unsure"


def test_two_written_dates_are_compared_by_their_span():
    names = ["매출_2023", "매출_2024Q1", "매출_202403", "매출_2024"]
    assert compare_with_target_period("매출_2023", "매출_2024", names) == "before"
    assert compare_with_target_period("매출_2024Q1", "매출_202403", names) == "same"
    assert compare_with_target_period("매출_2024", "매출_2023", names) == "after"
    assert compare_with_target_period("업종", "매출_2024", names) is None
