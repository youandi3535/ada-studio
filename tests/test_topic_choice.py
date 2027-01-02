"""1단계 끝의 주제 — 제목은 표지에 들어갈 만큼만, 깨진 글은 쓰지 않는지."""

from __future__ import annotations

from agents.data_diagnosis.topic_choice import MAX_TITLE, clean_title


def test_titles_fit_the_cover():
    assert clean_title("분석 주제: 고객 예측.") == "고객 예측" and clean_title(None) == clean_title("!!!!!!") == ""
    long = clean_title("아주 " * 30)
    assert len(long) <= MAX_TITLE and not long.endswith(" ")
