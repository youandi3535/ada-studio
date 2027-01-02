"""AI 에게 보이는 글 — 맞힐 열의 보기에 엉뚱한 것이 섞이지 않는지."""

from __future__ import annotations

from agents.data_diagnosis.table_prompts import list_outcome_options


def test_places_are_not_offered_to_the_ai_as_an_outcome():
    names = ["X", "Y", "month", "wind", "rain", "area"]
    report = {"columns": [{"name": n} for n in names], "target_options": names}
    assert list_outcome_options(report, "") == names[2:]
    assert list_outcome_options(report, "위치를 맞히고 싶어요") == names
    few = ["x", "y", "group"]  # 열이 몇 개뿐이면 y 는 맞힐 값이다
    assert list_outcome_options({"columns": [{"name": n} for n in few], "target_options": few}, "") == ["y", "group"]
