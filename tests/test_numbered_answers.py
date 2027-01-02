"""번호로 늘어놓고 묻고 이름으로 받는 질문 — 답 예시는 목록만큼만 보이고, 잘린 답은 모두 적었을 때만 읽는다."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ada.core.stage_records import StageChainError
from ada.core.substep_records import FolderStore, SubstepRecords
from ada.security.pii_masking import hide_personal_headers
from agents.data_diagnosis.ai_report import trusted_report
from agents.data_diagnosis.column_meanings import match_answers_by_column
from agents.data_diagnosis.data_diagnosis_agent import DataDiagnosisAgent
from agents.data_diagnosis.file_checks import _keep_names_in_table
from agents.data_diagnosis.numbered_answers import (
    asks_by_number,
    count_items,
    fit_example,
    is_cut,
    read_cut_answer,
)
from agents.data_diagnosis.plain_question_text import fix_particles, say_easily
from agents.data_diagnosis.substep_runner import SubstepRunner, build_screen_view
from agents.data_diagnosis.substep_tasks import (
    TASKS,
    _group_notes_by_column,
    _list_calculated_columns,
    build_next_stage_input,
    make_next_stage_table,
)
from agents.data_diagnosis.substep_work import (
    WrongAnswerError,
    _convert_names_to_numbers,
    _replace_numbers_with_names,
    by_its_name,
    merge_records,
    needs_attention,
    remove_time_phrase,
)
from agents.data_diagnosis.value_and_blank_checks import clean_code_meaning
from agents.tool_use_loop import UnreadableAnswerError
from pipelines.tabular_ml.diagnosis import diagnosis_steps, substep_charts
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import apply_plan
from pipelines.tabular_ml.diagnosis.column_measurements import find_blank_links, find_common_values, profile_columns
from pipelines.tabular_ml.diagnosis.data_description import build_stage_record
from pipelines.tabular_ml.diagnosis.substep_charts import make_column_card
from pipelines.tabular_ml.diagnosis.substep_list import INDEX, STEPS, find_substep_of_question
from tests.diagnosis_fakes import (
    BUYERS,
    LISTED,
    MARKS,
    FakeAI,
    Reader,
    book,
    bought,
    bundled,
    clinic,
    excel,
    go,
    make_runner,
    many,
    on_one_sheet,
    read_record,
    table,
    yes,
)

ONE = '열마다 매깁니다.\n1) 원유산도_pH | 값: 6.45~6.87\n답: {"1": 5, "2": 3, …}'
RUNAWAY = "{" + ", ".join(f'"{n}": 3' for n in range(1, 23)) + ', "23'


def test_example_shows_only_listed_numbers():
    assert fit_example(ONE, 1).endswith('답: {"1": 5}')
    assert fit_example(ONE, 2).endswith('답: {"1": 5, "2": 3}')
    assert fit_example(ONE, 3) == ONE
    assert fit_example(ONE, 0) == ONE
    nested = '{"줄1": {"a": "…, …"}, "줄2": {…}}'
    assert fit_example(nested, 1) == '{"줄1": {"a": "…, …"}}'
    assert fit_example('답: {"열1": "label | step", …}', 1) == '답: {"열1": "label | step"}'


def test_lone_brackets_in_values_do_not_hide_the_example():
    asked = ONE.replace("6.45~6.87", '[0, 10), {"a": 1, 5"')
    assert fit_example(asked, 1) == asked.replace(', "2": 3, …', "")


def test_other_keys_of_example_stay():
    assert fit_example('{"event": "일", "1": "구실", "2": "구실", ..., "why": "까닭"}', 1) == (
        '{"event": "일", "1": "구실", "why": "까닭"}'
    )
    assert fit_example('{"later": ["열 이름", …]}', 1) == '{"later": ["열 이름", …]}'


def test_count_is_of_last_list():
    assert count_items("1) 가\n2) 나\n\n줄1) 다\n줄2) 라\n줄3) 마") == 3
    assert count_items("목록이 없는 질문") == 0
    assert count_items("열1) 등급 — 적힌 기호: A, B\n열2) 조") == 2
    assert count_items("[질문 1] 무엇인가요?\n보기: 1) 가 / 2) 나\n[질문 2] 언제인가요?\n  1) 가\n  2) 나") == 2


def test_example_with_one_name_has_no_next_name():
    asked = _replace_numbers_with_names(ONE, ["원유산도_pH"])
    assert '{"원유산도_pH": 5}' in asked
    assert "다음 이름" not in asked


def test_cut_answer_is_read_only_when_every_number_is_there():
    assert read_cut_answer(RUNAWAY, 1)["1"] == 3
    assert read_cut_answer('{"1": {"is": "전"}, "2": {"is": "뒤"}, "3": {"is', 2) == {
        "1": {"is": "전"},
        "2": {"is": "뒤"},
    }
    assert read_cut_answer('{"1": {"is": "전"}, "2": {"is', 2) is None
    assert read_cut_answer('{"1": 3, "2": 1', 2) is None  # 1 인지 15 인지 알 수 없다
    assert read_cut_answer('{"1": 3, "2": 1.', 2) is None
    assert is_cut(RUNAWAY) and is_cut('{"1": {"is": "전"}')
    assert not is_cut('{"1": "괄호 { 와 \\" 따옴표"}') and not is_cut("답 없음")


def test_numbers_past_the_list_stay_as_a_sign_of_shifted_answers():
    """센서1 … 60 을 한 번호로 물었는데 하나씩 풀어 답하면, 2번 답은 압력이 아니라 둘째 센서다."""
    said = read_cut_answer(
        '{"1": ["센서 1번", null, "온도"], "2": ["센서 2번", null, "온도"], "3": ["센서 3번"], "4": [', 2
    )
    assert set(said) == {"1", "2", "3"}
    asked = [["센서1", "센서2", "센서3"], ["압력"]]
    parts = {k: {"col": v[0], "meaning": v[-1]} for k, v in said.items()}
    assert (
        "2" not in match_answers_by_column(parts, asked) or match_answers_by_column(parts, asked)["2"]["col"] == "압력"
    )


def test_only_numbered_questions_are_read_by_number():
    assert asks_by_number("", ONE)
    assert not asks_by_number("", '1) 가\n2) 나\n답: {"pick": 1}')


class CutShort(DataDiagnosisAgent):
    """정해 둔 답을 차례로 준다."""

    def __init__(self, answers: list[str]) -> None:
        super().__init__()
        self.answers, self.heard = answers, []

    async def _ask_once(self, system, prompt, *, max_tokens, earlier=()):
        self.heard.append((prompt, max_tokens))
        return self.answers.pop(0)


async def test_runaway_answer_keeps_listed_ones():
    ai = CutShort([RUNAWAY, RUNAWAY])
    assert (await ai._ask_model("규칙", ONE, 72))["1"] == 3
    assert '"2"' not in ai.heard[0][0] and "1개만" in ai.heard[1][0]


def test_numbers_past_the_list_are_not_this_list():
    """두 열을 물었는데 표의 열을 처음부터 적었다. 1번은 물은 첫째 열이 아니라 표의 첫째 열이다."""
    assert by_its_name({"1": "label", "2": "step", "3": "number"}, ["등급", "조"]) == {}
    assert by_its_name({"1": "label", "등급": "step", "3": "number"}, ["등급", "조"]) == {"등급": "step"}
    assert by_its_name({"열1": "label", "열2": "step"}, ["등급", "조"]) == {"등급": "label", "조": "step"}
    assert by_its_name({"2024": "label"}, ["2024"]) == {"2024": "label"}


def test_one_column_keeps_its_answer_without_a_name():
    asked = [["압력"]]
    assert (
        match_answers_by_column({"1": {"col": "", "meaning": "누르는 힘"}, "2": {"col": ""}}, asked)["1"]["meaning"]
        == "누르는 힘"
    )
    assert "1" not in match_answers_by_column(
        {"1": {"col": "고객번호", "meaning": "번호"}, "2": {"col": "나이"}}, asked
    )


async def test_retry_after_unreadable_answer_is_worded_differently():
    ai = CutShort(['{"1"', '{"1": 4}'])
    assert await ai._ask_model("규칙", ONE, 72) == {"1": 4}
    (first, short), (again, long) = ai.heard
    assert again != first and "1개만" in again and long == 2 * short


async def test_piece_of_a_cut_answer_is_not_an_answer():
    """성별의 값 뜻(1=남, 2=여)만 읽혀 첫째·둘째 열의 답이 되면 안 된다."""
    cut = '{"1": ["성별", {"1": "남", "2": "여"}], "2": ["혼인'
    ai = CutShort([cut, '{"1": "a", "2": "b"}'])
    asked = '1) 성별\n2) 혼인\n답: {"1": "…", …}'
    assert await ai._ask_model("규칙", asked, 72) == {"1": "a", "2": "b"}


async def test_still_unreadable_answer_is_an_error():
    with pytest.raises(UnreadableAnswerError):
        await CutShort(['{"1"', '{"1"'])._ask_model("규칙", ONE, 72)


# ---------------------------------------------------------------------------
# AI 의 답을 이름으로 받는다
# ---------------------------------------------------------------------------
def test_answers_are_matched_by_name_not_by_position():
    names = ["closed", "fee"]
    assert _convert_names_to_numbers({"fee": "later", "closed": "known"}, names) == {"1": "known", "2": "later"}
    assert _convert_names_to_numbers({"2) fee (요금)": "later"}, names) == {"2": "later"}
    # 표 전체의 차례로 답한 것은 어느 열인지 알 수 없어 버린다
    assert _convert_names_to_numbers({"1": "known", "2": "known", "3": "later"}, names) == {}
    assert _convert_names_to_numbers({"1": "known", "2": "later"}, names) == {"1": "known", "2": "later"}
    assert _convert_names_to_numbers({"is": "void", "value": "Y"}, ["del_yn"]) == {"1": {"is": "void", "value": "Y"}}
    assert _convert_names_to_numbers({"1": "later"}, ["0", "1"]) == {"2": "later"}  # 이름이 숫자인 값은 이름으로 읽는다
    assert _convert_names_to_numbers({}, names) == {}
    assert _convert_names_to_numbers({"closed": "known", "fe": "later"}, names) == {
        "1": "known"
    }  # 비슷하다고 붙이지 않는다
    assert _convert_names_to_numbers({"closed": "known", " 'Fee' ": "later"}, names) == {"1": "known", "2": "later"}
    two = ["만족도 (직원)", "만족도"]
    assert _convert_names_to_numbers({"만족도 (직원)": 1, "만족도": 2}, two) == {"1": 1, "2": 2}
    assert _convert_names_to_numbers({"만족도 (고객 점수)": 2}, two) == {"2": 2}
    assert _convert_names_to_numbers(
        {"만족도 (직원) (직원의 만족)": 1, "매출": 2}, ["만족도", "매출"], [*two, "매출"]
    ) == {"2": 2}
    assert _convert_names_to_numbers({"1": "a", "2": "b", "3": "c"}, ["0", "1", "2"]) == {"1": "a", "2": "b", "3": "c"}
    assert _convert_names_to_numbers({"만족도 (직원)": 1}, ["만족도"], two) == {}  # 목록에 없는 다른 열을 말했다
    assert _convert_names_to_numbers({"가": 1, "나": 2, "표의 다른 열": 3}, ["가", "나", "다"]) == {"1": 1, "2": 2}
    assert _convert_names_to_numbers({"1) 만족도": 1, "2) 매출": 2}, ["1) 만족도", "2) 매출"]) == {"1": 1, "2": 2}
    assert _convert_names_to_numbers({"만족도": 1}, ["1) 만족도", "2) 매출"]) == {"1": 1}
    assert _convert_names_to_numbers({"closed": "known", "x": "later", "y": "later"}, names) == {"1": "known"}


def test_repeating_the_value_is_not_a_meaning():
    said = {"J": "J", "N": "아니요", "b": "'B'", "x": None}
    assert [clean_code_meaning(said, v) for v in ("J", "N", "b", "x", "없음")] == ["", "아니요", "", "", ""]


def test_example_answer_shows_the_names():
    task = _replace_numbers_with_names('답: {"1": "known", "2": "later: 까닭", …}', ["2", "fee"])
    assert '{"2": "known", "fee": "later: 까닭"}' in task
    assert '{"fee": 5}' in _replace_numbers_with_names(
        '{"1": 5, "2": 3}', ["fee"]
    )  # 없는 열을 예시에 보이면 끝없이 이어 적는다


@pytest.mark.parametrize(
    ("first", "back", "each", "last", "when"),
    [
        (True, True, "뒤", "after", "after"),
        (True, True, "뒤", "before", "after"),  # 넷 가운데 셋이 '뒤'라고 했다
        (True, True, "전", "after", "after"),
        (False, True, "뒤", "after", "after"),
        (True, True, "전", "before", "unknown"),
        (True, False, "전", "after", "unknown"),
        (False, False, "뒤", "after", "unknown"),
        (True, True, "", "before", "unknown"),  # 답을 하나 받지 못했다
        (True, False, "전", "before", None),
        (False, False, "뒤", "before", "unknown"),  # 한 열씩 따져 뒤라고 한 열은 말없이 버리지 않는다
        (False, False, "전", "after", None),
    ],
)
async def test_votes_decide_when_a_column_was_written(tmp_path, first, back, each, last, when):
    """같은 것을 네 번 물어 센다. 한 번의 답으로 정하면 돌릴 때마다 다른 열이 나온다."""

    class Ai(FakeAI):
        picks = 0

        async def __call__(self, rules, question, max_tokens):
            got = await super().__call__(rules, question, max_tokens)
            lines = LISTED.findall(question.split("[자료 끝]")[-1])
            if self.calls[-1] == "late":
                self.picks += 1
                return {"later": ["closed_fee"] if (first if self.picks == 1 else back) else []}
            if self.calls[-1] == "late_each":
                return {str(i): each if "closed_fee" in x else "전" for i, x in enumerate(lines, 1)}
            if self.calls[-1] == "late_check":
                return {"1": {"when": "마감할 때", "is": last}}
            return got

    w = make_runner(table(), tmp_path, Ai())
    await go(w)
    state = w.open_final_work().state
    by_ai = "AI" in state["look_into"].get("closed_fee", "")
    assert by_ai is (when is not None)
    if when:
        assert state["look_when"]["closed_fee"] == when
        assert ("마감할 때" in state["look_into"]["closed_fee"]) == (when == "after" == last)


async def test_told_value_meanings_are_shown_when_asking_when_it_was_written(tmp_path):
    asked = []

    class Ai(Reader):
        async def __call__(self, rules, question, max_tokens):
            if MARKS["late"] in question:
                asked.append(question.split("[자료 끝]")[-1])
            return await super().__call__(rules, question, max_tokens)

    w = make_runner(clinic(), tmp_path, Ai("치료결과"))
    told = {"1": "이사", "2": "완치", "3": "비용", "4": "기타"}
    await go(w, {"codes:stop_cd": {"how": "text", "value": told}})
    assert len(asked) == 2 and all("1 = 이사" in x and "4 = 기타" in x for x in asked)


async def test_only_columns_that_could_be_marks_are_asked_about(tmp_path):
    n = 600
    more = {
        "deleted": np.where(np.arange(n) % 40 == 0, "Y", "N"),
        "team": np.where(np.arange(n) % 3 == 0, "가", np.where(np.arange(n) % 3 == 1, "나", "다")),
    }
    asked = []

    class Ai(FakeAI):
        async def __call__(self, rules, question, max_tokens):
            if MARKS["marks"] in question:
                asked.extend(LISTED.findall(question.split("[자료 끝]")[-1]))
                return {"deleted": {"what": "삭제 여부", "is": "void", "value": "Y"}}
            return await super().__call__(rules, question, max_tokens)

    w = make_runner(table(**more), tmp_path, Ai())
    await go(w)
    assert any("deleted" in x for x in asked) and not any("team" in x for x in asked)  # 고르게 나뉜 열은 묻지 않는다
    assert "void:deleted" in w.open_final_work().state["relations"]


@pytest.mark.parametrize("value, told", [("추정", True), ("없는 값", False), (None, False)])
async def test_rows_whose_number_was_filled_in_are_told(tmp_path, value, told):
    class Ai(FakeAI):
        async def __call__(self, rules, question, max_tokens):
            if "직접 재지 않은 줄을 뜻하는 값" in question:
                assert "method" in question and "추정" in question
                return {"found": {"column": "method", "value": value}}
            return await super().__call__(rules, question, max_tokens)

    w = make_runner(table(method=np.where(np.arange(600) % 10 == 0, "추정", "측정")), tmp_path, Ai(), look_deep=True)
    await go(w)
    noted = (w.open_final_work().state.get("relations") or {}).get("filled:method")
    assert bool(noted) == told and (not told or "'추정' 인 60줄" in noted["text"])
