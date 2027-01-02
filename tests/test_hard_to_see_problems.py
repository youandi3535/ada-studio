"""드물게 일어나는 일, 결과 뒤에 적은 값, 모른다고 한 값처럼 한눈에 보이지 않는 문제를 찾는지 본다."""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ada.security.pii_masking import Masker, find_pii_columns, pii_kind, without_people
from agents.data_diagnosis import meaning_checks, value_and_blank_checks
from agents.data_diagnosis.column_meanings import (
    ONLY_BRIEFLY,
    _read_item,
    explain_misfit,
    make_unknown_meaning,
    match_answers_by_column,
)
from agents.data_diagnosis.data_diagnosis_agent import flatten_numbered_answers
from agents.data_diagnosis.meaning_checks import _keep_doubtful_columns
from agents.data_diagnosis.substep_tasks import build_next_stage_input
from agents.data_diagnosis.topic_choice import suggest_topics
from agents.data_diagnosis.value_and_blank_checks import _explain_blank
from pipelines.tabular_ml.diagnosis import column_checks, date_value_checks, value_shape_checks
from pipelines.tabular_ml.diagnosis.calculation_cache import cache_by_content
from pipelines.tabular_ml.diagnosis.column_checks import describe_columns
from pipelines.tabular_ml.diagnosis.column_measurements import (
    find_blank_links,
    find_blanks_from_join,
    find_crowded_places,
    find_point_scales,
    is_count,
    is_step_scale,
)
from pipelines.tabular_ml.diagnosis.leak_checks import find_cut_rule
from pipelines.tabular_ml.diagnosis.plain_names import find_one_letter_apart, is_shortened_from
from pipelines.tabular_ml.diagnosis.row_checks import find_nameless_rows, find_worked_out
from pipelines.tabular_ml.diagnosis.similar_labels import find_similar_labels
from pipelines.tabular_ml.diagnosis.target_value_pile import find_pile_splitters, find_value_pile
from pipelines.tabular_ml.diagnosis.value_checks import Counted, count_values, find_unit_mix, find_zero_as_missing
from tests.diagnosis_fakes import MARKS, FakeAI, N, NamedAI, asked, go, make_runner, repairs, said
from tools.person_notes import PersonNotes
from tools.table_reader import read_table


# --- 드물게 일어나는 일 ---------------------------------------------------------------
class CountAI(NamedAI):
    """뜻을 '…건수'로 답하면서 종류는 나누는 이름이라고 잘못 적는 AI."""

    async def __call__(self, rules, question, max_tokens):
        out = await super().__call__(rules, question, max_tokens)
        for k in out.values() if MARKS["columns"] in question.split("[자료 끝]")[-1] else []:
            k["type"] = "category" if k["meaning"] == "청구 건수" else ""
        return out


async def test_a_rare_count_of_three_kinds_is_asked_as_a_pile_and_told(tmp_path):
    r = np.random.default_rng(1)
    df = repairs(**{"청구 건수": np.r_[np.ones(18, int), np.full(4, 2), np.zeros(N - 22, int)][r.permutation(N)]})
    w, seen = make_runner(df, tmp_path, CountAI(target="청구 건수")), {}
    await w.run_until_blocked()
    while w.asks:
        now = {a["id"]: a for a in w.asks}
        seen |= now
        await w.accept_and_run(
            w.now.spec["id"],
            {i: {"how": "no", "value": "whether"} if i.startswith("pile:") else
             {"how": "yes" if a["suggest"] is not None else "unknown"} for i, a in now.items()},
        )  # fmt: skip
    assert "pile:청구 건수" in seen and "codes:청구 건수" not in seen
    assert any("3.7%" in reason for reason in build_next_stage_input(w.open_final_work())["verdict"]["reasons"])


def test_a_count_is_not_a_grade():
    v = pd.Series([0, 0, 1, 2, 0])
    assert is_count(v, "사고로 청구한 건수") and is_count(v, "자녀 수")
    assert is_count(v, "자녀수") and not is_count(v, "이수 점수")
    assert not any(
        is_count(v, x)
        for x in ("누수", "이수", "접수", "회수", "방수", "필수", "특수", "재접수", "유지보수", "미회수", "최종검수")
    )
    assert not is_count(v, "시험 점수") and not is_count(v, "질병 단계") and not is_count(v + 5, "청구 건수")


# --- 점수의 방향 ----------------------------------------------------------------------
def test_only_scores_without_a_direction_are_picked():
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [1, 2, 3, 4], "c": [0.5, 1, 2, 3], "d": [1, 2, 3, 4]})
    known = {
        "a": {"type": "rate", "meaning": "유럽 통합에 대한 태도"},
        "b": {"type": "rate", "meaning": "만족도(클수록 만족)"},
        "c": {"type": "rate", "meaning": "비율"},
        "d": {"type": "count", "meaning": "자녀 수"},
    }
    assert find_point_scales(df, known, ()) == ["a"]
    off = pd.DataFrame({"할인율": [0, 5, 10, 15]})
    told = {"할인율": {"type": "rate", "meaning": "업무 효율 점수"}}
    assert find_point_scales(off.assign(할인율=[1, 2, 3, 4]), told, ()) == ["할인율"]
    assert find_point_scales(off, {"할인율": {"type": "rate", "meaning": "할인율"}}, ()) == []
    # 재어 붙인 크기는 점수가 아니다
    sieve = pd.DataFrame({"SANG": [13, 14, 15, 16, 17, 18]})
    assert find_point_scales(sieve, {"SANG": {"type": "rate", "meaning": "콩알 크기(체 번호)"}}, ()) == []
    assert find_point_scales(sieve, {"SANG": {"type": "rate", "meaning": "향 점수"}}, ()) == ["SANG"]


async def test_the_direction_of_scores_is_asked_once_and_handed_over(tmp_path):
    class ScoreAI(NamedAI):
        async def __call__(self, rules, question, max_tokens):
            task = question.split("[자료 끝]")[-1]
            if "숫자가 클수록 무엇이 어떠한지" in task:
                return {"1": "클수록 유럽 통합에 반대함", "2": "클수록 만족함"}
            out = await super().__call__(rules, question, max_tokens)
            for k in out.values() if MARKS["columns"] in task else []:
                k["type"] = "rate" if "태도" in k["meaning"] or "만족" in k["meaning"] else ""
            return out

    r = np.random.default_rng(0)
    df = repairs(**{"통합 태도": r.integers(1, 12, N), "업무 만족": r.integers(1, 6, N)})
    w = make_runner(df, tmp_path, ScoreAI(target="고장여부"))
    await w.run_until_blocked()
    seen = []
    while w.asks:
        said_ = {a["id"]: {"how": "yes" if a["suggest"] is not None else "unknown"} for a in w.asks}
        seen += said_
        if at := next((i for i in said_ if i.startswith("directions:")), ""):
            fixed = {"통합 태도": "클수록 유럽 통합에 찬성함", "업무 만족": "클수록 만족함"}
            said_[at] = {"how": "text", "value": fixed}
        await w.accept_and_run(w.now.spec["id"], said_)
    assert sum(i.startswith("directions:") for i in seen) == 1
    told = build_next_stage_input(w.open_final_work())["plan"]["directions"]
    assert told["통합 태도"] == {"means": "클수록 유럽 통합에 찬성함", "by": "person"}
    w.correct_by_person("통합 태도", "기온")  # 뜻을 고치면 앞서 답한 방향은 그 열의 것이 아니다
    await w.run_until_blocked()
    while w.asks:
        await w.accept_and_run(
            w.now.spec["id"], {a["id"]: {"how": "yes" if a["suggest"] is not None else "unknown"} for a in w.asks}
        )
    assert "통합 태도" not in build_next_stage_input(w.open_final_work())["plan"]["directions"]


# --- 빈칸의 까닭 ----------------------------------------------------------------------
def test_the_reason_for_blanks_follows_the_rows_that_are_blank():
    paired, alone = {"when": [["판정", "적합"]]}, {"when": []}
    backwards = {"kind": "none", "why": "적합인 경우에만 재검사가 필요해서"}
    assert _explain_blank(backwards, paired, ["판정"], {}) == "'판정' 이(가) 적합 인 줄에는 적을 것이 없어서"
    assert "빠뜨" not in _explain_blank({"kind": "skipped"}, paired, [], {})
    assert "까닭은 모름" in _explain_blank({"kind": "unsure", "why": "몰라요"}, paired, [], {})
    assert "적합" not in _explain_blank(backwards, paired, [], {"판정": "성별"})
    assert _explain_blank({"kind": "skipped", "why": "재청소_분"}, alone, ["재청소_분"], {}) == "재지 않았거나 빠뜨려서"
    assert _explain_blank("아직 끝나지 않아서", alone, ["a"], {}) == "아직 끝나지 않아서"
    assert _explain_blank({}, alone, ["a"], {}) == ""
    told = {"kind": "none", "why": "적합인 줄에만 재검사가 필요해서"}
    assert _explain_blank(told, alone, ["판정", "적합"], {}) == "적을 것이 없어서"


def test_one_stray_blank_does_not_hide_which_rows_are_blank():
    df = pd.DataFrame({"판정": ["적합"] * 400 + ["부적합"] * 100, "재검사": [None] * 401 + ["함"] * 99})
    link = find_blank_links(df, list(df.columns))["재검사"]
    assert link["when"] == [] and link["near"] == [["판정", "적합", 400, 400]]
    assert "'판정' 이(가) 적합 인 400줄 가운데 400줄이 비어 있음" in _explain_blank({"kind": "none"}, link, [], {})


def test_a_mostly_blank_column_is_not_explained_by_a_common_value():
    r = np.random.default_rng(0)
    df = pd.DataFrame({"국가": ["한국"] * N, "지역": np.where(r.random(N) < 0.98, "가", "나"), "꼭": ["예"] * N})
    df["비고"] = pd.Series(np.where(r.random(N) < 0.97, None, "특이"), dtype=object)
    link = find_blank_links(df, list(df.columns))["비고"]
    assert link["when"] == [] and link["near"] == []


def test_blanks_that_belong_to_several_kinds_name_all_of_them():
    r = np.random.default_rng(0)
    kinds = r.choice(["ST", "V", "MW", "SB", "BT"], N)
    bare = np.isin(kinds, ["ST", "V", "MW"])
    df = pd.DataFrame({"재료": kinds, "덮개": np.where(bare, np.nan, r.normal(40, 5, N)), "층": r.integers(1, 5, N)})
    link = find_blank_links(df, list(df.columns))["덮개"]
    assert link["when"] == link["near"] == []
    name, some, whole, hit = link["kinds"][0]
    assert (name, set(some), whole, hit) == ("재료", {"MW", "ST", "V"}, int(bare.sum()), int(bare.sum()))
    assert "까닭은 모름" in _explain_blank({}, link, [], {}) and "ST" in _explain_blank({}, link, [], {})
    assert "ST" not in _explain_blank({}, link, [], {"재료": "성별"})
    # 아무 데나 빈 열은 어떤 값들의 탓도 아니다
    df["덮개"] = np.where(r.random(N) < 0.6, np.nan, 1.0)
    assert find_blank_links(df, list(df.columns))["덮개"]["kinds"] == []


def test_blanks_made_by_joining_are_told_apart():
    left = [1.0] * 90 + [np.nan] * 10
    df = pd.DataFrame({"가": range(100), "성별": left, "산지": [np.nan] * 5 + left[5:]})
    joined = [{"part": "말정보.csv", "key": "말", "match": 0.9, "columns": ["성별", "산지"]}]
    got = find_blanks_from_join(df, joined)
    assert got == {c: {"part": "말정보.csv", "here": 10} for c in ("성별", "산지")}
    assert find_blanks_from_join(df, [{**joined[0], "match": 1.0}]) == {}


# --- 첫 주제 ---------------------------------------------------------------------------
def test_the_first_topic_drops_what_it_says_it_is_based_on():
    from agents.data_diagnosis.topic_choice import _BASED_ON

    for title, left in (
        ("경주 결과에 따른 입상 여부 예측", "입상 여부 예측"),
        ("인구통계학적 특성을 기반으로 한 재방문 예측", "재방문 예측"),
        ("앱을 이용한 고객의 이탈 예측", "앱을 이용한 고객의 이탈 예측"),  # 무엇을 맞히는지에 드는 말은 두어야 한다
        ("날씨에 따라 달라지는 판매량 예측", "날씨에 따라 달라지는 판매량 예측"),
        ("고장 여부 미리 알아내기", "고장 여부 미리 알아내기"),
        ("기반암 깊이 예측", "기반암 깊이 예측"),
    ):
        assert _BASED_ON.sub("", title) == left


async def test_topics_stay_different_after_their_heads_are_dropped(tmp_path):
    heads = ("지역에 따른", "나이를 기반으로 한", "날씨에 따른")
    said = {"topics": [{"title": f"{x} 고장 여부 예측", "target": "고장여부", "why": "", "uses": []} for x in heads]}

    class Same(NamedAI):
        async def __call__(self, rules, question, max_tokens):
            return said if '"topics"' in question else await super().__call__(rules, question, max_tokens)

    w = make_runner(repairs(), tmp_path, Same(target="고장여부"))
    await w.run_until_blocked()
    while w.now.spec["id"] != "topic" or not w.asks:
        await w.accept_and_run(
            w.now.spec["id"],
            {a["id"]: {"how": "yes" if a["suggest"] is not None else "unknown"} for a in w.asks},
        )
    titles = [o["label"] for a in w.asks for o in a["options"]]
    assert titles[0].startswith("고장 여부 예측") and len(titles) == len(set(titles))


# --- 결과 뒤의 날짜 ----------------------------------------------------------------------
async def test_a_date_that_always_comes_later_keeps_its_reason(tmp_path):
    r = np.random.default_rng(0)
    broken = r.random(N) < 0.3
    came = pd.Timestamp("2025-01-01") + pd.to_timedelta(r.integers(0, 300, N), "D")
    fixed = (came + pd.to_timedelta(r.integers(1, 20, N), "D")).strftime("%Y-%m-%d")
    df = repairs(고장여부=np.where(broken, "예", "아니오"), 접수일=came.strftime("%Y-%m-%d"))
    df["수리일"] = np.where(broken, fixed, None)
    late = {"수리일": {"when": "점검 전", "is": "before"}}
    w = make_runner(df, tmp_path, NamedAI(target="고장여부", late_check=late))
    await go(w)
    state = w.open_final_work().state
    assert "늦습니다" in " ".join(t for step, _, t in said(w) if step == "late")
    assert state["look_when"].get("수리일") != "before"


# --- 뜻을 모르는 값 ---------------------------------------------------------------------
async def test_values_nobody_could_read_are_not_recommended_as_unfinished(tmp_path):
    r = np.random.default_rng(0)
    df = repairs(판정코드=r.choice(["1", "2", "3"], N))
    ai = {"final": {str(i): {"is": "not_yet"} for i in (1, 2, 3)}, "codes": {}}
    w = make_runner(df, tmp_path, NamedAI(target="판정코드", **ai))
    seen = {}
    await w.run_until_blocked()
    while w.asks:
        now = {a["id"]: a for a in w.asks}
        seen |= now
        await w.accept_and_run(
            w.now.spec["id"],
            {i: {"how": "yes" if a["suggest"] is not None else "unknown"} for i, a in now.items()},
        )
    ask = seen["final:판정코드"]
    assert ask["suggest"] is None and "아직 결과가 아닙니다" not in ask["guess"]
    assert w.finished, w.stopped


# --- 결과 뒤에 적은 값과 관계가 강한 값 ----------------------------------------------------
@pytest.mark.parametrize(
    ("said_", "when", "shown_"),
    [
        ({"when": "점검 전에 잰 값", "is": "before"}, "before", "진동 (결과와 관계가 아주 강한 값, 결과보다 먼저"),
        # 두 번은 고르지 않고 한 번만 나중이라고 했다. 어느 쪽인지 모른다
        (
            {"when": "고친 뒤에 잰 값", "is": "after"},
            "unknown",
            "진동 (결과와 관계가 아주 강한 값, 결과보다 먼저 적었는지 모르는 값)",
        ),
        (None, "unknown", "진동 (결과와 관계가 아주 강한 값, 결과보다 먼저 적었는지 모르는 값)"),
    ],
)
async def test_a_strong_relation_says_when_the_value_was_written(tmp_path, said_, when, shown_):
    """계산은 관계가 강하다는 것만 안다. 먼저 적혔다는 근거 없이 '나중에 적은 것이 아니다'라고 넘기지 않는다."""
    r = np.random.default_rng(0)
    broken = np.array(["예", "아니오"])[(r.random(N) > 0.2).astype(int)]
    df = repairs(고장여부=broken, 진동=np.where(broken == "예", 9.0, 2.0) + r.normal(0, 0.4, N).round(2))
    df["수리비"] = np.where(broken == "예", r.integers(30, 900, N) * 1000, 0)
    w = make_runner(
        df,
        tmp_path,
        NamedAI(target="고장여부", late={"later": ["수리비"]}, late_check={"진동": said_} if said_ else {}),
    )
    await w.run_until_blocked()
    while w.asks:
        await w.accept_and_run(
            w.now.spec["id"],
            {a["id"]: {"how": "yes" if a["suggest"] is not None else "unknown"} for a in w.asks},
        )
    state = w.open_final_work().state
    assert {"수리비", "진동"} <= set(state["look_into"])
    assert state["look_when"]["수리비"] == "after" and state["look_when"]["진동"] == when
    names = [t for _, _, t in said(w)]
    assert any(t.startswith("수리비 (결과를 보고 적은 값)") for t in names)
    assert any(t.startswith(shown_) for t in names)
    assert not any(t.startswith("찾은 것: 수리비") for t in names)  # 같은 열을 두 번 적지 않는다


@pytest.mark.parametrize(
    ("said_", "found"), [("청구액 (원)", "청구액 (원)"), ("청구액 (확정)", "청구액 (확정)"), ("청구액", "청구액")]
)
async def test_a_late_column_with_brackets_in_its_name_is_found(tmp_path, said_, found):
    r = np.random.default_rng(0)
    bills = {c: r.integers(1, 900, N) for c in ("청구액", "청구액 (원)", "청구액 (확정)")}
    w = make_runner(repairs(**bills), tmp_path, NamedAI(target="고장여부", late={"later": [said_]}))
    await go(w)
    look = w.open_final_work().state["look_into"]
    assert [c for c in bills if c in look] == [found]


# --- 끝만 적은 값 ----------------------------------------------------------------------
async def test_a_limit_read_as_a_number_keeps_its_text(tmp_path):
    r = np.random.default_rng(0)
    iron = pd.Series(r.uniform(0.06, 3, N).round(2).astype(str)).where(np.arange(N) % 5 > 0, "<0.05")
    _, w = await asked(repairs(철분=iron), tmp_path)
    limits = build_next_stage_input(w.open_final_work())["plan"]["limits"]["철분"]
    assert limits["texts"] == {"<0.05": "0.05"} and limits["count"] == N // 5 and limits["also_plain"] is False
    done = next(e["body"]["result"] for e in w.records.done if e["step"] == "verdict")
    assert "<0.05" in str(done) and "원래 글자" in str(done)


# --- 주제 --------------------------------------------------------------------------
async def test_topics_start_with_the_purpose_and_skip_columns_that_tell_the_answer():
    async def ask(rules, question, tokens):
        assert "알고 싶은 것: 어떤 방을 다시 청소하는지" in question and "점검 메모" in question
        one = {"target": "재청소", "why": "", "uses": []}
        return {"topics": [
            {**one, "title": "재청소에 영향을 주는 요인 분석"},
            {**one, "title": "점검 내용으로 재청소 미리 알아내기", "uses": ["점검 메모"]},
            {**one, "title": "점검 메모와 재청소의 관계"},
        ]}  # fmt: skip

    columns = [{"name": c, "role": "number", "n_unique": 2, "missing": 0} for c in ("재청소", "점검 메모", "층")]
    report = {"plan": {"target": "재청소", "meanings": {}}, "columns": columns, "target_options": ["재청소"],
              "n_rows": 9, "rows": 9, "pii": {}, "findings": [], "questions": [], "inputs": ["층"]}  # fmt: skip
    import agents.data_diagnosis.topic_choice as tc

    was, tc.describe_table = tc.describe_table, lambda *a: ""
    short, tc.write_column_list = tc.write_column_list, lambda options, report: ", ".join(options)
    try:
        got = await suggest_topics(
            ask, report, Masker([]), PersonNotes(), fixed=True, goal="어떤 방을 다시 청소하는지", telling=["점검 메모"]
        )
    finally:
        tc.describe_table, tc.write_column_list = was, short
    titles = [t["title"] for t in got]
    assert "미리 알아내기" in titles[0] and len(titles) == 3 and not any("점검" in t for t in titles)


# --- 묻는 말 ------------------------------------------------------------------------
def test_a_slipped_decimal_is_not_called_centimeters():
    r = np.random.default_rng(0)
    v = pd.Series(np.r_[r.normal(7, 0.4, 500), r.normal(70, 4, 40)].round(1))
    c = count_values(v)
    assert find_unit_mix(c, "pH")["how"] == "10배"
    assert "센티미터" in find_unit_mix(c, "길이")["how"]


# --- 고를 수 있는 것만 보기로 ------------------------------------------------------------
async def test_what_cannot_be_analyzed_is_not_offered(tmp_path):
    r = np.random.default_rng(1)
    kinds = np.r_[np.ones(18, int), np.full(12, 2), np.zeros(N - 30, int)][r.permutation(N)]
    seen, w = await asked(repairs(**{"청구 건수": kinds}), tmp_path, "청구 건수")
    pile = seen["pile:청구 건수"]
    assert [o["value"] for o in pile["options"]] == ["whether", "all"] and "모자랍니다" in pile["why"]
    assert w.finished and "target_kind" not in seen


def test_companies_that_send_and_receive_are_not_people():
    for name in ("수신자", "발신자", "배송자", "인수자"):
        assert pii_kind(name, ["Global Foods", "Acme Corp", "Pacific Trading"]) is None


async def test_a_wrong_guess_does_not_come_back(tmp_path):
    class ShortAI(NamedAI):
        async def __call__(self, rules, question, max_tokens):
            task = question.split("[자료 끝]")[-1]
            if MARKS["columns"] in task:
                return {
                    i: {
                        "meaning": {"plt_yn": "파렛트 여부", "chg_amt": "변경 금액"}.get(c, c),
                        "type": "",
                        "from": "guess",
                    }
                    for i, c in re.findall(r"^(\d+)\) (.+?) — ", task, re.M)
                }
            if MARKS["doubt"] in task:
                return {str(i): 4 for i in range(1, 30)}
            return await super().__call__(rules, question, max_tokens)

    r = np.random.default_rng(0)
    df = repairs(plt_yn=r.integers(0, 2, N), chg_amt=r.integers(100, 9000, N))
    w = make_runner(df, tmp_path, ShortAI(target="고장여부"))

    async def to_the_end():
        while w.asks:
            now = {}
            for a in w.asks:
                now[a["id"]] = {"how": "yes" if a["suggest"] is not None else "unknown"}
                if a["id"].startswith("short_names"):
                    now[a["id"]] = {
                        "how": "text",
                        "value": {**a["fill"], **{c: "" for c in a["fill"] if c == "plt_yn"}},
                    }
                elif a["id"] == "meaning:plt_yn":
                    now[a["id"]] = {"how": "unknown"}
            await w.accept_and_run(w.now.spec["id"], now)

    await w.run_until_blocked()
    await to_the_end()
    assert w.finished and w.open_final_work().get_known_meanings()["columns"]["plt_yn"]["meaning"] == ""
    w.correct_by_person("", "창고 입고 기록")
    await w.run_until_blocked()
    await to_the_end()
    assert w.finished and w.open_final_work().get_known_meanings()["columns"]["plt_yn"]["meaning"] == ""


@pytest.mark.parametrize("second", [3, 1])
async def test_the_purpose_suggests_what_to_ask_of_a_pile(tmp_path, second):
    class GoalAI(NamedAI):
        async def __call__(self, rules, question, max_tokens):
            task = question.split("[자료 끝]")[-1]
            if "어느 물음인지 고릅니다" in task:
                return {"pick": 1}
            if "어느 것을 맞혀야 하는지" in task:
                return {"pick": second}
            if MARKS["goal"] in task:
                return {"goal": "어떤 접수에 수리비가 드는지 알고 싶다", "target": "수리비", "asks": []}
            return await super().__call__(rules, question, max_tokens)

    df = repairs().drop(columns="고장여부")
    w = make_runner(df, tmp_path, GoalAI(target="수리비"), goal="어떤 접수에 수리비가 드는지 알고 싶어요")
    await w.run_until_blocked()
    pile = None
    while w.asks:
        pile = next((a for a in w.asks if a["id"] == "pile:수리비"), pile)
        await w.accept_and_run(
            w.now.spec["id"],
            {
                a["id"]: {"how": "no", "value": "whether"}
                if a["id"] == "pile:수리비"
                else {"how": "yes" if a["suggest"] is not None else "unknown"}
                for a in w.asks
            },
        )
    assert pile["suggest"] == ("whether" if second == 3 else None)  # 두 번 읽어 같을 때만 권한다
    goal = w.open_final_work().state["goal"]
    assert goal.startswith("어떤 접수에 수리비가 드는지") and "0" in goal  # 사람이 적은 목적은 지우지 않는다


# --- 모른다고 한 것이 판정까지 간다 ----------------------------------------------------
class GradeAI(NamedAI):
    async def __call__(self, rules, question, max_tokens):
        task = question.split("[자료 끝]")[-1]
        out = await super().__call__(rules, question, max_tokens)
        for k in out.values() if MARKS["columns"] in task else []:
            k["type"] = "category" if "등급" in k["meaning"] else ""
        return out


async def test_a_grade_is_asked_for_its_direction_and_not_value_by_value(tmp_path):
    r = np.random.default_rng(0)
    df = repairs(**{"힘 등급": r.integers(1, 8, N)})
    w, seen = make_runner(df, tmp_path, GradeAI(target="고장여부")), {}
    await w.run_until_blocked()
    while w.asks:
        seen |= {a["id"]: a for a in w.asks}
        await w.accept_and_run(
            w.now.spec["id"],
            {
                a["id"]: {"how": "yes" if a["suggest"] is not None and a["kind"] != "codes" else "unknown"}
                for a in w.asks
            },
        )
    at = [i for i in seen if i.startswith("directions:")]
    assert len(at) == 1 and seen[at[0]]["codes"] == ["힘 등급"] and "codes:힘 등급" not in seen
    verdict = build_next_stage_input(w.open_final_work())["verdict"]
    assert verdict["level"] == "caution" and any("힘 등급" in x for x in verdict["reasons"])


def test_only_a_meaning_that_ends_in_a_grade_is_a_grade():
    v = pd.Series([1, 2, 3, 4])
    for text in ("힘(출력 대 무게) 등급(1~4)", "업무 만족도", "품질 수준", "방탈출 난이도", "산사태 위험도"):
        assert is_step_scale(v, {"meaning": text})
    for text in (
        "불만족 사유 코드",
        "점수 산출 방식",
        "등급 산정 기관 번호",
        "학력 수준 코드",
        "건축연도",
        "토지 주용도",
    ):
        assert not is_step_scale(v, {"meaning": text})


def test_a_number_is_not_a_description_of_a_row():
    from agents.data_diagnosis.column_meanings import read_about

    assert read_about({"row": 465, "what": "수질 검사"}) == {**read_about({}), "what": "수질 검사"}


async def test_a_suspicion_the_person_overrules_stays_in_the_verdict(tmp_path):
    ages = np.repeat(np.arange(120), 2)
    df = pd.DataFrame({"age": ages, "sex": ["M", "F"] * 120, "prob": (np.exp(ages / 25 - 6) / 2).round(5)})
    w = make_runner(df, tmp_path, NamedAI(target="prob"))
    await w.run_until_blocked()
    while w.asks:
        await w.accept_and_run(
            w.now.spec["id"],
            {
                a["id"]: {"how": "no", "value": "record"}
                if a["id"].startswith("row_shape")
                else {"how": "yes" if a["suggest"] is not None else "unknown"}
                for a in w.asks
            },
        )
    assert w.finished, w.stopped
    assert any("의심이 남습니다" in x for x in build_next_stage_input(w.open_final_work())["verdict"]["reasons"])


async def test_broken_formulas_are_the_reason_not_a_guess(tmp_path):
    """엑셀 오류 글자로 빈 칸은 까닭을 셀 수 있다. AI 의 짐작을 까닭으로 적지 않는다."""
    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        {
            "비율": [*["#DIV/0!"] * 40, *rng.normal(5, 1, N - 40).round(2).astype(str)],
            "무게": rng.normal(60, 9, N).round(1),
            "결과": rng.choice(["Y", "N"], N),
        }
    ).sample(frac=1, random_state=1, ignore_index=True)
    w = make_runner(df, tmp_path, NamedAI(target="결과"))
    await go(w)
    checks = next(e["body"]["checks"] for e in w.records.done if e["step"] == "blank")
    said = [c for c in checks if c["name"].startswith("비율 의")]
    assert [(c["name"], c["state"], c["who"]) for c in said] == [("비율 의 엑셀 오류 40칸", "warn", "계산")]


# --- 외국어 줄임말 ----------------------------------------------------------------
def test_an_expansion_must_hold_the_letters_of_the_short_name():
    for name, full in (("TL_KL", "Traglastklasse"), ("PRUEF_DAT", "Prüfdatum"), ("BJ", "Baujahr")):
        assert is_shortened_from(name, full), name
    for name, full in (("LKR", "Lager"), ("DTV", "Durchmesser"), ("BW_NR", "Nummer")):
        assert not is_shortened_from(name, full), name


async def test_foreign_short_names_are_spelled_out_before_asking(tmp_path):
    r = np.random.default_rng(0)
    names = ["TL_KL", "BAUST", "FELD_ANZ", "BETDECK", "DTV", "SPERR"]
    df = repairs(**{c: r.integers(1, 90, N) for c in names})

    class German(NamedAI):
        async def __call__(self, rules, question, max_tokens):
            task = question.split("[자료 끝]")[-1]
            if MARKS["columns"] in task:
                return {
                    i: {"meaning": "교각 높이" if c in names else c, "type": "", "from": "guess"}
                    for i, c in re.findall(r"^(\d+)\) (.+?) — ", task, re.M)
                }
            if "어느 나라 말에서 줄였는지" in task:
                return {"lang": "독일어"}
            if "원래 말로 풉니다" in task:
                assert "독일어 에서 줄인" in task
                full = {"TL_KL": ("Traglastklasse", "버티는 무게 등급"), "DTV": ("Durchmesser", "지름")}
                order = re.findall(r"^(\d+)\) (\S+) \|", task, re.M)
                return {n: dict(zip(("full", "ko"), full.get(c, (None, None)), strict=True)) for n, c in order}
            return await super().__call__(rules, question, max_tokens)

    w = make_runner(df, tmp_path, German(target="고장여부"))
    await w.run_until_blocked()
    while w.now.spec["id"] != "meaning" or not any(a["id"].startswith("meaning:") for a in w.asks):
        assert w.asks
        await w.accept_and_run(w.now.spec["id"], {a["id"]: {"how": "unknown"} for a in w.asks})
    asks = {a["id"]: a for a in w.asks}
    assert "버티는 무게 등급" in str(asks["meaning:TL_KL"]["guess"])
    assert not asks["meaning:DTV"]["guess"]  # 글자가 맞지 않는 풀이는 짐작으로도 보이지 않는다


async def test_english_short_names_are_not_spelled_out_again():
    columns = {c: {**make_unknown_meaning(""), "ask": True} for c in ["TR_ID", "KV_HV", "CLG", "LD_PCT", "BDV", "LTC"]}
    known, asked = {"about": {"what": "변압기 검사"}, "columns": columns, "short": []}, []

    async def run_once(key, make, default):
        asked.append(key.split(":")[0])
        return {"lang": "영어 (English)"}

    facts = [{"name": c, "n_unique": 50, "top_values": [], "samples": []} for c in columns]
    s = SimpleNamespace(run_once=run_once, get_masker=lambda: Masker([]))
    was, meaning_checks.describe_value_range = meaning_checks.describe_value_range, lambda *a: ""
    try:
        assert await meaning_checks._spell_out(s, known, {"columns": facts}) is known
    finally:
        meaning_checks.describe_value_range = was
    assert asked == ["language"]


async def test_short_names_the_ai_is_sure_of_join_the_grouped_question(tmp_path):
    names = ["TL_KL", "BAUST", "FELD_ANZ", "BETDECK", "SPERR", "WART"]
    columns = {c: {**make_unknown_meaning(""), "ask": True} for c in names}
    columns["DTV"] = {**make_unknown_meaning(""), "meaning": "교량 총중량", "ask": False, "open": False}
    known = {"about": {"what": "다리 점검"}, "columns": columns, "short": []}

    async def run_once(key, make, default):
        return {"lang": "독일어", "7": {"full": "Durchschnittlicher Tagesverkehr", "ko": "하루 평균 교통량"}}

    facts = [{"name": c, "n_unique": 50, "top_values": [], "samples": []} for c in columns]
    missed = []
    s = SimpleNamespace(
        run_once=run_once,
        get_masker=lambda: Masker([]),
        was_missed=lambda key: False,
        not_seen=missed.append,
    )
    was, meaning_checks.describe_value_range = meaning_checks.describe_value_range, lambda *a: ""
    try:
        got = await meaning_checks._spell_out(s, known, {"columns": facts})
    finally:
        meaning_checks.describe_value_range = was
    now = got["columns"]["DTV"]  # 읽은 뜻을 덮어쓰지 않고, 다르게 읽은 뜻을 함께 보인다
    assert (now["meaning"], now["also"], got["short"]) == ("교량 총중량", "하루 평균 교통량", ["DTV"])
    assert len(missed) == 1 and all(c in missed[0] for c in names)  # 답하지 않은 열은 말없이 넘기지 않는다


async def test_a_column_the_ai_speaks_of_both_ways_is_left_unknown(tmp_path):
    r = np.random.default_rng(0)
    broken = r.random(N) < 0.3
    df = repairs(고장여부=np.where(broken, "예", "아니오"), 점검메모=np.where(broken, "소리 남", "이상 없음"))
    both = {"late": {"later": ["점검메모"]}, "late_check": {"점검메모": {"when": "점검할 때", "is": "before"}}}
    w = make_runner(df, tmp_path, NamedAI(target="고장여부", **both))
    await go(w)
    assert w.open_final_work().state["look_when"]["점검메모"] == "unknown"


def test_two_readings_are_the_same_only_when_every_word_agrees():
    for a, b in (("교량 폭", "다리의 교량 폭"), ("점검일", "점검일(날짜)"), ("건설 연도", "건설연도")):
        assert meaning_checks._is_same_meaning(a, b) and meaning_checks._is_same_meaning(b, a), (a, b)
    for a, b in (("교량 폭", "폭 하중"), ("교량 길이", "최대 하중"), ("상판 두께", "덮개 두께")):
        assert not meaning_checks._is_same_meaning(a, b), (a, b)


# --- 같은 번호의 줄끼리 결과가 늘 같은 표 ----------------------------------------------------
@pytest.mark.parametrize(("tied", "pick"), [(True, "same"), (False, "group")])
async def test_a_number_that_settles_the_result_is_not_called_a_group_name(tmp_path, tied, pick):
    r = np.random.default_rng(0)
    pot = r.integers(1, 90, N)
    era = np.array(["신석기", "청동기", "철기"])[r.integers(0, 3, 90)][pot] if tied else r.choice(["가", "나"], N)
    df = repairs(그릇번호=[f"P{x:03d}" for x in pot], 시대=era)
    ai = {"guess": {str(i): {"pick": 1, "why": ""} for i in range(1, 9)}}
    w = make_runner(df, tmp_path, NamedAI(target="시대", **ai))
    seen = {}
    await w.run_until_blocked()
    while w.asks:
        now = {a["id"]: a for a in w.asks}
        seen |= now
        await w.accept_and_run(
            w.now.spec["id"],
            {i: {"how": "yes" if a["suggest"] is not None else "unknown"} for i, a in now.items()},
        )
    assert seen["entity:그릇번호"]["suggest"] == pick
    assert ("늘 같습니다" in seen["entity:그릇번호"]["why"]) == tied
    if tied:
        assert build_next_stage_input(w.open_final_work())["plan"]["group_column"] == "그릇번호"


async def test_an_answer_against_the_calculation_is_kept_and_written_down(tmp_path):
    r = np.random.default_rng(0)
    pot = r.integers(1, 90, N)
    era = np.array(["신석기", "청동기", "철기"])[r.integers(0, 3, 90)][pot]
    df = repairs(그릇번호=[f"P{x:03d}" for x in pot], 시대=era)
    _, w = await asked(df, tmp_path, "시대", {"entity:그릇번호": {"how": "no", "value": "group"}})
    plan = build_next_stage_input(w.open_final_work())["plan"]
    assert plan["relations"]["same_result:그릇번호"]["columns"] == ["그릇번호", "시대"]
    assert w.open_final_work().state["answers"]["entity:그릇번호"] == "group"  # 사람의 답은 바꾸지 않는다


# --- 뜻과 값의 모양 · 빈칸의 까닭 · 단계 숫자 ------------------------------------------------
@pytest.mark.parametrize(
    ("meaning", "values", "wrong"),
    [
        ("차단시간", ["J", "N"], True),
        ("차단 여부", ["J", "N"], False),
        ("측정 시간", ["08:30", "09:10"], False),
        ("가격(원)", ["저가", "고가"], False),
        ("상판 종류 번호", range(900), True),
        ("상판 종류 번호", range(12), False),
        ("사용 시간", range(900), False),
        ("", ["J", "N"], False),
    ],
)
def test_a_meaning_that_the_values_cannot_have_is_caught(meaning, values, wrong):
    values = list(values)
    kind = "number" if isinstance(values[0], int) else "category"
    fact = {"kind": kind, "n_unique": len(values), "top": [(v, 1) for v in values[:5]]}
    assert bool(explain_misfit(meaning, fact)) is wrong


@pytest.mark.parametrize(
    ("name", "meaning", "wrong"),
    [
        ("DUGUM_CM2", "매듭 둘레", True),
        ("DUGUM_CM2", "매듭 밀도", False),
        ("DUGUM_CM2", "제곱센티미터당 매듭 길이", False),
        ("매장넓이(㎡)", "매장의 폭", True),
        ("bodyWeightKg", "몸무게", False),
        ("bodyWeightKg", "키 높이 (cm)", True),
        ("LOAD_KG_M2", "판의 높이", False),
        ("dist_km", "주행 거리", False),
        ("NEM_PCT", "수축률", False),
        ("NEM_PCT", "공기 온도", True),
        ("room_m", "방의 넓이", False),
    ],
)
def test_a_meaning_that_measures_something_else_than_the_unit_in_the_name_is_caught(name, meaning, wrong):
    fact = {"name": name, "kind": "number", "n_unique": 90, "top": [(1, 3)]}
    assert bool(explain_misfit(meaning, fact)) is wrong


@pytest.mark.parametrize(
    ("meaning", "every", "wrong"),
    [
        ("공사가 시작된 날짜", 7, True),
        ("그 주가 시작한 날", 7, False),
        ("납품된 날짜", 7, False),
        ("공사가 시작된 날짜", 3, False),
    ],
)
def test_a_start_date_that_comes_every_monday_is_a_week(meaning, every, wrong):
    """'주시작일' 을 '공사가 시작된 날짜' 로 읽었다. 월요일마다 되풀이되는 날은 한 번 시작된 날이 아니다."""
    days = pd.Series(pd.date_range("2025-01-06", periods=40, freq=f"{every}D").repeat(5))
    fact = describe_columns(pd.DataFrame({"주시작일": days}), {}, {})[1][0]
    why = explain_misfit(meaning, fact)
    assert bool(why) is wrong and ("적혀 있어 그 주를" in why) is wrong
    if wrong:  # 짐작 없이 묻지 않는다. 날짜가 말해 주는 뜻을 보이고 맞는지 묻는다
        known = {"columns": {"주시작일": {"meaning": meaning, "basis": "guess", "state": "guess"}}}
        one = meaning_checks._drop_misfit_guesses(known, {"columns": [fact]})["columns"]["주시작일"]
        assert "어느 주의 것인지" in one["meaning"] and "월요일" in one["meaning"]
        assert one["ask"] and one["doubt"] == why


async def test_a_doubted_date_is_asked_with_the_reason_and_what_the_dates_say(tmp_path):
    class Starts(NamedAI):
        async def __call__(self, rules, question, max_tokens):
            said = await super().__call__(rules, question, max_tokens)
            if MARKS["columns"] in question.split("[자료 끝]")[-1]:
                return {
                    i: {**x, "meaning": x["meaning"].replace("주시작일", "공사가 시작된 날짜")} for i, x in said.items()
                }
            return said

    df = repairs()
    df["주시작일"] = pd.Series(pd.date_range("2025-01-06", periods=40, freq="7D").astype(str)).sample(
        len(df), replace=True, random_state=0).to_numpy()  # fmt: skip
    w = make_runner(df, tmp_path, Starts())
    await go(w, until="target")
    [a] = [x for x in w.records.done if x["step"] == "meaning"][-1]["body"]["asked"][:1]
    assert "주시작일" in a["title"] and "어느 주의 것인지" in a["guess"]
    assert "'공사가 시작된 날짜'로 짐작했지만" in a["why"] and "날짜 40가지" in a["why"]


def test_a_meaning_that_does_not_fit_is_asked_without_a_guess():
    fact = {"name": "SPERR_KZ", "kind": "category", "n_unique": 2, "top": [("N", 5), ("J", 3)]}
    guess = {"meaning": "차단시간", "basis": "guess", "state": "guess", "ask": True}
    known = {"columns": {"SPERR_KZ": guess}, "short": ["SPERR_KZ"]}
    now = meaning_checks._drop_misfit_guesses(known, {"columns": [fact]})
    one = now["columns"]["SPERR_KZ"]
    assert (one["meaning"], one["ask"], now["short"]) == ("", True, []) and "N · J" in one["why"]
    told = {"columns": {"SPERR_KZ": {**guess, "basis": "person"}}}
    kept = meaning_checks._drop_misfit_guesses(told, {"columns": [fact]})
    assert kept["columns"]["SPERR_KZ"]["meaning"] == "차단시간"


def test_a_reason_that_says_which_rows_are_blank_is_not_used():
    link = {"when": [], "near": [], "kinds": []}
    assert (
        _explain_blank({"kind": "skipped", "why": "모든 유물에서 하지 않아서"}, link, [], {})
        == "재지 않았거나 빠뜨려서"
    )
    assert _explain_blank({"kind": "skipped", "why": "시료가 모자라서"}, link, [], {}) == "시료가 모자라서"


@pytest.mark.parametrize("said", ["step", "label"])
async def test_steps_are_asked_which_way_they_go(tmp_path, said):
    r = np.random.default_rng(0)

    class AI(NamedAI):
        async def __call__(self, rules, question, max_tokens):
            got = await super().__call__(rules, question, max_tokens)
            if self.calls[-1] == "columns":
                task = question.split("[자료 끝]")[-1]
                for i, c in re.findall(r"^(\d+)\) (.+?) — ", task, re.M):
                    if c.strip("'") == "호기":
                        got[i]["type"] = "category"
            return got

    w = make_runner(repairs(호기=r.integers(1, 6, N)), tmp_path, AI(target="고장여부", coded={"열1": said}))
    seen = {i for _, i in await go(w)}
    assert any(i.startswith("directions:") for i in seen) is (said == "step")
    assert "codes:호기" not in seen


def _known(**columns):
    return {
        "about": {"what": "순록 방목"},
        "columns": {c: {**make_unknown_meaning(""), **k} for c, k in columns.items()},
        "short": [],
    }


def test_a_number_column_says_only_what_was_counted():
    guess = {"meaning": "제품의 고유 식별 번호", "basis": "values", "state": "guess", "unused": True}
    known = _known(
        SARZA=guess,
        KUTIA=guess,
        떡번호=guess,
        customer_id={**guess, "meaning": "고객 번호"},
        TOLD={**guess, "basis": "person"},
    )
    facts = [{"name": c, "role": "id", "n_missing": 0, "n_unique": u} for c, u in
             (("SARZA", 100), ("KUTIA", 20), ("떡번호", 100), ("customer_id", 100), ("TOLD", 100))]  # fmt: skip
    got = meaning_checks._fill_number_columns(known, {"columns": facts, "pii": []}, 100)["columns"]
    assert got["SARZA"]["meaning"] == "줄마다 하나씩 다른 번호"
    assert got["KUTIA"]["meaning"] == "서로 다른 값 20개가 여러 줄에 되풀이되는 번호"
    assert got["떡번호"]["meaning"].startswith("떡번호 (")
    assert (got["customer_id"]["meaning"], got["TOLD"]["meaning"]) == ("고객 번호", "제품의 고유 식별 번호")


async def test_two_different_readings_are_chosen_by_the_person_not_agreed_to_at_once():
    two = {"basis": "guess", "state": "guess"}
    known = _known(
        HOYDE_M={**two, "meaning": "신장", "also": "높이"}, VEKT_KG={**two, "meaning": "무게", "also": "중량"}
    )
    known["short"] = ["HOYDE_M", "VEKT_KG"]
    asked, given = [], {}

    async def run_once(key, make, default):
        return {"줄1": "other", "줄2": "same"}

    s = SimpleNamespace(
        run_once=run_once, ask_person=lambda a: asked.append(a) or given.get(a["id"]), apply_answer=lambda q, a: None
    )
    got = meaning_checks._pick_reading(s, await meaning_checks._merge_same_readings(s, known))
    assert [a["id"] for a in asked] == ["meaning:HOYDE_M"] and asked[0].get("suggest") is None
    assert [o["value"] for o in asked[0]["options"]] == ["신장", "높이"]
    assert got["columns"]["HOYDE_M"]["meaning"] == "신장 또는 높이" and got["columns"]["HOYDE_M"]["open"]
    assert got["short"] == ["VEKT_KG"] and "also" not in got["columns"]["VEKT_KG"]


async def test_trade_words_are_explained_and_confirmed_while_daily_names_stay_as_written():
    echo = {"basis": "name", "state": "sure", "open": False}
    known = _known(
        여굴_cm={**echo, "meaning": "여굴"},
        팔린수={**echo, "meaning": "팔린 수"},
        퍼낸양_L={**echo, "meaning": "퍼낸 흙의 양"},
        발파번호={**echo, "meaning": "발파번호 (줄마다 하나씩 다른 번호)"},
        막장={**echo, "meaning": "막장"},
    )
    seen, missed = [], []

    async def run_once(key, make, default):
        seen.append(key.partition(":")[0])
        if key.startswith("word_kind"):
            return {"줄1": "trade", "줄2": "daily", "줄3": "daily", "줄4": "trade"}
        # 둘째 줄은 답하지 못했다. 그 줄만 다시 물어도 답이 없다
        return {"줄1": "계획보다 더 파인 두께"} if seen.count("plain_words") == 1 else {}

    facts = [{"name": c, "kind": "number", "role": "id" if c == "발파번호" else "feature", "n_unique": 50, "top": []}
             for c in known["columns"]]  # fmt: skip
    was, meaning_checks.describe_value_range = meaning_checks.describe_value_range, lambda *a: ""
    try:
        s = SimpleNamespace(
            run_once=run_once, get_masker=lambda: None, not_seen=missed.append, was_missed=lambda key: False
        )
        got = await meaning_checks._find_trade_words(s, known, {"columns": facts})
    finally:
        meaning_checks.describe_value_range = was
    assert seen == ["word_kind", "plain_words", "plain_words"] and "막장" in missed[0] and len(missed) == 1
    assert got["short"] == ["여굴_cm", "막장"]
    assert got["columns"]["여굴_cm"]["meaning"] == "계획보다 더 파인 두께" and got["columns"]["여굴_cm"]["open"]
    assert got["columns"]["막장"]["meaning"] == "막장" and got["columns"]["막장"]["state"] == "guess"
    assert got["columns"]["팔린수"] == known["columns"]["팔린수"]
    assert got["columns"]["퍼낸양_L"]["meaning"] == "퍼낸양"  # 이름에 없는 '흙'을 지어내지 않는다
    assert got["columns"]["발파번호"] == known["columns"]["발파번호"]
