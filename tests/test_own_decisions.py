"""AI 가 스스로 정하기 — 열이 아주 많아도 끝나고, 그래도 중요한 질문은 빠뜨리지 않는지."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ada.security.pii_masking import Masker
from agents.data_diagnosis.investigation_prompt import outcome_options
from agents.data_diagnosis.own_decisions import (
    FLIPPED,
    MAX_ASKED,
    NO_OUTCOME,
    SHORTLIST_TASK,
    TOGETHER,
    _when,
    decide,
    recheck_target,
    settle_target,
    target_doubts,
)
from agents.data_diagnosis.time_plan import ONE_LOOK, OUT_OF_TIME, Clock
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose
from pipelines.tabular_ml.diagnosis.diagnosis_report import NOTHING


def _ai(answer, asked):
    """질문마다 answer 라는 말이 든 보기를 고르는 가짜 AI."""

    async def ask(rules, text, limit):
        asked.append(text)
        out = {}
        for n, part in enumerate(text.split("[질문 ")[1:], 1):
            line = next(x for x in part.splitlines() if ") " in x[:6] and answer in x)
            out[f"질문 {n}"] = {"why": "x", "answer": line.strip().split(")")[0]}
        return out

    return ask


def _survey(items):
    """1~5점 문항 여럿과 만족도. 모두 9(무응답)가 8% 있고, 맞힐 열은 맨 끝이다."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.integers(1, 6, (900, items + 1)), columns=[*(f"문항{i}" for i in range(items)), "만족도"])
    for c in df:
        df.loc[rng.random(900) < 0.08, c] = 9
    return df


async def test_the_target_is_always_asked_and_like_marks_are_read_alike():
    report = diagnose(_survey(90), {}, target="만족도")
    questions = [q for q in report["questions"] if q["id"].startswith("code:")]
    assert len(questions) > MAX_ASKED and questions[-1]["id"].startswith("code:만족도")
    asked, told = [], []
    out = await decide(_ai("무응답", asked), report, questions, Masker({}), "", lambda done, n: told.append((done, n)))
    assert "'만족도'" in asked[0] and len(asked) == 2 * MAX_ASKED / TOGETHER and told[0] == (0, MAX_ASKED)
    assert set(out) == {q["id"] for q in questions}
    # 맞힐 열의 값을 바꾸는 답은 AI 혼자 정하지 않는다 — 사람에게. 나머지 열은 같은 표시를 같게 본다
    assert out["code:만족도=9"]["value"] is None
    assert {d["value"] for k, d in out.items() if not k.startswith("code:만족도")} == {"missing"}


async def test_the_most_telling_columns_are_asked_first():
    report = diagnose(_survey(5), {}, target="만족도")
    report["target"]["scores"] = {"c399": 0.9}
    options = [{"value": "keep", "label": "그대로"}, {"value": "blank", "label": "빈칸으로"}]
    questions = [
        {"id": f"range:c{i}=low", "title": f"c{i}?", "why": "", "kind": "single", "options": options,
         "by_target": False, "column": f"c{i}(뜻)", "safe": None if i == 200 else "keep",
         "for_person": "", "hard_to_know": False}
        for i in range(400)
    ]  # fmt: skip
    out = await decide(_ai("빈칸으로", []), report, questions, Masker({}), "")
    assert len(out) == 400 and sum(d["value"] == "blank" for d in out.values()) == MAX_ASKED
    assert out["range:c399=low"]["value"] == out["range:c200=low"]["value"] == "blank"


async def test_out_of_time_takes_the_safe_answer_and_says_so():
    """시간이 다 되면 덜 중요한 질문은 안전한 답으로 둔다. 맞힐 열의 질문은 그래도 묻는다."""

    class _Late:
        def past(self, seconds):
            return True

        def stopped(self):
            return False

    report = diagnose(_survey(8), {}, target="만족도")
    questions = [q for q in report["questions"] if q["id"].startswith("code:")]
    asked = []
    out = await decide(_ai("무응답", asked), report, questions, Masker({}), "", clock=_Late())
    hurried = {i for i, d in out.items() if d.get("filled") == "time"}
    assert set(out) == {q["id"] for q in questions} and len(hurried) == 8
    # 흔한 표시(건수가 많음)라 '모름'이면 실제 값으로 두는 질문 — 값을 바꾸지 않으므로 채운 답 그대로 둔다
    assert all(out[i]["value"] == "unknown" and out[i]["why"] == OUT_OF_TIME for i in hurried)
    assert "code:만족도=9" not in hurried and asked and all("문항" not in x.split("[질문 1]")[1] for x in asked)


async def test_no_column_is_left_out_when_choosing_among_hundreds():
    """맞힐 열이 150번째에 있어도 후보로 본다."""
    rng = np.random.default_rng(1)
    words = [f"{a}{b}{c}" for a in "가나다라마바" for b in "거너더러머" for c in "고노도로모"]
    df = pd.DataFrame(rng.normal(size=(200, 150)), columns=words).assign(불량률=rng.normal(size=200))
    report, asked = diagnose(df, {}), []

    async def ask(rules, text, limit):
        asked.append(text)
        rest = text.split("[열]\n")[-1]
        return {"picked": ["불량률", "없는 열"] if "불량률" in rest else []} if SHORTLIST_TASK in text else {
            "target": "불량률", "why": "x"}  # fmt: skip

    q = next(q for q in report["questions"] if q["id"] == "target")
    assert (await decide(ask, report, [q], Masker({}), ""))["target"]["value"] == "불량률"
    assert len(asked) == 5 and all("추린 후보: ['불량률']" in x for x in asked[-2:])


def _shop(n=300):
    rng = np.random.default_rng(2)
    df = pd.DataFrame(
        {"수량": rng.integers(1, 9, n), "단가": rng.integers(10, 99, n) * 100, "재방문": rng.integers(0, 2, n)}
    )
    return df.assign(금액=df["수량"] * df["단가"])


async def test_a_computed_column_is_questioned_once_more_before_it_is_the_target():
    report = diagnose(_shop(), {}, target="금액")
    doubts = target_doubts(report)
    assert len(doubts) == 1 and "수량 × 단가" in doubts[0] and not target_doubts(diagnose(_shop(), {}, target="재방문"))

    parts = _shop().drop(columns=["금액", "재방문"])
    both = parts.assign(합계=parts["수량"] + parts["단가"])
    assert not target_doubts(diagnose(both, {}, target="합계")) and target_doubts(diagnose(both, {}, target="수량"))

    def says(answer):
        async def ask(rules, text, limit):
            assert doubts[0] in text
            return answer

        return recheck_target(ask, report, Masker({}), "", doubts)

    for kept in ({"target": "금액"}, {}, {"target": "없는 열"}):  # 의심을 AI 혼자 풀지 못한다 — 사람에게 묻는다
        out = await says(kept)
        assert out["value"] is None and out["close"] and "수량 × 단가" in out["why"]
    assert (await says({"target": "재방문", "why": "w"})) == {"value": "재방문", "why": "w"}
    assert (await says({"target": None, "why": "w"}))["value"] is None


def _says_roles(roles, target, asked):
    """열마다 정해 둔 구실을 답하고 target 을 고르는 가짜 AI."""

    async def ask(rules, text, limit):
        if SHORTLIST_TASK in text:
            return {"picked": [target]}
        listed = [x.split(") ")[1].split(" — ")[0] for x in text.split("[따질 열]\n")[-1].splitlines()]
        asked.append((listed, text))
        return {**{str(i): roles.get(c) for i, c in enumerate(listed, 1)}, "why": "w", "target": target}

    return ask


async def test_a_record_that_only_adds_up_has_nothing_to_predict():
    """금액 = 수량 × 단가 는 적은 것을 곱했을 뿐이다. 재료가 결과이거나, 사람이 적은 목적이 있으면 막지 않는다."""
    df = _shop().drop(columns="재방문")
    report = diagnose(df, {})
    q = next(q for q in report["questions"] if q["id"] == "target")

    async def chosen(roles, target, notes="", times=2):
        asked = []
        out = await decide(_says_roles(roles, target, asked), report, [q], Masker({}), notes)
        assert len(asked) == times and asked[0][0] == asked[-1][0][:: 1 if times == 1 else -1], "뒤집어 다시 묻는다"
        return out["target"]

    log = {"수량": "entry", "단가": "given", "금액": "outcome"}
    nothing = {"value": None, "why": NO_OUTCOME, "nothing": True}
    assert await chosen(log, "금액") == nothing
    assert (await chosen(log, "금액", "알고 싶은 것: 금액"))["value"] == "금액", "뜻을 짐작했으면 두 번 묻는다"
    report["understood"] = {"columns": {"금액": {"meaning": "판 금액", "state": "sure"}}}
    assert (await chosen(log, "금액", "알고 싶은 것: 금액", times=1))["value"] == "금액", "분명하고 하나뿐이면 한 번"
    assert (await chosen({"금액": "outcome"}, "금액", "알고 싶은 것: 금액"))["value"] == "금액", (
        "구실을 다 답하지 않았다"
    )
    assert (await chosen(log, "금액", "어떤 자료인지: 카페 주문 내역"))["value"] is None
    assert (await chosen({"수량": "entry", "금액": "outcome(결과)"}, "금액"))["value"] is None
    assert (await chosen({**log, "수량": "outcome"}, "금액"))["value"] == "금액"
    assert await chosen(log, None) == nothing
    assert (await chosen({}, "없는 열"))["why"] != NO_OUTCOME, "알아듣지 못한 답을 '결과가 없다'로 읽지 않는다"


async def test_a_total_made_of_a_product_is_a_record_too_but_a_count_of_parts_is_not():
    rng = np.random.default_rng(6)
    fee = rng.integers(1, 9, 300) * 500
    shop = _shop().drop(columns="재방문").assign(배송비=fee)
    shop["총액"] = shop["금액"] + shop["배송비"]
    roles = {"수량": "entry", "단가": "given", "배송비": "entry", "금액": "outcome", "총액": "outcome"}
    taxed = _shop().drop(columns="재방문")
    taxed["부가세"] = (taxed["금액"] / 11).round()
    taxed["공급가"] = taxed["금액"] - taxed["부가세"]
    many = [f"{a}{b}" for a in "가나다라마바사아자" for b in "거너더러머"]
    wide = pd.concat(
        [pd.DataFrame(rng.choice(list("ABC"), (300, 45)), columns=many), _shop().drop(columns="재방문")], axis=1
    )
    rides = pd.DataFrame(
        {"기온": rng.normal(size=300), "비회원": rng.integers(5, 99, 300), "회원": rng.integers(9, 999, 300)}
    )
    rides["전체"] = rides["비회원"] + rides["회원"]
    for df, say, pick, want in (
        (shop, roles, "총액", None),
        (shop, roles, "금액", None),
        (taxed, {**roles, "공급가": "entry", "부가세": "entry"}, "금액", None),
        (wide, roles, "금액", None),
        (shop.assign(별점=rng.integers(1, 6, 300)), {**roles, "별점": "outcome"}, "금액", "별점"),
        (rides, {"비회원": "entry", "회원": "entry", "전체": "outcome"}, "전체", "전체"),
    ):
        report = diagnose(df, {})
        q = next(q for q in report["questions"] if q["id"] == "target")
        out = await decide(_says_roles(say, pick, []), report, [q], Masker({}), "")
        assert out["target"]["value"] == want, pick
        assert "seen" not in out["target"], "버린 열을 조사가 되살리지 못한다"


async def test_a_vote_that_contradicts_itself_is_not_counted():
    """지수라고 가려 놓고 결과로 고른 답보다, 결과로 가리고 고른 답을 따른다."""
    rng = np.random.default_rng(8)
    report = diagnose(pd.DataFrame(rng.normal(size=(300, 3)), columns=["기온", "위험지수", "피해면적"]), {})
    q = next(q for q in report["questions"] if q["id"] == "target")

    async def voted(index_role):
        turn = iter([("위험지수", index_role, "outcome"), ("피해면적", "index", "outcome")])

        async def ask(rules, text, limit):
            pick, index, area = next(turn)
            return {"기온": "given", "위험지수": index, "피해면적": area, "target": pick, "why": pick}

        return (await decide(ask, report, [q], Masker({}), ""))["target"]

    assert await voted("index") == {"value": "피해면적", "why": "피해면적"}
    assert (await voted("outcome"))["seen"] == ["위험지수", "피해면적"], "둘 다 제 말과 맞으면 조사한 뒤에 다시 본다"


async def test_no_column_is_cut_off_when_the_list_is_long():
    """열이 마흔을 조금 넘어도 뒤쪽 열을 보지 않고 버리지 않는다."""
    words = [f"{a}{b}" for a in "가나다라마바사아자" for b in "거너더러머"]
    df = pd.DataFrame(np.random.default_rng(7).normal(size=(200, 45)), columns=words)
    report, asked = diagnose(df.assign(합격점=np.arange(200) % 37), {}), []

    async def ask(rules, text, limit):
        asked.append(text)
        return {"picked": ["합격점"]} if SHORTLIST_TASK in text else {"target": "합격점", "why": "x"}

    q = next(q for q in report["questions"] if q["id"] == "target")
    assert (await decide(ask, report, [q], Masker({}), ""))["target"]["value"] == "합격점"
    assert SHORTLIST_TASK in asked[0] and "1) 합격점" in asked[-1]
    assert "답에는 [따질 열]만" in asked[-1]  # 표의 열을 다 적다가 답이 잘리지 않게


async def test_an_amount_that_is_mostly_zero_is_pointed_out():
    rng = np.random.default_rng(5)
    df = pd.DataFrame(
        {"온도": rng.normal(20, 5, 400), "면적": np.where(rng.random(400) < 0.5, 0, rng.gamma(2, 9, 400))}
    )
    report, asked = diagnose(df, {}), []
    q = next(q for q in report["questions"] if q["id"] == "target")
    out = await decide(_says_roles({"면적": "outcome"}, "면적", asked), report, [q], Masker({}), "")
    assert out["target"]["value"] == "면적"
    lines = asked[0][1].split("[따질 열]\n")[-1].splitlines()
    assert [("일이 있었을 때만" in x) for x in lines] == [False, True]


def test_when_a_value_is_settled_is_read_as_before_or_after():
    said = [_when({"fixed": "퇴원할 때", "when": w}) for w in ("before", "apart", "after", "모름")]
    assert said == [("before", "퇴원할 때"), ("before", "퇴원할 때"), ("after", "퇴원할 때"), None]


async def test_one_of_many_alike_columns_is_questioned():
    names = [f"Q{i}_{j}" for i in (1, 2) for j in range(4)]
    df = pd.DataFrame(np.random.default_rng(3).integers(1, 6, (300, 8)), columns=names)
    report = diagnose(df, {}, target="Q1_2")
    assert "8개" in target_doubts(report)[0]


async def test_a_column_the_ai_calls_late_stays_when_it_hardly_tells_the_answer():
    """AI 의 말만으로 열을 빼지 않는다 — 계산으로도 정답을 눈에 띄게 맞혀야 한다."""
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 600)
    df = pd.DataFrame(
        {
            "기온": rng.normal(size=600),
            "메모길이": rng.normal(size=600),
            "처리값": y + rng.normal(0, 0.4, 600),
            "합격": y,
        }
    )
    report = diagnose(df, {}, target="합격", ask_when=True,
                      extra_questions=[{"column": "메모길이", "doubt": "late", "why": "뒤에 적는다"}])  # fmt: skip
    q = next(q for q in report["questions"] if q["id"] == "future_cols")

    async def ask(rules, text, limit):
        return {str(i): {"fixed": "끝난 뒤", "when": "after"} for i in range(1, 9)}

    guessed = await decide(ask, report, [q], Masker({}), "")  # 뜻을 모르는 열은 AI 말만으로 빼지 않고 묻는다
    assert "leak:처리값" not in guessed and guessed["future_cols"]["value"] is None
    assert "처리값" in guessed["future_cols"]["seen"] and "사람이 확인합니다" in guessed["future_cols"]["why"]
    report["plan"]["meanings"] = {"처리값": "처리 결과 점수", "메모길이": "메모 글자 수"}
    out = await decide(ask, report, [q], Masker({}), "")
    # 뜻을 알아도, 정답을 절반 넘게 맞히는 열은 AI 가 '나중'이라 해도 빼지 않고 사람이 확인한다(콜센터 대기 시간)
    assert "leak:처리값" not in out and "leak:메모길이" not in out and out["future_cols"]["value"] is None
    assert "처리값" in out["future_cols"]["seen"] and "메모길이" in out["future_cols"]["why"]
    assert "절반 넘게" in out["future_cols"]["why"]


async def test_a_column_the_investigation_doubted_is_not_dropped_on_a_guessed_meaning():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 600)
    df = pd.DataFrame({"기온": rng.normal(size=600), "re75": y + rng.normal(0, 0.4, 600), "합격": y})
    report = diagnose(df, {}, target="합격", ask_when=True,
                      extra_questions=[{"column": "re75", "doubt": "late", "why": "나중 소득"}])  # fmt: skip
    q = next(q for q in report["questions"] if q["id"] == "future_cols")

    async def ask(rules, text, limit):
        return {str(i): {"fixed": "끝난 뒤", "when": "after"} for i in range(1, 9)}

    out = await decide(ask, report, [q], Masker({}), "")  # 조사의 의심도 짐작한 뜻에서 나온 AI 의 말이다
    assert "leak:re75" not in out and "re75" in out["future_cols"]["seen"]
    report["plan"]["meanings"] = {"re75": "1975년 소득"}  # 뜻을 알아도 정답을 절반 넘게 맞히는 열은 사람이 정한다
    known = await decide(ask, report, [q], Masker({}), "")
    assert "leak:re75" not in known and "re75" in known["future_cols"]["seen"]


async def test_a_split_answer_drops_a_column_only_when_it_tells_half_the_answer():
    rng = np.random.default_rng(9)
    y = rng.integers(0, 2, 800)
    df = pd.DataFrame({"접속일수": y + rng.normal(0, 1.6, 800), "문의횟수": y + rng.normal(0, 0.45, 800), "합격": y})
    report = diagnose(df, {}, target="합격", ask_when=True)
    scores = report["target"]["scores"]
    assert 0.1 < scores["접속일수"] < 0.5 < scores["문의횟수"]
    q = next(q for q in report["questions"] if q["id"] == "future_cols")
    turn = iter(["after", "before"])

    async def ask(rules, text, limit):
        if "[질문 1]" in text:
            assert "'문의횟수'" in text and "'접속일수' 은(는)" not in text
            return {"질문 1": {"why": "w", "answer": 2}}
        when = next(turn)
        return {str(i): {"fixed": "x", "when": when} for i in (1, 2)}

    out = await decide(ask, report, [q], Masker({}), "")
    assert "leak:문의횟수" not in out and "문의횟수" in out["future_cols"]["seen"] and "leak:접속일수" not in out
    assert "'접속일수'" in out["future_cols"]["why"] and "확실하지 않아" in out["future_cols"]["why"]


async def test_late_columns_are_asked_about_once_when_time_is_short():
    """시간이 모자라면 첫 답을 따른다 — 정답을 많이 맞히는 열만 빼고, 나머지는 남기고 알린다."""
    rng = np.random.default_rng(9)
    y = rng.integers(0, 2, 800)
    df = pd.DataFrame({"접속일수": y + rng.normal(0, 1.6, 800), "문의횟수": y + rng.normal(0, 0.45, 800), "합격": y})
    report, asked = diagnose(df, {}, target="합격", ask_when=True), []
    q = next(q for q in report["questions"] if q["id"] == "future_cols")

    async def ask(rules, text, limit):
        asked.append(text)
        return {str(i): {"fixed": "x", "when": "after"} for i in (1, 2)}

    report["plan"]["meanings"] = {"접속일수": "접속한 날 수", "문의횟수": "문의한 횟수"}
    out = await decide(ask, report, [q], Masker({}), "", clock=Clock(spent=ONE_LOOK))
    assert len(asked) == 1 and "leak:문의횟수" not in out and "leak:접속일수" not in out
    assert "문의횟수" in out["future_cols"]["seen"] and "'접속일수'" in out["future_cols"]["why"]


async def test_only_columns_that_matter_are_asked_about_twice():
    """미리 안다고 한 열은 정답을 절반 넘게 맞힐 때만 다시 묻는다. 그때도 견줄 열을 나란히 놓는다."""
    rng = np.random.default_rng(9)
    y = rng.integers(0, 2, 800)
    df = pd.DataFrame({"접속일수": y + rng.normal(0, 1.6, 800), "문의횟수": y + rng.normal(0, 0.45, 800), "합격": y})

    async def asked_about(frame):
        report, asked = diagnose(frame, {}, target="합격", ask_when=True), []
        q = next(q for q in report["questions"] if q["id"] == "future_cols")

        async def ask(rules, text, limit):
            asked.append([c for c in ("접속일수", "문의횟수") if f") '{c}' — " in text])
            return {str(i): {"fixed": "x", "when": "before"} for i in (1, 2)}

        out = await decide(ask, report, [q], Masker({}), "")
        assert out["future_cols"]["value"] == [NOTHING] and not any(k.startswith("leak:") for k in out)
        return asked

    assert await asked_about(df) == [["접속일수", "문의횟수"]] * 2
    assert await asked_about(df.drop(columns="문의횟수")) == [["접속일수"]]


def test_places_are_not_offered_to_the_ai_as_an_outcome():
    names = ["X", "Y", "month", "wind", "rain", "area"]
    report = {"columns": [{"name": n} for n in names], "target_options": names}
    assert outcome_options(report, "") == names[2:]
    assert outcome_options(report, "위치를 맞히고 싶어요") == names
    few = ["x", "y", "group"]  # 열이 몇 개뿐이면 y 는 맞힐 값이다
    assert outcome_options({"columns": [{"name": n} for n in few], "target_options": few}, "") == ["y", "group"]


async def test_a_column_that_gives_the_answer_away_is_not_let_go_by_the_ai_even_when_its_meaning_is_clear():
    """뜻을 안다고 예측하는 때를 아는 것은 아니다(몸무게로 저체중 여부를 맞힌다). 의심을 거두는 것은 사람이 한다."""
    rng = np.random.default_rng(3)
    grams = rng.normal(2900, 600, 400).round()
    df = pd.DataFrame({"나이": rng.integers(18, 45, 400), "bwt": grams, "low": (grams < 2500).astype(int)})
    report = diagnose(df, {}, target="low", ask_when=True)
    q = next(q for q in report["questions"] if q["id"] == "leak:bwt")

    async def ask(rules, text, limit):
        order = [line for line in text.split("[질문 1]")[-1].splitlines() if re.match(r"\s+\d\)", line)]
        return {"질문 1": {"why": "w", "answer": next(i for i, o in enumerate(order, 1) if "미리 압니다" in o)}}

    guessed = {"columns": {"bwt": {"meaning": "몸무게", "state": "guess"}}}
    report["understood"] = guessed
    assert (await decide(ask, report, [q], Masker({}), ""))["leak:bwt"]["value"] is None  # 사람에게 묻는다
    guessed["columns"]["bwt"]["state"] = "sure"
    assert (await decide(ask, report, [q], Masker({}), ""))["leak:bwt"]["value"] is None


async def test_a_column_the_ai_itself_does_not_call_an_outcome_is_not_settled_on():
    """골라 놓고도 두 번 다 '지수'라고 했고 뜻도 짐작이면 사람에게 묻는다. 뜻이 분명하면 고른 대로 간다."""
    rng = np.random.default_rng(8)
    df = pd.DataFrame({"나이": rng.integers(20, 60, 300), "active": rng.integers(0, 30, 300)})
    report = diagnose(df, {})
    q = next(q for q in report["questions"] if q["id"] == "target")
    ask = _says_roles({"나이": "given", "active": "index"}, "active", [])
    report["understood"] = {"columns": {"active": {"meaning": "활동 지수", "state": "guess"}}}
    said = (await decide(ask, report, [q], Masker({}), ""))["target"]
    assert said["value"] is None and said["nothing"] and "active" in said["why"]
    report["understood"]["columns"]["active"]["state"] = "sure"
    assert (await decide(ask, report, [q], Masker({}), ""))["target"]["value"] == "active"


async def test_one_vote_for_nothing_and_one_for_a_mere_property_means_nothing():
    rng = np.random.default_rng(8)
    df = pd.DataFrame({"위치": rng.normal(size=300), "고도": rng.integers(0, 900, 300)})
    report, votes = diagnose(df, {}), iter([None, "고도"])
    q = next(q for q in report["questions"] if q["id"] == "target")

    async def ask(rules, text, limit):
        return {"1": "given", "2": "given", "why": "w", "target": next(votes)}

    said = (await decide(ask, report, [q], Masker({}), ""))["target"]
    assert said["value"] is None and said["nothing"]


def test_a_watched_period_with_an_event_is_pointed_out_when_another_column_was_chosen():
    rng = np.random.default_rng(8)
    df = pd.DataFrame(
        {"time": rng.integers(5, 900, 300), "status": rng.integers(1, 3, 300), "몸무게": rng.normal(60, 9, 300)}
    )
    assert any("'status'" in x for x in target_doubts(diagnose(df, {}, target="몸무게")))
    assert not target_doubts(diagnose(df, {}, target="status"))


async def test_a_target_whose_meaning_was_only_guessed_two_ways_is_asked():
    """'활동 점수 또는 활동 지수' 처럼 두 뜻을 짐작한 열은 묻는다. 두 값을 적은 '합격 또는 불합격' 은 고른다."""
    rng = np.random.default_rng(9)
    df = pd.DataFrame({"나이": rng.integers(20, 60, 300), "active": rng.integers(0, 30, 300),
                       "판정": rng.choice(["합격", "불합격"], 300)})  # fmt: skip
    report = diagnose(df, {})
    q = next(q for q in report["questions"] if q["id"] == "target")
    roles = {"나이": "given", "active": "outcome", "판정": "outcome"}
    report["understood"] = {"columns": {"active": {"meaning": "활동 점수 또는 활동 지수", "state": "guess"},
                                        "판정": {"meaning": "합격 또는 불합격 판정", "state": "guess"}}}  # fmt: skip
    said = (await decide(_says_roles(roles, "active", []), report, [q], Masker({}), ""))["target"]
    assert said["value"] is None and "활동 점수 또는 활동 지수" in said["why"]
    alone = {**roles, "active": "given"}  # 다른 결과 열이 없을 때 — 다른 결과 열이 있으면 따로 묻는다(아래 시험)
    assert (await decide(_says_roles(alone, "판정", []), report, [q], Masker({}), ""))["target"]["value"] == "판정"
    solo = {**roles, "판정": "given"}
    report["understood"]["columns"]["active"]["meaning"] = "활동 단계(1 또는 2 등)"  # 값을 적었을 뿐이다
    assert (await decide(_says_roles(solo, "active", []), report, [q], Masker({}), ""))["target"]["value"] == "active"
    report["understood"]["columns"]["active"]["meaning"] = "활동 점수 또는 활동 지수"
    report["understood"]["columns"]["active"].update(state="sure", basis="name")  # AI 가 이름만 보고 확신해도 묻는다
    assert (await decide(_says_roles(solo, "active", []), report, [q], Masker({}), ""))["target"]["value"] is None
    report["understood"]["columns"]["active"].update(state="sure", basis="notes")  # 사람이 적어 준 뜻이면 고른다
    assert (await decide(_says_roles(solo, "active", []), report, [q], Masker({}), ""))["target"]["value"] == "active"
    report["understood"]["columns"]["active"].update(state="guess", basis="guess")
    report["plan"]["meanings"] = {"active": "활동 점수"}  # 사람이 알려 준 뜻이면 고른 대로 간다
    assert (await decide(_says_roles(solo, "active", []), report, [q], Masker({}), ""))["target"]["value"] == "active"


async def test_another_outcome_seen_both_times_is_asked_not_dropped():
    """두 번 다 같은 열을 골랐어도 다른 결과 열이 두 번 다 보이면 사람에게 묻는다(만족도 대신 혼외 관계 횟수).

    고른 열을 달리 적은 열(로그 임금처럼 혼자 거의 맞히는 열)은 다른 결과로 치지 않는다.
    """
    rng = np.random.default_rng(12)
    df = pd.DataFrame({"나이": rng.integers(20, 60, 300), "만족도": rng.integers(1, 6, 300),
                       "횟수": rng.poisson(1, 300)})  # fmt: skip
    report = diagnose(df, {})
    q = next(q for q in report["questions"] if q["id"] == "target")
    roles = {"나이": "given", "만족도": "outcome", "횟수": "outcome"}
    said = (await decide(_says_roles(roles, "만족도", []), report, [q], Masker({}), ""))["target"]
    assert said["value"] is None and said.get("close") and set(said["seen"]) == {"만족도", "횟수"}
    assert settle_target({"target": said}, report, {"target": "만족도"}) == {}, "조사로 정하지 않고 사람이 고른다"
    assert q["options"] and {"만족도", "횟수"} <= {o["value"] for o in q["options"]}, "두 열 모두 보기에 있다"
    wage = rng.lognormal(3, 0.5, 300)
    same = pd.DataFrame({"나이": rng.integers(20, 60, 300), "임금": wage, "로그임금": np.log(wage)})
    report = diagnose(same, {})
    q = next(q for q in report["questions"] if q["id"] == "target")
    both = {"나이": "given", "임금": "outcome", "로그임금": "outcome"}
    assert (await decide(_says_roles(both, "임금", []), report, [q], Masker({}), ""))["target"]["value"] == "임금"


def _status_copy(n=500, noise=0.05):
    """'계정상태' 가 정답(해지여부)을 5% 만 어긋나게 다시 적은 열이다 — 정답을 옮겨 적었다고 할 만큼 같지는 않다."""
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, n)
    status = np.where((y == 1) ^ (rng.random(n) < noise), "해지", "정상")
    return pd.DataFrame(
        {"나이": rng.integers(20, 70, n), "월요금": rng.normal(50, 10, n), "계정상태": status, "해지여부": y}
    )


async def test_the_ai_may_drop_a_leaking_column_but_not_take_back_the_doubt():
    """AI 는 기준을 더 엄격하게만 바꾼다 — 빼자는 답은 따르고, '미리 안다'며 의심을 거두면 사람에게 묻는다."""
    report = diagnose(_status_copy(), {}, target="해지여부", ask_when=True)
    q = next(q for q in report["questions"] if q["id"] == "leak:계정상태")
    assert q["blocking"]
    kept = await decide(_ai("미리 압니다", []), report, [q], Masker({}), "")
    dropped = await decide(_ai("나중에 적습니다", []), report, [q], Masker({}), "")
    assert kept["leak:계정상태"]["value"] is None and "사람이 확인" in kept["leak:계정상태"]["why"]
    assert dropped["leak:계정상태"]["value"] == "later"


async def test_a_column_the_ai_first_called_late_goes_to_a_person_when_it_changes_its_mind():
    """조사에서는 나중 값이라고 의심한 열을, 따로 물을 때는 두 번 다 미리 안다고 했다.

    정답을 절반 넘게 맞히는 열이면 사람에게 묻는다.
    """
    rng = np.random.default_rng(9)
    y = rng.integers(0, 2, 800)
    df = pd.DataFrame({"접속일수": y + rng.normal(0, 1.6, 800), "문의횟수": y + rng.normal(0, 0.45, 800), "합격": y})
    late = [{"column": "문의횟수", "doubt": "late", "why": "해지 뒤에 문의가 는다"}]
    report = diagnose(df, {}, target="합격", ask_when=True, extra_questions=late)
    assert 0.5 < report["target"]["scores"]["문의횟수"] < 0.8
    q = next(q for q in report["questions"] if q["id"] == "future_cols")

    async def ask(rules, text, limit):
        return {str(i): {"fixed": "가입할 때", "when": "before"} for i in range(1, 9)}

    out = await decide(ask, report, [q], Masker({}), "")
    assert out["future_cols"]["value"] is None and out["future_cols"]["seen"] == ["문의횟수"]
    assert FLIPPED in out["future_cols"]["why"]


async def test_a_doubt_that_comes_only_from_the_name_can_be_taken_back_by_the_ai():
    """'환불액' 처럼 이름만 결과 뒤의 값 같고 계산으로는 정답을 옮긴 것이 아니면 AI 가 거둘 수 있다.

    이름은 AI 가 더 잘 읽는다.
    """
    rng = np.random.default_rng(9)
    y = rng.integers(0, 2, 800)
    df = pd.DataFrame({"나이": rng.integers(20, 70, 800), "환불액": y + rng.normal(0, 0.45, 800), "합격": y})
    report = diagnose(df, {}, target="합격", ask_when=True)
    q = next(q for q in report["questions"] if q["id"] == "leak:환불액")
    assert q["blocking"] and {s["code"] for s in report["target"]["leaks"]} == {"name"}
    out = await decide(_ai("미리 압니다", []), report, [q], Masker({}), "")
    assert out["leak:환불액"]["value"] == "known"
