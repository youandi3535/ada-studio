"""짐작에 '네'만 눌러도 분석할 수 있는 표가 멈추거나, 틀린 뜻이 조용히 확정되지 않는지."""

import numpy as np
import pandas as pd
import pytest

from agents.data_diagnosis.substep_work import is_yes_no_goal
from pipelines.tabular_ml.diagnosis.target_value_pile import find_columns_written_together
from tests.diagnosis_fakes import FakeAI, clinic, go, make_runner

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize(
    "goal, whether",
    [
        ("밭이 병 검사에서 떨어질지 미리 알고 싶어요.", True),
        ("가구가 약속한 날보다 늦게 나갈지 알고 싶어요", True),
        ("신청이 승인되는지를 알고 싶다", True),
        ("이탈 여부", True),
        ("다음 주에 음료가 몇 개 팔릴지 알고 싶어요.", False),
        ("얼마나 크게 다쳤을지 알고 싶어요.", False),
        ("매출을 알고 싶다", False),
        ("토지와 편지", False),
    ],
)
async def test_a_goal_asking_whether_is_told_from_how_much(goal, whether):
    assert is_yes_no_goal(goal) is whether


async def test_values_written_together_with_an_after_result_column_are_found():
    rng = np.random.default_rng(0)
    n = 800
    state = rng.choice(["합격", "불합격", "보류"], n, p=[0.8, 0.12, 0.08])
    df = pd.DataFrame(
        {
            "판정": state,
            "포장무게": np.where(state == "불합격", 0, rng.integers(1600, 2200, n)),
            "보낸날": pd.Series(rng.integers(1, 300, n)).where(state == "합격"),
            "온도": rng.normal(20, 2, n).round(1),
            "비용": np.where(rng.random(n) < 0.2, 0, rng.integers(1, 900, n)),
        }
    )
    found = {
        x["column"]: x for x in find_columns_written_together(df, ["포장무게", "보낸날", "온도", "비용"], ["판정"])
    }
    assert set(found) == {"포장무게", "보낸날"}
    assert found["포장무게"]["at"] == ["불합격"] and found["포장무게"]["zero"]
    assert not found["보낸날"]["zero"]


def weekly(shops=30, weeks=40):
    rng = np.random.default_rng(3)
    days = pd.date_range("2025-01-06", periods=weeks, freq="7D").strftime("%Y-%m-%d")
    rows = [(f"M{k:03d}", d) for k in range(shops) for d in days]
    df = pd.DataFrame(rows, columns=["기계번호", "주시작일"])
    df["평균기온"] = rng.normal(15, 8, len(df)).round(1)
    df["가격"] = rng.integers(8, 20, len(df)) * 100
    return df.assign(판매수=(60 + 2 * df["평균기온"] + rng.normal(0, 12, len(df))).round().clip(0).astype(int))


class LikesToStop(FakeAI):
    """보기를 고르라고 하면 늘 마지막 보기를 고르는 AI — 멈추는 답도 권한다."""

    async def __call__(self, rules, text, tokens, *a, **k):
        if "[질문 1]" in text and "보기:" in text:
            return {str(i): {"pick": 2, "why": "그렇게 보임"} for i in range(1, 9)}
        return await super().__call__(rules, text, tokens, *a, **k)


async def test_no_recommended_answer_stops_a_table_that_can_be_analyzed(tmp_path):
    w = make_runner(weekly(), tmp_path, LikesToStop(), goal="다음 주에 몇 개 팔릴지 알고 싶어요")
    seen = {}
    await w.run_until_blocked()
    for _ in range(60):
        if not w.asks:
            break
        seen |= {a["id"]: a for a in w.asks}
        pick = {a["id"]: {"how": "yes" if a["suggest"] is not None else "unknown"} for a in w.asks}
        if "target" in pick:
            pick["target"] = {"how": "no", "value": "판매수"}
        await w.accept_and_run(w.now.spec["id"], pick)
    assert not w.stopped
    assert "row_time" in seen and seen["row_time"]["suggest"] != "future"
    stops = next(o for o in seen["row_time"]["options"] if o["value"] == "future")
    assert "멈춥니다" in stops["label"]


async def test_a_meaning_confirmed_with_many_others_stays_unsure_for_later_steps(tmp_path):
    w = make_runner(clinic(), tmp_path, FakeAI())
    seen = await go(w, until="target")
    assert seen
    known = w.now.get_known_meanings()["columns"]
    together = {c for c, k in known.items() if k.get("together")}
    assert together <= w.now.list_guessed_columns()


def field_checks(n=700):
    """잰 숫자(양성 비율)와 판정이 따로 있는 표. 목적은 판정이다."""
    rng = np.random.default_rng(5)
    share = rng.gamma(2, 4, n).round(1)
    return pd.DataFrame(
        {
            "area_m2": rng.integers(900, 9000, n),
            "rain": rng.normal(60, 12, n).round(1),
            "elisa_pct": share,
            "keur": np.where(share + rng.normal(0, 2, n) > 12, "AFG", "GKD"),
        }
    )


async def test_a_yes_or_no_goal_is_weighed_against_the_graded_column(tmp_path):
    class Picks(FakeAI):
        async def __call__(self, rules, question, max_tokens):
            if "'되는지 안 되는지' 를 알고 싶어" in question.split("[자료 끝]")[-1]:
                return {"target": "keur", "why": "판정으로 보임"}
            return await super().__call__(rules, question, max_tokens)

    w = make_runner(field_checks(), tmp_path, Picks(target="elisa_pct"), goal="밭이 검사에서 떨어질지 알고 싶어요")
    await go(w, until="target")
    ask = next(a for a in w.asks if a["id"] == "target")
    assert ask["suggest"] == "keur" and "elisa_pct" in ask["why"]
    assert {"keur", "elisa_pct"} <= {o["value"] for o in ask["options"]}


async def test_a_telling_column_of_unsure_meaning_is_left_to_look_into(tmp_path, monkeypatch):
    from agents.data_diagnosis.substep_work import SubstepWork

    df = clinic()
    good = df["치료결과"] == "나음"
    df["rest_dy"] = np.where(good, 3, 20) + np.random.default_rng(2).integers(0, 14, len(df))
    monkeypatch.setattr(SubstepWork, "list_guessed_columns", lambda self: {"rest_dy"})
    w = make_runner(df, tmp_path, FakeAI(target="치료결과"))
    await go(w)
    look = w.records.state()["look_into"] if hasattr(w.records, "state") else w.now.state["look_into"]
    assert "rest_dy" in look and "나이" not in look


@pytest.mark.parametrize("unsure, suggested", [({"keur"}, "keur"), (set(), "elisa_pct")])
async def test_the_only_two_valued_column_is_shown_first_when_its_meaning_is_unknown(
    tmp_path, monkeypatch, unsure, suggested
):
    from agents.data_diagnosis.substep_work import SubstepWork

    monkeypatch.setattr(SubstepWork, "list_guessed_columns", lambda self: unsure)
    w = make_runner(field_checks(), tmp_path, FakeAI(target="elisa_pct"), goal="밭이 검사에서 떨어질지 알고 싶어요")
    await go(w, until="target")
    ask = next(a for a in w.asks if a["id"] == "target")
    assert ask["suggest"] == suggested and "숫자" in ask["why"]


def repeated(people):
    return clinic(환자번호=[f"P{i % people:03d}" for i in range(600)])


def in_long_runs():
    """결과가 몇 덩어리로만 이어지는 기록 — 한 덩어리가 사건 하나라고 하면 분석할 수 없다."""
    return clinic(치료결과=np.where((np.arange(600) // 60) % 5 == 2, "나음", "그대로"))


def copied():
    return pd.concat([clinic(350)] * 2, ignore_index=True)


@pytest.mark.parametrize(
    "df, asked",
    [
        (repeated(150), "entity:환자번호"),
        (repeated(24), "entity:환자번호"),  # '처음 보는 대상'이라고 답하면 나눠 평가할 수 없어 멈추는 수
        (in_long_runs(), "independent"),
        (copied(), "copies"),
    ],
)
@pytest.mark.parametrize("guesses", [{}, {"guess": {}}])  # {"guess": {}}: AI 도 짐작하지 못한다
async def test_saying_unknown_to_everything_never_ends_the_analysis(tmp_path, df, asked, guesses):
    w = make_runner(df, tmp_path, FakeAI(target="치료결과", **guesses), goal="치료 뒤에 나을지 알고 싶어요")
    seen = {}
    await w.run_until_blocked()
    for _ in range(60):
        if not w.asks:
            break
        seen |= {a["id"]: a for a in w.asks}
        await w.accept_and_run(w.now.spec["id"], {a["id"]: {"how": "unknown"} for a in w.asks})
    assert w.finished, (w.stopped, list(seen))
    assert asked in seen, list(seen)
    told = " ".join(c["text"] for e in w.records.done for c in e["body"]["checks"])
    assert seen[asked]["title"] in told  # 모름으로 두었다는 것을 드러낸다
