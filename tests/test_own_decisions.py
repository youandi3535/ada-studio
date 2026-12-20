"""AI 가 스스로 정하기 — 열이 아주 많아도 끝나고, 그래도 중요한 질문은 빠뜨리지 않는지."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ada.security.pii_masking import Masker
from agents.data_diagnosis.own_decisions import MAX_ASKED, TOGETHER, decide
from agents.data_diagnosis.time_plan import OUT_OF_TIME
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose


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
    assert set(out) == {q["id"] for q in questions} and {d["value"] for d in out.values()} == {"missing"}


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

    report = diagnose(_survey(8), {}, target="만족도")
    questions = [q for q in report["questions"] if q["id"].startswith("code:")]
    asked = []
    out = await decide(_ai("무응답", asked), report, questions, Masker({}), "", clock=_Late())
    hurried = {i for i, d in out.items() if d["why"] == OUT_OF_TIME}
    assert set(out) == {q["id"] for q in questions} and len(hurried) == 8
    assert "code:만족도=9" not in hurried and asked and all("문항" not in x.split("[질문 1]")[1] for x in asked)
