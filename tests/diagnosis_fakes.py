"""1단계 시험이 함께 쓰는 가짜 AI 와 표."""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ada.core.stage_records import StageChainError
from ada.core.substep_records import FolderStore, SubstepRecords
from ada.security.pii_masking import Masker, find_pii_columns, hide_personal_headers, pii_kind, without_people
from agents.data_diagnosis import meaning_checks, value_and_blank_checks
from agents.data_diagnosis.ai_report import trusted_report
from agents.data_diagnosis.column_meanings import (
    ONLY_BRIEFLY,
    _read_item,
    explain_misfit,
    make_unknown_meaning,
    match_answers_by_column,
)
from agents.data_diagnosis.data_diagnosis_agent import DataDiagnosisAgent, flatten_numbered_answers
from agents.data_diagnosis.file_checks import _guess_join_way, _keep_names_in_table
from agents.data_diagnosis.final_check import pass_review
from agents.data_diagnosis.meaning_checks import _keep_doubtful_columns
from agents.data_diagnosis.odd_value_checks import _pick_shorter_side
from agents.data_diagnosis.plain_question_text import fix_particles, say_easily
from agents.data_diagnosis.substep_review import list_unchecked, mark_step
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
    merge_records,
    needs_attention,
    remove_time_phrase,
)
from agents.data_diagnosis.topic_choice import suggest_topics
from agents.data_diagnosis.value_and_blank_checks import _explain_blank, clean_code_meaning
from pipelines.tabular_ml.diagnosis import (
    column_checks,
    column_relations,
    date_and_number_patterns,
    date_value_checks,
    diagnosis_steps,
    substep_charts,
    value_shape_checks,
)
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import apply_plan
from pipelines.tabular_ml.diagnosis.calculation_cache import cache_by_content
from pipelines.tabular_ml.diagnosis.column_checks import describe_columns, is_number
from pipelines.tabular_ml.diagnosis.column_measurements import (
    find_blank_links,
    find_blanks_from_join,
    find_common_values,
    find_crowded_places,
    find_point_scales,
    is_category_number,
    is_count,
    is_not_a_date,
    is_split_ready,
    is_step_scale,
    profile_columns,
)
from pipelines.tabular_ml.diagnosis.data_description import build_stage_record
from pipelines.tabular_ml.diagnosis.date_value_checks import explain_unread_dates
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table
from pipelines.tabular_ml.diagnosis.leak_checks import find_cut_rule
from pipelines.tabular_ml.diagnosis.plain_names import find_one_letter_apart, is_shortened_from
from pipelines.tabular_ml.diagnosis.row_checks import find_nameless_rows, find_test_results, find_worked_out
from pipelines.tabular_ml.diagnosis.similar_labels import find_similar_labels
from pipelines.tabular_ml.diagnosis.substep_charts import make_column_card
from pipelines.tabular_ml.diagnosis.substep_list import INDEX, STEPS, find_substep_of_question
from pipelines.tabular_ml.diagnosis.target_value_pile import find_pile_splitters, find_value_pile
from pipelines.tabular_ml.diagnosis.time_checks import find_same_moment
from pipelines.tabular_ml.diagnosis.value_checks import (
    Counted,
    count_values,
    explain_over_midnight,
    find_unit_mix,
    find_zero_as_missing,
)
from pipelines.tabular_ml.diagnosis.value_shape_checks import explain_written_amounts
from tools.number_spelling import triangles_first
from tools.person_notes import PersonNotes
from tools.table_combine import offers_for, worked_from
from tools.table_reader import read_table

LISTED = re.compile(r"^\d+\) .*", re.M)


class FakeAI:
    """단계마다 정해 둔 답을 하는 AI. calls 로 다시 묻지 않는지 본다."""

    def __init__(self, target="result", **said):
        self.target, self.said, self.calls = target, said, []

    async def __call__(self, rules, question, max_tokens):
        task = question.split("[자료 끝]")[-1]
        kind = next((k for k, mark in MARKS.items() if mark in task), "other")
        self.calls.append(kind)
        if kind in self.said:
            return self.said[kind]
        lines = LISTED.findall(task)
        if kind == "zero":
            return {str(i): {"is": "natural"} for i in range(1, len(lines) + 1)}
        if kind == "coded":
            return {n: "meaning" for n in re.findall(r"^(열\d+)\) ", task, re.M)}
        if kind == "first":
            return {"goal": "결과 예측", "row": "주문 한 건", "shape": "record"}
        if kind == "blank":
            return {str(i): "아직 끝나지 않아서" for i in range(1, len(lines) + 1)}
        if kind == "target":
            return {"target": self.target, "why": "결과라서", "second": None}
        if kind == "final":
            return {str(i): {"is": "not_yet" if "대기" in x else "final"} for i, x in enumerate(lines, 1)}
        if kind == "late":
            return {"later": ["closed_fee"] if "closed" in task else []}
        if kind == "guess":
            return {str(i): {"pick": 1, "why": "그럴듯해서"} for i in range(1, 30)}
        if kind == "columns":
            return {str(i): {"meaning": "주문 값", "type": "amount", "from": "guess"} for i in range(1, len(lines) + 1)}
        if kind == "about":
            return {"domain": "판매", "what": "주문 기록", "row": "주문 한 건"}
        return {}


MARKS = {
    "note": "고칠 것을 글로 적었습니다",
    "never": "서로 다른 두 열의 값 짝을",
    "part": "'가'가 '나'의 일부인지",
    "grows": "마다 적힌 아래 수가 무엇을",
    "filled": "숫자를 어떻게 얻었는지 적어 둔",
    "happened": "일이 일어나면서 재거나 세거나",
    "answers": "알고 싶은 일의 결과가 고른 열에 적혀",
    "goal": "무엇을 알고 싶어 하는지 정리",
    "codes": "적힌 값이 각각 무엇을",
    "doubt": "의심하며 따집니다",
    "zero": "실제 값으로 자연스러운지",
    "coded": "기호가 무엇인지 가릅",
    "read_topic": "사람이 적은 주제:",
    "first": "세 가지를 짐작",
    "nature": "아래 표가 무엇인지 하나",
    "blank": "빈칸이 있는 열마다",
    "target": "결과가 적힌 열 하나",
    "final": "최종 결과인지",
    "late": "결과를 보고 나서 적은 열을 모두 고릅",
    "late_each": "한 열씩 가립니다",
    "late_check": "결과를 이미 담고 있는지",
    "marks": "그 줄을 쓸지, 어떻게 쓸지",
    "changed": "어느 날부터 바뀌었습니다",
    "over": "얼마나 넓게 지켜보며",
    "guess": "보기 하나를 짐작",
    "columns": "아래 열마다 무엇을 적은",
    "about": "무슨 자료인지 파악",
}


def table(n=600, seed=0, **more):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(50, 9, n).round(1), rng.integers(1, 90, n)
    score = (a - 50) / 9 + rng.normal(0, 1, n)
    result = np.where(score > 0.3, "성공", np.where(score < -0.6, "실패", "보류"))
    waiting = rng.random(n) < 0.12
    df = pd.DataFrame({"order_no": [f"K{i:05d}" for i in range(n)], "amount": a, "age": b, "result": result})
    df.loc[waiting, "result"] = "대기"
    df["closed_fee"] = np.where(waiting, np.nan, rng.integers(5, 400, n))
    return df.assign(**more)


class CheckedRunner(SubstepRunner):
    """주제 앞의 최종 확인을 스스로 '문제없음' 으로 마치는 진행기. 확인과 상관없는 시험이 쓴다."""

    async def run_until_blocked(self):
        await super().run_until_blocked()
        await pass_final_check(self)


def make_runner(df, root, ai=None, waits=False, **kw):
    agent = DataDiagnosisAgent()
    agent._ask_model = ai or FakeAI()
    body = df if isinstance(df, bytes) else df.to_csv(index=False).encode()
    return (SubstepRunner if waits else CheckedRunner)(
        agent, SubstepRecords(FolderStore(root), "job1"), body, "t.csv", TASKS, today="2026-12-28", **kw
    )


def yes(ask):
    return {"how": "yes" if ask["suggest"] is not None else "unknown"}


def on_one_sheet(ask, special):
    """여러 열의 뜻을 모은 장에, 열마다 적어 둔 답을 옮겨 적는다."""
    told = {c: special[f"meaning:{c}"] for c in ask.get("codes") or [] if f"meaning:{c}" in special}
    if not ask["id"].startswith("meanings:") or not told:
        return None
    return {"how": "text", "value": {**ask["fill"], **{c: a.get("text") or "" for c, a in told.items()}}}


async def pass_final_check(w):
    """주제 앞에서 모든 단계를 '문제없음'으로 확인하고 넘어간다. 그 뒤에 질문이 있으면 참."""
    if not w.waits_for_review:
        return False
    for step in list_unchecked(w.records):
        mark_step(w.records, step, "ok")
    await pass_review(w)
    await w.run_until_blocked()
    return bool(w.asks)


async def go(w, special=None, until=None):
    """모두 '네'로 답하며 끝까지. special: {질문 번호: 답}. until: 이 단계가 물으면 멈춘다."""
    seen = []
    await w.run_until_blocked()
    while w.asks or await pass_final_check(w):
        step = w.now.spec["id"]
        if step == until:
            break
        assert len(seen) < 80, "질문이 끝나지 않는다"
        seen += [(step, a["id"]) for a in w.asks]
        seen += [(step, f"meaning:{c}") for a in w.asks if a["id"].startswith("meanings:") for c in a["codes"]]
        said = special or {}
        await w.accept_and_run(step, {a["id"]: said.get(a["id"]) or on_one_sheet(a, said) or yes(a) for a in w.asks})
    return seen


def book(**sheets):
    out = io.BytesIO()
    with pd.ExcelWriter(out) as x:
        for name, df in sheets.items():
            df.to_excel(x, sheet_name=name, index=False)
    return out.getvalue()


def excel(body, root, ai=None):
    w = make_runner(body, root, ai)
    w.fmt = "xlsx"
    return w


def bundled(**parts):
    from tools.file_bundle import make_bundle

    return make_bundle([(f"{k}.csv", v.to_csv(index=False).encode()) for k, v in parts.items()], 100 * 2**20)[0]


def many(body, root, ai=None):
    w = make_runner(body, root, ai)
    w.fmt = "zip"
    return w


BUYERS = pd.DataFrame({"buyer": [f"B{i:03d}" for i in range(100)], "grade": ["A", "B"] * 50})


def bought(n=600):
    return table(n).assign(buyer=[f"B{i % 100:03d}" for i in range(n)])


class Reader(FakeAI):
    """이름을 보고 열의 뜻을 말하는 AI."""

    MEANS = {
        "나이": {"meaning": "나이", "type": "amount", "from": "name"},
        "방문횟수": {"meaning": "방문 횟수", "type": "count", "from": "name"},
        "stop_cd": {"meaning": "그만둔 까닭", "type": "category", "from": "guess"},
        "zq": {"meaning": None},
        "치료결과": {"meaning": "치료 결과", "type": "category", "from": "name"},
        "비용": {"meaning": "비용", "type": "amount", "from": "name"},
    }

    async def __call__(self, rules, question, max_tokens):
        task = question.split("[자료 끝]")[-1]
        if MARKS["columns"] in task and "columns" not in self.said:
            self.calls.append("columns")
            names = [re.match(r"\d+\) '(.*?)' — ", x)[1] for x in LISTED.findall(task) if " — " in x]
            return {str(i): self.MEANS.get(n, {"meaning": None}) for i, n in enumerate(names, 1)}
        return await super().__call__(rules, question, max_tokens)


def clinic(n=600, **more):
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "나이": rng.integers(20, 80, n),
            "방문횟수": rng.integers(1, 30, n),
            "비용": rng.normal(300, 50, n).round(1),
            "stop_cd": rng.integers(1, 5, n),
            "zq": rng.normal(0, 1, n).round(3),
            "치료결과": np.where(rng.random(n) < 0.4, "나음", "그대로"),
        }
    )
    return df.assign(**more)


def read_record(w, name):
    return next(e["body"] for e in w.records.done if e["step"] == name)


N = 600


class NamedAI(FakeAI):
    """열 이름을 그대로 뜻으로 답하는 AI — 모든 열이 분명하다고 믿는다."""

    async def __call__(self, rules, question, max_tokens):
        task = question.split("[자료 끝]")[-1]
        if MARKS["columns"] in task:
            self.calls.append("columns")
            return {
                i: {"meaning": c, "type": "", "from": "name"} for i, c in re.findall(r"^(\d+)\) (.+?) — ", task, re.M)
            }
        return await super().__call__(rules, question, max_tokens)


def repairs(**more):
    r = np.random.default_rng(3)
    broken = r.random(N) < 0.2
    return pd.DataFrame(
        {
            "접수번호": [f"R{i:05d}" for i in range(N)],
            "사용시간": r.normal(40, 8, N).round(1),
            "기종": r.choice(["트랙터", "이앙기", "콤바인"], N),
            "고장여부": np.where(broken, "예", "아니오"),
            "수리비": np.where(broken, r.integers(30, 900, N) * 1000, 0),
        }
    ).assign(**more)


async def asked(df, root, target="고장여부", special=None):
    """(물은 질문 {번호: 질문}, 끝난 진행)."""
    w, seen = make_runner(df, root, NamedAI(target=target)), {}
    await w.run_until_blocked()
    while w.asks:
        step = w.now.spec["id"]
        now = {a["id"]: a for a in w.asks}
        seen |= now
        await w.accept_and_run(
            step,
            {
                i: (special or {}).get(i) or {"how": "yes" if a["suggest"] is not None else "unknown"}
                for i, a in now.items()
            },
        )
    return seen, w


def said(w):
    return [(e["step"], c["state"], f"{c['name']} {c['text']}") for e in w.records.done for c in e["body"]["checks"]]


DAY = pd.Timestamp("2025-01-01")


def rng():
    return np.random.default_rng(7)


def orders(**more):
    r = rng()
    part, work = r.integers(10, 500, N) * 100.0, r.integers(10, 300, N) * 100.0
    region = r.choice(["서울", "부산", "광주"], N)
    days = pd.Series(DAY + pd.to_timedelta(np.sort(r.integers(0, 300, N)), "D"))
    return pd.DataFrame(
        {
            "주문일": days,
            "지역": region,
            "재료비": part,
            "인건비": work,
            "합계": part + work,
        }
    ).assign(**more)


def list_codes(df, ids=()):
    return {x["code"] for x in column_relations.write_relation_notes(df, ["주문일"], set(ids))}


def watched(n=900, seed=1):
    rng = np.random.default_rng(seed)
    day = pd.Series(pd.date_range("2023-01-01", periods=n, freq="D"))
    kind = rng.choice(["숲", "강", "논"], n)
    late = (day >= "2024-06-01").to_numpy() & (kind == "숲")
    kind = np.where(late, rng.choice(["활엽수림", "침엽수림"], n), kind)
    nights = rng.integers(1, 11, n)
    return pd.DataFrame(
        {"날": day, "둘레": kind, "밤수": nights, "횟수": rng.poisson(4 * nights), "높이": rng.normal(20, 5, n)}
    )


def _weekly(seed=3, things=40, weeks=60):
    """대상마다 매주 한 줄. 대상의 자리·모델·놓은 해는 늘 같다."""
    rng = np.random.default_rng(seed)
    who = np.repeat(np.arange(things), weeks)
    place, model = rng.integers(0, 6, things), rng.integers(0, 4, things)
    df = pd.DataFrame(
        {
            "주": np.tile(pd.date_range("2024-01-01", periods=weeks, freq="7D"), things),
            "기계": [f"V{i:03d}" for i in who],
            "자리": [f"자리{place[i]}" for i in who],
            "모델": [f"모델{model[i]}" for i in who],
            "놓은해": 2010 + who % 9,
            "점수": rng.integers(1, 6, len(who)),
            "기온": (15 + 12 * np.sin(np.tile(np.arange(weeks), things) / 8) + rng.normal(0, 3, len(who))).round(1),
        }
    )
    df["기온"] = df["기온"].clip(lower=0.1)
    df["팔린수"] = rng.poisson(40, len(who))
    return df


def make_weekly_table(**more):
    """곳 30군데 × 60주. 센 값은 0 이 나올 만큼 작다."""
    r = rng()
    at = pd.MultiIndex.from_product([[f"S{i:02d}" for i in range(30)], range(60)]).to_frame(index=False)
    size = pd.Series(r.uniform(0.8, 2.5, 30))
    count = r.poisson(at[0].str[1:].astype(int).map(size))
    base = {
        "곳": at[0],
        "주": DAY + pd.to_timedelta(at[1] * 7, "D"),
        "건수": count,
        "습도": r.integers(20, 90, len(at)),
    }
    return pd.DataFrame({**base, **more})
