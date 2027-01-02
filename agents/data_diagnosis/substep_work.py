"""세부 단계 하나가 일하는 자리 — AI 에게 묻고, 사람에게 묻고, 찾은 것과 정한 것을 적는다."""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from collections.abc import Awaitable, Callable, Collection, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import pandas as pd

from ada.core.stage_records import digest_of
from ada.security.pii_masking import Masker, mask_text
from agents.data_diagnosis.column_meanings import apply_person_answers, make_unknown_meaning
from agents.data_diagnosis.numbered_answers import UnreadableAnswerError, fit_example
from agents.data_diagnosis.plain_question_text import fix_particles, keep_facts_only, say_easily
from agents.data_diagnosis.read_once import add_table_text
from agents.data_diagnosis.substep_review import find_same_answer
from agents.data_diagnosis.table_prompts import JUDGE_RULES, describe_table
from pipelines.tabular_ml.diagnosis.diagnosis_report import UNKNOWN
from pipelines.tabular_ml.diagnosis.diagnosis_steps import find_step_of_finding
from pipelines.tabular_ml.diagnosis.meaning_questions import PUZZLED
from pipelines.tabular_ml.diagnosis.row_checks import has_one_answer_each
from pipelines.tabular_ml.diagnosis.substep_charts import make_column_card
from pipelines.tabular_ml.diagnosis.substep_list import INDEX, STEPS, find_substep_of_finding, find_substep_of_question
from pipelines.tabular_ml.diagnosis.target_meaning import LATER, format_as_text
from pipelines.tabular_ml.diagnosis.target_value_pile import find_pile_splitters
from pipelines.tabular_ml.diagnosis.text_value_formats import explain_written_form
from tools.person_notes import PersonNotes

OK, GUESS, OPEN, UNSEEN, MADE, WARN = "ok", "guess", "open", "unseen", "made", "warn"  # 확인한 것마다 붙는 판단


CALC, AI, PERSON, NOBODY = "계산", "AI 짐작", "사람", "확인 못 함"


HOWS = ("yes", "no", "unknown", "text")


# 묻지도 않고 진단을 바꾸지도 않는 질문 — '확인 못 함'으로 올려 사람을 걱정시키지 않는다
# collection: 자료를 모은 방식. 결과를 어디까지 쓸지의 이야기다 / censoring: 같은 사실을 '찾은 것'으로 이미 보인다
# understanding: 무슨 자료인지는 '열의 뜻' 단계에서 이미 확인한다
# intent_horizon · intent_success: 앞날과 점수 기준은 자료를 진단하는 데 쓰지 않는다
NEVER_SHOWN = {"collection", "censoring", "understanding", "intent_horizon", "intent_success"}


ALWAYS_ASK = {
    "blank_words",
    "target_spelling",
}  # 기본값으로 두지 않고 묻는 질문 — 뜻이 애매한 결측 낱말, 모양만 다른 값


# 무엇인지가 아니라 어떻게 다룰지를 묻는 것 → 표를 건드리지 않는 답부터. 묻지 않고 적어 두어 2단계가 살펴본다
LEFT_FOR_LATER = {
    "datemixed": ("text",),
    "unit": ("text",),
}


_SAYS_NO_GOAL = re.compile(
    r"(?:이|그|제|좀|한번|데이터|자료|표|파일|엑셀|분석|예측|진단|확인|결과|을|를|로|해|주세요|줘|주십시오|부탁|드립니다|드려요|해요"
    r"|합니다|하기|하고|싶어요|싶습니다|[\s.,!?~])+"
)


_ASKS_HOW = re.compile(r"얼마|몇|언제|어떤|어느|무엇|무슨|어디|누가|어떻게|왜|정도|만큼|크기|점수")


_FINAL_L = 8  # 한글 받침 'ㄹ' 의 차례 — '떨어질지·나갈지'


MANY_MEANINGS = 2  # 뜻을 물을 열이 이만큼이면 한 장에 모아 묻는다


FEW_THINGS = 40  # 이보다 적은 번호는 종류·차례일 때도 많다(물때 번호, 근무 조)


MEANINGS_AT_ONCE = 6  # 한 장에 모으는 열. 열마다 값의 생김새를 함께 보고 틀린 것을 알아볼 수 있는 수다


Ask = dict[str, Any]


Answer = dict[str, Any]


class StopDiagnosisError(Exception):
    """이 자료로는 더 갈 수 없다. 앞 단계의 답을 고치거나 자료를 고쳐야 한다."""


class NoAnswerError(Exception):
    """AI 의 답을 받지 못했다. 확인을 빠뜨린 채 넘어가지 않고, 그 자리에 멈춰 다시 묻는다."""


NO_ANSWER = (
    "AI 의 답을 받지 못했습니다. 확인을 빠뜨린 채 넘어가지 않으려고 여기서 멈췄습니다. "
    "AI 프로그램이 켜져 있는지 보고 '다시 시도'를 눌러 주세요. 지금까지 하신 답과 확인한 것은 그대로 있습니다."
)


class ReturnToSubstepError(Exception):
    """앞 단계의 답을 바꾸기로 했다. 그 단계부터 이 답으로 다시 한다."""

    def __init__(self, step: str, answers: dict[str, Any]) -> None:
        super().__init__(step)
        self.step, self.answers = step, answers


SAID_WITH_COLUMN = (
    "impossible",
    "leak",
    "leak_check",
    "leak_by_meaning",
    "later_date",
)  # 열을 적을 때 까닭도 함께 적은 것. 두 번 적지 않는다


# 등급이 'info' 라도 값의 뜻이나 줄의 뜻이 달라지는 것. '문제없음'으로 적으면 사람도 다음 단계도 못 본다
MEANS_OTHERWISE = (
    "pct_mix",
    "swapped",
    "censoring",
    "multi_value",
    "code_label_mix",
    "label_variants",
    "text_in_number",
    "duplicates",
    "sorted",
)


_READ_FINE = re.compile(r"쉼표를 소수점으로 읽음")


def needs_attention(f: dict[str, Any]) -> bool:
    """그대로 쓰면 틀리는 것인지. 읽는 법만 적은 것(소수점 쉼표)은 아니다."""
    if f["level"] != "info":
        return True
    return f["code"] in MEANS_OTHERWISE and bool(re.search(r"[가-힣]", _READ_FINE.sub("", f["text"].split(":", 1)[-1])))


class WrongAnswerError(ValueError):
    """지금 기다리는 질문에 맞지 않는 답."""


def merge_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """기록들이 정한 것을 차례로 합친다. 묶음({열쇠: 값})은 더하고, 나머지는 나중 것이 이긴다."""
    out: dict[str, Any] = {}
    for e in records:
        merge_delta(out, e["body"]["delta"])
    return out


def convert_to_relation(f: dict[str, Any]) -> dict[str, Any]:
    """진단이 찾은 것 하나를 값끼리의 어긋남과 같은 꼴로."""
    return {"columns": f["columns"] or ["줄 전체"], "text": f["text"], "warn": True}


def is_goal_text(text: str) -> bool:
    """'분석해 주세요' 처럼 무엇이 궁금한지 말하지 않는 글은 목적이 아니다."""
    return bool(text.strip()) and not _SAYS_NO_GOAL.fullmatch(text.strip())


_WHEN = re.compile(r"\A.{1,30}?(?:기 ?전에?|기에 앞서|기 시작할 때|할 때|[ ]때에?|미리)[ ,]+(?=.{6,})")


def by_its_name(said: Any, names: Sequence[str], others: Sequence[str] = ()) -> dict[str, Any]:
    """번호(1, 열1, 줄1)로 답했든 이름으로 답했든 {이름: 답}. 어느 열인지 모르는 답은 버린다."""
    at = {f"{word}{n}": c for n, c in enumerate(names, 1) for word in ("", "열", "줄")}
    said, out = said if isinstance(said, dict) else {}, {}
    numbers = [re.fullmatch(r"(?:열|줄)?(\d+)", str(k).strip()) for k in said if k not in names]
    if any(m and int(m[1]) > len(names) for m in numbers):  # 표의 열을 처음부터 적었다. 이 목록의 번호가 아니다
        at = {}
    for k, v in said.items():
        k = str(k).strip()
        if name := at.get(k) or find_matching_name(re.sub(r"^(?:열|줄)?\d+\) ", "", k), names, others):
            out[name] = v
    return out


def remove_time_phrase(goal: str) -> str:
    """'볶기 전에 맛 점수가 얼마나 나올지' → '맛 점수가 얼마나 나올지'.

    언제 알고 싶은지까지 함께 주면 AI 가 '볶기 전의 맛 점수'로 읽어, 옳은 열을 그 답이 아니라고 한다.
    """
    left = _WHEN.sub("", goal.strip(), count=1)
    return left if re.search(r"[는은을를ㄹ가이]?지|얼마|몇|어느|무엇|어떤|누가|여부", left) else goal


def is_yes_no_goal(goal: str) -> bool:
    """'병 검사에서 떨어질지' 처럼 되는지 안 되는지를 묻는 말인지. '얼마나·몇·어떤 …지' 는 아니다."""
    if _ASKS_HOW.search(goal):
        return False
    ends = re.findall(r"([가-힣])지(?=[는를도가]?(?![가-힣]))", goal)
    return "여부" in goal or any(c in "는은" or (ord(c) - 0xAC00) % 28 == _FINAL_L for c in ends)


def _mask_all_text(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _mask_all_text(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_mask_all_text(v) for v in x]
    return mask_text(x) if isinstance(x, str) else x


def merge_delta(state: dict[str, Any], delta: dict[str, Any]) -> dict[str, Any]:
    for k, v in delta.items():
        if isinstance(v, dict) and isinstance(state.get(k), dict) and k not in ("understood", "topic"):
            state[k] = {**state[k], **v}
        else:
            state[k] = v
    return state


class SubstepWork:
    """세부 단계 하나를 처리하는 동안의 공책."""

    def __init__(self, runner: Any, draft: dict[str, Any]) -> None:
        self.runner, self.draft = runner, draft
        self.spec = STEPS[draft["at"]]
        self.at: int = draft["at"]
        self.state = merge_records(runner.records.done)  # 앞 단계들이 정한 것 + 이 단계에서 정한 것
        self.delta: dict[str, Any] = {}
        self.checks: list[dict[str, Any]] = []
        self.tables: list[dict[str, Any]] = []
        self.charts: dict[str, dict[str, Any]] = {}  # 화면이 그릴 그래프. 같은 이름이면 새 것으로 바뀐다
        self.asks: list[Ask] = []
        self.ready = False  # 물을 것을 다 모아 답을 기다린다
        self.asked: list[Ask] = []  # 답을 들은 것까지 모두
        self.hints: dict[str, dict[str, Any]] = {}  # 진단이 만든 질문에 보일 AI 짐작
        self.result = self.out = ""
        self._held: dict[str, Any] | None = None

    @contextmanager
    def hold_report(self) -> Iterator[None]:
        """모인 답을 한꺼번에 적는 동안 진단을 다시 하지 않는다. 답 하나마다 다시 하면 질문 30개에 몇 분이 걸린다."""
        self._held = self.get_report()
        try:
            yield
        finally:
            self._held = None

    # ---- 화면에 남기는 것 ------------------------------------------------
    def add_check(self, name: str, text: Any, state: str = OK, who: str = CALC) -> None:
        said = fix_particles(keep_facts_only(mask_text(str(text))))
        self.checks.append({"name": name, "text": said, "state": state, "who": who})
        self.runner.notify_change()

    def not_seen(self, what: str) -> None:
        """AI 에게 물었지만 답을 얻지 못한 확인. 화면에 남기고, 판정도 '통과'가 되지 않게 모름으로 적는다."""
        self.add_check("AI 가 확인하지 못한 것", what, UNSEEN, NOBODY)
        here = self.spec["id"]
        self.save_decision(unknowns={f"missed:{here}": f"'{self.spec['name']}' 단계에서 AI 의 답을 받지 못한 확인"})

    def add_table(
        self, title: str, head: list[str], rows: list[list[Any]], foot: str = "", *, fold: bool = True
    ) -> None:
        """fold: 그래프로 이미 보인 숫자라 접어 둔다. 그래프로 나타낼 수 없는 글만 펼쳐 둔다."""
        cells = [[mask_text(str(x)) for x in r] for r in rows]
        self.tables.append({"title": title, "head": head, "rows": cells, "foot": foot, "fold": fold})

    def add_chart(self, key: str, chart: dict[str, Any] | None) -> None:
        if chart:
            self.charts[key] = _mask_all_text(chart)
            self.runner.notify_change()

    def show_value(self, column: str) -> Callable[[Any], str]:
        """그래프에 적을 값의 글자 — 개인정보는 가린다."""
        masker = self.get_masker()
        return lambda v: str(masker.value(column, format_as_text(v), limit=24))

    def make_column_card(self, column: str, mark: str | None = None) -> dict[str, Any] | None:
        """열 하나의 생김새. 가린 열은 그리지 않는다."""
        report = self.get_report()
        df, _ = self.get_table()
        if column in report["pii"] or column not in df.columns:
            return None
        key = (id(df), column, mark)
        if key not in self.runner.cards:
            values = df[column]
            kind = next((c.get("kind") for c in report["columns"] if c["name"] == column), "")
            if kind == "date" and values.dtype == object:
                dates = pd.to_datetime(values, errors="coerce", format="mixed")
                values = dates if dates.notna().sum() >= 0.9 * values.notna().sum() else values
            self.runner.cards[key] = _mask_all_text(make_column_card(values, column, self.show_value(column), mark))
        return self.runner.cards[key]

    def finish_substep(self, result: str, out: str) -> None:
        """result: 이 단계의 결과 한두 문장. out: 다음 단계들이 받는 한 줄."""
        self.result, self.out = fix_particles(mask_text(result)), fix_particles(mask_text(out))

    # ---- 정한 것 ----------------------------------------------------------
    def save_decision(self, **delta: Any) -> None:
        merge_delta(self.delta, delta)
        merge_delta(self.state, delta)

    def find_who_decided(self, ask_id: str) -> tuple[str, str]:
        """그 질문의 (판단, 누가)."""
        a = self.draft["answers"].get(ask_id)
        if not a:
            return OPEN, AI
        if a["how"] == "unknown":
            return (GUESS, AI) if a.get("value") is not None else (UNSEEN, NOBODY)
        return OK, PERSON

    # ---- 묻기 -------------------------------------------------------------
    def ask_person(self, ask: Ask) -> Answer | None:
        """사람에게 묻는다. 이미 답했으면 그 답, 아니면 None(이 단계는 답을 기다린다).

        ask: id, title, guess(보여 줄 짐작), why, kind(single | multi | meaning | topic), options, suggest(짐작한 답),
        effects({yes·no·unknown: 고르면 하는 일}).
        """
        ask = {
            "options": [],
            "why": "",
            "guess": "",
            "suggest": None,
            "effects": {},
            "from": "",
            "kind": "single",
            **ask,
        }
        ask.update({k: fix_particles(keep_facts_only(mask_text(str(ask[k])))) for k in ("title", "guess", "why")})
        ask["effects"] = {k: fix_particles(v) for k, v in ask["effects"].items() if v}
        ask["options"] = [{**o, "label": fix_particles(o["label"])} for o in ask["options"]]
        if "chart" not in ask:  # 열 하나를 묻는 질문에는 그 열의 생김새를 함께 보인다
            column, _, mark = ask["id"].partition(":")[2].partition("=")
            one = self.make_column_card(column, mark or None) or self.make_column_card(str(ask.get("column") or ""))
            ask["chart"] = {"type": "cards", "title": "", "cards": [one]} if one else None
        self.asked.append(ask)
        if ask["id"] not in self.draft["answers"] and (same := find_same_answer(self.draft, ask)):
            self.draft["answers"][ask["id"]] = same
        answer = self.draft["answers"].get(ask["id"])
        if answer is None:
            earlier = self.draft["earlier"].get(ask["id"])
            if earlier and "told" in earlier:  # 여러 열을 모은 장은 그때 고쳐 적은 그대로 다시 채운다
                earlier = {"how": "text", "value": {**ask["fill"], **earlier["told"]}}
            self.asks = [x for x in self.asks if x["id"] != ask["id"]]  # 같은 질문을 한 화면에 두 번 띄우지 않는다
            self.asks.append({**ask, "earlier": earlier} if earlier else ask)
        return answer

    async def run_once(self, key: str, make: Callable[[], Awaitable[Any]], empty: Any = None) -> Any:
        """이 단계에서 한 번만 하는 일(주로 AI). 다시 불려도 처음 답을 쓴다.

        답을 받지 못하면 멈춘다(NoAnswerError). 다시 해도 안 되어 사람이 '확인 없이 계속'을 골랐을 때만
        empty 로 이어 가고, 무엇을 확인하지 못했는지 남긴다.
        """
        memo = self.draft["memo"]
        if key not in memo:
            agent, began = self.runner.agent, time.monotonic()
            agent._clock.step = self.spec["old"]
            self.runner.busy = {"since": time.time(), "say": self.spec["say"]}
            self.runner.notify_change()
            try:
                memo[key] = {"value": await make()}
            except asyncio.CancelledError:
                self.runner.busy = None
                raise
            except Exception as e:  # noqa: BLE001 — 어떤 오류든 확인을 마치지 못한 것이다
                agent.logger.warning("step_ai_failed", step=self.spec["id"], error=f"{type(e).__name__}"[:80])
                self.runner.busy = None
                if key not in self.draft.get("go_without", ()):
                    failed = self.draft.get("failed") or {}
                    times = failed["times"] + 1 if failed.get("key") == key else 1
                    self.draft["failed"] = {"key": key, "times": times}
                    raise NoAnswerError(key) from e
                memo[key] = {"value": empty, "missed": "AI 의 답을 받지 못해, 사람이 이 확인 없이 계속하기로 했습니다."}
            self.runner.busy = None
            memo[key]["sec"] = round(time.monotonic() - began, 1)
            if (self.draft.get("failed") or {}).get("key") == key:
                del self.draft["failed"]  # 막혔던 것이 풀렸다
            self.runner.keep_draft()
        if memo[key].get("missed"):
            self.not_seen(memo[key]["missed"])
        return memo[key]["value"]

    def was_missed(self, key: str) -> bool:
        """답을 받지 못해 사람이 이 확인 없이 가기로 한 것인지. 그렇다면 다시 묻지 않는다."""
        return bool((self.draft["memo"].get(key) or {}).get("missed"))

    async def ask_ai(
        self,
        key: str,
        task: str,
        tokens: int,
        report: dict[str, Any] | None = None,
        names: Sequence[str] = (),
        *,
        must: str = "",
    ) -> dict[str, Any]:
        """표 설명과 함께 AI 에게 묻는다(JSON 으로 답한다).

        names: '1) 이름' 으로 늘어놓은 목록의 이름. 표 설명에도 열이 차례로 적혀 있어 번호로 답하면 그쪽 차례로 센다.
        답을 이름으로 받아, 돌려줄 때 이 목록의 번호로 바꾼다. 빠뜨린 이름은 다시 묻는다.
        must: 답에 꼭 있어야 하는 칸. 없으면 답하지 않은 것이라 한 번 더 묻는다(null 은 '모름'이라는 답이다).
        """
        out, left = await self._ask_until_complete(key, task, tokens, report, names, must)
        if left and not self.was_missed(key):  # 답을 못 받은 까닭은 이미 적었다
            self.not_seen(f"{', '.join(left)}. 다시 물어도 답이 없었음" if names else "다시 물어도 답이 없었음")
        return out

    async def _ask_until_complete(
        self, key: str, task: str, tokens: int, report: dict[str, Any] | None, names: Sequence[str], must: str
    ) -> tuple[dict[str, Any], list[str]]:
        """(답, 끝내 답하지 않은 것)."""
        now = report or self.get_report()
        others = [str(c["name"]) for c in now.get("columns") or []]

        async def ask_once(key: str, task: str, tokens: int, count: int = 1) -> dict[str, Any]:
            text = add_table_text(describe_table(now, self.get_masker(), self.get_person_notes().text), task)

            async def get_answer() -> dict[str, Any]:
                try:
                    return await self.runner.agent._ask_model(JUDGE_RULES, text, tokens)
                except UnreadableAnswerError:
                    if count == 1:
                        raise
                    return {}  # 여럿을 물었으면 나눠서 다시 묻는다

            said = await self.run_once(key, get_answer, {})
            return said if isinstance(said, dict) else {}

        if not names:
            out = await ask_once(key, task, tokens)
            if must and must not in out and not self.was_missed(key):
                out = await ask_once(f"{key}:again", f'{task}\n답에는 "{must}" 를 꼭 적습니다.', tokens)
            return out, [must] if must and must not in out else []
        each = sum(4 + len(n) for n in names)
        out = _convert_names_to_numbers(
            await ask_once(key, _replace_numbers_with_names(task, names), tokens + each, len(names)), names, others
        )
        # 목록에서 빠뜨린 것은 그것만 모아 다시 묻고, 그래도 빠뜨리면 하나씩 묻는다
        for together in () if self.was_missed(key) else (True, False):
            left = [n for i, n in enumerate(names, 1) if str(i) not in out]
            half = len(left) // 2 if len(left) == len(names) else 0  # 하나도 못 읽은 목록을 그대로 묻지 않는다
            groups = [left[:half], left[half:]] if together else [[n] for n in left]
            for part in filter(None, groups):
                again = f"{key}:left:{digest_of(part)[:12]}" + ("" if together else ":one")
                said = await ask_once(
                    again,
                    _replace_numbers_with_names(_keep_listed_items(task, names, part), part),
                    tokens + each,
                    len(part),
                )
                some = _convert_names_to_numbers(said, part, others)
                out.update({str(names.index(part[int(i) - 1]) + 1): v for i, v in some.items() if i.isdigit()})
        return out, [n for i, n in enumerate(names, 1) if str(i) not in out]

    # ---- 자료와 진단 -------------------------------------------------------
    def get_table(self) -> tuple[pd.DataFrame, dict[str, Any]]:
        return self.runner.open_table(self.state)

    def get_person_notes(self) -> PersonNotes:
        """사람이 실제로 적은 것만. 1단계가 정한 것이나 '분석해 주세요' 는 실마리가 아니다."""
        goal = self.state.get("goal", "")
        return PersonNotes(self.state.get("about", ""), goal if is_goal_text(goal) else "", 1)

    def get_masker(self) -> Masker:
        return Masker(self.get_report()["pii"])

    def get_known_meanings(self) -> dict[str, Any] | None:
        """파악한 열의 뜻 — 사람이 아니라고 한 짐작은 지운다."""
        base = self.state.get("understood")
        if not base:
            return None
        wrong = self.state.get("not_so") or {}
        base = {
            **base,
            "columns": {c: make_unknown_meaning("") if c in wrong else k for c, k in base["columns"].items()},
        }
        told = self.state.get("about") or ""
        if told or self.state.get("about_wrong"):  # 사람의 말이 AI 의 짐작을 대신한다. 옛 짐작의 분야도 함께 버린다
            reread = base["about"] if told and base["about"].get("told") == told else {}
            base["about"] = {**reread, "what": told}
        known = apply_person_answers(base, self.state.get("answers") or {})
        for c, k in known["columns"].items():
            if k.get("basis") == "person" and c in (self.state.get("together") or {}):
                known["columns"][c] = {**k, "together": True, "state": "guess"}
        for c, k in (self.state.get("codes") or {}).items():  # 값의 뜻은 열의 뜻과 따로 확인한다
            if c in known["columns"]:
                known["columns"][c] = {**known["columns"][c], "codes": k["means"], "codes_by": k["by"]}
        return known

    def get_report(self, **more: Any) -> dict[str, Any]:
        """지금까지 정한 것만으로 한 진단. 같은 결정이면 다시 계산하지 않는다."""
        if self._held is not None and not more:
            return self._held
        return self.runner.judge_table({**self.state, **more}, self.at >= INDEX["target"], self.get_known_meanings())

    # ---- 진단이 만든 질문 ----------------------------------------------------
    def list_open_questions(self) -> list[dict[str, Any]]:
        """지금 단계까지에 속한, 꼭 답해야 하는데 답이 없는 질문. 지난 단계에 늦게 생긴 것도 들어간다."""
        left = {**(self.state.get("unsettled") or {}), **(self.state.get("later") or {})}
        return [
            say_easily(q)
            for q in self.get_report()["questions"]
            if q["answer"] is None
            and q["id"] not in left
            and q["id"] not in NEVER_SHOWN
            and INDEX[find_substep_of_question(q)] <= self.at
            and (
                q["blocking"]
                or q["id"] in ALWAYS_ASK
                or self.draft["ask_all"]
                and find_substep_of_question(q) == self.spec["id"]
            )
        ]

    async def settle_questions(self, only: str = "") -> bool:
        """진단이 만든 질문을 모두 묻고 답을 적용한다. 새 질문이 없을 때까지. 다 정해졌으면 참.

        only: 뒤의 질문이 그 답에 달려 있어 먼저 물을 질문 하나.
        """
        applied: set[str] = set()
        own = list(self.asks)  # 이 단계가 따로 물은 것
        for _ in range(100):
            self.asks = list(own)
            self._leave_for_next_stage()
            questions = [q for q in self.list_open_questions() if only in ("", q["id"])]
            if not questions:
                if not self.asks:
                    self.stop_if_unfit()
                return not self.asks
            await self._add_ai_guesses(questions)
            fresh = False
            with self.hold_report():
                for q in questions:
                    chosen = (self.state.get("answers") or {}).get("sheet")
                    if q["id"] == "sheet" and (chosen or self.spec["id"] != "file"):
                        raise StopDiagnosisError(q["why"])  # 고른 표로는 분석할 수 없다. 뒤 단계에서 표를 바꾸지 않는다
                    answer = self.ask_person(self._convert_to_ask(q))
                    if answer is None:
                        continue
                    fresh = True
                    if q["id"] in applied:  # 답을 적용했는데도 진단이 받지 않는다 — 정하지 못한 것으로 드러낸다
                        self.save_decision(unsettled={q["id"]: q["title"]})
                    else:
                        applied.add(q["id"])
                        self.apply_answer(q, answer)
            if not fresh:
                self._gather_meanings()
                return False
        raise RuntimeError("질문이 끝나지 않습니다.")

    def _gather_meanings(self) -> None:
        """짐작이 있는 열의 뜻을 여럿 물어야 하면, 값의 생김새와 함께 몇 개씩 한 장에 모은다. 틀린 것만 고치면 된다.

        답은 열마다 따로 받은 것과 똑같이 적는다(split_sheet_answers).
        """
        each = [a for a in self.asks if a["kind"] == "meaning" and a["id"].startswith("meaning:") and a["suggest"]]
        each = [a for a in each if not a["options"] and not a.get("earlier") and a["chart"]]
        if len(each) < MANY_MEANINGS:
            return
        size = math.ceil(len(each) / math.ceil(len(each) / MEANINGS_AT_ONCE))
        sheets = []
        for i in range(0, len(each), size):
            part = {a["id"].partition(":")[2]: a for a in each[i : i + size]}
            read = {c: a["suggest"] for c, a in part.items()}
            sheets.append(
                {
                    **next(iter(part.values())),
                    "id": "meanings:" + digest_of(read)[:12],
                    "kind": "codes",
                    "title": f"열 {len(read)}개의 뜻을 이렇게 읽었습니다. 틀린 것이 있으면 고쳐 주세요.",
                    "guess": "카드마다 적은 뜻이 모두 맞습니다",
                    "suggest": read,
                    "codes": list(read),
                    "fill": read,
                    "why": "이름과 값만 보고는 확실하지 않은 열입니다. 뜻을 모르는 열은 칸을 비워 주세요.",
                    "chart": {
                        "type": "cards",
                        "title": "",
                        "cards": [{**card, "say": read[c]} for c, a in part.items() for card in a["chart"]["cards"]],
                    },
                    "effects": {
                        "yes": "적힌 뜻을 모두 확인한 뜻으로 뒤 단계에 넘깁니다.",
                        "unknown": "AI 짐작으로 쓰되 모두 '추정'으로 적습니다.",
                    },
                }
            )
        gone = {a["id"] for a in each}
        self.asks = [*sheets, *(a for a in self.asks if a["id"] not in gone)]

    def _get_untouched_answer(self, q: dict[str, Any]) -> str | None:
        """어떻게 다룰지를 묻는 질문이면 표를 건드리지 않는 답. 맞힐 값의 단위가 섞인 것은 물어야 한다."""
        if (
            q["answer"] is not None
            or INDEX[find_substep_of_question(q)] > self.at
            or q["id"] in (self.state.get("later") or {})
        ):
            return None
        if q["id"] == f"unit:{self.state.get('target')}":
            return None
        if q["id"] in ("rare", "target_many"):
            return LATER
        offered = [o["value"] for o in q["options"]]
        return next((v for v in LEFT_FOR_LATER.get(q["id"].partition(":")[0], ()) if v in offered), None)

    def _leave_for_next_stage(self) -> None:
        """어떻게 다룰지를 묻는 것은 묻지 않는다. 있다는 사실만 적고 진단을 이어 간다."""
        while found := [(q, v) for q in self.get_report()["questions"] if (v := self._get_untouched_answer(q))]:
            q, pick = found[0]
            easy = say_easily(q)
            self.save_decision(answers={q["id"]: pick}, later={q["id"]: easy["title"]})
            self.add_check(easy["title"], f"{easy['why']} 2단계에서 살펴봅니다.", WARN)

    def stop_if_unfit(self) -> None:
        """분석할 수 없다고 정해졌으면 뒤 단계로 가지 않고 여기서 끝낸다."""
        report = self.get_report()
        if report["verdict"]["level"] == "reject":
            raise StopDiagnosisError(" / ".join(report["verdict"]["reasons"][:2]))
        if report["stopped_by_answer"]:
            raise StopDiagnosisError(" / ".join(report["stops"][:2]))

    async def _add_ai_guesses(self, questions: list[dict[str, Any]]) -> None:
        """질문마다 AI 의 짐작을 붙인다. AI 는 짐작만 하고 닫지 않는다."""
        need = [
            q
            for q in questions
            if q["id"] not in self.hints
            and q["id"] not in self.draft["answers"]
            and q["kind"] == "single"
            and len(q["options"]) > 1
            and not q["id"].startswith("pii:")  # 가린 값이라 AI 가 보지 못했다. 근거 없이 권하지 않는다
        ]
        if not need:
            return
        # 맞힐 열의 뜻을 이미 안다 — 종류인지 크기인지는 그 뜻을 따르고 다시 짐작하지 않는다
        kind = ((self.get_known_meanings() or {"columns": {}})["columns"].get(self.state.get("target")) or {}).get(
            "type"
        )
        meant = {"category": "classification", "yesno": "classification", "id": "classification"}
        meant |= {"amount": "regression", "count": "regression"}
        for q in need:
            if q["id"] == "target_kind" and meant.get(kind) in [o["value"] for o in q["options"]]:
                self.hints[q["id"]] = {"value": meant[kind], "why": "확인한 열의 뜻을 따랐습니다."}
            column = q["id"].removeprefix("code:").rpartition("=")[0]
            if (
                self._describe_zero_rows(q) and self.get_table()[0][column].isna().any()
            ):  # 없는 값은 이미 빈칸으로 따로 적었다
                self.hints[q["id"]] = {"value": "real", "why": "빈칸이 따로 있고, 0 은 정해진 종류의 줄에만 있습니다."}
            if q["id"].startswith("range:") and "written" in [o["value"] for o in q["options"]]:
                self.hints[q["id"]] = {"value": "written", "why": "나머지 값과 견주어 본 것입니다."}
            if q["id"].startswith("entity:") and self._is_target_same_per_number(q["id"].partition(":")[2]):
                self.hints[q["id"]] = {"value": "same", "why": "한 대상을 여러 줄에 적은 모습입니다."}
        # 뜻부터 확실하지 않은 열의 값을 '그 뜻으로는 있을 수 없다'며 잘못 적힌 값이라고 권하지 않는다
        shaky = {f"range:{c}=meaning" for c in self.list_guessed_columns()}
        # 0 이 정해진 종류의 줄에만 있으면(버린 물건의 판 값 0) 진짜 0 일 수도, 적지 않은 것일 수도 있다. 사실만 보인다
        shaky |= {q["id"] for q in need if self._describe_zero_rows(q)}
        need = [q for q in need if q["id"] not in self.hints and q["id"] not in shaky]
        if not need:
            return
        lines = []
        for n, q in enumerate(need, 1):
            options = " / ".join(f"{i}) {o['label']}" for i, o in enumerate(q["options"], 1) if o["value"] != UNKNOWN)
            lines.append(f"[질문 {n}] {q['title']}\n{q['why'][:400]}{self._describe_zero_rows(q)}\n보기: {options}")
        task = (
            "[할 일] 질문마다 자료를 올린 사람이 고를 가능성이 가장 높은 보기 하나를 짐작합니다. "
            "까닭은 한 문장으로 짧게 적습니다.\n\n"
            + "\n\n".join(lines)
            + '\n\n답: {"1": {"pick": 보기 번호, "why": "까닭"}, …}'
        )
        key = "guess:" + digest_of([q["id"] for q in need])[:12]
        said = await self.ask_ai(key, task, 70 * len(need) + 80)
        for n, q in enumerate(need, 1):
            one = said.get(str(n))
            pick = one.get("pick") if isinstance(one, dict) else one
            pick = int(pick) if str(pick).strip().isdigit() else 0
            if 0 < pick <= len(q["options"]) and q["options"][pick - 1]["value"] != UNKNOWN:
                why = str(one.get("why") or "")[:200] if isinstance(one, dict) else ""
                value = q["options"][pick - 1]["value"]
                if not self._is_stopping_answer(q["id"], value) and not self._is_only_a_name(q["id"], value):
                    self.hints[q["id"]] = {"value": value, "why": why}

    def _is_stopping_answer(self, qid: str, value: Any) -> bool:
        """이 답이면 분석이 끝나는지. 분석할 수 있는 표는 첫 단계에서 가렸으니, 그 뒤에 멈추는 답은 권하지 않는다."""
        if self.at == 0:
            return False
        answers = {**(self.state.get("answers") or {}), qid: value}
        return bool(self.get_report(answers=answers)["stopped_by_answer"])

    def list_guessed_columns(self) -> set[str]:
        """뜻을 짐작으로만 아는 열. 여럿을 한 번에 '맞다'고 하신 열도 틀린 뜻이 섞이기 쉽다."""
        known = (self.get_known_meanings() or {"columns": {}})["columns"]
        return {c for c, k in known.items() if k.get("together") or k.get("open", k.get("state") != "sure")}

    def _is_target_same_per_number(self, name: str) -> bool:
        """같은 번호의 줄끼리 맞힐 값이 늘 같은지(우연이 아니게). 묶어 부르는 이름이라면 결과가 섞여 있기 쉽다."""
        df, target = self.get_table()[0], self.state.get("target")
        if target not in df.columns or name not in df.columns or name == target:
            return False
        rows = df[df[name].notna() & df[target].notna()]
        return has_one_answer_each(rows[name], rows[target], int(rows[name].nunique()))

    def _is_only_a_name(self, qid: str, value: Any) -> bool:
        """몇 가지뿐이고 함께 정해지는 값도 없는 번호(물때 번호 1~15)를 '하나하나를 가리킨다'고 권하려는지.

        배 번호라면 배 길이처럼 번호마다 늘 같은 값이 있다. 그런 근거 없이 이름의 '번호'만 보고 권하지 않는다.
        """
        name = qid.partition(":")[2]
        df = self.get_table()[0]
        if not qid.startswith("entity:") or value != "same" or name not in df:
            return False
        if explain_written_form(df[name]):  # '20-kov-2023' 처럼 때를 적었거나 여러 값을 이어 적은 것이다
            return True
        if df[name].nunique() > FEW_THINGS:
            return False
        others = [c for c in df.columns if c != name and df[c].nunique() > 2]
        return not any((df.groupby(name)[c].nunique() <= 1).all() for c in others)

    def _describe_same_result(self, q: dict[str, Any]) -> str:
        """같은 번호의 줄끼리 맞힐 값이 늘 같으면 그 사실. 짐작이 왜 그런지, 답이 계산과 어긋나는지 볼 수 있게 한다."""
        name = q["id"].partition(":")[2]
        if not q["id"].startswith("entity:") or not self._is_target_same_per_number(name):
            return ""
        return f" 표에서는 '{name}' 이(가) 같은 줄끼리 '{self.state.get('target')}' 도 늘 같습니다."

    def _describe_zero_rows(self, q: dict[str, Any]) -> str:
        """0 이 어떤 줄에 적혔는지 — 다른 열의 종류가 0 을 그대로 가르면(탈락이면 지급액 0) 그 사실을 함께 보인다."""
        column, _, value = q["id"].removeprefix("code:").rpartition("=")
        if not q["id"].startswith("code:") or value != "0":
            return ""
        df, hidden = self.get_table()[0], self.get_report()["pii"]
        if column not in df.columns:
            return ""
        found = [
            x
            for x in find_pile_splitters(df, column, 0, [c for c in df.columns if c not in hidden])
            if x["by"] == "kinds"
        ]
        return "".join(
            f" '{x['column']}' 이(가) {', '.join(x['at'][:3])} 인 줄이 거의 그대로 0 입니다." for x in found[:1]
        )

    def _explain_why_unclear(self, column: str, looks: str) -> str:
        """뜻을 묻는 까닭. 짐작이 값과 어긋난 열은 무엇이 어긋났는지를 먼저 말한다."""
        if any(c["name"] == column and c["kind"] == "date" for c in self.get_report()["columns"]):
            looks = re.sub(r"글자(?= [\d,]+가지 · 예:)", "날짜", looks)
        known = ((self.state.get("understood") or {}).get("columns") or {}).get(column) or {}
        return f"{known['doubt']} {looks.removeprefix(PUZZLED)}" if known.get("doubt") else looks

    def _convert_to_ask(self, q: dict[str, Any]) -> Ask:
        """진단의 질문을 네 / 아니요 / 모름 / 직접 입력으로 답할 수 있는 카드로."""
        home = find_substep_of_question(q)
        hint = self.hints.get(q["id"]) or {}
        base = {
            "id": q["id"],
            "title": q["title"],
            "why": q["reason"]
            if q["group"] == "meaning"
            else q["why"] + self._describe_zero_rows(q) + self._describe_same_result(q),
            "column": q.get("column") or "",
        }
        told = ((self.get_table()[1].get("described") or {}).get("columns") or {}).get(base["column"])
        if told and q["group"] != "meaning":  # 자료를 만든 사람이 적은 말을 두고 짐작으로 묻지 않는다
            base["why"] = f"{base['why']} 올린 설명표에는 '{mask_text(told)}'(이)라고 적혀 있습니다.".strip()
        if home != self.spec["id"]:
            base["from"] = (
                f"{INDEX[home] + 1}번 '{STEPS[INDEX[home]]['name']}' 단계에서 볼 것이 지금 새로 드러났습니다."
            )
        if q["kind"] == "text":
            guess = q["options"][0]["value"] if q["options"] else ""
            if q["group"] == "meaning" and guess:  # 짐작은 카드가 따로 보인다 — 같은 말을 두 번 적지 않는다
                base.update(
                    title=f"'{q['column']}' 은(는) 무슨 뜻인가요?",
                    why=q["reason"].partition("맞습니까? · ")[2] or q["reason"],
                )
            if q["group"] == "meaning":
                base["why"] = self._explain_why_unclear(q["column"], base["why"])
            return {
                **base,
                "kind": "meaning",
                "suggest": guess or None,
                "guess": guess,
                "options": q["options"] if len(q["options"]) > 1 else [],
                "effects": {
                    "yes": "이 뜻으로 뒤 단계에 넘깁니다.",
                    "no": "이 짐작은 쓰지 않고, 뜻을 모르는 열로 넘깁니다.",
                    "unknown": "AI 짐작으로 쓰되 '추정'으로 적습니다." if guess else "뜻을 모르는 채로 넘깁니다.",
                },
            }
        labels = {str(o["value"]): o["label"] for o in q["options"]}
        suggest = hint.get("value", q["default"] if q["default"] not in (None, []) else None)
        if q["id"].startswith("future:"):  # 예정일인지 잘못 적은 것인지는 표에 없다. AI 가 고른 답을 권하지 않는다
            suggest = None
        shown = (
            ", ".join(labels.get(str(v), str(v)) for v in suggest)
            if isinstance(suggest, list)
            else labels.get(str(suggest), "")
        )
        picked, _ = self._choose_for_unknown(q, suggest)
        unknown_does = (
            labels.get(str(picked), "")
            if picked is not None and not isinstance(picked, list)
            else shown
            if picked
            else ""
        ) or "정하지 못한 채로 두고 '확인 못 함'으로 적습니다."
        if q["id"].startswith("combine:"):
            unknown_does = (
                "AI 짐작대로 옆으로 합치고 '추정'으로 적습니다. 줄 수는 그대로입니다."
                if suggest == "join"
                else "합치지 않습니다. 이어지는 열이 있으면 연결만 적어 둡니다."
            )
        return {
            **base,
            "kind": "multi" if q["kind"] == "multi" else "single",
            "options": q["options"],
            "suggest": suggest,
            "guess": shown,
            "ai_why": hint.get("why", ""),
            "effects": {"yes": shown and f"{shown} (표는 바꾸지 않고 이렇게 적습니다)", "unknown": unknown_does},
        }

    def _choose_for_unknown(self, q: dict[str, Any], suggest: Any) -> tuple[Any, str]:
        """모름이면 어떤 답으로 가나. (답, 그 답을 적을 곳 answers | decided).

        '모름'은 AI 판단으로 이어 가라는 뜻이라, 분석을 끝내는 답으로는 가지 않는다.
        """
        values = [o["value"] for o in q["options"]]
        if q["kind"] == "multi":  # 고르지 않은 열이 조용히 통과하지 않게, 짐작이 있을 때만 그대로 간다
            return (suggest, "decided") if suggest else (None, "")
        if UNKNOWN in values and not q.get("unknown_stops"):
            return UNKNOWN, "answers"
        likely = [suggest] if suggest is not None and suggest not in q["changes"] else []
        likely += [q["safe"]] if q["safe"] not in (None, UNKNOWN) else []
        if q["blocking"]:  # 짐작도 안전한 답도 없으면, 표를 바꾸지 않는 보기 가운데 분석이 이어지는 첫 답
            likely += [v for v in values if v != UNKNOWN and v not in q["changes"]]
        pick = next((v for v in dict.fromkeys(likely) if not self._is_stopping_answer(q["id"], v)), None)
        return (None, "") if pick is None else (pick, "decided")

    def apply_answer(self, q: dict[str, Any], answer: Answer) -> None:
        """사람의 답을 진단이 읽는 모양으로 적는다."""
        qid, how, value = q["id"], answer["how"], answer.get("value")
        if q["kind"] == "text":
            column = qid.partition(":")[2]
            if how != "unknown" and value:
                self.save_decision(answers={qid: value}, **({"together": {column: True}} if answer.get("bulk") else {}))
            else:
                self.save_decision(answers={qid: ""}, **({"not_so": {column: True}} if how == "no" and column else {}))
            if qid == "about_data" and how != "unknown":
                self.save_decision(about=value or "", about_wrong=not value)
            return
        if how != "unknown":
            self.save_decision(answers={qid: value})
            if qid.startswith("entity:") and value == "same":
                self.save_decision(watch={qid: f"같은 '{qid.partition(':')[2]}' 이(가) 여러 줄에 나옴"})
            elif fact := self._describe_same_result(q):  # 답은 그대로 따르되, 계산과 어긋난 것은 적어서 넘긴다
                name = qid.partition(":")[2]
                text = f"{fact.strip()} 나눠 평가할 때 한쪽의 답이 다른 쪽에 드러날 수 있음"
                self.save_decision(
                    relations={f"same_result:{name}": {"columns": [name, self.state["target"]], "text": text}}
                )
                self.add_check(f"{name} 이(가) 같은 줄의 결과", text, WARN)
            return
        picked, place = self._choose_for_unknown(q, value)
        if qid.startswith("combine:") and value == "join":  # 짝이 거의 다 맞을 때만 짐작이 '합치기'다. 줄은 늘지 않는다
            picked, place = "join", "answers"
        if place == "answers":
            self.save_decision(answers={qid: picked})
        elif place:
            how = "AI 짐작으로" if picked == value else "분석이 이어지는 답으로 두고"
            self.save_decision(decided={qid: {"value": picked, "why": f"모름이라고 하셔서 {how} 진행했습니다."}})
        else:
            self.save_decision(unsettled={qid: q["title"]})
        self.save_decision(unknowns={qid: q["title"]})

    # ---- 찾은 것 -------------------------------------------------------------
    def show_findings(self, skip: tuple[str, ...] = (), told: Collection[str] = ()) -> None:
        """이 단계에 속한 것 가운데 진단이 찾은 것과, 묻지 않고 기본값으로 둔 것. told: 이미 까닭을 적은 열."""
        report = self.get_report()
        for f in report["findings"]:
            if find_substep_of_finding(f, find_step_of_finding) == self.spec["id"] and f["code"] not in skip:
                if f["code"] == "censoring" and self.state.get("not_yet"):
                    continue  # 아직 결과를 적지 않은 줄이 어디서부터인지 이미 안다
                if f["code"] in SAID_WITH_COLUMN and f["columns"] and f["columns"][0] in told:
                    continue
                self.add_check(
                    f"찾은 것{': ' + ', '.join(f['columns'][:2]) if f['columns'] else ''}",
                    f["text"],
                    WARN if needs_attention(f) else OK,
                )
                if f["level"] == "info" and needs_attention(f):  # 판정과 2단계까지 글이 가야 한다
                    self.save_decision(
                        relations={f"found:{f['code']}:{','.join(f['columns'][:2])}": convert_to_relation(f)}
                    )
        for q in map(say_easily, report["questions"]):
            if q["id"] in {*skip, *NEVER_SHOWN, *(self.state.get("later") or {})}:
                continue
            if q["answer"] is None and not q["blocking"] and find_substep_of_question(q) == self.spec["id"]:
                label = next((o["label"] for o in q["options"] if o["value"] == q["default"]), "") or q["assumed"]
                if label and q["id"] not in {a["id"] for a in self.asks}:
                    if q["default"] == UNKNOWN:
                        self.add_check(q["title"], "묻지 않았고, 확인하지 못함", UNSEEN, NOBODY)
                    else:
                        self.add_check(q["title"], f"{label} (묻지 않고 이렇게 보았습니다)", GUESS)


def _keep_listed_items(task: str, names: Sequence[str], keep: Sequence[str]) -> str:
    """목록 가운데 keep 만 남기고 1번부터 다시 매긴 글. '번호) 이름' 으로 시작하는 줄만 바꾼다."""
    out = []
    for line in task.split("\n"):
        old = next((f"{i}) {n}" for i, n in enumerate(names, 1) if line.startswith(f"{i}) {n}")), None)
        name = old.partition(") ")[2] if old else None
        if name is None:
            out.append(line)
        elif name in keep:
            out.append(f"{list(keep).index(name) + 1}) {name}{line[len(old or '') :]}")
    return "\n".join(out)


def _replace_numbers_with_names(task: str, names: Sequence[str]) -> str:
    """답의 예시에 적힌 번호를 이름으로 바꾼다."""
    task = fit_example(task, len(names))
    shown = dict(zip("12", names, strict=False))  # '2' 라는 열도 있어 한 번에 바꾼다
    task = re.sub(r'"([12])": ', lambda m: f"{json.dumps(shown.get(m[1], m[1]), ensure_ascii=False)}: ", task)
    return f"{task}\n답의 열쇠는 번호가 아니라 이 목록에 적힌 이름 그대로 씁니다. 목록에 없는 열은 답하지 않습니다."


def find_matching_name(said: Any, names: Sequence[str], others: Sequence[str] = ()) -> str | None:
    """AI 가 적은 말이 목록의 어느 이름인지. 꼭 같은 이름이 먼저이고, 확실하지 않으면 None — 비슷하다고 붙이지 않는다.

    others: 표의 모든 열. 목록에 없는 다른 열을 말한 것을 목록의 열로 읽지 않는다.
    """
    said = str(said).strip()
    bare = re.sub(r"^\d+\) ", "", said)
    for word in (said, bare):
        if word in names:
            return word
        if hit := [n for n in names if n.strip() == word]:
            return hit[0] if len(hit) == 1 else None
        if word in others:
            return None
    # '이름 (뜻)' 으로 옮겨 적었다. 이름에도 괄호가 있을 수 있어 가장 긴 이름을 고른다
    if hit := [n for n in (*names, *others) if n.strip() and bare.startswith(f"{n.strip()} (")]:
        best = max(hit, key=len)
        return best if best in names else None
    hit = [n for n in names if _normalize_name(n) and _normalize_name(n) == _normalize_name(bare)]
    return hit[0] if len(hit) == 1 else None


def _normalize_name(name: str) -> str:
    """띄어쓰기·따옴표·대소문자만 다르게 옮겨 적은 이름을 같게 본다."""
    return re.sub(r"[\s'\"`]", "", re.sub(r"^\d+\) ", "", name)).casefold()


def _convert_names_to_numbers(said: dict[str, Any], names: Sequence[str], others: Sequence[str] = ()) -> dict[str, Any]:
    """이름으로 받은 답을 목록의 번호로. 번호로 답했으면 목록보다 길지 않을 때만 믿는다."""
    names, out = [str(n) for n in names], {}
    keys = [str(k).strip() for k in said]
    if keys == [f"{n}" for n in range(1, len(names) + 1)] and not set(keys) <= set(names):
        return dict(zip(keys, said.values(), strict=True))  # 값이 0·1·2 인데 1·2·3 으로 답했다. 이름이 아니라 번호다
    for k, v in said.items():
        if (name := find_matching_name(k, names, others)) is not None:
            n = str(names.index(name) + 1)
            if n not in out or str(k).strip() == name.strip():  # 같은 열에 두 번 답했으면 이름을 그대로 적은 쪽
                out[n] = v
    if out:
        return out
    if said and all(str(k).isdigit() for k in said):
        return said if {int(k) for k in said} <= set(range(1, len(names) + 1)) else {}  # 다른 목록의 번호다
    # 하나만 물으면 이름을 빼고 답하기도 한다. 다른 열의 이름으로 답한 것은 이 열의 답이 아니다
    return {"1": said} if len(names) == 1 and said and not {str(k).strip() for k in said} & set(others) else {}
