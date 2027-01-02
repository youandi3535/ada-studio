"""1단계를 세부 단계 하나씩 처리하는 진행기 — 보고, 묻고, 답을 적용하고, 저장한 뒤에만 다음으로 간다.

세부 단계는 ``substep_tasks`` 의 함수 하나다. 함수는 답이 올 때마다 **처음부터 다시** 불린다. 오래 걸리는 AI 의 답은
``SubstepWork.run_once`` 가 기억하므로 다시 묻지 않는다.
답하지 않은 질문이 남아 있으면 기다리고, 없으면 기록을 저장한다.
다음 단계가 아는 것은 저장한 기록들을 차례로 합친 것(``merge_records``)뿐이다.
화면에만 있거나 메모리에만 있는 결정은 없다.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

import pandas as pd

from ada.core.stage_records import digest_of
from ada.core.substep_records import SubstepRecords
from ada.security.pii_masking import mask_text
from agents.data_diagnosis.ai_report import report_understanding, understanding_text
from agents.data_diagnosis.final_check import confirm_fixes, keep_fix, make_meaning_fix, retire_fixes, start_with_fixes
from agents.data_diagnosis.substep_review import (
    describe_review,
    mark_question,
    remember_questions,
    waits_for_review,
)
from agents.data_diagnosis.substep_work import (
    HOWS,
    NO_ANSWER,
    Answer,
    Ask,
    NoAnswerError,
    ReturnToSubstepError,
    StopDiagnosisError,
    SubstepWork,
    WrongAnswerError,
)
from agents.data_diagnosis.table_prompts import JUDGE_RULES
from agents.data_diagnosis.time_plan import Clock
from agents.data_diagnosis.used_code import CODE
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table
from pipelines.tabular_ml.diagnosis.diagnosis_report import NOTHING, UNKNOWN
from pipelines.tabular_ml.diagnosis.substep_list import STEPS
from pipelines.tabular_ml.diagnosis.target_questions import NO_TARGET
from tools.person_notes import PersonNotes
from tools.table_combine import base_of, combine_name, recipe_from
from tools.table_reader import TableReadError, read_table

READS_NOTES = {"file": ("about", "goal"), "meaning": ("about",), "purpose": ("goal",)}  # 사람이 적은 글을 쓰는 단계

# '이 쪽은 모두 네' 로 한꺼번에 답하지 않는 질문 — 틀리면 뒤의 결과가 통째로 달라진다
ANSWERED_ALONE = ("meaning", "short_names:", "target", "goal", "topic", "combine:", "stacked", "future_cols", "leak:")


class SubstepRunner:
    """작업 하나의 1단계 전체."""

    def __init__(
        self,
        agent: Any,
        records: SubstepRecords,
        body: bytes,
        file_name: str,
        tasks: dict[str, Callable[[SubstepWork], Awaitable[None]]],
        *,
        goal: str = "",
        today: str = "",
        on_change: Callable[[], None] | None = None,
        look_deep: bool = False,
        read_notes: Callable[[], PersonNotes] = PersonNotes,
    ) -> None:
        self.agent, self.records, self.body, self.file_name, self.tasks = agent, records, body, file_name, tasks
        self.look_deep = look_deep  # 숨은 이상한 값을 AI 로 깊게 찾는 일. 1단계는 하지 않고 2단계에 넘긴다
        kept = records.kept  # 날이 바뀌거나 프로그램을 다시 켜도 처음 시작한 날과 목적으로 본다
        self.today = kept.setdefault("today", today)
        self.goal = kept.setdefault("goal", goal)
        self.read_notes = read_notes  # 분석하는 동안 사람이 적은 글을 가져온다
        self.heard_version = 0  # 마지막으로 살펴본 글의 번호. 화면이 그 뒤에 적은 글이 있는지 견준다
        self.fmt = file_name.rsplit(".", 1)[-1].lower()
        self.busy: dict[str, Any] | None = None
        self.now: SubstepWork | None = None
        self.stopped = ""
        self.no_answer = False  # AI 의 답을 받지 못해 멈췄다. 다시 시도할 수 있다
        self.replaced = 0  # 답을 고쳐 지금 기록에서 빠진 것의 수(파일은 남아 있다)
        self.version = time.time_ns() // 1_000_000  # 화면 값의 번호. 다시 켜도 겹치지 않게 시각부터 센다
        self._on_change = on_change
        self.cards: dict[Any, dict[str, Any]] = {}
        self._tables: dict[Any, tuple[pd.DataFrame, dict[str, Any]]] = {}
        self._reports: dict[str, dict[str, Any]] = {}
        self._memo: dict[Any, Any] = {}
        self._lock = asyncio.Lock()
        self.source = digest_of([file_name, len(body), body[:4096].hex(), body[-4096:].hex()])
        saved, same_code = records.waiting, kept.get("code") == CODE
        kept["code"] = CODE
        self.draft: dict[str, Any] = {}  # 처음에는 이어받을 시계가 없다
        self.draft = saved if self._is_draft_current(saved) else self._make_draft()
        if not same_code:  # 프로그램이 바뀌었다. 답은 두고, 옛 프로그램이 받은 AI 의 답만 버린다
            self.draft["memo"] = {}
        agent.past_answers.load_answers(self.draft)
        self._start_clock()

    # ---- 이어 가기 -------------------------------------------------------------
    def _is_draft_current(self, draft: Any) -> bool:
        return (
            isinstance(draft, dict)
            and draft.get("source") == self.source
            and draft.get("at") == len(self.records.done)
            and draft.get("based_on") == self._list_record_digests()
        )

    def _list_record_digests(self) -> list[str]:
        return [e["digest"] for e in self.records.done]

    def _make_draft(self, earlier: dict[str, Answer] | None = None, *, ask_all: bool = False) -> dict[str, Any]:
        return {
            "source": self.source,
            "at": len(self.records.done),
            "based_on": self._list_record_digests(),
            "answers": {},
            "memo": {},
            "earlier": earlier or {},
            "ask_all": ask_all,
            "seen_asks": {},  # 앞서 답한 질문의 지문. 똑같은 질문은 다시 묻지 않는다
            "ai_said": [],  # 이 단계에서 AI 에게 물은 것과 들은 답
            "ai_before": [],  # 다시 하는 단계들이 앞서 들은 답
            "clock": self.draft.get("clock"),
        }

    def _start_clock(self) -> None:
        self.agent._clock = Clock.resume_clock(self.draft["clock"])

    def keep_draft(self) -> None:
        self.draft["clock"] = self.agent._clock.save_clock()
        self.draft["ai_said"] = self.agent.past_answers.said
        self.records.save_progress(self.draft)

    def notify_change(self) -> None:
        self.version += 1
        if self._on_change:
            self._on_change()

    @property
    def finished(self) -> bool:
        return len(self.records.done) == len(STEPS)

    @property
    def asks(self) -> list[Ask]:
        """사람을 기다리는 질문. 아직 모으는 중인 질문은 보이지 않는다. 확인이 남았으면 주제도 묻지 않는다."""
        return self.now.asks if self.now and self.now.ready and not self.waits_for_review else []

    @property
    def waits_for_review(self) -> bool:
        """주제를 고르기 앞에서 사람의 확인을 기다리는지."""
        return not self.stopped and waits_for_review(self.records)

    # ---- 자료 ---------------------------------------------------------------------
    def open_table(self, state: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
        """지금까지의 답대로 연 표. 다른 파일을 잇기로 했으면 이은 표."""
        answers = state.get("answers") or {}
        sheet = answers.get("sheet") or ((state.get("decided") or {}).get("sheet") or {}).get("value")
        df, info = self._read_sheet(sheet)
        for _ in range(len(info.get("combine_offers") or [])):  # 이은 뒤에야 이을 길이 보이는 표가 있다
            recipe = recipe_from(base_of(info["sheet"]), info["combine_offers"], answers)
            if not (len(recipe["stack"]) > 1 or recipe["join"]) or combine_name(recipe) == info["sheet"]:
                break
            df, info = self._read_sheet(combine_name(recipe))
        return df, info

    def _read_sheet(self, sheet: str | None) -> tuple[pd.DataFrame, dict[str, Any]]:
        if sheet not in self._tables:
            df, info = read_table(self.body, self.fmt, sheet=sheet)
            self._tables[sheet] = df, {**info, "bytes": len(self.body)}
        return self._tables[sheet]

    def judge_table(self, s: dict[str, Any], from_target: bool, known: dict[str, Any] | None) -> dict[str, Any]:
        part = report_understanding(known) if known else None
        said = (part or {}).get("report") or {}
        answers = s.get("answers") or {}
        target = s.get("target") or NO_TARGET
        given = {
            "answers": answers,
            "decided": s.get("decided") or {},
            "target": target,
            "pii": s.get("pii") or {},
            "extra_questions": list((s.get("extra") or {}).values()),
            "understanding": understanding_text(said),
            "purpose": s.get("goal", ""),
            "analysis": "predict" if s.get("target") else "",
            "today": self.today,
            "unsure": said.get("unsure_columns") or [],
            "confirm": said.get("confirm_columns") or {},
            "guesses": said.get("column_meanings") or {},
            "id_like": said.get("id_like") or [],
            "unclear": s.get("unclear") or False,
            "ask_when": from_target,
            "target_later": target == NO_TARGET,
        }
        key = digest_of([given, (s.get("answers") or {}).get("sheet")])
        if key not in self._reports:
            df, info = self.open_table(s)
            report = diagnose_table(df, info, memo=self._memo, **given)
            report.update(agent=part, understood=known, notes={"goal": s.get("goal", ""), "about": s.get("about", "")})
            self._reports[key] = report
        return self._reports[key]

    # ---- 나아가기 --------------------------------------------------------------------
    async def run_until_blocked(self) -> None:
        """답이 필요하거나, 멈추거나, 다 마칠 때까지 간다."""
        async with self._lock:
            await self._run_substeps()

    async def _run_substeps(self) -> None:
        while not self.finished and not self.stopped:
            self._hear_notes()
            if self.waits_for_review:
                self.now = None
                self.keep_draft()
                self.notify_change()
                return
            step = self.now = SubstepWork(self, self.draft)
            step.save_decision(**self.draft.get("told", {}))
            start_with_fixes(step)
            self.notify_change()
            try:
                await self.tasks[step.spec["id"]](step)
            except ReturnToSubstepError as e:
                retire_fixes(self, e.answers or ())
                self.go_back(e.step, e.answers, ask_all=False, reuse=True)
                continue
            except (StopDiagnosisError, TableReadError) as e:  # 고른 표를 읽을 수 없는 것도 까닭을 말하고 끝낸다
                self.stopped, step.asks = str(e), []
                step.finish_substep(self.stopped, "여기서 멈춤")
            except NoAnswerError:
                self.stopped, self.no_answer, step.asks = NO_ANSWER, True, []
            if step.asks:
                step.ready = True
                self.keep_draft()
                self.notify_change()
                return
            if self.stopped:
                self.keep_draft()
                self.notify_change()
                return
            if self.waits_for_review:  # 주제를 정하는 사이에 확인을 바꿨다. 고른 주제는 남겨 두고 확인부터 마친다
                continue
            confirm_fixes(step)
            self._save_record(step)
            await asyncio.sleep(0)

    def _save_record(self, step: SubstepWork) -> None:
        self.draft["clock"] = self.agent._clock.save_clock()
        given = self.draft["answers"]
        self.records.add_record(
            step.spec["id"],
            step.spec["name"],
            {
                "checks": step.checks,
                "tables": step.tables,
                "charts": list(step.charts.values()),
                "result": step.result,
                "out": step.out,
                "asked": [{**a, "answer": given.get(a["id"])} for a in _keep_last_of_each(step.asked)],
                "ai": [
                    {"what": k, "sec": m["sec"], "missed": m.get("missed", "")}
                    for k, m in self.draft["memo"].items()
                    if not k.startswith(("short:", "wrong:"))  # AI 가 한 일이 아니라 사람이 답한 것이다
                ],
                "memo": self.draft["memo"],  # 앞의 기록이 그대로면 이 단계를 다시 할 때 AI 에게 또 묻지 않는다
                "received": [e["step"] for e in self.records.done],
                "delta": step.delta,
                "ai_said": self.agent.past_answers.said,
                "clock": self.draft["clock"],
                "code": CODE,  # 어느 프로그램이 정한 것인지
            },
        )
        earlier = {k: v for k, v in self.draft["earlier"].items() if k not in given}
        again = {k: v for k, v in self.draft.items() if k in ("seen_asks", "ai_before")}
        self.draft = {**self._make_draft(earlier), **again}
        self.agent.past_answers.said = []
        self.keep_draft()
        self.notify_change()

    # ---- 분석하는 동안 적은 글 ---------------------------------------------------
    def _hear_notes(self) -> None:
        """글을 쓰는 단계가 시작할 때 한 번만 읽는다 — 그 단계를 다시 불러도 같은 글로 본다."""
        reads = READS_NOTES.get(STEPS[self.draft["at"]]["id"])
        if not reads or "told" in self.draft:
            return
        notes = self.read_notes()
        written = notes.as_dict()
        told: dict[str, Any] = {k: written[k] for k in reads if written[k]}
        if "goal" in told:
            self.goal = self.records.kept["goal"] = told["goal"]
        if "goal" in reads and notes.intent:
            told["answers"] = {f"intent_{k}": v for k, v in notes.intent.items()}
        self.draft["told"] = told
        self.records.kept.setdefault("heard", {}).update({k: written[k] for k in reads})

    def hear_late_notes(self) -> bool:
        """그 단계를 지난 뒤에 적은 글이 있으면 그 단계로 돌아가 다시 보게 한다. 돌아갔으면 참."""
        notes, heard = self.read_notes(), self.records.kept.get("heard") or {}
        self.heard_version, written = notes.version, notes.as_dict()
        at = {spec["id"]: i for i, spec in enumerate(STEPS)}
        for key, step in (("about", "meaning"), ("goal", "purpose")):
            text = written[key]
            if not text or key not in heard or text == heard[key] or self.draft["at"] < at[step]:
                continue
            if self.draft["at"] == at[step] and "told" not in self.draft:
                continue  # 이 단계가 시작할 때 읽는다
            retire_fixes(self, ("about_data" if key == "about" else key,))
            self.go_back(step, ask_all=False)
            return True
        return False

    def accept_answers(self, step_id: str, answers: dict[str, Answer]) -> None:
        """기다리던 질문의 답을 받는다. 지금 기다리는 질문이 아니면 받지 않는다(두 번 누름·지난 창)."""
        step = self.now
        if not step or not self.asks or step.spec["id"] != step_id:
            raise WrongAnswerError("지금 기다리는 질문이 아닙니다. 화면을 새로 고쳐 주세요.")
        waiting = {a["id"]: a for a in step.asks}
        if set(answers) != set(waiting):
            raise WrongAnswerError("답하지 않은 질문이 있습니다.")
        good = split_sheet_answers({k: read_answer(waiting[k], a) for k, a in answers.items()}, waiting)
        step.asks, step.ready = [], False
        self.draft["answers"].update(good)
        self._start_clock()  # 사람이 생각한 시간은 세지 않는다
        self.keep_draft()

    async def accept_and_run(self, step_id: str, answers: dict[str, Answer]) -> None:
        self.accept_answers(step_id, answers)
        await self.run_until_blocked()

    def correct_by_person(self, what: str, text: str) -> None:
        """묻지 않은 열의 뜻이나 무슨 자료인지를 사람이 고친다. 그 단계의 다른 답은 그대로 두고 다시 진단한다.

        what: 열 이름. 빈 글이면 무슨 자료인지.
        """
        text = mask_text(text.strip())[:300]
        known = (self.open_final_work().state.get("understood") or {}).get("columns") or {}
        if self.now and self.now.spec["id"] == "meaning":
            known = known or (self.now.state.get("understood") or {}).get("columns") or {}
        if not text or what and what not in known:
            raise WrongAnswerError("고칠 열과 내용을 확인해 주세요.")
        body = next((e["body"] for e in self.records.done if e["step"] == "meaning"), None)
        kept = {a["id"]: a["answer"] for a in body["asked"] if a["answer"]} if body else dict(self.draft["answers"])
        keep_fix(self, make_meaning_fix(self.now or self.open_final_work(), what, text))
        self.go_back("meaning", kept, ask_all=False, reuse=True)

    def go_back(
        self,
        step_id: str,
        answers: dict[str, Answer] | None = None,
        *,
        ask_all: bool = True,
        reuse: bool = False,
        replace: Mapping[str, Answer | None] | None = None,
    ) -> None:
        """이 단계부터 다시. 뒤 단계의 답은 지우지 않고 '앞서 이렇게 답함'으로 다시 보인다.

        answers: 다시 묻지 않고 바로 쓸 답. reuse: 전과 똑같은 질문은 사람에게도 AI 에게도 다시 묻지 않는다.
        replace: 거둔 수정이 대신 답했던 질문의 원래 답. None 이면 답한 적이 없는 질문이다.
        """
        before = self.draft
        dropped = self.records.back_to(step_id)
        memo = dropped[0]["body"].get("memo") or {} if dropped else self.draft["memo"]
        earlier = dict(self.draft["earlier"])
        for e in dropped:
            earlier.update({a["id"]: a["answer"] for a in e["body"]["asked"] if a["answer"]})
        earlier.update(self.draft["answers"])
        earlier = {k: a for k, a in {**earlier, **(replace or {})}.items() if a is not None}
        self.stopped, self.no_answer, self.busy, self.now = "", False, None, None
        self.replaced += len(dropped)
        self.draft = self._make_draft(earlier, ask_all=ask_all)
        self.draft["answers"] = dict(answers or {})
        if reuse:
            said = [x for e in dropped for x in e["body"].get("ai_said") or []]
            self.draft["seen_asks"] = remember_questions(dropped, before.get("seen_asks") or {})
            self.draft["ai_before"] = [*said, *self.agent.past_answers.said, *(before.get("ai_before") or [])]
        self.agent.past_answers.load_answers(self.draft)
        # 답을 받지 못한 것은 다시 묻는다. 이미 답한 열의 목록(short:)은 지금까지의 답으로 다시 만든다
        self.draft["memo"] = {k: m for k, m in memo.items() if not m.get("missed") and not k.startswith("short:")}
        self._start_clock()
        self.keep_draft()

    def try_again(self, *, go_without: bool = False) -> None:
        """AI 의 답을 받지 못해 멈춘 자리에서 잇는다. 이미 받은 답과 확인은 그대로 쓴다.

        go_without: 한 번 더 해도 안 될 때 사람이 고른다. 지금 막힌 확인 하나만 '확인 못 함'으로 적고 간다.
        """
        if not self.draft.get("failed") or go_without and not self.may_go_without:
            raise WrongAnswerError("지금은 다시 시도할 것이 없습니다.")
        self.stopped, self.no_answer = "", False
        if go_without:
            self.draft["go_without"] = [*self.draft.get("go_without", ()), self.draft["failed"]["key"]]
        self.agent.read_afresh()
        self.keep_draft()

    @property
    def may_go_without(self) -> bool:
        """한 번은 다시 해 본 뒤에만 확인 없이 갈 수 있다. 막힌 것을 적어 두어, 프로그램을 다시 켠 뒤에도 안다."""
        return (self.draft.get("failed") or {}).get("times", 0) > 1

    async def redo_from(self, step_id: str) -> None:
        self.go_back(step_id)
        self.agent.read_afresh()  # 다른 시트를 고를 수 있다. 앞 표를 읽은 자리에서 이어 묻지 않는다
        await self.run_until_blocked()

    def open_final_work(self) -> SubstepWork:
        """모든 세부 단계가 정한 것을 다 받은 자리 — 다음 단계로 넘길 때 쓴다."""
        return SubstepWork(self, {**self._make_draft(), "at": len(STEPS) - 1})

    async def read_words(self, ask_id: str, text: str) -> dict[str, Any]:
        """보기가 있는 질문에 직접 적은 글이 어느 보기인지 읽는다. 적용하지 않고 보여 주기만 한다."""
        ask = next((a for a in self.asks if a["id"] == ask_id), None)
        if ask is None or not ask["options"]:
            raise WrongAnswerError("지금 기다리는 질문이 아닙니다.")
        options = [o for o in ask["options"] if o["value"] != UNKNOWN]
        listed = "\n".join(f"{i}) {o['label']}" for i, o in enumerate(options, 1))
        many = ask["kind"] == "multi"
        task = (
            "[할 일] 사람이 질문에 글로 답했습니다. 그 글이 어느 보기를 뜻하는지 고릅니다. "
            "맞는 보기가 없으면 0 입니다."
            f"{' 여럿이면 모두 적습니다.' if many else ''}\n질문: {ask['title']}\n{listed}\n사람의 글: {text[:300]}\n"
            f'답: {{"pick": {"[번호, …]" if many else "번호"}}}'
        )
        said = (await self.agent._ask_model(JUDGE_RULES, task, 60)).get("pick")
        picks = [int(x) for x in (said if isinstance(said, list) else [said]) if str(x).strip().isdigit()]
        picked = [options[i - 1] for i in picks if 0 < i <= len(options)]
        if not picked:
            return {"value": None, "label": ""}
        if many:
            return {"value": [o["value"] for o in picked], "label": ", ".join(o["label"] for o in picked)}
        return {"value": picked[0]["value"], "label": picked[0]["label"]}


def build_screen_view(runner: SubstepRunner) -> dict[str, Any]:
    """화면이 그릴 것 전부 — 저장한 기록과 지금 처리하는 단계."""
    records, now, asks = list(runner.records.done), runner.now, runner.asks
    steps = []
    for i, spec in enumerate(STEPS):
        one: dict[str, Any] = {"id": spec["id"], "name": spec["name"], "goal": spec["goal"], "status": "todo"}
        if i < len(records):
            body = records[i]["body"]
            one.update(
                status="done",
                at=records[i]["at"],
                sec=round(sum(x["sec"] for x in body["ai"]), 1),
                **{k: body[k] for k in ("checks", "tables", "charts", "result", "out")},
                answers=[
                    {"title": a["title"], "answer": write_answer_for_screen(a)} for a in body["asked"] if a["answer"]
                ],
            )
        elif i == len(records) and now and now.at == i and not runner.waits_for_review:
            one.update(
                status="stop" if runner.stopped else "ask" if asks else "now",
                checks=list(now.checks),
                tables=list(now.tables),
                charts=list(now.charts.values()),
                result=now.result if runner.stopped else "",
                fixable=bool(runner.draft["answers"]),  # 답 때문에 멈췄으면 답을 고쳐 볼 수 있다
            )
        steps.append(one)
    return {
        "version": runner.version,
        "file": runner.file_name,
        "goal": runner.goal,
        "steps": steps,
        "asks": [{**a, "mark": mark_question(a), "alone": a["id"].startswith(ANSWERED_ALONE)} for a in asks],
        "busy": runner.busy and {"say": runner.busy["say"], "sec": round(time.time() - runner.busy["since"], 1)},
        "stopped": runner.stopped,
        "no_answer": runner.no_answer,
        "may_go_without": runner.may_go_without,
        "finished": runner.finished,
        "replaced": runner.replaced,
        "review": describe_review(runner.records),
    }


def write_answer_for_screen(ask: Ask) -> str:
    """사람이 한 답을 화면에 보일 글로."""
    a = ask["answer"]
    labels = {str(o["value"]): o["label"] for o in ask["options"]}
    value = a.get("value")
    if isinstance(value, dict):
        value = ", ".join(f"{k} = {v or '모름'}" for k, v in value.items())
    text = (
        ", ".join(labels.get(str(v), str(v)) for v in value)
        if isinstance(value, list)
        else labels.get(str(value), value or "")
    )
    head = {"yes": "네", "no": "아니요", "unknown": "모름", "text": "직접 입력"}[a["how"]]
    return mask_text(f"{head}{f' → {text}' if text else ''}")


def split_sheet_answers(answers: dict[str, Answer], asks: dict[str, Ask]) -> dict[str, Answer]:
    """여러 열의 뜻을 한 장에서 답한 것을 열마다의 답으로 나눈다. 칸을 비운 열은 짐작이 틀렸고 뜻은 모르는 열이다."""
    out: dict[str, Answer] = {}
    for qid, a in answers.items():
        if qid.startswith("short_names:"):  # 그대로 둔 칸은 장의 답으로 남기고, 고친 칸만 열의 답으로 옮긴다
            read = asks[qid]["fill"]
            told = {c: v for c, v in a["value"].items() if v != read[c]} if a["how"] == "text" else {}
            if a["how"] == "text":
                a = {"how": "no", "value": list(told), "told": told} if told else {"how": "yes", "value": read}
            out[qid] = a
            out |= {f"meaning:{c}": {"how": "text" if v else "unknown", "value": v or None} for c, v in told.items()}
            continue
        if not qid.startswith("meanings:"):
            out[qid] = a
            continue
        for c, guess in asks[qid]["fill"].items():
            text = guess if a["how"] != "text" else a["value"].get(c) or ""
            how = a["how"] if a["how"] != "text" else "yes" if text == guess else "text" if text else "no"
            # 한 장을 한 번에 닫으면 열마다 살펴본 것과 무게가 다르다. 몇 칸만 고치고 넘긴 장의 나머지 칸도 그렇다
            out[f"meaning:{c}"] = {"how": how, "value": text or None, **({"bulk": True} if how == "yes" else {})}
    return out


def read_answer(ask: Ask, a: Any) -> Answer:
    """화면이 보낸 답을 확인한다. 보기에 없는 값은 받지 않는다."""
    how = a.get("how") if isinstance(a, dict) else None
    if how not in HOWS:
        raise WrongAnswerError("답의 모양이 다릅니다.")
    text = mask_text(str(a.get("text") or "").strip())[:300]
    values = {str(o["value"]): o["value"] for o in ask["options"]}
    if how == "yes":
        if ask["suggest"] is None:
            raise WrongAnswerError("짐작이 없는 질문입니다. 보기에서 고르거나 적어 주세요.")
        return {"how": how, "value": ask["suggest"], **({"bulk": True} if a.get("bulk") else {})}
    if how == "unknown":
        return {"how": how, "value": ask["suggest"]}
    if ask["kind"] == "codes":  # 값마다 적은 뜻. 묻지 않은 값은 받지 않는다
        said = a.get("value") if isinstance(a.get("value"), dict) else {}
        # 열의 뜻을 모은 장. 모두 비우면 짐작이 모두 틀렸다는 답이다
        sheet = ask["id"].startswith(("meanings:", "short_names:"))
        means = {v: mask_text(str(said.get(v) or "").strip())[: 300 if sheet else 60] for v in ask["codes"]}
        if not any(means.values()) and not sheet:
            raise WrongAnswerError("값의 뜻을 하나 이상 적거나 '모름'을 골라 주세요.")
        return {"how": how, "value": means}
    if ask["kind"] in ("meaning", "topic"):
        picked = values.get(str(a.get("value")))
        if how == "text" and not text and picked is None:
            raise WrongAnswerError("내용을 적어 주세요.")
        return {"how": how, "value": picked if picked is not None else text or None}
    said = a.get("value")
    if ask["kind"] == "multi":
        picked_many = [values[str(v)] for v in said if str(v) in values] if isinstance(said, list) else []
        real = [v for v in picked_many if v != NOTHING] or picked_many
        if not real:
            raise WrongAnswerError("하나 이상 골라 주세요.")
        return {"how": how, "value": real, **({"text": text} if text else {})}
    if str(said) not in values:
        raise WrongAnswerError("보기 가운데 하나를 골라 주세요.")
    return {"how": how, "value": values[str(said)], **({"text": text} if text else {})}


def _keep_last_of_each(asked: list[Ask]) -> list[Ask]:
    return list({a["id"]: a for a in asked}.values())
