"""최종 확인에서 적은 글을 읽어 고친다 — 읽은 것을 먼저 보이고, 맞다고 하면 그 단계부터 다시 진단한다.

AI 는 사람의 글이 무엇을 무엇으로 바꾸라는 말인지만 읽는다. 그 열과 값이 표에 정말 있는지는 계산으로 확인한다.
1단계가 바꿀 수 있는 것이 아니면(빈칸을 채워 달라는 말) 적은 그대로 2·3단계에 넘긴다. 표의 값은 고치지 않는다.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from ada.core.stage_records import digest_of
from ada.core.substep_records import SubstepRecords
from ada.security.pii_masking import mask_text
from agents.data_diagnosis.substep_review import (
    CHECKED_STEPS,
    NOT_YET,
    TOLD,
    digest_checks,
    get_review,
    is_plan_current,
    list_notes_to_fix,
    list_unchecked,
    may_pass,
)
from agents.data_diagnosis.substep_text import shorten_line
from agents.data_diagnosis.substep_work import (
    OK,
    PERSON,
    WARN,
    Answer,
    SubstepWork,
    WrongAnswerError,
    find_matching_name,
)
from agents.data_diagnosis.table_prompts import JUDGE_RULES
from pipelines.tabular_ml.diagnosis.column_rename import make_ascii_name
from pipelines.tabular_ml.diagnosis.diagnosis_report import UNKNOWN
from pipelines.tabular_ml.diagnosis.substep_list import INDEX, STEPS
from pipelines.tabular_ml.diagnosis.target_meaning import format_as_text

Fix = dict[str, Any]

NOTE = "note"
# 고칠 수 있는 것 → (고치는 단계, 화면에 적는 이름). {c}: 열, {v}: 값
FIXABLE = {
    "about": ("meaning", "무슨 자료인지"),
    "meaning": ("meaning", "'{c}' 의 뜻"),
    "code": ("meaning", "'{c}' 에 적힌 '{v}' 의 뜻"),
    "row": ("row", "무엇을 하나씩 적은 표인지"),
    "goal": ("purpose", "알고 싶은 것"),
    "target": ("target", "맞힐 값"),
    "hide": ("pii", "'{c}' 을(를) 가릴지"),
    "time": ("late", "'{c}' 을(를) 언제 적었는지"),
    "blank": ("blank", "'{c}' 이(가) 비어 있는 까닭"),
    "name": ("names", "'{c}' 의 새 이름"),
}
NEEDS_COLUMN = ("meaning", "code", "target", "hide", "time", "blank", "name")
WAYS = {  # 둘 가운데 하나를 고르는 것: {AI 가 답하는 말: 화면에 적는 말}
    "hide": {"hide": "값을 가림", "show": "그대로 봄"},
    "time": {"after": "결과를 보고 적은 열", "before": "결과보다 먼저 적은 열"},
}
EXACT = ("target", "hide", "time", "name")  # 나머지는 긴 글이라 기록에 줄여 적힐 수 있다
TOLD_LATE = "결과를 보고 적은 열이라고 사람이 알려 줌"
TOLD_PERSONAL = "개인정보"

KINDS = (  # AI 가 번호로 고르는 차례대로: (종류, 물음에 적는 말)
    ("about", "이 표가 무슨 자료인지가 틀림. value 에 맞는 내용"),
    ("meaning", "열의 뜻이 틀림. column 에 그 열, value 에 맞는 뜻"),
    ("code", "열에 적힌 어떤 값 하나의 뜻을 알려 줌. column 에 그 열, cell 에 그 값, value 에 뜻"),
    ("row", "표의 한 줄이 무엇 하나인지가 틀림. value 에 맞는 내용"),
    ("goal", "이 자료로 알고 싶은 것을 바꿈. value 에 알고 싶은 것"),
    ("target", "맞힐 열을 다른 열로 바꿈. column 에 새로 맞힐 열"),
    ("hide", "개인정보로 가리거나 풀어 줌. column 에 그 열, value 에 hide(가림) 또는 show(풀어 줌)"),
    ("time", "열을 적은 때를 알려 줌. column 에 그 열, value 에 after(결과가 나온 뒤) 또는 before(결과보다 먼저)"),
    ("blank", "열이 비어 있는 까닭을 알려 줌. column 에 그 열, value 에 까닭"),
    ("name", "열의 영어 이름을 바꿈. column 에 지금 열, value 에 새 이름"),
    ("other", "위에 없는 말(값을 채우거나 지우는 일, 그래프, 보고서에 적을 말, 더 살펴볼 것, 칭찬)"),
    ("answer", "[사람이 답한 질문]의 답을 다른 보기로 바꿈. cell 에 질문 번호, value 에 보기 번호"),
)
READ_NOTE_TASK = """[할 일] 사람이 진단 결과를 보고 고칠 것을 글로 적었습니다. 무엇을 무엇으로 바꾸라는 말인지 옮깁니다.
적힌 것만 옮기고 지어내지 않습니다. 여러 가지를 적었으면 모두 옮깁니다.

[보고 있는 단계] {name}
[그 단계의 결과] {result}
{asked}[표의 열]
{columns}

[kind 에 적을 번호 — 글이 무엇을 고치라는 말인지 고릅니다]
{kinds}

[사람의 글] {note}

kind 에는 위의 번호만 적습니다. column 에는 표의 열 이름을 그대로 적습니다. 쓰지 않는 칸은 "" 로 둡니다.
답: {{"fixes": [{{"kind": 번호, "column": "…", "cell": "…", "value": "…"}}]}}"""


# ---- 진단하는 쪽의 네 가지 행동 — 글 읽기, 고치기, 거두기, 주제로 가기 -----------------
def _change_review(runner: Any, **more: Any) -> None:
    """적을 것만 바꾼다. 뒤이어 부르는 go_back 이 되돌아간 자리와 함께 한 번에 저장한다.

    따로 저장하면 그 사이에 죽었을 때, 다시 진단하지 않고도 고친 것으로 남는다.
    """
    runner.records.kept["review"] = {**get_review(runner.records), **more}


def _keep_review(runner: Any, **more: Any) -> None:
    _change_review(runner, **more)
    runner.keep_draft()
    runner.notify_change()


def _check_all_marked(runner: Any) -> None:
    if not runner.waits_for_review:
        raise WrongAnswerError("모든 단계가 끝난 뒤에 할 수 있습니다.")
    if left := list_unchecked(runner.records):
        raise WrongAnswerError(f"아직 확인하지 않은 단계가 {len(left)}개 있습니다.")


async def pass_review(runner: Any, said: dict[str, Any] | None = None) -> None:
    """모두 확인했으니 주제로 간다. 누른 뒤에 체크를 바꾸면 다시 막힌다."""
    _check_all_marked(runner)
    if not may_pass(runner.records):
        raise WrongAnswerError("고칠 것이 남아 있습니다. 먼저 고쳐 주세요.")
    _keep_review(runner, passed=digest_checks(runner.records), plan=[])


async def read_notes(runner: Any, said: dict[str, Any] | None = None) -> None:
    """고칠 것이 적힌 단계의 글을 모두 읽어 무엇을 무엇으로 바꿀지 적는다. 아직 아무것도 고치지 않는다."""
    _check_all_marked(runner)
    work, plan, marks = runner.open_final_work(), {}, runner.records.load_checks()
    for step_id, note in list_notes_to_fix(runner.records).items():
        for fix in await _read_one_note(runner, work, step_id, note):
            fix["mark"] = digest_of(marks[step_id])
            plan[fix["about"]] = fix  # 같은 것을 두 단계에 적었으면 나중 단계에 적은 것
    _keep_review(runner, plan=list(plan.values()))


async def apply_plan(runner: Any, said: dict[str, Any] | None = None) -> None:
    """읽은 대로 고친다. 고칠 것이 있는 가장 앞 단계부터 다시 하고, 결과가 달라진 단계는 다시 확인받는다.

    said["skip"]: 잘못 읽었다고 사람이 뺀 것. 고치지 않지만 적은 글은 그대로 뒤 단계에 넘긴다.
    """
    review = get_review(runner.records)
    plan = review["plan"]
    if not runner.waits_for_review or not plan:
        raise WrongAnswerError("먼저 적으신 글을 읽혀 주세요.")
    notes = {f["step"]: f["mark"] for f in plan if f["kind"] == NOTE}
    if not is_plan_current(runner.records):
        _keep_review(runner, plan=[])
        raise WrongAnswerError("그 사이 적으신 글이 바뀌었습니다. 다시 읽겠습니다. 한 번 더 눌러 주세요.")
    skip = set((said or {}).get("skip") or [])
    plan = [f for f in plan if f["kind"] == NOTE or f["about"] not in skip]
    _remember_answers(runner, plan)
    fixed = {f["from_step"] for f in plan if is_real_fix(f)}
    heard = {s: {"mark": m, "how": "fixed" if s in fixed else TOLD} for s, m in notes.items()}
    _change_review(
        runner,
        plan=[],
        heard={**review["heard"], **heard},
        fixes=[*(f for f in _drop_replaced(review["fixes"], plan)), *(f for f in plan if not f["why_not"])],
    )
    if steps := [f["step"] for f in plan if is_real_fix(f)]:
        runner.go_back(min(steps, key=INDEX.__getitem__), ask_all=False, reuse=True)
    else:
        _keep_review(runner)


async def undo_fix(runner: Any, said: dict[str, Any]) -> None:
    """고친 것 하나를 거두고, 고치기 전의 답으로 그 단계부터 다시 한다. 고친 뒤 진단이 멈췄을 때도 거둘 수 있다."""
    review = get_review(runner.records)
    fixes = review["fixes"]
    gone = next((f for f in fixes if f["about"] == said.get("about")), None)
    if runner.finished or gone is None:
        raise WrongAnswerError("거둘 수 있는 수정이 아닙니다.")
    heard = review["heard"]
    if gone["kind"] == NOTE and (heard.get(gone["step"]) or {}).get("how") == TOLD:
        heard = {**heard, gone["step"]: {**heard[gone["step"]], "how": NOT_YET}}  # 전하려던 말을 거뒀으니 다시 확인한다
    _change_review(runner, fixes=[f for f in fixes if f is not gone], heard=heard, plan=[])
    if is_real_fix(gone):
        ids = _list_answer_ids(gone)
        was = {ids[0]: gone["was"]} if gone.get("was") else {}
        runner.go_back(gone["step"], ask_all=False, reuse=True, replace={**dict.fromkeys(ids), **was})
    else:
        _keep_review(runner)


def keep_fix(runner: Any, fix: Fix) -> None:
    """화면에서 바로 고친 것 하나. 뒤이어 go_back 을 불러야 저장된다."""
    _remember_answers(runner, [fix])
    fixes = get_review(runner.records)["fixes"]
    _change_review(runner, fixes=[*(f for f in fixes if f["about"] != fix["about"]), fix], plan=[])


def _remember_answers(runner: Any, new: Iterable[Fix]) -> None:
    """고치기 전에 사람이 한 답을 수정에 적어 둔다. 거두면 그 답으로 돌아간다."""
    said = {a["id"]: a["answer"] for e in runner.records.done for a in e["body"]["asked"] if a["answer"]}
    said.update(runner.draft["answers"])  # 지금 묻고 있는 단계에서 이미 한 답
    said.update(  # 이미 고친 것을 또 고치면, 지금 적힌 답은 사람이 아니라 앞 수정이 한 것이다
        {i: f.get("was") for f in get_review(runner.records)["fixes"] if is_real_fix(f) for i in _list_answer_ids(f)}
    )
    for f in new:
        if is_real_fix(f) and (ids := _list_answer_ids(f)):
            f["was"] = said.get(ids[0])


# ---- 적은 글 읽기 ------------------------------------------------------------
async def _read_one_note(runner: Any, work: SubstepWork, step_id: str, note: str) -> list[Fix]:
    body = next(e["body"] for e in runner.records.done if e["step"] == step_id)
    asked = [a for a in body["asked"] if a["answer"] and a["options"]]
    known = work.get_known_meanings() or {"columns": {}}
    columns = [str(c["name"]) for c in work.get_report()["columns"]]
    lines = "\n".join(f"- {c}: {(known['columns'].get(c) or {}).get('meaning') or '뜻을 모름'}" for c in columns)
    questions = "\n".join(
        f"질문 {n}: {a['title']} 보기: " + " / ".join(f"{i}) {o['label']}" for i, o in enumerate(a["options"], 1))
        for n, a in enumerate(asked, 1)
    )
    task = READ_NOTE_TASK.format(
        name=STEPS[INDEX[step_id]]["name"],
        result=body["result"],
        columns=lines,
        note=note,
        asked=f"[사람이 답한 질문]\n{questions}\n" if asked else "",
        kinds="\n".join(f"{n}) {say}" for n, (kind, say) in enumerate(KINDS, 1) if asked or kind != "answer"),
    )
    try:
        said = await runner.agent._ask_model(JUDGE_RULES, mask_text(task), 400)
    except Exception as e:
        runner.agent.logger.warning("final_check_unread", step=step_id, error=type(e).__name__)
        raise WrongAnswerError(
            "적으신 글을 AI 가 읽지 못했습니다. 다시 눌러 주세요. 적으신 글은 그대로 있습니다."
        ) from e
    found = said.get("fixes")
    out = [
        fix
        for one in (found if isinstance(found, list) else [])
        if isinstance(one, dict) and (fix := _make_fix(work, step_id, one, asked, columns))
    ]
    return [*out, _make_note(step_id, note)]  # 읽은 것이 있어도 적은 글은 그대로 남겨 뒤 단계에 넘긴다


def _make_note(step_id: str, note: str) -> Fix:
    title = f"{STEPS[INDEX[step_id]]['name']}에 적으신 말"
    return {"about": f"{NOTE}:{step_id}", "kind": NOTE, "step": step_id, "from_step": step_id, "title": title,
            "value": note, "before": "", "after": note, "why_not": ""}  # fmt: skip


def _make_fix(
    work: SubstepWork, step_id: str, said: dict[str, Any], asked: list[dict[str, Any]], columns: list[str]
) -> Fix | None:
    """AI 가 읽은 것 하나를 고칠 것으로. 표에 없는 열이나 값이면 까닭(why_not)을 적어 사람에게 보인다."""
    number = str(said.get("kind") or "").strip()
    kind = KINDS[int(number) - 1][0] if number.isdigit() and 0 < int(number) <= len(KINDS) else ""
    if kind == "answer":
        return _make_answer_fix(step_id, said, asked)
    if kind not in FIXABLE:
        return None
    step, title = FIXABLE[kind]
    column = find_matching_name(said.get("column") or "", columns) if kind in NEEDS_COLUMN else ""
    named = column or shorten_line(said.get("column"), 60)
    cell, value = shorten_line(said.get("cell"), 60), shorten_line(said.get("value"), 300)
    fix = {
        "about": f"{kind}:{named}:{cell}" if kind == "code" else f"{kind}:{'' if kind == 'target' else named}",
        "kind": kind, "step": step, "from_step": step_id, "column": named, "cell": cell, "value": value,
        "title": title.format(c=named, v=cell), "before": "", "after": "", "why_not": "",
    }  # fmt: skip
    if column is None:
        return {**fix, "why_not": f"표에서 '{named or '적힌 것 없음'}' 열을 찾지 못했습니다."}
    fix["value"], fix["why_not"] = _read_fix_value(work, kind, named, cell, value)
    fix["before"] = describe_now(work, fix)
    fix["after"] = WAYS[kind].get(fix["value"], "") if kind in WAYS else fix["value"]
    if not fix["why_not"] and fix["before"] == fix["after"]:
        fix["why_not"] = "이미 그렇게 적혀 있습니다."
    return fix


def _read_fix_value(work: SubstepWork, kind: str, column: str, cell: str, value: str) -> tuple[str, str]:
    """(쓸 값, 쓸 수 없는 까닭)."""
    if kind == "target":
        allowed = work.get_report()["target_options"]
        return column, "" if column in allowed else "맞힐 값으로 쓸 수 없는 열입니다(번호, 가린 열, 값이 한 가지인 열)."
    if kind in WAYS:
        if value == "show" and any(mask_text(v) != v for v in map(str, work.get_table()[0][column].unique()[:5000])):
            return value, "전화번호나 이메일 같은 값이 섞여 있어, 가린 것을 풀 수 없습니다."
        return value, "" if value in WAYS[kind] else "어느 쪽으로 바꿀지 읽지 못했습니다."
    if kind == "code":
        values = {format_as_text(v) for v in work.get_table()[0][column].dropna().unique()}
        if cell not in values:
            return value, f"'{column}' 에 '{cell}' 이(가) 적힌 줄이 없습니다."
    if kind == "name":
        return _read_new_name(work, column, value)
    return value, "" if value else "무엇으로 바꿀지 읽지 못했습니다."


def _read_new_name(work: SubstepWork, column: str, value: str) -> tuple[str, str]:
    name = make_ascii_name(value)
    if not name:
        return value, "새 이름은 영어와 숫자로 적어 주세요."
    taken = {v for c, v in (work.state.get("rename") or {}).items() if c != column}
    return name, f"'{name}' 은(는) 다른 열이 쓰고 있는 이름입니다." if name in taken else ""


def _make_answer_fix(step_id: str, said: dict[str, Any], asked: list[dict[str, Any]]) -> Fix | None:
    number, pick = str(said.get("cell") or "").strip(), str(said.get("value") or "").strip()
    if not number.isdigit() or not 0 < int(number) <= len(asked):
        return None
    ask = asked[int(number) - 1]
    labels = {str(o["value"]): o["label"] for o in ask["options"]}
    before = ", ".join(labels.get(str(v), str(v)) for v in _as_list(ask["answer"].get("value")))
    fix = {
        "about": f"answer:{ask['id']}", "kind": "answer", "step": step_id, "from_step": step_id,
        "column": "", "cell": "", "title": ask["title"], "before": before or "모름",
        "after": "", "value": None, "why_not": "",
    }  # fmt: skip
    if not pick.isdigit() or not 0 < int(pick) <= len(ask["options"]):
        return {**fix, "why_not": "어느 보기로 바꿀지 읽지 못했습니다."}
    option = ask["options"][int(pick) - 1]
    fix.update(after=option["label"], value=[option["value"]] if ask["kind"] == "multi" else option["value"])
    if option["value"] == UNKNOWN or fix["before"] == fix["after"]:
        fix["why_not"] = "이미 그렇게 답하셨거나, 답을 바꾸는 말이 아닙니다."
    return fix


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [] if value is None else [value]


# ---- 고치기 -------------------------------------------------------------------
def is_real_fix(fix: Fix) -> bool:
    """1단계의 진단이 달라지는 것인지. 적은 말만 넘기는 것과 고칠 수 없는 것은 아니다."""
    return fix["kind"] != NOTE and not fix["why_not"]


def _drop_replaced(fixes: list[Fix], new: list[Fix]) -> list[Fix]:
    """새 수정과 같은 것을 고쳤거나 같은 질문에 대신 답한 옛 수정을 뺀 나머지."""
    about = {f["about"] for f in new}
    answered = {i for f in new if is_real_fix(f) for i in _list_answer_ids(f)}
    return [f for f in fixes if f["about"] not in about and not answered & set(_list_answer_ids(f))]


def retire_fixes(runner: Any, answer_ids: Iterable[str]) -> None:
    """사람이 나중에 다시 답한 질문의 옛 수정을 뺀다(남기면 새 답을 덮는다). 뒤이어 go_back 을 불러야 저장된다."""
    fixes, ids = get_review(runner.records)["fixes"], set(answer_ids)
    left = [f for f in fixes if not ids & set(_list_answer_ids(f))]
    if len(left) < len(fixes):
        _change_review(runner, fixes=left, plan=[])


def _list_answer_ids(fix: Fix) -> list[str]:
    """이 수정이 대신 답한 질문의 번호."""
    column = fix.get("column", "")
    return {
        "answer": [fix["about"].removeprefix("answer:")],
        "about": ["about_data"],
        "meaning": [f"meaning:{column}"],
        "goal": ["goal"],
        "target": ["target"],
    }.get(fix["kind"], [])


def make_meaning_fix(work: SubstepWork, column: str, text: str) -> Fix:
    """카드에서 바로 고친 열의 뜻(빈 이름이면 무슨 자료인지). 글로 적은 것과 똑같이 남기고 거둘 수 있다."""
    kind = "meaning" if column else "about"
    step, title = FIXABLE[kind]
    fix = {"about": f"{kind}:{column}", "kind": kind, "step": step, "from_step": step, "column": column, "cell": "",
           "value": text, "title": title.format(c=column), "after": text, "why_not": ""}  # fmt: skip
    return {**fix, "before": describe_now(work, fix)}


def list_fixes(s: SubstepWork, kind: str = "") -> list[Fix]:
    """이 단계에서 고칠 것."""
    fixes = get_review(s.runner.records)["fixes"]
    return [f for f in fixes if f["step"] == s.spec["id"] and is_real_fix(f) and kind in ("", f["kind"])]


def start_with_fixes(s: SubstepWork) -> None:
    """단계를 시작하기 앞서, 사람이 고친 것을 그 단계의 답과 정한 것으로 적어 둔다."""
    for f in list_fixes(s):
        kind, column, value = f["kind"], f["column"], f["value"]
        told: Answer = {"how": "text", "value": value}
        if kind in ("about", "meaning"):
            s.draft["answers"][f"meaning:{column}" if column else "about_data"] = {**told, "fixed": True}
        elif kind in ("answer", "target"):
            s.draft["answers"][_list_answer_ids(f)[0]] = {"how": "no", "value": value}
        elif kind == "goal":
            s.save_decision(goal=value, goal_guess="", goal_picked=False)
            s.draft["answers"]["goal"] = told
        elif kind == "row":
            s.save_decision(row=value, row_by="person")
        elif kind == "hide" and value == "hide":
            s.save_decision(pii={column: TOLD_PERSONAL}, answers={f"pii:{column}": "mask"})
        elif kind == "hide":
            s.save_decision(answers={f"pii:{column}": "keep"})


def write_told_codes(s: SubstepWork) -> None:
    """사람이 알려 준 값의 뜻. 같은 열의 다른 값에 적어 둔 뜻은 그대로 둔다."""
    for f in list_fixes(s, "code"):
        before = (s.state.get("codes") or {}).get(f["column"]) or {"means": {}}
        s.save_decision(codes={f["column"]: {"means": {**before["means"], f["cell"]: f["value"]}, "by": "person"}})


def take_told_blanks(s: SubstepWork) -> dict[str, dict[str, str]]:
    return {f["column"]: {"why": f["value"], "by": PERSON} for f in list_fixes(s, "blank")}


def take_told_names(s: SubstepWork) -> dict[str, str]:
    return {f["column"]: f["value"] for f in list_fixes(s, "name")}


def set_told_times(
    s: SubstepWork, columns: list[str], reasons: dict[str, str], when: dict[str, str], after: set[str]
) -> None:
    """사람이 알려 준, 그 열을 결과보다 먼저 적었는지 나중에 적었는지. 계산과 AI 의 짐작을 대신한다."""
    for f in list_fixes(s, "time"):
        c = f["column"]
        if c not in columns:
            continue
        if f["value"] == "after":
            reasons[c], when[c] = TOLD_LATE, "after"
            after.add(c)
        else:
            reasons.pop(c, None)
            when[c] = "before"
            after.discard(c)


def confirm_fixes(s: SubstepWork) -> None:
    """고친 것이 이 단계의 결과에 정말 들어갔는지 견주어 적는다. 들어가지 않았으면 조용히 넘기지 않는다."""
    for f in list_fixes(s):
        if f["kind"] == "answer":
            fits = any(a["id"] == _list_answer_ids(f)[0] for a in s.asked)
        else:
            now = describe_now(s, f)
            same = now == f["after"]
            fits = same or f["kind"] not in EXACT and bool(now) and (now in f["after"] or f["after"] in now)
        if fits:
            s.add_check(f"사람이 고친 것: {f['title']}", f"{f['before'] or '모름'} → {f['after']}", OK, PERSON)
        else:
            s.add_check(
                f"고치지 못한 것: {f['title']}", f"'{f['after']}' (으)로 바꾸려 했지만 이 표에는 적용되지 않음", WARN
            )


def describe_now(s: SubstepWork, fix: Fix) -> str:
    """고칠 것에 지금 적혀 있는 말."""
    c, state = fix["column"], s.state
    known = s.get_known_meanings() or {"about": {}, "columns": {}}
    column = known["columns"].get(c) or {}
    read: dict[str, Callable[[], Any]] = {
        "about": lambda: state.get("about") or known["about"].get("what"),
        "meaning": lambda: column.get("meaning"),
        "code": lambda: (column.get("codes") or {}).get(fix["cell"]),
        "row": lambda: state.get("row"),
        "goal": lambda: state.get("goal") or state.get("goal_guess"),
        "target": lambda: state.get("target"),
        "hide": lambda: WAYS["hide"]["hide" if c in s.get_report()["pii"] else "show"],
        "time": lambda: _describe_time(state, c),
        "blank": lambda: ((state.get("blank_why") or {}).get(c) or {}).get("why"),
        "name": lambda: (state.get("rename") or {}).get(c),
    }
    return str(read[fix["kind"]]() or "")


def _describe_time(state: dict[str, Any], column: str) -> str:
    when = (state.get("look_when") or {}).get(column, "before")
    return WAYS["time"].get(when) or "언제 적었는지 모르는 열"


def describe_for_next_stage(records: SubstepRecords) -> dict[str, Any]:
    """2단계가 받는 사람의 확인 — 어느 단계를 확인했고, 무엇을 고쳤고, 무엇을 부탁했는지."""
    fixes, left = get_review(records)["fixes"], list_unchecked(records)
    keep = ("step", "from_step", "title", "before", "after")
    return {
        "checked": [s for s in CHECKED_STEPS if s not in left],
        "fixed": [{k: f[k] for k in keep} for f in fixes if is_real_fix(f)],
        "notes": [{"step": f["step"], "text": f["value"]} for f in fixes if f["kind"] == NOTE],
    }
