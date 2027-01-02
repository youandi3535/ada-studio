"""분석 목적과 맞힐 값(타겟)을 확인받고, 그 값에 섞인 결과 아닌 값을 가려낸다."""

from __future__ import annotations

from typing import Any

from agents.data_diagnosis.ai_report import meanings_of
from agents.data_diagnosis.column_meanings import (
    make_unknown_meaning,
)
from agents.data_diagnosis.file_checks import keep_filled_rows
from agents.data_diagnosis.investigation_prompt import (
    list_outcome_options,
    write_column_list,
)
from agents.data_diagnosis.substep_text import format_average, get_note, name_with_meaning, read_kind_word, shorten_line
from agents.data_diagnosis.substep_work import (
    AI,
    GUESS,
    NOBODY,
    OK,
    PERSON,
    UNSEEN,
    WARN,
    StopDiagnosisError,
    SubstepWork,
    is_yes_no_goal,
    remove_time_phrase,
)
from agents.data_diagnosis.value_and_blank_checks import CODES_TASK, ask_codes, clean_code_meaning, get_column_type
from pipelines.tabular_ml.diagnosis import substep_charts as charts
from pipelines.tabular_ml.diagnosis.column_checks import is_number
from pipelines.tabular_ml.diagnosis.column_measurements import (
    find_blank_links,
    find_coded_columns,
    is_count,
    is_yes_no,
)
from pipelines.tabular_ml.diagnosis.column_relations import find_proportional_amounts
from pipelines.tabular_ml.diagnosis.diagnosis_report import NOTHING
from pipelines.tabular_ml.diagnosis.target_checks import explain_target_problem
from pipelines.tabular_ml.diagnosis.target_meaning import MAX_KINDS, can_mean_absence, format_as_text
from pipelines.tabular_ml.diagnosis.target_questions import NO_TARGET
from pipelines.tabular_ml.diagnosis.target_value_pile import (
    SPLIT_KINDS,
    find_pile_splitters,
    find_value_pile,
)
from pipelines.tabular_ml.diagnosis.value_part_oddities import (
    find_blank_targets,
    find_conflicting_results,
    find_different_judges,
    find_unsettled_results,
)

GOAL_TASK = """[할 일] 이 자료를 올린 사람이 무엇을 알고 싶어 하는지 정리합니다.
- goal: 이 표의 결과 하나를 두고 알아내려는 것을 쉬운 한 문장으로(예: 어떤 신청이 승인되는지 알고 싶다)
- target: 사람이 적은 말이 한 열의 결과를 분명히 가리킬 때만 그 열 이름. 아니면 null
- asks: 이 표로 답할 수 있는 서로 다른 물음 셋까지. 가장 궁금해할 것부터 적습니다.
  물음마다 그 답이 적힌 열을 하나씩 고릅니다. 일이 벌어지기 전의 조건이 아니라 그 일이 어떻게 되었는지를 적은 열입니다.
  고를 수 있는 열: {options}
사람이 적은 말: {given}
답: {{"goal": "…", "target": "열 이름 또는 null", "asks": [{{"target": "열 이름", "ask": "어떤 …이 …하는지"}}]}}"""


READ_GOAL_TASK = """[할 일] 사람이 알고 싶은 것을 적었습니다. 그 답이 어느 열에 적혀 있는지 고릅니다.
한 열을 분명히 가리키지 않으면 null 입니다.
고를 수 있는 열: {options}
사람이 적은 말: {given}
답: {{"target": "열 이름 또는 null"}}"""


PILE_TASK = """[할 일] 알고 싶은 것이 다음 가운데 어느 물음인지 고릅니다. 둘 이상으로 읽히면 0 입니다.
알고 싶은 것: {goal}
맞힐 값: {name}. 이 값의 대부분은 {value} 입니다.
1) 어떤 줄이 {value} 이(가) 아닌지(일어나는지)
2) {value} 이(가) 아닌 줄에서 값이 얼마인지
3) {value} 까지 모두 넣어 값이 얼마인지
답: {{"pick": 번호}}"""


PILE_AGAIN = """[할 일] 알고 싶은 것에 답하려면 다음 가운데 어느 것을 맞혀야 하는지 고릅니다.
둘 이상으로 읽히면 0 입니다.
알고 싶은 것: {goal}
맞힐 값: {name}. 이 값의 대부분은 {value} 입니다.
1) {value} 까지 모두 넣은 값의 크기(몇 번인지, 얼마인지)
2) {value} 이(가) 아닌 줄만의 값의 크기
3) {value} 인지 아닌지
답: {{"pick": 번호}}"""


TARGET_TASK = """[할 일] 이 자료로 미리 맞혀 볼 만한 결과가 적힌 열 하나를 고릅니다.
일이 벌어지기 전에 정해진 조건이 아니라, 그 일이 어떻게 되었는지를 적은 열입니다. 다른 열에서 계산해 낸 열보다
사람들이 실제로 궁금해할 결과를 고릅니다.
고를 수 있는 열: {options}
답: {{"target": "열 이름", "why": "까닭 한 문장", "second": "그다음으로 그럴듯한 열 또는 null"}}"""


WHETHER_TASK = """[할 일] 사람은 어떤 일이 '되는지 안 되는지' 를 알고 싶어 합니다. 그 결과를 종류로 적은 열을 고릅니다.
알고 싶은 것: {goal}
잰 숫자가 적힌 열: {number}
종류로 적은 열과 그 값(뜻은 짐작이라 틀릴 수 있으니 이름과 값을 함께 봅니다):
{lines}
이 가운데 그 일의 판정이나 등급으로 보이는 열이 있으면 그 이름, 없으면 null 입니다.
답: {{"target": "열 이름 또는 null", "why": "까닭 한 구절"}}"""


ANSWERS_TASK = """[할 일] 사람이 알고 싶은 일의 결과가 고른 열에 적혀 있는지 따집니다.
알고 싶은 것: {goal}
고른 열: {column}
표에는 이미 있었던 일이 적혀 있습니다. '미리·다음에' 알고 싶다는 말이어도, 같은 일의 지난 결과를 적은 열이면 yes 입니다.
맞힐 결과는 언제나 일이 끝난 뒤에 적힙니다. '끝난 뒤에 적은 값이라서'는 no 의 까닭이 될 수 없습니다.
미리 내다보거나 신청·예약한 값이 따로 있어도, 알고 싶은 것은 실제로 어떻게 되었는지입니다.
언제 알고 싶은지는 따지지 않습니다. '굽기 전에 맛을 알고 싶다'의 답은 구운 뒤에 잰 맛을 적은 열입니다.
- yes: 알고 싶은 바로 그 일이 어떻게 되었는지를 적은 열이다
- part: 그 일을 재는 여러 방법 가운데 하나다(예: '손님이 만족했는지' 에 '재방문 여부')
- no: 다른 것을 적은 열이다. 알고 싶은 일의 결과는 이 열에 없다
답: {{"is": "yes | part | no", "why": "까닭 한 구절"}}"""


FINAL_TASK = """[할 일] 맞힐 열 '{target}' 에 적힌 값마다, 그것이 최종 결과인지 아니면
결과가 아직 없거나 모른다는 표시인지 가릅니다.
{values}
답: {{"1": {{"is": "final | not_yet | unsure", "why": "까닭 한 구절"}}, …}}"""


OVER_TASK = """[할 일] '{target}'({meaning}) 은(는) 센 횟수이고, '{column}'({about}) 이(가) 클수록 비례해 커집니다.
'{column}' 이(가) 그 횟수를 얼마나 오래, 얼마나 넓게 지켜보며 세었는지를 적은 양인지 가립니다.
- over: 지켜보거나 센 시간·날수·넓이·거리다. 두 배 오래 보면 두 배쯤 센다
- cause: 지켜본 양이 아니라 그 일이 많이 일어나게 하는 크기나 조건이다
- result: 그 일이 일어난 뒤에 따라 나오는 값이다
답: {{"why": "한 구절", "is": "over"}}"""


async def confirm_purpose(s: SubstepWork) -> None:
    """이 자료로 무엇을 알고 싶은지. 적은 글이 맞힐 열을 분명히 가리킬 때만 묻지 않는다."""
    given, report = s.get_person_notes().goal, s.get_report()
    columns = [c["name"] for c in report["columns"] if c["name"] not in report["pii"]]
    results = [c for c in s.get_report(target=NO_TARGET)["target_options"] if c in columns]
    listed = (
        write_column_list(list_outcome_options({**report, "target_options": results}, given), report)
        if results
        else "없음"
    )
    said = await s.ask_ai("goal", GOAL_TASK.format(given=given or "적지 않음", options=listed), 320, must="goal")
    guess = shorten_line(said.get("goal")) or shorten_line((s.state.get("first") or {}).get("goal"))
    about = s.state.get("about") or ((s.get_known_meanings() or {}).get("about") or {}).get("what")
    asks = _read_questions(said.get("asks"), results)
    if given:  # 적어 주신 목적은 되묻지 않는다. 어느 열인지는 맞힐 값을 정할 때 한 번만 확인받는다
        at = said["target"] if said.get("target") in columns else next(iter(asks.values()), "")
        s.add_check("알고 싶은 것", given, OK, PERSON)
        text = f"{at} (맞힐 값을 정할 때 확인받습니다)" if at else "분명하지 않음. 맞힐 값을 정할 때 여쭙니다"
        s.add_check("그 결과가 적힌 열", text, GUESS if at else UNSEEN, AI)
        s.save_decision(goal=given, goal_target=at)
    elif asks:
        # 두루뭉술한 말('현황 파악')로는 무엇을 맞힐지 정할 수 없다. 표가 답할 수 있는 물음을 보여 주고 고르게 한다
        meanings = meanings_of(s.get_known_meanings())
        cards = [c for c in map(s.make_column_card, asks.values()) if c]
        a = s.ask_person(
            {
                "id": "goal",
                "kind": "topic",
                "title": "이 자료로 무엇을 알고 싶으신가요?",
                "suggest": next(iter(asks)),
                "why": (f"이 표는 '{about}' (으)로 보입니다. " if about else "")
                + "아래는 이 표에 답이 적혀 있는 물음입니다. 고르신 물음의 답이 적힌 열을 맞힙니다.",
                "options": [
                    {"value": k, "label": f"{k} (답이 적힌 열: {name_with_meaning(c, meanings)})"}
                    for k, c in asks.items()
                ],
                "chart": {"type": "cards", "title": "물음마다 답이 적힌 열", "cards": cards} if cards else None,
                "effects": {"unknown": "첫 번째 물음을 '추정'으로 적고, 맞힐 값은 뒤에서 다시 여쭙니다."},
            }
        )
        if a is None:
            return
        told = (a["value"] or "") if a["how"] != "unknown" else ""
        if told and told not in asks:  # 직접 적은 말이 어느 열을 가리키는지 읽는다
            read_ = await s.ask_ai("goal:" + told, READ_GOAL_TASK.format(options=listed, given=told), 60, must="target")
            at = read_.get("target") if read_.get("target") in results else None
            s.add_check(
                "그 결과가 적힌 열", at or "분명하지 않음. 맞힐 값을 정할 때 여쭙니다", GUESS if at else UNSEEN, AI
            )
            s.save_decision(goal_target=at or "")
        elif told:
            s.save_decision(goal_target=asks[told], goal_picked=True)
        s.save_decision(goal=told, goal_guess="" if told else a["value"] or "")
        s.add_check("알고 싶은 것", told or a["value"], *((OK, PERSON) if told else (GUESS, AI)))
    else:
        a = s.ask_person(
            {
                "id": "goal",
                "kind": "meaning",
                "title": "이 자료로 무엇을 알고 싶으신가요?",
                "guess": guess,
                "suggest": guess or None,
                "why": (f"이 표는 '{about}' (으)로 보입니다. " if about else "")
                + "이 답을 보고 맞힐 값과 주제를 고릅니다.",
                "effects": {
                    "yes": "이 목적으로 뒤 단계에 넘깁니다.",
                    "no": "이 짐작은 쓰지 않습니다. 맞힐 값은 뒤에서 직접 고르시게 됩니다.",
                    "unknown": "AI 짐작을 '추정'으로 적습니다." if guess else "목적을 모르는 채로 넘깁니다.",
                },
            }
        )
        if a is None:
            return
        told = (a["value"] or "") if a["how"] != "unknown" else ""
        s.save_decision(goal=told, goal_guess=guess if a["how"] == "unknown" else "")
        text = told or (guess if a["how"] == "unknown" else "")
        s.add_check(
            "알고 싶은 것", text or "모름", *((OK, PERSON) if told else (GUESS, AI) if text else (UNSEEN, NOBODY))
        )
    # 분석은 표에 적힌 값만으로 한다. 언제 예측하는지는 묻지 않는다
    s.save_decision(
        decided={"intent_when": {"value": "before", "why": "결과가 정해지기 전에 적힌 열로 결과를 맞히는 분석입니다."}}
    )
    s.add_chart("learn", charts.learn_and_guess())
    if not await s.settle_questions():
        return
    s.show_findings()
    goal = s.state.get("goal") or s.state.get("goal_guess") or "아직 모름"
    s.finish_substep(f"알고 싶은 것: {goal}", f"목적 = {goal}")


def _read_questions(said: Any, results: list[str]) -> dict[str, str]:
    """{물음: 답이 적힌 열} — 표에 있는 열을 바르게 가리킨 것만, 한 열에 하나씩."""
    out: dict[str, str] = {}
    for one in said if isinstance(said, list) else []:
        text, column = (shorten_line(one.get("ask")), one.get("target")) if isinstance(one, dict) else ("", None)
        if text and column in results and column not in out.values() and text not in out:
            out[text] = column
    return dict(list(out.items())[:3])


async def _note_exposure_column(s: SubstepWork, name: str, y: Any) -> None:
    """맞힐 횟수가 지켜본 시간·넓이만큼 커지는 표 — 많이 일어난 줄인지 오래 본 줄인지 횟수만으로는 모른다."""
    df, _ = s.get_table()
    report = s.get_report()
    skip = {name, *report["pii"], *(c["name"] for c in report["columns"] if c["role"] == "id")}
    known = (s.get_known_meanings() or {"columns": {}})["columns"]
    about = lambda c: (known.get(c) or {}).get("meaning") or "뜻 모름"  # noqa: E731
    for x in find_proportional_amounts(y, df, [c for c in map(str, df.columns) if c not in skip]):
        c = x["column"]
        task = OVER_TASK.format(target=name, meaning=about(name), column=c, about=about(c))
        if read_kind_word(await s.ask_ai(f"over:{name}:{c}", task, 100, must="is")) != "over":
            continue
        (a, low), (b, high) = x["low"], x["high"]
        text = (
            f"'{c}' 이(가) 클수록 '{name}' 도 그만큼 커짐. '{c}' 이(가) 약 {format_average(a)} 인 줄은 평균 "
            f"{low:,.1f},"
            f" 약 {format_average(b)} 인 줄은 평균 {high:,.1f}. 많이 일어난 줄인지 오래(넓게) 본 줄인지 이 "
            "값만으로는 모르므로,"
            f" 2단계에서 '{name}' 을(를) '{c}' 의 크기로 나누어 견주어야 함"
        )
        s.add_check(f"{name} 의 크기를 가르는 {c}", text, WARN, AI)
        s.save_decision(relations={f"over:{name}:{c}": {"columns": [name, c], "text": text}})


async def confirm_target(s: SubstepWork) -> None:
    plain = s.get_report(target=NO_TARGET)
    options = plain["target_options"]
    if not options:
        raise StopDiagnosisError("맞힐 값으로 쓸 수 있는 열이 없습니다. 결과가 적힌 열을 넣어 다시 올려 주세요.")
    goal = s.state.get("goal") or s.state.get("goal_guess") or ""
    task = TARGET_TASK.format(options=write_column_list(list_outcome_options(plain, goal), plain)) + (
        f"\n알고 싶은 것: {goal}" if goal else ""
    )
    refused = _explain_excluded_targets(s, plain)
    for c, why in refused.items():
        s.add_check(f"'{c}' 은(는) 고를 수 없음", why, WARN)
    pointed = s.state.get("goal_target") if s.state.get("goal_target") in options else None
    picked = pointed if s.state.get("goal_picked") else None
    if picked and not s.draft["ask_all"] and not {"target"} & {*s.draft["answers"], *s.draft["earlier"]}:
        s.add_check("맞힐 값을 정한 까닭", f"고르신 물음의 답이 '{picked}' 에 적혀 있음", OK, PERSON)
        await _confirm_target_values(s, picked, options, OK, PERSON)
        return
    said = {} if pointed else await s.ask_ai("target", task, 160, plain, must="target")
    if pointed:
        said = {"target": pointed, "why": f"적어 주신 '{goal}' 의 답이 이 열에 적혀 있습니다."}
    guess = said.get("target") if said.get("target") in options else None
    second = said.get("second") if said.get("second") in options else None
    guess, said, missing = await _check_target_answers_goal(s, guess, said, task, plain)
    if missing:
        s.add_check("알고 싶은 것의 답이 적힌 열", missing, WARN, AI)
    doubt = ""
    if guess and not missing:
        guess, second, doubt = await _check_target_kind(s, guess, second, goal, plain)
    meanings = meanings_of(s.get_known_meanings())
    order = [c for c in dict.fromkeys([guess, second, *options]) if c]
    likely = [c for c in (s.make_column_card(x) for x in (guess, second) if x) if c]
    a = s.ask_person(
        {
            "id": "target",
            "chart": {"type": "cards", "title": "AI 가 고른 후보", "cards": likely} if likely else None,
            "title": "어느 열의 값을 맞히고 싶으신가요?",
            "guess": name_with_meaning(guess, meanings) if guess else "",
            "suggest": guess,
            "why": f"{missing} 표에 있는 다른 결과를 고르시거나, 그 결과가 적힌 열을 넣어 다시 올려 주세요."
            if missing
            else doubt or f"AI 가 본 까닭: {shorten_line(said.get('why'))}"
            if guess and (doubt or said.get("why"))
            else "AI 가 고르지 못했습니다. 직접 골라 주세요."
            + "".join(f" '{c}' 은(는) {why}" for c, why in list(refused.items())[:2]),
            "options": [{"value": c, "label": name_with_meaning(c, meanings)} for c in order],
            "effects": {
                "yes": "이 열을 맞힐 값으로 정합니다.",
                "unknown": "AI 짐작으로 가되 판정을 '주의'로 둡니다."
                if guess
                else "맞힐 값을 정하지 못해 여기서 멈춥니다.",
            },
        }
    )
    if a is None:
        return
    if not a["value"]:
        raise StopDiagnosisError(f"맞힐 값(타겟)을 정하지 못했습니다. {missing or '결과가 적힌 열을 골라 주세요.'}")
    name = a["value"]
    if missing and a["how"] != "unknown" and f"'{name}'" in missing:
        # AI 가 아니라고 본 바로 그 열을 사람이 골랐다. '그 답이 아니다'라는 말을 사람의 답 뒤에 남기지 않는다
        missing = f"AI 는 적어 주신 '{goal}' 의 답이 적힌 열을 찾지 못했습니다. '{name}' 은(는) 직접 고르신 열입니다."
    s.save_decision(target=name, answers={"target": name} if a["how"] != "unknown" else {}, goal_missing=missing)
    if a["how"] == "unknown":
        s.save_decision(unknowns={"target": "무엇을 맞힐지"})
    await _confirm_target_values(s, name, options, *s.find_who_decided("target"))


async def _check_target_kind(
    s: SubstepWork, guess: str, second: str | None, goal: str, report: dict[str, Any]
) -> tuple[str, str | None, str]:
    """'떨어질지'처럼 되는지 안 되는지를 묻는데 잰 숫자를 골랐으면, 결과를 몇 가지로 적은 열과 견주어 다시 고른다."""
    facts = {c["name"]: c for c in report["columns"]}
    if not is_yes_no_goal(goal) or facts[guess]["kind"] != "number" or facts[guess]["n_unique"] <= SPLIT_KINDS:
        return guess, second, ""
    few = [c for c in report["target_options"] if 2 <= facts[c]["n_unique"] <= SPLIT_KINDS]
    if not few:
        return guess, second, ""
    df, meanings, hidden = s.get_table()[0], meanings_of(s.get_known_meanings()), report["pii"]
    lines = "\n".join(
        f"- {name_with_meaning(c, meanings)}: "
        f"{', '.join(df[c].dropna().map(format_as_text).value_counts().index[:SPLIT_KINDS])}"
        for c in few
        if c not in hidden
    )
    task = WHETHER_TASK.format(goal=goal, number=name_with_meaning(guess, meanings), lines=lines)
    said = await s.ask_ai("whether", task, 120, report, must="target")
    pick = said.get("target")
    # 뜻을 모르는 줄임말은 AI 도 판정인지 알아보지 못한다. 두 가지로만 적힌 열이 하나뿐이면 그 열을 먼저 보인다
    two = [c for c in few if facts[c]["n_unique"] == 2 and c not in hidden]
    if pick not in few and len(two) == 1 and two[0] in s.list_guessed_columns():
        values = ", ".join(map(format_as_text, df[two[0]].dropna().unique()))
        text = f"되고 안 되고를 물으셨는데 '{guess}' 은(는) 숫자입니다."
        text += f" 두 가지로만 적힌 열은 '{two[0]}'({values}) 하나입니다."
        return two[0], guess, f"{text} 뜻이 확실하지 않으니 값을 보고 골라 주세요."
    if pick not in few:
        return guess, second, f"'{guess}' 은(는) 숫자로 적은 값입니다. 되고 안 되고를 따로 적은 열은 찾지 못했습니다."
    why = f" AI 가 본 까닭: {get_note(said)}" if get_note(said) else ""
    return pick, guess, f"되고 안 되고를 물으셨는데 '{guess}' 은(는) 숫자이고 '{pick}' 은(는) 결과의 종류입니다.{why}"


async def _check_target_answers_goal(
    s: SubstepWork, guess: str | None, said: dict[str, Any], task: str, report: dict[str, Any]
) -> tuple[str | None, dict[str, Any], str]:
    """사람이 적은 목적의 답이 정말 그 열에 있는지 따진다. (권할 열, 까닭, 답이 없다면 그 사정).

    표에 답이 없는데도 가장 그럴듯한 열을 권하면, 알고 싶은 것과 상관없는 분석이 조용히 끝까지 간다.
    """
    goal, meanings, seen = s.state.get("goal"), meanings_of(s.get_known_meanings()), []
    if not goal or not guess:
        return guess, said, ""
    for _ in range(2):
        ask = ANSWERS_TASK.format(goal=remove_time_phrase(goal), column=name_with_meaning(guess, meanings))
        judged = await s.ask_ai(f"answers:{guess}", ask, 80, report, must="is")
        if read_kind_word(judged.get("is")) != "no":
            return guess, said, ""
        seen.append(guess)
        said = await s.ask_ai("target", task, 160, report, must="target")  # 가리킨 열이 아니면 표 전체에서 다시 고른다
        guess = said.get("target") if said.get("target") in report["target_options"] else None
        if not guess or guess in seen:
            break
    why = f" 가장 가까워 보이는 '{seen[0]}' 은(는) 그 답이 아닌 것으로 보입니다"
    why += f"({get_note(judged)})." if get_note(judged) and len(seen) == 1 else "."
    return None, said, f"적어 주신 '{goal}' 의 답이 적힌 열을 찾지 못했습니다.{why}"


def _explain_excluded_targets(s: SubstepWork, report: dict[str, Any]) -> dict[str, str]:
    """결과처럼 보이는데 맞힐 값으로 쓸 수 없는 열과 그 까닭 — 후보에서 말없이 빠지지 않게."""
    df, _ = s.get_table()
    wanted, out = s.state.get("goal_target"), {}
    for c in report["columns"]:
        name = c["name"]
        if name in report["target_options"] or name in report["pii"] or name not in df.columns:
            continue
        kinds = df[name].nunique()
        if name == wanted or 2 <= kinds <= MAX_KINDS and c["role"] not in ("id", "date"):
            why = explain_target_problem(df[name])
            if why:
                least = (
                    f" 가장 적은 종류는 {int(df[name].value_counts().iloc[-1]):,}건입니다."
                    if 2 <= kinds <= MAX_KINDS
                    else ""
                )
                out[name] = why + least
    return dict(list(out.items())[:5])


async def _ask_pile(s: SubstepWork, name: str, pile: dict[str, Any], options: list[str]) -> str | None:
    """맞힐 값이 한 값에 몰렸다 — 일어나는지와 얼마인지가 한 열에 섞였다. 무엇을 알고 싶은지는 사람이 정한다."""
    df, _ = s.get_table()
    hidden, meanings, v = s.get_report()["pii"], meanings_of(s.get_known_meanings()), pile["value"]
    known = drop_missing_marks(s, name)
    short = explain_target_problem(known.mask(known == pile["raw"]), "regression") is not None
    split = find_pile_splitters(df, name, pile["raw"], [c for c in df.columns if c not in hidden])
    better = next((x["column"] for x in split if x["pure"] and x["column"] in options), None)
    told = [
        f"'{x['column']}' 이(가) {', '.join(x['at'][:3])} 인 줄은 모두 {v} 입니다."
        if x["by"] == "kinds"
        else f"'{x['column']}' 의 빈칸과 {v} 이(가) 같은 줄에 있습니다."
        for x in split[:2]
    ]
    first = (
        {
            "value": "column:" + better,
            "label": f"어떤 줄이 {v} 이(가) 아닌지. {name_with_meaning(better, meanings)} 을(를) 맞힙니다",
        }
        if better
        else {"value": "whether", "label": f"어떤 줄이 {v} 이(가) 아닌지. {v} 인지 아닌지를 맞힙니다"}
    )
    offered = [
        first,
        # 줄이 모자라 맞힐 수 없는 것은 고르게 하지 않는다. 골라도 '할 수 없다'며 멈출 뿐이다
        *([] if short else [{"value": "some", "label": f"{v} 이(가) 아닌 {pile['rest']:,}줄에서 값이 얼마인지"}]),
        {"value": "all", "label": f"{v} 까지 모두 넣어 값이 얼마인지"},
    ]
    likely = first if better else None
    goal = s.get_person_notes().goal
    if not better and goal:  # '사고를 낼 계약을 알고 싶다'고 적었으면 그 말에서 짐작한다
        task = PILE_TASK.format(goal=goal, name=name_with_meaning(name, meanings), value=v)
        again = PILE_AGAIN.format(goal=goal, name=name_with_meaning(name, meanings), value=v)
        one = str((await s.ask_ai("pile:" + name, task, 20, must="pick")).get("pick"))
        two = str((await s.ask_ai("pile2:" + name, again, 20, must="pick")).get("pick"))
        at = {"1": "whether", "2": "some", "3": "all"}.get(one)
        # 보기 순서를 바꿔 두 번 물어 같을 때만 권한다 — 앞에 놓인 보기를 고르는 버릇이 있다
        same = at and at == {"3": "whether", "2": "some", "1": "all"}.get(two)
        likely = next((o for o in offered if o["value"] == at), None) if same else None
    a = s.ask_person(
        {
            "id": f"pile:{name}",
            "title": f"'{name}' 은(는) {pile['share']:.0%}가 {v} 입니다. 무엇을 알고 싶으신가요?",
            "guess": likely["label"] if likely else "",
            "suggest": likely["value"] if likely else None,
            "why": f"{pile['rows']:,}줄이 {v} 이고 {pile['rest']:,}줄만 다른 값입니다. {' '.join(told)} "
            f"{v} 이(가) 아닌지와, 아니라면 얼마인지는 서로 다른 물음입니다."
            + (f" {v} 이(가) 아닌 줄만으로 얼마인지 맞히기에는 줄이 모자랍니다." if short else ""),
            "options": offered,
            "chart": {
                "type": "cards",
                "title": "",
                "cards": [c for c in (s.make_column_card(name), better and s.make_column_card(better)) if c],
            },
            "effects": {"unknown": f"'{name}' 을(를) {v} 까지 모두 넣어 맞히는 것으로 두고 '확인 못 함'으로 적습니다."},
        }
    )
    if a is None:
        return None
    if a["how"] == "unknown":
        s.save_decision(unknowns={f"pile:{name}": f"'{name}' 의 {v} 을(를) 어떻게 볼지"})
        return "all"
    return str(a["value"])


def _add_to_person_goal(s: SubstepWork, goal: str) -> str:
    """사람이 적은 목적은 지우지 않는다. 고른 답은 그 뒤에 덧붙인다."""
    mine = s.get_person_notes().goal
    return mine if mine.endswith(f"({goal})") else f"{mine} ({goal})" if mine else goal


def drop_missing_marks(s: SubstepWork, name: str) -> Any:
    """맞힐 열에서 '값이 없다는 표시'라고 답한 값을 뺀 것. 표는 바꾸지 않고 볼 때만 뺀다."""
    y = s.get_table()[0][name]
    blank = {k.partition("=")[2] for k, v in (s.state.get("answers") or {}).items()
             if v == "missing" and k.startswith(f"code:{name}=")}  # fmt: skip
    return y.mask(y.map(format_as_text).isin(blank)) if blank else y


async def _confirm_target_values(s: SubstepWork, name: str, options: list[str], state: str, who: str) -> None:
    """맞힐 값을 정한 뒤 — 그 값의 뜻과 생김새를 확인하고, 결과가 아닌 값을 가린다."""
    if name != s.state.get("target"):
        s.save_decision(target=name, answers={"target": name})
    # 어떤 값이 '없다는 표시'인지부터 정한다. 모르는 값을 두고 '그 값인지 아닌지'를 물을 수는 없다
    for q in [q["id"] for q in s.list_open_questions() if q["id"].startswith(f"code:{name}=")]:
        if not await s.settle_questions(only=q):
            return
    y, aim = drop_missing_marks(s, name), ""
    was = (s.get_known_meanings() or {"columns": {}})["columns"].get(name)
    kind = get_column_type(y, was) if was else ""
    # 0·1·2 가 종류의 번호인 열. 값이 서넛뿐이면 센 수라고 알 때만 '일어났는지'를 묻는다
    count = is_count(y, (was or {}).get("meaning") or "")  # AI 가 '단계'를 센 수라고 적기도 해서 뜻과 값으로 다시 본다
    coded_kinds = y.nunique() <= SPLIT_KINDS and kind == "category" or y.nunique() < 4 and not count
    ready = await _settle_value_pile(s, name, coded_kinds, y, options, aim, state, who)
    if ready is None:
        return
    aim, name, state, who, y = ready
    if (first := s.state.get("goal_target")) and first != name:
        s.add_check(
            "목적과 맞힐 값", f"처음에는 '{first}' 을(를) 가리켰지만, 고르신 '{name}' 을(를) 따릅니다", WARN, who
        )
    s.save_decision(goal_target=name)
    counting = bool(aim) or is_count(
        y, ((s.get_known_meanings() or {"columns": {}})["columns"].get(name) or {}).get("meaning") or ""
    )
    if counting and is_number(y):  # 센 수이거나 0 이 아닌지·얼마인지를 이미 골랐다 — 종류인지 크기인지 다시 묻지 않는다
        s.save_decision(answers={"target_kind": "regression"})
        await _note_exposure_column(s, name, y)
    counts = y.dropna().value_counts()
    not_yet: list[Any] = []
    few = 2 <= len(counts) <= MAX_KINDS and name not in s.get_report()["pii"] and not counting
    known = (s.get_known_meanings() or {"columns": {}})["columns"].get(name) or make_unknown_meaning("")
    if few and not known.get("codes_by"):  # 맞힐 값의 뜻은 반드시 알고 간다
        coded = find_coded_columns(s.get_table()[0][[name]], {name: {**known, "type": kind or "category"}}, {})
        if name in coded:
            said = await s.ask_ai("codes:" + name, CODES_TASK.format(lines=f"1) {name}: {', '.join(coded[name])}"), 200)
            one = said.get("1") if isinstance(said.get("1"), dict) else {}
            if not ask_codes(s, name, known["meaning"], {v: clean_code_meaning(one, v) for v in coded[name]}):
                return
    _note_blank_results(s, y, name)
    if few:
        ready = await _ask_final_values(s, counts, name, y)
        if ready is None:
            return
        b, not_yet = ready
    elif one := s.make_column_card(name):
        s.add_chart("result", {"type": "cards", "title": "맞힐 값의 생김새", "cards": [one]})
    _skip_known_repeats(s)
    if not await s.settle_questions():
        return
    result = s.get_report()["target"] or {}
    s.add_check("맞힐 값(타겟)", name_with_meaning(name, meanings_of(s.get_known_meanings())), state, who)
    aims = s.state.get("target_aim") or {}  # 고른 답에 따라 뺀 줄을 '값이 빈 줄'이라고 적지 않는다
    aims = aims if aims.get("column") == name else {}
    s.add_check(
        "맞히는 방식",
        {
            "whether": f"{aims.get('value')} 인지 아닌지를 맞힘",
            "some": f"{aims.get('value')} 이(가) 아닌 줄에서 숫자의 크기를 맞힘",
        }.get(aims.get("aim"))
        or {"classification": "종류 가운데 하나를 맞힘", "regression": "숫자의 크기를 맞힘"}.get(
            result.get("type"), "아직 정하지 못함"
        ),
        OK if result.get("type") else UNSEEN,
    )
    if few and b["how"]:
        s.add_check("최종 결과가 아닌 값", ", ".join(not_yet) or "없음", *s.find_who_decided(f"final:{name}"))
    s.show_findings(skip=("target_missing",) if aims.get("aim") == "some" else ())
    _recall_target_doubts(s, name)
    left = s.get_report()["target"].get("rows", None) if result else None
    rows = left or int(y.notna().sum()) - sum(
        int(k) for v, k in zip(map(format_as_text, counts.index), counts, strict=True) if v in not_yet
    )
    s.finish_substep(f"'{name}' 이(가) 맞힐 값입니다. 결과가 적힌 줄은 {rows:,}줄입니다.", f"타겟 = {name}, {rows:,}줄")


async def _ask_final_values(s: SubstepWork, counts: Any, name: str, y: Any) -> tuple[dict[str, Any], list[Any]] | None:
    """타겟의 값 가운데 아직 결과가 아닌 것이 있는지 묻는다. (들은 답, 결과가 아닌 값)을 준다. 답을 기다리면 없음."""
    values = [format_as_text(v) for v in counts.index]
    listing = "\n".join(
        f"{n}) {v}: {int(k):,}건{_describe_blank_with(s, name, v)}"
        for n, (v, k) in enumerate(zip(values, counts, strict=True), 1)
    )
    task = FINAL_TASK.format(target=name, values=listing)
    read_ = await s.ask_ai("final:" + name, task, 40 * len(values) + 60, names=values)
    # 예·아니요 짝은 둘 다 결과다. '아니요' 를 아직 결과가 아니라고 하면 한쪽 결과가 통째로 사라진다
    clear = is_yes_no(values) or all(read_kind_word(read_.get(str(n))) == "final" for n in range(1, len(values) + 1))
    doubt = [v for n, v in enumerate(values, 1) if read_kind_word(read_.get(str(n))) == "not_yet" and not clear]
    # 값이 무엇을 뜻하는지 모르면 아직 결과가 아니라고 볼 근거도 없다. 남는 결과가 하나뿐인 답은 권하지 않는다
    named = (s.state.get("codes") or {}).get(name)
    unread = {v for v in doubt if named is not None and not named["means"].get(v)}
    doubt = [v for v in doubt if v not in unread]
    if doubt and len(values) - len(doubt) < 2:  # 두 값 가운데 하나를 빼라고 권하면 배울 결과가 남지 않는다
        unread, doubt = unread | set(doubt), []  # AI 가 의심한 것을 '모두 결과'로 뒤집어 권하지도 않는다
    doubtful = sum(int(k) for v, k in zip(values, counts, strict=True) if v in doubt)
    whys = [
        f"'{v}': {get_note(read_.get(str(n)))}"
        for n, v in enumerate(values, 1)
        if v in doubt and get_note(read_.get(str(n)))
    ]
    if len(values) == 2 and clear:  # 두 가지 결과가 모두 분명하다 — 묻지 않고 보여 주기만 한다
        s.add_check("두 값 모두 나온 결과인가", f"{', '.join(values)}. 묻지 않고 이렇게 보았습니다", GUESS, AI)
    b = (
        {"how": "", "value": []}
        if len(values) == 2 and clear
        else s.ask_person(
            {
                "id": f"final:{name}",
                "chart": _make_kinds_chart(name, values, counts, doubt),
                "kind": "multi",
                "title": f"'{name}' 의 값 가운데 아직 결과가 나오지 않은 것이 있나요?",
                "guess": f"{', '.join(doubt)} 은(는) 아직 결과가 아닙니다"
                if doubt
                else ""
                if unread
                else "없습니다. 모두 나온 결과입니다",
                "suggest": doubt or (None if unread else [NOTHING]),
                "why": "'진행 중'이나 '모름' 같은 값은 결과가 아닙니다. "
                "줄은 그대로 두고, 어떤 값이 그런지만 적습니다."
                + (f" AI 가 본 까닭: {' / '.join(whys)}" if whys else ""),
                "options": [
                    {"value": NOTHING, "label": "없습니다. 모두 나온 결과입니다"},
                    *({"value": v, "label": f"{v} ({int(k):,}줄)"} for v, k in zip(values, counts, strict=True)),
                ],
                "effects": {
                    "yes": f"그 {doubtful:,}줄을 '결과가 아직 없음'으로 적습니다. 지우지 않습니다."
                    if doubt
                    else "모두 결과로 적습니다.",
                    "unknown": "모두 결과로 두고 판정을 '주의'로 둡니다."
                    if unread or len(values) - len(doubt) < 2
                    else "AI 짐작대로 하되 판정을 '주의'로 둡니다.",
                },
            }
        )
    )
    if b is None:
        return None
    if b["how"] == "unknown":
        s.save_decision(unknowns={f"final:{name}": f"'{name}' 의 어느 값이 최종 결과인지"})
    not_yet = [v for v in values if v in (b["value"] or [])]
    if b["how"] == "unknown" and len(values) - len(not_yet) < 2:
        not_yet = []  # 모른다고 했는데 AI 의 짐작만으로 멈추지 않는다
        s.add_check("두 값 모두 나온 결과인가", "확인하지 못해 두 값을 모두 결과로 둡니다", UNSEEN, NOBODY)
    if len(values) - len(not_yet) < 2:
        raise StopDiagnosisError(f"'{name}' 에 나온 결과가 한 가지뿐이라 무엇이 결과를 가르는지 알 수 없습니다.")
    _mark_non_results(s, name, y, not_yet)
    s.add_chart("result", _make_kinds_chart(name, values, counts, not_yet))
    return b, not_yet


def _note_blank_results(s: SubstepWork, y: Any, name: str) -> None:
    """타겟이 빈 줄이 다른 열의 한 값과 꼭 맞아떨어지면 그 사실을 적는다."""
    # 한 가지 값이나 날짜만 적힌 열의 빈칸은 '아니오'일 수 있다. 그때는 답이 있는 줄이다
    apart = not can_mean_absence(y) and find_blank_links(s.get_table()[0], [name, *_list_other_columns(s, name)]).get(
        name, {}
    ).get("when")
    if apart:
        d, v = apart[0]
        s.add_check(
            f"{name} 이(가) 빈 줄",
            f"{int(y.isna().sum()):,}줄 모두 '{d}' 이(가) "
            f"{'가린 값' if d in s.get_report()['pii'] else format_as_text(v)} 인 줄. "
            "결과가 적혀 있지 않아 배우는 데 쓸 수 없음. 배우는 줄에는 그런 경우가 하나도 없음",
            WARN,
        )


async def _settle_value_pile(
    s: SubstepWork, name: str, coded_kinds: Any, y: Any, options: list[str], aim: str, state: str, who: str
) -> tuple[str, str, str, str, Any] | None:
    """한 값(0 등)에 몰린 타겟이면 그 값인지 아닌지를 볼지, 크기를 볼지 묻는다. 답을 기다리면 없음."""
    if name not in s.get_report()["pii"] and not coded_kinds and (pile := find_value_pile(y)):
        aim = await _ask_pile(s, name, pile, options) or ""
        if not aim:
            return None
        if aim.startswith("column:"):
            s.add_check("처음 고른 열", f"{name}. {pile['value']} 인지 아닌지를 알고 싶다고 하셔서 바꿈", OK, PERSON)
            name, aim, state, who = aim.removeprefix("column:"), "", OK, PERSON
            goal = f"{name_with_meaning(name, meanings_of(s.get_known_meanings()))} 알아내기"
            s.save_decision(target=name, answers={"target": name}, goal=_add_to_person_goal(s, goal), goal_target=name)
            y = drop_missing_marks(s, name)
        else:
            s.save_decision(target_aim={"column": name, "value": pile["value"], "aim": aim})
            if aim != "all":
                what = name_with_meaning(name, meanings_of(s.get_known_meanings()))
                goal = (
                    f"{what} 이(가) {pile['value']} 인지 아닌지 알아내기"
                    if aim == "whether"
                    else f"{what} 이(가) {pile['value']} 이 아닐 때 얼마인지 알아내기"
                )
                s.save_decision(goal=_add_to_person_goal(s, goal), goal_target=name)
            if aim == "some":
                _mark_non_results(s, name, y, [pile["value"]])
    return aim, name, state, who, y


def _recall_target_doubts(s: SubstepWork, name: str) -> None:
    """앞 단계에서 맞힐 값에 대해 찾아 둔 것을 다시 꺼낸다. 답이 믿을 만하지 않으면 무엇을 배워도 틀린다."""
    answers = s.state.get("group_answers") or {}
    for key, x in (s.state.get("relations") or {}).items():
        kind, _, rest = key.partition(":")
        if kind not in ("group", "level", "days_off") or name not in x["columns"]:
            continue
        # 옆 열을 두고 한 말에 맞힐 값이 견줄 거리로만 나온 것은 맞힐 값의 문제가 아니다
        if x["columns"][0] != name and kind == "group":
            continue
        if x.get("same") == "real" or answers.get(rest) == "real":
            continue
        s.add_check(f"맞힐 값 '{name}' 에서 살펴볼 것", x["text"].removeprefix(f"{name}: "), WARN)
        s.save_decision(relations={key: {**x, "warn": True}})
    told = " ".join(c["text"] for c in s.checks)
    hidden = s.get_report()["pii"]
    df = s.get_table()[0].assign(**{name: drop_missing_marks(s, name)})
    df = keep_filled_rows(s, df)
    seen = [str(c) for c in df.columns if str(c) not in hidden]
    doubts = [("not_settled", f"{x['column']} 와(과) 결과", x) for x in find_unsettled_results(df, name, seen)]
    doubts += [
        ("answered_twice", f"{x['column']} 이(가) 겹친 줄의 결과", x) for x in find_conflicting_results(df, name, seen)
    ]
    if (x := find_blank_targets(df, name, seen)) and x["column"] not in told:
        doubts.append(("blank_answers", f"{x['column']} 에 몰린 빈 결과", x))
    for code, title, x in doubts:
        s.add_check(title, x["text"], WARN)
        s.save_decision(
            relations={f"{code}:{x['column']}": {"columns": [x["column"], name], "text": x["text"], "warn": True}}
        )
    for x in find_different_judges(
        df, name, [str(c) for c in df.columns if str(c) not in hidden], meanings_of(s.get_known_meanings())
    ):
        if f"{x['rows']:,}줄" in told and x["column"] in told:  # 한 가지로만 적힌 곳이라고 이미 말했다
            continue
        # 한 줄도 빠짐없이 같으면 우연이 아니다. 그곳이 결과를 적지 않았을 수 있다
        s.add_check(f"{x['column']} 에 따른 결과", x["text"], WARN if x["all"] else GUESS)
        s.save_decision(
            relations={f"apart:{x['column']}": {"columns": [x["column"], name], "text": x["text"], "warn": x["all"]}}
        )


def _skip_known_repeats(s: SubstepWork) -> None:
    """같은 값이 되풀이되는 까닭을 이미 아는 열은 '하나하나를 가리키나요?'라고 다시 묻지 않는다."""
    known, told = (s.get_known_meanings() or {"columns": {}})["columns"], s.state.get("answers") or {}
    df = s.get_table()[0]
    for q in s.list_open_questions():
        head, _, c = q["id"].partition(":")
        if head != "entity" or c not in df.columns:
            continue
        if told.get(f"pii:{c}") == "keep":
            s.save_decision(answers={q["id"]: "group"})
            s.add_check(f"{c} 이(가) 같은 줄", "앞에서 분류 값이라고 하셔서, 묶어 부르는 이름으로 봄", OK, PERSON)
        elif is_number(df[c]) and (known.get(c) or {}).get("type") in ("amount", "rate", "count"):
            s.save_decision(answers={q["id"]: "none"})
            s.add_check(f"{c} 이(가) 같은 줄", "크기를 적은 숫자라 우연히 같은 값으로 봄", GUESS, AI)


def _mark_non_results(s: SubstepWork, name: str, y: Any, not_yet: list[str]) -> None:
    """결과가 아닌 값을 적어 둔다(줄은 그대로 둔다). 전처리가 읽도록 이미 있는 답의 모양으로 적는다."""
    if not not_yet:
        return
    if is_number(y):
        s.save_decision(answers={f"code:{name}={v}": "missing" for v in not_yet})
        return
    s.save_decision(
        extra={
            f"final:{name}": {
                "column": name,
                "doubt": "wrong",
                "values": not_yet,
                "why": "최종 결과가 아니라고 확인한 값",
            }
        },
        answers={f"agent:{name}": "missing"},
    )


def _make_kinds_chart(name: str, values: list[str], counts: Any, not_yet: list[str]) -> dict[str, Any]:
    rows = [(v, int(k), "off" if v in not_yet else "a") for v, k in zip(values, counts, strict=True)]
    return charts.make_bar_chart(
        f"'{name}' 의 값마다 줄 수", "줄", rows, "회색은 최종 결과가 아닌 값" if not_yet else ""
    )


def _list_other_columns(s: SubstepWork, name: str) -> list[str]:
    return [str(c) for c in s.get_table()[0].columns if str(c) != name]


def _describe_blank_with(s: SubstepWork, name: str, value: str) -> str:
    """이 값이 적힌 줄에서만 비어 있는 열 — 앞 단계에서 본 사실을 함께 보인다."""
    df, _ = s.get_table()
    links = find_blank_links(df, [str(c) for c in df.columns])
    with_it = [c for c, k in links.items() if any(d == name and format_as_text(v) == value for d, v in k["when"])]
    return f" (이 값인 줄에서만 {', '.join(with_it[:3])} 이(가) 모두 비어 있음)" if with_it else ""
