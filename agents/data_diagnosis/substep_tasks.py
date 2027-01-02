"""1단계의 세부 단계 15개가 하는 일. 어떤 표든 같은 것을 보고, 애매하거나 모르는 것만 사람에게 확인받는다.

함수는 답이 올 때마다 처음부터 다시 불린다(``substep_work.SubstepWork``).
AI 에게는 단계마다 좁은 질문 하나만 하고, 짐작은
사람이 확인하기 전까지 짐작으로 적는다. 특정 자료에만 맞는 규칙은 여기에 더하지 않는다.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection
from typing import Any

import pandas as pd

from agents.data_diagnosis.ai_report import meanings_of, trusted_report
from agents.data_diagnosis.file_checks import (
    check_column_formats,
    check_file,
    check_personal_data,
    check_reading,
    join_files,
    keep_filled_rows,
)
from agents.data_diagnosis.final_check import describe_for_next_stage, set_told_times, take_told_names
from agents.data_diagnosis.meaning_checks import COLUMNS_AT_ONCE, LOOKED_AT, check_row_meaning, confirm_column_meanings
from agents.data_diagnosis.odd_value_checks import check_odd_values
from agents.data_diagnosis.substep_text import name_with_meaning, read_kind_word, shorten_line
from agents.data_diagnosis.substep_work import (
    AI,
    CALC,
    GUESS,
    MADE,
    NOBODY,
    OK,
    UNSEEN,
    WARN,
    ReturnToSubstepError,
    StopDiagnosisError,
    SubstepWork,
    find_matching_name,
)
from agents.data_diagnosis.target_confirmation import confirm_purpose, confirm_target, drop_missing_marks
from agents.data_diagnosis.topic_choice import fill_topics, read_topic, suggest_topics
from agents.data_diagnosis.value_and_blank_checks import check_blanks, write_value_meanings
from pipelines.tabular_ml.diagnosis import substep_charts as charts
from pipelines.tabular_ml.diagnosis.column_names import use_meanings
from pipelines.tabular_ml.diagnosis.column_relations import (
    find_blanks_by_result,
    find_conflicting_answers,
    find_dependent_columns,
    find_fixed_results,
    find_revealing_values,
)
from pipelines.tabular_ml.diagnosis.data_description import describe_data, list_far_values
from pipelines.tabular_ml.diagnosis.date_and_number_patterns import (
    convert_to_dates,
    find_actual_after_plan,
    is_earlier,
    is_planned,
)
from pipelines.tabular_ml.diagnosis.diagnosis_report import NOTHING
from pipelines.tabular_ml.diagnosis.leak_questions import WORKED_OUT
from pipelines.tabular_ml.diagnosis.substep_list import STEPS
from pipelines.tabular_ml.diagnosis.target_checks import AFTER_RESULT, UNDATED
from pipelines.tabular_ml.diagnosis.target_meaning import format_as_text
from pipelines.tabular_ml.diagnosis.target_value_pile import (
    find_columns_written_together,
    find_pile_splitters,
    find_value_pile,
)
from pipelines.tabular_ml.diagnosis.time_oddities import find_copied_from_next
from pipelines.tabular_ml.diagnosis.value_part_oddities import (
    find_filled_for_one_result,
    find_revealing_gaps,
    find_revealing_parts,
)

TELLS_SOME = 0.3  # 열 하나로 이만큼 맞히면 우연한 관계가 아니다


SPLIT_ANSWERS = "AI 에게 여러 번 물었더니 결과보다 먼저인지 나중인지 답이 갈림"


RARE = 0.05  # 이보다 적게 일어나는 결과는 드문 것이다


LATE_TASK = """[할 일] 표에 이미 적혀 있는 열 가운데, 맞힐 열 '{target}' 의 결과를 보고 나서 적은 열을 모두 고릅니다.
한 줄은 '{row}' 입니다.
결과를 정하는 동안 늘어나거나, 결과가 정해진 다음에 적은 값이라 결과를 그대로 알려 주는 열입니다.
결과가 정해지기 전에 적은 열은 넣지 않습니다.
{lines}
위 열을 하나씩 모두 살피고 고릅니다. 없으면 빈 목록입니다.
답: {{"later": ["열 이름", …]}}"""


# 골라 보라고만 하면 놓치는 열이 있고, 한 열씩만 가리게 하면 다른 열을 놓친다. 둘을 함께 묻고 표를 센다
LATE_EACH_TASK = """[할 일] 맞힐 열은 '{target}' 입니다. 한 줄은 '{row}' 입니다.
아래 열마다, 그 값이 '{target}' 의 결과를 알기 전에 이미 정해져 있었는지 한 열씩 가립니다.
- 전: 결과와 상관없이 먼저 정해지거나 적힌 값
- 뒤: 결과를 정하는 동안 늘어나거나, 결과와 함께 나오거나, 결과를 보고 나서 적은 값
- 모름: 이름과 값만으로는 어느 쪽인지 알 수 없다
{lines}
답: {{"1": "전", "2": "뒤", …}}"""


# 고른 열만 언제 적히는지부터 적고 판정한다. 까닭을 판정 뒤에 적게 하면 '결과가 아니다'라고 쓰고도 남는다
LATE_CHECK_TASK = """[할 일] 아래 열이 맞힐 열 '{target}' 의 결과를 이미 담고 있는지 한 열씩 확인합니다.
한 줄은 '{row}' 입니다.
{lines}
열마다 먼저 when 에 그 값이 언제 무엇을 보고 적히는지 한 구절로 적고, 그것에 맞게 is 를 고릅니다.
- before: 결과가 나오기 전에 이미 정해지거나 적힌 값이다
- after: 결과를 정하는 동안 늘어나거나, 결과와 함께 나오거나, 결과를 보고 나서 적은 값이다
답: {{"1": {{"when": "…", "is": "before 또는 after"}}, …}}"""


async def find_late_columns(s: SubstepWork) -> None:
    """결과를 그대로 알려 주는 열을 찾아 적는다. 열은 모두 그대로 두고, 뺄지는 2단계가 살펴 정한다."""
    report, name = s.get_report(), s.state["target"]
    meanings = meanings_of(s.get_known_meanings())
    # 사람이 알려 준 값의 뜻(J=막음)은 언제 적은 값인지도 말해 준다
    for c, k in s.get_known_meanings()["columns"].items():
        if k.get("codes_by") == "person" and 0 < len(k["codes"]) <= 4 and meanings.get(c):
            meanings[c] += f": {write_value_meanings(k['codes'])}"
    shaky = s.list_guessed_columns()
    meanings |= {c: f"{meanings[c]} (짐작한 뜻)" for c in shaky if meanings.get(c)}
    columns = report["inputs"]
    every = [str(c["name"]) for c in report["columns"]]
    row = s.state.get("row") or "한 건"
    reasons: dict[str, str] = {}
    votes, alone = await _vote_late_columns(s, columns, meanings, row, name, report, every)
    when: dict[str, str] = {}  # 열 → 결과보다 먼저 적히나(before) 나중에 적히나(after). 모르면 없다

    async def look_when(key: str, picked: list[str]) -> dict[str, str]:
        """열마다 언제 적히는지 AI 에게 묻는다. {열: 언제 무엇을 보고 적는지}."""
        lines = "\n".join(f"{n}) {name_with_meaning(c, meanings)}" for n, c in enumerate(picked, 1))
        task = LATE_CHECK_TASK.format(row=row, target=name, lines=lines)
        said, texts = await s.ask_ai(key, task, 60 * len(picked) + 60, report, picked), {}
        for n, c in enumerate(picked, 1):
            if (one := said.get(str(n))) and read_kind_word(one) in ("before", "after"):
                when[c] = read_kind_word(one)
                texts[c] = shorten_line(one.get("when")) if isinstance(one, dict) else ""
        return texts

    picked, telling, texts = await _settle_late_votes(votes, report, columns, look_when, when, alone, reasons)
    after = {c for c in reasons if when[c] == "after"}
    y = s.get_table()[0][name]
    if pile := find_value_pile(y):  # 몰린 값인지 아닌지를 그대로 말해 주는 열
        for x in find_pile_splitters(s.get_table()[0], name, pile["raw"], columns):
            sign = f"{', '.join(x['at'][:3])} 인" if x["by"] == "kinds" else "비어 있는(또는 적힌)"
            text = f"{sign} 줄은 '{name}' 이(가) 모두 {pile['value']}"
            reasons[x["column"]] = f"{text} / {reasons[x['column']]}" if x["column"] in reasons else text
    s.save_decision(answers={"future_cols": [NOTHING]})
    # 계산이 짚은 열도 적는다. 답은 '그대로 둔다'로만 적어, 1단계가 열을 빼는 일이 없게 한다
    after = _note_telling_columns(s, picked, texts, when, reasons, after)
    _note_blanks_by_result(s, report, reasons, name)
    # 계산으로만 짚은 열은 관계가 강하다는 것만 안다. 언제 적히는지를 따로 묻고, 답이 없으면 모른다고 적는다
    if fresh := [c for c in reasons if c not in after and c not in when]:
        for c, text in (await look_when("late:strong", fresh)).items():
            reasons[c] += f" / AI: {text}" if text else ""
    _add_reasons_from_other_columns(s, reasons, columns, shaky, meanings, when, name)
    _add_reasons_from_values(s, columns, shaky, reasons, when, report, name)
    _drop_weak_reasons(s, reasons, when, votes, meanings)
    # 한 번도 답을 받지 못했다. 먼저 적은 값이라고 하지 않는다
    for c in (c for c in columns if not votes[c] and c not in reasons):
        reasons[c], when[c] = "AI 의 답을 받지 못해 언제 적은 값인지 확인하지 못함", "unknown"
    after |= {c for c in reasons if when.get(c) == "after"}
    set_told_times(s, columns, reasons, when, after)
    s.save_decision(
        look_into=reasons, look_when={c: "after" if c in after else when.get(c, "unknown") for c in reasons}
    )
    _note_late_divisors(s, reasons, name, after)
    _replace_late_time_column(s, after)
    _note_fixed_results(s, name, after, columns)
    if not await s.settle_questions():
        return
    _show_late_columns(s, reasons, telling, name, columns, after, when)


def _show_late_columns(
    s: SubstepWork,
    reasons: dict[str, str],
    telling: set[str],
    name: str,
    columns: list[str],
    after: set[str],
    when: dict[str, str],
) -> None:
    """살펴볼 열과 까닭을 그래프와 글로 보이고 이 단계를 끝낸다."""
    result = s.get_report()["target"] or {}
    scores = result.get("scores") or {}
    order = sorted(reasons, key=lambda c: -float(scores.get(c) or 0))
    strongly = {*telling, *(c for c in reasons if f"leak:{c}" in s.state["answers"])}
    s.add_chart("power", charts.make_column_power_chart(name, scores, columns, order))
    s.add_chart("late", charts.make_used_columns_chart(name, [c for c in columns if c not in reasons], order))
    # 위에서 까닭과 함께 적은 열을 '찾은 것'으로 한 번 더 적지 않는다
    found = {f["columns"][0] for f in s.get_report()["findings"] if len(f["columns"]) == 1 and f["level"] != "info"}
    late_ones, strong = [c for c in order if c in after], [c for c in order if c not in after]
    for c in order:
        before = when.get(c) == "before"
        what = (
            "결과를 보고 적은 값"
            if c in after
            else ("결과와 관계가 아주 강한 값, " if c in strongly and not reasons[c].startswith(UNDATED) else "")
            + ("결과보다 먼저 적힌 값으로 보임" if before else "결과보다 먼저 적었는지 모르는 값")
        )
        # 결과가 다른 열의 셈으로 그대로 나오면 짐작이 아니라 계산으로 안 것이다
        s.add_check(f"{c} ({what})", reasons[c], WARN if c in found or WORKED_OUT in reasons[c] else GUESS)
    rest = [c for c in columns if c not in reasons]
    names = ", ".join(rest[:12]) + (f" 외 {len(rest) - 12}개" if len(rest) > 12 else "")
    text = "결과보다 먼저 적은 값으로 보고, 결과를 그대로 알려 주는 모습도 보이지 않음"
    s.add_check(f"나머지 열 {len(rest)}개", f"{names}. {text}" if rest else "없음", GUESS)
    s.show_findings(skip=("excluded",), told=set(order))
    s.finish_substep(
        " ".join(
            [
                *([f"결과를 보고 적은 것으로 보이는 열: {', '.join(late_ones)}."] if late_ones else []),
                *([f"더 살펴볼 열: {', '.join(strong)}."] if strong else []),
                "빼지 않고 2단계에서 살펴보게 적어 둡니다.",
            ]
        )
        if order
        else "결과를 그대로 알려 주는 열은 보이지 않습니다.",
        f"2단계에서 살펴볼 열 {len(order)}개",
    )


def _note_fixed_results(s: SubstepWork, name: str, after: set[str], columns: list[str]) -> None:
    """같은 일의 결과가 서로 다르게 적힌 줄과, 결과가 한 가지로 정해진 줄을 적는다."""
    twice = next((f["columns"] for f in s.get_report()["findings"] if f["code"] == "time_twice"), None)
    if twice and (
        x := find_conflicting_answers(
            keep_filled_rows(s, s.get_table()[0]), name, twice, {*after, *s.get_report()["pii"]}
        )
    ):
        text = (
            f"{', '.join(twice)} 이(가) 같은 {x['groups']:,}묶음 가운데 {x['differ']:,}묶음은 '{name}' 이(가) 서로 다름"
            + (" (나머지 열은 거의 같음)" if x["alike"] else "")
            + ". 같은 일을 두 번 적었다면 어느 답이 맞는지 정해야 함"
        )
        s.add_check(f"'{name}' 이(가) 엇갈리는 줄", text, WARN)
        s.save_decision(relations={"two_answers": {"columns": [*twice, name], "text": text, "warn": True}})
    # 날마다 똑같이 나눈 값이면 그날 날씨만으로도 결과가 하나로 정해져 보인다. 까닭은 이미 적었다
    shared = any(k.startswith(f"group:{name}:flat") for k in s.state.get("relations") or {})
    for x in (
        []
        if shared
        else find_fixed_results(keep_filled_rows(s, s.get_table()[0]), name, [c for c in columns if c not in after])
    ):
        c, value, result = x["column"], s.show_value(x["column"])(x["value"]), s.show_value(name)(x["result"])
        text = (
            f"'{c}' 이(가) {value} 인 {x['rows']:,}줄은 '{name}' 이(가) 모두 {result} (나머지 줄에서는 "
            f"{x['usual']:.0%}). 일어나지 않은 것이 아니라 일어날 수 없던 줄(쉰 날 등)일 수 있음. "
            "2단계에서 따로 견줄 것"
        )
        s.add_check(f"{c} 이(가) {value} 인 줄", text, WARN)
        s.save_decision(relations={f"fixed:{c}": {"columns": [c, name], "text": text, "warn": True}})


def _note_late_divisors(s: SubstepWork, reasons: dict[str, str], name: str, after: set[str]) -> None:
    """결과를 보고 적은 양으로는 나누어 견주지 않는다고 적는다."""
    # 결과와 함께 적은 양(다 쓴 미끼)은 지켜본 크기가 아니다. 그것으로 나누라고 하지 않는다
    for by in reasons:
        if not (over := (s.state.get("relations") or {}).get(f"over:{name}:{by}")):
            continue
        when_told = "결과가 나온 뒤에 적은 값이라" if by in after else "결과보다 먼저 적었는지 알 수 없어"
        text = f"'{by}' 은(는) {when_told}, 그 크기로 나누어 견주는 데 쓰지 않음"
        s.add_check(f"{name} 의 크기를 가르는 열", text, OK, CALC)
        s.save_decision(relations={f"over:{name}:{by}": {**over, "text": text, "warn": False}})


def _drop_weak_reasons(
    s: SubstepWork,
    reasons: dict[str, str],
    when: dict[str, str],
    votes: dict[str, list[bool]],
    meanings: dict[str, str],
) -> None:
    """결과보다 먼저 정해지는 값으로 보이는 열은 살펴볼 열에서 빼고, 한 줄로 모아 적는다."""
    # 짚은 까닭이 '파일에 날짜가 없다'뿐이고 결과보다 먼저 정해지는 값이면(기계의 기종, 창고의 넓이) 살펴볼 열이 아니다
    # 그 열 하나로 답이 제법 갈리면 결과 뒤에 바뀐 값(지금의 등급)일 수 있다. AI 가 먼저라고 해도 남긴다
    alone_tells = (s.get_report()["target"] or {}).get("scores") or {}
    fixed_before = [
        c
        for c, why in reasons.items()
        if when.get(c) == "before" and why.startswith(UNDATED) and float(alone_tells.get(c) or 0) < TELLS_SOME
    ]
    # 고르라고 했을 때 AI 가 짚지 않았고 하나씩 따질 시간은 없었던 열도, 까닭이 그것뿐이면 한 줄로 모아 적는다
    not_seen = [
        c
        for c, why in reasons.items()
        if c not in when
        and votes.get(c)  # 한 번도 묻지 못한 열은 그대로 의심한다
        and why.startswith(UNDATED)
        and float(alone_tells.get(c) or 0) < TELLS_SOME
    ]
    # 이름이 '지난주 평균'이면 이 줄보다 앞선 값이다. AI 의 답이 갈렸다는 것만으로 의심하지 않는다
    earlier = [
        c
        for c, why in reasons.items()
        if when.get(c) == "unknown" and why == SPLIT_ANSWERS and is_earlier(f"{c} {meanings.get(c) or ''}")
    ]
    for c in (*fixed_before, *not_seen, *earlier):
        del reasons[c]
        when.pop(c, None)
    if fixed_before:
        names = ", ".join(fixed_before[:8]) + (f" 외 {len(fixed_before) - 8}개" if len(fixed_before) > 8 else "")
        text = f"{names}. 결과보다 먼저 정해지는 값으로 보임. 파일에 날짜가 없어 언제 적었는지는 확인하지 못함"
        s.add_check(f"다른 파일에서 붙인 열 {len(fixed_before)}개", text, GUESS)
    if not_seen:
        names = ", ".join(not_seen[:8]) + (f" 외 {len(not_seen) - 8}개" if len(not_seen) > 8 else "")
        text = f"{names}. 결과를 보고 적은 값으로 짚이지는 않음. 파일에 날짜가 없어 언제 적었는지는 확인하지 못함"
        s.add_check(f"다른 파일에서 붙인 열 {len(not_seen)}개 (확인 못 함)", text, UNSEEN, NOBODY)
    if fixed_before or not_seen:
        s.save_decision(undated=[*fixed_before, *not_seen])
    if earlier:
        s.add_check(
            f"지난 기간의 값 {len(earlier)}개", f"{', '.join(earlier[:8])}. 이 줄보다 앞선 때의 값으로 보임", GUESS
        )


def _add_reasons_from_values(
    s: SubstepWork,
    columns: list[str],
    shaky: Collection[str],
    reasons: dict[str, str],
    when: dict[str, str],
    report: dict[str, Any],
    name: str,
) -> None:
    """뜻이 흐린데 결과와 관계가 큰 열, 결과를 말해 주는 번호의 부분과 두 열의 차이를 까닭으로 더한다."""
    # 뜻을 짐작으로만 아는 열은 AI 가 '먼저 적은 값'이라고 해도 믿기 어렵다. 계산으로 관계가 크면 남긴다
    for c in (c for c in columns if c in shaky and c not in reasons):
        if (told := float(((s.get_report()["target"] or {}).get("scores") or {}).get(c) or 0)) >= TELLS_SOME:
            many = (s.get_known_meanings()["columns"].get(c) or {}).get("together")
            sure = "뜻을 여럿과 함께 한 번에 확인한 열인데" if many else "뜻이 확실하지 않은 열인데"
            reasons[c] = f"{sure} 이 열만으로 맞힌 정도가 {told:.0%}. 언제 적은 값인지 확인 필요"
            when[c] = "unknown"
    # 번호는 배우는 열이 아니라도, 앞 글자가 결과를 말해 주면 결과를 보고 붙인 번호다. 모든 열에서 본다
    open_ = [str(c) for c in s.get_table()[0].columns if str(c) not in report["pii"]]
    for x in find_revealing_parts(keep_filled_rows(s, s.get_table()[0]), name, open_):
        c = x["column"]
        s.add_check(f"{c} 의 {x['part']}와 결과", x["text"], WARN)
        s.save_decision(relations={f"part_tells:{c}": {"columns": [c, name], "text": x["text"], "warn": True}})
        if c in columns:
            reasons[c] = " / ".join(t for t in (x["text"], reasons.get(c)) if t)
            when[c] = "after" if when.get(c) == "after" else "unknown"
    dated = [str(d["name"]) for d in report["columns"] if d.get("kind") == "date" and str(d["name"]) in open_]
    ready = keep_filled_rows(s, s.get_table()[0])[[*open_]]
    for x in find_revealing_gaps(
        ready.assign(**{c: convert_to_dates(ready[c]) for c in dated if c != name}), name, open_
    ):
        s.add_check(f"{' 와(과) '.join(x['columns'])} 의 차이와 결과", x["text"], WARN)
        s.save_decision(
            relations={f"gap_tells:{':'.join(x['columns'])}": {"columns": [*x["columns"], name], "text": x["text"],
                                                               "warn": True}}
        )  # fmt: skip
        for c in (c for c in x["columns"] if c in columns):
            reasons[c] = " / ".join(t for t in (x["text"], reasons.get(c)) if t)
            when[c] = "after" if when.get(c) == "after" else "unknown"


def _add_reasons_from_other_columns(
    s: SubstepWork,
    reasons: dict[str, str],
    columns: list[str],
    shaky: Collection[str],
    meanings: dict[str, str],
    when: dict[str, str],
    name: str,
) -> None:
    """날짜의 앞뒤, 계산해 둔 열, 함께 비는 열, 같은 파일의 열로 알 수 있는 까닭을 더한다."""
    # 다른 날짜보다 늘 늦은 날짜처럼, 언제 적었는지를 말해 주는 계산도 까닭에 함께 적는다
    for f in s.get_report()["findings"]:
        if f["code"] != "later_date":
            continue
        c = f["columns"][0]
        # AI 는 먼저 적은 값이라는데 뜻부터 짐작이면 계산을 따른다. 뜻이 분명한 날(마감일, 예식일)은 미리 적은 앞날이다
        if c not in reasons and c in columns and c in shaky and not is_planned(f"{c} {meanings.get(c) or ''}"):
            reasons[c], when[c] = f["text"], "unknown"
        elif c in reasons:
            reasons[c] += f" / {f['text']}"
            if when.get(c) == "before":
                when[c] = "unknown"  # 먼저 적힌 값이라는 짐작과 어긋난다. 언제인지 모르는 것으로 둔다
    for c, text in _find_afterwards_columns(s, name, columns, meanings).items():
        reasons[c] = " / ".join(x for x in (text, reasons.get(c)) if x)
        if when.get(c) != "after":  # 사실만으로는 언제 적었는지 정하지 못한다. 먼저 적은 값이라고도 하지 않는다
            when[c] = "unknown"
    for c, x in _list_calculated_columns(s).items():  # 이 표의 값을 번호마다 계산해 둔 열을 그래도 붙였다
        if c in columns:
            reasons[c] = " / ".join(t for t in (x["text"], reasons.get(c)) if t)
            when[c] = "after" if x["of"] == name else "unknown"
    # 결과를 보고 적은 열이 정한 값일 때만 비거나 0 인 열은, 그 열과 함께 나중에 적은 것일 수 있다
    known_after = [c for c in reasons if when.get(c) == "after"]
    for x in find_columns_written_together(s.get_table()[0], [c for c in columns if c not in reasons], known_after):
        c = x["column"]
        reasons[c] = (
            f"{x['with']} 이(가) {', '.join(x['at'][:3])} 인 줄이 거의 그대로 {'0 임' if x['zero'] else '비어 있음'}. "
            f"{x['with']} 처럼 결과를 보고 적은 값일 수 있음"
        )
        when[c] = "unknown"
    # 다른 파일에서 붙인 열이 결과 뒤의 값이면(쌓인 이용액), 그 값으로 매긴 같은 파일의 열(회원 등급)도 그때의 값이다
    for part in (s.get_table()[1].get("combined") or {}).get("joined") or []:
        # 까닭이 '날짜가 없는 파일' 하나뿐이면 의심으로 치지 않는다. 그 뒤에 다른 까닭이 이어져 있으면 의심하는 열이다
        doubted = [
            c
            for c in part["columns"]
            if c in columns and any(not x.startswith(UNDATED) for x in reasons.get(c, UNDATED).split(" / "))
        ]
        for later in [c for c in part["columns"] if when.get(c) == "after" or c in doubted and when.get(c) != "before"]:
            rest = [c for c in part["columns"] if c in columns and reasons.get(c, UNDATED).startswith(UNDATED)]
            rest = [c for c in rest if when.get(c) != "after" and c not in doubted and later in columns]
            for c in find_dependent_columns(s.get_table()[0], later, rest):
                reasons[c] = f"같은 파일의 {later} 에 따라 거의 정해지는 값. {later} 처럼 결과가 나온 뒤의 값일 수 있음"
                when[c] = "unknown"


def _note_blanks_by_result(s: SubstepWork, report: dict[str, Any], reasons: dict[str, str], name: str) -> None:
    """결과에 따라 빈칸의 비율이 크게 다른 열을 적는다."""
    seen = [str(c) for c in s.get_table()[0].columns if str(c) not in report["pii"] and str(c) not in reasons]
    for x in find_blanks_by_result(s.get_table()[0], name, seen):
        text = f"{name} 이(가) {x['most']} 이면 {x['high']:.0%}, {x['least']} 이면 {x['low']:.0%} 가 비어 있음"
        s.add_check(f"{x['column']} 의 빈칸과 결과", text + ". 빈칸이 우연이 아닐 수 있음", WARN)
        s.save_decision(relations={f"blank_by_result:{x['column']}": {"columns": [x["column"], name], "text": text}})


def _note_telling_columns(
    s: SubstepWork,
    picked: set[str],
    texts: dict[str, str],
    when: dict[str, str],
    reasons: dict[str, str],
    after: set[str],
) -> set[str]:
    """그 열만으로 결과를 잘 맞히는 열을 까닭과 함께 적는다."""
    while fresh := {
        c: why for c, why in _find_revealing_columns(s.get_report()).items() if f"leak:{c}" not in s.state["answers"]
    }:
        for c, why in fresh.items():
            mine = f"AI: {texts[c]}" if c not in picked and texts.get(c) else ""
            if (
                AFTER_RESULT in why and when.get(c) == "unknown"
            ):  # 계산이 나중이라고 말한다. AI 의 갈린 답은 덧붙이지 않는다
                reasons.pop(c, None)
            reasons[c] = " / ".join(x for x in (why, reasons.get(c) or mine) if x)
            # 나중에 적은 값으로 골랐다가 먼저라고 했는데, 계산으로도 관계가 강하다. 어느 쪽인지 모른다
            if c in picked and when.get(c) == "before":
                when[c] = "unknown"
            if AFTER_RESULT in why:
                after |= {c}
                when[c] = "after"
        s.save_decision(answers={f"leak:{c}": "known" for c in fresh})
    return after


async def _settle_late_votes(
    votes: dict[str, list[bool]],
    report: dict[str, Any],
    columns: list[str],
    look_when: Callable[[str, list[str]], Awaitable[dict[str, str]]],
    when: dict[str, str],
    alone: set[str],
    reasons: dict[str, str],
) -> tuple[set[str], set[str], dict[str, str]]:
    """짚인 열이 언제 적히는지 한 번 더 묻고, 모은 답으로 '뒤·모름·먼저'를 정한다.

    (짚인 열, 계산이 짚은 열, 적은 까닭)을 준다.
    """
    # 한 번이라도 짚은 열은 언제 적히는지 따로 묻고, 넷 가운데 몇 번 '뒤'라고 했는지 센다.
    # 세 번이 넘거나 모두 그렇다고 해야 '뒤'다. 반을 넘지 못하면 버리고, 그 사이면 모름이다.
    # 한 번 물은 답을 그대로 믿으면 돌릴 때마다 다른 열이 나온다
    picked = {c for c, v in votes.items() if any(v)}
    telling = set(_find_revealing_columns(report))  # 계산이 짚은 열도 함께 묻는다
    texts = await look_when("late:check", some) if (some := [c for c in columns if c in picked | telling]) else {}
    for c in telling - picked:  # 세 번 모두 먼저라고 했다가 나중이라고 하면 모르는 것이다
        if when.get(c) == "after" and votes.get(c):
            when[c] = "unknown"
    for c in (c for c in columns if c in picked):
        last = when.get(c)
        ballots = [*votes[c], *([last == "after"] if last else [])]
        yes = sum(ballots)
        sure = yes >= 3 or yes == len(ballots) and yes > 1
        # 골라 보라고 하면 놓치는 열이 있다. 한 열씩 따져 '뒤'라고 한 열은 다른 답과 갈려도 말없이 버리지 않는다
        when[c] = "after" if sure else "unknown" if yes * 2 >= len(ballots) or c in alone else "before"
        if when[c] == "after":  # 먼저 적힌다고 한 글을 나중이라는 까닭으로 보이지 않는다
            reasons[c] = f"AI: {last == 'after' and texts.get(c) or '결과를 보고 적은 값으로 보임'}"
        elif when[c] == "unknown":
            reasons[c] = SPLIT_ANSWERS
    return picked, telling, texts


async def _vote_late_columns(
    s: SubstepWork,
    columns: list[str],
    meanings: dict[str, str],
    row: str,
    name: str,
    report: dict[str, Any],
    every: list[str],
) -> tuple[dict[str, list[bool]], set[str]]:
    """결과를 보고 나서 적은 열을 순서를 바꿔 두 번, 한 열씩 한 번 묻는다.

    (열마다의 답, 한 열씩 물어 '뒤'라고 한 열)을 준다.
    """
    votes: dict[str, list[bool]] = {c: [] for c in columns}  # 열 → 물을 때마다 결과 뒤에 적은 값이라고 했는지
    alone: set[str] = set()  # 한 열씩 따질 때 '뒤'라고 한 열
    if "late:0" not in s.draft["memo"]:  # 뜻을 모두 확인한 표를 새로 읽힌다. 이어 읽히면 분명한 열(반납일)도 놓친다
        s.runner.agent.read_afresh()
    for i in range(0, len(columns), COLUMNS_AT_ONCE):
        part = columns[i : i + COLUMNS_AT_ONCE]
        # 순서를 뒤집어 두 번 묻는다. 한 번에 놓친 열을 다른 순서에서는 짚는 일이 많다
        for way, order in (("", part), (":back", part[::-1])):
            lines = "\n".join(f"- {name_with_meaning(c, meanings)}" for c in order)
            task = LATE_TASK.format(row=row, target=name, lines=lines)
            said = (await s.ask_ai(f"late:{i}{way}", task, 12 * len(part) + 60, report, must="later")).get("later")
            if isinstance(said, list):
                named = {find_matching_name(x, part, every) for x in said}
                for c in part:
                    votes[c].append(c in named)
        lines = "\n".join(f"{n}) {name_with_meaning(c, meanings)}" for n, c in enumerate(part, 1))
        task = LATE_EACH_TASK.format(row=row, target=name, lines=lines)
        said = await s.ask_ai(f"late:{i}:each", task, 16 * len(part) + 60, report, part)
        for n, c in enumerate(part, 1):
            if one := str(said.get(str(n)) or "").strip():
                votes[c].append(one.startswith("뒤"))
                if one.startswith("뒤"):
                    alone.add(c)
    return votes, alone


def _list_calculated_columns(s: SubstepWork) -> dict[str, dict[str, str]]:
    """붙인 뒤의 이름 → 그 열이 무엇을 계산한 값인지. 이름이 겹치면 붙일 때 파일 이름이 앞에 붙는다."""
    joined = ((s.get_table()[1].get("combined") or {}).get("joined")) or []
    out = {}
    for key, x in (s.state.get("worked") or {}).items():
        part, _, column = key.rpartition("|")
        if now := next((j["from"][column] for j in joined if j["part"] == part and column in j["from"]), None):
            out[now] = x
    return out


def _find_afterwards_columns(s: SubstepWork, name: str, columns: list[str], meanings: dict[str, str]) -> dict[str, str]:
    """열 전체로는 강하지 않아 놓치기 쉬운 열: 그 값 하나가 결과를 말해 주거나, 내다본 값과 나란히 적은 실제 값."""
    df, found = keep_filled_rows(s, s.get_table()[0]), {}
    for x in find_revealing_values(df, name, columns):
        value, result = s.show_value(x["column"])(x["value"]), s.show_value(name)(x["result"])
        text = f"'{value}' 인 {x['rows']:,}줄은 결과가 모두 '{result}' (나머지 줄에서는 {x['usual']:.0%})"
        found[x["column"]] = " / ".join(t for t in (found.get(x["column"]), text) if t)
    for x in find_filled_for_one_result(df, name, columns):
        found[x["column"]] = " / ".join(t for t in (found.get(x["column"]), x["text"]) if t)
    for x in find_copied_from_next(df, [c for c in map(str, df.columns) if c in {*columns, name}]):
        if x["column"] in columns:
            found[x["column"]] = " / ".join(t for t in (found.get(x["column"]), x["text"]) if t)
    for x in find_actual_after_plan(df, meanings):
        if x["column"] in columns:
            found[x["column"]] = (
                f"미리 내다본 값 '{x['planned']}' 과 나란히 적은 실제 값. 일이 일어난 뒤에 잰 값일 수 있음"
            )
    return found


def _replace_late_time_column(s: SubstepWork, after: set[str]) -> None:
    """결과를 보고 적은 날짜를 줄의 때로 쓰지 않는다. 결과보다 먼저 적힌 날짜가 있으면 그것으로 바꾼다."""
    plan, answers = s.get_report()["plan"], s.state.get("answers") or {}
    now, df = plan.get("time_column"), s.get_table()[0]
    if now not in after or "row_date" in s.draft["answers"] or answers.get(f"row_date:{now}") == "time":
        return
    dates = [c["name"] for c in s.get_report()["columns"] if c.get("kind") == "date" and c["name"] not in after]
    dates = [c for c in dates if c != now and df[c].notna().mean() >= 0.5]
    if not dates:
        text = f"{now} 은(는) 결과를 보고 적은 날짜로 보임. 이보다 먼저 적힌 날짜가 표에 없음"
        s.add_check("줄마다 일이 일어난 때", text, WARN)
        return
    pick = min(dates, key=lambda c: (pd.to_datetime(df[c], errors="coerce") - pd.to_datetime(df[now])).median())
    s.save_decision(answers={"row_date": pick})
    if s.get_report()["plan"].get("time_column") == pick:
        s.add_check("줄마다 일이 일어난 때", f"{pick}. {now} 은(는) 결과를 보고 적은 날짜로 보여 쓰지 않음", GUESS)


def _describe_rare_event(s: SubstepWork, aim: dict[str, Any]) -> str:
    """한 값에 몰린 결과에서 그 값이 아닌 줄이 아주 적으면 그 사실. 모두 '아님'이라고 해도 거의 맞아 보인다."""
    name = s.state.get("target")
    if aim.get("column") != name:
        return ""
    y = drop_missing_marks(s, name).dropna()
    events = int((y.map(format_as_text) != str(aim["value"])).sum())
    if not len(y) or events >= RARE * len(y):
        return ""
    return (
        f"'{name}' 이(가) {aim['value']} 이(가) 아닌 줄은 {events:,}줄({events / len(y):.1%})뿐입니다. "
        f"모두 {aim['value']} 이라고 답해도 {1 - events / len(y):.0%}가 맞아, 맞힌 비율만 보면 안 됩니다."
    )


def _list_limit_texts(info: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """끝만 적은 값('<0.05')을 숫자로 읽은 열과 그 원래 글자."""
    return {c: n["limits"] for c, n in (info.get("columns") or {}).items() if n.get("limits")}


def _get_valid_directions(s: SubstepWork) -> dict[str, dict[str, str]]:
    """점수의 방향 가운데 뜻이 그 뒤에 바뀌지 않은 열의 것만."""
    columns = (s.get_known_meanings() or {"columns": {}})["columns"]
    return {
        c: {"means": d["means"], "by": d["by"]}
        for c, d in (s.state.get("directions") or {}).items()
        if (columns.get(c) or {}).get("meaning") == d["of"]
    }


def _read_as_numbers(s: SubstepWork) -> str:
    """값을 고치지는 않지만 '<0.05'는 0.05 로 읽힌다 — 그대로 넘긴다고만 하면 사실이 아니다."""
    info = s.get_table()[1]
    found, merged = _list_limit_texts(info), info.get("merged_cells") or 0
    filled = f" 엑셀에서 합쳐진 칸 {merged:,}곳은 아래 줄까지 같은 값으로 채워 읽었습니다." if merged else ""
    if not found:
        return filled
    count, example = sum(n["count"] for n in found.values()), next(iter(found.values()))["examples"][0]
    return f" 다만 '{example}' 처럼 끝만 적은 {count:,}칸은 숫자로 읽었고, 원래 글자를 함께 넘깁니다." + filled


def _find_revealing_columns(report: dict[str, Any]) -> dict[str, str]:
    """계산으로 보아 결과를 그대로 알려 주는 열과 그 까닭."""
    result = report["target"] or {}
    asked = {
        q["id"].removeprefix("leak:"): q["reason"] or q["why"]
        for q in report["questions"]
        if q["id"].startswith("leak:")
    }
    # 혼자서는 답을 맞히지 못해도 다른 열과 견주면 드러나는 열이 있다. '맞힌 정도 0%' 는 까닭과 어긋나 보여 뺀다
    every = (result.get("doubts") or {}) | asked
    return {c: why.replace(" (이 열만으로 맞힌 정도 0%)", "") for c, why in every.items()}


def _put_value_notes_first(reasons: list[str]) -> list[str]:
    """되풀이된 대상을 두고 한 비슷한 말이 앞을 다 차지해, 값이 어긋났다는 말이 잘리지 않게 뒤로 보낸다."""
    return sorted(reasons, key=lambda t: "여러 행" in t or "이어진 기록" in t)


SAID_IN_FULL = 6  # 판정에 글을 그대로 적는 수. 나머지는 열 이름만


def _add_column_name(r: dict[str, Any]) -> str:
    """무엇에 대한 말인지 빠진 글에는 열 이름을 앞에 붙인다."""
    named = r["columns"][0]
    return r["text"] if named in r["text"][:60] else f"{named}: {r['text']}"


def _group_notes_by_column(relations: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """[(열, 그 열을 두고 찾은 말 전부)]. 같은 열을 두고 따로따로 되풀이하지 않는다."""
    same: dict[str, list[dict[str, Any]]] = {}
    for r in relations:
        same.setdefault(r["columns"][0], []).append(r)
    out = []
    for c, rs in same.items():
        texts = list(dict.fromkeys(r["text"].strip().removeprefix(f"{c}: ").rstrip(".") for r in rs))
        each = max(60, 260 // len(texts))
        several = f"{c}: " + " / ".join(shorten_line(t, each) for t in texts)
        out.append((c, several if len(texts) > 1 else shorten_line(_add_column_name(rs[0]), 200)))
    return out


async def write_verdict(s: SubstepWork) -> None:
    if not await s.settle_questions():
        return
    report = s.get_report()
    level, label = report["verdict"]["level"], report["verdict"]["label"]
    y = report["target"] or {}
    s.add_check("단서가 될 수 있는 열", f"{len(report['inputs'])}개 (맞힐 값, 번호, 가린 열 제외)")
    df, _ = s.get_table()
    s.add_check("표의 줄", f"{len(df):,}줄")
    lost = int(y.get("missing") or 0)
    aim = s.state.get("target_aim") or {}
    some = aim.get("aim") == "some" and aim.get("column") == s.state.get("target")
    no_result = f"맞히지 않는 줄({aim['value']} 인 줄과 빈 줄)" if some else "결과가 비었거나 아직 없는 줄"
    s.add_chart(
        "rows",
        charts.make_split_chart(
            "결과가 적힌 줄", "줄", [("결과가 적힌 줄", len(df) - lost, "a"), (no_result, lost, "off")]
        ),
    )
    s.add_chart("columns", _make_columns_chart(s, report))
    if y.get("missing"):
        s.add_check(no_result, f"{y['missing']:,}줄")
    if y.get("type") == "classification" and y.get("smallest_class") is not None:
        part = y["smallest_class"] / max(1, len(df) - lost)
        s.add_check(
            "가장 적은 결과",
            f"{y['smallest_class']:,}줄 ({part:.1%})",
            OK if y["smallest_class"] >= 100 and part >= RARE else WARN,
        )
    rare = _describe_rare_event(s, aim) if not some else ""
    if rare:
        s.add_check("드물게 일어나는 결과", rare, WARN)
    s.show_findings()
    unknowns, unsettled = s.state.get("unknowns") or {}, s.state.get("unsettled") or {}
    for title in unsettled.values():
        s.add_check("정하지 못한 것", title, UNSEEN, NOBODY)
    reasons = report["verdict"]["reasons"] or [
        f["text"] for f in report["findings"] if f["level"] in ("caution", "strong")
    ]
    if level != "pass":
        for reason in reasons:
            s.add_check("주의할 까닭", reason, WARN)
    big = [
        t
        for k, t in unknowns.items()
        if k in ("target", "row_shape", "future_cols", "common", "directions")
        or k.startswith(("final:", "leak:", "pile:", "codes:", "missed:"))
    ]
    small = [t for t in unknowns.values() if t not in big]
    if small:
        s.add_check("모름으로 답하신 것", " / ".join(small), GUESS, NOBODY)
    if level in ("reject", "hold"):
        raise StopDiagnosisError(f"{label}: " + " / ".join(report["verdict"]["reasons"]))
    if big and level == "pass":
        level, label = "caution", "주의해서 진행"
    if big:
        s.add_check("모름으로 두고 온 중요한 것", ", ".join(big), WARN, NOBODY)
    look = list(s.state.get("look_into") or {})
    if look:
        s.add_check("2단계에서 살펴볼 열", ", ".join(look), WARN)
        level, label = ("caution", "주의해서 진행") if level == "pass" else (level, label)
    if rare:
        level, label = ("caution", "주의해서 진행") if level == "pass" else (level, label)
    reasons = [*_put_value_notes_first(reasons), *([rare] if rare else []), *(f"모름: {t}" for t in big)]
    if doubted := s.state.get("doubted"):
        s.add_check("표의 모양에서 본 의심", doubted, WARN)
        reasons.append(f"실제 기록이라고 답하셔서 이어 왔지만 의심이 남습니다. {doubted}")
        level, label = ("caution", "주의해서 진행") if level == "pass" else (level, label)
    if missing := s.state.get("goal_missing"):
        s.add_check("알고 싶은 것과 맞힐 값", missing, WARN)
        reasons.append(missing)
        level, label = ("caution", "주의해서 진행") if level == "pass" else (level, label)
    if found := {k: r for k, r in (s.state.get("relations") or {}).items() if r.get("warn", True)}:
        about = list(dict.fromkeys(k["columns"][0] for k in found.values()))
        s.add_check("값끼리 살펴볼 곳", f"{len(found)}가지: {', '.join(about[:6])}", WARN)
        # 몇 가지라는 수만 적으면 다음 단계가 무엇인지 모른다. 맞힐 값이 걸린 것부터 글을 그대로 적는다
        first = sorted(found.values(), key=lambda r: s.state.get("target") not in r["columns"])
        told = _group_notes_by_column([r for r in first if r["columns"]])
        reasons += [text for _, text in told[:SAID_IN_FULL]]
        if rest := [c for c, _ in told[SAID_IN_FULL:]]:
            reasons.append(f"그 밖에 값끼리 살펴볼 열 {len(rest)}개: {', '.join(rest[:6])}")
        level, label = ("caution", "주의해서 진행") if level == "pass" else (level, label)
    if look:
        said = s.state.get("look_when") or {}
        for key, text in LOOKED_AT.items():
            if some := [c for c in look if said.get(c, "unknown") == key]:
                reasons.append(f"{text}: {', '.join(some)}")
    s.save_decision(verdict={"level": level, "label": label, "reasons": reasons})
    s.finish_substep(
        f"{label}. 줄 {len(df):,}개와 열 {df.shape[1]}개를 모두 그대로 넘깁니다. 바꾸는 것은 열 이름뿐입니다."
        + _read_as_numbers(s),
        f"{label} · 열 {len(report['inputs'])}개",
    )


def make_next_stage_table(run: SubstepWork) -> Any:
    """2단계가 받는 표. 읽은 그대로이고 열 이름만 바뀐다(글자로 적힌 숫자·날짜는 읽을 때 숫자·날짜가 된다)."""
    df, _ = run.get_table()
    rename = run.state.get("rename") or {}
    return df.rename(columns={c: rename.get(str(c), c) for c in df.columns})


async def rename_columns(s: SubstepWork) -> None:
    report = {**s.get_report()}

    async def make_english_names() -> dict[str, Any]:
        rename = await s.runner.agent._english_names(report, must=True)
        return {"rename": rename, "english": report.get("english") or {}}

    said = await s.run_once("names", make_english_names, {"rename": {}, "english": {}})
    said = {**said, "rename": {**said["rename"], **take_told_names(s)}}
    s.save_decision(rename=said["rename"], english=said["english"])
    columns = [c["name"] for c in report["columns"]]
    s.add_table("새 이름", ["원래 이름", "새 이름"], [[c, said["rename"].get(c, c)] for c in columns], fold=False)
    s.add_check("새 이름", f"{len(columns)}개. 서로 겹치지 않음", MADE, AI)
    s.finish_substep(
        f"열 {len(columns)}개에 새 이름을 붙였습니다. 원래 이름도 함께 남깁니다.", f"새 이름 {len(columns)}개"
    )


async def choose_topic(s: SubstepWork) -> None:
    report, agent = s.get_report(), s.runner.agent
    offered = (
        await s.run_once(
            "topics",
            lambda: suggest_topics(
                agent._ask_model,
                report,
                s.get_masker(),
                s.get_person_notes(),
                fixed=True,
                goal=s.state.get("goal") or s.state.get("goal_guess") or "",
                telling=list(s.state.get("look_into") or {}),
                must=True,
            ),
            fill_topics([], report),
        )
        or []
    )
    titles = [t["title"] for t in offered]
    a = s.ask_person(
        {
            "id": "topic",
            "kind": "topic",
            "title": "분석 주제를 골라 주세요",
            "guess": "",
            "suggest": titles[0] if titles else None,
            "why": f"맞힐 값은 '{s.state['target']}' 입니다. 고른 주제가 다음 단계와 발표 자료의 제목이 됩니다.",
            "options": [{"value": t, "label": t} for t in titles],
            "effects": {"unknown": "첫 번째 주제로 갑니다."},
        }
    )
    if a is None:
        return
    title = a["value"] or f"{s.state['target']} 예측"
    if a["how"] == "text" and title not in titles:
        said = (
            await s.run_once(
                "topic:" + title,
                lambda: read_topic(agent._ask_model, report, s.get_masker(), s.get_person_notes(), title),
                {},
            )
            or {}
        )
        if said.get("target") != s.state["target"] and not _check_topic_fits(s, title, said):
            return
    s.save_decision(
        topic={
            "title": title,
            "target": s.state["target"],
            "by": "ai" if a["how"] == "unknown" or title in titles else "person",
        }
    )
    s.add_check("추천한 주제", f"{len(titles)}개", MADE, CALC if s.was_missed("topics") else AI)
    s.add_check("고른 주제", title, *s.find_who_decided("topic"))
    s.finish_substep(f"주제는 '{title}' 입니다. 1단계를 마치고, 모든 기록을 2단계로 넘깁니다.", title)


def _check_topic_fits(s: SubstepWork, title: str, said: dict[str, Any]) -> bool:
    """적은 주제가 정해 둔 맞힐 값과 다른 일로 보이면 어느 쪽인지 묻는다. 그대로 가기로 하면 참."""
    now = s.state["target"]
    others = [c for c in dict.fromkeys([said.get("target"), *(said.get("choices") or [])]) if c and c != now][:3]
    b = s.ask_person(
        {
            "id": "topic_target:" + title,
            "chart": None,
            "title": "적어 주신 주제는 어느 열의 값을 맞히는 일인가요?",
            "why": f"지금 정한 맞힐 값은 '{now}' 인데, 주제는 "
            + (f"'{others[0]}' 을(를) 맞히는 일로 읽힙니다." if others else "이 열을 맞히는 일로 읽히지 않습니다."),
            "options": [
                {"value": "keep", "label": f"'{now}' 입니다. 주제와 맞힐 값을 그대로 둡니다"},
                *({"value": "change:" + c, "label": f"'{c}' 입니다. 맞힐 값을 바꿉니다"} for c in others),
                {"value": "again", "label": "주제를 다시 고르겠습니다"},
            ],
            "effects": {"unknown": f"'{now}' 을(를) 맞히는 일로 두고 '확인 못 함'으로 적습니다."},
        }
    )
    if b is None:
        return False
    pick = str(b["value"] or "")
    if pick.startswith("change:"):
        raise ReturnToSubstepError("target", {"target": {"how": "no", "value": pick.removeprefix("change:")}})
    if pick == "again":
        s.draft["answers"] = {k: v for k, v in s.draft["answers"].items() if not k.startswith("topic")}
        s.asks = [q for q in s.asked if q["id"] == "topic"][-1:]
        return False
    if b["how"] == "unknown":
        s.add_check("주제와 맞힐 값이 맞는지", f"확인하지 못했습니다. 맞힐 값은 '{now}' 입니다", UNSEEN, NOBODY)
    return True


TASKS = {
    "file": check_file,
    "read": check_reading,
    "join": join_files,
    "form": check_column_formats,
    "pii": check_personal_data,
    "row": check_row_meaning,
    "meaning": confirm_column_meanings,
    "purpose": confirm_purpose,
    "blank": check_blanks,
    "odd": check_odd_values,
    "target": confirm_target,
    "late": find_late_columns,
    "verdict": write_verdict,
    "names": rename_columns,
    "topic": choose_topic,
}
assert list(TASKS) == [x["id"] for x in STEPS]


def build_next_stage_input(run: SubstepWork) -> dict[str, Any]:
    """모든 세부 단계가 끝난 뒤, 2단계가 읽는 옛 모양의 진단에 세부 단계 기록을 모두 더한 것."""
    s, report = run.state, {**run.get_report()}
    df, info = run.get_table()
    look = s.get("look_into") or {}
    told = {**(s.get("answers") or {}), **(s.get("decided") or {})}
    entity = f"entity:{report['plan'].get('group_column')}"
    report["plan"] = {
        **report["plan"],
        # 사람은 '하나하나를 가리킨다'고만 했다. 처음 보는 대상을 맞힐지 아는 대상을 맞힐지는 1단계가 정하지 않는다
        **({"group_purpose": None} if entity in told else {}),
        "rename": s.get("rename") or {},
        "blank_why": s.get("blank_why") or {},
        "limits": _list_limit_texts(info),  # 숫자로 읽은 '<0.05' 의 원래 글자
        "directions": _get_valid_directions(run),  # 점수가 클수록 무엇이 큰지
        "links": s.get("links") or {},  # 합치지 않고 연결만 해 둔 파일. 묶어 요약할지는 2단계가 살펴본다
        "later": [
            *(s.get("later") or {}).values(),
            *(s.get("watch") or {}).values(),
            *(f"사람이 적은 말: {n['text']}" for n in describe_for_next_stage(run.runner.records)["notes"]),
        ],  # 있다는 것만 적은 것. 어떻게 할지는 2단계가 살펴본다
        "target_aim": s.get("target_aim") or {},  # 한 값에 몰린 결과에서 무엇을 알고 싶은지. 표는 그대로다
        "same_labels": (s.get("same_labels") or {}).get("pairs")
        or [],  # 같은 것을 다르게 적은 이름. 합치는 일은 3단계다
        "relations": s.get("relations") or {},  # 열끼리·줄끼리 어긋난 곳. 무엇이 맞는지는 2단계가 살펴본다
        "kind_numbers": s.get("kind_numbers") or [],  # 숫자로 적혔지만 종류를 가리키는 열
        "look_when": s.get("look_when") or {},  # 그 열이 결과보다 먼저(before)·나중에(after) 적히나, 모르나(unknown)
        "undated": s.get("undated") or [],  # 날짜 없는 파일에서 붙인 열. 먼저 정해지는 값으로 보이나 확인하지 못함
        "look_into": look,  # 결과를 그대로 알려 주는 열로 보임. 뺄지는 2단계가 정한다
    }
    # 1단계가 진단을 이어 가려고 적은 '그대로 둔다'는 사람의 확인이 아니다. 아직 정하지 않은 것으로 넘긴다
    report["questions"] = [
        {**q, "answer": None, "by": None}
        if q["id"] == "future_cols" or q["id"].startswith("leak:") or q["id"] in (s.get("later") or {})
        else q
        for q in report["questions"]
    ]
    aim = s.get("target_aim") or {}
    if aim.get("aim") == "whether" and aim.get("column") == report["plan"].get("target") and report.get("target"):
        # 사람은 숫자의 크기가 아니라 그 값인지 아닌지를 골랐다. 표는 그대로 두고 무엇을 맞히는지만 바로 적는다
        report["target"] = {**report["target"], "type": "classification", "event": {"not": aim["value"]}}
    report.update(
        verdict={**report["verdict"], **s["verdict"]},
        topic=s["topic"],
        english=s.get("english") or {},
        sheet=info.get("sheet"),
    )
    with use_meanings(report["plan"].get("meanings")):
        report["description"] = describe_data(report, list_far_values(df, report, run.get_masker()))
    report["trusted"] = trusted_report(report)
    report["review"] = describe_for_next_stage(run.runner.records)  # 사람이 확인하며 고친 것과 2·3단계에 부탁한 말
    report["walk"] = [
        {
            "no": e["no"],
            "step": e["step"],
            "name": e["name"],
            "digest": e["digest"],
            "result": e["body"]["result"],
            "checks": e["body"]["checks"],
            "answers": [{"id": a["id"], "title": a["title"], **a["answer"]} for a in e["body"]["asked"] if a["answer"]],
        }
        for e in run.runner.records.done
    ]
    return report


def _make_columns_chart(s: SubstepWork, report: dict[str, Any]) -> dict[str, Any]:
    """모든 열을 1단계가 본 대로 나눈다. 빠지는 열은 없다."""
    look = s.state.get("look_into") or {}
    groups: dict[str, list[str]] = {
        k: [] for k in ("맞힐 값", "단서가 될 수 있는 열", "2단계에서 살펴볼 열", "값을 가린 열", "번호 등")
    }
    for c in report["columns"]:
        n = c["name"]
        key = (
            "맞힐 값"
            if n == s.state["target"]
            else "2단계에서 살펴볼 열"
            if n in look
            else "단서가 될 수 있는 열"
            if n in report["inputs"]
            else "값을 가린 열"
            if n in report["pii"]
            else "번호 등"
        )
        groups[key].append(n)
    tones = {"단서가 될 수 있는 열": "a", "맞힐 값": "b", "2단계에서 살펴볼 열": "warn"}
    return charts.make_tile_chart("열을 어떻게 보았나", [(k, tones.get(k, "off"), v) for k, v in groups.items() if v])
