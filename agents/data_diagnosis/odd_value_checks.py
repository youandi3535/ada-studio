"""있을 수 없는 값, 날짜가 바뀌며 달라진 값, 되풀이된 번호처럼 이상한 값과 줄을 살핀다."""

from __future__ import annotations

from collections.abc import Collection
from datetime import timedelta
from typing import Any

import pandas as pd

from agents.data_diagnosis.ai_report import meanings_of, read_ranges
from agents.data_diagnosis.file_checks import keep_filled_rows
from agents.data_diagnosis.investigation_prompt import (
    RANGE_RULES,
    wide_columns,
    write_range_question,
)
from agents.data_diagnosis.own_decisions import JUDGE_RULES
from agents.data_diagnosis.substep_text import format_number, read_kind_word, split_word_and_note, take_first_rows
from agents.data_diagnosis.substep_work import AI, CALC, GUESS, NOBODY, OK, PERSON, UNSEEN, WARN, SubstepWork
from agents.data_diagnosis.value_and_blank_checks import check_similar_labels, find_natural_zeros
from pipelines.tabular_ml.diagnosis import substep_charts as charts
from pipelines.tabular_ml.diagnosis.column_checks import is_number
from pipelines.tabular_ml.diagnosis.column_measurements import (
    count_far_rows,
    find_common_values,
    find_crowded_places,
    find_fitting_unit,
    find_unit_suspects,
    is_category_number,
    is_split_ready,
    profile_columns,
)
from pipelines.tabular_ml.diagnosis.column_pair_oddities import (
    convert_to_group,
    find_pair_oddities,
    find_restarted_numbers,
)
from pipelines.tabular_ml.diagnosis.column_relations import (
    find_changed_names,
    find_unchanged_for_years,
    write_relation_notes,
)
from pipelines.tabular_ml.diagnosis.date_and_number_patterns import (
    convert_to_dates,
    explain_level_shift,
    find_level_shifts,
    find_reused_numbers,
    find_rising_columns,
    find_weekdays_off,
)
from pipelines.tabular_ml.diagnosis.diagnosis_report import NOTHING
from pipelines.tabular_ml.diagnosis.impossible_pairs import (
    FILLED,
    find_usually_smaller,
    list_values_to_pair,
    read_pairs,
)
from pipelines.tabular_ml.diagnosis.odd_row_groups import find_odd_groups, say_group, write_group_label
from pipelines.tabular_ml.diagnosis.target_meaning import format_as_text

HIDDEN_VALUE_TASK = """[할 일] 표에서 '{c}' 열의 값을 가렸습니다. 다른 열을 보고 보통 얼마가 적혀 있을지 짐작합니다.
{rows}
이 일에서 '{c}'{means} 이(가) 한 줄({row})에 보통 얼마인지, 흔한 범위를 {unit} 단위의 숫자로 적습니다.
답: {{"why": "왜 그만큼인지 짧게", "low": 숫자, "high": 숫자}}"""


NEVER_TASK = """[할 일] 이 일을 잘 아는 사람이라면 '이런 줄은 있을 수 없다'고 할, 서로 다른 두 열의 값 짝을 찾습니다.
{lines}
- 낱말의 뜻만으로 한 줄에 함께일 수 없는 것만 적습니다(예: 성별이 남 이고 임신이 예)
- 드물 뿐 있을 수 있는 짝은 적지 않습니다. 없으면 빈 목록입니다
- 열과 값은 위에 적힌 글자 그대로, 많아야 5가지
JSON 만: {{"pairs": [["열", "값", "열", "값"]]}}"""


PART_TASK = """[할 일] '{what}' 표의 한 줄에 적힌 두 수를 견줍니다.
- 가: {a} ({means_a})
- 나: {b} ({means_b})
먼저 두 수가 각각 무엇을 세거나 잰 것인지 단위까지 한 낱말로 적습니다(예: 응시자(명), 걸린 시간(분)).
그다음 '가'가 '나'의 일부인지 가립니다.
- part: 단위가 같고, '가'로 센 것은 하나도 빠짐없이 '나'에도 들어 있다(예: 합격자(명)는 모두 응시자(명)이다)
- apart: 세거나 잰 것이 서로 다르거나, 따로 센 것이다. 보통 작을 뿐이다
- unsure: 뜻만으로는 알 수 없다
답: {{"가": "합격자(명)", "나": "응시자(명)", "is": "part"}}"""


GROWS_TASK = """[할 일] '{by}' 마다 적힌 아래 수가 무엇을 나타내는지 하나씩 고릅니다.
{lines}
- age: 나이나, 시작한 뒤 흐른 햇수·달수
- year: 만들거나 지은 연도
- size: 길이, 넓이, 높이, 거리, 무게, 부피
- count: 사람, 나무, 물건, 횟수를 센 수
- money: 금액
- other: 그 밖이거나 뜻을 모름
답: {{"1": "age | year | size | count | money | other", …}}"""


FILLED_TASK = """[할 일] 숫자 가운데는 직접 재거나 센 것도 있고, 재지 못해 어림하거나 앞뒤 값으로 채운 것도 있습니다.
같은 줄의 숫자를 어떻게 얻었는지 적어 둔 열이 있는지 봅니다. 일의 내용·종류·결과·단계를 적은 열은 아닙니다.
{lines}
있으면 그 열의 이름과, 직접 재지 않은 줄을 뜻하는 값을 적습니다. 대부분의 표에는 없습니다.
답: {{"found": {{"column": "열 이름", "value": "값"}}}} 또는 {{"found": null}}"""


MARKS_TASK = """[할 일] 표에는 일의 내용 말고 그 줄을 쓸지, 어떻게 쓸지 적어 둔 열도 섞여 있습니다. 열마다 가릅니다.
- void: 줄이 지워졌거나 무효이거나 시험 삼아 넣은 것인지(삭제 여부 등). value 에 지운 줄을 뜻하는 값
- split: 학습용·시험용처럼 줄을 미리 나눠 둔 것
- weight: 줄 하나가 몇 명(몇 건)을 대표하는지 적은 표본 가중치. 물건의 무게·비중은 아니다
- content: 나머지 모두. 주문 취소·불합격처럼 실제로 일어난 일의 결과도 여기다
{lines}
답은 모든 열에 짧게. what 은 한두 낱말로 적고 나서 is 를 고릅니다:
{{"1": {{"what": "…", "is": "content"}}, "2": {{"what": "…", "is": "void", "value": "값"}}, …}}"""


CHANGED_TASK = """[할 일] '{column}'({meaning}) 에 적힌 종류가 어느 날부터 바뀌었습니다.
- {until} 까지만 나오는 종류: {gone}
- {since} 부터만 나오는 종류: {new}
뒤의 종류가 앞의 종류와 같은 것인지 낱말의 뜻으로 가립니다.
- same: 같은 것을 이름만 바꾸거나 더 잘게 나누거나 합쳐 적었다
- other: 앞의 것이 없어지고 정말 다른 것이 새로 생겼다
- unsure: 이름만으로는 알 수 없다
답: {{"why": "두 이름의 뜻을 견준 한 구절", "is": "same"}}"""


async def check_odd_values(s: SubstepWork) -> None:
    df, info = s.get_table()
    report = s.get_report()
    hidden = report["pii"]
    await _ask_possible_ranges(s, report, df)
    facts = [f for f in profile_columns(df, info) if f["name"] not in hidden]
    common = find_common_values(facts)
    told = s.state.get("answers") or {}
    ids = {c["name"] for c in report["columns"] if c["role"] == "id"}
    s.add_chart(
        "ranges",
        {
            "type": "cards",
            "title": "숫자 열의 분포 (주황: 가운데에서 유난히 먼 값)",
            "cards": [
                c
                for c in (s.make_column_card(f["name"]) for f in facts if f["mid"] is not None and f["name"] not in ids)
                if c
            ],
        },
    )
    dates = [c["name"] for c in report["columns"] if c.get("kind") == "date" and c["name"] not in hidden]
    if dates:  # 바뀐 기준으로 적은 값을 '잘못 적힌 값'이냐고 묻지 않게 먼저 본다
        if _check_level_changes(s, df, dates, {*hidden, *ids}, facts):
            return  # 아직 결과를 적지 않은 줄인지부터 듣는다. 그 줄의 앞날 날짜를 두고 따로 묻지 않아도 된다
        _check_reused_numbers(s, df, dates, hidden)
        _check_days_off(s, df, dates, {*hidden, *ids}, facts)
    _note_restarted_numbers(s, df, dates, hidden)
    await _check_unit_in_name(s, df, facts, {*hidden, *ids})
    await _ask_crowded_values(s, common, told, facts, df, hidden, ids)
    if not await s.settle_questions():
        return
    _note_future_rows(s)
    if not check_similar_labels(s, df, {*hidden, *ids}):
        return
    kinds = set(_list_category_numbers(s, facts))
    far = count_far_rows(df, [f["name"] for f in facts if f["name"] not in kinds])
    if far:
        most = sorted(far.items(), key=lambda x: -sum(x[1].values()))
        said = ", ".join(f"{c} {sum(n.values()):,}줄" for c, n in most[:5]) + (
            f" 외 열 {len(most) - 5}개" if len(most) > 5 else ""
        )
        s.add_check(FAR_VALUES, f"{said}. 틀렸다는 근거가 없어 그대로 둠", GUESS)
    for x in write_relation_notes(df[[c for c in df.columns if str(c) not in hidden]], dates, ids | kinds):
        s.add_check(x["name"], x["text"], WARN if x["warn"] else GUESS)
        s.save_decision(relations={f"{x['code']}:{x['columns'][0]}": {k: x[k] for k in ("columns", "text", "warn")}})
    if s.runner.look_deep:
        await _check_unchanging_age(s, df, dates, hidden, ids | kinds)
    if not await _check_renamed_categories(s, df, dates, {*hidden, *ids}):
        return
    await _note_row_marks(s, df, {*hidden, *ids})
    if s.runner.look_deep:
        await _note_filled_in_values(s, df, {*hidden, *ids})
    else:
        s.add_check("뜻으로 따져야 드러나는 이상한 값", "여기서는 찾지 않음. 2단계에서 깊게 살펴볼 것으로 적음", GUESS)
        s.save_decision(watch={"deep_look": "뜻으로 따져야 드러나는 이상한 값을 1단계에서는 찾지 않음"})
    # 기준이 바뀐 때를 적은 열을 '동떨어진 값'이라고 또 적지 않는다
    leveled = {k.partition(":")[2] for k in s.state.get("relations") or {} if k.startswith("level:")}
    s.show_findings(skip=("outliers",), told=leveled)
    if not await _check_remaining_groups(s, df, dates, hidden, ids):
        return
    s.add_table(
        "모든 숫자 열의 범위",
        ["열", "가장 작은 값", "가운데", "가장 큰 값", "유난히 큰·작은 줄"],
        [
            [
                f["name"],
                format_number(f["low"]),
                format_number(f["mid"]),
                format_number(f["high"]),
                f"{sum(far.get(f['name'], {}).values()):,}",
            ]
            for f in facts
            if f["mid"] is not None
        ],
        "유난한 값은 가운데 절반의 폭에서 1.5배 넘게 벗어난 줄입니다. 한쪽으로 길게 퍼진 열에서는 흔합니다.",
    )
    fixed = [
        k
        for k, v in (s.state.get("answers") or {}).items()
        # '값이 없다는 표시'라고 답한 것(code)은 잘못 적힌 값이 아니라 빈값이다. 9번 단계가 센다
        if v in ("missing", "convert") and k.partition(":")[0] in ("range", "scale", "future")
    ]
    gone = sum(c["text"].startswith("실제 값이 아님") for c in s.checks)
    odd = sum(c["state"] in (WARN, UNSEEN) for c in s.checks)
    s.finish_substep(
        f"잘못 적힌 것으로 본 값이 {len(fixed)}가지입니다. 바꾸지 않고 2단계에 알립니다."
        if fixed
        else f"실제 값이 아닌 것으로 본 값이 {gone}가지입니다. 바꾸지 않고 2단계에 알립니다."
        if gone
        else f"그대로 믿기 어려운 곳이 {odd}가지입니다. 바꾸지 않고 2단계에 알립니다."
        if odd
        else "잘못 적힌 것으로 본 값이 없습니다.",
        f"잘못 적힌 것으로 본 값 {len(fixed)}가지",
    )


async def _ask_crowded_values(
    s: SubstepWork,
    common: list[dict[str, Any]],
    told: dict[str, Any],
    facts: list[dict[str, Any]],
    df: Any,
    hidden: Collection[str],
    ids: set[str],
) -> None:
    """한 값에 유난히 몰린 열을 보이고, 잘못 들어간 값인지 사람에게 묻는다."""
    listed = [x for x in common if f"code:{x['name']}={format_as_text(x['value'])}" not in told]
    # 가장 작은 값인 0 이 '재지 않음'일 수 있는지는 빈값 단계에서 이미 따져 물었다. 여기서는 많다는 사실만 보인다
    lowest = {f["name"]: f["low"] for f in facts}
    zeros = [x for x in listed if x["value"] == 0 == lowest[x["name"]]]
    none_at_all = await find_natural_zeros(s, zeros) if zeros else []
    listed = [x for x in listed if x not in none_at_all]
    if none_at_all:
        many = ", ".join(f"{x['name']} {x['share']:.0%}" for x in none_at_all[:5])
        s.add_check("0 이 유난히 많은 열", f"{many}. '하나도 없음'을 뜻하는 실제 값으로 보고 묻지 않음", GUESS)
    if listed:
        numbers = {f["name"] for f in facts if f["mid"] is not None}
        groups = [str(c) for c in df.columns if c not in hidden and (str(c) not in numbers or str(c) in ids)]
        crowd = {x["name"]: find_crowded_places(df, x["name"], x["value"], groups) for x in listed}
        where = {c: f"{', '.join(k['at'])} 에 {k['share']:.0%} 몰림 ({k['column']})" for c, k in crowd.items() if k}
        # 근거가 있는 쪽만 짐작으로 보인다. 근거가 없으면 '네' 한 번으로 틀린 답을 고르지 않게 짐작하지 않는다
        broken = [x for x in listed if x["name"] in where and crowd[x["name"]]["stuck"]]
        s.add_table(
            "숫자 열에서 가장 흔한 값",
            ["열", "값", "줄 수", "둘째로 흔한 값의 줄 수", "몰린 곳"],
            [
                [
                    x["name"],
                    format_as_text(x["value"]),
                    f"{x['rows']:,} ({x['share']:.1%})",
                    f"{x['next']:,}",
                    where.get(x["name"], "여러 곳에 퍼짐"),
                ]
                for x in listed
            ],
        )
        a = s.ask_person(
            {
                "id": "common",
                "kind": "multi",
                "title": "한 값이 유난히 많이 나온 열입니다. 이 가운데 잘못 들어간 값이 있나요?",
                "guess": ", ".join(f"{x['name']} = {format_as_text(x['value'])}" for x in broken)
                + " 은(는) 잘못 들어간 값입니다"
                if broken
                else "",
                "suggest": [x["name"] for x in broken] or None,
                "chart": charts.make_spike_chart("열마다 가장 흔한 값이 둘째보다 얼마나 많은가", listed),
                "why": "고장 난 기계가 같은 값만 찍었거나 빈칸을 한 값으로 채웠다면, 한 값이 둘째보다 훨씬 많아집니다."
                + "".join(
                    f" {x['name']} = {format_as_text(x['value'])} 은(는) {crowd[x['name']]['share']:.0%}가 "
                    f"{crowd[x['name']]['column']} {', '.join(crowd[x['name']]['at'])} 에서만 나왔고, "
                    "그곳의 기록을 차례로 놓으면 이 값만 쭉 이어집니다."
                    for x in broken
                ),
                "options": [
                    {"value": NOTHING, "label": "없습니다. 모두 맞는 값입니다"},
                    *(
                        {
                            "value": x["name"],
                            "label": f"{x['name']} = {format_as_text(x['value'])} ({x['rows']:,}줄, 둘째는 "
                            f"{x['next']:,}줄" + (f", {where[x['name']]})" if x["name"] in where else ")"),
                        }
                        for x in listed
                    ),
                ],
                "effects": {
                    "yes": "그 값을 '실제 값이 아님'으로 적습니다. 지우지 않습니다.",
                    "unknown": "'확인 못 함'으로 적습니다.",
                },
            }
        )
        if a and a["how"] != "unknown":
            wrong = {x["name"]: format_as_text(x["value"]) for x in listed if x["name"] in (a["value"] or [])}
            s.save_decision(answers={f"code:{c}={v}": "missing" for c, v in wrong.items()})
            for c, v in wrong.items():
                s.add_check(f"{c} = {v}", "실제 값이 아님. 2단계에서 살펴볼 것으로 적음", OK, PERSON)
            if not wrong:
                s.add_check("한 값에 몰린 곳", "모두 실제 값", OK, PERSON)
        elif a:
            s.add_check("한 값에 몰린 곳", "실제 값인지 확인하지 못함", UNSEEN, NOBODY)
            s.save_decision(unknowns={"common": "가장 많이 나온 값이 실제 값인지"})
    else:
        s.add_check("한 값에 몰린 숫자", "눈에 띄게 몰린 값이 없음 (값의 종류가 많은 숫자 열만 봄)")


async def _ask_possible_ranges(s: SubstepWork, report: dict[str, Any], df: Any) -> None:
    """숫자 열마다 있을 수 있는 범위를 AI 에게 묻고, 답이 빠진 열은 한 번 더 묻는다."""
    question = write_range_question(report, meanings_of(s.get_known_meanings()))
    if question:
        said = await s.run_once("range", lambda: s.runner.agent._ask_model(RANGE_RULES, question, 1500), {}) or {}
        if (left := [c for c in wide_columns(report) if c not in said]) and not s.was_missed("range"):
            rest = write_range_question(report, meanings_of(s.get_known_meanings()), set(left))
            rest += "\n위 열을 하나도 빠뜨리지 않고 답합니다. 한계가 없으면 [null, null] 입니다."
            said |= await s.run_once("range:left", lambda: s.runner.agent._ask_model(RANGE_RULES, rest, 1500), {}) or {}
            if (left := [c for c in left if c not in said]) and not s.was_missed("range:left"):
                s.not_seen(f"있을 수 있는 범위: {', '.join(left)}. 다시 물어도 답이 없었음")
        names = {str(c) for c in df.columns}
        s.save_decision(extra={f"range:{q['column']}": q for q in read_ranges(said) if q["column"] in names})


# 이 꼴의 줄은 적힌 그대로 읽으면 뜻이 달라진다. 나머지(한 값에 몰림·동떨어짐)는 실제로도 흔해 적기만 한다
FAR_VALUES = "가운데에서 유난히 먼 값"


NOT_AS_WRITTEN = (
    "mark", "rare", "late", "zeros", "flat", "step", "fixed", "order", "times", "scaled",
    "date_part", "hour_min", "one_only",
    "pair", "sum", "span", "line", "only_one", "band", "restart", "year", "chain", "copied", "turned", "after_end",
    "same_here", "same_pick", "ratio", "slipped", "overlap", "jump", "clock", "one_zero",
    "signs", "none_too", "verdict", "never", "part_over",
)  # fmt: skip


# 묻지는 않지만 그대로 쓰면 틀리는 것. 경고로 적어 2단계에 넘긴다
WARN_ONLY = (
    "reset",
    "own_rule",
    "exact",
    "long_after",
    "carried",
    "rounded",
    "just_below",
    "cut",
    "straight",
    "reversed",
    "gave_up",
    "levels",
    "part_of",
    "merged",
    "flips",
    "same_as",
    "one_flat",
    "guessed",
    "steps_changed",
    "lost_digits",
)


# 적힌 대로일 수 없는 것이 분명한 모양. 나머지는 드물 뿐 실제일 수 있어 '믿으면 안 된다'고 권하지 않는다
SURELY_NOT = ("mark", "late", "order", "date_part", "hour_min", "pair", "sum", "span", "year")


def _note_restarted_numbers(s: SubstepWork, df: Any, dates: list[str], hidden: Collection[str]) -> None:
    """해마다·곳마다 1 부터 다시 매긴 번호. 번호가 같아도 다른 것이라 같은 대상이냐고 묻지 않는다."""
    df = df.assign(**{c: convert_to_dates(df[c]) for c in dates if c in df.columns})
    names = [str(c) for c in df.columns if c not in hidden and c != s.state.get("target")]
    for c, x in find_restarted_numbers(df[names], names, [d for d in dates if d in names]).items():
        text = (
            f"{x['by']}마다 1 부터 다시 매긴 번호({x['groups']}번). 번호가 같아도 {x['by']}이(가) 다르면 다른 것이라, "
            f"한 줄을 가리려면 {x['by']}와(과) 함께 봐야 함"
        )
        s.add_check(f"{c} 의 되풀이되는 번호", text, WARN)
        s.save_decision(relations={f"numbered_again:{c}": {"columns": [c], "text": text, "warn": True}})
        s.save_decision(answers={f"entity:{c}": "none"})


async def _check_unit_in_name(s: SubstepWork, df: Any, facts: list[dict[str, Any]], skip: set[str]) -> None:
    """이름에 적힌 단위로 읽으면 말이 안 되는 크기인지('사료_kg' 에 2400). 값을 가리고 짐작하게 해 견준다.

    값을 보여 주고 물으면 무엇이든 '그쯤 된다'고 답한다.
    """
    known = (s.get_known_meanings() or {"columns": {}})["columns"]
    for x in find_unit_suspects(df, [f["name"] for f in facts if f["name"] not in skip]):
        c = x["column"]
        k = known.get(c) or {}
        written = k.get("meaning", "").replace(" ", "").lower()
        if k.get("basis") in ("person", "notes") and f"({x['unit']})".lower() in written:
            continue  # 사람이 단위까지 적어 준 뜻이다
        rest = df[[d for d in df.columns if d != c]]
        rows = [
            list(map(str, rest.columns)),
            *take_first_rows(s, rest, 3),
            *take_first_rows(s, rest.iloc[len(rest) // 2 :], 3),
        ]
        means = f"({m})" if (m := (known.get(c) or {}).get("meaning")) else ""
        task = HIDDEN_VALUE_TASK.format(
            c=c, rows="\n".join(" | ".join(r)[:600] for r in rows), means=means, row=s.state["row"], unit=x["unit"]
        )
        said = await s.run_once(f"size:{c}", lambda task=task: s.runner.agent._ask_model(JUDGE_RULES, task, 160), {})
        other = find_fitting_unit(x, said if isinstance(said, dict) else {})
        if not other:
            continue
        typical, small = format_as_text(x["middle"]), format_as_text(float(f"{x['middle'] / other['times']:.3g}"))
        guess = f"{format_number(float(said['low']))}~{format_number(float(said['high']))}{x['unit']}"
        a = s.ask_person(
            {
                "id": f"named_unit:{c}",
                "title": f"'{c}' 에 적힌 {typical} 은(는) {typical}{x['unit']} 인가요, "
                f"{typical}{other['unit']}({small}{x['unit']})인가요?",
                "guess": "",
                "suggest": None,  # 높이가 나무의 키인지 밭의 해발인지에 따라 갈린다. 값만 보고 권하지 않는다
                "why": f"이름에는 {x['unit']} 라고 적혀 있는데, 이 일에서는 보통 {guess} 쯤으로 짐작됩니다. "
                f"가운데 값 {typical} 과(와) 크게 다릅니다.",
                "options": [
                    {"value": "other", "label": f"{other['unit']} 단위입니다 ({typical}{other['unit']})"},
                    {"value": "named", "label": f"이름대로 {x['unit']} 단위입니다 ({typical}{x['unit']})"},
                ],
                "effects": {
                    "yes": "이름과 값의 단위가 다르다고 적어 2단계에 알립니다. 값은 바꾸지 않습니다.",
                    "unknown": "단위가 의심된다고만 적고 '확인 못 함'으로 둡니다.",
                },
            }
        )
        if a is None:
            continue
        said_unit = a["value"] if a["how"] != "unknown" else ""
        text = {
            "other": f"이름은 {x['unit']} 이지만 값은 {other['unit']} 단위로 적혀 있음",
            "named": f"이름대로 {x['unit']} 단위가 맞음",
        }.get(said_unit, f"값이 {other['unit']} 단위로 적힌 것일 수 있음. 확인하지 못함")
        s.add_check(f"{c} 의 단위", text, OK if said_unit else UNSEEN, PERSON if said_unit else NOBODY)
        s.save_decision(relations={f"named_unit:{c}": {"columns": [c], "text": text, "warn": said_unit != "named"}})
        if not said_unit:
            s.save_decision(unknowns={f"named_unit:{c}": f"{c} 의 단위"})


async def _find_impossible_pairs(s: SubstepWork, df: Any, skip: set[str]) -> list[dict[str, Any]]:
    """뜻으로 보아 한 줄에 함께 있을 수 없는 짝. AI 가 뜻으로 적고, 그런 줄이 있는지는 계산이 센다."""
    values = list_values_to_pair(df, [c for c in map(str, df.columns) if c not in skip])
    if len(values) < 2:
        return []
    known = (s.get_known_meanings() or {"columns": {}})["columns"]

    def show_masked_value(c: str, v: Any) -> str:
        return FILLED if v is FILLED else str(s.show_value(c)(v))

    about = {c: (known.get(c) or {}).get("meaning") or "뜻 모름" for c in values}
    lines = "\n".join(f"- {c} ({about[c]}): {', '.join(show_masked_value(c, v) for v in x)}" for c, x in values.items())
    said = await s.ask_ai("never", NEVER_TASK.format(lines=lines), 240, must="pairs")
    out = []
    for x in read_pairs(df, said.get("pairs"), values, show_masked_value):
        (a, va), (b, vb) = x["pair"]
        text = (
            f"'{a}' 이(가) {show_masked_value(a, va)} 인데 '{b}' 이(가) {show_masked_value(b, vb)} 인 줄이 "
            f"{x['rows']:,}줄 있음. 뜻으로 보아 "
            "함께 있기 어려운 짝이라, 둘 가운데 하나를 잘못 적었을 수 있음"
        )
        out.append(convert_to_group({**x, "text": text}))
    return out


async def _check_unchanging_age(
    s: SubstepWork, df: Any, dates: list[str], hidden: Collection[str], ids: set[str]
) -> None:
    """여러 해 적힌 사람의 나이가 한 살도 늘지 않은 표. 줄마다의 나이가 아니라 자료를 뽑은 날의 나이다."""
    if not dates:
        return
    seen = [c for c in map(str, df.columns) if c not in hidden and c not in dates]
    others = [c for c in seen if not is_number(df[c]) or c in ids]
    known = (s.get_known_meanings() or {"columns": {}})["columns"]
    for x in find_unchanged_for_years(df, [c for c in seen if c not in ids], others, dates[0]):
        few = x["columns"]
        lines = "\n".join(
            f"{i}. {c} ({(known.get(c) or {}).get('meaning') or '뜻 모름'})" for i, c in enumerate(few, 1)
        )
        said = await s.ask_ai(f"grows:{x['by']}", GROWS_TASK.format(by=x["by"], lines=lines), 20 * len(few) + 40)
        for c in [c for i, c in enumerate(few, 1) if said.get(str(i)) == "age"]:
            text = (
                f"같은 {x['by']} 을(를) 한 해 넘게 적은 {x['groups']:,}곳에서 '{c}' 이(가) 한 번도 바뀌지 않음. "
                "해가 지나면 커져야 하는 수라, 적은 날이 아니라 자료를 뽑은 날의 값을 모든 줄에 넣은 것으로 보임"
            )
            s.add_check(f"{c} 이(가) 그대로인 것", text, WARN, AI)
            s.save_decision(relations={f"never_older:{c}": {"columns": [c, x["by"]], "text": text, "warn": True}})


async def _find_parts_over_whole(s: SubstepWork, df: Any, skip: set[str], told: list[set[str]]) -> list[dict[str, Any]]:
    """어떤 수의 일부인데 그보다 큰 줄(처음 온 사람 > 탄 사람). 거의 늘 작은 짝은 계산이, 일부인지는 AI 가 가린다."""
    learned = s.get_known_meanings() or {"about": {}, "columns": {}}
    known, what = learned["columns"], learned["about"].get("what") or "무엇인지 모르는"
    about = {c: (known.get(c) or {}).get("meaning") for c in map(str, df.columns) if c not in skip}
    out = []
    for x in find_usually_smaller(df, [c for c, m in about.items() if m]):
        a, b = x["columns"]
        if {a, b} in told:
            continue
        task = PART_TASK.format(what=what, a=a, b=b, means_a=about[a], means_b=about[b])
        ask = lambda task=task: s.runner.agent._ask_model(JUDGE_RULES, task, 80)  # noqa: E731
        said = await s.run_once(f"part:{a}:{b}", ask, {})
        if not isinstance(said, dict) or said.get("is") != "part":
            continue
        text = (
            f"'{a}' 이(가) '{b}' 보다 큰 줄이 {x['rows']:,}줄 있음. 뜻으로 보아 '{b}' 에 들어 있는 수라 "
            "더 클 수 없어, 둘 가운데 하나를 잘못 적었을 수 있음"
        )
        out.append(convert_to_group({**x, "text": text}))
    return out


async def _check_remaining_groups(
    s: SubstepWork, df: Any, dates: list[str], hidden: Collection[str], ids: set[str]
) -> bool:
    """마지막 그물 — 정해 둔 확인들이 말하지 않은 '다르게 생긴 줄 묶음'을 적고, 그대로 믿어도 되는지 묻는다.

    찾은 까닭까지 계산이 말한다. AI 에게 뜻을 물으면 무엇이든 '모른다는 표시'라고 답해 도움이 되지 않았다.
    """
    df = df.assign(**{c: convert_to_dates(df[c]) for c in dates if c in df.columns})
    df = keep_filled_rows(s, df).reset_index(drop=True)
    # '유난히 먼 값 792줄'은 몇 줄인지만 적은 것이다. 어디의 줄이고 왜 그런지는 아직 말하지 않았다
    said = [f"{c['name']} {c['text']}" for c in s.checks if c["name"] != FAR_VALUES]
    said += [f"{c['name']} {c['text']}" for e in s.runner.records.done for c in e["body"].get("checks") or []]
    said += [f"{a['title']} {a.get('why') or ''}" for a in (*s.asked, *s.get_report()["questions"])]

    def is_known_group(g: dict[str, Any]) -> bool:
        about = [t for t in said if f"{g['rows']:,}" in t]
        # 두 열 사이의 일은 두 열을 함께 말했을 때만 말한 것이다. 같은 사람의 다른 열을 말한 것과 다르다
        if g.get("text") and not g["how"].startswith("scaled"):
            return any(all(c in t for c in (g["column"], *g["also"][:1])) for t in about)
        told = [t for t in about if any(c in t for c in (g["column"], *g["also"]))]
        # 멀리 있다고만 말했다면 '나머지의 두 배'라는 것은 새로 알리는 것이다
        return bool(told) and (not g["how"].startswith("scaled") or any("배" in t for t in told))

    def is_answered_group(g: dict[str, Any]) -> bool:
        """그 줄을 두고 이미 여쭈어 답을 들었는지. 새로 안 것만 적고 같은 줄을 두 번 묻지 않는다."""
        about = [
            q for q in s.get_report()["questions"] if q["answer"] is not None and _is_about_size(q["id"], g["column"])
        ]
        return any(f"{g['rows']:,}" in f"{q['title']} {q['why']}" for q in about)

    pairs = find_pair_oddities(df, hidden)
    told = [{g["column"], *g["also"]} for g in pairs if g["how"].partition(":")[0] == "order"]
    impossible = []
    if s.runner.look_deep:  # 뜻으로 보아 있을 수 없는 짝을 AI 에게 여러 번 묻는다. 2단계의 일이다
        impossible += await _find_impossible_pairs(s, df, {*hidden, *ids})
        impossible += await _find_parts_over_whole(s, df, {*hidden, *ids}, told)
    groups = [
        g for g in [*impossible, *pairs, *find_odd_groups(df, None, hidden, ids)]
        if g["how"] != "blank" and g["score"] >= 1.2 and not is_known_group(g)
        # 0 이 많은 것은 빈값 단계가 이미 따졌다. 한 종류가 통째로 크거나 작은 것은 그 종류의 성질이다
        and not (g["how"] == "spike" and g["example"] == ["0"] and not g["where"])
        and not (g["how"] == "apart" and any(w["whole"] for w in g["where"]))
    ]  # fmt: skip
    kind = {id(g): g["how"].partition(":")[0] for g in groups}  # 물을 것, 경고할 것, 알릴 것의 차례로 적는다
    groups = sorted(groups, key=lambda g: (kind[id(g)] not in NOT_AS_WRITTEN, kind[id(g)] not in WARN_ONLY))
    if not groups:
        s.add_check(
            "그 밖에 다르게 생긴 줄",
            "열마다 적은 꼴과 값을, 두 열씩 짝을 훑음. 이 방법으로 보이는 것은 없음(드러나지 않는 잘못은 알 수 없음)",
        )
        return True
    doubtful = []
    for g in groups:
        ask, text = g["how"].partition(":")[0] in NOT_AS_WRITTEN and not is_answered_group(g), say_group(g)
        warn = ask or g["how"].partition(":")[0] in WARN_ONLY
        s.add_check(f"{g['column']} 에서 다르게 생긴 줄", text, WARN if warn else GUESS, CALC)
        s.save_decision(
            relations={f"group:{g['column']}:{g['how']}": {
                "columns": [g["column"], *g["also"]], "text": f"{g['column']}: {text}", "warn": warn
            }}
        )  # fmt: skip
        if ask:
            doubtful.append(g)
    if not doubtful:
        return True
    return await _ask_doubtful_groups(s, doubtful, df)


async def _ask_doubtful_groups(s: SubstepWork, doubtful: list[dict[str, Any]], df: Any) -> bool:
    """나머지와 다르게 생긴 줄을 적힌 그대로 믿어도 되는지 묻는다. 답을 기다리면 거짓."""
    sure = [g for g in doubtful if g["how"].partition(":")[0] in SURELY_NOT]
    a = s.ask_person(
        {
            "id": "groups",
            "kind": "multi",
            "title": "나머지와 다르게 생긴 줄입니다. 이 가운데 적힌 그대로 믿으면 안 되는 것이 있나요?",
            "guess": "네. " + ", ".join(f"{g['column']} 의 {g['rows']:,}줄" for g in sure) if sure else "",
            "suggest": [f"{g['column']}:{g['how']}" for g in sure] or None,
            "chart": charts.make_bar_chart(
                "다르게 생긴 줄이 몇 줄인가",
                "줄",
                [(write_group_label(g), g["rows"], "b") for g in doubtful],
                whole=len(df),
            ),
            "why": " / ".join(f"{g['column']}: {say_group(g)}" for g in doubtful),
            "options": [
                {"value": NOTHING, "label": "없습니다. 모두 적힌 그대로입니다"},
                *(
                    {
                        "value": f"{g['column']}:{g['how']}",
                        "label": write_group_label(g),
                    }
                    for g in doubtful
                ),
            ],
            "effects": {
                "yes": "그 줄을 '그대로 믿으면 안 되는 줄'로 적습니다. 값은 바꾸지 않습니다."
                + (" 나머지는 '확인 못 함'으로 둡니다." if len(sure) < len(doubtful) else ""),
                "unknown": "찾은 사실만 적고 '확인 못 함'으로 둡니다.",
            },
        }
    )
    if a and a["how"] != "unknown":
        picked = set(a["value"] or [])
        for g in doubtful:
            key = f"{g['column']}:{g['how']}"
            if a["how"] == "yes" and g not in sure:  # 권한 것에 '네'만 누른 것이라, 권하지 않은 줄은 답을 듣지 못했다
                s.add_check(f"{g['column']} 의 {g['rows']:,}줄", "그대로 믿어도 되는지는 확인하지 못함", UNSEEN, NOBODY)
                continue
            text = "적힌 그대로 믿으면 안 되는 줄" if key in picked else "적힌 그대로 맞는 줄"
            s.add_check(f"{g['column']} 의 {g['rows']:,}줄", text, OK, PERSON)
            s.save_decision(group_answers={key: "doubt" if key in picked else "real"})
    elif a:
        s.save_decision(unknowns={"groups": "다르게 생긴 줄을 그대로 믿어도 되는지"})
    return await s.settle_questions()


def _list_category_numbers(s: SubstepWork, facts: list[dict[str, Any]]) -> list[str]:
    """숫자로 적혔지만 크기가 아니라 종류를 가리키는 열('병동 코드' 11·21·31). 크다·작다를 따지지 않는다."""
    known = (s.get_known_meanings() or {"columns": {}})["columns"]
    found = [
        f["name"]
        for f in facts
        if f["mid"] is not None and is_category_number((known.get(f["name"]) or {}).get("meaning") or "", f["name"])
    ]
    if found:
        s.add_check("크기가 아니라 종류를 가리키는 숫자", ", ".join(found[:8]), GUESS, AI)
        s.save_decision(kind_numbers=found)
    return found


def _is_mostly_one_value(y: Any) -> bool:
    """한 값(또는 빈칸)이 절반을 넘는가. 지운 줄은 드물어, 고르게 나뉜 열은 지운 줄을 적은 열이 아니다."""
    return bool(y.value_counts(dropna=False).iloc[0] > len(y) / 2)


def _note_future_rows(s: SubstepWork) -> None:
    """앞날을 미리 만들어 둔 줄이라고 답했으면, 진단한 날 뒤의 줄은 아직 결과가 없는 줄이다."""
    said = {k: v for k, v in (s.state.get("answers") or {}).items() if k.startswith("future:")}
    ahead = next((k.partition(":")[2] for k, v in said.items() if v == "not_yet"), None)
    if ahead and not s.state.get("not_yet"):
        first = pd.Timestamp(s.get_report()["plan"]["today"]) + timedelta(days=1)
        s.save_decision(not_yet={"date": ahead, "from": f"{first:%Y-%m-%d}"})


def _check_level_changes(
    s: SubstepWork, df: Any, dates: list[str], skip: set[str], facts: list[dict[str, Any]]
) -> bool:
    """어느 날부터(또는 어느 기간만) 값의 크기가 뚝 달라진 숫자 열. 기준이나 단위가 바뀐 것인지 묻는다.

    아직 결과를 적지 않은 줄로 보여 그 답부터 들어야 하면 True.
    """
    first = False
    kinds = set(s.state.get("kind_numbers") or [])
    names = [f["name"] for f in facts if f["mid"] is not None and f["name"] not in skip | kinds]
    names = [c for c in names if c not in find_rising_columns(df, names, dates)]
    for x in find_level_shifts(df, names, dates[0]):
        c, x = x["column"], _pick_shorter_side(x, convert_to_dates(df[dates[0]]), df[x["column"]])
        start, end = (f"{x[k]:%Y-%m-%d}" if x[k] is not None else "" for k in ("from", "to"))
        span = f"{start} 부터" if not end else f"{end} 까지" if not start else f"{start} 부터 {end} 까지"
        few, rest = format_as_text(x["after"]), format_as_text(x["before"])
        fact = f"{span} 적힌 {x['rows']:,}줄은 가운데 값이 {few} 이고, 나머지 줄은 {rest} 입니다."
        # 달라진 쪽 전체를 '잘못 적힌 값'이냐고 묻는 질문은 사실과 어긋난다. 까닭은 여기서 묻는다
        while found := [q for q in s.get_report()["questions"] if q["answer"] is None and _is_about_size(q["id"], c)]:
            s.save_decision(answers={q["id"]: "real" for q in found})
        likely, because = explain_level_shift(df[c], convert_to_dates(df[dates[0]]), x)
        guess = {
            "changed": f"네. {span} 적힌 값은 단위나 기준이 다릅니다",
            "not_yet": f"{span} 적힌 줄은 아직 결과를 적지 않은 줄입니다",
        }
        a = s.ask_person(
            {
                "id": f"level:{c}",
                "title": f"'{c}' 은(는) {span} 왜 이렇게 달라졌나요?",
                "guess": guess.get(likely, ""),
                "suggest": likely or None,
                "why": f"{fact} 바로 앞뒤 날끼리 견줘도 뚝 달라집니다.{because}",
                "options": [
                    {"value": "changed", "label": "재는 기준이나 단위가 달랐습니다"},
                    {"value": "real", "label": "같은 기준인데 실제로 값이 달라졌습니다"},
                    {"value": "not_yet", "label": "아직 결과를 적지 않은 줄입니다 (앞날을 미리 만들어 둔 줄 등)"},
                ],
                "effects": {
                    "yes": "그대로 견주면 안 되는 값이라고 적어 2단계에 알립니다. 값은 바꾸지 않습니다.",
                    "unknown": "값이 달라진 때만 적고, 까닭은 '확인 못 함'으로 둡니다.",
                },
            }
        )
        if a is None:
            first |= likely == "not_yet"
            continue
        same = a["value"] if a["how"] != "unknown" else ""
        said = {
            "changed": "기준이나 단위가 달라 그대로 견주면 안 됨",
            "real": "같은 기준이고 실제로 값이 달라진 것",
            "not_yet": "아직 결과를 적지 않은 줄이라 실제 값이 아님. 배우거나 평가할 때 빼야 할 줄",
        }
        text = f"{fact.removesuffix('입니다.')}임. {said.get(same) or _explain_uncertainty(likely)}. 값은 그대로 둠"
        s.add_check(f"{c} 의 크기가 달라진 때", text, WARN if same != "real" else OK, PERSON if same else NOBODY)
        s.save_decision(
            relations={f"level:{c}": {"columns": [c], "text": text, "same": same or None, "warn": same != "real"}}
        )
        if same == "not_yet" or not same and likely == "not_yet":
            _mark_rows_without_result(s, df, dates[0], x)
    return first


def _pick_shorter_side(x: dict[str, Any], when: Any, v: Any) -> dict[str, Any]:
    """달라진 쪽은 줄이 적은 쪽이다. '9월까지 왜 달랐나요'가 아니라 '10월부터 왜 달라졌나요'라고 묻는다."""
    day = when.dt.floor("D")[v.notna() & when.notna()]
    if x["from"] is not None and x["to"] is not None or 2 * x["rows"] <= len(day):
        return x
    turned = {"before": x["after"], "after": x["before"], "rows": len(day) - x["rows"]}
    if x["from"] is None:
        return {**x, **turned, "from": day[day > x["to"]].min(), "to": None}
    return {**x, **turned, "from": None, "to": day[day < x["from"]].max()}


def _mark_rows_without_result(s: SubstepWork, df: Any, date: str, x: dict[str, Any]) -> None:
    """아직 결과를 적지 않은 줄이 어디서부터인지 적어 둔다. 그 줄의 앞날 날짜와 0 을 두고 따로 묻거나 말하지 않는다."""
    since = x["from"] if x["to"] is None else x["to"] + timedelta(days=1)
    s.save_decision(not_yet={"date": date, "from": f"{since:%Y-%m-%d}"})
    if any(q["id"] == f"future:{date}" and q["answer"] is None for q in s.get_report()["questions"]):
        s.save_decision(answers={f"future:{date}": "real"})


def _explain_uncertainty(likely: str) -> str:
    if likely == "not_yet":
        return "아직 결과를 적지 않은 줄로 보이지만 확인하지 못함. 그렇다면 배우거나 평가할 때 빼야 함"
    return "기준이 바뀐 것인지, 실제로 달라진 것인지, 아직 적지 않은 줄인지 확인하지 못함"


def _is_about_size(qid: str, c: str) -> bool:
    return qid in (f"range:{c}", f"scale:{c}") or qid.startswith(f"range:{c}=")


def _check_reused_numbers(s: SubstepWork, df: Any, dates: list[str], hidden: Any) -> None:
    """번호마다 늘 같던 내용이 한꺼번에 바뀐 번호. 다른 대상이 번호를 이어 쓴 것인지 묻는다."""
    names = [str(c) for c in df.columns if str(c) not in dates and str(c) not in hidden]
    found = find_reused_numbers(df[[*names, dates[0]]], names, dates[0])
    if not found:
        return
    by, show = found["by"], s.show_value(found["by"])
    listed = [
        f"{show(x['who'])} ({x['since']:%Y-%m-%d} 부터 {', '.join(x['columns'][:3])} 바뀜)" for x in found["found"]
    ]
    more = f" 외 {len(listed) - 5}개" if len(listed) > 5 else ""
    first = found["found"][0]
    turned = [
        f"{c} {s.show_value(c)(was)} → {s.show_value(c)(now)}"
        for c, was, now in zip(first["columns"][:3], first["was"], first["now"], strict=False)
    ]
    who = ", ".join(show(x["who"]) for x in found["found"][:5]) + more
    a = s.ask_person(
        {
            "id": f"passed_on:{by}",
            "title": f"'{by}' {who} 은(는) 중간에 다른 것이 같은 번호를 이어 쓴 것인가요?",
            "guess": "",  # 옮긴 것인지 바뀐 것인지는 표에 적혀 있지 않다
            "suggest": None,
            "why": f"번호마다 늘 같던 내용이 이 번호들에서만 한날 함께 바뀝니다. 예: {show(first['who'])} 은(는) "
            f"{first['since']:%Y-%m-%d} 부터 {', '.join(turned)}.",
            "options": [
                {"value": "other", "label": "네. 앞과 뒤가 서로 다른 것입니다"},
                {"value": "same", "label": "아니요. 같은 것이고 내용만 바뀌었습니다"},
            ],
            "effects": {
                "unknown": "바뀐 때만 적고, 같은 것인지는 '확인 못 함'으로 둡니다.",
            },
        }
    )
    if a is None:
        return
    same = a["value"] if a["how"] != "unknown" else ""
    reads = {"other": "번호가 같아도 앞과 뒤가 다른 것임", "same": "같은 것이고 내용만 바뀜"}
    text = f"{', '.join(listed[:5])}{more}. {reads.get(same, '같은 것인지는 확인하지 못함')}. 값은 그대로 둠"
    s.add_check(f"{by} 의 번호를 이어 쓴 곳", text, WARN if same != "same" else OK, PERSON if same else NOBODY)
    s.save_decision(
        relations={
            f"passed_on:{by}": {
                "columns": [by, *first["columns"]],
                "text": text,
                "same": same or None,
                "warn": same != "same",
                "since": {show(x["who"]): f"{x['since']:%Y-%m-%d}" for x in found["found"]},
            }
        }
    )


def _check_days_off(s: SubstepWork, df: Any, dates: list[str], skip: set[str], facts: list[dict[str, Any]]) -> None:
    """한 줄도 없는 요일과, 쉰 다음 날에 며칠 치가 모인 것으로 보이는 열."""
    kinds = set(s.state.get("kind_numbers") or [])
    names = [f["name"] for f in facts if f["mid"] is not None and f["name"] not in skip | kinds]
    found = find_weekdays_off(df, dates[0], names)
    if not found:
        return
    off, rest, day = "·".join(found["off"]), "·".join(found["before"]), found["after"]
    fact, piled = f"{off}요일에 적힌 줄이 하나도 없음", found["piled"]
    if not piled:
        s.add_check("기록이 없는 요일", f"{fact} ({dates[0]})", GUESS)
        s.save_decision(relations={f"days_off:{dates[0]}": {"columns": [dates[0]], "text": fact, "warn": False}})
        return
    told = ", ".join(f"{x['column']} 평균 {x['after']:,.3g} (다른 요일 {x['usual']:,.3g})" for x in piled[:4])
    who = ", ".join(x["column"] for x in piled[:4])
    a = s.ask_person(
        {
            "id": f"days_off:{dates[0]}",
            "title": f"{day}요일에 적힌 {who} 은(는) {rest}요일의 몫까지 모아 적은 값인가요?",
            "guess": f"네. {rest}요일의 몫까지 모아 적은 값입니다",
            "suggest": "sum",
            "why": f"{fact.removesuffix('없음')}없고, {day}요일 값만 유난히 큽니다. {told}.",
            "options": [
                {"value": "sum", "label": f"{rest}요일의 몫까지 모은 값입니다"},
                {"value": "real", "label": f"{day}요일 하루의 값입니다"},
            ],
            "effects": {
                "yes": f"{day}요일 값은 하루치가 아니라고 적어 2단계에 알립니다. 값은 바꾸지 않습니다.",
                "unknown": f"{day}요일 값이 크다는 사실만 적고, 까닭은 '확인 못 함'으로 둡니다.",
            },
        }
    )
    if a is None:
        return
    said = a["value"] if a["how"] != "unknown" else ""
    reads = {"sum": f"{rest}요일의 몫까지 모은 값이라 하루치가 아님", "real": f"{day}요일 하루의 값"}
    text = f"{fact}. {day}요일 {told}. {reads.get(said, '까닭은 확인하지 못함')}. 값은 그대로 둠"
    s.add_check(f"{day}요일에 큰 값", text, WARN if said != "real" else OK, PERSON if said else NOBODY)
    columns = [dates[0], *(x["column"] for x in piled)]
    s.save_decision(
        relations={
            f"days_off:{dates[0]}": {"columns": columns, "text": text, "same": said or None, "warn": said != "real"}
        }
    )


async def _check_renamed_categories(s: SubstepWork, df: Any, dates: list[str], skip: set[str]) -> bool:
    """어느 날부터 종류의 이름이 달라진 열. 같은 것인지 이름으로 알 수 없으면 묻는다. 답을 기다려야 하면 False."""
    skip = {*skip, s.get_report()["plan"].get("source_column")}  # 이어 붙인 파일의 이름은 때마다 다른 것이 당연하다
    names = [c for c in map(str, df.columns) if c not in skip and c not in dates and not is_split_ready(df[c])]
    known = (s.get_known_meanings() or {"columns": {}})["columns"]
    for x in find_changed_names(df, names, dates[0]) if dates else []:
        c, show = x["column"], s.show_value(x["column"])
        gone, new = (", ".join(show(v) for v in x[k][:6]) for k in ("gone", "new"))
        until, since = f"{x['until']:%Y-%m-%d}", f"{x['since']:%Y-%m-%d}"
        meaning = (known.get(c) or {}).get("meaning") or "뜻 모름"
        task = CHANGED_TASK.format(column=c, meaning=meaning, until=until, since=since, gone=gone, new=new)
        said = await s.ask_ai(f"changed:{c}", task, 100, must="is")
        same, state, who = read_kind_word(said), GUESS, AI
        fact = f"{gone} 은(는) {until} 까지만, {new} 은(는) {since} 부터만 나옴"
        if same != "same":  # 다른 것이라는 AI 의 말은 이름이 다르다는 것뿐이다. 이름만 바꾼 같은 곳일 수 있어 묻는다
            a = s.ask_person(
                {
                    "id": f"changed:{c}",
                    "title": f"'{c}' 에서 앞의 '{gone}' 과(와) 뒤의 '{new}' 은(는) 같은 것인가요?",
                    "guess": "",
                    "suggest": None,
                    "why": f"{fact.removesuffix('나옴')}나옵니다.",
                    "options": [
                        {"value": "same", "label": "같은 것을 이름만 바꾸거나 나눠 적었습니다"},
                        {"value": "other", "label": "앞의 것이 없어지고 다른 것이 새로 생겼습니다"},
                    ],
                    "effects": {"unknown": "이름이 바뀐 때만 적고, 같은 것인지는 '확인 못 함'으로 둡니다."},
                }
            )
            if a is None:
                return False
            same = a["value"] if a["how"] != "unknown" else ""
            state, who = (OK, PERSON) if same in ("same", "other") else (UNSEEN, NOBODY)
        reads = {"same": "같은 것을 새 이름으로 적은 것으로 봄", "other": "다른 것으로 바뀐 것으로 봄"}
        text = f"{fact}. {reads.get(same, '같은 것인지는 확인하지 못함')}. 값은 그대로 둠"
        s.add_check(f"{c} 의 이름이 바뀐 때", text, WARN if state == GUESS else state, who)
        s.save_decision(relations={f"changed:{c}": {"columns": [c], "text": text, "same": same or None}})
    return True


async def _note_filled_in_values(s: SubstepWork, df: Any, skip: set[str]) -> None:
    """숫자를 직접 쟀는지 채워 넣었는지 적은 열. 있으면 그 줄 수를 적고 값은 그대로 둔다."""
    known = (s.get_known_meanings() or {"columns": {}})["columns"]
    few = [c for c in map(str, df.columns) if c not in skip and 2 <= df[c].nunique() <= 6 and not is_number(df[c])]
    if not few:
        return
    show = {c: {s.show_value(c)(v): v for v in df[c].value_counts().index} for c in few}
    lines = "\n".join(f"- {c} ({(known.get(c) or {}).get('meaning') or '뜻 모름'}): {', '.join(show[c])}" for c in few)
    found = (await s.ask_ai("filled", FILLED_TASK.format(lines=lines), 80, must="found")).get("found")
    c, value = (found.get("column"), found.get("value")) if isinstance(found, dict) else (None, None)
    if not isinstance(c, str) or c not in show or not isinstance(value, str) or value not in show[c]:
        return
    rows = int((df[c] == show[c][value]).sum())
    if rows > len(df) / 2 or c == s.state.get(
        "target"
    ):  # 어느 쪽인지 거꾸로 적었을 수 있다. 보통의 값을 의심하지 않는다
        return
    text = f"'{value}' 인 {rows:,}줄의 숫자는 실제로 잰 값이 아니라 어림하거나 채워 넣은 값으로 보임."
    text += " 줄과 값은 그대로 두고 2단계에 알림"
    s.add_check(f"{c} 의 쓰임", text, WARN, AI)
    s.save_decision(relations={f"filled:{c}": {"columns": [c], "text": text}})


async def _note_row_marks(s: SubstepWork, df: Any, skip: set[str]) -> None:
    """그 줄을 분석에서 어떻게 다룰지 적은 열(지운 줄·시험용 줄·가중치). 있다는 것만 적고 줄은 그대로 둔다."""
    known = (s.get_known_meanings() or {"columns": {}})["columns"]
    names = [str(c) for c in df.columns if str(c) not in skip]
    few = [c for c in names if 2 <= df[c].nunique() <= 6 or df[c].nunique() == 1 and df[c].isna().any()]
    few = [c for c in few if _is_mostly_one_value(df[c]) or is_split_ready(df[c])]
    show = {c: ", ".join(s.show_value(c)(v) for v in df[c].value_counts().index[:6]) for c in few}
    show |= {
        c: "숫자" for c in names if c not in few and df[c].nunique() > 6 and is_number(df[c]) and (df[c] > 0).all()
    }
    if not show:
        return
    lines = "\n".join(
        f"{n}) {c} ({(known.get(c) or {}).get('meaning') or '뜻 모름'}): {v}"
        for n, (c, v) in enumerate(show.items(), 1)
    )
    said = await s.ask_ai("marks", MARKS_TASK.format(lines=lines), 30 * len(show) + 80, names=list(show))
    for n, c in enumerate(show, 1):
        use, told = split_word_and_note(said.get(str(n)))
        if c in few and is_split_ready(df[c]):  # 적힌 값이 모두 train·test 같은 말이면 계산으로 안다
            use = "split"
        values = {s.show_value(c)(v): v for v in df[c].dropna().unique()} if c in few else {}
        value = values.get(told.strip("'\""))
        counts = df[c].value_counts()
        if use == "void" and c in few and (value is None or counts[value] > len(df) / 2) and len(counts) <= 2:
            value = counts.index[-1]  # 지운 줄은 드물다. 어느 쪽인지 거꾸로 적었으면 드문 값으로 본다
        if use == "void" and value is not None:
            rows = int((df[c] == value).sum())
            if rows > len(df) / 2:  # 줄의 절반이 넘으면 무효 표시가 아니라 보통의 값이다
                continue
            text = f"'{s.show_value(c)(value)}' 인 {rows:,}줄은 지웠거나 무효인 줄로 보임. 줄은 그대로 둠"
        elif use == "split" and c in few:
            text = f"학습용과 시험용을 미리 나눠 둔 열로 보임({show[c]}). 단서가 아님"
        elif use == "weight" and c not in few:
            text = "한 줄이 몇 명을 대표하는지 적은 가중치로 보임. 단서가 아님"
        else:
            continue
        s.add_check(f"{c} 의 쓰임", text, WARN, AI)
        s.save_decision(relations={f"{use}:{c}": {"columns": [c], "text": text}})
