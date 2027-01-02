"""한 줄이 무엇인지와 열마다의 뜻을 찾아 확인받는다."""

from __future__ import annotations

import math
import re
from typing import Any

from ada.core.stage_records import digest_of
from ada.security.pii_masking import mask_text
from agents.data_diagnosis.column_meanings import (
    ONLY_BRIEFLY,
    explain_misfit,
    find_column_meanings,
    find_week_meaning,
    make_unknown_meaning,
    revise_and_ask_unknown,
)
from agents.data_diagnosis.file_checks import keep_data_rows
from agents.data_diagnosis.final_check import write_told_codes
from agents.data_diagnosis.substep_text import add_unit, make_short_id, shorten_line
from agents.data_diagnosis.substep_work import (
    AI,
    CALC,
    GUESS,
    MADE,
    NOBODY,
    OK,
    PERSON,
    UNSEEN,
    WARN,
    SubstepWork,
    by_its_name,
)
from agents.data_diagnosis.table_prompts import JUDGE_RULES
from agents.data_diagnosis.value_and_blank_checks import (
    SHOWN_AT_ONCE,
    confirm_score_directions,
    confirm_value_meanings,
    describe_codes,
    describe_value_range,
    find_badly_read_columns,
    normalize_meaning,
)
from pipelines.tabular_ml.diagnosis import substep_charts as charts
from pipelines.tabular_ml.diagnosis.column_measurements import (
    is_not_a_date,
)
from pipelines.tabular_ml.diagnosis.plain_names import (
    find_one_letter_apart,
    is_ambiguous_name,
    is_shortened_from,
    name_tells,
)
from pipelines.tabular_ml.diagnosis.text_value_formats import explain_written_form

COLUMNS_AT_ONCE = 30


LANGUAGE_TASK = """[할 일] '{what}' 표의 열 이름은 줄임말입니다. 이름과 값, 자료가 나온 곳으로 보아
어느 나라 말에서 줄였는지만 답합니다.
{lines}
답: {{"lang": "…"}}"""


EXPAND_TASK = """[할 일] '{what}' 표의 열 이름은 줄임말입니다. 원래 말로 풉니다.
- 열 이름은 {lang} 에서 줄인 말입니다.
- full: 그 나라 말로 된 원래 말 전체. 그 분야의 실무 서류에서 쓰는 말이고, 줄임말의 글자가 차례로 들어 있어야 합니다
- ko: full 을 우리말로 옮긴 뜻
- 값이 그 뜻에 맞는지 보고, 맞지 않으면 다른 말을 찾습니다. 모르면 null 입니다.
{lines}
답: {{"1": {{"full": "…", "ko": "…"}}, "2": {{…}}}}"""


MANY_SHORT = 5  # 뜻이 애매한 줄임말이 이만큼이면 어느 나라 말인지부터 따져 한꺼번에 푼다


DOUBT_TASK = """[할 일] '{what}' 표의 열마다 AI 가 짐작한 뜻이 있습니다. 의심하며 따집니다.
이 표를 만든 사람에게 확인하지 않아도 될 만큼 분명한지 1~5 로 매깁니다.
- 5: 이름에 뜻이 그대로 적혀 있다  4: 줄인 이름이지만 누구나 그렇게 읽는다
- 3: 그럴듯하지만 다른 것을 가리킬 수도 있다  2: 이름의 일부를 지어내서 풀었다  1: 이름이나 값과 맞지 않는다
{lines}
답: {{"1": 5, "2": 3, …}}"""


CLEAR_FROM = 4  # 정답을 아는 열 779개로 견준 것: 이렇게 물으면 틀린 짐작 47개 가운데 37개를 묻는다(전 방식 32개)


MANY_DOUBTFUL = 2, 0.25  # 애매한 열이 이만큼이면 열보다 먼저 무슨 자료인지 확인받는다. 그 답으로 여러 열이 풀린다


async def check_row_meaning(s: SubstepWork) -> None:
    row, unsure = s.state["row"], "row_shape" in (s.state.get("unknowns") or {})
    known = {"number": (MADE, AI), "ai": (GUESS, AI)}.get(s.state.get("row_by"), (OK, PERSON))
    if not await s.settle_questions():
        return
    df = keep_data_rows(*s.get_table())  # 합계 줄과 설명 줄은 '표 읽기'에서 따로 보았다
    s.add_check("무엇을 하나씩 적은 표인가", row, *((UNSEEN, NOBODY) if unsure else known))
    ids = [c["name"] for c in s.get_report()["columns"] if c["role"] == "id"]
    for c in ids:
        again = int(df[c].dropna().duplicated().sum())
        s.add_check(c, f"거의 줄마다 다른 번호. 겹치는 번호 {again:,}개" if again else "줄마다 다른 번호")
    rest = [c for c in df.columns if str(c) not in ids]
    twice = int(df[rest].duplicated().sum())
    s.add_check("번호만 다르고 나머지가 똑같은 줄" if ids else "똑같은 줄", f"{twice:,}줄")
    s.add_chart(
        "twice",
        charts.make_split_chart(
            "앞에 나온 줄과 똑같은 줄이 있나" + (" (번호 열은 빼고 견줌)" if ids else ""),
            "줄",
            [("처음 나온 줄", len(df) - twice, "a"), ("앞과 똑같은 줄", twice, "b")],
        ),
    )
    s.show_findings()
    s.finish_substep(f"'{row}'씩 적은 표입니다. 똑같은 줄은 {twice:,}줄입니다.", f"{row}씩 적음, 똑같은 줄 {twice:,}줄")


async def confirm_column_meanings(s: SubstepWork) -> None:
    """무슨 자료이고 열과 값이 무슨 뜻인지. 분명한 것은 보여 주기만 하고, 애매하거나 모르는 것만 묻는다."""
    report, agent = s.get_report(), s.runner.agent
    _use_fixes(s)
    known = await _find_meanings(s, report, ask_first=True)
    about = known["about"].get("what") or ""
    asked_first = not known["columns"]
    if asked_first:  # 줄임말이 대부분이라 아직 열을 읽지 않았다. 무슨 자료인지부터 듣고 한 번만 읽는다
        s.save_decision(understood=known, unclear=known["guessed"])
        if not await s.settle_questions("about_data"):
            return
        known = await _read_as_told(s, report, known)
        about = s.state.get("about") or about
    unclear = known.get("guessed") or not about
    given = s.state.get("about") and "about_data" not in (s.state.get("answers") or {})  # 처음부터 적어 주었다
    if not unclear and not given and not asked_first:
        first, (most, share) = await _keep_doubtful_columns(s, known, report), MANY_DOUBTFUL
        asked = sum(bool(k.get("ask")) for k in first["columns"].values())
        unclear = [about] if asked >= max(most, share * len(first["columns"])) else False
    s.save_decision(understood=known, unclear=unclear)
    # 무슨 자료인지에 따라 열의 뜻이 달라진다 — 애매한 열이 많으면 그것부터 확인받고, 그 답으로 뜻을 다시 읽는다
    if not await s.settle_questions("about_data"):
        return
    told, known = await _read_again_as_told(s, about, known, agent, report)
    now = _drop_misfit_guesses(await _spell_out(s, await _keep_doubtful_columns(s, known, report), report), report)
    now = _mark_written_dates(s, now)
    now = _fill_number_columns(now, report, len(s.get_table()[0]))
    now = await _find_trade_words(s, await _merge_same_readings(s, now), report)
    now = _drop_rejected_guesses(s, _confirm_short_names(s, _pick_reading(s, now)))
    s.save_decision(understood=now, **({"unclear": False} if told else {}))
    if any(a["id"].startswith("meaning:") for a in s.asks):
        return  # 틀렸다고 고른 열의 뜻부터 듣는다
    # 값의 뜻과 점수의 방향은 한 번에 묻는다
    if not await s.settle_questions() or not all([await confirm_value_meanings(s), await confirm_score_directions(s)]):
        return
    write_told_codes(s)
    now = s.get_known_meanings()
    about = told or now["about"].get("what") or ""
    s.add_check("무슨 자료", about or "모름", *((OK, PERSON) if told else (GUESS, AI) if about else (UNSEEN, NOBODY)))
    counts, rows = _show_known_meanings(s, now, about)
    s.show_findings()
    written = f"설명표 {counts['written']}, " if counts["written"] else ""
    s.finish_substep(
        f"{about or '무슨 자료인지 모르는 표'}{'(으)로 보고' if about else '이지만'}, "
        f"열 {len(rows)}개의 뜻을 적었습니다. "
        f"뜻을 모르는 열은 {counts['unseen']}개입니다.",
        f"{about or '무슨 자료인지 모름'} · 사람 확인 {counts['ok']}, "
        f"{written}한 번에 확인 {counts['together']}, "
        f"AI 가 읽음 {counts['named']}, 번호로만 앎 {counts['counted']}, "
        f"추정 {counts['guess']}, 모름 {counts['unseen']}",
    )


def _show_known_meanings(s: SubstepWork, now: dict[str, Any], about: str) -> tuple[Any, list[list[str]]]:
    """모든 열의 뜻을 카드와 표로 보이고, 뜻을 어떻게 알았는지 센다. (어떻게 알았는지마다의 수, 표의 줄)을 준다."""
    marks = {c: _describe_source(k) for c, k in now["columns"].items()}
    counts = {k: sum(m == k for m in marks.values()) for k in KNOWN_AS}
    s.add_chart(
        "sure",
        charts.make_split_chart(
            "뜻을 어떻게 알았나", "개", [(name, counts[k], tone) for k, (name, tone, _) in KNOWN_AS.items()]
        ),
    )
    hidden = s.get_report()["pii"]
    first = ("unseen", "guess", "together", "named", "counted", "written", "ok")
    order = sorted(now["columns"], key=lambda c: first.index(marks[c]))
    s.add_chart(
        "columns",
        {
            "type": "cards",
            "title": "열마다 뜻과 값의 생김새",
            "about": about or "모름",
            "fix": True,  # 묻지 않은 뜻도 틀려 보이면 카드에서 바로 고친다
            "cards": [
                {
                    **(
                        s.make_column_card(c)
                        or {"name": c, "kind": "none", "text": "값을 가린 열" if c in hidden else ""}
                    ),
                    "say": add_unit(now["columns"][c]),
                    "codes": describe_codes(now["columns"][c]),
                    "state": marks[c],
                }
                for c in order
            ],
        },
    )
    rows = [
        [
            c,
            add_unit(k),
            describe_codes(k),
            KNOWN_AS[marks[c]][0],
            KNOWN_AS[marks[c]][2],
        ]
        for c, k in now["columns"].items()
    ]
    s.add_table("모든 열의 뜻", ["열", "뜻", "값의 뜻", "어떻게 알았나", "누가"], rows)
    s.add_check("사람이 하나씩 알려 주거나 확인한 뜻", f"{counts['ok']}개", OK, PERSON if counts["ok"] else CALC)
    if counts["written"]:
        files = ", ".join((s.get_table()[1].get("described") or {}).get("files") or [])
        s.add_check("올린 설명표에 적힌 뜻", f"{counts['written']}개. '{files}' 에 적힌 말을 그대로 씀", OK)
    if many := [c for c, m in marks.items() if m == "together"]:
        names = ", ".join(many[:8]) + (" 등" if len(many) > 8 else "")
        text = f"{names}. 틀린 짐작이 섞였을 수 있어 뒤 단계에서 사실로 못 박지 않음"
        s.add_check(f"여럿을 한 번에 확인한 뜻 {len(many)}개", text, MADE, PERSON)
    s.add_check(
        "이름과 값으로 읽은 열",
        f"{counts['named']}개. 묻지 않았고 확인받은 것은 아님. 틀린 뜻이 보이면 고칠 수 있음",
        MADE,
        AI,
    )
    for key, label in (("guess", "추정으로 남은 열"), ("unseen", "뜻을 모르는 열")):
        left = [c for c, m in marks.items() if m == key]
        if left:
            state, who = (GUESS, AI) if key == "guess" else (UNSEEN, NOBODY)
            s.add_check(f"{label} {len(left)}개", ", ".join(left[:8]) + (" 등" if len(left) > 8 else ""), state, who)
    df = s.get_table()[0]
    for c, k in now["columns"].items():
        if c in df.columns and c not in hidden and is_not_a_date(df[c], k.get("type") or "", c):
            text = "이름은 날짜인데 날짜가 아닌 숫자가 적혀 있음. 이름이 잘못 붙었을 수 있음"
            s.add_check(f"{c} 의 이름과 값", text, WARN)
            s.save_decision(relations={f"name:{c}": {"columns": [c], "text": text, "warn": True}})
    return counts, rows


async def _read_again_as_told(
    s: SubstepWork, about: str, known: dict[str, Any], agent: Any, report: dict[str, Any]
) -> tuple[str | None, dict[str, Any]]:
    """무슨 자료인지 들은 답이 짐작과 다르면, 그 답에 비추어 열의 뜻을 다시 읽는다. (뜻, 들은 답)을 준다."""
    told = s.state.get("about")
    if told and told == about:  # 짐작이 맞았다. 그 짐작으로 읽은 뜻이라 다시 읽을 것이 없다
        known = {**known, "about": {**known["about"], "told": told}}
    elif told or s.state.get("about_wrong"):
        known = {**known, "about": {"what": told or ""}}
    if told and told != about:
        again = await s.run_once(
            "relearn:" + told,
            lambda: revise_and_ask_unknown(
                agent._ask_model,
                report,
                s.get_masker(),
                s.get_person_notes,
                known,
                agent._clock,
                other=not _is_same_meaning(told, about),
                must=True,
            ),
        )
        # 답을 받지 못했다. 다른 자료를 두고 읽은 뜻은 믿지 않고 사람에게 묻는다
        known = {**known, **(again or {"columns": _to_be_asked(known["columns"])})}
        known["about"] = {**known["about"], "told": told}
    return told, known


def _fill_number_columns(known: dict[str, Any], report: dict[str, Any], rows: int) -> dict[str, Any]:
    """번호 열은 입력으로 쓰지 않아 묻지 않는다. 그러니 이름이 말해 주지 않는 것을 AI 의 짐작으로 적지도 않는다.

    SARZA(한 번에 짠 묶음)를 '제품 번호'라고 적으면 틀린 사실이 뒤로 넘어간다. 계산으로 아는 것만 적는다.
    """
    columns = dict(known["columns"])
    for c in report["columns"]:
        k = columns.get(c["name"])
        if (
            not k
            or c["role"] != "id"
            or c["name"] in report["pii"]
            or k["basis"] in ("person", "notes")
            or k.get("ask")
        ):
            continue
        name, filled = str(c["name"]).strip(), rows - c["n_missing"]
        hangul = bool(re.search("[가-힣]", name))
        if not hangul and name_tells(name, k["meaning"]):
            continue
        each = (
            "줄마다 하나씩 다른"
            if c["n_unique"] >= filled
            else f"서로 다른 값 {c['n_unique']:,}개가 여러 줄에 되풀이되는"
        )
        meaning = f"{name.replace('_', ' ')} ({each} 번호)" if hangul else f"{each} 번호"
        kept = {x: v for x, v in k.items() if x in ("family", "unused")}
        columns[c["name"]] = {
            **make_unknown_meaning(""), **kept, "meaning": meaning, "type": "id", "state": "guess", "basis": "values",
            "ask": False, "open": not hangul, "counted": not hangul,
            "why": "무엇의 번호인지는 표에 적혀 있지 않습니다.",
        }  # fmt: skip
    return {**known, "columns": columns, "short": [c for c in known.get("short") or [] if c in columns]}


SAME_TASK = """[할 일] '{what}' 표의 열을 읽은 뜻이 줄마다 둘(가, 나) 있습니다.
두 뜻이 재는 것이 같은지 줄마다 하나씩 고릅니다.
- same: 같은 것을 말만 다르게 적음(지름과 직경). 단위를 적고 안 적은 차이도 same
- wider: 한쪽이 더 자세할 뿐 서로 어긋나지 않음(무게와 수확한 무게)
- other: 서로 다른 것(다른 물질, 다른 대상이나 장소, 다른 때, 개수와 비율)
{lines}
답은 모든 줄에 대해 {{"줄1": "same", "줄2": "other", …}} 모양으로 적습니다."""


async def _merge_same_readings(s: SubstepWork, known: dict[str, Any]) -> dict[str, Any]:
    """두 가지로 읽은 뜻이 말만 다르면 하나로 본다. 같은 것을 고르게 하는 것은 시간 낭비다.

    AI 가 답하지 못했으면 둘 다 남겨 사람이 고르게 한다.
    """
    columns = dict(known["columns"])
    two = [c for c in known.get("short") or [] if columns[c].get("also")]
    if not two:
        return known
    lines = "\n".join(f"줄{n}) 가: {add_unit(columns[c])} | 나: {columns[c]['also']}" for n, c in enumerate(two, 1))
    task = SAME_TASK.format(what=known["about"].get("what") or "무엇인지 모르는", lines=lines)
    key = "same:" + digest_of([task])[:12]
    said = await s.run_once(key, lambda: s.runner.agent._ask_model(JUDGE_RULES, task, 14 * len(two) + 60), {})
    for n, c in enumerate(two, 1):
        if str((said or {}).get(f"줄{n}") or "").strip().lower() == "same":
            columns[c] = {x: v for x, v in columns[c].items() if x != "also"}
    return {**known, "columns": columns}


def _has_words_not_in_name(name: str, meaning: str) -> bool:
    """뜻에 이름에 없는 말이 들어 있는지. 띄어쓰기만 다르면 같은 말이다."""
    return re.sub("[^가-힣]", "", meaning) != re.sub("[^가-힣]", "", name)


WORD_KIND_TASK = """표의 열 이름마다 어떤 말인지 하나씩 고릅니다.
- daily: 집이나 학교에서 쓰는 말로만 된 이름이다(출발시각, 사람수, 받은돈, 나이, 기온)
- trade: 그 업종이나 학문에서 일하는 사람이 쓰는 말이 하나라도 들어 있다(감가상각비, 재원일수, 평잔)
- twoways: 쉬운 말이지만 띄어 읽는 자리나 낱말에 따라 전혀 다른 뜻이 된다(나무판수 → 나무판 수 / 나무 판 수)
답: {{"줄1": "daily", "줄2": "trade", …}}
{lines}"""


PLAIN_WORDS_TASK = """[할 일] '{what}' 표에서 그 업종 사람이 쓰는 열 이름입니다.
처음 보는 사람이 알아듣게 줄마다 쉬운 말로 풉니다.
- 이름을 그대로 되풀이하지 않습니다.
  이름에 든 업종 말이 무엇을 가리키는지 풀어 적습니다(재원일수 → 병원에 입원해 있던 날 수)
- 이름과 값에 없는 내용을 보태지 않습니다
- 세는 단위가 이름에 있으면 그 단위로 적습니다(월령 → 태어난 지 몇 달인지)
- 잘 모르는 말도 글자와 값을 보고 가장 그럴듯한 뜻을 적습니다
{lines}
답: {{"줄1": "…", "줄2": "…", …}}"""


NAMES_AT_ONCE = 15


async def _find_trade_words(s: SubstepWork, known: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    """우리말 이름이라도 업종 말(여굴)이나 두 가지로 읽히는 말이면 쉬운 말로 풀어 확인받는다.

    AI 에게 '뜻이 분명한가'를 물으면 모르는 업종 말도 그렇다고 한다. 어디서 쓰는 말인지 고르게 하면 가려낸다.
    """
    columns, facts = dict(known["columns"]), {c["name"]: c for c in report["columns"]}
    listed = list(known.get("short") or [])
    plain = [
        c
        for c, k in columns.items()
        if re.search("[가-힣]", c) and not k.get("ask") and not k.get("unused") and c not in listed
        and k["basis"] not in ("person", "notes") and k["meaning"] and facts[c]["role"] != "id"
    ]  # fmt: skip
    told = await _ask_line_by_line(s, "word_kind", WORD_KIND_TASK, plain, lambda c: c, 12)
    hard = [c for c in plain if told[c].lower() in ("trade", "twoways")]
    for c in plain:
        if told[c].lower() == "daily" and _has_words_not_in_name(c, columns[c]["meaning"]):
            # 일상 말이면 이름이 곧 뜻이다. 말을 바꾸거나 보탠 것('퍼낸양' → '퍼낸 흙의 양')은 쓰지 않는다
            columns[c] = {**columns[c], "meaning": re.sub(r"_[^_가-힣]*$", "", c).replace("_", " ").strip()}
    what = known["about"].get("what") or "무엇인지 모르는"
    task = PLAIN_WORDS_TASK.replace("{what}", what.replace("{", "").replace("}", ""))
    read = await _ask_line_by_line(
        s, "plain_words", task, hard, lambda c: f"{c} | 값: {describe_value_range(facts[c], s.get_masker())}", 40
    )
    for c in hard:
        say = mask_text(read[c])[:60]
        if say and not explain_misfit(say, facts[c]):
            columns[c] = {**columns[c], "meaning": say, "unit": "" if "(" in say else columns[c].get("unit")}
        columns[c] |= {"state": "guess", "open": True}
    return {**known, "columns": columns, "short": [*listed, *hard]}


async def _ask_line_by_line(
    s: SubstepWork, key: str, task: str, names: list[str], show: Any, each: int, *, again: bool = False
) -> dict[str, str]:
    """열마다 한 줄씩 묻고 열마다 답을 받는다. 답하지 않은 열은 빈 글이다."""
    got = dict.fromkeys(names, "")
    for i in range(0, len(names), NAMES_AT_ONCE):
        part = names[i : i + NAMES_AT_ONCE]
        text = task.format(lines="\n".join(f"줄{n}) {show(c)}" for n, c in enumerate(part, 1)))
        if again:
            text += "\n모르는 줄도 빠뜨리지 않고 null 로 답합니다."
        asked = f"{key}:{i}:" + digest_of([text])[:12]
        tokens = each * len(part) + 60
        said = await s.run_once(asked, lambda t=text, k=tokens: s.runner.agent._ask_model(JUDGE_RULES, t, k), {})
        said = by_its_name(said, part)
        got |= {c: one.strip() for c, one in said.items() if isinstance(one, str)}
        left = [c for c in part if c not in said]
        if not left or s.was_missed(asked):
            continue
        if again:
            s.not_seen(f"{', '.join(left)}. 다시 물어도 답이 없었음")
        else:  # 빠뜨린 줄만 모아 다시 묻는다
            got |= await _ask_line_by_line(s, key, task, left, show, each, again=True)
    return got


def _pick_reading(s: SubstepWork, known: dict[str, Any]) -> dict[str, Any]:
    """서로 다른 두 뜻으로 읽히는 열(HOYDE_M: 신장 · 높이)은 사람이 하나를 고른다.

    한 질문에 둘을 함께 적고 '네'를 받으면 어느 쪽에 '네'인지 알 수 없다.
    """
    columns, listed = dict(known["columns"]), known.get("short") or []
    two = [c for c in listed if columns[c].get("also")]
    for c in two:
        one, other, qid = add_unit(columns[c]), columns[c]["also"], f"meaning:{c}"
        a = s.ask_person(
            {
                "id": qid,
                "kind": "meaning",
                "title": f"'{c}' 은(는) 어느 쪽인가요?",
                "why": "이름이 두 가지로 읽힙니다. 둘 다 아니면 직접 적어 주세요.",
                "options": [{"value": m, "label": m} for m in (one, other)],
                "effects": {"unknown": "둘 중 어느 쪽인지 모르는 채로 넘깁니다."},
            }
        )
        if a is not None:
            s.apply_answer({"id": qid, "kind": "text"}, a)
        both = {"meaning": f"{one} 또는 {other}", "unit": "", "state": "guess", "ask": False, "open": True}
        columns[c] = {x: v for x, v in {**columns[c], **both}.items() if x != "also"}
    return {**known, "columns": columns, "short": [c for c in listed if c not in two]}


def _drop_rejected_guesses(s: SubstepWork, known: dict[str, Any]) -> dict[str, Any]:
    """사람이 틀렸다고 한 짐작을 다시 읽어 또 내놓으면 쓰지 않는다 — 모르는 채로 두는 것이 낫다."""
    columns = dict(known["columns"])
    for c, k in columns.items():
        if _is_wrong(s, c, k):
            left = {x: v for x, v in k.items() if x in ("family", "unused")}
            columns[c] = {
                **make_unknown_meaning("앞에서 짐작이 틀렸다고 하신 열입니다."),
                **left,
                "ask": True,
                "open": True,
            }
    return {**known, "columns": columns}


def _is_wrong(s: SubstepWork, c: str, k: dict[str, Any]) -> bool:
    wrong = (s.draft["memo"].get("wrong:" + c) or {}).get("value") or []
    return k["basis"] not in ("person", "notes") and normalize_meaning(k["meaning"]) in wrong


def _confirm_short_names(s: SubstepWork, known: dict[str, Any]) -> dict[str, Any]:
    """이름이 뜻을 말해 주지 않고 AI 도 온전히 믿지는 못한 열(chg_amt)을 한 장에 모아, 틀린 칸만 고쳐 적게 한다.

    고쳐 적은 열은 사람이 알려 준 뜻, 그대로 둔 열은 한 번에 확인한 뜻, 비운 열은 모르는 열이 된다.
    """
    columns, listed = dict(known["columns"]), known.get("short") or []
    if not listed:
        return known
    # 사람이 이미 답한 열을 짐작으로 다시 보이지 않는다. 뜻이 그대로면 앞서 답한 질문을 그대로 쓴다
    pool = {**s.draft["earlier"], **s.draft["answers"]}
    ids = [make_short_id({c: add_unit(columns[c]) for c in part}) for part in _split_into_sheets(listed)]
    was_told = [] if all(i in pool for i in ids) else [c for c in listed if f"meaning:{c}" in pool]
    told = s.draft["memo"].setdefault("short:" + ids[0], {"value": was_told, "sec": 0})["value"]
    for c in told:
        _ask_meaning(s, c)
    listed = [c for c in listed if c not in told]
    if not any(i in pool for i in ids):  # 틀렸다고 한 짐작을 또 보이지 않는다
        listed = [c for c in listed if not _is_wrong(s, c, columns[c])]
    for part in _split_into_sheets(listed):
        read = {c: add_unit(columns[c]) for c in part}
        a = s.ask_person(
            {
                # 뜻을 다시 읽어 달라졌으면 다른 질문이다 — 앞서 한 답이 보지 않은 뜻까지 확인한 것이 되지 않게 한다
                "id": make_short_id(read),
                "kind": "codes",
                "title": f"업종에서 쓰거나 달리 읽힐 수 있는 열 {len(part)}개를 이렇게 풀었습니다. 틀린 것이 있나요?",
                "guess": "카드마다 적은 뜻이 모두 맞습니다",
                "suggest": read,
                "codes": list(read),
                "fill": read,
                "chart": {
                    "type": "cards",
                    "title": "",
                    "cards": [
                        {**(s.make_column_card(c) or {"name": c, "kind": "none", "text": ""}), "say": m}
                        for c, m in read.items()
                    ],
                },
                "why": "이름만 보고 AI 가 잘못 알 수 있는 열입니다. "
                "틀린 칸만 고쳐 적고, 뜻을 모르는 열은 칸을 비워 주세요.",
                "effects": {
                    "yes": "모두 이 뜻으로 뒤 단계에 넘깁니다.",
                    "unknown": "AI 짐작으로 쓰되 '추정'으로 적습니다.",
                },
            }
        )
        if a is None:
            continue
        wrong = set(a["value"]) if a["how"] == "no" else set()  # 고치거나 비운 칸
        for c in part:
            if a["how"] == "unknown":
                columns[c] = {**columns[c], "ask": False, "open": True}
            elif c in wrong:
                was = s.draft["memo"].setdefault("wrong:" + c, {"value": [], "sec": 0})["value"]
                if (bare := normalize_meaning(columns[c]["meaning"])) and bare not in was:
                    was.append(bare)
                left = {k: v for k, v in columns[c].items() if k in ("family", "unused")}
                columns[c] = {
                    **make_unknown_meaning("앞에서 짐작이 틀렸다고 하신 열입니다."),
                    **left,
                    "ask": True,
                    "open": True,
                }
                _ask_meaning(s, c)  # 장에 고쳐 적은 뜻이 이미 답으로 와 있다(split_sheet_answers)
            else:
                sure = {"state": "guess", "basis": "person", "ask": False, "open": False, "together": True}
                columns[c] = {**columns[c], **sure}
    return {**known, "columns": columns}


def _split_into_sheets(names: list[str]) -> list[list[str]]:
    """한 장에 다 보이는 수로 고르게 나눈다. 한두 개만 담긴 장이 따로 나오지 않게 한다."""
    size = math.ceil(len(names) / math.ceil(len(names) / SHOWN_AT_ONCE)) if names else 1
    return [names[i : i + size] for i in range(0, len(names), size)]


def _ask_meaning(s: SubstepWork, c: str) -> None:
    """짐작이 틀렸다고 한 열의 뜻. 모르는 열이 많아도 빠뜨리지 않게 여기서 바로 묻는다."""
    qid = f"meaning:{c}"
    a = s.ask_person(
        {
            "id": qid,
            "kind": "meaning",
            "title": f"'{c}' 은(는) 무슨 뜻인가요?",
            "why": "앞에서 짐작이 틀렸다고 하셨습니다. 아시는 뜻을 적어 주세요.",
            "effects": {"unknown": "뜻을 모르는 채로 넘깁니다."},
        }
    )
    if a is not None:
        s.apply_answer({"id": qid, "kind": "text"}, a)


LOOKED_AT = {  # 살펴볼 열을 언제 적은 값으로 보았나. 모르는 것을 나중 값이라고 하지 않는다
    "after": "결과를 보고 적은 것으로 보이는 열",
    "unknown": "결과보다 먼저 적었는지 표만으로는 모르는 열",
    "before": "결과와 관계가 아주 크지만 먼저 적힌 값으로 보이는 열",
}


KNOWN_AS = {  # 뜻을 어떻게 알았나 → (이름, 색, 누가)
    "ok": ("사람이 확인", "ok", PERSON),
    "written": ("올린 설명표에 적힘", "ok", CALC),
    "together": ("여럿을 한 번에 확인", "a", PERSON),  # 틀린 짐작이 섞여도 '네' 한 번에 지나가기 쉽다
    "named": ("AI 가 읽음, 묻지 않음", "a", AI),
    "counted": ("무엇의 번호인지 모름, 계산만 함", "a", CALC),
    "guess": ("추정", "guess", AI),
    "unseen": ("모름", "unseen", NOBODY),
}


def _describe_source(k: dict[str, Any]) -> str:
    if k["state"] == "unknown" or not k["meaning"]:
        return "unseen"
    if k["basis"] in ("person", "notes"):
        return "written" if k.get("written") else "together" if k.get("together") else "ok"
    if k.get("counted"):
        return "counted"
    return "guess" if k.get("open", k["state"] != "sure") else "named"


def _use_fixes(s: SubstepWork) -> None:
    """사람이 카드에서 바로 고친 뜻을 답으로 적는다."""
    for qid, a in s.draft["answers"].items():
        if a.get("fixed"):
            what = qid.partition(":")[2]
            s.save_decision(answers={qid: a["value"]}, **({} if what else {"about": a["value"]}))
            title = f"'{what}' 의 뜻을 직접 고침" if what else "무슨 자료인지 직접 고침"
            s.asked.append({"id": qid, "title": title, "options": [], "kind": "meaning"})


def _add_name_if_missing(name: str, told: str) -> str:
    """설명표에 뜻 대신 덧붙이는 말만 적혔으면(최고기온 → '기상청에서 받은 값') 이름을 앞에 붙인다."""
    words = re.findall(r"[가-힣]{2,}", name)
    pieces = {w[i : i + 2] for w in words for i in range(len(w) - 1)}
    if not pieces or any(p in told.replace(" ", "") for p in pieces):
        return told
    return f"{' '.join(words)} — {told}"


def _read_data_dictionary(s: SubstepWork, report: dict[str, Any]) -> dict[str, Any]:
    """함께 올린 설명표에 적힌 뜻. 자료를 만든 사람이 적은 말이라 AI 가 다시 짐작하지 않고, 묻지도 않는다."""
    told = (s.get_table()[1].get("described") or {}).get("columns") or {}
    columns = {
        c["name"]: {
            **make_unknown_meaning(""), "meaning": _add_name_if_missing(c["name"], mask_text(told[c["name"]])),
            "state": "sure", "basis": "notes", "written": True,
            "ask": False, "open": False, "tells": True, "unused": bool(c.get("role") in ("id", "constant")),
        }
        for c in report["columns"] if told.get(c["name"])
    }  # fmt: skip
    return {"columns": columns} if columns else {}


async def _read_as_told(s: SubstepWork, report: dict[str, Any], guess: dict[str, Any]) -> dict[str, Any]:
    """무슨 자료인지 들은 뒤 모든 열을 읽는다. 사람도 모르면 짐작한 자료로 보고 읽는다."""
    told, about = s.state.get("about") or "", guess["about"]
    if told and told != about.get("what"):  # 짐작의 분야와 줄의 뜻도 틀린 자료의 것이라 함께 버린다
        about = {"what": told}
    elif not told and s.state.get("about_wrong"):
        about = {"what": ""}
    known = await _find_meanings(s, report, about, key=f"read:{told or about.get('what') or ''}")
    if told:
        return {**known, "about": {**known["about"], "told": told}}
    return {**known, "about": {"what": ""}} if s.state.get("about_wrong") else {**known, "guessed": guess["guessed"]}


async def _find_meanings(
    s: SubstepWork,
    report: dict[str, Any],
    about: dict[str, Any] | None = None,
    *,
    key: str = "understand",
    ask_first: bool = False,
) -> dict[str, Any]:
    """AI 가 읽은 열의 뜻. 답을 받지 못한 열은 조용히 넘기지 않고 '모름'으로 남겨 묻는다."""
    agent, known = s.runner.agent, _read_data_dictionary(s, report)
    if about:
        known = {"columns": {}, **known, "about": about}

    async def read_all() -> dict[str, Any]:
        """끝까지 읽은 것만 돌려준다. 도중에 끊기면 읽은 데서 한 번 더 잇고, 그래도 안 되면 읽지 못한 것이다."""
        now = known or None
        for _ in range(2):
            now = await find_column_meanings(
                agent._ask_model,
                report,
                s.get_masker(),
                s.get_person_notes,
                now,
                None,
                agent._clock,
                ask_first=ask_first,
            )
            if not now.get("error"):
                return now
        raise ConnectionError(now["error"])

    known = await s.run_once(key, read_all, {}) or known
    if ask_first and known.get("guessed") and not known.get("columns"):
        return known
    names = [c["name"] for c in report["columns"]]
    columns = known.get("columns") or {}
    missed = [c for c in names if c not in columns]
    if missed:
        s.add_check("AI 가 읽지 못한 열", f"{len(missed)}개. 뜻을 모르는 열로 둡니다", UNSEEN, NOBODY)
    return {
        **known,
        "about": known.get("about") or {},
        "columns": {c: columns.get(c) or make_unknown_meaning("AI 의 답을 받지 못했습니다.") for c in names},
    }


async def _keep_doubtful_columns(s: SubstepWork, known: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    """물을 열을 줄인다 — 짐작을 값과 함께 의심하며 다시 읽혀, 달리 읽힐 수 있다고 한 열만 묻는다.

    열이 많아 간단히만 읽은 열도 여기서 값과 함께 다시 본다.
    값의 모양이 짐작과 어긋난 열과 이름 자체가 여러 뜻인 열(신장 · status)은 다시 읽히지 않고 묻는다.
    답을 받지 못한 열도 묻는다. 묻지 않은 뜻은 뒤 단계에 '추정'으로 넘어가고, 화면에서 사람이 고칠 수 있다.
    """
    columns, facts, masker = known["columns"], {c["name"]: c for c in report["columns"]}, s.get_masker()
    again = [
        c for c, k in columns.items() if k.get("ask") and k["why"] in ("", ONLY_BRIEFLY) and not is_ambiguous_name(c)
    ]
    clear: set[str] = set()
    short: list[str] = []  # 거의 분명하다고 했지만 이름이 그 뜻을 말해 주지는 않는 열
    for i in range(0, len(again), COLUMNS_AT_ONCE):
        part = again[i : i + COLUMNS_AT_ONCE]
        lines = "\n".join(
            f"{n}) {c} | 값: {describe_value_range(facts[c], masker)} | 짐작: {add_unit(columns[c])}"
            for n, c in enumerate(part, 1)
        )
        task = DOUBT_TASK.format(what=known["about"].get("what") or "무엇인지 모르는", lines=lines)
        tokens = 12 * len(part) + 60
        key = f"doubt:{i}:" + digest_of([task])[:12]
        said = await s.run_once(key, lambda t=task, k=tokens: s.runner.agent._ask_model(JUDGE_RULES, t, k), {})
        grades = {c: _read_grade((said or {}).get(str(n))) for n, c in enumerate(part, 1)}
        clear |= {c for c, g in grades.items() if g >= CLEAR_FROM}
        short += [c for c, g in grades.items() if g == CLEAR_FROM and not name_tells(c, columns[c]["meaning"])]
    settled = {"ask": False, "open": False}
    out = {c: {**k, **settled} if c in clear else k for c, k in columns.items()}
    # 값을 제대로 읽지 못한 열은 이름이 쉬워도 뜻이 분명하다고 하지 않는다('예약시간' 이 시각인지 길이인지)
    for c, why in find_badly_read_columns(report).items():
        k = out.get(c)
        if k and not k.get("unused") and k["basis"] not in ("person", "notes"):
            if "시간의 길이" in why and k["meaning"]:
                out[c] = {
                    **k,
                    "meaning": f"{k['meaning'].replace('시각', '시간')} (몇 시간인지 적은 길이)",
                    "type": "amount",
                    "unit": "시간",
                }
            _ask_again(out, c, why)
    # 0·1 로 나눠 적은 열(zone_A · zone_B …)은 그 이름의 것인지 아닌지라 글자를 몰라도 뜻이 선다
    lettered = [c for c in columns if not _is_yes_or_no(facts[c])]
    for c, letters in find_one_letter_apart(lettered).items():
        k = out[c]
        if not k.get("unused") and k["basis"] not in ("person", "notes"):
            _ask_again(
                out, c, f"이름이 {' · '.join(letters)} 한 글자만 다른 열들입니다. 이 글자가 무엇인지 표에는 없습니다."
            )
    short = [c for c in short if not out[c].get("ask")]
    if len(short) == 1:  # 하나면 묶을 것이 없다. 그 열의 카드로 묻는다
        _ask_again(out, short.pop(), "줄여 적은 이름이라 다른 뜻일 수도 있습니다.")
    return {**known, "columns": out, "short": short}


async def _spell_out(s: SubstepWork, known: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    """우리말도 영어도 아닌 줄임말(TL_KL = Traglastklasse)이 많으면, 그 나라 말로 먼저 풀고 우리말로 옮긴다.

    물을 열의 짐작만 바꾼다. 줄임말의 글자가 들어 있지 않은 풀이는 지어낸 것이라 짐작으로도 보이지 않는다.
    """
    columns, facts = dict(known["columns"]), {c["name"]: c for c in report["columns"]}
    unread = [
        c
        for c, k in columns.items()
        if c.isascii() and k["basis"] not in ("person", "notes") and not name_tells(c, k["meaning"])
    ]
    short = [c for c in unread if columns[c].get("ask")]
    if len(short) < MANY_SHORT:
        return known
    # 줄임말이 이렇게 많은 표에서는 AI 가 분명하다고 한 것도 함께 푼다(DTV 를 '총중량'으로 읽고도 5점을 준다)
    sure = [c for c in unread if not columns[c].get("ask") and not columns[c].get("unused")]
    short += sure

    def write_listed(part: list[str]) -> str:
        return "\n".join(
            f"{n}) {c} | 값: {describe_value_range(facts[c], s.get_masker())}" for n, c in enumerate(part, 1)
        )

    what = known["about"].get("what") or "무엇인지 모르는"
    # 어느 나라 말인지부터 짧게 묻는다. 영어·우리말이면 이미 읽은 뜻이 그 풀이라, 다시 푸는 시간을 쓰지 않는다
    task = LANGUAGE_TASK.format(what=what, lines=write_listed(short[:COLUMNS_AT_ONCE]))
    told = await s.run_once(
        "language:" + digest_of([task])[:12], lambda: s.runner.agent._ask_model(JUDGE_RULES, task, 30), {}
    )
    lang = shorten_line(told.get("lang"), 30) if isinstance(told, dict) else ""
    if not lang or re.search("영어|한국|English|Korean", lang, re.IGNORECASE):
        return known
    told = {}
    parts = [short[i : i + COLUMNS_AT_ONCE] for i in range(0, len(short), COLUMNS_AT_ONCE)]
    first_round, given_up = len(parts), set()
    for n_part, part in enumerate(parts):
        task = EXPAND_TASK.format(what=what, lines=write_listed(part), lang=lang)
        again = n_part >= first_round
        if again:
            task += "\n답의 열쇠는 위 목록의 번호입니다. 모르는 줄도 빠뜨리지 않고 null 로 답합니다."
        key = "expand:" + digest_of([task])[:12]
        said = await s.run_once(
            key,
            lambda t=task, p=part: s.runner.agent._ask_model(JUDGE_RULES, t, 40 * len(p) + 80),
            {},
        )
        told |= by_its_name(said, part, list(columns))
        given_up |= set(part) if s.was_missed(key) else set()
        if not again and (left := [c for c in part if c not in told and c not in given_up]):
            parts.append(left)  # 빠뜨린 열만 한 번 더 묻는다
    if left := [c for c in short if c not in told and c not in given_up]:
        # 풀어 보지 못했으니 앞서 읽은 짐작을 그대로 두고 묻는다
        s.not_seen(f"줄임말 풀이: {', '.join(left)}. 다시 물어도 답이 없었음")
    for c in (c for c in short if c in told):
        one = told[c] if isinstance(told[c], dict) else {}
        full, ko = shorten_line(one.get("full"), 60), shorten_line(one.get("ko"), 60)
        if c in sure:  # 분명하다고 읽은 뜻은 바꾸지 않는다. 다르게도 읽히면 함께 보여 사람이 고르게 한다
            if ko and not _is_same_meaning(ko, columns[c]["meaning"]):
                columns[c] = {**columns[c], "also": ko}
        elif full and ko and is_shortened_from(c, full):
            why = f"{lang} '{full}' 의 줄임말로 보았습니다."
            columns[c] = {**columns[c], "meaning": ko, "unit": "", "why": why}
        else:
            left = {k: v for k, v in columns[c].items() if k in ("family", "unused")}
            why = f"{lang} 줄임말로 보이지만 풀지 못했습니다."
            columns[c] = {**make_unknown_meaning(why), **left, "ask": True, "open": True}
    # 분명하다고 했던 열은 하나씩 묻지 않고 한 질문에 모아 틀린 것만 고르게 한다
    together = [*(known.get("short") or []), *(c for c in sure if c not in (known.get("short") or []))]
    return {**known, "columns": columns, "short": together}


def _to_be_asked(columns: dict[str, Any]) -> dict[str, Any]:
    """이름이 말해 주지도, 사람이 알려 주지도 않은 뜻은 모두 묻는 것으로."""
    why = "다른 자료로 보고 읽은 뜻이라 맞는지 확인이 필요합니다."  # 까닭이 있으면 다시 의심해 읽고 접지 않는다
    out = dict(columns)
    for c, k in columns.items():
        if k["basis"] not in ("person", "notes") and not k.get("unused") and not name_tells(c, k["meaning"]):
            out[c] = {**k, "why": why, "open": True, "ask": not k.get("family") or bool(k.get("ask"))}
    return out


def _drop_misfit_guesses(known: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    """값의 모양과 어긋나는 짐작은 권하지 않는다. 까닭을 보이고, 값이 말해 주는 뜻이 있으면 그것을 짐작으로 묻는다."""
    columns, facts, gone = dict(known["columns"]), {c["name"]: c for c in report["columns"]}, set()
    for c, k in known["columns"].items():
        if k["basis"] in ("person", "notes") or k.get("unused") or c not in facts:
            continue
        if k.get("also") and explain_misfit(k["also"], facts[c]):
            columns[c] = k = {x: v for x, v in k.items() if x != "also"}
        if why := explain_misfit(k["meaning"], facts[c]):
            columns[c] = {**make_unknown_meaning(why), **({"family": k["family"]} if k.get("family") else {})}
            if instead := find_week_meaning(facts[c]):
                columns[c] |= {"meaning": instead, "state": "guess", "basis": "guess"}
            columns[c] |= {"ask": True, "open": True, "doubt": why}
            gone.add(c)
    return {**known, "columns": columns, "short": [c for c in known.get("short") or [] if c not in gone]}


def _mark_written_dates(s: SubstepWork, known: dict[str, Any]) -> dict[str, Any]:
    """값은 날짜의 꼴('20-kov-2023')인데 뜻이 날을 말하지 않으면 그 뜻은 틀렸다. 날짜라고 보여 주고 묻는다."""
    df, columns = s.get_table()[0], dict(known["columns"])
    for c, k in known["columns"].items():
        if c not in df or k["basis"] in ("person", "notes") or re.search(r"날|일자|일시|때|시점|date", k["meaning"]):
            continue
        form = explain_written_form(df[c])
        if form and form["code"] in ("month_words", "no_year", "ago"):
            why = f"'{k['meaning']}'(으)로 짐작했지만, 값이 {form['name']}의 꼴이라 맞지 않습니다."
            columns[c] = {**make_unknown_meaning(why), "meaning": "날짜", "state": "guess", "basis": "guess"}
            columns[c] |= {"ask": True, "open": True, "doubt": why}
    short = [c for c in known.get("short") or [] if columns[c].get("doubt") is None]
    return {**known, "columns": columns, "short": short}


def _is_same_meaning(a: str, b: str) -> bool:
    """두 뜻이 같은 말인지 — 짧은 쪽의 낱말이 모두 다른 쪽에도 있다('교량 폭' 과 '다리의 교량 폭')."""
    one, two = sorted((re.findall(r"[가-힣A-Za-z0-9]+", x.partition("(")[0]) for x in (a, b)), key=len)
    return normalize_meaning(a) == normalize_meaning(b) or bool(one) and all(any(w in x for x in two) for w in one)


def _is_yes_or_no(fact: dict[str, Any]) -> bool:
    stats = fact.get("stats") or {}
    return fact["n_unique"] <= 2 and (not stats or (stats["min"], stats["max"]) in ((0, 1), (0, 0), (1, 1)))


def _read_grade(said: Any) -> int:
    """1~5 로 매긴 점수. 답이 없거나 알아볼 수 없으면 0 — 분명하다고 보지 않는다."""
    values = [*said.values(), ""] if isinstance(said, dict) else [said]
    return next((int(m[1]) for v in values if (m := re.fullmatch(r"\s*([1-5])(?:\.0)?\s*점?\s*", str(v)))), 0)


def _ask_again(columns: dict[str, dict[str, Any]], name: str, why: str) -> None:
    """이름이 쉬워 보여도 뜻이 분명하다고 하지 않고 묻는다."""
    k = columns[name]
    state = "guess" if k["state"] == "sure" else k["state"]
    columns[name] = {**k, "state": state, "ask": True, "open": True, "why": why}
