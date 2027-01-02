"""도메인 파악 — 무슨 자료인지와 **모든 열**의 뜻을 AI 가 하나씩 알아낸다.

열의 뜻을 먼저 모으고, 그것을 근거로 무슨 자료인지 정한다. 자료부터 짐작하면 그 짐작에 맞춰 열의 뜻을 지어낸다.
열을 빠뜨리지 않도록 몇 개씩 나눠 묻고, 답이 잘리면 반으로 나눠 다시 묻고, 답이 없는 열은 한 번 더 묻는다.
AI 가 스스로 매긴 확신은 믿지 않는다. 사람이 적어 준 글에 있거나, 이름이 줄임말 없이 뜻을 말해 주고(코드가 이름의
모양으로 가린다) 값의 종류도 맞을 때만 '확인됨'으로 적고, 나머지는 '추정'이나 '모름'으로 남긴다.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Awaitable, Callable
from typing import Any

from ada.security.pii_masking import Masker, mask_text
from agents.data_diagnosis.investigation_prompt import describe_calculated_facts, describe_table
from agents.data_diagnosis.own_decisions import JUDGE_RULES, AskModel
from agents.data_diagnosis.read_once import SAME_SO_FAR, add_table_text
from agents.data_diagnosis.time_plan import Clock
from agents.tool_use_loop import UnreadableAnswerError
from pipelines.tabular_ml.diagnosis.column_names import (
    clean_meaning,
    find_nameless,
    find_silent,
    get_family_name,
    group_alike,
    is_meaningless_name,
)
from pipelines.tabular_ml.diagnosis.meaning_questions import get_person_meanings, is_same_as_guess, remove_group_number
from pipelines.tabular_ml.diagnosis.plain_names import find_one_letter_apart, name_tells
from tools.person_notes import PersonNotes

Understanding = dict[str, Any]  # {"about": {...}, "columns": {열: {...}}, "notes": 글의 번호}
TOGETHER = 10  # 한 번에 묻는 열의 수
FULL = 60  # 자세히 묻는 묶음의 수. 나머지는 뜻만 짧게 묻는다 — 열이 수백 개여도 몇 분 안에 끝나게
SHORT_TOGETHER = 30
MAX_ITEMS = 400  # 하나씩 묻는 묶음의 수. 넘는 열은 '모름'으로 두고 그렇게 적는다
ONLY_BRIEFLY = "열이 많아 간단히만 살펴봤습니다."
TOO_MANY = "열이 너무 많아 뜻을 하나씩 알아보지 못했습니다."
NO_ANSWER = "이름과 값만으로는 뜻을 알 수 없습니다."
LEFT_OUT = "AI 가 다시 물어도 이 열의 뜻을 답하지 않았습니다."

ABOUT_TASK = """[할 일] 무슨 자료인지 파악합니다. 열 이름과 값, 파악해 둔 열의 뜻, 사람이 알려 준 것을 함께 봅니다.
- 먼저 자료를 가장 분명하게 말해 주는 열을 둘셋 고르고(evidence), 그 열들이 함께 가리키는 것으로 정합니다.
- '짐작'이라고 적힌 뜻은 틀릴 수 있습니다. 짐작 하나만 보고 정하지 않습니다.
- 모르는 것은 지어내지 않고 null 로 둡니다.
답: {"evidence": ["열 이름"],
 "domain": "분야(짧게. 예: 통신, 의료)", "what": "무슨 자료인지 이름처럼 짧게. 예: 통신사 고객별 이용 기록",
 "row": "한 줄이 가리키는 것(짧게). 예: 고객 한 명", "who": "누구에게서 또는 어디서 모았는지. 모르면 null",
 "purpose": "보통 무엇을 알려고 모으는 자료인지 한 구절. 모르면 null",
 "other": "열 이름만으로는 달리 볼 수도 있으면 그 다른 자료를 이름처럼 짧게. 없으면 null"}"""
COLUMNS_TASK = """[할 일] 아래 열마다 무엇을 적은 열인지 적습니다. 하나도 빠뜨리지 않습니다.
표의 다른 열들과 함께 보아 어느 분야의 자료인지 떠올리고, 그 분야에서 이 이름과 값이 무엇인지 적습니다.
- set: 먼저, 줄임말 열들이 어느 분야에서 함께 쓰는 지표 묶음인지 그 이름. 줄임말이 없거나 모르면 null
열마다 아래 여섯 가지를 이 순서대로 적습니다.
- col: 그 번호의 열 이름을 그대로 옮겨 적은 것. 이름이 여럿 묶인 번호도 하나로 답합니다.
- full: 이름이 줄임말일 때만, 그 분야에서 쓰는 원래 말 전체. 줄임말이 아니거나 모르면 null
- meaning: 뜻을 우리말로 짧게(full 이 있으면 그것을 옮긴 말). 이름과 값이 말한 것만 적습니다. 이름에 없는 대상이나
  상태(무엇의 · 누구의 · 당시의 · 실제 · 총 · 완료된)를 보태지 않습니다(팔린수 → 팔린 수, 물온도 → 물 온도).
  알 수 없으면 null 로 두고 지어내지 않습니다.
- unit: 이름·설명에 적혀 있거나 뜻에서 분명한 단위(나이 → 살). 짐작이면 null
- type: amount(크기를 잰 수) | count(센 수) | rate(비율·점수) | yesno(둘 중 하나) | category(나누는 이름·등급)
  | id(하나를 가리키는 번호) | date(날짜·시각) | name(이름) | text(글)
- from: person(사람이 알려 준 글에 있다) | name(열 이름이 그대로 말해 준다) | values(값을 보고 짐작) | guess(그 밖)
값이 1·2·S 같은 기호이고 그 뜻이 분명할 때만 맨 뒤에 codes {"값": "뜻"} 을 하나 더 적습니다.
열쇠는 열의 번호입니다.
답: {"set": "…", "1": ["col", null, "meaning", null, "type", "from"],
"2": ["col", "full", "meaning", "unit", "type", "from", {"1": "…", "2": "…"}], …}"""
_IN_ORDER = ("col", "full", "meaning", "unit", "type", "from", "codes")


def _named_parts(answer: dict[str, Any]) -> dict[str, Any]:
    """차례대로 짧게 적은 답을 이름 붙은 답으로 편다. 이름을 열마다 다시 쓰게 하면 읽는 시간의 절반이 거기 든다."""
    return {
        k: dict(zip(_IN_ORDER, v, strict=False)) if isinstance(v, list) and str(k) != "set" else v
        for k, v in answer.items()
    }


SHORT_TASK = """[할 일] 아래 열마다 무엇을 적은 열인지 우리말로 아주 짧게 적습니다. 하나도 빠뜨리지 않습니다.
알 수 없으면 null 로 두고 지어내지 않습니다.
답: {"1 열 이름": "뜻", "2 열 이름": null, …}"""
REVISE_TASK = """[할 일] 사람이 자료에 대해 새로 알려 주었습니다. 이 글로 보아 지금까지 적은 것 가운데
틀렸거나 더 분명해진 것만 고칩니다.
글에 없는 것은 바꾸지 않습니다. 고칠 것이 없으면 빈 객체로 답합니다.
답: {"about": {"domain": "…", "what": "…", "row": "…", "who": "…"},
 "columns": {"열 이름": {"meaning": "고친 뜻", "unit": null}}}"""

ENOUGH = 3  # 대부분의 열에 실마리가 없을 때, 뜻을 아는 열이 이만큼은 있어야 무슨 자료인지 말할 수 있다
_ABOUT = {"domain": 40, "what": 120, "row": 80, "who": 120, "purpose": 160, "other": 120}
# 무슨 자료인지는 열 이름이 말해 줄 때만 안다. 이름만 보고 뜻이 분명한 열이 이보다 적으면 AI 의 짐작일 뿐이다
PLAIN_ENOUGH, PLAIN_SHARE = 3, 0.4
DOMAIN_FIRST = (
    "이 자료는 '{}' 로 보입니다(아직 짐작). 그 분야에서 쓰는 말로 열을 해석하되, 값의 모양이 맞지 않으면 "
    "이 짐작을 따르지 않습니다."
)
_PART = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])")
# cp·tp·hdl 같은 줄임말이 낀 이름은 이름만으로 뜻을 안다고 하지 않는다. 아래는 누구나 아는 짧은 말이다
_EVERYDAY = frozenset("id no of in to is on by at or per ph tv kg km cm mm hr am pm day yy mm dd".split())
# '분류 또는 등급을 나타내는 지표'처럼 무엇을 적었는지는 말하지 않는 풀이
_SAYS_NOTHING = re.compile(
    r"(?:(?:분류|등급|구분|수치|숫자|값|지표|상태|표시|범주|항목|변수|데이터|특성"
    r"|또는|및|나타내는|관련|기타|[을를의,]|[A-Za-z]$)\s*)+$"
)
_KINDS = frozenset("amount count rate yesno category date id name text".split())
_IN_YEARS = re.compile(r"^(?:만\s*)?(?:살|세|년생|years?(?: old)?)$", re.I)
_WORD = re.compile(r"[가-힣]{2,}|[A-Za-z]{3,}")
_HANGUL = re.compile(r"[가-힣]+")
# 문장 끝. '다·요' 하나로 끊으면 '회사마다 ' 처럼 문장 가운데서 끊긴다 — 흔한 맺음말 두 글자만 본다
_SENTENCE = re.compile(r"[.!?。\n]+|(?<=니다|이다|었다|였다|한다|된다|있다|없다|어요|아요|해요|세요|예요)\s")
_SHORT_WORD = re.compile(r"[A-Za-z]{1,4}")
# 홀소리 없이 이어진 닿소리 — 여러 말의 머리글자를 붙인 것(trestbps)
_CLUSTER = re.compile(r"[bcdfghjklmnpqrstvwxz]{5,}")
# 무엇의 값인지는 말하지 않는 낱말 하나(status → 무엇의 상태?). 이런 이름은 이름만으로 뜻을 안다고 하지 않는다
_VAGUE = frozenset(
    "status state result type kind class category flag code value score level grade group label target outcome "
    "rank stage mark 상태 결과 유형 종류 구분 분류 코드 값 점수 등급 단계 그룹 표시 여부".split()
)


async def find_column_meanings(
    ask: AskModel,
    report: dict[str, Any],
    masker: Masker,
    hear: Callable[[], PersonNotes],
    known: Understanding | None = None,
    show: Callable[[Understanding], Awaitable[None] | None] | None = None,
    clock: Clock | None = None,
    *,
    ask_first: bool = False,
) -> Understanding:
    """모든 열의 뜻. ``known`` 에 이미 있는 열은 다시 묻지 않는다. 연결이 끊기면 그때까지 안 것과 오류를 함께 남긴다.

    hear: 사람이 지금까지 적어 준 글을 읽는다(물을 때마다 새로 읽는다). show: 한 묶음을 알 때마다 불린다.
    ask_first: 줄임말이 대부분인 표는 무슨 자료인지 짐작까지만 하고 돌려준다(guessed). 사람에게 확인받고 나서 열을
    한 번만 읽는다 — 짐작으로 읽고 답을 들은 뒤 다시 읽으면 같은 일을 두 번 한다.
    """
    notes, clock = hear(), clock or Clock()
    out: Understanding = {
        "about": dict((known or {}).get("about") or {}),
        "columns": dict((known or {}).get("columns") or {}),
        "notes": (known or {}).get("notes", notes.version),
    }
    unfinished = bool((known or {}).get("unread"))  # 무슨 자료인지를 다시 확인하기 전에 끊겼다
    facts = {c["name"]: c for c in report["columns"]}
    out["columns"] = {c: v for c, v in out["columns"].items() if c in facts}
    nameless = set(find_nameless(list(facts)))
    first = not out["about"] and not out["columns"]
    only_guessed = bool(out["about"].get("what")) and not out["columns"] and not notes.about  # 물었지만 사람도 몰랐다
    if first:
        out["notes"] = notes.version
    try:
        silent = [] if notes.about else [c for c in find_silent(report["columns"]) if c not in out["columns"]]
        hidden = set(silent) if len(silent) > len(facts) / 2 else set()
        if hidden:  # 실마리가 없는 열이 대부분이면 묻지 않는다 — 물으면 그럴듯하게 지어낸다
            out["columns"].update({c: make_unknown_meaning() for c in silent})
        waiting = group_alike([c for c in facts if c not in out["columns"]], facts)
        for c in (c for item in waiting[MAX_ITEMS:] for c in item):
            out["columns"][c] = make_unknown_meaning(TOO_MANY)
        waiting = waiting[:MAX_ITEMS]
        together = ""  # 줄임말 열들이 함께 쓰이는 곳 — 낱낱으로는 모를 이름도 이것을 알면 풀린다
        early = (
            first
            and not notes.about
            and not hidden
            and bool(waiting)
            and not _do_names_reveal_domain([c for item in waiting for c in item], nameless)
        )
        if early:  # 무슨 자료인지부터 짐작한다 — 헷갈리는 열도 그 분야의 말로 읽을 수 있다
            text = _write_prompt(report, masker, notes, ABOUT_TASK + describe_calculated_facts(report))
            out["about"] = read_about(await ask(JUDGE_RULES, text, 450))
            if ask_first and (guesses := domain_guesses(out, facts, nameless)):
                return {**out, "guessed": guesses}
            _report_progress(show, out)
        early = early or only_guessed or unfinished
        if early:
            out["unread"] = True  # 열을 다 읽은 뒤 무슨 자료인지 다시 확인해야 끝난다. 끊겨도 잊지 않는다
        together = await _read_all_columns(
            waiting, hear, early, out, together, facts, masker, report, ask, nameless, show
        )
        if (early or not out["about"].get("what")) and not (hidden and len(facts) - len(silent) < ENOUGH):
            out["unread"] = True
            notes = hear()
            text = _write_prompt(
                {**report, "understood": out},
                masker,
                notes,
                ABOUT_TASK + describe_calculated_facts(report) + _describe_usage(together),
            )
            out["about"] = read_about(await ask(JUDGE_RULES, text, 450))
            out["guessed"] = [] if notes.about else domain_guesses(out, facts, nameless)
            _report_progress(show, out)
            vague = [
                c
                for c, k in out["columns"].items()
                if k["state"] == "unknown" and k["why"] in (NO_ANSWER, LEFT_OUT) and c not in hidden
            ]
            if out["about"].get("what") and vague:
                await _ask_again(ask, {**report, "understood": out}, masker, notes, vague, facts, nameless, out)
                _report_progress(show, out)
        out.pop("unread", None)
    except Exception as e:  # noqa: BLE001 — 안 것은 남기고, 남은 열은 다음에 이어서 묻는다
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    return out


async def _read_all_columns(
    waiting: Any,
    hear: Callable[[], PersonNotes],
    early: Any,
    out: Understanding,
    together: Any,
    facts: list[dict[str, Any]],
    masker: Masker,
    report: dict[str, Any],
    ask: AskModel,
    nameless: Any,
    show: Callable[[Understanding], Awaitable[None] | None] | None,
) -> Any:
    """묶음마다 열의 뜻을 묻고, 빠뜨린 열은 한 번 더 묻는다. 줄임말 열들이 함께 쓰이는 곳을 준다."""
    for again in (False, True):  # 빠뜨린 열은 한 번 더 묻는다
        missed: list[list[str]] = []
        batches, asked_before = _split_into_batches(waiting), False
        while batches:
            batch = batches.pop(0)
            short = len(batch) > TOGETHER
            notes = hear()
            task = SHORT_TASK if short else COLUMNS_TASK
            frame = DOMAIN_FIRST.format(out["about"]["what"]) if early and out["about"].get("what") else ""
            more = f"{frame}{_describe_usage(together)}\n\n{_list_columns(batch, facts, masker)}".strip()
            more_to_come = not short and (bool(batches) or asked_before)  # 같은 지시는 한 번만 읽힌다
            asked_before = more_to_come
            text = _write_prompt(report, masker, notes, task, more, again=more_to_come)
            try:
                answer = await ask(JUDGE_RULES, text, (40 if short else 150) * len(batch) + 350)
            except UnreadableAnswerError:  # 반으로 나눠 다시 묻는다
                batches[:0] = _split_in_half(batch)
                continue
            # 여러 열을 물었는데 한 열의 답만 왔다
            cut = not answer or "meaning" in answer
            cut = cut or not short and not any(isinstance(v, (dict, list)) for v in answer.values())
            if cut and len(batch) > 1 and not again:
                batches[:0] = _split_in_half(batch)
                continue
            answer = match_answers_by_column(_named_parts(answer), batch)
            together = together or clean_meaning(answer.get("set"), _ABOUT["what"])
            for n, item in enumerate(batch, 1):
                said = answer.get(str(n), answer.get(item[0]))  # 번호 대신 열 이름으로 답하기도 한다
                said = {"meaning": said} if isinstance(said, str) else said
                if not isinstance(said, dict) and not again and not (short and str(n) in answer):
                    missed.append(item)
                elif not isinstance(said, dict) and not (short and str(n) in answer):
                    out["columns"].update({c: make_unknown_meaning(LEFT_OUT) for c in item})
                else:
                    out["columns"].update(_read_item(said, item, facts, nameless, notes))
            _report_progress(show, out)
        waiting = missed
        if not waiting:
            break
    return together


def domain_guesses(out: Understanding, facts: dict[str, dict[str, Any]], nameless: set[str]) -> list[str]:
    """무슨 자료인지가 AI 의 짐작일 뿐이면 그 짐작들(사람에게 보기로 보인다). 열 이름이 뒷받침하면 빈 목록.

    이름의 모양만 보고 뜻이 분명한 열(lfp · MOSTYPE 같은 줄임말이 아닌 열)이 셋도 안 되거나 열의 40%가 안 되면
    짐작이다. 번호만 다른 열(센서1 … 센서60), 번호 열, 한 값뿐인 열은 세지 않는다 — 무슨 자료인지 말해 주지 않는다.
    """
    about = out.get("about") or {}
    if not about.get("what"):
        return []
    counted = [c for c, f in facts.items() if c not in nameless and f.get("role") not in ("id", "constant")]
    # 글자 하나로만 갈리는 열(costC · costS)은 무슨 자료인지 사람에게 들어야 그 글자를 풀 실마리가 생긴다
    if not counted or _do_names_reveal_domain(counted, nameless) and not find_one_letter_apart(counted):
        return []
    return [g for g in dict.fromkeys([about["what"], about.get("other") or ""]) if g][:2]


def _has_enough_columns(plain: int, counted: int) -> bool:
    return plain >= min(PLAIN_ENOUGH, counted) and plain >= PLAIN_SHARE * counted  # 열이 적은 표는 다 분명하면 된다


def _do_names_reveal_domain(names: list[str], nameless: set[str]) -> bool:
    """열 이름의 모양만으로 무슨 자료인지 드러나는지 — 줄임말(lfp · MOSTYPE)이 대부분이면 분야부터 짐작한다."""
    plain = [c for c in names if _is_clear(c, nameless, c) and not _is_capital_code(c)]
    return _has_enough_columns(len(plain), len(names))


def _is_capital_code(name: str) -> bool:
    return name.isupper() and len(re.sub(r"[\W\d_]", "", name)) >= 4


def _describe_usage(together: str) -> str:
    return f"\n줄임말 열들이 함께 쓰이는 곳(짐작): {together}" if together else ""


async def _ask_again(
    ask: AskModel,
    report: dict[str, Any],
    masker: Masker,
    notes: PersonNotes,
    names: list[str],
    facts: dict[str, dict[str, Any]],
    nameless: set[str],
    out: Understanding,
) -> None:
    """무슨 자료인지 알고 나서 뜻을 모르는 열을 한 번 더 묻는다. 그래도 모르면 '모름'으로 남는다."""
    batches = [[[c] for c in names[i : i + TOGETHER]] for i in range(0, len(names), TOGETHER)]
    while batches:
        batch = batches.pop(0)
        text = _write_prompt(report, masker, notes, COLUMNS_TASK, _list_columns(batch, facts, masker))
        try:
            answer = match_answers_by_column(_named_parts(await ask(JUDGE_RULES, text, 150 * len(batch) + 350)), batch)
        except UnreadableAnswerError:
            batches[:0] = _split_in_half(batch)
            continue
        for n, item in enumerate(batch, 1):
            if str(n) in answer:  # 답하지 않았으면 적혀 있던 까닭을 그대로 둔다
                out["columns"].update(_read_item(answer[str(n)], item, facts, nameless, notes))


async def revise_by_person_note(
    ask: AskModel, report: dict[str, Any], masker: Masker, notes: PersonNotes, known: Understanding
) -> Understanding:
    """사람이 새로 적은 글에 맞춰 고친다. 글에 나온 것만 바뀐다. 연결이 끊기면 오류를 그대로 올린다."""
    out = {**known, "columns": dict(known["columns"]), "notes": notes.version}
    if not notes.text:
        return out
    answer = await ask(JUDGE_RULES, _write_prompt(report, masker, notes, REVISE_TASK), 900)
    about = read_about(answer.get("about"))
    out["about"] = {**known["about"], **{k: v for k, v in about.items() if v}}
    facts = {c["name"]: c for c in report["columns"]}
    nameless = set(find_nameless(list(facts)))
    for name, said in (answer.get("columns") or {}).items() if isinstance(answer.get("columns"), dict) else ():
        meaning = _clean_one_line(said.get("meaning") if isinstance(said, dict) else said, 120)
        if name in facts and meaning and out["columns"].get(name, {}).get("basis") != "person":
            told = _is_told_by_person(name, meaning, notes, clear=_is_clear(name, nameless, meaning))
            before = out["columns"].get(name) or {}
            out["columns"][name] = {
                **before,
                "meaning": meaning,
                "unit": _clean_one_line(said.get("unit") if isinstance(said, dict) else None, 20)
                or before.get("unit", ""),
                "state": "sure" if told else "guess",
                "basis": "notes" if told else "guess",
                "ask": not told and not name_tells(name, meaning) and not before.get("unused"),
                "open": not told and not name_tells(name, meaning),
            }
    return out


async def revise_and_ask_unknown(
    ask: AskModel,
    report: dict[str, Any],
    masker: Masker,
    hear: Callable[[], PersonNotes],
    known: Understanding,
    clock: Clock | None = None,
    *,
    other: bool = False,
    must: bool = False,
) -> Understanding:
    """사람이 새로 적은 글에 맞춰 고치고, 뜻을 몰랐던 열은 그 글과 함께 다시 묻는다.

    other: 짐작과 다른 자료라고 알려 주었다. 이름이 말해 주지 않는 뜻은 틀린 자료를 두고 읽은 것이라 모두 다시 읽는다.

    처음에는 실마리가 없어 묻지 않았거나 답을 얻지 못한 열도, 무슨 자료인지 알면 풀리는 일이 많다.
    고치다 연결이 끊기면 오류를 그대로 올린다. 다시 묻다 끊기면 고친 것까지만 남는다.
    must: 다시 묻다 끊긴 것도 오류로 올린다 — 틀린 자료를 두고 읽은 뜻이 표시 없이 남지 않게.
    """
    notes, clock = hear(), clock or Clock()
    out = await revise_by_person_note(ask, report, masker, notes, known)
    again = {c for c, k in out["columns"].items() if k["state"] == "unknown" and k["why"] in (NO_ANSWER, LEFT_OUT)}
    if other:
        again |= {
            c
            for c, k in out["columns"].items()
            if k["basis"] not in ("person", "notes") and not k.get("unused") and not name_tells(c, k["meaning"])
        }
    # 한 번만 다시 묻는다 — 글을 고칠 때마다 물으면 실행마다 흔들린다
    if not notes.text or not again or known.get("asked_again"):
        return out
    rest = {**out, "columns": {c: k for c, k in out["columns"].items() if c not in again}}
    if not other and len(again) > len(out["columns"]) / 2:  # 대부분 몰랐다 — 무슨 자료인지도 그 글로 다시 정한다
        rest["about"] = {}
    filled = await find_column_meanings(ask, report, masker, hear, rest, clock=clock)
    if filled.get("error"):
        filled = await find_column_meanings(ask, report, masker, hear, filled, clock=clock)  # 읽은 데서 한 번 더 잇는다
    if filled.get("error"):
        if must:
            raise ConnectionError(filled["error"])
        return {**out, "asked_again": True}
    return {**filled, "notes": notes.version, "asked_again": True}


def is_complete(known: Understanding | None, names: list[str]) -> bool:
    """무슨 자료인지와 모든 열을 빠짐없이 보았는지. '모름'도 본 것이다."""
    return bool(known) and not known.get("error") and set(names) <= set(known.get("columns") or {})


def apply_corrections(known: Understanding, fixed: Any, about: Any = None, *, told: bool = False) -> Understanding:
    """조사하며 값을 보고 고친 것을 반영한다. 사람이 알려 준 것은 바꾸지 않는다(told: 무슨 자료인지 적어 주었다)."""
    columns = dict(known["columns"])
    better = {} if told else {k: v for k, v in read_about(about).items() if v and k in ("what", "row")}
    for name, meaning in fixed.items() if isinstance(fixed, dict) else ():
        text = _clean_one_line(meaning, 120)
        if name in columns and text and columns[name]["basis"] not in ("person", "notes"):
            before = columns[name]
            if _has_same_words(before["meaning"], text):
                continue  # 같은 뜻을 되풀이했을 뿐이다
            # AI 가 스스로 말을 바꾼 뜻이다 — 이름이 그 뜻을 말해 주지 않으면 사람에게 확인받는다
            tells = name_tells(name, text)
            columns[name] = {
                **before, "meaning": text, "state": "guess", "basis": "looked", "why": "",
                "ask": not tells and not before.get("unused"), "open": not tells, "tells": tells,
            }  # fmt: skip
    return {**known, "columns": columns, "about": {**known["about"], **better}}


def make_unknown_meaning(why: str = NO_ANSWER) -> dict[str, Any]:
    return {"meaning": "", "unit": "", "type": "", "codes": {}, "state": "unknown", "basis": "", "why": why}


def read_about(answer: Any) -> dict[str, str]:
    answer = answer if isinstance(answer, dict) else {}
    said = {k: _clean_one_line(answer.get(k), limit) for k, limit in _ABOUT.items()}
    # 'row' 에 줄 수(465)를 적기도 한다. 글자가 없는 답은 답이 아니다
    return {k: v if re.search(r"[^\W\d_]", v or "") else "" for k, v in said.items()}


def _split_in_half(batch: list[list[str]]) -> list[list[list[str]]]:
    """답을 읽지 못한 묶음을 반으로. 하나뿐이면 더 나눌 수 없어 처리하던 오류를 그대로 올린다."""
    if len(batch) == 1:
        raise UnreadableAnswerError(batch[0][0])
    half = len(batch) // 2
    return [batch[:half], batch[half:]]


def _split_into_batches(waiting: list[list[str]]) -> list[list[list[str]]]:
    full, rest = waiting[:FULL], waiting[FULL:]
    out = [full[i : i + TOGETHER] for i in range(0, len(full), TOGETHER)]
    if len(rest) <= TOGETHER:  # 몇 개 안 남았으면 이것도 자세히 묻는다
        return [*out, rest] if rest else out
    return out + [rest[i : i + SHORT_TOGETHER] for i in range(0, len(rest), SHORT_TOGETHER)]


# ---------------------------------------------------------------------------
def _write_prompt(
    report: dict[str, Any], masker: Masker, notes: PersonNotes, task: str, more: str = "", *, again: bool = False
) -> str:
    """again: 같은 지시에 목록만 바꿔 여러 번 묻는다."""
    between = SAME_SO_FAR if again else "\n\n"
    return add_table_text(describe_table(report, masker, notes.text), task + (f"{between}{more}" if more else ""))


def match_answers_by_column(answer: dict[str, Any], batch: list[list[str]]) -> dict[str, Any]:
    """답을 번호가 아니라 함께 적은 열 이름으로 맞춘다.

    묶음(배럴온도 1 … 6)을 한 번호로 물어도 AI 가 여섯 개로 풀어 답하면 뒤의 번호가 모두 밀린다. 번호만 믿으면
    '냉각롤 온도'에 '배럴 3번 온도'가 붙는다. 다른 열의 이름을 적은 답은 그 번호의 답으로 쓰지 않는다.
    """
    names = [
        (_normalize_name(name), str(n)) for n, item in enumerate(batch, 1) for name in {get_family_name(item), *item}
    ]
    owners = {name: {n for x, n in names if x == name} for name, _ in names}
    plain = {name: min(n) for name, n in owners.items() if len(n) == 1}  # 'a_b' 와 'ab' 는 번호로만 가린다
    out: dict[str, Any] = {k: v for k, v in answer.items() if not re.match(r"\d", str(k))}
    unnamed: dict[str, Any] = {}
    split = any(str(k).isdigit() and int(k) > len(batch) for k in answer)  # 묶음을 풀어 답해 번호가 넘쳤다

    def find_echoed_column(number: str) -> str | None:
        """그 번호의 답이 적은 이름이 어느 번호의 열인지."""
        said = answer.get(number)
        return plain.get(_normalize_name(str(said.get("col") or ""))) if isinstance(said, dict) else None

    def has_own_answer(number: str) -> bool:
        """그 번호에 제 답이 따로 있는지. 번호가 밀렸으면 어느 번호도 믿지 않고 적은 이름만 믿는다."""
        return isinstance(answer.get(number), dict) and find_echoed_column(number) is None and not split

    for key, said in answer.items():
        if owner := plain.get(_normalize_name(str(key))):  # '1월' 처럼 숫자로 시작하는 이름만 적었다
            out.setdefault(owner, said)
            continue
        number, _, name = str(key).strip().partition(" ")
        if not number.rstrip(").").isdigit():
            continue
        number = number.rstrip(").")
        name = name or (str(said.get("col") or "") if isinstance(said, dict) else "")
        # 이름을 조금 다르게 옮겨 적었을 뿐이면 번호를 믿는다. 다른 번호의 이름을 적었을 때만 옮긴다
        owner = plain.get(_normalize_name(name)) if name else None
        # 줄여 적은 이름(temp_out → temp)이 우연히 다른 열의 이름이 되기도 한다. 그 열의 번호에 제 답이 따로 있으면
        # 번호를 믿는다 — 밀린 답이라면 그 번호에는 또 다른 열의 이름이 적혀 있다
        if owner and owner != number and has_own_answer(owner):
            owner = number if number not in out else None
        if owner:
            out.setdefault(owner, said)
        else:
            unnamed[number] = said
    if split and len(batch) == 1:  # 하나만 물었는데 표의 열을 죽 적었을 수 있다. 다른 이름을 적은 답은 쓰지 않는다
        said = answer.get("1")
        split = bool(isinstance(said, dict) and said.get("col"))
    moved = split or any(
        (to := find_echoed_column(str(k))) not in (None, str(k)) and not has_own_answer(to) for k in answer
    )
    return out if moved else {**unnamed, **out}


def _normalize_name(name: str) -> str:
    return re.sub(r"[\W_]+", "", name).lower()


def _list_columns(batch: list[list[str]], facts: dict[str, dict[str, Any]], masker: Masker) -> str:
    lines = ["[열]"]
    for n, item in enumerate(batch, 1):
        c = facts[item[0]]
        title = get_family_name(item)
        bits = [c["kind"], f"값 {c['n_unique']}가지"]
        if c.get("pii"):
            bits.append(f"개인정보({c['pii']})")
        elif c.get("top"):
            bits.append("값: " + ", ".join(str(masker.value(c["name"], v, limit=20)) for v, _ in c["top"][:6]))
        elif c.get("when"):
            bits.append(c["when"])
        elif c.get("stats"):
            # 줄임말 'ht' 를 키(cm)라고 짐작하지 않게 — 재는 값이 아니라 그런지 아닌지를 적은 열이다
            ends = f"{c['stats']['min']:g}~{c['stats']['max']:g}"
            bits.append("0과 1뿐 — 크기가 아니라 예·아니오" if _is_only_zero_one(c) else ends)
        lines.append(f"{n}) {title} — {' | '.join(bits)}")
    return "\n".join(lines)


def _read_item(
    said: Any, item: list[str], facts: dict[str, dict[str, Any]], nameless: set[str], notes: PersonNotes
) -> dict[str, dict[str, Any]]:
    """한 묶음의 답을 열마다 나눠 적는다."""
    said = said if isinstance(said, dict) else {}
    meaning = _clean_one_line(said.get("meaning"), 120)
    empty = item[0] in nameless and _SAYS_NOTHING.match(meaning)
    if not meaning or meaning.lower() in ("null", "none", "모름", "알 수 없음") or empty:
        return {c: make_unknown_meaning() for c in item}
    kind = str(said.get("type") or "").strip().lower().split("(")[0]
    source = str(said.get("from") or "").strip().lower().split("(")[0]
    codes = said.get("codes") if isinstance(said.get("codes"), dict) else {}
    codes = {str(k)[:30]: text for k, v in list(codes.items())[:12] if (text := _clean_one_line(v, 40))}
    if len(item) > 1:  # 첫 열만 보고 '1번 센서'라고 적어도 묶음 전체의 뜻이 되게 — 번호는 열마다 따로 붙인다
        meaning = remove_group_number(meaning)
        own = re.findall(r"\d+", item[0])[-1:]  # '강수량 예측값 1'(rainfc.1) — 첫 열의 번호가 묶음 전체에 남지 않게
        if own and (bare := re.sub(rf"(?<=\D)\s*{own[0]}\Z", "", meaning).strip()):
            meaning = bare
    out = {}
    for c in item:
        fact = facts[c]
        meant = kind or _describe_type(meaning)  # 간단히만 읽은 열은 종류를 듣지 못했다 — 뜻에 적힌 말로 견준다
        fits = fits_values(meant, fact)
        clear = _is_clear(c, nameless, meaning) and not _repeats_name(c, meaning)
        told = source == "person" and _is_told_by_person(c, meaning, notes, clear=clear)
        unit = _clean_one_line(said.get("unit"), 20)
        if kind in ("amount", "rate") and unit and _is_only_zero_one(fact) and not told:
            out[c] = (
                make_unknown_meaning()
            )  # 0과 1뿐인 열을 '키 m' 라고 했다 — 틀린 뜻을 남기지 않고, 무슨 자료인지 안 뒤에 다시 묻는다
            continue
        # 4글자 이하 영어 한 낱말(prio · paro)은 줄임인지 낱말인지 이름만으로 가릴 수 없다 — 글이 짚어 줄 때만 확인됨
        tells = c not in nameless and name_tells(c, meaning)
        sure = told or (
            source == "name" and fits and clear and tells and len(item) == 1 and not _is_short_english_word(c)
        )
        seen = {str(v) for v, _ in fact.get("top") or []}
        number = "-".join(re.findall(r"\d+", c))
        full = _clean_one_line(said.get("full"), 80)
        unclear = not sure and (not tells or meant in _KINDS and not fits)  # 처음 보는 종류 이름은 어긋남이 아니다
        # 한 값만 적혔어도 빈칸과 섞여 있으면(방울: JA · 빈칸) 그 일이 있었는지를 적은 열이다
        flag = fact.get("role") == "constant" and bool(fact.get("n_missing"))
        unused = bool(fact.get("pii")) or fact.get("role") in ("id", "constant") and not flag
        out[c] = {
            "meaning": meaning if len(item) == 1 or not number else f"{meaning} — {number}번"[:120],
            # 'MOSTYPE' 처럼 대문자로 줄인 이름을 풀어 쓴 것은 AI 의 짐작이다(Temp → 기온 같은 흔한 줄임은 아니다)
            "spelled_out": bool(full) and _is_capital_code(c),
            "unit": _keep_fitting_unit(unit, fact),
            "type": kind,
            "codes": {} if fact.get("pii") else {k: v for k, v in codes.items() if _is_same_code(k, seen)},
            "state": "sure" if sure else "guess",
            "basis": "notes" if told else "name" if sure else "values" if source == "values" else "guess",
            "why": "짐작한 뜻과 실제 값의 모양이 다릅니다." if meant and not fits else "" if kind else ONLY_BRIEFLY,
            # 사람에게 확인받을 열. AI 는 애매하다고 말하지 않으므로(시험한 48개 가운데 0개) 이름과 값으로 가린다
            "ask": unclear and not unused,
            "open": unclear or not sure and not kind,  # 뜻이 뒷받침되지 않았다 — 장부에서 '문제없음'이라 하지 않는다
            "tells": tells, "unused": unused,
            **({"family": list(item), "base": meaning} if len(item) > 1 else {}),
        }  # fmt: skip
    # 묶음은 한 번만 묻는다 — 첫 열이 한 값뿐이거나 번호이면 물을 만한 다음 열이 대표가 된다
    for c in [c for c in item if out[c].get("ask")][1:]:
        out[c]["ask"] = False
    return out


def _has_same_words(a: str, b: str) -> bool:
    return re.sub(r"[\W_]+", "", a).lower() == re.sub(r"[\W_]+", "", b).lower()


def apply_person_answers(known: Understanding | None, answers: dict[str, Any]) -> Understanding | None:
    """사람의 답을 파악한 뜻에 옮긴다 — 뒤의 모든 판정이 사람의 말을 근거로 보게.

    AI 의 짐작은 ``was`` 에 남겨 둔다. 사람이 답을 거두면 확인되지 않은 짐작으로 되돌린다.
    번호만 다른 묶음(진동1 … 진동7)은 대표 열 하나의 답을 묶음 전체에 쓴다.
    """
    if not known or not known.get("columns"):
        return known
    columns = {c: k.get("was") or k for c, k in known["columns"].items()}
    for c, text in get_person_meanings(answers, columns).items():
        same = is_same_as_guess(columns[c], text)
        for name in [c, *(m for m in columns[c].get("family") or [] if m in columns and m != c)]:
            before = columns[name]
            if name != c and (f"meaning:{name}" in answers or before.get("basis") == "person"):
                continue
            new = text if name == c else remove_group_number(text)
            kept = (
                before if same else {**make_unknown_meaning(""), "meaning": new}
            )  # 다른 뜻이면 딸린 단위·종류도 버린다
            columns[name] = {**kept, "state": "sure", "basis": "person", "why": "", "ask": False, "open": False,
                             "was": before}  # fmt: skip
    return {**known, "columns": columns}


def _is_only_zero_one(fact: dict[str, Any]) -> bool:
    stats = fact.get("stats") or {}
    return fact["n_unique"] == 2 and (stats.get("min"), stats.get("max")) == (0, 1)


_SAYS_KIND = (  # 뜻의 끝말 → 그 뜻이면 값이 가져야 할 종류
    (re.compile(r"(?:이름|성명|주소|메모|설명|내용)$"), "text"),
    (re.compile(r"(?:여부|유무)$"), "yesno"),
    (re.compile(r"(?:비율|백분율|퍼센트|점유율|성장률|이용률|확률)$"), "rate"),
    (re.compile(r"(?:일자|날짜|일시)$"), "date"),
    (re.compile(r"(?:횟수|건수|개수|인원수)$"), "count"),
)


def _describe_type(meaning: str) -> str:
    text = re.sub(r"\s*\([^)]*\)\s*$", "", meaning).strip()
    return next((kind for said, kind in _SAYS_KIND if said.search(text)), "")


# 크기를 말하는 끝말과 종류를 말하는 끝말. 값의 모양이 이와 어긋나면 그 뜻은 틀렸을 가능성이 높다
_SAYS_SIZE = re.compile(
    r"(?:시간|기간|일수|금액|비용|가격|무게|중량|길이|높이|거리|면적|속도|온도|횟수|건수|개수|인원수|비율)$"
)
_SAYS_SORT = re.compile(r"(?:종류|유형|구분|분류|등급)(?:\s?(?:번호|코드))?$")
_SAYS_START = re.compile(r"시작|착공|착수|개시|개업|개통|개장|가입")
_SAYS_PERIOD = re.compile(r"(?:^|\s|그|한|해당)\s?(?:주|달|월|분기|기간)(?:[가의이를]|\s|$)|주간|월간|주차")
TOO_MANY_SORTS = 200


def find_week_meaning(fact: dict[str, Any]) -> str:
    """한 요일로만 적힌 날짜는 그 줄이 어느 주의 것인지를 가리킨다. 그런 열이면 그 뜻, 아니면 빈 글."""
    day = re.search(r"모두 (.요일)로만", str(fact.get("when") or ""))
    return f"그 줄이 어느 주의 것인지 적은 날짜(모두 {day[1]})" if day else ""


_UNIT_OF = {  # 이름에 적힌 단위 → 무엇을 재는 단위인가. 여러 뜻으로 읽히는 글자(m · min · c)는 넣지 않는다
    **dict.fromkeys(("mm2", "cm2", "m2", "km2", "ft2", "sqm", "sqft"), "넓이"),
    **dict.fromkeys(("mm3", "cm3", "m3", "ft3"), "부피"),
    **dict.fromkeys(("mm", "cm", "km"), "길이"),
    **dict.fromkeys(("mg", "kg"), "무게"),
    **dict.fromkeys(("pct", "percent"), "비율"),
}
_MEASURES = {  # 뜻의 끝말 → 무엇을 잰 것인가
    "길이": re.compile(r"(?:길이|둘레|높이|폭|너비|거리|두께|지름|깊이)$"),
    "넓이": re.compile(r"(?:면적|넓이)$"),
    "부피": re.compile(r"(?:부피|용적|체적)$"),
    "무게": re.compile(r"(?:무게|중량|질량|체중)$"),
    "온도": re.compile(r"(?:온도|기온|수온)$"),
}


def _explain_unit_mismatch(text: str, name: str) -> str:
    """이름에 적힌 단위와 다른 것을 재는 뜻이면 그 까닭(CM2 인데 '매듭 둘레'). 몇 당 얼마인 값은 견주지 않는다."""
    parts = re.split(r"[\W_]+|(?<=[a-z0-9])(?=[A-Z])", unicodedata.normalize("NFKC", name))
    units = [p for p in parts if p.lower() in _UNIT_OF]
    says = next((kind for kind, words in _MEASURES.items() if words.search(text)), "")
    if len(units) != 1 or not says or "당" in text or says == _UNIT_OF[units[0].lower()]:
        return ""
    return f"'{text}'(으)로 짐작했지만, 이름에 적힌 단위 {units[0]} 은(는) {_UNIT_OF[units[0].lower()]}의 단위입니다."


def explain_misfit(meaning: str, fact: dict[str, Any]) -> str:
    """뜻과 값의 모양이 어긋나면 그 까닭('차단시간'이라면서 값은 N · J 두 글자뿐이다). 어긋나지 않으면 빈 글."""
    text = re.sub(r"\s*\([^)]*\)\s*$", "", meaning or "").strip(" '\"")
    seen, uniq = [str(v) for v, _ in fact.get("top") or []], fact["n_unique"]
    if _SAYS_SIZE.search(text) and seen and uniq <= 2 and all(re.fullmatch("[A-Za-z]{1,3}", v) for v in seen):
        return f"'{text}'(으)로 짐작했지만, 적힌 값은 {' · '.join(seen)} 뿐이라 맞지 않습니다."
    # 공사가 시작된 날은 아무 요일이나 될 수 있다. 월요일로만 적힌 날짜는 그 줄이 어느 주의 것인지를 가리킨다.
    # 보험이나 계약은 달의 1일에 시작하기도 하므로 그것은 어긋난다고 하지 않는다
    _, _, spaced = str(fact.get("when") or "").partition(" | ")
    if "요일" in spaced and _SAYS_START.search(text) and not _SAYS_PERIOD.search(text):
        return f"'{text}'(으)로 짐작했지만, 날짜가 {spaced.removesuffix('음')}어 그 주를 가리키는 날짜일 수 있습니다."
    if _SAYS_SORT.search(text) and fact["kind"] == "number" and uniq > TOO_MANY_SORTS:
        return f"'{text}'(으)로 짐작했지만, 서로 다른 숫자가 {uniq:,}가지나 되어 맞지 않아 보입니다."
    return _explain_unit_mismatch(text, str(fact.get("name") or ""))


def fits_values(kind: str, fact: dict[str, Any]) -> bool:
    """AI 가 말한 종류가 실제 값과 맞는지 계산으로 확인한다. 모르는 종류면 맞는지 알 수 없다."""
    stats, number, uniq = fact.get("stats") or {}, fact["kind"] == "number", fact["n_unique"]
    if kind == "amount":
        return number
    if kind == "count":
        return number and (not stats or stats["min"] >= 0)
    if kind == "rate":
        return number and (not stats or abs(stats["median"]) <= 1000)  # 백분율이라면서 가운데 값이 수천일 수는 없다
    if kind == "yesno":
        return uniq <= 3
    if kind == "category":
        return fact["kind"] == "category" or uniq <= 50
    if kind == "date":
        return fact["kind"] == "date" or uniq <= 12 or number  # 해·달·시처럼 숫자로만 적은 때도 있다
    if kind == "id":
        return uniq > 2 and fact["kind"] != "date"
    return kind in ("name", "text") and fact["kind"] in ("category", "text")


def _is_clear(name: str, nameless: set[str], meaning: str) -> bool:
    """이름만 보고도 뜻을 알 수 있는 열인지 — AI 가 '이름이 말해 준다'고 한 말이 아니라 이름의 모양으로 가린다.

    줄임말이 끼어 있거나(F.Undergrad · trestbps_cp), 무엇의 값인지 말하지 않는 낱말 하나(status · 결과)이면
    짐작일 뿐이다.
    한글 이름은 뜻에 그 이름이 그대로 들어 있어야 한다(연체일수 → '연체 일수'). 줄임말을 풀어 쓴 뜻(수신평잔 → '평균
    수신 잔액')은 AI 가 풀어 본 짐작이다.
    """
    short = [p.lower() for p in _PART.findall(name)]
    cut = any((len(p) <= 2 or len(p) == 3 and not re.search("[aeiouy]", p)) and p not in _EVERYDAY for p in short)
    cut = cut or any(_CLUSTER.search(p) for p in short)
    vague = re.sub(r"[\W\d_]+", "", name).lower() in _VAGUE
    hangul = "".join(_HANGUL.findall(name))
    spelled = not hangul or hangul in re.sub(r"\s+", "", meaning)
    return name not in nameless and not is_meaningless_name(name) and not cut and not vague and spelled


# 어느 표에서나 그 뜻 그대로 쓰는 짧은 열 이름 — 줄임말과 헷갈리지 않는다
_PLAIN_SHORT = frozenset("id age sex name year month day date time".split())


def _is_short_english_word(name: str) -> bool:
    """영어 한 낱말이고 4글자 이하인 이름(prio · educ). 어디서나 같은 뜻인 age · name 은 아니다."""
    text = name.strip()
    return bool(_SHORT_WORD.fullmatch(text)) and text.lower() not in _PLAIN_SHORT


def _repeats_name(name: str, meaning: str) -> bool:
    """뜻이라면서 영어 이름을 그대로 옮겨 적었는지."""
    plain = re.sub(r"[\W_]+", "", meaning).lower()
    return not re.search("[가-힣]", meaning) and plain == re.sub(r"[\W_]+", "", name).lower()


_COUNTED_IN = re.compile(r"[_(\s]((?:백|천|만|십만|백만|천만|억)(?:명|원|개|건|장|대|톤|t|kg|달러)?)\)?$")


def _keep_fitting_unit(unit: str, fact: dict[str, Any]) -> str:
    """값과 어긋나는 단위는 적지 않는다."""
    if (big := _COUNTED_IN.search(str(fact.get("name") or ""))) and big[1] not in unit:
        return big[1]  # '모으는사람_백명' 의 12 는 12명이 아니라 1,200명이다. 이름에 적힌 대로 둔다
    stats = fact.get("stats") or {}
    if not unit or not stats:
        return unit
    if unit in ("%", "퍼센트") and stats["median"] > 100:
        return ""
    return "" if _IN_YEARS.match(unit) and (stats["max"] > 150 or stats["min"] < 0) else unit


def _is_told_by_person(column: str, meaning: str, notes: PersonNotes, *, clear: bool) -> bool:
    """그 뜻이 정말 사람이 적은 글에서 나왔는지.

    글이 열 이름을 짚으며 그 뜻을 말했거나, 뜻의 낱말이 모두 글에 있어야 한다.

    clear: 이름에 뜻이 있는 열인지. x7 처럼 뜻 없는 이름은 글이 그 이름을 짚어 주었을 때만 믿는다.
    """
    text, name = notes.text.lower(), column.strip().lower()
    words = [w.lower() for w in _WORD.findall(meaning)]
    named = len(name) >= 2 and re.search(rf"(?<![a-z0-9_]){re.escape(name)}(?![a-z0-9_])", text)
    if named and any(w in text for w in words if w != name):  # 이름이 스치기만 한 것은 뜻을 알려 준 것이 아니다
        return True
    # 글이 열 이름을 짚지 않았으면, 뜻의 낱말 둘 이상이 한 문장 안에 함께 있어야 한다.
    # 낱말 하나('직원')나 글 여기저기 흩어진 흔한 말(매출 … 금액)은 그 열을 말한 것이 아닐 수 있다
    return clear and len(set(words)) >= 2 and any(all(w in part for w in words) for part in _SENTENCE.split(text))


def _is_same_code(code: str, seen: set[str]) -> bool:
    return not seen or code in seen or f"{code}.0" in seen or code.removesuffix(".0") in seen


def _clean_one_line(value: Any, limit: int) -> str:
    """한 줄 글. 글이 아니면 빈 글. 개인정보는 가린다."""
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        return ""
    text = mask_text(re.sub(r"\s+", " ", str(value)).strip())[:limit].strip()
    return "" if text.lower() in ("null", "none", "없음") else text


def _report_progress(show: Callable[[Understanding], Any] | None, known: Understanding) -> None:
    if show:
        show(known)
