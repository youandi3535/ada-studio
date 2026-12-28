"""도메인 파악 — 무슨 자료인지와 **모든 열**의 뜻을 AI 가 하나씩 알아낸다.

열의 뜻을 먼저 모으고, 그것을 근거로 무슨 자료인지 정한다. 자료부터 짐작하면 그 짐작에 맞춰 열의 뜻을 지어낸다.
열을 빠뜨리지 않도록 몇 개씩 나눠 묻고, 답이 잘리면 반으로 나눠 다시 묻고, 답이 없는 열은 한 번 더 묻는다.
AI 가 스스로 매긴 확신은 믿지 않는다. 사람이 적어 준 글에 있거나, 이름이 줄임말 없이 뜻을 말해 주고(코드가 이름의
모양으로 가린다) 값의 종류도 맞을 때만 '확인됨'으로 적고, 나머지는 '추정'이나 '모름'으로 남긴다.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from typing import Any

from ada.security.pii_masking import Masker, mask_text
from agents.data_diagnosis.investigation_prompt import calculated, describe_table
from agents.data_diagnosis.own_decisions import JUDGE_RULES, AskModel
from agents.data_diagnosis.read_once import with_table
from agents.data_diagnosis.time_plan import MEANINGS_BRIEFLY, MEANINGS_STOP, OUT_OF_TIME, Clock
from pipelines.tabular_ml.diagnosis.column_names import (
    clean_meaning,
    family_name,
    find_nameless,
    find_silent,
    group_alike,
    says_nothing,
)
from pipelines.tabular_ml.diagnosis.meaning_questions import agrees, meanings_in, without_number
from pipelines.tabular_ml.diagnosis.plain_names import name_tells
from tools.person_notes import PersonNotes

Understanding = dict[str, Any]  # {"about": {...}, "columns": {열: {...}}, "notes": 글의 번호}
TOGETHER = 10  # 한 번에 묻는 열의 수
FULL = 60  # 자세히 묻는 묶음의 수. 나머지는 뜻만 짧게 묻는다 — 열이 수백 개여도 몇 분 안에 끝나게
SHORT_TOGETHER = 30
MAX_ITEMS = 400  # 하나씩 묻는 묶음의 수. 넘는 열은 '모름'으로 두고 그렇게 적는다
ONLY_BRIEFLY = "열이 많아 간단히만 살펴봤습니다."
TOO_MANY = "열이 너무 많아 뜻을 하나씩 알아보지 못했습니다."
MAX_AGAIN = 20  # 무슨 자료인지 안 뒤에 다시 묻는, 뜻을 모르는 열의 수
NO_ANSWER = "이름과 값만으로는 뜻을 알 수 없습니다."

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
- full: 이름이 줄임말일 때만, 그 분야에서 쓰는 원래 말 전체. 모르면 적지 않습니다.
- meaning: 뜻을 우리말로 짧게(full 이 있으면 그것을 옮긴 말). 이름만 옮기지 말고 이 자료에서 무엇의 값인지까지
  적습니다(시간 → 전화한 시간). 알 수 없으면 null 로 두고 지어내지 않습니다.
- unit: 이름·설명에 적혀 있거나 뜻에서 분명한 단위(나이 → 살). 짐작이면 null
- type: amount(크기를 잰 수) | count(센 수) | rate(비율·점수) | yesno(둘 중 하나) | category(나누는 이름·등급)
  | id(하나를 가리키는 번호) | date(날짜·시각) | name(이름) | text(글)
- codes: 값이 1·2·S 같은 기호이고 그 뜻이 분명할 때만 {"값": "뜻"}. 아니면 적지 않습니다.
- from: person(사람이 알려 준 글에 있다) | name(열 이름이 그대로 말해 준다) | values(값을 보고 짐작) | guess(그 밖)
열쇠는 열의 번호입니다.
답: {"set": "…", "1": {"full": "…", "meaning": "…", "unit": null, "type": "…", "from": "…"}, "2": {…}}"""
SHORT_TASK = """[할 일] 아래 열마다 무엇을 적은 열인지 우리말로 아주 짧게 적습니다. 하나도 빠뜨리지 않습니다.
알 수 없으면 null 로 두고 지어내지 않습니다.
답: {"1": "뜻", "2": null, …}"""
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


async def understand(
    ask: AskModel,
    report: dict[str, Any],
    masker: Masker,
    hear: Callable[[], PersonNotes],
    known: Understanding | None = None,
    show: Callable[[Understanding], Awaitable[None] | None] | None = None,
    clock: Clock | None = None,
) -> Understanding:
    """모든 열의 뜻. ``known`` 에 이미 있는 열은 다시 묻지 않는다. 연결이 끊기면 그때까지 안 것과 오류를 함께 남긴다.

    hear: 사람이 지금까지 적어 준 글을 읽는다(물을 때마다 새로 읽는다). show: 한 묶음을 알 때마다 불린다.
    """
    notes, clock = hear(), clock or Clock()
    out: Understanding = {
        "about": dict((known or {}).get("about") or {}),
        "columns": dict((known or {}).get("columns") or {}),
        "notes": (known or {}).get("notes", notes.version),
    }
    facts = {c["name"]: c for c in report["columns"]}
    out["columns"] = {c: v for c, v in out["columns"].items() if c in facts}
    nameless = set(find_nameless(list(facts)))
    first = not out["about"] and not out["columns"]
    if first:
        out["notes"] = notes.version
    try:
        silent = [] if notes.text else [c for c in find_silent(report["columns"]) if c not in out["columns"]]
        hidden = set(silent) if len(silent) > len(facts) / 2 else set()
        if hidden:  # 실마리가 없는 열이 대부분이면 묻지 않는다 — 물으면 그럴듯하게 지어낸다
            out["columns"].update({c: unknown() for c in silent})
        waiting = group_alike([c for c in facts if c not in out["columns"]], facts)
        for c in (c for item in waiting[MAX_ITEMS:] for c in item):
            out["columns"][c] = unknown(TOO_MANY)
        waiting = waiting[:MAX_ITEMS]
        together = ""  # 줄임말 열들이 함께 쓰이는 곳 — 낱낱으로는 모를 이름도 이것을 알면 풀린다
        early = (
            first
            and not notes.text
            and not hidden
            and bool(waiting)
            and not _names_tell([c for item in waiting for c in item], nameless)
        )
        if early:  # 무슨 자료인지부터 짐작한다 — 헷갈리는 열도 그 분야의 말로 읽을 수 있다
            text = _prompt(report, masker, notes, ABOUT_TASK + calculated(report))
            out["about"] = read_about(await ask(JUDGE_RULES, text, 450))
            _tell(show, out)
        for again in (False, True):  # 빠뜨린 열은 한 번 더 묻는다
            missed: list[list[str]] = []
            batches = _batches(waiting)
            while batches:
                if clock.past(MEANINGS_STOP):
                    if hasattr(clock, "note"):  # 시험에 쓰는 가짜 시계에는 없다
                        clock.note("time_cut", "S6")
                    out["columns"].update({c: unknown(OUT_OF_TIME) for b in batches for item in b for c in item})
                    break
                if clock.past(MEANINGS_BRIEFLY):
                    batches = _briefly(batches)
                batch = batches.pop(0)
                short = len(batch) > TOGETHER
                notes = hear()
                task = SHORT_TASK if short else COLUMNS_TASK
                frame = DOMAIN_FIRST.format(out["about"]["what"]) if early and out["about"].get("what") else ""
                more = f"{frame}{_used_in(together)}\n\n{_list_columns(batch, facts, masker)}".strip()
                text = _prompt(report, masker, notes, task, more)
                answer = await ask(JUDGE_RULES, text, (40 if short else 150) * len(batch) + 350)
                cut = not answer or "meaning" in answer  # 답이 길어 잘렸다 — 남은 안쪽 조각만 읽혔다
                if cut and len(batch) > 1 and not again:
                    half = len(batch) // 2
                    batches[:0] = [batch[:half], batch[half:]]
                    continue
                together = together or clean_meaning(answer.get("set"), _ABOUT["what"])
                for n, item in enumerate(batch, 1):
                    said = answer.get(str(n), answer.get(item[0]))  # 번호 대신 열 이름으로 답하기도 한다
                    said = {"meaning": said} if isinstance(said, str) else said
                    if not isinstance(said, dict) and not again and not (short and str(n) in answer):
                        missed.append(item)
                        continue
                    out["columns"].update(_read_item(said, item, facts, nameless, notes))
                _tell(show, out)
            waiting = missed
            if not waiting:
                break
        if (early or not out["about"].get("what")) and not (hidden and len(facts) - len(silent) < ENOUGH):
            notes = hear()
            text = _prompt(
                {**report, "understood": out}, masker, notes, ABOUT_TASK + calculated(report) + _used_in(together)
            )
            out["about"] = read_about(await ask(JUDGE_RULES, text, 450))
            out["guessed"] = [] if notes.text else domain_guesses(out, facts, nameless)
            _tell(show, out)
            vague = [
                c
                for c, k in out["columns"].items()
                if k["state"] == "unknown" and k["why"] == NO_ANSWER and c not in hidden
            ]
            if out["about"]["what"] and 0 < len(vague) <= MAX_AGAIN and not clock.past(MEANINGS_BRIEFLY):
                await _ask_again(ask, {**report, "understood": out}, masker, notes, vague, facts, nameless, out)
                _tell(show, out)
    except Exception as e:  # noqa: BLE001 — 안 것은 남기고, 남은 열은 다음에 이어서 묻는다
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    return out


def domain_guesses(out: Understanding, facts: dict[str, dict[str, Any]], nameless: set[str]) -> list[str]:
    """무슨 자료인지가 AI 의 짐작일 뿐이면 그 짐작들(사람에게 보기로 보인다). 열 이름이 뒷받침하면 빈 목록.

    이름의 모양만 보고 뜻이 분명한 열(lfp · MOSTYPE 같은 줄임말이 아닌 열)이 셋도 안 되거나 열의 40%가 안 되면
    짐작이다. 번호만 다른 열(센서1 … 센서60), 번호 열, 한 값뿐인 열은 세지 않는다 — 무슨 자료인지 말해 주지 않는다.
    """
    about = out.get("about") or {}
    if not about.get("what"):
        return []
    counted = [c for c, f in facts.items() if c not in nameless and f.get("role") not in ("id", "constant")]
    if not counted or _names_tell(counted, nameless):
        return []
    return [g for g in dict.fromkeys([about["what"], about.get("other") or ""]) if g][:2]


def _enough(plain: int, counted: int) -> bool:
    return plain >= min(PLAIN_ENOUGH, counted) and plain >= PLAIN_SHARE * counted  # 열이 적은 표는 다 분명하면 된다


def _names_tell(names: list[str], nameless: set[str]) -> bool:
    """열 이름의 모양만으로 무슨 자료인지 드러나는지 — 줄임말(lfp · MOSTYPE)이 대부분이면 분야부터 짐작한다."""
    plain = [c for c in names if _is_clear(c, nameless, c) and not _caps_code(c)]
    return _enough(len(plain), len(names))


def _caps_code(name: str) -> bool:
    return name.isupper() and len(re.sub(r"[\W\d_]", "", name)) >= 4


def _used_in(together: str) -> str:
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
    for i in range(0, len(names), TOGETHER):
        batch = [[c] for c in names[i : i + TOGETHER]]
        text = _prompt(report, masker, notes, COLUMNS_TASK, _list_columns(batch, facts, masker))
        answer = await ask(JUDGE_RULES, text, 150 * len(batch) + 350)
        for n, item in enumerate(batch, 1):
            out["columns"].update(_read_item(answer.get(str(n)), item, facts, nameless, notes))


async def revise(
    ask: AskModel, report: dict[str, Any], masker: Masker, notes: PersonNotes, known: Understanding
) -> Understanding:
    """사람이 새로 적은 글에 맞춰 고친다. 글에 나온 것만 바뀐다. 연결이 끊기면 오류를 그대로 올린다."""
    out = {**known, "columns": dict(known["columns"]), "notes": notes.version}
    if not notes.text:
        return out
    answer = await ask(JUDGE_RULES, _prompt(report, masker, notes, REVISE_TASK), 900)
    about = read_about(answer.get("about"))
    out["about"] = {**known["about"], **{k: v for k, v in about.items() if v}}
    facts = {c["name"]: c for c in report["columns"]}
    nameless = set(find_nameless(list(facts)))
    for name, said in (answer.get("columns") or {}).items() if isinstance(answer.get("columns"), dict) else ():
        meaning = _line(said.get("meaning") if isinstance(said, dict) else said, 120)
        if name in facts and meaning and out["columns"].get(name, {}).get("basis") != "person":
            told = _told(name, meaning, notes, clear=_is_clear(name, nameless, meaning))
            before = out["columns"].get(name) or {}
            out["columns"][name] = {
                **before,
                "meaning": meaning,
                "unit": _line(said.get("unit") if isinstance(said, dict) else None, 20) or before.get("unit", ""),
                "state": "sure" if told else "guess",
                "basis": "notes" if told else "guess",
                "ask": not told and not name_tells(name, meaning) and not before.get("unused"),
                "open": not told and not name_tells(name, meaning),
            }
    return out


async def relearn(
    ask: AskModel,
    report: dict[str, Any],
    masker: Masker,
    hear: Callable[[], PersonNotes],
    known: Understanding,
    clock: Clock | None = None,
) -> Understanding:
    """사람이 새로 적은 글에 맞춰 고치고, 뜻을 몰랐던 열은 그 글과 함께 다시 묻는다.

    처음에는 실마리가 없어 묻지 않았거나 답을 얻지 못한 열도, 무슨 자료인지 알면 풀리는 일이 많다.
    고치다 연결이 끊기면 오류를 그대로 올린다. 다시 묻다 끊기면 고친 것까지만 남는다.
    """
    notes, clock = hear(), clock or Clock()
    out = await revise(ask, report, masker, notes, known)
    again = {c for c, k in out["columns"].items() if k["state"] == "unknown" and k["why"] == NO_ANSWER}
    # 한 번만 다시 묻는다 — 글을 고칠 때마다 물으면 실행마다 흔들리고 시간을 넘긴다
    if not notes.text or not again or known.get("asked_again") or clock.past(MEANINGS_BRIEFLY):
        return out
    rest = {**out, "columns": {c: k for c, k in out["columns"].items() if c not in again}}
    if len(again) > len(out["columns"]) / 2:  # 대부분 몰랐다 — 무슨 자료인지도 그 글로 다시 정한다
        rest["about"] = {}
    filled = await understand(ask, report, masker, hear, rest, clock=clock)
    if filled.get("error"):
        return {**out, "asked_again": True}
    return {**filled, "notes": notes.version, "asked_again": True}


def is_complete(known: Understanding | None, names: list[str]) -> bool:
    """무슨 자료인지와 모든 열을 빠짐없이 보았는지. '모름'도 본 것이다."""
    return bool(known) and not known.get("error") and set(names) <= set(known.get("columns") or {})


def without_the_rest(
    known: Understanding | None, before: Understanding | None, names: list[str], told: str, version: int
) -> Understanding:
    """시간이 다 되어 끝내지 못한 파악을 마무리한다 — 새로 안 것, 앞에서 알던 것, 그래도 모르는 열은 모름.

    told: 사람이 적어 준 '무슨 자료인지' — 있으면 AI 의 짐작 대신 그 말을 쓴다.
    앞에서 알던 뜻은 다른 자료로 짐작하고 읽은 것일 수 있어, 확인된 것으로 치지 않고 사람에게 묻는다.
    """
    now, old = (known or {}).get("columns") or {}, (before or {}).get("columns") or {}
    columns = {}
    for c in names:
        kept = now.get(c) or old.get(c) or unknown(OUT_OF_TIME)
        if c not in now and kept.get("basis") not in ("person", "notes") and kept["state"] != "unknown":
            kept = {**kept, "state": "guess", "ask": not kept.get("unused"), "open": True}
        columns[c] = kept
    about = {
        **((before or {}).get("about") or {}),
        **{k: v for k, v in ((known or {}).get("about") or {}).items() if v},
    }
    if told:
        about = {**about, "what": told}
    return {"about": about, "columns": columns, "notes": version, "guessed": []}


def correct(known: Understanding, fixed: Any, about: Any = None, *, told: bool = False) -> Understanding:
    """조사하며 값을 보고 고친 것을 반영한다. 사람이 알려 준 것은 바꾸지 않는다(told: 무슨 자료인지 적어 주었다)."""
    columns = dict(known["columns"])
    better = {} if told else {k: v for k, v in read_about(about).items() if v and k in ("what", "row")}
    for name, meaning in fixed.items() if isinstance(fixed, dict) else ():
        text = _line(meaning, 120)
        if name in columns and text and columns[name]["basis"] not in ("person", "notes"):
            before = columns[name]
            if _same_words(before["meaning"], text):
                continue  # 같은 뜻을 되풀이했을 뿐이다
            # AI 가 스스로 말을 바꾼 뜻이다 — 이름이 그 뜻을 말해 주지 않으면 사람에게 확인받는다
            tells = name_tells(name, text)
            columns[name] = {
                **before, "meaning": text, "state": "guess", "basis": "looked", "why": "",
                "ask": not tells and not before.get("unused"), "open": not tells, "tells": tells,
            }  # fmt: skip
    return {**known, "columns": columns, "about": {**known["about"], **better}}


def unknown(why: str = NO_ANSWER) -> dict[str, Any]:
    return {"meaning": "", "unit": "", "type": "", "codes": {}, "state": "unknown", "basis": "", "why": why}


def read_about(answer: Any) -> dict[str, str]:
    answer = answer if isinstance(answer, dict) else {}
    return {k: _line(answer.get(k), limit) for k, limit in _ABOUT.items()}


def _briefly(batches: list[list[list[str]]]) -> list[list[list[str]]]:
    """남은 묶음을 크게 합친다. 크게 묶으면 뜻만 짧게 묻는다."""
    rest = [item for b in batches for item in b]
    return [rest[i : i + SHORT_TOGETHER] for i in range(0, len(rest), SHORT_TOGETHER)]


def _batches(waiting: list[list[str]]) -> list[list[list[str]]]:
    full, rest = waiting[:FULL], waiting[FULL:]
    out = [full[i : i + TOGETHER] for i in range(0, len(full), TOGETHER)]
    if len(rest) <= TOGETHER:  # 몇 개 안 남았으면 이것도 자세히 묻는다
        return [*out, rest] if rest else out
    return out + [rest[i : i + SHORT_TOGETHER] for i in range(0, len(rest), SHORT_TOGETHER)]


# ---------------------------------------------------------------------------
def _prompt(report: dict[str, Any], masker: Masker, notes: PersonNotes, task: str, more: str = "") -> str:
    return with_table(describe_table(report, masker, notes.text), task + (f"\n\n{more}" if more else ""))


def _list_columns(batch: list[list[str]], facts: dict[str, dict[str, Any]], masker: Masker) -> str:
    lines = ["[열]"]
    for n, item in enumerate(batch, 1):
        c = facts[item[0]]
        title = family_name(item)
        bits = [c["kind"], f"값 {c['n_unique']}가지"]
        if c.get("pii"):
            bits.append(f"개인정보({c['pii']})")
        elif c.get("top"):
            bits.append("값: " + ", ".join(str(masker.value(c["name"], v, limit=20)) for v, _ in c["top"][:6]))
        elif c.get("stats"):
            # 줄임말 'ht' 를 키(cm)라고 짐작하지 않게 — 재는 값이 아니라 그런지 아닌지를 적은 열이다
            ends = f"{c['stats']['min']:g}~{c['stats']['max']:g}"
            bits.append("0과 1뿐 — 크기가 아니라 예·아니오" if _only_zero_one(c) else ends)
        lines.append(f"{n}) {title} — {' | '.join(bits)}")
    return "\n".join(lines)


def _read_item(
    said: Any, item: list[str], facts: dict[str, dict[str, Any]], nameless: set[str], notes: PersonNotes
) -> dict[str, dict[str, Any]]:
    """한 묶음의 답을 열마다 나눠 적는다."""
    said = said if isinstance(said, dict) else {}
    meaning = _line(said.get("meaning"), 120)
    empty = item[0] in nameless and _SAYS_NOTHING.match(meaning)
    if not meaning or meaning.lower() in ("null", "none", "모름", "알 수 없음") or empty:
        return {c: unknown() for c in item}
    kind = str(said.get("type") or "").strip().lower().split("(")[0]
    source = str(said.get("from") or "").strip().lower().split("(")[0]
    codes = said.get("codes") if isinstance(said.get("codes"), dict) else {}
    codes = {str(k)[:30]: text for k, v in list(codes.items())[:12] if (text := _line(v, 40))}
    if len(item) > 1:  # 첫 열만 보고 '1번 센서'라고 적어도 묶음 전체의 뜻이 되게 — 번호는 열마다 따로 붙인다
        meaning = without_number(meaning)
        own = re.findall(r"\d+", item[0])[-1:]  # '강수량 예측값 1'(rainfc.1) — 첫 열의 번호가 묶음 전체에 남지 않게
        if own and (bare := re.sub(rf"(?<=\D)\s*{own[0]}\Z", "", meaning).strip()):
            meaning = bare
    out = {}
    for c in item:
        fact = facts[c]
        fits = fits_values(kind, fact)
        clear = _is_clear(c, nameless, meaning) and not _repeats_name(c, meaning)
        told = source == "person" and _told(c, meaning, notes, clear=clear)
        unit = _line(said.get("unit"), 20)
        if kind in ("amount", "rate") and unit and _only_zero_one(fact) and not told:
            out[c] = (
                unknown()
            )  # 0과 1뿐인 열을 '키 m' 라고 했다 — 틀린 뜻을 남기지 않고, 무슨 자료인지 안 뒤에 다시 묻는다
            continue
        # 4글자 이하 영어 한 낱말(prio · paro)은 줄임인지 낱말인지 이름만으로 가릴 수 없다 — 글이 짚어 줄 때만 확인됨
        tells = c not in nameless and name_tells(c, meaning)
        sure = told or (source == "name" and fits and clear and tells and len(item) == 1 and not _short_word(c))
        seen = {str(v) for v, _ in fact.get("top") or []}
        number = "-".join(re.findall(r"\d+", c))
        full = _line(said.get("full"), 80)
        unclear = not sure and (not tells or kind in _KINDS and not fits)  # 처음 보는 종류 이름은 어긋남이 아니다
        unused = bool(fact.get("pii")) or fact.get("role") in ("id", "constant")
        out[c] = {
            "meaning": meaning if len(item) == 1 or not number else f"{meaning} — {number}번"[:120],
            # 'MOSTYPE' 처럼 대문자로 줄인 이름을 풀어 쓴 것은 AI 의 짐작이다(Temp → 기온 같은 흔한 줄임은 아니다)
            "spelled_out": bool(full) and _caps_code(c),
            "unit": _fitting_unit(unit, fact),
            "type": kind,
            "codes": {} if fact.get("pii") else {k: v for k, v in codes.items() if _same_code(k, seen)},
            "state": "sure" if sure else "guess",
            "basis": "notes" if told else "name" if sure else "values" if source == "values" else "guess",
            "why": ONLY_BRIEFLY if not kind else "" if fits else "짐작한 뜻과 실제 값의 모양이 조금 다릅니다.",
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


def _same_words(a: str, b: str) -> bool:
    return re.sub(r"[\W_]+", "", a).lower() == re.sub(r"[\W_]+", "", b).lower()


def with_told(known: Understanding | None, answers: dict[str, Any]) -> Understanding | None:
    """사람의 답을 파악한 뜻에 옮긴다 — 뒤의 모든 판정이 사람의 말을 근거로 보게.

    AI 의 짐작은 ``was`` 에 남겨 둔다. 사람이 답을 거두면 확인되지 않은 짐작으로 되돌린다.
    번호만 다른 묶음(진동1 … 진동7)은 대표 열 하나의 답을 묶음 전체에 쓴다.
    """
    if not known or not known.get("columns"):
        return known
    columns = {c: k.get("was") or k for c, k in known["columns"].items()}
    for c, text in meanings_in(answers, columns).items():
        same = agrees(columns[c], text)
        for name in [c, *(m for m in columns[c].get("family") or [] if m in columns and m != c)]:
            before = columns[name]
            if name != c and (f"meaning:{name}" in answers or before.get("basis") == "person"):
                continue
            new = text if name == c else without_number(text)
            kept = before if same else {**unknown(""), "meaning": new}  # 다른 뜻이면 딸린 단위·종류도 버린다
            columns[name] = {**kept, "state": "sure", "basis": "person", "why": "", "ask": False, "open": False,
                             "was": before}  # fmt: skip
    return {**known, "columns": columns}


def _only_zero_one(fact: dict[str, Any]) -> bool:
    stats = fact.get("stats") or {}
    return fact["n_unique"] == 2 and (stats.get("min"), stats.get("max")) == (0, 1)


def fits_values(kind: str, fact: dict[str, Any]) -> bool:
    """AI 가 말한 종류가 실제 값과 맞는지 계산으로 확인한다. 모르는 종류면 맞는지 알 수 없다."""
    stats, number, uniq = fact.get("stats") or {}, fact["kind"] == "number", fact["n_unique"]
    if kind == "amount":
        return number
    if kind == "count":
        return number and (not stats or stats["min"] >= 0)
    if kind == "rate":
        return number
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
    return name not in nameless and not says_nothing(name) and not cut and not vague and spelled


# 어느 표에서나 그 뜻 그대로 쓰는 짧은 열 이름 — 줄임말과 헷갈리지 않는다
_PLAIN_SHORT = frozenset("id age sex name year month day date time".split())


def _short_word(name: str) -> bool:
    """영어 한 낱말이고 4글자 이하인 이름(prio · educ). 어디서나 같은 뜻인 age · name 은 아니다."""
    text = name.strip()
    return bool(_SHORT_WORD.fullmatch(text)) and text.lower() not in _PLAIN_SHORT


def _repeats_name(name: str, meaning: str) -> bool:
    """뜻이라면서 영어 이름을 그대로 옮겨 적었는지."""
    plain = re.sub(r"[\W_]+", "", meaning).lower()
    return not re.search("[가-힣]", meaning) and plain == re.sub(r"[\W_]+", "", name).lower()


def _fitting_unit(unit: str, fact: dict[str, Any]) -> str:
    """값과 어긋나는 단위는 적지 않는다."""
    stats = fact.get("stats") or {}
    if not unit or not stats:
        return unit
    if unit in ("%", "퍼센트") and stats["median"] > 100:
        return ""
    return "" if _IN_YEARS.match(unit) and (stats["max"] > 150 or stats["min"] < 0) else unit


def _told(column: str, meaning: str, notes: PersonNotes, *, clear: bool) -> bool:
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


def _same_code(code: str, seen: set[str]) -> bool:
    return not seen or code in seen or f"{code}.0" in seen or code.removesuffix(".0") in seen


def _line(value: Any, limit: int) -> str:
    """한 줄 글. 글이 아니면 빈 글. 개인정보는 가린다."""
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        return ""
    text = mask_text(re.sub(r"\s+", " ", str(value)).strip())[:limit].strip()
    return "" if text.lower() in ("null", "none", "없음") else text


def _tell(show: Callable[[Understanding], Any] | None, known: Understanding) -> None:
    if show:
        show(known)
