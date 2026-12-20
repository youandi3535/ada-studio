"""도메인 파악 — 무슨 자료인지와 **모든 열**의 뜻을 AI 가 하나씩 알아낸다.

열을 빠뜨리지 않도록 몇 개씩 나눠 묻고, 답이 없는 열은 한 번 더 묻는다.
AI 가 스스로 매긴 확신은 믿지 않는다. 이름이 뜻을 말해 주고 값의 종류도 맞을 때만 '확인됨'으로 적고,
나머지는 '추정'이나 '모름'으로 남긴다.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from typing import Any

from ada.security.pii_masking import Masker, mask_text
from agents.data_diagnosis.investigation_prompt import describe_table
from agents.data_diagnosis.own_decisions import JUDGE_RULES, AskModel
from agents.data_diagnosis.read_once import with_table
from agents.data_diagnosis.time_plan import MEANINGS_BRIEFLY, MEANINGS_STOP, OUT_OF_TIME, Clock
from pipelines.tabular_ml.diagnosis.column_names import find_nameless, says_nothing
from tools.person_notes import PersonNotes

Understanding = dict[str, Any]  # {"about": {...}, "columns": {열: {...}}, "notes": 글의 번호}
TOGETHER = 10  # 한 번에 묻는 열의 수
FULL = 60  # 자세히 묻는 묶음의 수. 나머지는 뜻만 짧게 묻는다 — 열이 수백 개여도 몇 분 안에 끝나게
SHORT_TOGETHER = 30
FAMILY = 6  # 이름이 번호만 다른 열이 이만큼이면 한 묶음으로 묻는다
MAX_ITEMS = 400  # 하나씩 묻는 묶음의 수. 넘는 열은 '모름'으로 두고 그렇게 적는다
ONLY_BRIEFLY = "열이 많아 간단히만 살펴봤습니다."
TOO_MANY = "열이 너무 많아 뜻을 하나씩 알아보지 못했습니다."
NO_ANSWER = "이름과 값만으로는 뜻을 알 수 없습니다."

ABOUT_TASK = """[할 일] 무슨 자료인지 파악합니다. 열 이름과 값, 사람이 알려 준 것을 함께 봅니다.
모르는 것은 지어내지 않고 null 로 둡니다.
답: {"domain": "분야(짧게. 예: 통신, 의료)", "what": "무슨 자료인지 이름처럼 짧게. 예: 통신사 고객별 이용 기록",
 "row": "한 줄이 가리키는 것(짧게). 예: 고객 한 명", "who": "누구에게서 또는 어디서 모았는지. 모르면 null",
 "purpose": "보통 무엇을 알려고 모으는 자료인지 한 구절. 모르면 null"}"""
COLUMNS_TASK = """[할 일] 아래 열마다 무엇을 적은 열인지 적습니다. 하나도 빠뜨리지 않습니다.
- meaning: 뜻을 우리말로 짧게. 알 수 없으면 null 로 두고 지어내지 않습니다.
- unit: 이름·설명에 적혀 있거나 뜻에서 분명한 단위(나이 → 살). 짐작이면 null
- type: amount(크기를 잰 수) | count(센 수) | rate(비율·점수) | yesno(둘 중 하나) | category(나누는 이름·등급)
  | id(하나를 가리키는 번호) | date(날짜·시각) | name(이름) | text(글)
- codes: 값이 1·2·S 같은 기호이고 그 뜻이 분명할 때만 {"값": "뜻"}. 아니면 적지 않습니다.
- from: person(사람이 알려 준 글에 있다) | name(열 이름이 그대로 말해 준다) | values(값을 보고 짐작) | guess(그 밖)
답: {"1": {"meaning": "…", "unit": null, "type": "…", "from": "…"}, "2": {…}}"""
SHORT_TASK = """[할 일] 아래 열마다 무엇을 적은 열인지 우리말로 아주 짧게 적습니다. 하나도 빠뜨리지 않습니다.
알 수 없으면 null 로 두고 지어내지 않습니다.
답: {"1": "뜻", "2": null, …}"""
REVISE_TASK = """[할 일] 사람이 자료에 대해 새로 알려 주었습니다. 이 글로 보아 지금까지 적은 것 가운데
틀렸거나 더 분명해진 것만 고칩니다.
글에 없는 것은 바꾸지 않습니다. 고칠 것이 없으면 빈 객체로 답합니다.
답: {"about": {"domain": "…", "what": "…", "row": "…", "who": "…"},
 "columns": {"열 이름": {"meaning": "고친 뜻", "unit": null}}}"""

_ABOUT = {"domain": 40, "what": 120, "row": 80, "who": 120, "purpose": 160}
_TAIL_NUMBER = re.compile(r"^(.*?)[\s_.\-]?(\d+)$")
_SHORT_NAME = re.compile(r"(?!id$|no$)[a-z]{1,2}", re.I)  # cp·tp 같은 줄임말은 이름만으로 뜻을 안다고 하지 않는다
_WORD = re.compile(r"[가-힣]{2,}|[A-Za-z]{3,}")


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
        if not out["about"].get("what"):
            answer = await ask(JUDGE_RULES, _prompt(report, masker, notes, ABOUT_TASK), 400)
            out["about"] = read_about(answer)
            _tell(show, out)
        waiting = group_alike([c for c in facts if c not in out["columns"]], facts)
        for c in (c for item in waiting[MAX_ITEMS:] for c in item):
            out["columns"][c] = unknown(TOO_MANY)
        waiting = waiting[:MAX_ITEMS]
        for again in (False, True):  # 빠뜨린 열은 한 번 더 묻는다
            missed: list[list[str]] = []
            batches = _batches(waiting)
            while batches:
                if clock.past(MEANINGS_STOP):
                    out["columns"].update({c: unknown(OUT_OF_TIME) for b in batches for item in b for c in item})
                    break
                if clock.past(MEANINGS_BRIEFLY):
                    batches = _briefly(batches)
                batch = batches.pop(0)
                short = len(batch) > TOGETHER
                notes = hear()
                task = SHORT_TASK if short else COLUMNS_TASK
                text = _prompt(report, masker, notes, task, _list_columns(batch, facts, masker))
                answer = await ask(JUDGE_RULES, text, (40 if short else 110) * len(batch) + 250)
                for n, item in enumerate(batch, 1):
                    said = answer.get(str(n))
                    said = {"meaning": said} if isinstance(said, str) else said
                    if not isinstance(said, dict) and not again and not (short and str(n) in answer):
                        missed.append(item)
                        continue
                    out["columns"].update(_read_item(said, item, facts, nameless, notes))
                _tell(show, out)
            waiting = missed
            if not waiting:
                break
    except Exception as e:  # noqa: BLE001 — 안 것은 남기고, 남은 열은 다음에 이어서 묻는다
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    return out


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
            told = _told(name, meaning, notes, clear=_is_clear(name, nameless))
            before = out["columns"].get(name) or {}
            out["columns"][name] = {
                **before,
                "meaning": meaning,
                "unit": _line(said.get("unit") if isinstance(said, dict) else None, 20) or before.get("unit", ""),
                "state": "sure" if told else "guess",
                "basis": "notes" if told else "guess",
            }
    return out


def is_complete(known: Understanding | None, names: list[str]) -> bool:
    """무슨 자료인지와 모든 열을 빠짐없이 보았는지. '모름'도 본 것이다."""
    return bool(known) and not known.get("error") and set(names) <= set(known.get("columns") or {})


def correct(known: Understanding, fixed: Any) -> Understanding:
    """조사하며 값을 보고 고친 뜻을 반영한다. 사람이 알려 준 뜻은 바꾸지 않는다."""
    columns = dict(known["columns"])
    for name, meaning in fixed.items() if isinstance(fixed, dict) else ():
        text = _line(meaning, 120)
        if name in columns and text and columns[name]["basis"] not in ("person", "notes"):
            columns[name] = {**columns[name], "meaning": text, "state": "guess", "basis": "looked", "why": ""}
    return {**known, "columns": columns}


def unknown(why: str = NO_ANSWER) -> dict[str, Any]:
    return {"meaning": "", "unit": "", "type": "", "codes": {}, "state": "unknown", "basis": "", "why": why}


def read_about(answer: Any) -> dict[str, str]:
    answer = answer if isinstance(answer, dict) else {}
    return {k: _line(answer.get(k), limit) for k, limit in _ABOUT.items()}


def group_alike(names: list[str], facts: dict[str, dict[str, Any]]) -> list[list[str]]:
    """이름이 번호만 다르고 값의 종류도 같은 열(x1 … x28, 2020-01 … 2020-12)은 한 묶음으로 본다."""
    families: dict[tuple[str, str], list[str]] = {}
    for c in names:
        m = _TAIL_NUMBER.match(c)
        families.setdefault((m[1].lower() if m else f"\0{c}", facts[c]["kind"] if m else ""), []).append(c)
    out: list[list[str]] = []
    for members in families.values():
        out += [members] if len(members) >= FAMILY else [[c] for c in members]
    return sorted(out, key=lambda item: names.index(item[0])) if len(names) < 5000 else out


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
        title = f"'{item[0]}'" if len(item) == 1 else f"'{item[0]}' … '{item[-1]}' ({len(item)}개가 번호만 다름)"
        bits = [c["kind"], f"값 {c['n_unique']}가지"]
        if c.get("pii"):
            bits.append(f"개인정보({c['pii']})")
        elif c.get("top"):
            bits.append("값: " + ", ".join(str(masker.value(c["name"], v, limit=20)) for v, _ in c["top"][:6]))
        elif c.get("stats"):
            bits.append(f"{c['stats']['min']:g}~{c['stats']['max']:g}")
        lines.append(f"{n}) {title} — {' | '.join(bits)}")
    return "\n".join(lines)


def _read_item(
    said: Any, item: list[str], facts: dict[str, dict[str, Any]], nameless: set[str], notes: PersonNotes
) -> dict[str, dict[str, Any]]:
    """한 묶음의 답을 열마다 나눠 적는다."""
    said = said if isinstance(said, dict) else {}
    meaning = _line(said.get("meaning"), 120)
    if not meaning or meaning.lower() in ("null", "none", "모름", "알 수 없음"):
        return {c: unknown() for c in item}
    kind = str(said.get("type") or "").strip().lower().split("(")[0]
    source = str(said.get("from") or "").strip().lower().split("(")[0]
    codes = said.get("codes") if isinstance(said.get("codes"), dict) else {}
    codes = {str(k)[:30]: text for k, v in list(codes.items())[:12] if (text := _line(v, 40))}
    out = {}
    for c in item:
        fact = facts[c]
        fits = fits_values(kind, fact)
        clear = _is_clear(c, nameless)
        told = source == "person" and _told(c, meaning, notes, clear=clear)
        sure = told or (source == "name" and fits and clear and len(item) == 1)
        seen = {str(v) for v, _ in fact.get("top") or []}
        number = _TAIL_NUMBER.match(c)
        out[c] = {
            "meaning": meaning if len(item) == 1 or not number else f"{meaning} — {number[2]}번"[:120],
            "unit": _line(said.get("unit"), 20),
            "type": kind,
            "codes": {} if fact.get("pii") else {k: v for k, v in codes.items() if _same_code(k, seen)},
            "state": "sure" if sure else "guess",
            "basis": "notes" if told else "name" if sure else "values" if source == "values" else "guess",
            "why": ONLY_BRIEFLY if not kind else "" if fits else "짐작한 뜻과 실제 값의 모양이 조금 다릅니다.",
        }  # fmt: skip
    return out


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


def _is_clear(name: str, nameless: set[str]) -> bool:
    """이름만 보고도 뜻을 알 수 있는 열인지."""
    return name not in nameless and not says_nothing(name) and not _SHORT_NAME.fullmatch(name)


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
    return clear and bool(words) and all(w in text for w in words)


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
