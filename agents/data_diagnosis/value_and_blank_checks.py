"""값의 뜻(기호 · 점수의 방향 · 비슷한 이름)과 빈칸의 까닭을 확인받는다."""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable
from typing import Any

from ada.core.stage_records import digest_of
from agents.data_diagnosis.final_check import take_told_blanks
from agents.data_diagnosis.substep_text import make_short_id, read_kind_word, shorten_line
from agents.data_diagnosis.substep_work import (
    AI,
    CALC,
    GUESS,
    NOBODY,
    OK,
    PERSON,
    UNSEEN,
    WARN,
    SubstepWork,
    by_its_name,
)
from pipelines.tabular_ml.diagnosis import substep_charts as charts
from pipelines.tabular_ml.diagnosis.column_measurements import (
    TOLD,
    find_blank_links,
    find_blanks_from_join,
    find_coded_columns,
    find_point_scales,
    is_count,
    is_step_scale,
    profile_columns,
)
from pipelines.tabular_ml.diagnosis.column_relations import find_tick_columns, split_columns
from pipelines.tabular_ml.diagnosis.date_and_number_patterns import find_blank_span
from pipelines.tabular_ml.diagnosis.diagnosis_report import NOTHING
from pipelines.tabular_ml.diagnosis.similar_labels import MOST_KINDS, find_similar_labels
from pipelines.tabular_ml.diagnosis.target_meaning import MAX_KINDS, format_as_text

SHOWN_AT_ONCE = 12  # 한 질문에 함께 보이는 열 — 화면이 접지 않고 다 보이는 수다


CODES_ASKED_ALONE = 3  # 값의 뜻을 따로 묻는 열의 수. 나머지는 한 장에 모아 묻는다


ZERO_TASK = """[할 일] 아래 열에는 0 이 많이 적혀 있습니다. 그 0 이 실제 값으로 자연스러운지 열마다 가릅니다.
- natural: 그런 일이 없었거나 하나도 없다는 뜻으로 흔히 0 을 적는 값이다(비용 · 횟수 · 강수량)
- not: 재었다면 0 이 나올 수 없거나 드문 값이다(습도 · 면적 · 몸무게 · 연도)
- unsure: 어느 쪽인지 가릴 수 없다
{lines}
답: {{"1": {{"is": "natural | not | unsure"}}, …}}"""


CODED_TASK = """[할 일] '{what}' 표에는 값을 기호로 적은 열이 있습니다. 열마다 기호가 무엇인지 가릅니다.
- label: 팀·지점·기계처럼 서로 구별하려고 붙인 이름이나 번호일 뿐이라 기호마다 설명할 뜻이 없다
- step: 등급·난이도·만족도처럼 숫자가 커질수록 무엇이 더하거나 덜해지는 단계다
- meaning: 기호마다 정해진 뜻이 있어 설명표가 있어야 읽을 수 있다(예: 정지 사유 1 = 정비, 2 = 고장)
- number: 기호가 아니라 횟수나 크기를 적은 숫자다
{lines}
답은 열마다 하나씩: {{"열1": "label | step | meaning | number", …}}"""


CODES_TASK = """[할 일] 열마다 적힌 값이 각각 무엇을 가리키는지 짧게 적습니다.
정해진 뜻을 아는 값만 적고, 확실하지 않으면 null 로 둡니다. 지어내지 않습니다.
{lines}
답: {{"1": {{"값": "뜻 또는 null"}}, …}}"""


BLANK_TASK = """[할 일] 빈칸이 있는 열마다 왜 비었을지 짐작합니다. 함께 맞아떨어지는 것이 있으면 그것을 근거로 봅니다.
- kind: none(그 줄에는 해당하는 일이 없어 적을 것이 없다) | notyet(아직 정해지지 않았다)
  | skipped(재거나 물었어야 하는데 적지 않았다) | unsure(모르겠다)
- why: 비어 있는 까닭을 짧게. 열 이름만 옮기지 않습니다.
{lines}
답: {{"1": {{"kind": "…", "why": "…"}}, …}}"""


WHY_BLANK = {  # 빈칸의 까닭으로 보는 것 → 적는 말
    "none": "적을 것이 없어서",
    "notyet": "아직 정해지지 않아서",
    "skipped": "재지 않았거나 빠뜨려서",
}


FORMULA_ERROR = re.compile(r"#(?:DIV/0!|N/A|REF!|VALUE!|NAME\?|NUM!|NULL!)", re.I)


DIRECTION_TASK = """[할 일] 단계로 매긴 점수마다, 숫자가 클수록 무엇이 어떠한지 한 구절로 적습니다(예: 클수록 만족함).
이 자료에서 그 점수를 매기는 방법을 알 때만 적고, 확실하지 않으면 null 로 둡니다.
{lines}
답: {{"1": "클수록 … 또는 null", …}}"""


def normalize_meaning(text: str) -> str:
    return re.sub(r"\W|_", "", text or "")


def find_badly_read_columns(report: dict[str, Any]) -> dict[str, str]:
    """{열: 까닭} — 형식 단계에서 값을 제대로 읽지 못했다고 경고한 열."""
    out: dict[str, str] = {}
    for f in report["findings"]:
        if f["code"] in ("broken_dates", "mixed_times", "unread_date", "mixed_types") and f["level"] == "caution":
            for c in f["columns"]:
                if f["code"] == "broken_dates" or c not in out:
                    out[c] = f["text"]
    return out


def describe_value_range(fact: dict[str, Any], masker: Any) -> str:
    if fact.get("top"):
        return ", ".join(str(masker.value(fact["name"], v, limit=20)) for v, _ in fact["top"][:6])
    stats = fact.get("stats")
    return f"{stats['min']:g}~{stats['max']:g}" if stats else fact["kind"]


async def confirm_value_meanings(s: SubstepWork) -> bool:
    """1·2·3 이나 SL·AL 처럼 값만 보고는 뜻을 알 수 없는 열 — 값마다 무슨 뜻인지."""
    df, _ = s.get_table()
    known, report = s.get_known_meanings()["columns"], s.get_report()
    known = {c: {**k, "type": get_column_type(df[c], k)} for c, k in known.items() if c in df.columns}
    found = find_coded_columns(df, known, {*report["pii"], *(c for c, k in known.items() if k.get("unused"))})
    for c in list(found):  # 열의 뜻을 적으며 값의 뜻까지 알려 주었다(A=원주민, N=아님)
        if means := _get_told_codes(known[c], found[c]):
            s.save_decision(codes={c: {"means": means, "by": "person"}})
            s.add_check(f"'{c}' 에 적힌 값의 뜻", write_value_meanings(means), OK, PERSON)
            del found[c]
        elif is_step_scale(df[c], known[c]):  # 1~7 등급은 값마다가 아니라 방향 하나만 묻는다(confirm_score_directions)
            del found[c]
    if not found:
        return True
    what, key = s.get_known_meanings()["about"].get("what") or "무엇인지 모르는", ",".join(found)

    async def kinds_of(key: str, part: list[str]) -> dict[str, str]:
        lines = "\n".join(
            f"열{n}) {c} {known[c]['meaning']} — 적힌 기호: {', '.join(found[c])}" for n, c in enumerate(part, 1)
        )
        said = await s.ask_ai(key, CODED_TASK.format(what=what, lines=lines), 16 * len(part) + 40)
        return {c: str(v).strip() for c, v in by_its_name(said, part, list(known)).items()}

    kinds = await kinds_of("coded:" + key, list(found))
    if (left := [c for c in found if c not in kinds]) and not s.was_missed("coded:" + key):
        kinds |= await kinds_of(f"coded:{key}:left", left)  # 빠뜨린 열만 다시 묻는다. 그래도 없으면 뜻을 묻는 열로 둔다
    for c in list(found):
        kind = kinds.get(c, "")
        if kind == "label":
            s.add_check(f"'{c}' 에 적힌 값", "서로 구별하려고 붙인 이름으로 보여 뜻을 묻지 않음", GUESS, AI)
        if kind == "step":  # 값마다의 뜻이 아니라 클수록 무엇이 큰지를 묻는다(confirm_score_directions)
            s.save_decision(steps={c: True})
        if kind in ("label", "number", "step"):
            del found[c]
    if not found:
        return True
    lines = "\n".join(
        f"{n}) {c} ({known[c]['meaning'] or '뜻 모름'}): {', '.join(v)}" for n, (c, v) in enumerate(found.items(), 1)
    )
    tokens = 30 * sum(map(len, found.values())) + 80
    said = await s.ask_ai("codes:" + ",".join(found), CODES_TASK.format(lines=lines), tokens, names=list(found))
    together: dict[str, dict[str, str]] = {}
    for n, (c, values) in enumerate(found.items(), 1):
        one = said.get(str(n)) if isinstance(said.get(str(n)), dict) else {}
        guess = {v: clean_code_meaning(one, v) for v in values}
        if n <= CODES_ASKED_ALONE:
            ask_codes(s, c, known[c]["meaning"], guess)
        else:
            together[c] = guess
    for part in _code_sheets(together):
        _ask_codes_together(s, part, known)
    return not s.asks


async def confirm_score_directions(s: SubstepWork) -> bool:
    """단계로 매긴 점수가 클수록 무엇이 큰지 — 거꾸로 알면 결과를 반대로 읽는다. 한 질문에 모아 묻는다."""
    df, _ = s.get_table()
    known = s.get_known_meanings()["columns"]
    steps = s.state.get("steps") or {}
    typed = {c: {**k, "type": "rate" if c in steps else get_column_type(df[c], k)} for c, k in known.items() if c in df}
    scales = find_point_scales(df, typed, {*s.get_report()["pii"], *(c for c, k in known.items() if k.get("unused"))})
    if not scales:
        return True
    lines = "\n".join(f"{n}) {c} ({known[c]['meaning'] or '뜻 모름'})" for n, c in enumerate(scales, 1))
    said = await s.ask_ai(
        "direction:" + digest_of([lines])[:12], DIRECTION_TASK.format(lines=lines), 25 * len(scales) + 60, names=scales
    )
    guess = {c: shorten_line(said.get(str(n)), 40) for n, c in enumerate(scales, 1)}
    # '클수록 노후함 또는 null' 은 모른다는 말이다. 어느 쪽인지 정하지 못한 짐작을 권하지 않는다
    guess = {c: "" if re.search(r"null|또는", g) else g for c, g in guess.items()}
    left: list[str] = []
    for i in range(0, len(scales), SHOWN_AT_ONCE):
        shown = {c: guess[c] for c in scales[i : i + SHOWN_AT_ONCE]}
        a = s.ask_person(
            {
                # 뜻이 달라진 열에 앞서 답한 방향을 그대로 쓰지 않는다
                "id": "directions:" + make_short_id({c: known[c]["meaning"] for c in shown}).partition(":")[2],
                "kind": "codes",
                "title": "이 점수들은 숫자가 클수록 무엇이 어떻다는 뜻인가요?",
                "guess": write_value_meanings(shown) if any(shown.values()) else "",
                "suggest": shown if all(shown.values()) else None,
                "codes": list(shown),
                "fill": shown,
                "chart": {
                    "type": "cards",
                    "title": "",
                    "cards": [{**card, "say": known[c]["meaning"]} for c in shown if (card := s.make_column_card(c))],
                },
                "why": "1점이 가장 좋은 점수인지 가장 나쁜 점수인지는 값만 보고 알 수 없습니다. "
                "거꾸로 알면 결과를 반대로 읽게 됩니다.",
                "effects": {"yes": "이 뜻으로 적습니다.", "unknown": "AI 짐작을 '추정'으로 적습니다."},
            }
        )
        if a is None:
            continue
        told = a["how"] != "unknown"
        means = {c: (a["value"].get(c) if told else shown[c]) or "" for c in shown}
        who = "person" if told else "ai"
        s.save_decision(
            directions={c: {"means": m, "by": who, "of": known[c]["meaning"]} for c, m in means.items() if m}
        )
        left += [c for c, m in means.items() if not m or not told]
        for c, m in means.items():
            state = UNSEEN if not m else OK if told else GUESS
            s.add_check(
                f"'{c}' 의 방향", m or "클수록 무엇이 큰지 모름", state, NOBODY if not m else PERSON if told else AI
            )
    if left:
        s.save_decision(unknowns={"directions": f"점수가 클수록 무엇이 큰지({', '.join(left)})"})
    return not s.asks


def get_column_type(values: Any, k: dict[str, Any]) -> str:
    """열의 종류. 사람이 AI 의 짐작과 다른 뜻을 적었으면 짐작한 종류는 믿지 않고 값의 기호를 다시 가린다."""
    if is_count(values, k.get("meaning") or ""):  # '청구 건수'의 0·1·2 는 종류의 번호가 아니다
        return "count"
    was = k.get("was") or k
    if k.get("basis") != "person" or k["meaning"] == was["meaning"]:
        return k.get("type") or was.get("type") or ""
    zero_one = {format_as_text(v) for v in values.dropna().unique()} == {"0", "1"}
    return "yesno" if zero_one and was.get("type") == "yesno" else TOLD


def _get_told_codes(k: dict[str, Any], values: list[str]) -> dict[str, str]:
    if k.get("basis") != "person":
        return {}
    found = {v: re.search(rf"(?<![A-Za-z0-9]){re.escape(v)}\s*[=:]\s*([^,/;)]+)", k["meaning"]) for v in values}
    return {v: m[1].strip() for v, m in found.items()} if all(found.values()) else {}


def _code_sheets(guesses: dict[str, dict[str, str]]) -> list[dict[str, dict[str, str]]]:
    """한 장에 값이 SHOWN_AT_ONCE 개쯤 들게 열을 나눈다. 한 열의 값은 나누지 않는다."""
    out: list[dict[str, dict[str, str]]] = []
    for c, guess in guesses.items():
        if not out or sum(map(len, out[-1].values())) + len(guess) > SHOWN_AT_ONCE:
            out.append({})
        out[-1][c] = guess
    return out


def _ask_codes_together(s: SubstepWork, guesses: dict[str, dict[str, str]], known: dict[str, Any]) -> None:
    """여러 열에 적힌 값의 뜻을 한 장에서 묻고 열마다 적는다."""
    if len(guesses) == 1:
        for c, guess in guesses.items():
            ask_codes(s, c, known[c]["meaning"], guess)
        return
    rows = {f"{c}: {v}": (c, v) for c, guess in guesses.items() for v in guess}
    fill = {row: guesses[c][v] for row, (c, v) in rows.items()}
    a = s.ask_person(
        {
            "id": "codes:" + make_short_id({c: known[c]["meaning"] for c in guesses}).partition(":")[2],
            "kind": "codes",
            "title": f"{', '.join(guesses)} 에 적힌 값은 각각 무슨 뜻인가요?",
            "guess": write_value_meanings(fill) if any(fill.values()) else "",
            "suggest": fill if all(fill.values()) else None,
            "codes": list(fill),
            "fill": fill,
            "why": "값만 보고는 무엇을 가리키는지 알 수 없습니다.",
            "effects": {"yes": "이 뜻으로 적습니다.", "unknown": "AI 짐작을 '추정'으로 적습니다."},
        }
    )
    if a is None:
        return
    told = a["how"] != "unknown"
    for c, guess in guesses.items():
        means = {v: a["value"].get(f"{c}: {v}") or "" for v in guess} if told else guess
        _write_codes(s, c, means, told=told)


def _write_codes(s: SubstepWork, c: str, means: dict[str, str], *, told: bool) -> None:
    missing = not all(means.values())
    s.save_decision(codes={c: {"means": {v: m for v, m in means.items() if m}, "by": "person" if told else "ai"}})
    if missing or not told:
        s.save_decision(unknowns={f"codes:{c}": f"'{c}' 에 적힌 값의 뜻"})
    state = UNSEEN if missing else OK if told else GUESS
    s.add_check(f"'{c}' 에 적힌 값의 뜻", write_value_meanings(means), state, PERSON if told else AI)


def ask_codes(s: SubstepWork, c: str, meaning: str, guess: dict[str, str]) -> bool:
    """값마다의 뜻을 묻고 적는다. 답을 기다리면 거짓."""
    a = s.ask_person(
        {
            "id": f"codes:{c}",
            "kind": "codes",
            "title": f"'{c}' 에 적힌 값은 각각 무슨 뜻인가요?",
            "guess": write_value_meanings(guess) if any(guess.values()) else "",
            "suggest": guess if all(guess.values()) else None,
            "codes": list(guess),
            "fill": guess,
            "why": (f"이 열은 '{meaning}' 입니다. " if meaning else "")
            + "값만 보고는 무엇을 가리키는지 알 수 없습니다.",
            "effects": {"yes": "이 뜻으로 적습니다.", "unknown": "AI 짐작을 '추정'으로 적습니다."},
        }
    )
    if a is None:
        return False
    told = a["how"] != "unknown"
    _write_codes(s, c, {v: a["value"].get(v) or "" for v in guess} if told else guess, told=told)
    return True


def clean_code_meaning(said: dict[str, Any], value: str) -> str:
    """AI 가 적은 값의 뜻. 값을 그대로 되풀이한 것('J = J')은 뜻을 모른다는 말이다."""
    text = shorten_line(said.get(value), 40)
    return "" if text.strip("'\"").casefold() == str(value).casefold() else text


def write_value_meanings(means: dict[str, str]) -> str:
    return ", ".join(f"{v} = {m or '모름'}" for v, m in means.items())


def describe_codes(k: dict[str, Any]) -> str:
    codes = k.get("codes") or {}
    return write_value_meanings(codes) + ("" if k.get("codes_by") == "person" else " (추정)") if codes else ""


async def check_blanks(s: SubstepWork) -> None:
    df, info = s.get_table()
    hidden = s.get_report()["pii"]
    names = [str(c) for c in df.columns]
    facts = profile_columns(df, info)
    links = find_blank_links(df, names)
    broken = _find_formula_errors(facts)
    unpaired = find_blanks_from_join(df, (info.get("combined") or {}).get("joined") or [])
    groups: list[list[str]] = []
    for c in sorted(links, key=lambda c: -links[c]["rows"]):
        if broken.get(c, (0,))[0] < links[c]["rows"] / 2 and not any(c in g for g in groups):
            groups.append([c, *links[c]["same"]])
    days = [c["name"] for c in s.get_report()["columns"] if c.get("kind") == "date" and c["name"] not in hidden]
    when = {g[0]: _describe_blank_period(df, g[0], days) for g in groups}
    lines = []
    for n, g in enumerate(groups):
        about = f"{', '.join(g[:4])} ({links[g[0]]['rows']:,}줄이 빔)"
        lines.append(f"{n % SHOWN_AT_ONCE + 1}) {about}. {_write_link(g, links, hidden)} {when[g[0]]}")
    s.add_chart("cells", charts.make_filled_cells_chart(facts))
    s.add_chart("blanks", charts.make_missing_bars_chart(facts))
    s.add_chart("map", charts.make_missing_map_chart(df))
    said = await _ask_why_blank(s, groups, lines)
    whys, unread, letters = _note_why_blank(s, names, df, groups, links, hidden, facts, said, unpaired, when)
    for c, (n, text) in broken.items():
        whys.setdefault(c, {"why": text, "by": CALC})
        s.add_check(f"{c} 의 엑셀 오류 {n:,}칸", text, WARN)
    seen = [c for c in names if c not in hidden]
    for x in find_tick_columns(df, seen):
        text = f"값이 '{x['value']}' 하나뿐인 표시 열. 빈칸 {x['blank']:,}줄은 '해당 없음'으로 보임"
        whys[x["column"]] = {"why": text, "by": CALC}
        s.add_check(f"{x['column']} 의 빈칸이 뜻하는 것", text, GUESS)
    for x in split_columns(df, seen):
        text = f"한쪽이 비면 다른 쪽이 차 있음({x['rows_a']:,}줄 / {x['rows_b']:,}줄). "
        text += "같은 것을 두 열에 나눠 적었을 수 있음"
        s.add_check(f"{x['a']} 와(과) {x['b']}", text, WARN)
        s.save_decision(relations={f"split:{x['a']}": {"columns": [x["a"], x["b"]], "text": text}})
    whys |= take_told_blanks(s)
    s.save_decision(blank_why=whys)
    # 약값·횟수의 0 은 '없었다'는 진짜 값이다. 값이 없다는 표시라고 권하지 않는다
    zeros = [q["id"][5:-2] for q in s.list_open_questions() if q["id"].startswith("code:") and q["id"].endswith("=0")]
    if zeros := [{"name": c, "share": float((df[c] == 0).mean())} for c in zeros if c in seen]:
        for x in await find_natural_zeros(s, zeros):
            why = "비용이나 횟수처럼 그런 일이 없었으면 0 을 적는 값으로 보입니다."
            s.hints[f"code:{x['name']}=0"] = {"value": "real", "why": why}
    if not await s.settle_questions() or s.asks:
        return
    absent = _show_all_blanks(s, facts, unread, letters)
    total = sum(f["blank"] - f["unread"] for f in facts)
    holes = [f for f in facts if f["blank"] > f["unread"]]
    s.finish_substep(
        f"빈칸은 열 {len(holes)}개에 {total:,}칸입니다. 그대로 두고, 어떻게 할지는 2단계에서 살펴봅니다."
        if total
        else f"빈칸은 없고, 값이 없다는 표시로 적은 것({', '.join(absent[:3])})이 있습니다. 그대로 둡니다."
        if absent
        else "빈칸이 없습니다.",
        f"빈칸 {total:,}칸 · 까닭 적은 열 {sum(bool(w['why']) for w in whys.values())}개",
    )


def _show_all_blanks(
    s: SubstepWork, facts: list[dict[str, Any]], unread: dict[str, int], letters: dict[str, str]
) -> list[str]:
    """비어 있는 칸과 결측으로 적은 값을 열마다 세어 보인다. 결측이라고 답한 값들을 준다."""
    written: dict[str, int] = {}
    for f in facts:
        for k, n in {**f["written"], **f["words"]}.items():
            written[k] = written.get(k, 0) + n
    empty = [f for f in facts if f["empty"]]
    s.add_check("정말 비어 있는 칸", f"{sum(f['empty'] for f in empty):,}칸 (열 {len(empty)}개)")
    if unread:
        listed = ", ".join(f"{c} {n:,}칸(예: {letters[c]})" for c, n in list(unread.items())[:5])
        s.add_check("숫자 열에 글자가 적힌 칸", f"{listed}. 빈칸이 아님", WARN)
    s.add_check(
        "None·-·없음처럼 글자로 적은 결측", ", ".join(f"'{k}' {n:,}칸" for k, n in list(written.items())[:6]) or "0칸"
    )
    codes = {k[5:]: v for k, v in (s.state.get("answers") or {}).items() if k.startswith("code:")}
    absent, real = ([k for k, v in codes.items() if (v == "real") == is_real] for is_real in (False, True))
    s.add_check(
        "숫자로 적은 결측(9999, -1 등)",
        ", ".join(absent) or ("없음" if real else "의심되는 값 없음"),
        OK if codes else GUESS,
    )
    if real:
        s.add_check("결측처럼 보였지만 실제 값", ", ".join(real), OK)
    s.show_findings(skip=("hidden_missing", "maybe_missing"))
    s.add_table(
        "모든 열의 빈값",
        ["열", "빈칸", "글자로 적은 결측", "0", "값의 종류"],
        [
            [
                f["name"],
                f"{f['blank'] - f['unread']:,} ({(f['blank'] - f['unread']) / max(1, f['rows']):.0%})",
                ", ".join(f"{k} {n:,}" for k, n in {**f["written"], **f["words"]}.items()) or "0",
                "-" if f["zeros"] is None else f"{f['zeros']:,}",
                f"{f['kinds']:,}",
            ]
            for f in facts
        ],
        "0 이 결측을 뜻하는지는 계산으로 알 수 없습니다. 이상하면 직접 적어 주세요.",
    )
    return absent


def _note_why_blank(
    s: SubstepWork,
    names: list[str],
    df: Any,
    groups: list[list[str]],
    links: dict[str, Any],
    hidden: Collection[str],
    facts: list[dict[str, Any]],
    said: dict[str, Any],
    unpaired: dict[str, Any],
    when: dict[str, str],
) -> tuple[dict[str, dict[str, str]], dict[str, int], dict[str, str]]:
    """빈 까닭을 적는다. 계산으로 아는 까닭이 있으면 AI 의 짐작보다 앞세운다."""
    whys: dict[str, dict[str, str]] = {}
    words = {
        *names,
        *(format_as_text(v) for c in names if df[c].nunique() <= MAX_KINDS for v in df[c].dropna().unique()),
    }
    for n, g in enumerate(groups[:2]):
        s.add_chart(f"why{n}", _make_blank_chart(s, df, g[0], links, hidden))
    unread = {f["name"]: f["unread"] for f in facts if f["unread"]}
    letters = {
        f["name"]: ", ".join(f"'{s.show_value(f['name'])(x)}'" for x in f["unread_texts"][:3])
        for f in facts
        if f["unread"]
    }
    for n, g in enumerate(groups, 1):
        guess = _explain_blank(said.get(str(n)), links[g[0]], words, hidden)
        # 빈칸은 빈칸 그대로 둔다. 까닭을 알아도 값이 달라지지 않으니 묻지 않고 짐작만 적는다
        text, state, who = guess, GUESS if guess else UNSEEN, AI if guess else NOBODY
        if x := unpaired.get(g[0]):  # 표를 이으며 생긴 빈칸은 원래 자료가 비어 있던 것이 아니다
            left = links[g[0]]["rows"] - x["here"]
            text = f"이어 붙인 '{x['part']}' 표에 짝이 없는 줄 {x['here']:,}줄이라 비어 있음"
            state, who = OK, CALC
            if left:
                text += f". 나머지 {left:,}줄은 원래 비어 있음" + (f" ({guess})" if guess else ". 까닭은 모름")
                state, who = GUESS, AI
        elif unread.get(g[0], 0) >= links[g[0]]["rows"]:  # 비어 있던 칸이 아니라 글자가 적힌 칸이다
            text = f"빈칸이 아니라 {letters[g[0]]} 처럼 숫자가 아닌 글자가 적힌 칸. 숫자로 읽지 못했을 뿐임"
            state, who = WARN, CALC
        elif g[0] in unread:
            text = f"그 가운데 {unread[g[0]]:,}칸은 빈칸이 아니라 {letters[g[0]]} 처럼 글자가 적힌 칸"
            text += f". 나머지: {guess}" if guess else ". 나머지의 까닭은 모름"
            state, who = WARN, CALC
        elif when[g[0]]:  # 언제 비어 있는지는 계산으로 안다. 줄마다의 까닭을 짐작한 말보다 이것이 맞다
            text = f"{when[g[0]]} 그때는 재지 않았거나 아직 적히지 않은 값일 수 있음"
            state, who = GUESS, CALC
        for c in g:
            whys[c] = {"why": text or "", "by": who}
        text = text or "까닭 모름"
        if len(g) > 1:  # 한 까닭으로 여러 열이 통째로 빠진 것이다. 열마다 따로 빈 것과 다르다
            text = f"{len(g)}개 열이 늘 같은 줄에서 함께 비어 있음. {text}"
        s.add_check(f"{', '.join(g[:3])} 의 빈칸 {links[g[0]]['rows']:,}줄", text, state, who)
    return whys, unread, letters


async def _ask_why_blank(s: SubstepWork, groups: list[list[str]], lines: list[str]) -> dict[str, Any]:
    """함께 빈 열 묶음마다 왜 비었을지 AI 에게 묻는다."""
    asked = [", ".join(g[:4]) for g in groups]
    said: dict[str, Any] = {}
    for i in range(0, len(lines), SHOWN_AT_ONCE):
        part = lines[i : i + SHOWN_AT_ONCE]
        task, key = BLANK_TASK.format(lines="\n".join(part)), f"why_blank:{i}" if i else "why_blank"
        one = await s.ask_ai(key, task, 45 * len(part) + 60, names=asked[i : i + SHOWN_AT_ONCE])
        said |= {str(i + int(n)): v for n, v in one.items() if n.isdigit()}
    return said


def _describe_blank_period(df: Any, column: str, days: list[str]) -> str:
    """빈칸이 한 기간에 몰려 있으면 그 기간을 글로. 그때는 재지 않았거나 아직 나오지 않은 값이다."""
    for day in [d for d in days if d != column][:1]:
        if x := find_blank_span(df, column, day):
            start, end = (f"{x[k]:%Y-%m-%d}" if x[k] is not None else "" for k in ("from", "to"))
            span = f"{start} 부터" if not end else f"{end} 까지" if not start else f"{start} 부터 {end} 까지"
            return f"{day} 이(가) {span}인 줄은 거의 모두 비어 있고, 그 밖의 줄은 거의 모두 적혀 있습니다."
    return ""


def _find_formula_errors(facts: list[dict[str, Any]]) -> dict[str, tuple[int, str]]:
    """엑셀 수식이 깨져서 값이 없는 열. 까닭을 셀 수 있으니 AI 에게 묻지 않는다."""
    out = {}
    for f in facts:
        words = {k: n for k, n in f["written"].items() if FORMULA_ERROR.fullmatch(k.strip())}
        if words:
            n = sum(words.values())
            out[f["name"]] = n, f"엑셀 수식이 오류({', '.join(words)})로 끝나 값이 없음"
    return out


_SAYS_WHICH = re.compile(r"모든|모두|전부|전체|항상|언제나|대부분|일부|때만|경우에만")


def _explain_blank(said: Any, link: dict[str, Any], words: Iterable[str], hidden: dict[str, str]) -> str:
    """빈칸의 까닭. 어느 줄이 비었는지는 계산한 사실을 쓰고, AI 에게서는 까닭의 종류만 받는다.

    AI 의 문장은 조건을 거꾸로 말하기도 한다('적합일 때만 재검사가 필요하다'). 맞아떨어지는 값이 있거나
    표의 열 이름이나 값(words)을 들어 말하면 쓰지 않고 까닭의 종류만 적는다.
    """
    said = said if isinstance(said, dict) else {"why": said}
    kind, free = WHY_BLANK.get(str(said.get("kind")).strip(), ""), shorten_line(said.get("why"))
    if link["when"]:
        d, v = link["when"][0]
        where = f"'{d}' 이(가) {'가린 값' if d in hidden else v} 인 줄"
        if said.get("kind") == "skipped":  # 그 값인 줄이 모두 비었다면 빠뜨린 것이 아니라 적지 않기로 한 것이다
            return f"{where}에는 아무것도 적지 않음. 까닭은 모름"
        return f"{where}에는 {kind}" if kind else f"{where}에서만 비어 있음. 까닭은 모름"
    if link.get("near"):
        d, v, whole, hit = link["near"][0]
        where = f"'{d}' 이(가) {'가린 값' if d in hidden else v} 인 {whole:,}줄 가운데 {hit:,}줄이 비어 있음"
        return f"{where}. {f'까닭은 «{kind}»(으)로 짐작' if kind else '까닭은 모름'}"
    if link.get("kinds"):
        d, some, whole, hit = link["kinds"][0]
        what = "가린 값 몇 가지" if d in hidden else " · ".join(map(str, some[:6])) + (" 등" if len(some) > 6 else "")
        where = f"'{d}' 이(가) {what} 인 {whole:,}줄 가운데 {hit:,}줄이 비어 있고, 다른 줄은 거의 차 있음"
        return f"{where}. {f'까닭은 «{kind}»(으)로 짐작' if kind and said.get('kind') != 'skipped' else '까닭은 모름'}"
    # 어느 줄이 비었는지를 말하는 글도 쓰지 않는다. 300줄이 차 있는데 '모든 유물에서 하지 않음'이라고 한다
    if (
        not free
        or _SAYS_WHICH.search(free)
        or any(len(w := normalize_meaning(str(x))) >= 2 and w in normalize_meaning(free) for x in words)
    ):
        return kind
    return free


async def find_natural_zeros(s: SubstepWork, zeros: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """0 이 '하나도 없음'으로 자연스러운 열(비용·강수량). 습도·면적처럼 그렇지 않거나 모르는 열은 남겨 묻는다."""
    columns = (s.get_known_meanings() or {"columns": {}})["columns"]
    lines = "\n".join(
        f"{n}) {x['name']} ({(columns.get(x['name']) or {}).get('meaning') or '뜻 모름'}): 0 이 {x['share']:.0%}"
        for n, x in enumerate(zeros, 1)
    )
    said = await s.ask_ai(
        "zeros", ZERO_TASK.format(lines=lines), 40 * len(zeros) + 40, names=[x["name"] for x in zeros]
    )
    return [x for n, x in enumerate(zeros, 1) if read_kind_word(said.get(str(n))) == "natural"]


def check_similar_labels(s: SubstepWork, df: Any, skip: set[str]) -> bool:
    """같은 것을 다르게 적은 듯한 이름이 있으면 묻는다. 고치지 않고 답만 적는다. 답을 기다려야 하면 False."""
    kinds = {c["name"]: c["kind"] for c in s.get_report()["columns"]}
    named = [c for c in map(str, df.columns) if c not in skip and kinds.get(c) in ("category", "text")]
    pairs = [(c, x) for c in named for x in find_similar_labels(df[c], limit=None)]
    if many := [c for c in named if df[c].nunique() > MOST_KINDS]:
        s.add_check("한 글자만 다른 이름", f"{', '.join(many[:5])} 은(는) 이름이 너무 많아 견주지 않음", UNSEEN, NOBODY)
    if not pairs:
        s.add_check("모양이 비슷한 이름", "견준 이름 가운데에는 없음")
        return True
    a = s.ask_person(
        {
            "id": "same_labels",
            "kind": "multi",
            "title": "모양이 비슷한 이름이 있습니다. 이 가운데 서로 같은 것은 무엇인가요?",
            "guess": "",  # '서울·서울시'와 '동의·동의안함'은 모양만으로 가릴 수 없다. 짐작을 보이지 않는다
            "suggest": None,
            "chart": {
                "type": "pairs",
                "title": "이름마다 줄 수",
                "unit": "줄",
                "keys": [{"name": "많이 나온 이름", "tone": "b"}, {"name": "비슷한 이름", "tone": "off"}],
                "rows": [{"name": f"{c}: {x['a']} / {x['b']}", "v": x["rows"]} for c, x in pairs],
            },
            "why": "같은 것이면 따로 세어 줄 수가 갈라집니다. 다른 것이면 합치면 안 됩니다."
            + (
                " 숫자 0 과 글자 O, 숫자 1 과 글자 I·l 만 다른 이름이 있습니다."
                if any(x.get("look") for _, x in pairs)
                else ""
            ),
            "options": [
                *(
                    {"value": str(i), "label": f"{c}: '{x['a']}' 와(과) '{x['b']}' 은(는) 같은 것입니다"}
                    for i, (c, x) in enumerate(pairs)
                ),
                {"value": NOTHING, "label": "모두 서로 다른 것입니다"},
            ],
            "effects": {
                "no": "고르신 것만 같은 것이라고 적어 2단계에 알립니다. 값은 바꾸지 않습니다.",
                "unknown": "'확인 못 함'으로 적습니다.",
            },
        }
    )
    if a is None:
        return False
    looks: dict[str, list[str]] = {}
    for c, x in pairs:
        looks.setdefault(c, []).append(f"{x['a']} / {x['b']}")
    if a["how"] == "unknown":
        for c, names in looks.items():
            text = f"{', '.join(names)} 은(는) 같은 것을 다르게 적은 것일 수 있음. 확인하지 못함"
            s.add_check(f"{c} 의 모양이 비슷한 이름", text, UNSEEN, NOBODY)
            s.save_decision(relations={f"same_labels:{c}": {"columns": [c], "text": f"{c}: {text}", "warn": True}})
        s.save_decision(unknowns={"same_labels": f"모양이 비슷한 이름이 서로 같은 것인지({', '.join(looks)})"})
        return True
    same = [pairs[int(i)] for i in a["value"] or [] if str(i).isdigit() and int(i) < len(pairs)]
    s.save_decision(same_labels={"pairs": [{"column": c, "names": [x["a"], x["b"]]} for c, x in same]})
    for c, x in pairs:
        text = "같은 것을 다르게 적음. 2단계에 알림" if (c, x) in same else "서로 다른 것"
        s.add_check(f"{c}: {x['a']} / {x['b']}", text, OK, PERSON)
    for c in dict.fromkeys(c for c, _ in same):
        names = ", ".join(f"{x['a']} / {x['b']}" for k, x in same if k == c)
        text = f"{c}: {names} 은(는) 같은 것을 다르게 적은 것. 따로 세면 줄 수가 갈라짐"
        s.save_decision(relations={f"same_labels:{c}": {"columns": [c], "text": text, "warn": True}})
    return True


def _make_blank_chart(
    s: SubstepWork, df: Any, column: str, links: dict[str, Any], hidden: dict[str, str]
) -> dict[str, Any] | None:
    """빈칸이 다른 열의 한 값과 꼭 맞아떨어지면 그 열의 값마다 빈 줄을 견주어 보인다."""
    other = next((d for d, _ in links[column]["when"] if d not in hidden), None)
    if other:
        return charts.make_blank_share_chart(df, column, other, s.show_value(other))
    n = links[column]["rows"]
    return charts.make_split_chart(f"'{column}' 이 빈 줄", "줄", [("빈 줄", n, "b"), ("적힌 줄", len(df) - n, "off")])


def _write_link(group: list[str], links: dict[str, Any], hidden: dict[str, str]) -> str:
    k = links[group[0]]
    parts = [
        f"빈 줄은 모두 '{d}' 이(가) {'가린 값' if d in hidden else v} 인 줄이고, 그런 줄은 모두 비어 있습니다."
        for d, v in k["when"]
    ]
    for d, some, *_ in k.get("kinds") or []:
        what = "가린 값 몇 가지" if d in hidden else ", ".join(map(str, some[:6]))
        parts.append(f"'{d}' 이(가) {what} 인 줄만 거의 모두 비어 있습니다.")
    if len(group) > 1:
        parts.append(f"{', '.join(group[:4])} 은(는) 같은 줄에서 함께 비어 있습니다.")
    return " ".join(parts) or "다른 열과 꼭 맞아떨어지는 곳은 없습니다."
