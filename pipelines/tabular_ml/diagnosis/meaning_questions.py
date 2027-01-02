"""이름만으로는 무슨 값인지 알 수 없는 열의 뜻을 사람에게 묻는다.

뜻을 알면 '나이인데 300', '결과가 나온 뒤에 적는 값'처럼 숫자만 보아서는 모르는 것을 찾을 수 있다.
모르면 비워 두면 된다 — 그때는 값만 보고 진단한다.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

import pandas as pd

from ada.security.pii_masking import mask_text, pii_kind
from pipelines.tabular_ml.diagnosis.column_checks import is_date, is_number
from pipelines.tabular_ml.diagnosis.column_names import (
    clean_meaning,
    find_nameless,
    get_readable_name,
    remove_explanation,
)
from pipelines.tabular_ml.diagnosis.diagnosis_report import NAMES, UNKNOWN, DiagnosisReport, join_names

MANY_NAMELESS = 30  # 이보다 많으면 하나씩 적게 하지 않고, 이름을 고쳐 올릴지 한 번만 묻는다
ABOUT_DATA, LONGEST_ABOUT = "about_data", 300
MAX_UNSURE = 12  # AI 가 뜻을 모르겠다고 한 열은 이만큼까지만 묻는다 — 하나씩 적어야 한다
MAX_CONFIRM = 30  # 짐작이 맞는지 묻는 열의 수 — '모두 맞습니다' 한 번으로 답할 수 있다
_PREFIX = "meaning:"
_NUMBERED = re.compile(r"(?:제\s*)?\d+\s*번째?\s*(?:의\s*)?|첫\s*번째\s*|(?<=질문)\s*\d+|(?<=문항)\s*\d+")
# 개인정보에서 뽑아냈지만 누구인지는 말하지 않는 값 — '고객 이름 길이', '거주지 주소의 시도'
_ONLY_PART = re.compile(r"(?:길이|글자 ?수|시 ?도|시군구|광역시|도시|국가|나라|구역|권역|도메인|유무|개수)$")
_WHO = (  # 그 자체로 사람을 가리키는 말
    r"고객|환자|회원|직원|사원|학생|교사|보호자|의사|설계사|판매원|기사|예금주|선수|강사|승객|사람|본인|소유주|주인|저자|배우|감독"
    r"|매니저|지점장|점장|팀장|부장|회장|변호사|회계사|세무사|약사|상담원|은행원|대리인|개인|성도|주민|손님|임차인|임대인|선생|사장|부모|아이|자녀|아버지|어머니|간호사|교수|원장|점주|후보|조사원|친구|세대주|가족"
    r"|(?:담당|신청|작성|대표|계약|수령|수취|예약|상담|사용|이용|구매|운전|피보험|가입|참가|응답|근로|책임|관리|보호|배우)[자인]"
)
_WHO_EN = (
    r"customer|client|member|patient|employee|person|people|student|teacher|user|guest|owner|contact|doctor|nurse|driver"
    r"|passenger|player|author|manager|agent|buyer|seller|parent|child|staff|worker"
)
_WHAT = (  # 이름이 있어도 사람이 아닌 것
    r"상품|제품|품목|물건|회사|고객사|거래처|업체|기업|기관|단체|학교|학과|부서|지점|매장|가게|점포|브랜드|모델|설비|장비|기계|기기"
    r"|부품|재료|파일|도시|지역|국가|나라|건물|과목|강의|질병|질환|약품|품종|동물|식물|호텔|영화|노래|게임|프로젝트|서비스|사이트"
    r"|서버|변수|항목|은행|병원|카드|보험|메뉴|음식|차종|요금제|등급|행사|팀|공정|라인|색상|상태|종목|종류|직업|직무|직급|노선|단계|유형|(?:^|\s)(?:역|병|약|색|책|열|품|곡|지|과)"
)
_WHAT_EN = (
    r"product|item|goods|company|firm|brand|city|country|region|state|file|model|store|shop|school|department|team|project"
    r"|service|site|server|machine|device|part|drug|disease|species|colou?r|hotel|movie|book|song|game|variable|column|bank"
    r"|hospital|street|building|station|menu|food|car"
)
_NAME = r"(?:이름|성명|성함|명(?:$|\s))"
_PERSON_NAME = re.compile(  # '이름' 바로 앞의 말이 사람이다. 사이에 다른 말이 끼면(고객 등급 이름) 확실하지 않다
    rf"(?i)(?:{_WHO})(?:님|들)?(?:의)?\s*{_NAME}|\b(?:{_WHO_EN})(?:'?s)?\s?(?:(?:full|first|last)\s)?names?\b"
    rf"|\bnames? of (?:the |a |an |all )?(?:{_WHO_EN})s?\b|^성명|^성함|실명|이름과 ?성|성과 ?이름|surname"
    r"|\b(?:full|first|last|family|given|maiden) ?names?\b"
)
_THING_NAME = re.compile(
    rf"(?i)(?:{_WHAT})(?:의)?\s*{_NAME}|\b(?:{_WHAT_EN})s?(?:'s)? ?names?\b"
    rf"|\bnames? of (?:the |a |an |all )?(?:{_WHAT_EN})s?\b"
)
_ANY_NAME = re.compile(
    r"(?i)이름(?! ?길이)|성명|성함|닉네임|별명|^성$|\b(?:nick)?names?\b"
    r"|[가-힣]{2}(?<![설투증발생수조문분])명(?:$|\s)"
)
_LIKE_A_NAME = re.compile(r"^(?:[가-힣]{2,4}|[A-Z][a-z'.\-]*(?: [A-Z][a-z'.\-]*){0,3})$")
_ENDS_WITH_PERSON = re.compile(rf"(?i)(?:{_WHO})(?:님)?$|\b(?:{_WHO_EN})s?$|\bin charge$|누구|누군지")

_STREET = re.compile(  # 12 Baker Street · 7 Elm Rd, Leeds · Hauptstraße 5
    r"(?i)^\s*\d+\w?[\s,].*\b(?:street|st|road|rd|avenue|ave|lane|ln|drive|dr|boulevard|blvd|court|ct|place|pl|square|sq"
    r"|way|highway|hwy|terrace|parkway|pkwy|broadway|rue)\b|(?:stra(?:ss|ß)e|str\.|weg|platz)\s*\d+"
    r"|^\s*(?:calle|via|rua|avenida|rue)\s.+\d"
)
_GIVEN_NAMES = frozenset(  # 여러 나라에서 흔한 이름. 사람 이름이 적힌 열이면 값 열에 셋은 여기에 든다
    (
        "james john robert michael william david richard joseph thomas charles christopher daniel matthew "
        "anthony mark donald steven paul andrew joshua kenneth kevin brian george edward ronald timothy jason "
        "jeffrey ryan jacob gary nicholas eric jonathan stephen larry justin scott brandon benjamin samuel "
        "gregory frank alexander raymond patrick jack dennis jerry tyler aaron jose henry adam peter nathan "
        "arthur harry fred albert walter oliver leo lucas noah liam ethan simon martin hans karl carl luis "
        "juan carlos miguel pedro antonio marco mario giovanni pierre jean ivan ahmed mohammed muhammad ali "
        "omar raj amit wei tom tim ben sam joe bob jim mike dave steve chris nick alex mary patricia jennifer "
        "linda elizabeth barbara susan jessica sarah karen lisa nancy betty margaret sandra ashley kimberly "
        "emily donna michelle carol amanda melissa deborah stephanie rebecca laura helen sharon cynthia "
        "kathleen amy angela shirley anna ruth brenda pamela nicole katherine samantha christine emma "
        "catherine virginia rachel janet maria heather diane julie joyce victoria kelly christina joan evelyn "
        "lauren judith olivia martha cheryl megan andrea hannah jacqueline ann jane alice julia sophia sofia "
        "isabella mia lena eva nina elena carmen ana lucia fatima priya mei kate sue annie ellen clara edith "
        "bertha agnes"
    ).split()
)


def get_person_meanings(answers: dict[str, Any], columns: Iterable[str]) -> dict[str, str]:
    """{열: 사람이 적은 뜻}. 다듬은 글만 담는다."""
    texts = {c: clean_meaning(answers.get(f"{_PREFIX}{c}")) for c in map(str, columns) if f"{_PREFIX}{c}" in answers}
    return {c: text for c, text in texts.items() if text}


def remove_group_number(meaning: str) -> str:
    """'1번 베어링 온도' → '베어링 온도'. 한 열을 보고 적은 뜻을 번호만 다른 묶음 전체에 쓰려고."""
    return _NUMBERED.sub("", meaning).strip() or meaning


def spread_group_meanings(
    answers: dict[str, Any], columns: Iterable[str], confirm: dict[str, dict[str, Any]] | None = None
) -> dict[str, str]:
    """{열: 사람이 적은 뜻}. 번호만 다른 묶음은 한 열의 답을 나머지 열에도 쓴다(따로 답한 열은 그 답을 쓴다)."""
    columns = [str(c) for c in columns]
    told = get_person_meanings(answers, columns)
    for c, k in (confirm or {}).items():
        source = next((m for m in [c, *(k.get("family") or [])] if m in told), None)
        for m in k.get("family") or [] if source else []:
            if m in columns and f"{_PREFIX}{m}" not in answers:
                told[m] = remove_group_number(told[source])
    return told


def write_guess_as_answer(known: dict[str, Any]) -> str:
    """AI 가 짐작한 뜻을 '맞습니다'를 눌렀을 때의 답 그대로. 짐작이 없으면 빈 글."""
    meaning, unit = str(known.get("base") or known.get("meaning") or ""), str(known.get("unit") or "")
    return clean_meaning(f"{meaning} ({unit})" if meaning and unit and unit not in meaning else meaning) or ""


def is_same_as_guess(known: dict[str, Any], text: Any) -> bool:
    """사람의 답이 AI 가 짐작한 뜻 그대로인지."""
    return bool(write_guess_as_answer(known)) and clean_meaning(text) in (
        write_guess_as_answer(known), clean_meaning(known.get("base") or known.get("meaning"))
    )  # fmt: skip


def ask_about_data(r: DiagnosisReport, guesses: list[str] | None = None) -> None:
    """무슨 자료인지 묻는다. 이름도 값도 실마리가 없을 때, 또는 AI 가 짐작했지만 열 이름이 뒷받침하지 않을 때.

    guesses: AI 가 짐작한 자료들 — 누르면 그 글이 답이 되는 보기로 보인다. 직접 적어도 된다.
    """
    guesses = [g for g in guesses or [] if g]
    why = (
        f"AI 는 '{guesses[0]}' 로 짐작했지만, 뜻이 분명하지 않은 열이 많아 확신할 수 없습니다. 무슨 자료인지에 따라 "
        "열의 뜻과 맞힐 값이 달라집니다. 맞는 것을 누르거나 직접 적어 주세요."
        if guesses
        else "열 이름과 값만으로는 무슨 자료인지 알 수 없습니다. 무엇을 모은 자료이고 무엇이 궁금한지 적어 주시면, "
        "그에 맞춰 다시 봅니다."
    )
    r.ask_question(
        ABOUT_DATA, "어떤 자료인가요?", why, [(g, g) for g in guesses],
        blocking=True, kind="text", unknown_ok="", phase=NAMES, longest=LONGEST_ABOUT,
        for_person="뜻이 분명하지 않은 열이 많아" if guesses else "이름과 값 어디에도 실마리가 없어",
    )  # fmt: skip


PUZZLED = "AI 도 조사해서 뜻을 알아내지 못한 열입니다. "


def ask_meanings(
    r: DiagnosisReport,
    df: pd.DataFrame,
    pii: dict[str, str],
    unsure: Iterable[str],
    hide: Iterable[str] = (),
    confirm: dict[str, dict[str, Any]] | None = None,
    private: Iterable[str] = (),
    alone: Iterable[str] = (),
) -> None:
    """이름이 뜻을 말해 주지 않는 열, AI 가 뜻을 모르는 열, AI 가 짐작했을 뿐인 열을 사람에게 묻는다.

    짐작이 있으면 먼저 보여 주고 '맞습니다'를 누르거나 다른 뜻을 적게 한다. AI 는 이 질문을 대신 닫지 못한다.
    hide: 뜻으로 보아 개인정보인 열 — 값을 보기로 보이지 않는다.
    confirm: 짐작을 확인받을 열 → {"guess": AI 가 짐작한 뜻, "family": 같은 답을 쓸 묶음의 열들}.
    private: 짐작대로면 개인정보인 열 — 수를 세지 않고 맨 먼저 묻는다.
    alone: 뜻이 틀리면 손해가 큰 열(맞힐 값·나중 값 의심) — 앞에 두고, '모두 맞습니다'에 넣지 않는다.
    """
    confirm, private = _find_askable_columns(df, confirm or {}, pii), list(private)
    guesses = {c: text for c, k in confirm.items() if (text := clean_meaning(k.get("guess")))}
    names = [str(c) for c in df.columns]
    # 묶음은 대표 열 하나로 묻는다 — 나머지 열을 또 묻지 않는다
    covered = {
        m for c, k in confirm.items() for m in k.get("family") or [] if m != c and f"{_PREFIX}{m}" not in r.answers
    }
    worth = {c for c in names if c not in pii and c not in covered and _is_worth_asking(df[c])}
    nameless = [c for c in find_nameless(names) if c in worth]
    answered = [c for c in names if f"{_PREFIX}{c}" in r.answers and c in worth]
    known = {*nameless, *answered}  # 이름을 모른다고 한 열을 AI 가 또 묻지 않는다
    if len(nameless) > MANY_NAMELESS:
        _ask_many(r, nameless)
        nameless = []
    room = MAX_UNSURE - len([c for c in answered if c not in nameless])  # 답할 때마다 새로 12개씩 나오지 않게 한다
    heavy = list(dict.fromkeys(alone))
    guesses = {**{c: guesses[c] for c in heavy if c in guesses}, **guesses}  # 물을 수 있는 수가 넘칠 때 먼저 묻는다
    first = [c for c in private if c in worth and c not in known]
    lost = [c for c in dict.fromkeys(unsure) if c in worth and c not in known and c not in guesses]
    doubt = [c for c in guesses if c in worth and c not in known and c not in first]
    seen = len([c for c in answered if c in guesses])
    room, more = max(0, room + seen), max(0, MAX_CONFIRM - seen)
    puzzled, over = [*first, *lost[:room], *doubt[:more]], [*lost[room:], *doubt[more:]]
    hidden = set(hide)
    order = list(dict.fromkeys([*nameless, *answered, *puzzled]))
    for c in sorted(order, key=lambda c: c not in private and c not in heavy):
        guess = guesses.get(c)
        looks = "개인정보일 수 있어 값을 보이지 않습니다." if c in hidden else _show_examples(df[c])
        if guess:
            title = f"'{c}' 은(는) 문맥상 '{guess}' 일 가능성이 높습니다. 맞습니까?"
            why = (
                "사용자님의 판단이 필요합니다. 맞으면 '맞습니다'를 누르고, 다른 뜻이 있으면 적어 주세요. "
                "모르면 비워 두세요."
            )
            family = confirm[c].get("family") or []
            also = f"이름이 같은 꼴인 {len(family)}개 열({join_names(family, 3)})에 함께 적용합니다. " if family else ""
            reason = f"문맥상 '{guess}' 일 가능성이 높습니다. 맞습니까? · {also}{looks}"
        else:
            title = f"'{c}' 은(는) 무엇을 적은 열인가요?"
            why = "뜻을 알면 있을 수 없는 값이나 나중에 적는 값을 찾아낼 수 있습니다. 모르면 비워 두세요."
            reason = f"{PUZZLED if c in puzzled else ''}{looks}"
        r.ask_question(
            f"{_PREFIX}{c}", title, why, [(guess, "맞습니다")] if guess else [],
            blocking=True, kind="text", unknown_ok="", phase=NAMES, group="meaning", column=c, reason=reason,
            for_person="뜻을 짐작했을 뿐이라" if guess else "이름과 값만으로는 뜻을 알 수 없어",
        )  # fmt: skip
        r.questions[-1]["alone"] = c in private or c in heavy
    left = [q["column"] for q in r.questions if q["group"] == "meaning" and q["answer"] == UNKNOWN]
    blank = [c for c in [*left, *over] if c not in guesses]
    guessed = [c for c in [*left, *over] if c in guesses and c not in private]
    if blank:
        r.assumptions.append(f"뜻을 모르는 열({join_names(blank)})은 이름으로 짐작하지 않고 값만 보고 진단했습니다.")
    if guessed:
        r.assumptions.append(f"뜻을 확인받지 못한 열({join_names(guessed)})은 AI 가 짐작한 뜻으로 보고 진단했습니다.")


def _find_askable_columns(
    df: pd.DataFrame, confirm: dict[str, dict[str, Any]], pii: dict[str, str]
) -> dict[str, dict[str, Any]]:
    """묶음의 대표가 물을 수 없는 열(행 번호처럼 센 값·개인정보)이면 물을 만한 다음 열로 바꾼다."""
    out = {}
    for c, k in confirm.items():
        members = [m for m in [c, *(k.get("family") or [])] if m in df.columns and m not in pii]
        out[next((m for m in members if _is_worth_asking(df[m])), c) if k.get("family") else c] = k
    return out


def find_named_thing(name: str) -> str | None:
    """사람이 적은 뜻(없으면 열 이름)이 무엇의 이름이라고 말하는지. 값의 모양은 보지 않는다.

    person(고객 이름) | thing(상품 이름) | unclear(그냥 '이름', '고객 등급 이름', '담당자') | None(이름이 아니다).
    """
    text = remove_explanation(get_readable_name(name)).replace("_", " ")
    person, thing = _PERSON_NAME.search(text), _THING_NAME.search(text)
    if person or thing:
        return "unclear" if person and thing else "person" if person else "thing"
    return "unclear" if _ANY_NAME.search(text) or _ENDS_WITH_PERSON.search(text) else None


def is_person_name(meaning: str) -> bool:
    """뜻이 사람을 가리킨다고 분명히 말하는지 — '고객 이름' · '담당자'."""
    return find_named_thing(meaning) == "person" or bool(_ENDS_WITH_PERSON.search(remove_explanation(meaning)))


def find_pii_by_meaning(df: pd.DataFrame, meanings: dict[str, str], pii: dict[str, str]) -> dict[str, str]:
    """사람이 적은 뜻('고객 이름')이나 열 이름('담당자')으로 알게 된 개인정보 열도 더한다. 찾은 것은 빼지 않는다."""
    out = dict(pii)
    for c in map(str, df.columns):
        if c in out or is_number(df[c]) and c not in meanings or is_date(df[c]):
            continue
        values = df[c].dropna().head(20_000).unique()[:500]
        kind, text = None, meanings.get(c)
        if text:
            joined = re.sub(r"\s+", "", text)  # '핸드폰 번호' → 핸드폰번호
            kind = pii_kind(text, values) or pii_kind(joined, values)
            if _ONLY_PART.search(text) and _is_harmless_value(df[c], values):
                if kind := pii_kind(c, values):  # 적어 준 뜻은 개인정보가 아니다 — 열 이름과 값의 모양만 본다
                    out[c] = kind
                continue
        # 사람이 적은 뜻이면 값의 모양을 보지 않고, 열 이름뿐이면 값도 이름처럼 생겼을 때만 의심한다
        if not kind and not is_number(df[c]) and _is_maybe_names(c, values, by_person=bool(text)):
            kind = "이름"
        if kind:
            out[c] = kind
    return out


def find_pii_by_guess(df: pd.DataFrame, guesses: dict[str, str], pii: dict[str, str]) -> dict[str, str]:
    """AI 가 짐작한 뜻대로라면 개인정보인 열. 사람이 뜻을 알려 줄 때까지 값을 가리고 분석에서 뺀다."""
    out = {}
    for c, guess in ((str(c), g) for c, g in guesses.items() if g):
        if c not in df.columns or c in pii or is_date(df[c]):
            continue
        values = df[c].dropna().head(20_000).unique()[:500]
        kind = pii_kind(guess, values)
        if _ONLY_PART.search(guess) and _is_harmless_value(df[c], values):
            kind = pii_kind("", values)  # 뜻은 개인정보가 아니다 — 값의 모양만 본다
        elif not kind and not is_number(df[c]) and len(values) > 2 and find_named_thing(guess) == "person":
            kind = "이름"  # '고객 이름' 이라고 짐작했다 — 값이 이름처럼 생겼는지는 보지 않는다
        if kind:
            out[c] = kind
    return out


def _is_harmless_value(s: pd.Series, values: Iterable[Any]) -> bool:
    """'주소의 시도'라는 말대로 짧은 값인지 — 실제로는 전체 주소나 이름이 적혀 있으면 아니다."""
    text = [str(v).strip() for v in values]
    if is_number(s) or not text or max(map(len, text)) <= 6:
        return True
    return sum(bool(re.search(r"[\s\d]", v)) for v in text) < 0.5 * len(text)


def is_backed_by_values(guess: str, kind: str, values: Iterable[Any]) -> bool:
    """개인정보라는 짐작을 값의 모양도 뒷받침하는지. 이름·주소는 뜻만으로도 짐작되므로 값을 따로 본다."""
    values = list(values)
    if kind not in ("이름", "주소"):
        return True
    return bool(pii_kind("고객 이름" if kind == "이름" else "", values)) or is_personal_looking(guess, kind, values)


def _is_maybe_names(column: str, values: Iterable[Any], *, by_person: bool) -> bool:
    what = find_named_thing(column)
    if what not in ("person", "unclear"):
        return False
    text = [str(v).strip() for v in values]
    if what == "unclear" and sum(bool(re.search(r"[+/&=]", v)) for v in text) >= 0.5 * max(1, len(text)):
        return False  # '코코넛유+올리브유' — 섞은 것의 이름이다
    if by_person and (what == "person" or _ANY_NAME.search(get_readable_name(column).replace("_", " "))):
        return True  # 이름이라고 적었으면 값의 모양을 보지 않는다
    if len(text) <= 2 or sum(bool(re.search(r"\d", v)) for v in text) >= 0.5 * len(text):
        return False  # '학생: 예/아니오'
    if what == "person":  # 열 이름이 사람 이름이라고 분명히 말한다(first_name·성명) — 소문자로 적었어도 이름이다
        return True
    return by_person or sum(bool(_LIKE_A_NAME.match(v)) for v in text) >= 0.6 * len(text)


def is_personal_looking(column: str, kind: str, values: Iterable[Any]) -> bool:
    """로마자로 적은 사람 이름이나 집 주소인지. 한글은 값의 모양으로 따로 가린다(``pii_kind``).

    흔한 이름(John Smith)이 많거나, 제목이 사람을 가리키고(담당자) 값도 이름처럼 생겼으면(Kevin) 사람 이름이다.
    """
    text = [str(v).strip() for v in values]
    if not text:
        return False
    if kind == "주소":
        return sum(bool(_STREET.search(v)) for v in text) >= 0.5 * len(text)
    if sum(not _GIVEN_NAMES.isdisjoint(re.findall(r"[a-z]+", v.lower())[:3]) for v in text) >= 0.3 * len(text):
        return True
    titled = _ENDS_WITH_PERSON.search(remove_explanation(get_readable_name(column)).replace("_", " "))
    return bool(titled) and sum(v.isascii() and bool(_LIKE_A_NAME.match(v)) for v in text) >= 0.6 * len(text)


def _ask_many(r: DiagnosisReport, nameless: list[str]) -> None:
    answer = r.ask_question(
        "nameless", f"열 {len(nameless)}개의 이름만으로는 무슨 값인지 알 수 없습니다. 어떻게 할까요?",
        f"{join_names(nameless)} 처럼 이름이 뜻을 말해 주지 않습니다. 이름에 뜻이 있으면 있을 수 없는 값이나 "
        "나중에 적는 값을 찾아낼 수 있습니다.",
        [("keep", "이름의 뜻을 모릅니다 — 값만 보고 진단합니다"),
         ("fix", "뜻을 압니다 — 열 이름을 고쳐 다시 올리겠습니다")],
        blocking=True, phase=NAMES, for_person="이름만으로는 뜻을 알 수 없어",
    )  # fmt: skip
    if answer == "fix":
        r.stop_analysis("열 이름을 무슨 값인지 알 수 있게 고쳐 다시 올려 주세요.")
    elif answer == "keep":
        r.assumptions.append(f"이름에 뜻이 없는 열 {len(nameless)}개는 값만 보고 진단했습니다.")


def _is_worth_asking(s: pd.Series) -> bool:
    """값이 두 가지 이상이고, 그저 0·1·2 … 로 센 행 번호가 아닌 열."""
    values = s.dropna()
    if values.nunique() < 2:
        return False
    return not (is_number(s) and len(values) == len(s) and (s.astype(float).diff().dropna() == 1).all())


def _show_examples(s: pd.Series) -> str:
    """무슨 값인지 떠올리게 할 보기. 개인정보가 섞여 있으면 가린다."""
    values = s.dropna()
    kinds = int(values.nunique())
    examples = ", ".join(mask_text(_format_value(v))[:24] for v in values.drop_duplicates().head(4))
    if is_number(s) and kinds > 4:
        return f"숫자 {_format_value(values.min())} ~ {_format_value(values.max())} · 예: {examples}"
    return f"{'날짜' if is_date(s) else '숫자' if is_number(s) else '글자'} {kinds:,}가지 · 예: {examples}"


def _format_value(v: Any) -> str:
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d")
    return f"{v:.6g}" if isinstance(v, float) else str(v)
