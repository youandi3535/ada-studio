"""글자로 적힌 열을 사람이 읽는 꼴로 읽어 보고, 그대로 쓰면 무엇을 잃는지 적는다. 값은 하나도 바꾸지 않는다.

읽는 꼴은 정해져 있다: 해가 없는 날짜, 달을 모르는 말로 적은 날짜, '3일 전',
이름=값 묶음, 이어 적은 값, 판 번호, 가린 수.
거의 모든 값이 그 꼴일 때만 말한다.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import is_date, is_number

MOSTLY = 0.95
_DAY_ONLY = re.compile(r"(\d{1,2})\s?(?:[-/.]|월)\s?(\d{1,2})\s?일?")
_MONTH_WORD = re.compile(
    r"(?i)(?:\d{1,2}[\s-]?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
    r"|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?[\s-]?\d{1,2})"
)
_AGO = re.compile(
    r"(?i)(?:약 ?)?\d+\s?(?:초|분|시간|일|주일?|개월|달|년|해)\s?(?:전|뒤|후)"
    r"|(?:그저께|그제|어제|오늘|내일|모레|방금|아까|지난 ?(?:주|달|해)|작년|재작년|올해)"
    r"|(?:an?|\d+)\s(?:second|minute|hour|day|week|month|year)s?\sago|yesterday|today|tomorrow|last\s(?:week|month|year)"
)
_PACK = re.compile(r"\s*([^=:;,|{}\"']{1,30})\s*[=:]\s*([^=;,|{}]{0,60})\s*")
_VERSION = re.compile(r"v?\d+(?:\.\d+){1,3}", re.I)
_HIDDEN = re.compile(r"\*+|[<≤]\s?\d+|\d+\s?(?:미만|이하)|[xX]{1,3}|(?:비공개|가림|suppressed|masked)", re.I)


def _get_texts(s: pd.Series) -> pd.Series:
    if is_date(s) or is_number(s):
        return pd.Series(dtype=object)
    v = s.dropna().astype(str).str.strip()
    return v[v != ""]


def _explain_missing_year(v: pd.Series) -> str:
    kinds = pd.Series(v.unique())
    if kinds.str.fullmatch(_MONTH_WORD).mean() >= MOSTLY and len(kinds) >= 8:
        return f"'{v.iloc[0]}' 처럼 달과 날만 있고 연도가 없음"
    parts = kinds.str.extract(rf"\A{_DAY_ONLY.pattern}\Z")
    if len(kinds) < 20 or parts.notna().all(axis=1).mean() < MOSTLY:
        return ""
    a, b = (parts[i].dropna().astype(int) for i in (0, 1))
    named = kinds.str.contains("월").mean() >= MOSTLY
    for first, second, how in ((a, b, "앞이 달, 뒤가 날"), (b, a, "앞이 날, 뒤가 달")):
        # 달은 1~12, 날은 1~31 을 고르게 채운다. 비율(3/5)이나 좌석(12-3)이 이 범위를 이렇게 채우는 일은 드물다
        if first.between(1, 12).all() and second.between(1, 31).all() and second.max() > 12:
            if second.nunique() >= 15 and first.nunique() >= 2:
                return f"'{v.iloc[0]}' 처럼 달과 날만 있고 연도가 없음" + ("" if named else f"({how})")
    return ""


def _is_turning_back(v: pd.Series) -> bool:
    """적힌 차례로 보아 달이 큰 데서 작은 데로 되돌아가는지 — 해가 바뀐 것이다."""
    parts = v.str.extract(rf"\A{_DAY_ONLY.pattern}\Z").dropna().astype(int)
    if len(parts) < 20:
        return False
    month = parts[0] if parts[0].max() <= 12 else parts[1]
    step = month.diff().dropna()
    return bool((step.abs() <= 1).mean() >= 0.95 and (step <= -10).any())


def explain_written_form(s: pd.Series) -> dict[str, Any] | None:
    """{"code", "name", "text", "warn"?} — 이름은 무엇에 대한 말인지, 글은 무엇이 걸리는지. 없으면 None."""
    v = _get_texts(s)
    if len(v) < 20:
        return None
    kinds = pd.Series(v.unique())
    if text := _explain_missing_year(v):
        text += ". 적힌 차례로 보면 해가 바뀌어 같은 날이 여러 해에 나옴" if _is_turning_back(v) else ""
        text += ". 어느 해인지 알 수 없어 날짜로 읽지 못했고, 앞뒤 차례와 기간을 가릴 수 없음"
        return {"code": "no_year", "name": "연도 없는 날짜", "text": text}
    if len(kinds) >= 3 and kinds.str.fullmatch(_AGO).mean() >= 0.9:
        text = (
            f"'{v.iloc[0]}' 처럼 적은 날을 기준으로 센 때임. 언제 적었는지 모르면 날짜로 바꿀 수 없고, "
            "줄마다 기준이 달라 같은 말이 서로 다른 날을 가리킴"
        )
        return {"code": "ago", "name": "기준이 있어야 하는 때", "text": text}
    if text := _explain_written_month(kinds):
        return {"code": "month_words", "name": "달을 글자로 적은 날짜", "text": text}
    if text := _explain_same_mix(v):
        return {"code": "same_mix", "name": "차례만 다른 같은 값", "text": text}
    if text := _explain_joined_pieces(v, kinds):
        return {"code": "pieces", "name": "한 칸에 이어 적은 값", "text": text, "warn": False}
    if text := _explain_packed_values(kinds):
        return {"code": "packed", "name": "한 칸에 묶은 정보", "text": text}
    if text := _explain_version_numbers(kinds):
        return {"code": "version", "name": "판 번호", "text": text}
    return _find_covered_numbers(v)


def _split_by_place(kinds: pd.Series, by: str) -> pd.DataFrame | None:
    """구분 기호로 나눈 자리마다 한 열. 거의 모든 값이 같은 수(2~4)로 나뉠 때만."""
    parts = kinds.str.split(by, regex=True)
    size = parts.str.len()
    most = int(size.mode().iloc[0])
    if not 2 <= most <= 4 or (size == most).mean() < MOSTLY:
        return None
    return pd.DataFrame(parts[size == most].tolist()).apply(lambda x: x.str.strip())


def _explain_written_month(kinds: pd.Series) -> str:
    """'20-kov-2023' — 날과 해 사이의 낱말이 열두 가지 안팎. 어느 말인지 몰라도 꼴로 달인 줄 안다."""
    if len(kinds) < 20 or (table := _split_by_place(kinds, r"[\s./,-]+")) is None or table.shape[1] != 3:
        return ""
    words = [c for c in table if table[c].str.fullmatch(r"[^\W\d_]{2,12}").mean() >= MOSTLY]
    if len(words) != 1 or not 2 <= table[words[0]].str.casefold().nunique() <= 14:
        return ""
    rest = [pd.to_numeric(table[c], errors="coerce") for c in table if c != words[0]]
    day = [x.between(1, 31).mean() >= MOSTLY and x.nunique() >= 10 for x in rest]
    year = [x.between(1900, 2100).mean() >= MOSTLY for x in rest]
    if not (day[0] and year[1] or day[1] and year[0]):
        return ""
    names = table[words[0]].str.casefold().drop_duplicates()
    return (
        f"'{kinds.iloc[0]}' 처럼 날과 해 사이에 달을 글자로 적은 날짜로 보임. 달을 적은 말 {len(names)}가지"
        f"({', '.join(names.head(4))} 등)가 몇 월인지 알아보지 못해 날짜로 읽지 못함. 앞뒤 차례와 기간을 가릴 수 없음"
    )


_MIXED = r"\s*[+/&,;|·]\s*"  # 차례에 뜻이 없는 구분. '서울-부산' 은 가는 쪽이 다르면 다른 것이다


def _explain_same_mix(v: pd.Series) -> str:
    """'가+나' 와 '나+가'. 낱낱이 되풀이해 나오는 낱말일 때만 섞음으로 본다."""
    count = v.value_counts()
    if not 3 <= len(count) <= 3000:
        return ""
    parts = pd.Series(count.index, index=count.index).str.split(_MIXED, regex=True)
    parts = parts[parts.str.len() >= 2]
    words = parts.explode()
    if len(parts) < 0.3 * len(count) or words.str.fullmatch(r"[\d.\s]*").mean() > 0.1 or words.nunique() > len(parts):
        return ""
    same = parts.map(lambda x: "+".join(sorted(x)))
    again = same[same.duplicated(keep=False)]
    if again.empty or count[again.index].groupby(again).min().sum() < 5:
        return ""
    one, other = again.index[again == again.iloc[0]][:2]
    return (
        f"'{one}'({count[one]:,}줄)와 '{other}'({count[other]:,}줄)처럼 적은 차례만 다른 값이 있음. 차례에 뜻이 없다면 "
        f"같은 것이라, {len(count)}가지로 보이지만 실제로는 {len(count) - len(again) + again.nunique()}가지임"
    )


def _explain_joined_pieces(v: pd.Series, kinds: pd.Series) -> str:
    """'어깨-전기-30' — 자리마다 다른 것을 몇 가지 값으로 적고, 그 값들이 서로 엇갈려 만난다."""
    if not 8 <= len(kinds) <= len(v) / 5:
        return ""
    for by in (r"\s*[-_]\s*", r"\s*[/|]\s*", r"\s*[,;·]\s*"):
        table = _split_by_place(kinds, by)
        if table is None:
            continue
        sets = [set(table[c]) for c in table]
        numbers = [table[c].str.fullmatch(r"[\d.]+").all() for c in table]
        apart = all(not a & b for i, a in enumerate(sets) for b in sets[:i])
        if not apart or all(numbers) or not all(2 <= len(x) <= 40 for x in sets):
            continue
        if len(kinds) < 1.5 * max(map(len, sets)):  # '서울-강남' 처럼 뒤쪽이 앞쪽을 정하는 이름이다
            continue
        shown = " / ".join(", ".join(sorted(x)[:3]) for x in sets)
        return (
            f"'{v.iloc[0]}' 처럼 서로 다른 {len(sets)}가지를 이어 적음(자리마다 {shown}). 통째로 보면 "
            f"{len(kinds)}가지 종류일 뿐이라, 나눠 봐야 무엇이 결과를 가르는지 보임"
        )
    return ""


def _explain_packed_values(kinds: pd.Series) -> str:
    cells = kinds.head(500).str.strip("{} ")
    split = cells.str.split(r"[;,|]\s*", regex=True)
    names: dict[str, int] = {}
    good = 0
    for cell in split:
        found = [m for piece in cell if piece and (m := _PACK.fullmatch(piece))]
        if len(found) >= 2 and len(found) == len([p for p in cell if p]):
            good += 1
            for m in found:
                names[m[1].strip(" \"'")] = names.get(m[1].strip(" \"'"), 0) + 1
    common = [k for k, n in names.items() if n >= 0.3 * max(1, good) and not k.isdigit()]
    if good < 0.9 * len(cells) or len(common) < 2:
        return ""
    return (
        f"'{kinds.iloc[0][:60]}' 처럼 이름=값 여러 개를 한 칸에 묶어 적음. 나누면 {len(common)}개 열"
        f"({', '.join(common[:4])})이 되고, 나누지 않으면 줄마다 다른 글자일 뿐이라 쓸 수 없음"
    )


def _explain_version_numbers(kinds: pd.Series) -> str:
    if not kinds.str.fullmatch(_VERSION).mean() >= MOSTLY or kinds.str.contains(r"(?:19|20)\d\d").mean() >= 0.5:
        return ""  # '2025.03.10' 은 날짜다
    ten = kinds[kinds.str.fullmatch(r"v?\d+(?:\.\d+)*\.\d*0", case=False)]
    if ten.empty or not (kinds == ten.iloc[0][:-1]).any() and kinds.str.count(r"\.").max() < 2:
        return ""
    one, other = ten.iloc[0], ten.iloc[0][:-1]
    return (
        f"'{one}' 처럼 점으로 나눈 판 번호임. 소수로 읽으면 '{one}' 과(와) '{other}' 이 같아지고 차례도 뒤바뀜. "
        "크기가 아니라 종류로 봐야 함"
    )


def _find_covered_numbers(v: pd.Series) -> dict[str, str] | None:
    """숫자 열인데 일부가 '*' · '<5' 로 적혔고 남은 수에는 그보다 작은 값이 없다 — 작은 수를 가린 것이다."""
    number = pd.to_numeric(v.str.replace(",", ""), errors="coerce")
    hidden = v[number.isna()]
    if not 5 <= len(hidden) <= 0.6 * len(v) or hidden.nunique() > 3 or not hidden.str.fullmatch(_HIDDEN).all():
        return None
    low = number.min()
    if number.min() < 2 or (number.dropna() % 1 != 0).any() or low > number.median():
        return None
    text = (
        f"{len(hidden):,}줄은 수 대신 '{hidden.iloc[0]}' 로 적혀 있고, 적힌 수는 모두 {low:g} 이상임. {low:g}보다 작은 "
        "수를 가린 것으로 보임. 빈칸으로 보고 빼거나 평균으로 채우면 작은 쪽이 실제보다 크게 보임"
    )
    return {"code": "covered", "name": "가린 작은 수", "text": text}
