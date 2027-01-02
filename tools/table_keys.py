"""두 표를 이을 열쇠(번호 열)를 찾고, 적는 법이 다른 번호를 견준다."""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from itertools import combinations
from typing import Any

import pandas as pd

_DATE = re.compile(r"(?:19|20)\d\d[-/.]\d{1,2}(?:[-/.]\d{1,2})?(?:[ T].*)?\Z|(?:19|20)\d\d(?:0[1-9]|1[0-2])\d\d\Z")


FORM = "form"  # 번호를 적은 형식만 달라 기호·대소문자를 빼고 견준다


_BORN_ON = re.compile(r"생년|생일|출생|birth|dob")


FEW_TWICE = 0.2  # 목록에서 두 번 넘게 적힌 번호가 이보다 많으면, 한 대상의 기록이 쌓인 표로 본다


def normalize_column_name(name: Any) -> str:
    """열 이름을 견줄 모양으로(띄어쓰기·밑줄·대소문자 무시)."""
    return re.sub(r"[\s_\-]+", "", str(name)).lower()


def key_texts(column: pd.Series) -> pd.Series:
    """이을 열의 값을 원본 글자로 견줄 모양으로. 빈 칸은 None. 엑셀이 숫자로 적은 123 은 '123'(앞자리 0 은 살린다)."""

    def one(v: Any) -> Any:
        if v is None or (isinstance(v, float) and v != v):
            return None
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        text = str(v).strip()
        return text or None

    codes, uniques = pd.factorize(column, use_na_sentinel=True)
    words = [one(u) for u in uniques] + [None]
    return pd.Series([words[c] for c in codes], index=column.index, dtype=object)


def key_label(key: Any) -> str:
    """이을 열의 이름. 두 열을 함께 보면 'a + b'."""
    return " + ".join(map(str, key)) if isinstance(key, list) else str(key)


def _no_lead(keys: pd.Series) -> pd.Series:
    """숫자로만 적은 번호에서 앞자리 0 을 뗀 모양."""
    return keys.str.replace(r"^0+(?=\d+\Z)", "", regex=True)


def find_unmatched_pile(ours: pd.Series, theirs: pd.Series) -> dict[str, Any] | None:
    """짝이 없는 줄이 거의 한 번호('M0000')에 몰렸으면 그 번호와, 그 줄을 빼고 센 짝의 비율."""
    left = ours[~ours.isin(set(theirs.dropna()))]
    counts = left.dropna().value_counts()
    if not len(counts) or counts.iloc[0] < 20 or counts.iloc[0] < 0.9 * len(left):
        return None
    rest = ours[ours != counts.index[0]]
    share = float(rest.isin(set(theirs.dropna())).mean()) if len(rest) else 0.0
    return {"value": str(counts.index[0]), "rows": int(counts.iloc[0]), "match": round(share, 4)}


def _lost_zeros(ours: pd.Series, theirs: pd.Series, matched: float) -> float | None:
    """앞자리 0 을 떼고 견주면 짝이 훨씬 많아지는지. 떼고도 서로 다른 번호가 하나로 겹치지 않을 때만."""
    a, b = ours.dropna(), theirs.dropna()
    if a.empty or b.empty or not (a.str.isdecimal().mean() > 0.95 and b.str.isdecimal().mean() > 0.95):
        return None
    x, y = _no_lead(a), _no_lead(b)
    if y.duplicated().any() or x.nunique() != a.nunique():
        return None
    share = float(x.isin(set(y)).sum() / len(ours))
    return share if share >= max(CLOSE, matched + 0.05) else None


def _bare_key(keys: pd.Series) -> pd.Series:
    """띄어쓰기·기호·대소문자를 뺀 번호(W-01 · w01 · 'W 01' 을 같게)."""
    return keys.str.replace(r"[\W_]+", "", regex=True).str.casefold()


def _other_form(ours: pd.Series, theirs: pd.Series, matched: float) -> float | None:
    """기호와 대소문자를 빼고 견주면 짝이 훨씬 많아지는지. 서로 다른 번호가 하나로 겹치지 않을 때만."""
    a, b = ours.dropna(), theirs.dropna()
    x, y = _bare_key(a), _bare_key(b)
    if a.empty or b.empty or (x == "").any() or y.duplicated().any():
        return None
    # 한 표 안에서도 'P-07' 과 'P07' 로 섞어 적는다. 숫자와 숫자 사이의 기호(1-12 동호, 1.5)나 앞의 -는 뜻이 있어,
    # 기호 없이 적은 번호(112)와 함께 있으면 같은 번호로 보지 않는다
    forms = pd.concat([a, b]).str.strip().str.casefold().drop_duplicates()
    marked = forms.str.contains(r"[\W_]", regex=True)
    if _bare_key(forms[marked]).duplicated().any():
        return None
    apart = forms.str.contains(r"(?:^|\d)[\W_]+\d", regex=True)
    twice = _bare_key(forms).duplicated(keep=False)
    mine = set(a.str.strip().str.casefold())
    if (apart & twice).any() and (x.nunique() != len(mine) or (~marked[forms.isin(mine)]).any()):
        return None
    share = float(x.isin(set(y)).sum() / len(ours))
    return share if share >= max(CLOSE, matched + 0.05) else None


def keys_of(df: pd.DataFrame, key: Any, zeros: bool | str = False) -> pd.Series:
    """이을 값. 두 열을 함께 보면 두 값을 묶은 글이고, 하나라도 비면 빈 값이다. zeros: 앞자리 0 이나 형식을 뺀다."""
    if zeros == FORM:
        return _bare_key(keys_of(df, key))
    if zeros:
        return _no_lead(keys_of(df, key))
    if not isinstance(key, list):
        return key_texts(df[key])
    parts = [key_texts(df[k]) for k in key]
    out = parts[0].astype(object)
    for x in parts[1:]:
        out = (out + "\x1f" + x).where(out.notna() & x.notna(), None)
    return out


def has_dates(raw: pd.DataFrame) -> bool:
    """날짜로 보이는 열이 있나(이름이나 값). 없으면 그 표의 값이 언제 적힌 것인지 알 수 없다."""
    for c in raw.columns:
        if re.search(r"(?i)날짜|일자|일시|date|time|월$|연도|year", str(c)):
            return True
        if holds_dates(raw[c]):
            return True
    return False


def holds_dates(column: pd.Series) -> bool:
    """값이 날짜로 적힌 열인가."""
    s = column.dropna().head(200)
    if len(s) and pd.api.types.is_datetime64_any_dtype(s):
        return True
    texts = s.astype(str).str.strip()
    return bool(len(texts) and texts.str.match(_DATE).mean() >= 0.8)


def is_empty_value(v: Any) -> bool:
    return v is None or (isinstance(v, float) and v != v) or str(v).strip() == ""


def clean_rows(raw: pd.DataFrame, drop_rows: Callable[[pd.DataFrame], list[int]] | None) -> pd.DataFrame:
    """붙는 표에서 빈 줄과 합계·설명 줄을 뺀다(잇기 전에, 그리고 이을 수 있는지 볼 때 똑같이)."""
    left = raw
    for i in range(raw.shape[1]):  # 앞 열이 빈 줄만 다음 열을 본다
        left = left.loc[left.iloc[:, i].map(is_empty_value).to_numpy(dtype=bool)]
    out = raw.loc[~raw.index.isin(left.index)].reset_index(drop=True)
    gone = drop_rows(out) if drop_rows else []
    return out.drop(index=gone, errors="ignore").reset_index(drop=True)


def row_numbers(keys: pd.Series) -> bool:
    """0 이나 1 부터 차례로 매긴 번호인가 — 행 번호일 수 있다."""
    filled = keys.dropna()
    digits = filled[filled.str.fullmatch(r"\d{1,9}")]
    if not len(digits) or len(filled) - len(digits) > max(3, 0.01 * len(filled)):  # 합계·소계 몇 줄은 봐준다
        return False
    nums = digits.astype(int)
    return nums.is_unique and nums.min() in (0, 1) and nums.max() - nums.min() + 1 == len(nums)


ENOUGH_KEYS = 20  # 이름이 다른 열은 이만큼 다른 값이 맞아야 이을 열 후보로 본다


CLOSE = 0.5  # 이름이 다른 열은 기준 표 줄의 절반 이상이 짝을 찾아야 후보로 본다


def _is_running_number(keys: pd.Series) -> bool:
    """겹치지 않고 하나씩 커지는 숫자인가(1001, 1002 …) — 다른 표의 번호와 우연히 겹친다."""
    filled = keys.dropna()
    if not filled.str.fullmatch(r"\d{1,15}").all() or not filled.is_unique or not len(filled):
        return False
    nums = filled.astype("int64")
    return int(nums.max() - nums.min()) + 1 == len(nums)


def _by_values(base: pd.DataFrame, clean: pd.DataFrame) -> dict[str, Any] | None:
    """이름은 다르지만 값이 맞는 열(customer_id 와 고객번호). 후보만 낸다 — 잇기는 사람이 확인한다.

    차례로 매긴 번호나 짧은 숫자는 우연히 겹치므로 보지 않는다. 기준 표의 줄 번호(1001, 1002 …)도 마찬가지다.
    """
    best: dict[str, Any] | None = None
    lefts = {}
    for c in base.columns:
        s = key_texts(base[c])
        if s.nunique() >= ENOUGH_KEYS and not _is_running_number(s):
            lefts[c] = s
    for d in clean.columns:
        right = key_texts(clean[d]).dropna()
        if len(right) < ENOUGH_KEYS or right.duplicated().any() or row_numbers(right):
            continue
        digits = bool(right.str.fullmatch(r"\d+").all())
        if (right.str.fullmatch(r"-?\d{1,3}(?:\.\d+)?")).mean() > 0.1:
            continue
        pool = set(right)
        for c, s in lefts.items():
            match = float(s.isin(pool).mean())
            if match >= CLOSE and s[s.isin(pool)].nunique() >= ENOUGH_KEYS and (not best or match > best["match"]):
                best = {"key": c, "other_key": d, "match": match, "by_values": True, "digits": digits}
    return best


_KEY_TAIL = re.compile(r"(.*?)(번호|코드|아이디|순번|id|no|code|key|num|number|nbr|idx|seq)")


def key_head(name: Any) -> str | None:
    """번호 열의 이름에서 무엇의 번호인지(통번호 → '통', customer_id → 'customer', 번호 → ''). 번호 열이 아니면 None."""
    m = _KEY_TAIL.fullmatch(normalize_column_name(name))
    return m.group(1) if m else None


def _points_to(head: str, part: str) -> bool:
    """번호 이름의 앞말이 그 표의 이름을 가리키나(통 → 통목록, customer → customers.csv, category → categories)."""
    for piece in part.split(" › "):
        name = normalize_column_name(re.sub(r"\.[A-Za-z0-9]+$", "", piece))
        begins = len(os.path.commonprefix([head, name]))
        if begins >= 0.75 * len(head) or len(head) >= 2 and head in name or len(name) >= 3 and head.startswith(name):
            return True
    return False


_LIST_WORD = re.compile(r"(?:s|es|ies|y|목록|표|정보|명단|명부|대장|마스터|기본|list|info|master|table|data|csv|\d)*")


def _is_list_of(head: str, part: str) -> bool:
    """그 표가 앞말이 가리키는 것의 목록인가. customers 는 맞고, customer_reviews 는 고객이 아니라 리뷰의 목록이다."""
    for piece in part.split(" › "):
        name = normalize_column_name(re.sub(r"\.[A-Za-z0-9]+$", "", piece))
        begins = os.path.commonprefix([head, name])
        if len(begins) >= 0.75 * len(head) and _LIST_WORD.fullmatch(name[len(begins) :]):
            return True
    return False


def _by_name(base: pd.DataFrame, base_name: str, clean: pd.DataFrame, part: str) -> dict[str, Any] | None:
    """한 표의 '○○번호' 가 다른 표 '○○' 의 '번호' 를 가리키는 두 열. 이름이 가리키고 값도 맞을 때만.

    두 표에 모두 '번호' 가 있으면 저마다 매긴 번호라, 이름이 같은 그 열보다 가리키는 열이 맞다.
    다만 가리키는 열과 이름이 같은 열이 저쪽에도 있으면, 저쪽의 '번호' 는 그 표의 줄 번호다.
    """
    mine, yours = {normalize_column_name(c) for c in base.columns}, {normalize_column_name(d) for d in clean.columns}
    ours = {c: h for c in base.columns if (h := key_head(c)) is not None}
    theirs = {d: h for d in clean.columns if (h := key_head(d)) is not None}
    pairs = [
        (c, d, _is_list_of(h, part))
        for c, h in ours.items()
        for d, g in theirs.items()
        if h and not g and normalize_column_name(c) not in yours and _points_to(h, part)
    ]
    if base_name:
        pairs += [
            (c, d, _is_list_of(g, base_name))
            for c, h in ours.items()
            for d, g in theirs.items()
            if g and not h and normalize_column_name(d) not in mine and _points_to(g, base_name)
        ]
    best: dict[str, Any] | None = None
    for c, d, listed in pairs:
        left, right = key_texts(base[c]), key_texts(clean[d])
        a, b = left.dropna(), right.dropna()
        if a.empty or b.empty:
            continue
        match, back = float(left.isin(set(b)).mean()), float(b.isin(set(a)).mean())
        if max(match, back) < CLOSE:
            continue
        kind = "join" if not b.duplicated().any() else "many" if a.duplicated().any() else "child"
        if not best or (kind == "join", match) > (best["kind"] == "join", best["match"]):
            best = {"kind": kind, "key": c, "other_key": d, "match": match, "by_values": True, "named": True,
                    "loose": not listed}  # fmt: skip
    return best


def numbers_overlap(base: pd.DataFrame, clean: pd.DataFrame) -> tuple[str, str] | None:
    """이름은 서로를 가리키지 않지만 값이 겹치는 번호 열 한 쌍 — 잇지 않고, 있다는 것만 알린다."""
    for c in base.columns:
        for d in clean.columns:
            if key_head(c) is None or key_head(d) is None:
                continue
            right = key_texts(clean[d]).dropna()
            if len(right) and not right.duplicated().any() and key_texts(base[c]).isin(set(right)).mean() >= CLOSE:
                return str(c), str(d)
    return None


def _two_keys(base: pd.DataFrame, clean: pd.DataFrame, same: list[tuple[str, str]]) -> dict[str, Any] | None:
    """한 열로는 겹치지만 두 열을 함께 보면 하나로 정해지는 표(날짜와 지점마다 한 줄인 날씨)."""
    best: dict[str, Any] | None = None
    for n, most, enough in ((2, 8, 0.0), (3, 5, CLOSE)):  # 세 열은 우연히 하나로 정해지기 쉬워, 절반은 맞아야 한다
        for some in combinations(same[:most], n):
            ours, theirs = [a for a, _ in some], [x for _, x in some]
            right = keys_of(clean, theirs).dropna()
            if not len(right) or right.duplicated().any():
                continue
            match = float(keys_of(base, ours).isin(set(right)).mean())
            if match > enough and (not best or match > best["match"]):
                best = {"key": ours, "other_key": theirs, "match": match}
        if best:
            break
    return best


def _convert_to_times(column: pd.Series) -> pd.Series:
    text = column.where(~column.map(is_empty_value))
    return pd.to_datetime(text, errors="coerce", format="mixed", utc=True).dt.tz_localize(None).astype("datetime64[ns]")


def period_rows(base: pd.DataFrame, rows: pd.DataFrame, key: str, other_key: str, how: dict[str, Any]) -> pd.Series:
    """기준 표의 줄마다, 그 날짜가 든 기간의 줄이 rows 의 몇 번째인지. 없으면 빈 값."""
    start = _convert_to_times(rows[how["start"]])
    end = _convert_to_times(rows[how["end"]]) if how["end"] else None
    when = _convert_to_times(base[how["date"]])
    if (start.dropna() == start.dropna().dt.normalize()).all():  # 날짜로만 적은 기간이면 시각은 보지 않는다
        when = when.dt.normalize()
    right = pd.DataFrame({"k": key_texts(rows[other_key]).to_numpy(), "t": start.to_numpy(), "at": range(len(rows))})
    left = pd.DataFrame({"k": key_texts(base[key]).to_numpy(), "t": when.to_numpy(), "row": range(len(base))})
    left, right = (x.dropna(subset=["k", "t"]).sort_values("t", kind="stable") for x in (left, right))
    if left.empty or right.empty:
        return pd.Series(float("nan"), index=base.index)
    met = pd.merge_asof(left, right, on="t", by="k").set_index("row")["at"].reindex(range(len(base)))
    if end is not None:  # 끝난 날이 비면 아직 이어지는 기간이다
        last = met.map(dict(enumerate(end)))
        met = met.where(~(last < when.to_numpy()))
    return met.set_axis(base.index)


def _by_period(base: pd.DataFrame, clean: pd.DataFrame, same: list[tuple[str, str]]) -> dict[str, Any] | None:
    """같은 번호가 기간마다 한 줄씩 적힌 표(품목마다 시작일~끝일과 그때의 단가). 날짜가 든 기간의 줄을 찾는다.

    기간이 서로 겹치면 어느 줄인지 정할 수 없으므로 잇지 않는다. 시작일만 있으면 기록이 쌓인 표일 수도 있어,
    기준 표의 거의 모든 줄보다 앞선 줄이 있을 때만 내놓는다.
    """
    theirs = [c for c in clean.columns if holds_dates(clean[c])]
    ours = [c for c in base.columns if holds_dates(base[c])]
    if not theirs or not ours:
        return None
    when = {c: _convert_to_times(clean[c]) for c in theirs}
    ours.sort(key=lambda c: _convert_to_times(base[c]).median())  # 날짜 열이 여럿이면 가장 먼저 일어난 때
    best: dict[str, Any] | None = None
    for k, other in same[:8]:
        keys = key_texts(clean[other])
        spans = [(a, b) for a in theirs for b in theirs if a != b and other not in (a, b)]
        spans = [(a, b) for a, b in spans if _has_separate_periods(keys, when[a], when[b])]
        # 끝나는 날도 적혀 있는데 기간이 겹치면, 시작일만 보고 고르지 않는다
        spans += [
            (a, None) for a in theirs if len(theirs) == 1 and a != other and _has_separate_periods(keys, when[a], None)
        ]
        for start, end in spans:
            for date in [d for d in ours if d != k][:3]:
                how = {"start": start, "end": end, "date": date}
                match = float(period_rows(base, clean, k, other, how).notna().mean())
                if match >= (CLOSE if end else 0.98) and (not best or match > best["match"] + 0.02):
                    best = {"key": k, "other_key": other, "match": match, "period": how}
    return best


def _has_separate_periods(keys: pd.Series, start: pd.Series, end: pd.Series | None) -> bool:
    """번호마다 기간이 서로 겹치지 않는가."""
    spans = pd.DataFrame({"k": keys, "a": start, "b": start if end is None else end}).dropna(subset=["k"])
    if (
        spans["a"].isna().any()
        or (spans["b"] < spans["a"]).any()
        or end is not None
        and (spans["a"] == spans["b"]).all()
    ):
        return False
    spans = spans.sort_values(["k", "a"], kind="stable")
    after = spans.groupby("k")["a"].shift(-1)
    if (after == spans["a"]).any():
        return False
    return end is None or not (after.notna() & (spans["b"].isna() | (spans["b"] > after))).any()


def find_best_key(
    raw: pd.DataFrame,
    drop_rows: Callable[[pd.DataFrame], list[int]] | None,
    base: pd.DataFrame,
    base_name: str,
    part: str,
    same: Any,
    names: list[str],
    theirs: Any,
    best: dict[str, Any] | None,
) -> tuple[Any, Any, pd.DataFrame, Any, dict[str, Any] | None]:
    """두 표를 이을 열쇠를 찾는다. 이을 수 없으면 왜인지 가를 열(한 대상에 여러 줄, 서로 여러 줄)을 준다."""
    child = many = None
    shared: list[tuple[str, str]] = []
    clean = clean_rows(raw, drop_rows)
    named = _by_name(base, base_name, clean, part)
    for k in sorted(same):
        if named and key_head(k) == "":  # 저마다 매긴 '번호' 끼리 — 가리키는 열이 따로 있다
            continue
        left, right = key_texts(base[names[k]]), key_texts(clean[theirs[k]])
        filled = right.dropna()
        if not len(filled) or not left.notna().any():
            continue
        shared.append((names[k], theirs[k]))
        unique_right = not filled.duplicated().any()
        matched = float(left.isin(set(filled)).mean())  # 열쇠가 빈 행도 분모에 — 그 행은 짝이 없다
        if unique_right:  # 두 번 적힌 이름보다 한 번씩만 적힌 번호가 먼저다. 이름이 같은 다른 사람일 수 있다
            if best is None or matched > best["match"] or best.get("twice") and matched >= CLOSE:
                added = [c for c in raw.columns if normalize_column_name(c) != k]
                best = {"key": names[k], "other_key": theirs[k], "match": matched, "added": added}
            continue
        single = once_per_key(clean, theirs[k])
        again = left.dropna().duplicated().any()
        if single and (again or single[1]["by"] is None):  # 한 대상의 기록이 쌓인 표를 목록으로 보지 않는다
            if best is None or matched > best["match"] and (best.get("twice") or best["match"] < CLOSE):
                added = [c for c in raw.columns if normalize_column_name(c) != k]
                best = {"key": names[k], "other_key": theirs[k], "match": matched, "added": added,
                        "twice": single[1]}  # fmt: skip
        elif not again:
            child = child or names[k]
        else:
            many = many or names[k]
    if named and not (best and best["match"] >= named["match"]):
        best = child = many = None
        if named["kind"] == "join":
            best = {**named, "added": [c for c in raw.columns if c != named["other_key"]]}
        elif named["kind"] == "child":
            child = named["key"]
        else:
            many = named["key"]
    else:
        named = None
    if not named and not (best and best["match"] > 0) and many and (two := _two_keys(base, clean, shared)):
        best = {**two, "added": [c for c in raw.columns if c not in two["other_key"]]}
    if many and not (best and best["match"] > 0):
        pairs = [(named["key"], named["other_key"])] if named else shared
        if period := _by_period(base, clean, pairs):
            gone = {period["other_key"], period["period"]["start"], period["period"]["end"]}
            best = {**period, "added": [c for c in raw.columns if c not in gone]}
    if not (best and best["match"] > 0) and not child and not many:
        if found := _by_values(base, clean):
            best = {**found, "added": [c for c in raw.columns if c != found["other_key"]]}
    if best and not isinstance(best["key"], list) and not best.get("period"):
        ours_, theirs_ = key_texts(base[best["key"]]), key_texts(clean[best["other_key"]])
        if share := _lost_zeros(ours_, theirs_, best["match"]):
            best.update(match=share, zeros=True)
        elif share := _other_form(ours_, theirs_, best["match"]):
            best.update(match=share, zeros=FORM)
    return child, many, clean, named, best


def once_per_key(rows: pd.DataFrame, key: str) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    """번호 몇 개만 두 번 넘게 적힌 목록을 번호마다 한 줄로 볼 수 있는지. (한 줄씩만 남긴 표, 까닭) | None.

    모든 칸이 같은 줄이면 하나만 본다. 값이 다르면, 날짜 열이 어느 줄이 나중인지 말해 줄 때만 나중 줄을 본다.
    """
    keys = key_texts(rows[key])
    twice = keys.notna() & keys.duplicated(keep=False)
    names = list(dict.fromkeys(keys[twice]))
    if not names or len(names) > FEW_TWICE * keys.nunique():
        return None
    how: dict[str, Any] = {"keys": names, "by": None}
    same = rows.astype(str).duplicated()
    if not key_texts(rows.loc[~same, key]).dropna().duplicated().any():
        return rows[~same].reset_index(drop=True), how
    others = [c for c in rows.columns if c != key and key_head(c) is not None and not holds_dates(rows[c])]
    if key_head(key) is None and any(rows[c].notna().all() and key_texts(rows[c]).is_unique for c in others):
        return None  # 줄마다 다른 번호가 따로 있다. 이름만 같은 서로 다른 것일 수 있다
    orders = {}
    for c in rows.columns:
        if (
            c == key or _BORN_ON.search(normalize_column_name(c)) or not holds_dates(rows[c])
        ):  # 태어난 날은 언제 적은 줄인지 말하지 않는다
            continue
        when = pd.to_datetime(rows[c].where(~rows[c].map(is_empty_value)), errors="coerce", format="mixed", utc=True)
        some = pd.DataFrame({"k": keys, "t": when})[twice & ~same]
        if some["t"].isna().any() or some.duplicated().any():
            continue
        orders[c] = frozenset(some.groupby("k")["t"].idxmax())
    if not orders or len(set(orders.values())) > 1:  # 날짜가 없거나, 날짜 열마다 가리키는 줄이 다르다
        return None
    how["by"], keep = next(iter(orders.items()))
    return rows[~twice | rows.index.isin(keep)].reset_index(drop=True), how


def told_twice(rows: pd.DataFrame, key: str) -> str:
    """두 번 넘게 적힌 번호와, 그 줄끼리 다른 값 하나를 글로."""
    keys = key_texts(rows[key])
    names = list(dict.fromkeys(keys[keys.notna() & keys.duplicated()]))
    if not names or len(names) > FEW_TWICE * keys.nunique():
        return ""
    shown = ", ".join(names[:5]) + (f" 외 {len(names) - 5}개" if len(names) > 5 else "")
    text = f"'{key}' {shown} 이(가) 두 번 넘게 적혀 있습니다."
    lines = rows[keys == names[0]]
    differ = [c for c in rows.columns if c != key and lines[c].astype(str).nunique() > 1]
    if differ:
        shown = " / ".join(", ".join(f"{c}={str(r[c])[:20]}" for c in differ[:3]) for _, r in lines.head(3).iterrows())
        text += f" 예: {names[0]} 의 두 줄은 {shown}."
    return text
