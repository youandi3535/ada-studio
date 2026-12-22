"""열 이해와 품질 검사 — 실제 자료형, 역할, 숨은 문제."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.column_names import named_like
from pipelines.tabular_ml.diagnosis.date_spelling import short_years, spelled_months, without_zone

ID_NAME = re.compile(
    r"(?i:(?:^|[_\s-])(?:id|no|key|uuid|code|idx|index|row_?names?|row_?num(?:ber)?)$|번호$|아이디$|순번$|코드$|^사번$|^학번$|^군번$|[가-힣](?:id|no)$"
    r"|^(?:user|cust|customer|client|member|emp|employee|patient|student|acct|account|order|device)(?:id|no)$)"
    r"|[a-z](?:Id|ID|No|Key|Code)$"
)
ENTITY_NAME = re.compile(
    r"(?i:(?:^|[_\s-])(?:id|no|nbr|uuid)$|번호$|아이디$|^사번$|^학번$|^군번$|[가-힣](?:id|no)$"
    r"|^(?:user|cust|customer|client|member|emp|employee|patient|student|acct|account|device)(?:id|no)$"
    r"|(?:patient|customer|client|member|user|subject|student|employee|machine|device)[_\s-]?(?:num|number|code|key)$"
    r"|^(?:환자|고객|회원|사용자|학생|직원|작업자|설비|장비|기계|차량|patient|customer|user|subject|machine|device|vehicle)$)"
    r"|[a-z](?:Id|ID|No)$"
)
_YMD = re.compile(r"\d{4}\s?[-/.년]\s?\d{1,2}\s?[-/.월]\s?\d{1,2}일?(?:[ T].*)?\Z")
_YM = re.compile(r"\d{4}\s?[-/.]\s?\d{1,2}\Z|\d{4}년\s?\d{1,2}월\Z")
_DMY = re.compile(r"(\d{1,2})[-/.](\d{1,2})[-/.]\d{4}(?:\s.*)?\Z")
_NO_DAY = re.compile(r"(?:9999|0000|0001)\D")  # 9999-12-31·0000-00-00 — '없음'을 뜻하는 날짜라 빈 값으로 읽는다
_SHORT_YMD = re.compile(r"'?\d{2}\.\s?(?:0?[1-9]|1[0-2])\.\s?(?:0?[1-9]|[12]\d|3[01])\.?\Z")  # 24.01.15
# 숫자로 적은 날짜 — parse_dates 의 order 에 넣으면 그대로 날짜로 읽는다
NUMBER_DATES = {"unix_s": ("s", "1970-01-01"), "unix_ms": ("ms", "1970-01-01"), "excel": ("D", "1899-12-30")}


def is_number(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s.dtype) and not pd.api.types.is_bool_dtype(s.dtype)


def is_date(s: pd.Series) -> bool:
    return pd.api.types.is_datetime64_any_dtype(s.dtype)


def has_decimals(s: pd.Series) -> bool:
    if not is_number(s) or pd.api.types.is_integer_dtype(s.dtype):
        return False
    v = s.dropna()
    return bool((v.iloc[:1000] % 1 != 0).any()) or bool((v.iloc[1000:] % 1 != 0).any())  # 대개 앞부분에서 안다


def parse_dates(s: pd.Series, order: str | None = None) -> tuple[pd.Series | None, str | None]:
    """글자·정수 열을 날짜로 해석한다. (날짜 열 | None, 문제 | None).

    문제 = 'ambiguous'(월·일 순서를 모름) | 'mixed'(순서가 섞임) | 'zones'(여러 시간대를 하나로 맞춤).
    """
    values = s.dropna()
    if values.empty or is_date(s):
        return None, None
    if is_number(s):
        if order in NUMBER_DATES:
            unit, start = NUMBER_DATES[order]
            # 엑셀의 시·분은 소수라 초 아래가 조금 어긋난다
            return pd.to_datetime(s.astype(float), unit=unit, origin=start, errors="coerce").dt.round("s"), None
        if has_decimals(s):
            return None, None
        low, high = values.min(), values.max()
        months = 190001 <= low and high <= 210012  # 202401 처럼 연·월만 적은 숫자
        if not months and not (19000101 <= low and high <= 21001231):
            return None, None
        uniq = pd.Series(values.unique())
        whole = uniq.astype("int64").astype(str) + ("01" if months else "")
        parsed = pd.to_datetime(whole, format="%Y%m%d", errors="coerce")
        return (s.map(dict(zip(uniq, parsed, strict=False))), None) if parsed.notna().mean() >= 0.99 else (None, None)
    lookup_from = values.unique()
    uniq = pd.Series(lookup_from, dtype=object).astype(str).str.strip()
    real = ~uniq.str.match(_NO_DAY)
    if not real.any():
        return None, None
    lookup_from, uniq = lookup_from[real.to_numpy()], uniq[real].reset_index(drop=True)
    uniq, shift = without_zone(uniq)
    head = uniq.head(2000)
    issue, day_first, parsed = None, False, None
    if head.str.match(_YMD).mean() >= 0.95:
        text = uniq.str.replace(r"\s?[년월]\s?", "-", regex=True).str.replace("일", "", regex=False)
    elif head.str.match(_YM).mean() >= 0.95:
        text = uniq.str.replace(r"\s?[년/.]\s?", "-", regex=True).str.replace("월", "", regex=False) + "-01"
    elif head.str.match(_SHORT_YMD).mean() >= 0.95:
        text = "20" + uniq.str.strip("'. ").str.replace(r"\.\s?", "-", regex=True)
    elif head.str.match(_DMY).mean() >= 0.95:
        text = uniq
        parts = uniq.str.extract(_DMY).dropna().astype(int)
        first, second = bool((parts[0] > 12).any()), bool((parts[1] > 12).any())
        if first and second:
            issue = "mixed"
        elif not first and not second and not order:
            issue = "ambiguous"
        day_first = order == "dmy" or first
    elif (short := short_years(uniq, order)) is not None:
        parsed, issue = short
    else:
        parsed = spelled_months(uniq)
        if parsed is None:
            looks = head.str.match(_YMD) | head.str.match(_DMY)
            return None, "mixed" if looks.mean() >= 0.95 else None
    if parsed is None:
        parsed = pd.to_datetime(text, format="mixed", dayfirst=day_first, errors="coerce")
    if shift is not None:
        parsed, issue = parsed + shift, issue or "zones"
    if parsed.notna().mean() < 0.95:
        return None, None
    lookup = dict(zip(lookup_from, parsed, strict=False))
    return pd.to_datetime(s.map(lookup), errors="coerce"), issue


_ID_SHARE = 0.8  # 이름이 번호인 열은 값이 이만큼 서로 다르면 겹쳐도 번호로 본다


def _is_identifier(s: pd.Series, name: str) -> bool:
    values = s.dropna()
    if values.empty or is_date(s):
        return False
    share = values.nunique() / len(values)
    # 같은 대상이 몇 번 나오는 번호(환자 ID 가 시료마다)도 번호다 — 이름이 번호라고 말할 때만
    # 대상 번호라고 이름에 적힌 열만(ID · patient_id · 번호). code · index · key 는 값일 수도 있다
    # (zip_code, credit_index)
    if _ID_SHARE <= share < 0.99 and named_like(ENTITY_NAME, name) and not (is_number(s) and has_decimals(s)):
        return True
    if share < 0.99:
        return False
    if is_number(s):
        if has_decimals(s):
            return False  # 소수가 있으면 측정값이다
        if named_like(ID_NAME, name):
            return True
        return bool(values.max() - values.min() + 1 <= 1.2 * len(values))  # 연번(빠진 번호 약 17%까지)
    if named_like(ID_NAME, name):
        return True
    text = values.astype(str)
    return bool(text.str.len().std() < 3 and text.str.contains(" ").mean() <= 0.3)


def describe_columns(
    df: pd.DataFrame, info: dict[str, Any], date_order: dict[str, str]
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """(날짜를 해석한 작업용 표, 열별 사실)."""
    n = max(len(df), 1)
    notes = info.get("columns") or {}
    work: dict[str, pd.Series] = {}
    facts: list[dict[str, Any]] = []
    for name in df.columns:
        s = df[name]
        col: dict[str, Any] = {"name": str(name), "issues": [], "read": notes.get(str(name)) or {}}
        dates, problem = parse_dates(s, date_order.get(str(name)))
        if dates is not None:
            s = dates
        elif pd.api.types.is_bool_dtype(s.dtype):
            s = s.map({True: "True", False: "False"})
        if problem:
            col["date_problem"] = problem
        work[name] = s
        values = s.dropna()
        uniq = int(values.nunique())
        blank = int(s.isna().sum())
        col.update(n_unique=uniq, n_missing=blank, missing=round(blank / max(1, len(s)), 4))
        if uniq == 0:
            col.update(kind="empty", role="unusable")
        elif is_date(s):
            col.update(kind="date", role="constant" if uniq == 1 else "date")
        else:
            if is_number(s):
                col["kind"] = "number"
            else:
                text = values.astype(str)
                long_text = (
                    uniq > 0.5 * len(values) and text.str.len().mean() > 20 and text.str.contains(" ").mean() > 0.3
                )
                col["kind"] = "text" if long_text else "category"
            col["role"] = "constant" if uniq == 1 else "id" if _is_identifier(s, str(name)) else "input"
        _quality(col, s, values, n)
        facts.append(col)
    return pd.DataFrame(work, index=df.index), facts


FAR_TIMES = 3.0  # 가운데 절반의 폭보다 이만큼 더 떨어져 있으면 '유난히 튀는 값'
FAR_MOST = 0.05  # 그런 값이 이보다 많으면 튀는 값이 아니라 한쪽으로 길게 퍼진 열이다
_CLOCK = re.compile(r"\b\d{1,2}:\d{2}")
_ONLY_CLOCK = re.compile(r"\s*\d{1,2}:\d{2}(?::\d{2})?\s*\Z")


def _quality(col: dict[str, Any], s: pd.Series, values: pd.Series, n: int) -> None:
    """열 하나의 품질 문제를 col['issues'] 에 적는다 — (코드, 설명)."""
    issues = col["issues"]

    def add(code: str, text: str) -> None:
        issues.append({"code": code, "text": text})

    if col["kind"] == "empty":
        add("empty", "값이 하나도 없습니다.")
        return
    if col["role"] == "constant":
        add("constant", "모든 값이 같아 예측에 쓸 수 없습니다.")
    if col["missing"] >= 0.5:
        add("missing_high", f"빈 값이 {col['missing']:.0%}입니다.")
    elif col["missing"] >= 0.05:
        add("missing", f"빈 값이 {col['missing']:.0%}입니다.")
    read = col["read"]
    if read.get("bad_numbers"):
        bad = read["bad_numbers"]
        add("mixed_values", f"숫자 열에 글자가 {bad['count']}건 섞여 빈 값으로 읽었습니다.")
    if col.get("date_problem") == "zones":
        add("zones", "여러 시간대의 시각이 섞여 있어 가장 많이 쓴 시간대로 맞췄습니다.")
    if read.get("mixed_types") and col["kind"] == "number":  # 사람이 숫자 열이라고 했다
        add("mixed_values", f"숫자 열에 글자가 {read['mixed_types']['text']}건 섞여 빈 값으로 읽었습니다.")
    elif read.get("mixed_types"):
        add(
            "mixed_types",
            f"숫자 {read['mixed_types']['number']}건과 글자 {read['mixed_types']['text']}건이 섞여 있습니다.",
        )
    if col["kind"] in ("category", "text"):
        shown = values.astype(str).iloc[:: max(1, len(values) // 2000)]
        if shown.str.contains(_CLOCK).mean() >= 0.5 and not shown.str.match(_ONLY_CLOCK).all():
            add("mixed_times", "시각을 적은 모양이 여러 가지라 시각으로 읽지 못했습니다.")
    if col["kind"] == "number":
        num = values.astype(float)
        finite = num[np.isfinite(num)]
        if len(finite) < len(num):
            add("infinite", f"무한대 값이 {len(num) - len(finite)}건 있습니다.")
        if len(finite):
            q1, med, q3 = (float(q) for q in finite.quantile([0.25, 0.5, 0.75]))
            col["stats"] = {
                "min": float(finite.min()), "q1": q1, "median": med, "mean": float(finite.mean()),
                "q3": q3, "max": float(finite.max()), "zeros": round(float((finite == 0).mean()), 4),
            }  # fmt: skip
            if q3 > q1:
                width = FAR_TIMES * (q3 - q1)
                far = int(((finite < q1 - width) | (finite > q3 + width)).sum())
                if far and far <= FAR_MOST * len(finite):
                    add("outliers", f"다른 값과 크게 떨어진 값이 {far}건 있습니다.")
    elif col["kind"] in ("category", "text"):
        counts = values.astype(str).value_counts()
        col["top"] = [[str(k)[:60], int(v)] for k, v in counts.head(10).items()]
        if col["role"] == "input" and col["kind"] == "category" and col["n_unique"] <= 5000:
            squashed = pd.Series(counts.index).str.lower().str.replace(r"[\s_.]|(?<=\w)-(?=\w)", "", regex=True)
            dup = squashed[squashed.duplicated(keep=False)]
            if len(dup):
                sample = [str(v) for v in counts.index[(squashed == dup.iloc[0]).to_numpy()]][:3]
                add(
                    "label_variants", f"같은 뜻으로 보이는 표기가 나뉘어 있습니다: {', '.join(repr(v) for v in sample)}"
                )
            if col["n_unique"] > 50:
                add("high_cardinality", f"값 종류가 {col['n_unique']:,}가지로 많습니다.")
    if col["role"] == "input" and len(values):
        top = float(values.value_counts(normalize=True).iloc[0])
        if top >= 0.95:
            add("near_constant", f"한 값이 {top:.0%}를 차지합니다.")
