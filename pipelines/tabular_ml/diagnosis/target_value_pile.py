"""맞힐 값(숫자)의 생김새 — 한 값에 몰렸는지, 그 몰림을 그대로 가르는 다른 열이 있는지. 계산만 하고 바꾸지 않는다.

'수리비'의 대부분이 0 이면 두 물음이 한 열에 섞인 것이다: 일이 일어나는지, 일어나면 얼마인지. 어느 쪽을 알고 싶은지는
사람만 안다. 여기서는 그 사실과 근거를 찾아 주고, 묻는 일은 부르는 쪽이 한다.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import is_date, is_number
from pipelines.tabular_ml.diagnosis.target_meaning import format_as_text

PILED = 0.4  # 한 값이 이만큼 차지하고
TIMES = 5  # 둘째로 흔한 값의 이 배수를 넘으면 몰린 것이다
SPLIT_KINDS = 20
SAME = 0.995  # 거의 모든 줄에서 갈리면 그 열이 몰림을 정한 것이다
LEAST = 20


def find_value_pile(y: pd.Series) -> dict[str, Any] | None:
    """숫자 열이 한쪽 끝 값에 몰렸으면 {"value", "rows", "share", "rest"}. 종류를 적은 숫자(1~5 점)는 보지 않는다.

    가운데 값에 몰린 것(근무 시간의 8)은 두 물음이 섞인 것이 아니다. 종류가 적어도 0 부터 센 수(사고 건수 0·1·2)는 본다.
    0·1 뿐이면 이미 일어났는지를 적은 것이라 물을 것이 없다.
    """
    v = y.dropna()
    if not is_number(y) or v.nunique() < 3:
        return None
    counts = v.value_counts()
    n, second, at = int(counts.iloc[0]), int(counts.iloc[1]), counts.index[0]
    if at not in (v.min(), v.max()) or (v.nunique() <= SPLIT_KINDS and not at == v.min() == 0):
        return None
    if n < PILED * len(v) or n < TIMES * second or len(v) - n < LEAST:
        return None
    return {"value": format_as_text(counts.index[0]), "raw": counts.index[0], "rows": n, "share": n / len(v),
            "rest": len(v) - n}  # fmt: skip


def find_pile_splitters(df: pd.DataFrame, target: str, value: Any, columns: Iterable[str]) -> list[dict[str, Any]]:
    """몰린 값인지 아닌지를 그대로 가르는 열.

    {"column", "by": kinds | blank, "at": 몰린 쪽의 값들, "pure": 두 종류뿐인지}
    """
    y = df[target]
    known = y.notna()
    at = (y == value)[known]
    out = []
    for c in columns:
        if c == target or c not in df.columns:
            continue
        s = df.loc[known, c]
        if is_date(s) or s.nunique() > SPLIT_KINDS:
            blank = s.isna()
            if LEAST <= int(blank.sum()) <= len(s) - LEAST and max((blank == at).mean(), (blank != at).mean()) >= SAME:
                out.append({"column": c, "by": "blank", "at": [], "pure": False})
            continue
        if s.nunique() < 1 or s.nunique(dropna=False) < 2:
            continue
        kinds = s.map(format_as_text).where(s.notna(), "빈칸")
        share = at.groupby(kinds).mean()
        side = share.round() == 1  # 종류마다 몰린 쪽이 많은지 적은지
        if side.all() or not side.any() or (kinds.map(side).astype(bool) == at).mean() < SAME:
            continue
        out.append({"column": c, "by": "kinds", "at": [str(k) for k in side.index[side]],
                    "pure": s.nunique() == 2 and s.notna().all()})  # fmt: skip
    return sorted(out, key=lambda x: (x["by"] != "kinds", not x["pure"]))


def find_columns_written_together(
    df: pd.DataFrame, columns: Iterable[str], after: Iterable[str]
) -> list[dict[str, Any]]:
    """비어 있거나 0 인 줄이 '결과를 보고 적은 열'의 값과 거의 그대로 겹치는 열. 그 열을 적을 때 함께 적은 값일 수 있다.

    {"column", "with": 결과를 보고 적은 열, "at": 그 열의 값들, "zero": 0 이면 참, 빈칸이면 거짓}
    """
    after, out = [a for a in after if a in df.columns], []
    for c in columns:
        if c in after or c not in df.columns:
            continue
        s = df[c]
        marks = [(False, s.isna())] + ([(True, s == 0)] if is_number(s) and s.nunique() > SPLIT_KINDS else [])
        for zero, mark in marks:
            if not LEAST <= int(mark.sum()) <= len(mark) - LEAST:
                continue
            found = find_pile_splitters(df[after].assign(**{_MARK: mark.astype(int)}), _MARK, 1, after)
            if x := next((x for x in found if x["by"] == "kinds"), None):
                out.append({"column": c, "with": x["column"], "at": x["at"], "zero": zero})
                break
    return out


_MARK = "__mark__"
