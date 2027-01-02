"""열을 적힌 그대로 보면 멀쩡한데, 쪼개거나 짝지으면 드러나는 것 — 번호의 앞 글자, 날짜의 요일, 소수점 뒤, 두 수의 차이.

어떤 함정인지 미리 정해 두지 않는다. 열마다 조각을 만들어(split_into_parts) 다른 열과 견주고, 우연이 아닌 모양만 적는다.
값은 하나도 바꾸지 않는다.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from itertools import combinations, permutations
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import is_date, is_number
from pipelines.tabular_ml.diagnosis.target_meaning import format_as_text

LEAST = 20  # 이보다 적은 줄로는 우연인지 가리지 못한다
_CODE = re.compile(r"^([A-Za-z가-힣]+)[-_ ]?\d")
_SPLIT = re.compile(r"[-_/. ]")
_WEEK = "월화수목금토일"
# 사람·기계·곳 하나하나를 가리키는 열. 잰 수나 종류로 나누면 한 가지로 정해지는 것이 당연하다
_ONE_BY_ONE = re.compile(
    r"번호|코드|아이디|사람|담당|직원|기사|작성자|검사자|점검자|(?:^|[_\s])(?:no|nr|id|cd|code|by|user|staff|operator|inspector)$",
    re.IGNORECASE,
)


def split_into_parts(s: pd.Series) -> dict[str, pd.Series]:
    """열에서 떼어 낼 수 있는 조각들. {조각 이름: 값}."""
    out: dict[str, pd.Series] = {}
    if is_date(s):
        out = {"요일": s.dt.dayofweek.map(dict(enumerate(_WEEK))), "달": s.dt.month, "해": s.dt.year}
        if (s.dt.hour > 0).mean() > 0.5:
            out["시"] = s.dt.hour
        return {k: v.where(s.notna()) for k, v in out.items()}
    if is_number(s):
        return out
    text = s.dropna().astype(str)
    if not len(text):
        return out
    head = text.str.extract(_CODE)[0]
    if head.notna().mean() >= 0.9:
        out["앞 글자"] = head.reindex(s.index)
    pieces = text.str.split(_SPLIT)
    if (count := pieces.str.len()).nunique() == 1 and count.iloc[0] in range(2, 6):
        for i in range(int(count.iloc[0])):
            out[f"{i + 1}번째 토막"] = pieces.str[i].reindex(s.index)
    elif text.str.len().nunique() == 1 and 4 <= len(text.iloc[0]) <= 20:  # 자리마다 뜻이 있는 번호
        out["맨 앞자리"], out["맨 뒷자리"] = text.str[0].reindex(s.index), text.str[-1].reindex(s.index)
    return {k: v for k, v in out.items() if 2 <= v.nunique() <= 60}


def _predict_by_part(part: pd.Series, y: pd.Series) -> tuple[pd.Series, float, float]:
    """조각마다 가장 흔한 y 로 맞혔을 때 (짐작한 값, 맞은 몫, 아무것도 모를 때 맞는 몫)."""
    table = pd.crosstab(part, y)
    guess = part.map(table.idxmax(axis=1))
    return guess, float(table.max(axis=1).sum() / table.to_numpy().sum()), float(y.value_counts(normalize=True).iloc[0])


def find_revealing_parts(df: pd.DataFrame, target: str, columns: Collection[str]) -> list[dict[str, Any]]:
    """번호의 한 조각만 보아도 결과를 아는 열. 결과가 나온 뒤에 번호를 붙였을 수 있다."""
    y, out = df[target], []
    if y.nunique() > 30:
        return out
    for c in (c for c in columns if c != target and c in df.columns and not is_date(df[c])):
        if df[c].nunique() <= 60:  # 열 그대로도 견줄 수 있다. 다른 확인이 본다
            continue
        for name, part in split_into_parts(df[c]).items():
            both = part.notna() & y.notna()
            if both.sum() < 5 * LEAST:
                continue
            _, right, base = _predict_by_part(part[both], y[both])
            if right >= 0.95 and right - base >= 0.8 * (1 - base):
                seen = pd.crosstab(part[both], y[both]).idxmax(axis=1).items()
                pairs = ", ".join(f"{format_as_text(k)}={format_as_text(v)}" for k, v in list(seen)[:4])
                text = (
                    f"'{c}' 의 {name}만 보아도 '{target}' 을(를) {right:.0%} 맞힘({pairs}). "
                    "결과가 나온 뒤에 붙인 번호일 수 있음"
                )
                out.append({"column": c, "part": name, "text": text, "right": right})
                break
    return out


def find_filled_for_one_result(df: pd.DataFrame, target: str, columns: Collection[str]) -> list[dict[str, Any]]:
    """다른 결과에서는 거의 다 0(또는 늘 같은 값)인데 한 결과에서만 값이 적힌 열. 그 결과를 보고 적었을 수 있다."""
    code, names = pd.factorize(df[target])
    size = np.bincount(code[code >= 0], minlength=len(names))
    if not 2 <= len(names) <= 12:
        return []
    out = []
    for c in columns:
        if c == target or c not in df.columns or is_date(df[c]) or df[c].nunique() < 3:
            continue
        usual = df[c].mode().iloc[0]
        if is_number(df[c]) and usual != 0:
            continue
        known = df[c].notna().to_numpy() & (code >= 0)
        idle = (df[c] == usual).to_numpy()
        for k in np.flatnonzero(size >= LEAST):
            mine, rest = known & (code == k), known & (code != k)
            if mine.sum() < LEAST or rest.sum() < LEAST:
                continue
            a, b = float(idle[mine].mean()), float(idle[rest].mean())
            if a > 0.2 or b < 0.75:
                continue
            text = (
                f"'{target}' 이(가) {format_as_text(names[k])} 인 줄은 {1 - a:.0%}에 값이 적혔는데 나머지 줄은 "
                f"{b:.0%}가 "
                f"{format_as_text(usual)} 임. {format_as_text(names[k])} 이(가) 된 뒤에 적은 값일 수 있음"
            )
            out.append({"column": c, "text": text})
            break
    return out


def find_revealing_gaps(df: pd.DataFrame, target: str, columns: Collection[str]) -> list[dict[str, Any]]:
    """따로 보면 모르는데 두 열을 견주면(약속한 날과 실제 날의 차이) 결과가 정해지는 짝."""
    y = df[target]
    if y.nunique() != 2:
        return []
    code = pd.factorize(y)[0]
    side = (code == np.bincount(code[code >= 0]).argmin()).astype(int)
    some = [c for c in columns if c != target and c in df.columns]
    dates = {c: df[c].astype("int64").where(df[c].notna()).to_numpy(dtype=float) / 8.64e13
             for c in some if is_date(df[c])}  # fmt: skip
    numbers = {c: df[c].to_numpy(dtype=float, na_value=np.nan) for c in some
               if is_number(df[c]) and df[c].nunique() > 12}  # fmt: skip
    out = []

    def measure_split_accuracy(x: np.ndarray) -> float:
        """한 곳에서 잘라 두 쪽을 맞힌 정도(두 쪽의 평균). 0.5 면 우연이다."""
        ok = np.isfinite(x) & (code >= 0)
        if ok.sum() < 5 * LEAST or min(np.bincount(side[ok], minlength=2)) < LEAST:
            return 0.0
        at = np.argsort(x[ok], kind="stable")
        xs, s = x[ok][at], side[ok][at]
        low = np.cumsum(s) / s.sum(), np.cumsum(1 - s) / (1 - s).sum()
        end = np.append(np.diff(xs) > 0, True)
        return float(0.5 + np.abs(low[0] - low[1])[end].max() / 2)

    for group in (dates, dict(list(numbers.items())[:16])):
        alone = {c: measure_split_accuracy(x) for c, x in group.items()}
        for a, b in combinations(group, 2):
            both = measure_split_accuracy(group[b] - group[a])
            if both < 0.97 or both < max(alone[a], alone[b]) + 0.1:
                continue
            text = (
                f"따로 보면 모르지만 '{b}' 에서 '{a}' 을(를) 뺀 차이만 보면 '{target}' 을(를) {both:.0%} 맞힘. "
                "결과를 이 둘로 정했거나, 결과가 나온 뒤에 적은 값이 섞였을 수 있음"
            )
            out.append({"columns": [a, b], "text": text, "right": both})
    return out


def find_blank_targets(df: pd.DataFrame, target: str, columns: Collection[str]) -> dict[str, Any] | None:
    """맞힐 값의 빈칸이 거의 한 종류에만 있는 열. 빼고 배우면 그 종류는 거의 모르는 채로 남는다."""
    empty = df[target].isna()
    if empty.sum() < LEAST:
        return None
    best = None
    for c in (c for c in columns if c != target and c in df.columns and 2 <= df[c].nunique() <= 60):
        table = empty.groupby(df[c]).agg(["sum", "size"])
        k = table["sum"].idxmax()
        rows, size = int(table.loc[k, "sum"]), int(table.loc[k, "size"])
        rest = (empty.sum() - rows) / max(1, len(df) - size)
        if rows < 0.8 * empty.sum() or size > 0.6 * len(df) or rows / size < max(0.3, 5 * rest):
            continue
        if best is None or rows / size > best["share"]:
            best = {"column": c, "kind": k, "rows": rows, "size": size, "share": rows / size}
    if best:
        best["text"] = (
            f"'{target}' 이(가) 비어 있는 {int(empty.sum()):,}줄 가운데 {best['rows']:,}줄이 '{best['column']}' 이(가) "
            f"{format_as_text(best['kind'])} 인 줄에 몰려 있음(그 {best['size']:,}줄의 {best['share']:.0%}). "
            "빈 줄을 빼고 배우면 그 종류를 거의 모르게 됨"
        )
    return best


_SETTLED = re.compile(
    r"확정|잠정|임시|최종 ?여부|미결|결과 ?상태|provisional|preliminary|tentative|final", re.IGNORECASE
)
_NOT_YET = re.compile(
    r"미확정|잠정|임시|가집계|예비|미결|확정 ?(?:전|안|대기)|provisional|preliminary|tentative|pending", re.IGNORECASE
)
_NO = re.compile(r"n|no|false|0|x|아니오|아니요|부|미완|미", re.IGNORECASE)


def find_unsettled_results(df: pd.DataFrame, target: str, columns: Collection[str]) -> list[dict[str, Any]]:
    """결과가 아직 확정되지 않았다고 적힌 줄. 그 줄의 결과는 나중에 바뀔 수 있다."""
    out = []
    for c in (c for c in columns if c != target and c in df.columns and 2 <= df[c].nunique() <= 8):
        said = df[c].map(format_as_text).where(df[c].notna(), "")
        named = bool(_SETTLED.search(c))
        yet = said.str.contains(_NOT_YET) | (said.str.fullmatch(_NO) if named else False)
        if not 0 < yet.sum() < 0.9 * len(df):
            continue
        words = ", ".join(sorted(said[yet].unique())[:3])
        text = (
            f"'{c}' 이(가) {words} 인 {int(yet.sum()):,}줄은 '{target}' 이(가) 아직 확정되지 않은 값으로 보임. "
            "나중에 바뀔 수 있는 답이라, 확정된 줄과 함께 배우면 안 될 수 있음"
        )
        out.append({"column": c, "rows": int(yet.sum()), "text": text})
    return out


def find_conflicting_results(df: pd.DataFrame, target: str, columns: Collection[str]) -> list[dict[str, Any]]:
    """거의 줄마다 다른 번호인데 겹친 번호의 결과가 서로 다르다 — 고쳐 적기 전과 뒤가 함께 있을 수 있다."""
    out = []
    for c in (c for c in columns if c != target and c in df.columns and not is_date(df[c])):
        if is_number(df[c]) and (df[c].dropna() % 1 != 0).any() or not 0.6 * len(df) <= df[c].nunique() < len(df):
            continue
        size = df[c].value_counts()
        if size.max() > 5 or (size == 1).mean() < 0.6 or not re.search(r"\d", format_as_text(size.index[0])):
            continue
        kinds = df.groupby(c)[target].nunique()
        differ = int((kinds > 1).sum())
        if differ < LEAST or differ < 0.3 * (size > 1).sum():
            continue
        if is_number(df[c]) and not POINTS_AT.search(c):
            continue
        text = (
            f"같은 '{c}' 이(가) 두 번 넘게 나오는 번호 {int((size > 1).sum()):,}개 가운데 {differ:,}개는 "
            f"'{target}' 이(가) 서로 다름. 고쳐 적기 전과 뒤가 함께 남은 것이면 마지막 것만 답으로 써야 함"
        )
        out.append({"column": c, "rows": differ, "text": text})
    return out


def _find_date_part_mismatch(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """날짜의 요일·달·해를 따로 적은 열인데 몇 줄은 날짜와 맞지 않는다."""
    out, best = [], {}
    for d in (c for c in columns if is_date(df[c])):
        for name, part in split_into_parts(df[d]).items():
            for c in (c for c in columns if c != d and not is_date(df[c]) and 2 <= df[c].nunique() <= 60):
                both = part.notna() & df[c].notna()
                kinds = part[both].nunique()
                if both.sum() < 5 * LEAST or kinds < 3 or not 0.8 * kinds <= df[c].nunique() <= 1.5 * kinds:
                    continue
                guess, right, _ = _predict_by_part(part[both], df.loc[both, c])
                if right < 0.7 or guess.nunique() < 0.9 * kinds:
                    continue
                # 12월과 '연말'처럼 어쩌다 겹친 이름이 아니라, 그 달·해·시를 그대로 적은 열이어야 한다
                number = guess.astype(str).str.extract(r"(\d+)")[0].astype(float)
                if name != "요일" and not (number == part[both].astype(float)).mean() >= 0.9:
                    continue
                wrong = guess.astype(str) != df.loc[both, c].astype(str)
                if right <= best.get(
                    c, 0
                ):  # 다른 날짜 열과 더 잘 맞는다(밤을 넘겨 돌아온 시각이 아니라 나간 시각의 요일)
                    continue
                best[c] = right
                out = [x for x in out if x["columns"][0] != c]
                if wrong.sum() < 3:
                    continue
                here = np.zeros(len(df), bool)
                here[np.flatnonzero(both)[wrong.to_numpy()]] = True
                i = int(np.flatnonzero(here)[0])
                days = df.loc[here, d]
                text = (
                    f"'{c}' 은(는) '{d}' 의 {name}과(와) 거의 늘 맞는데 {int(here.sum()):,}줄만 다름"
                    f"(예: {days.iloc[0]:%Y-%m-%d} 은 {format_as_text(guess.loc[df.index[i]])} 인데 "
                    f"'{format_as_text(df[c].iloc[i])}' 로 적힘. {days.min():%Y-%m-%d} ~ {days.max():%Y-%m-%d} 사이)"
                )
                out.append({"columns": [c, d], "how": "date_part", "mask": here, "text": text, "kept": right})
    return out


def _find_hour_minute_decimals(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """소수점 뒤가 60 에 이르지 않는 열 — 7.30 이 7.3 이 아니라 7시간 30분일 수 있다."""
    out = []
    for c in (c for c in columns if is_number(df[c])):
        v = df[c].dropna().astype(float)
        v = v[v >= 0]
        cents = (v * 100).round()
        if len(v) < 5 * LEAST or not np.allclose(v * 100, cents, atol=1e-6):
            continue
        after = cents % 100
        some = after[after > 0]
        # 고르게 나온 소수라면 열 가운데 넷은 .60 이 넘는다. 0.5 단위로만 적은 열은 가릴 수 없다
        if len(some) < 5 * LEAST or some.max() >= 60 or some.nunique() < 3 or (v // 1).nunique() < 4:
            continue
        here = (df[c].notna() & ((df[c].astype(float) * 100).round() % 100 > 0)).to_numpy()
        seen = ", ".join(f".{int(k):02d}" for k in sorted(some.value_counts().index[:6]))
        example = float(v[some.index[0]])
        text = (
            f"'{c}' 의 소수점 뒤에는 {seen} 처럼 60 보다 작은 수만 나옴. "
            f"{example:.2f} 은(는) 소수가 아니라 {int(example)}시간 {int(some.iloc[0])}분(또는 분과 초)일 수 있음"
        )
        out.append({"columns": [c, c], "how": "hour_min", "mask": here, "text": text, "kept": 1.0})
    return out


def _find_capped_values(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """한 수가 다른 수를 넘지 않고, 꼭 같은 줄이 유난히 많다 — 다 팔려서 멈춘 것처럼 거기서 막힌 값일 수 있다."""
    out = []
    numbers = [c for c in columns if is_number(df[c]) and df[c].nunique() > 12 and df[c].min() >= 0]
    v = {c: df[c].to_numpy(dtype=float, na_value=np.nan) for c in numbers}
    for a, b in permutations(numbers, 2):
        both = np.isfinite(v[a]) & np.isfinite(v[b]) & (v[b] > 0)
        gap = np.round(v[b][both] - v[a][both], 6)
        if len(gap) < 10 * LEAST or (gap < 0).mean() > 0.002:
            continue
        same = int((gap == 0).sum())
        left, count = np.unique(gap[gap > 0], return_counts=True)
        if not LEAST <= same <= 0.6 * len(gap) or len(left) < 8 or same < 0.03 * len(gap):
            continue
        # 차츰 줄다가 0 에서 끝난 것이 아니라 0 에서만 치솟아야 막힌 것이다
        if same < 3 * count[:5].max() or np.corrcoef(v[a][both], v[b][both])[0, 1] < 0.3:
            continue
        ratio = v[a][both][gap > 0] / v[b][both][gap > 0]
        # 나머지가 늘 같은 배거나(세금을 더한 값) 늘 몇 갑절이거나(개수를 곱한 값) 곧은 선이면(화씨) 막힌 것이 아니다
        whole = 1 / np.where(ratio > 0, ratio, np.nan)
        rest = v[a][both][gap > 0], v[b][both][gap > 0]
        if (
            ratio.std() < 0.02 * ratio.mean()
            or np.nanmean(np.abs(whole - np.round(whole)) < 0.005) > 0.9
            or np.corrcoef(*rest)[0, 1] > 0.995
        ):
            continue
        here = np.zeros(len(df), bool)
        here[np.flatnonzero(both)[gap == 0]] = True
        text = (
            f"'{a}' 은(는) '{b}' 을(를) 넘지 않는데, 둘이 똑같은 줄이 {same:,}줄로 유난히 많음. "
            f"'{b}' 에서 막혀 더 커지지 못한 값일 수 있음(다 팔린 날의 판 수처럼)"
        )
        out.append({"columns": [a, b], "how": "capped", "mask": here, "text": text, "kept": 1.0})
    return out


def _find_single_answer_subjects(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """다른 곳에서는 여러 가지로 갈리는 값이 한두 곳(사람·기계)에서만 늘 한 가지다 — 보지 않고 넘긴 기록일 수 있다."""
    out = []
    names = [c for c in columns if not is_date(df[c]) and not is_number(df[c]) and 5 <= df[c].nunique() <= 300]
    kinds_of = [c for c in columns if not is_date(df[c]) and 2 <= df[c].nunique() <= 12]
    for by in names:
        if not _ONE_BY_ONE.search(by) and df[by].dropna().astype(str).str.match(_CODE).mean() < 0.9:
            continue
        for c in sorted((c for c in kinds_of if c != by), key=lambda c: is_number(df[c])):  # 말로 적은 판정부터
            table = pd.crosstab(df[by], df[c])
            size = table.sum(axis=1)
            table = table[size >= LEAST]
            if len(table) < 5:
                continue
            kinds, size = (table > 0).sum(axis=1), table.sum(axis=1)
            flat = table.index[kinds == 1]
            if not 1 <= len(flat) <= max(1, 0.1 * len(table)):
                continue
            rest = table.drop(flat).sum()
            for k in flat:
                one = table.loc[k].idxmax()
                usual = float(rest[one] / rest.sum())
                # 나머지에서도 거의 늘 이 값이면 우연히도 한 가지일 수 있다
                if usual > 0.9 or usual ** int(size[k]) * len(table) * len(columns) ** 2 > 1e-6:
                    continue
                here = ((df[by] == k) & df[c].notna()).to_numpy()
                text = (
                    f"'{by}' 이(가) {format_as_text(k)} 인 {int(size[k]):,}줄은 '{c}' 이(가) 모두 "
                    f"'{format_as_text(one)}' 임"
                    f"(나머지는 {usual:.0%}). 살펴보지 않고 같은 값으로 넘긴 기록일 수 있음"
                )
                out.append({"columns": [c, by], "how": "one_only", "mask": here, "text": text, "kept": 1.0})
    return out


# 결과를 적거나 잰 쪽. 날씨나 공사 종류에 따라 결과가 다른 것은 배울 내용이지 의심할 일이 아니다
# 이름이 '무엇을 가리키는 번호'라고 말하는 열. 잰 수나 날짜가 같다고 같은 것은 아니다
POINTS_AT = re.compile(r"(번호|코드|아이디|이름|명)$|(^|[_\s.])(no|nr|num|id|cd|code|name)$", re.IGNORECASE)
# 이름이 '무엇의 크기·종류'라고 말하는 열. 이것에 따라 값이 몇 배 다른 것은 단위가 아니라 성질이다
SORT_OF = re.compile(
    r"크기|규격|사이즈|종류|품종|품목|제품|상품|메뉴|기종|차종|모델|업종|용도|용량|평형|인분|체급"
    r"|(?:^|[_\s])(?:size|type|kind|species|product|item|model|category|class)(?:$|[_\s])",
    re.IGNORECASE,
)
WHO_WRITES = re.compile(
    r"담당|직원|기사|(?:확인|점검|검사|작성|기록|측정|판정)한? ?사람"
    r"|창구|점포|상담사|상담원|검사[자원기]|점검자|작성자|조사원|평가자|심사[자원]|판정자|운송사|업체|지점|매장|창고|센터"
    r"|기계|설비|장비|측정기|호기|공장|국가|나라|(?:^|[_\s])(?:country|staff|operator|inspector|machine|device|line|site|store|branch|carrier|vendor)",
    re.IGNORECASE,
)


def find_different_judges(
    df: pd.DataFrame, target: str, columns: Collection[str], meanings: dict[str, str] | None = None
) -> list[dict[str, Any]]:
    """한 곳(사람·기계·지점)에서만 결과가 유난히 다른 열. 나머지끼리는 비슷할 때만 — 판정하는 기준이 다를 수 있다."""
    y, out = df[target], []
    number = is_number(y) and y.nunique() > 12
    if not number and not 2 <= y.nunique() <= 12:
        return out
    sides = (
        {"": y.astype(float)} if number else {v: (y == v).where(y.notna()).astype(float) for v in y.dropna().unique()}
    )
    for c in (c for c in columns if c != target and c in df.columns and not is_date(df[c])):
        if not 4 <= df[c].nunique() <= 60 or not WHO_WRITES.search(f"{c} {(meanings or {}).get(c) or ''}"):
            continue
        best = None
        for v, side in sides.items():
            table = side.groupby(df[c]).agg(["mean", "std", "size"])
            table = table[table["size"] >= LEAST]
            if len(table) < 4:
                continue
            mid = table["mean"].median()
            away = (table["mean"] - mid).abs().sort_values(ascending=False)
            k, rest = away.index[0], away.iloc[1:]
            wide = 0.5 * float(side.std()) if number else 0.25
            error = table.loc[k, "std"] / table.loc[k, "size"] ** 0.5 + 1e-9
            if away.iloc[0] < max(wide, 3 * rest.max(), 5 * error):
                continue
            if best is None or away.iloc[0] > best[0]:
                best = away.iloc[0], k, v, table.loc[k, "mean"], mid, int(table.loc[k, "size"])
        if best:
            _, k, v, here, mid, rows = best
            what = (
                f"'{target}' 의 평균이 {here:,.4g}(다른 곳은 {mid:,.4g} 안팎)"
                if number
                else f"'{target}' 이(가) '{format_as_text(v)}' 인 줄이 {here:.0%}(다른 곳은 {mid:.0%} 안팎)"
            )
            text = (
                f"'{c}' 이(가) {format_as_text(k)} 인 {rows:,}줄만 {what}. 나머지끼리는 비슷함. "
                "정말 다른 곳일 수도, 판정하거나 재는 기준이 다른 곳일 수도 있음"
            )
            one = not number and here in (0, 1)
            if one:
                text += ". 모두 한 가지라, 그곳에서 결과를 적지 않고 한 값으로 채웠을 수도 있음"
            out.append({"column": c, "kind": k, "rows": rows, "text": text, "all": one})
    return out


def _find_cut_names(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """길이가 제각각인 이름이 한 길이에서 뚝 끊긴다. 뒤가 잘려 서로 다른 이름이 하나로 보일 수 있다."""
    out = []
    for c in columns:
        if is_date(df[c]) or is_number(df[c]) or df[c].nunique() < 8:
            continue
        text = df[c].dropna().astype(str)
        kinds = pd.Series(text.unique())
        if kinds.str.contains(r"\d").mean() > 0.3:  # 자릿수를 맞춘 번호는 본디 길이가 같다
            continue
        # 저장하는 곳에 따라 글자 수로 자르기도 하고, 한글을 두 자리로 세어 자르기도 한다
        wide = kinds.str.encode("cp949", errors="replace").str.len()
        for size, most in ((kinds.str.len(), 1), (wide, 2)):
            top = int(size.max())
            piled = size > top - most
            below = (size <= top - most) & (size > top - 2 * most)
            if top < 5 or piled.sum() < 5 or size[~piled].nunique() < 3:
                continue
            if piled.mean() < 0.25 or piled.sum() < 2.5 * max(1, below.sum()):
                continue
            mask = df[c].isin(set(kinds[piled])).to_numpy()
            many, long = int(piled.sum()), int(kinds[piled].str.len().max())
            text = (
                f"'{c}' 의 이름은 길이가 제각각인데 {many}가지가 모두 {long}글자에서 끝나고 더 긴 것이 없음"
                f"(예: {', '.join(kinds[piled][:3])}). 뒤가 잘려 서로 다른 것이 하나로 보일 수 있음"
            )
            out.append({"columns": [c], "how": "cut", "mask": mask, "text": text, "kept": 1.0})
            break
    return out


def find_part_oddities(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """column_pair_oddities 의 약속과 같은 꼴로 돌려준다."""
    return [
        *_find_date_part_mismatch(df, columns),
        *_find_hour_minute_decimals(df, columns),
        *_find_capped_values(df, columns),
        *_find_single_answer_subjects(df, columns),
        *_find_cut_names(df, columns),
    ]
