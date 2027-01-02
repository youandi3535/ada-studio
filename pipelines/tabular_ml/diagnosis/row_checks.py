"""표 구조 검사 — 한 행이 무엇인지, 행들이 서로 독립인지."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import ENTITY_NAME, has_decimals, is_date, is_number, parse_dates
from pipelines.tabular_ml.diagnosis.column_names import get_readable_name, is_named_like

_KIND_OF = re.compile(  # 묶음이나 종류의 번호 — 사람·설비처럼 기록이 되풀이되는 대상이 아닐 때가 많다
    r"(?i)상품|제품|품목|품번|모델|매장|점포|지점|지역|부서|우편|행정|학교|학급|카테고리|분류"
    r"|product|item|sku|model|store|shop|branch|region|zip|postal|dep(?:t|artment)|category|school|class"
)


def find_entities(
    df: pd.DataFrame, columns: list[dict[str, Any]], target: str | None, known: Sequence[str] = ()
) -> list[dict[str, Any]]:
    """같은 대상(사람·설비·매장)이 여러 행에 걸쳐 반복되는 열. known: 묶음의 이름인 것을 이미 아는 열."""
    n = len(df)
    usable = [c for c in columns if c["role"] == "input" and c["name"] != target]
    codes = {c["name"]: pd.factorize(df[c["name"]])[0] for c in usable}
    has_row_id = any(c["role"] == "id" for c in columns)
    found: list[dict[str, Any]] = []
    for col in usable:
        name, k = col["name"], col["n_unique"]
        named = (
            name in known or bool(is_named_like(ENTITY_NAME, name)) and get_readable_name(name).lower() != "no"
        )  # 'no' 는 낱말일 수도 있다
        decimal = col["kind"] == "number" and has_decimals(df[name])
        if decimal and not named:  # 잰 값이 우연히 겹친 것이다. 맞힐 열을 바꿔 적은 열이면 더욱 대상이 아니다
            continue
        # 이름에 티가 나지 않는 정수도 대상 번호일 수 있다. 함께 고정된 숫자 속성이 있어야 그렇게 본다
        plain = not named and col["kind"] == "number" and not decimal
        numbered = plain and 20 <= k and _is_repeating_like_id(df[name])
        if numbered and k >= n / 3:
            found.append(
                {
                    "column": name,
                    "count": k,
                    "fixed": [],
                    "named": False,
                    "sure": True,
                    "firm": False,
                    "must": True,
                    "looks_only": False,
                }
            )
            continue
        if k < 2 or k >= 0.9 * n or not (named or k < (n / 3 if not plain else n / 2) and (not plain or k >= 20)):
            continue
        order = np.argsort(codes[name], kind="stable")
        key = codes[name][order]
        same = key[1:] == key[:-1]
        fixed, strong, numbers = [], False, 0
        for other in usable:
            o = other["name"]
            if o == name or other["n_unique"] <= (1 if plain else 2):
                continue
            v = codes[o]
            few = v[order[:1001]]
            if (same[:1000] & (few[1:] != few[:-1])).any():
                continue  # 앞부분만 봐도 대상 안에서 값이 바뀐다
            v = v[order]
            if (same & (v[1:] != v[:-1])).any():
                continue
            numeric = other["kind"] == "number"
            if (decimal or plain) and numeric and abs(df[name].corr(df[o], method="spearman")) > 0.999:
                continue  # 통화 시간 → 요금처럼 계산해서 나온 열은 대상의 속성이 아니다
            fixed.append(o)
            numbers += numeric
            one_to_one = other["n_unique"] == k
            strong |= (numeric and has_decimals(df[o])) or (numeric and not one_to_one) or (decimal and numeric)
        if plain:
            strong = numbers >= 1 and len(fixed) >= 2
        else:
            strong |= sum(1 for o in fixed if df[o].nunique() != k) >= 3
        tied = target in df and name != target and has_one_answer_each(df[name], df[target], k)
        if tied and col["kind"] == "number" and _is_cut_by_size(df[name], df[target]):
            # 맞힐 값이 크기의 문턱으로 갈린다(결제액 > 0 → 결제함) — 대상이 아니라 맞힐 값을 바꿔 적은 열이다
            tied = False
        # 이름은 낯설어도 'C0178' 처럼 번호로 적은 값이 되풀이되면 대상의 번호일 수 있다 — 사람에게 묻는다
        coded = not named and k >= 20 and _is_written_as_code(df[name])
        if strong or named or tied or coded:
            sure = strong or tied or (not has_row_id and name not in known)
            found.append(
                {
                    "column": name,
                    "count": k,
                    "fixed": fixed,
                    "named": named,
                    "sure": sure,
                    "firm": sure and (tied or named and not is_named_like(_KIND_OF, name)),
                    "must": tied or not is_named_like(_KIND_OF, name),
                    "looks_only": not (strong or named or tied),  # 번호처럼 생겼다는 것밖에 모른다
                }
            )
    # 다른 대상 열에 딸린 속성(환자 → 그 환자의 소득)은 따로 묻지 않는다. 가짓수가 같으면 번호처럼 생긴 열을 남긴다
    found.sort(key=lambda e: (-e["count"], not e["named"], _score_unlike_number(df[e["column"]])))
    out: list[dict[str, Any]] = []
    for e in found:
        if not any(
            e["column"] in kept["fixed"] or df.groupby(codes[kept["column"]])[e["column"]].nunique().max() <= 1
            for kept in out
        ):
            out.append(e)
    return out[:3]


def _is_written_as_code(s: pd.Series) -> bool:
    """'C0178'·'AA-1042' 처럼 글자를 앞세운 번호, '4604-****-****-6133' 처럼 가린 번호, 해시로 적은 열인지.

    가린 번호·해시는 이름에 티가 나지 않아도 같은 카드·사람을 가리킨다. 숫자가 들어 있고 모양(글자·숫자 → x)이
    거의 모두 같아야 한다. 숫자와 기호만으로 된 값(10:35, 2025/10)은 시각·기간이라 번호로 보지 않는다.
    """
    if is_number(s) or is_date(s):
        return False
    texts = pd.Series(s.dropna().astype(str).str.strip().unique()[:500])
    if texts.empty:
        return False
    if texts.str.fullmatch(r"[^\W\d]{1,6}[-_ ]?\d[\w-]*").mean() >= 0.9:
        return True
    coded = texts.str.contains(r"\d") & texts.str.contains(r"[^\W\d_]|[*#]") & (texts.str.len() >= 6)
    shapes = texts.str.replace(r"[^\W_]", "x", regex=True)
    return bool(coded.mean() >= 0.9 and shapes.value_counts(normalize=True).iloc[0] >= 0.9)


def _is_cut_by_size(x: pd.Series, y: pd.Series) -> bool:
    """맞힐 값이 이 숫자 열의 크기 문턱 몇 개로만 갈리는지(값을 크기순으로 놓으면 답이 가짓수 - 1 번 이하로 바뀐다)."""
    pair = pd.DataFrame({"x": x, "y": y}).dropna()
    if pair.empty:
        return False
    first = pair.groupby("x")["y"].first().sort_index()
    return int((first != first.shift()).iloc[1:].sum()) <= max(1, first.nunique() - 1)


def _score_unlike_number(s: pd.Series) -> int:
    """대상의 번호처럼 생겼을수록 작은 수 — 글자와 숫자를 섞은 번호, 이어지는 정수, 글, 그 밖의 정수, 소수."""
    values = s.dropna()
    if not is_number(s):
        return 0 if _is_written_as_code(s) else 2
    if has_decimals(s):
        return 4
    return 1 if values.max() - values.min() < 2 * values.nunique() else 3


def _is_repeating_like_id(s: pd.Series) -> bool:
    """거의 다 다른데 몇 개만 되풀이되는 큰 정수 — 잰 값이라면 같은 값만큼 바로 옆 값(1 차이)도 나와야 한다."""
    v = s.dropna().to_numpy(dtype=float)
    seen, count = np.unique(v, return_counts=True)
    if not 0.3 * len(v) <= len(seen) <= 0.995 * len(v) or count.max() > 0.05 * len(v):
        return False
    last = np.bincount((np.abs(seen) % 10).astype(int), minlength=10) / len(seen)
    if last.max() > 0.2:  # 0·5 로 끝나는 값이 많으면 어림해 적은 금액이나 크기다
        return False
    same = float((count * (count - 1) / 2).sum())
    beside = []
    for lag in (1, 2, 3):
        _, i, j = np.intersect1d(seen, seen + lag, assume_unique=True, return_indices=True)
        beside.append(float((count[i] * count[j]).sum()) / 2)
    return same >= 10 and same > 5 * np.mean(beside)


def has_one_answer_each(owner: pd.Series, y: pd.Series, count: int) -> bool:
    """정답이 묶음마다 하나로 정해져 있는지. 정답이 한쪽에 쏠려 우연히 같은 경우는 빼고 본다."""
    if count < 20 or y.nunique() < 2:
        return False

    def measure_share(values: pd.Series) -> float:
        g = values.groupby(owner.to_numpy())
        return float((g.nunique()[g.size() > 1] <= 1).mean())

    shuffled = pd.Series(np.random.default_rng(0).permutation(y.to_numpy()), index=y.index)
    return measure_share(y) >= 0.99 and measure_share(shuffled) < 0.7


def find_grid(df: pd.DataFrame, columns: list[dict[str, Any]], target: str | None) -> tuple[str, ...] | None:
    """지역 x 월 처럼 두세 항목의 조합이 한 번씩만 나오고 거의 다 차 있는 표(집계표에 흔하다)."""
    n = len(df)
    cats = [
        c for c in columns
        if c["role"] == "input" and c["name"] != target and 2 <= c["n_unique"] < n / 2 and not c["missing"]
        and (c["kind"] == "category" or (c["kind"] == "number" and not has_decimals(df[c["name"]])))
    ]  # fmt: skip
    for size in (2, 3):
        for picked in combinations(cats[:20], size):
            cells = float(np.prod([c["n_unique"] for c in picked], dtype=float))
            if sum(c["n_unique"] > 2 for c in picked) < 2 or not n <= cells <= n / 0.8:
                continue
            names = [c["name"] for c in picked]
            if not df.duplicated(names).any():
                return tuple(names)
    return None


def find_full_cross(df: pd.DataFrame, most: int = 6) -> tuple[str, ...] | None:
    """여러 항목을 짝지은 표인가 — 조합이 한 번씩만 나오고 거의 다 차 있다(사람 수를 센 교차표, 요금표·기준표).

    저절로 쌓인 기록에서는 같은 조합이 되풀이되거나 빈 조합이 많다. 0명인 칸을 적지 않은 교차표도 있어 8할이 차 있으면
    본다. 항목이 둘뿐이면 find_grid 가 보지 않는 것(지역 x 0.5 kg 단위의 무게)만, 꼭 찼을 때 본다.
    맞힐 열이 그 항목 가운데 하나일 수도 있어 빼지 않는다.
    """
    n = len(df)
    if n < 12 or any(is_date(df[c]) for c in df.columns):  # 날마다 같은 항목을 적은 일지는 실제 기록이다
        return None
    levels: dict[str, int] = {}
    seen: list[np.ndarray] = []
    for c in df.columns:
        codes, kinds = pd.factorize(df[c])
        if not 2 <= len(kinds) <= n // 4 or (codes < 0).any() or any(np.array_equal(codes, s) for s in seen):
            continue  # 지역번호와 지역 이름처럼 짝이 맞는 두 열은 하나로 본다
        seen.append(codes)
        levels[str(c)] = len(kinds)
        if len(levels) == 12:
            break
    for size in range(2, min(most, len(levels)) + 1):
        for picked in combinations(levels, size):
            cells = math.prod(levels[c] for c in picked)
            if not n <= cells <= (n if size == 2 else n / 0.8) or sum(levels[c] > 2 for c in picked) < 2:
                continue
            if size == 2 and sum(is_number(df[c]) and has_decimals(df[c]) for c in picked) != 1:
                continue
            if not df.duplicated(list(picked)).any():
                return picked
    return None


_WORKED_OUT = re.compile(  # 한 건에서 잰 값이 아니라 여러 건을 모아야 나오는 값의 이름
    r"(?i)[율률]$|비율|확률|평균|(?:^|[\W_])(?:rate|prob|probability|mean|avg|average|ratio|pct|percent|share)s?(?:$|[\W_])"
)


def find_worked_out(df: pd.DataFrame, most: int = 4) -> tuple[tuple[str, ...], str] | None:
    """(나이 x 성별) 처럼 조합마다 하나씩, 여러 건을 모아 계산한 비율·평균을 적은 표인가. (항목들, 그 값의 열).

    find_full_cross 는 조합만 보므로 두 갈래뿐인 항목(성별)이나 줄 수의 절반에 이르는 항목(한 살 간격의 나이)은
    환자마다 앞뒤로 두 번 잰 기록과 가리지 못해 넘긴다. 여기서는 값도 비율이나 평균으로 보일 때만 말한다.
    """
    n = len(df)
    if not 12 <= n <= 100_000 or any(is_date(df[c]) for c in df.columns):
        return None
    levels: dict[str, int] = {}
    worked_out: list[str] = []
    for c in map(str, df.columns):
        kinds = df[c].nunique()
        if is_number(df[c]) and has_decimals(df[c]):
            low, high = float(df[c].min()), float(df[c].max())
            if kinds > 10 and (_WORKED_OUT.search(c) or low >= 0 and high <= 1):
                worked_out.append(c)
        elif not is_number(df[c]) and parse_dates(df[c].dropna().head(200))[0] is not None:
            return None  # 날마다 같은 항목을 재는 일지는 실제 기록이다
        elif 2 <= kinds <= n // 2 and not df[c].isna().any() and len(levels) < 10:
            levels[c] = kinds
    if not worked_out:
        return None
    for size in range(2, min(most, len(levels)) + 1):
        for picked in combinations(levels, size):
            cells = math.prod(levels[c] for c in picked)
            if n <= cells <= n / 0.8 and not df.duplicated(list(picked)).any():
                return picked, worked_out[0]
    return None


_TEST_RESULT = {  # 통계 검정이나 회귀를 마친 뒤에만 나오는 값
    "p값": re.compile(r"(?i)유의 ?확률|\bp[\s_\-.]?(?:값|val(?:ue)?s?)\b|\Ap\Z|\Apr\(>|\Ap ?> ?\|"),
    "보정한 p값": re.compile(
        r"(?i)(?:보정|조정|수정).{0,3}p|\bp[\s_\-.]?adj|\badj\w*[\s_\-.]*p|\bq[\s_\-.]?val|\bfdr\b"
    ),
    "검정값": re.compile(
        r"(?i)검정 ?(?:값|통계량)|\b[tzf][\s_\-.]?(?:값|stat\w*|val(?:ue)?|score)\b|\bstat(?:istic)?\b|\bchi2\b"
    ),
    "표준오차": re.compile(r"(?i)표준 ?오차|\bstd[\s_\-.]?err\w*|\bstderr\b|\bstandard error\b|\bs\.?e\.?\Z|\blfcse\b"),
    "신뢰구간": re.compile(r"(?i)신뢰 ?(?:구간|상한|하한)|\bci[\s_\-.]?(?:low|high|upper|lower|95)|\b95 ?% ?ci\b"),
    "효과 크기": re.compile(
        r"(?i)효과 ?크기|배수 ?변화|오즈비|회귀 ?계수|\blog2?[\s_\-.]?f(?:old|c)|\bodds[\s_]?ratio"
        r"|\bcoef|\Abeta\Z|\Aor\Z"
    ),
}


def find_test_results(df: pd.DataFrame) -> dict[str, str]:
    """이미 통계 검정을 마친 결과표에만 나란히 있는 값. {무엇: 열}. 세 가지가 안 되거나 p값이 없으면 빈 것."""
    found: dict[str, str] = {}
    for c in map(str, df.columns):
        if not is_number(df[c]) or not df[c].notna().any():
            continue
        name = re.sub(r"_", " ", c)
        if name == "Se":  # 흙·물 성분표의 셀레늄
            continue
        # 보정한 p값의 이름에도 'p값'이 들어 있어 먼저 가린다
        kind = next((k for k in ("보정한 p값", *_TEST_RESULT) if _TEST_RESULT[k].search(name)), None)
        if not kind or "p값" in kind and not (df[c].min() >= 0 and df[c].max() <= 1):
            continue
        found.setdefault(kind, c)
    return found if len(found) >= 3 and any("p값" in k for k in found) else {}


_COUNTED = re.compile(  # 'account' · 'base_saturation' 처럼 낱말의 일부이거나 다른 말을 꾸미는 이름은 아니다
    r"(?i)(?:사례 ?수|응답 ?(?:자|인원)?(?: ?수)?|표본 ?수|인원(?: ?수)?|건수|빈도)(?:\s?\(.*\))?\Z"
    r"|(?:^|[\s_\-(.])(?:n|base|samples?|sample[\s_]?size|counts?|respondents|freq(?:uency)?)\)?\Z"
)


def _is_whole_number(s: pd.Series) -> bool:
    v = pd.to_numeric(s, errors="coerce").dropna()
    return bool(len(v) and (v % 1 == 0).all())


def find_shares(df: pd.DataFrame, columns: list[dict[str, Any]]) -> dict[str, Any] | None:
    """나란한 숫자 열 셋 이상을 더하면 줄마다 100(또는 1)인가 — 응답 비율을 모은 집계표의 모양이다.

    {"columns", "total", "counted": 몇 건을 모았는지 적은 열}. 한두 자리에서 반올림한 만큼은 어긋나도 된다.
    """
    kinds = {c["name"]: c["kind"] for c in columns}
    names = [str(c) for c in df.columns]
    if len(df) < 5:
        return None
    runs: list[list[str]] = [[]]
    for c in names:
        if kinds.get(c) == "number" and pd.api.types.is_numeric_dtype(df[c]) and not (df[c].dropna() < 0).any():
            runs[-1].append(c)
        elif runs[-1]:
            runs.append([])
    for run in runs:
        for i in range(len(run) - 2):
            total = df[run[i]].fillna(0).to_numpy(float) + df[run[i + 1]].fillna(0).to_numpy(float)
            for j in range(i + 2, min(len(run), i + 15)):
                total = total + df[run[j]].fillna(0).to_numpy(float)
                for whole, room in ((100, 0.1 * (j - i + 1)), (1, 0.001 * (j - i + 1))):
                    if (np.abs(total - whole) <= room).mean() >= 0.95:
                        used = run[i : j + 1]
                        if min(df[c].nunique() for c in used) < 3:  # 하나만 1 인 표시 열(원핫)은 비율이 아니다
                            continue
                        counted = next((c for c in names if c not in used and _COUNTED.search(c)
                                        and kinds.get(c) == "number" and _is_whole_number(df[c])), None)  # fmt: skip
                        return {"columns": used, "total": whole, "counted": counted}
    return None


def find_fill_down(df: pd.DataFrame) -> list[str]:
    """합친 칸이 풀려 묶음의 첫 줄에만 값이 남은 열들 — 첫 줄이 차 있고, 빈 줄이 고르게 이어진다."""
    if len(df) < 20:
        return []
    starts: dict[str, np.ndarray] = {}
    for c in df.columns:
        blank = df[c].isna().to_numpy()
        if not 0.5 <= blank.mean() <= 0.97 or blank[0]:
            continue
        at = np.flatnonzero(~blank)
        sizes = np.diff(np.r_[at, len(df)])
        if len(at) >= 3 and (sizes >= 2).mean() >= 0.9 and sizes.max() <= 4 * np.median(sizes):
            starts[str(c)] = at
    # 앞쪽 열에서 시작한 모양일 때만. 같은 줄이 비는 뒤쪽 열(묶음마다 한 번 적은 판정 등)은 함께 채운다
    first = next((str(c) for c in list(df.columns)[:3] if str(c) in starts), None)
    if first is None:
        return []
    at = set(starts[first].tolist())
    return [c for c, own in starts.items() if at <= set(own.tolist())]


def find_summary_rows(df: pd.DataFrame) -> list[int]:
    """이름표 없이 여러 건을 묶어 적은 줄 — 앞 행들의 합과 같거나, 이름 칸은 비고 숫자만 적힌 행."""
    return sorted({*find_unlabeled_totals(df), *find_nameless_rows(df)})


def find_unlabeled_totals(df: pd.DataFrame) -> list[int]:
    """이름표 없는 합계 행 — 바로 앞 연속 3행 이상의 합과 숫자 열 두 개 이상이 동시에 같다."""
    if len(df) > 3000:
        return []
    nums: list[str] = []
    for c in df.columns:
        # 음수와 양수가 섞인 열은 합이 0 근처를 맴돌아 우연히 맞기 쉽다
        if len(nums) < 8 and is_number(df[c]) and df[c].nunique() > 20 and (df[c].dropna() >= 0).mean() >= 0.95:
            # 같은 내용의 열은 하나로 센다. 순위로 견준다 — 맨 끝의 큰 합계 하나 때문에 모든 열이 똑같아 보이지 않게
            if all(abs(df[c].rank().corr(df[p].rank())) < 0.999 for p in nums):
                nums.append(c)
    if len(nums) < 2:
        return []
    values = df[nums].fillna(0).to_numpy(dtype=float)
    if not np.isfinite(values).all():
        return []
    out = _find_rows_equal_to_sum(values)
    # 행을 섞어도 비슷하게 나오면 작은 숫자들이 우연히 맞은 것이다
    rng = np.random.default_rng(0)
    if out and max(len(_find_rows_equal_to_sum(rng.permutation(values))) for _ in range(5)) * 2 >= len(out):
        return []
    # 합계는 맨 끝에 하나 있거나 묶음마다 되풀이된다. 한가운데 한 줄만 맞은 것은 우연이다
    if len(out) == 1 and len(df) > 200 and min(out) < len(df) - 3:
        return []
    return _find_same_span_totals(values, out) if len(out) >= 3 else sorted(out)


def find_nameless_rows(df: pd.DataFrame) -> list[int]:
    """번호·이름·날짜 칸은 모두 비었는데 숫자만 적힌 행 — 합계·평균처럼 여러 건을 묶어 적은 줄로 보인다.

    나머지 줄에는 그 칸이 거의 다 적혀 있을 때만 본다. 숫자뿐인 표에서는 가릴 수 없다.
    """
    words = [c for c in df.columns if not is_number(df[c]) and df[c].isna().mean() <= 0.02]
    numbers = [c for c in df.columns if is_number(df[c])]
    if len(df) < 20 or len(words) < 2 or len(numbers) < 2:
        return []
    alone = df[words].isna().all(axis=1) & (df[numbers].notna().sum(axis=1) >= 2)
    rows = [int(i) for i in np.flatnonzero(alone.to_numpy())]
    if len(rows) > max(3, 0.02 * len(df)):
        return []
    # 이름만 빠진 진짜 기록일 수 있다 — 나머지 줄의 합이나 평균과 실제로 맞는 것만 묶어 적은 줄로 본다
    rest = df[numbers].drop(index=df.index[rows]).to_numpy(dtype=float)
    out, start = [], 0
    for i in rows:
        here = df[numbers].iloc[i].to_numpy(dtype=float)
        part = df[numbers].iloc[start:i].to_numpy(dtype=float)  # 앞의 묶음 줄부터 여기까지
        if any(_is_summing_up(here, block) for block in (rest, part) if len(block) > 1):
            out.append(i)
        start = i + 1
    return out


def _is_summing_up(row: np.ndarray, block: np.ndarray) -> bool:
    """줄의 숫자 절반 넘게가 그 묶음의 합계나 평균인지(적으며 반올림한 만큼은 봐준다)."""
    seen = ~np.isnan(row)
    with np.errstate(all="ignore"):
        for made in (np.nansum(block, axis=0), np.nanmean(np.where(np.isnan(block), np.nan, block), axis=0)):
            near = np.abs(row - made) <= np.maximum(0.005 * np.abs(made), 0.051)
            if (near & seen).sum() >= max(2, 0.5 * seen.sum()):
                return True
    return False


def _find_same_span_totals(values: np.ndarray, found: dict[int, int]) -> list[int]:
    """합계 행이 여럿 확인됐으면, 같은 간격으로 더한 값과 맞는 작은 합계 행도 함께 찾는다."""
    cum = np.vstack([np.zeros(values.shape[1]), np.cumsum(values, axis=0)])
    rows = set(found)
    for span in {s for s in found.values() if list(found.values()).count(s) >= 3}:
        at = np.arange(span, len(values))
        hit = np.isclose(cum[at] - cum[at - span], values[at], rtol=1e-9, atol=1e-6) & (values[at] != 0)
        rows |= {int(i) for i in at[hit.sum(axis=1) >= 2]}
    return sorted(rows)


def _find_rows_equal_to_sum(values: np.ndarray) -> dict[int, int]:
    """{합계로 보이는 행: 더한 행 수}."""
    cum = np.vstack([np.zeros(values.shape[1]), np.cumsum(values, axis=0)])
    median = np.median(values, axis=0)
    out: dict[int, int] = {}
    for i in range(3, len(values)):
        if (values[i] > 2 * median).sum() < 2:
            continue
        hit = np.isclose(cum[i] - cum[: i - 2], values[i], rtol=1e-9, atol=1e-6) & (values[i] > 2 * median)
        starts = np.flatnonzero(hit.sum(axis=1) >= 2)
        if len(starts):
            out[i] = i - int(starts[-1])
    return out
