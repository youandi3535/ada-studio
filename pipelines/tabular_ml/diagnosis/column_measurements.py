"""세부 단계마다 화면에 늘 보이는 사실 — 어떤 표든 모든 열을 같은 방법으로 잰다.

의심스러운지 판정하지 않는다. 빈칸의 모양과 수, 0 의 수, 가장 작은·가운데·큰 값, 가장 흔한 값을 그대로 보여
사람이 직접 볼 수 있게 한다. 표마다 규칙을 더하는 자리가 아니다.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import is_number
from pipelines.tabular_ml.diagnosis.target_meaning import format_as_text

MANY_KINDS = 20  # 값의 종류가 이보다 적은 열은 한 값이 흔한 것이 당연하다
NEARLY = 0.95  # 빈 줄과 어떤 값이 이만큼 겹치면 거의 맞아떨어지는 것이다
FEW_KINDS = 50  # 빈칸과 견주어 볼 열의 값 종류


def profile_columns(df: pd.DataFrame, info: dict[str, Any]) -> list[dict[str, Any]]:
    """열마다 빈칸 수, 결측으로 적은 글자, 0 의 수, 최소·가운데·최대, 가장 흔한 값 둘."""
    notes = info.get("columns") or {}
    out = []
    for name in df.columns:
        s, note = df[name], notes.get(str(name)) or {}
        values = s.dropna()
        written = {str(k): int(v) for k, v in (note.get("hidden_missing") or {}).items()}
        words = {str(k): int(v) for k, v in (note.get("maybe_missing") or {}).items()}
        fact: dict[str, Any] = {
            "name": str(name), "rows": len(s), "blank": int(s.isna().sum()), "written": written, "words": words,
            "kinds": int(values.nunique()), "zeros": None, "low": None, "mid": None, "high": None,
        }  # fmt: skip
        # 빈칸 가운데 '-'·None 처럼 글자로 적혀 있던 것을 뺀 나머지가 정말 비어 있던 칸이다
        # 숫자 열에 섞인 글자('X')도 빈 것으로 읽히지만, 비어 있던 칸이 아니다
        bad = note.get("bad_numbers") or {}
        fact["unread"], fact["unread_texts"] = int(bad.get("count") or 0), [str(x) for x in bad.get("examples") or []]
        fact["empty"] = max(0, fact["blank"] - sum(written.values()) - fact["unread"])
        if is_number(s) and len(values):
            v = values.to_numpy(dtype=float)
            v = v[np.isfinite(v)]
            fact["zeros"] = int((v == 0).sum())
            if len(v):
                fact.update(low=float(v.min()), mid=float(np.median(v)), high=float(v.max()))
        counts = values.value_counts().head(2)
        fact["common"] = [[_convert_to_plain(k), int(n)] for k, n in counts.items()]
        out.append(fact)
    return out


MAX_KINDS_TOGETHER, ENOUGH_PER_KIND = 20, 5


def find_blanks_from_join(df: pd.DataFrame, joined: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """이어 붙인 표에 짝이 없어서 생긴 빈칸. {열: {"part": 표, "here": 그런 줄}}.

    붙인 열이 모두 빈 줄이 짝이 없는 줄이다.
    """
    out: dict[str, dict[str, Any]] = {}
    for j in joined:
        columns = [c for c in j["columns"] if c in df.columns]
        if j.get("match", 1) >= 1 or not columns:
            continue
        lonely = int(df[columns].isna().all(axis=1).sum())
        # 붙인 열이 하나뿐이면 원래 빈 칸과 구별할 수 없어, 짝이 없는 줄 수(match)를 넘지 않게 센다
        lonely = min(lonely, round((1 - j["match"]) * len(df)))
        if lonely:
            out |= {c: {"part": j["part"], "here": lonely} for c in columns}
    return out


def find_blank_links(df: pd.DataFrame, columns: list[str]) -> dict[str, dict[str, Any]]:
    """빈칸이 있는 열마다, 빈 줄이 다른 열과 꼭 맞아떨어지는 곳. {열: {"same": [열], "when": [[열, 값]]}}.

    same: 비어 있는 줄이 똑같은 열. when: 그 값인 줄은 모두 비고, 빈 줄은 모두 그 값인 (열, 값).
    kinds: 여러 값에 걸쳐 그런 곳 (열, [값], 그 값인 줄, 그 가운데 빈 줄) — 재료가 강철·벽돌인 다리에만 비는 덮개 두께.
    near: 꼭은 아니지만 거의 그런 곳 (열, 값, 그 값인 줄, 그 가운데 빈 줄) — 몇 줄 어긋났다고 사실을 버리지 않는다.
    """
    holes = {c: df[c].isna().to_numpy() for c in columns}
    holes = {c: m for c, m in holes.items() if m.any() and not m.all()}
    few = [c for c in columns if df[c].nunique() <= FEW_KINDS]
    coded = {d: pd.factorize(df[d]) for d in few} if holes else {}
    out: dict[str, dict[str, Any]] = {}
    for c, mask in holes.items():
        same = [d for d, m in holes.items() if d != c and np.array_equal(m, mask)]
        rows, when, near, some = int(mask.sum()), [], [], []
        for d, (codes, kinds) in coded.items():
            if d == c or not len(kinds):
                continue
            inside = np.bincount(codes[mask & (codes >= 0)], minlength=len(kinds))
            top = int(inside.argmax())
            hit, whole = int(inside[top]), int((codes == top).sum())
            if hit == rows == whole:
                when.append([str(d), _convert_to_plain(kinds[top])])
            # 그 값이 아닌 줄은 거의 차 있어야 까닭이다 — 거의 다 빈 열은 어떤 흔한 값과도 겹친다
            elif whole < NEARLY * len(df) and (
                min(hit / rows, hit / whole, 1 - (rows - hit) / (len(df) - whole)) >= NEARLY
            ):
                near.append([str(d), _convert_to_plain(kinds[top]), whole, hit])
            elif len(kinds) <= MAX_KINDS_TOGETHER:
                every = np.bincount(codes[codes >= 0], minlength=len(kinds))
                full = inside >= NEARLY * every
                whole, hit = int(every[full].sum()), int(inside[full].sum())
                if (
                    1 < full.sum() < len(kinds)
                    and every.min() >= ENOUGH_PER_KIND  # 줄이 몇 안 되는 값은 우연히 모두 비기도 한다
                    and hit >= NEARLY * rows
                    and rows - hit <= (1 - NEARLY) * (len(df) - whole)
                ):
                    some.append([str(d), [_convert_to_plain(kinds[i]) for i in np.flatnonzero(full)], whole, hit])
        near.sort(key=lambda x: -x[3] / (rows + x[2] - x[3]))
        out[c] = {"rows": rows, "same": same, "when": when[:3], "near": near[:1], "kinds": some[:1]}
    return out


SPIKE = 2.5  # 가장 흔한 값이 둘째의 이만큼을 넘어야 두드러진 것이다


def find_common_values(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """값의 종류가 많은 숫자 열의 가장 흔한 값 — 둘째로 흔한 값보다 두드러지게 많은 것부터."""
    seen = [f for f in facts if f["mid"] is not None and f["kinds"] >= MANY_KINDS and f["common"]]

    def measure_prominence(f: dict[str, Any]) -> float:
        second = f["common"][1][1] if len(f["common"]) > 1 else 1
        return f["common"][0][1] / max(1, second)

    # 둘째 값과 비슷하게 나온 값은 몰린 것이 아니다 — 이상한 점이 없는 표에서는 묻지 않는다
    # 다만 그 값만 소수점이 길면(36.7 들 사이의 36.7042) 계산해 채운 값일 수 있어, 덜 몰려도 보인다
    def has_finer_values(f: dict[str, Any]) -> bool:
        digits = [len(f"{float(v):.10f}".rstrip("0").partition(".")[2]) for v, _ in f["common"]]
        return len(digits) > 1 and digits[0] >= max(digits[1:]) + 2

    seen = [
        f for f in seen
        if f["common"][0][1] >= max(8, 0.005 * f["rows"]) and (measure_prominence(f) >= SPIKE or has_finer_values(f))
    ]  # fmt: skip

    seen.sort(key=measure_prominence, reverse=True)
    return [
        {"name": f["name"], "value": f["common"][0][0], "rows": f["common"][0][1],
         "next": f["common"][1][1] if len(f["common"]) > 1 else 0, "share": f["common"][0][1] / max(1, f["rows"])}
        for f in seen
    ]  # fmt: skip


_PRICE = re.compile(
    r"(?i)요금|가격|금액|단가|비용|(?<![설장준성대예정소수])비(?:[\W_\d]|\Z)"
    r"|(?:^|[\W_])(?:price|fee|fare|cost|amount|amt)s?(?:$|[\W_])|(?:^|[\W_])charges?\Z"
)


def _is_rounder(value: Any, others: pd.Series) -> bool:
    """그 값이 다른 값들보다 딱 떨어지는지 — 끝에 0 이 더 많다(3120 · 4510 사이의 3000)."""
    seen = others.dropna().head(500)
    digits = min(6, max((len(f"{float(v):.6f}".rstrip("0").partition(".")[2]) for v in seen), default=0))

    def count_ending_zeros(v: Any) -> int:
        text = str(int(round(abs(float(v)) * 10**digits)))
        return len(text) - len(text.rstrip("0"))

    return bool(len(seen)) and count_ending_zeros(value) > float(np.median([count_ending_zeros(v) for v in seen]))


def _is_sorted_by(values: pd.Series) -> bool:
    """값의 크기대로 줄을 세웠는지."""
    steps = np.diff(values.dropna().to_numpy(dtype=float))
    return bool(len(steps)) and max((steps >= 0).mean(), (steps <= 0).mean()) >= 0.98


def find_only_place(df: pd.DataFrame, here: pd.Series, columns: Iterable[str]) -> dict[str, Any] | None:
    """이상한 줄이 한 대상(기계·지점)에만 있나. {"column", "at", "share"}. 그 기계가 고장 났다는 단서다.

    종류가 많은 숫자 열은 0 일 때만 본다 — 다른 양까지 함께 0 이면 고장이 아니라 쉰 날이다.
    """
    best = None
    for c in columns:
        if c not in df.columns or df[c].nunique() < 3 or here.sum() < 10:
            continue
        if df[c].nunique() > 60 and not (is_number(df[c]) and (df.loc[here, c] == 0).mean() >= 0.95):
            continue
        rows = df.loc[here, c].value_counts(normalize=True)
        usual = float((df[c] == rows.index[0]).mean()) if len(rows) else 1.0
        if len(rows) and rows.iloc[0] >= 0.95 and usual <= 1 / 3 and (best is None or usual < best["usual"]):
            best = {"column": c, "at": format_as_text(rows.index[0]), "share": float(rows.iloc[0]), "usual": usual}
    return best


def find_crowded_places(df: pd.DataFrame, name: str, value: Any, columns: Iterable[str]) -> dict[str, Any] | None:
    """흔한 값이 몇몇 대상(기계·지점)에만 몰려 있나. {"column", "at": [대상], "share": 그 대상들의 몫, "stuck"}.

    stuck: 그 대상의 기록을 차례로 놓으면 그 값만 쭉 이어진다 — 멈춘 기계다. 드문드문 섞였으면 정액 요금일 수도 있다.
    다른 값보다 딱 떨어지는 값(3000원)은 이어져도 새로 정한 정액일 수 있고, 값의 크기로 줄을 세운 표에서는 무엇이든
    이어지므로 멈춘 것으로 보지 않는다.

    그 대상의 다른 줄에서는 값이 제각각이어야 한다 — 상품마다 정해진 값(정가)은 몰린 것이 아니다.
    """
    here = (df[name] == value).to_numpy(dtype=bool, na_value=False)
    best = None
    for c in columns:
        if c == name or c not in df.columns or not 8 <= df[c].nunique() <= max(8, len(df) // 20):
            continue
        rows, total = df.loc[here, c].value_counts(), df[c].value_counts()
        at = list(rows.index[:3][rows.iloc[:3] >= 0.1 * here.sum()])
        share, usual = float(rows[at].sum() / max(1, here.sum())), float(total[at].sum() / len(df))
        if not at or share < 0.8 or share < 3 * usual:
            continue
        others = df.loc[df[c].isin(at) & ~here].groupby(c, observed=True)[name].nunique()
        if len(others) == len(at) and others.min() >= 10 and (best is None or share > best["share"]):
            runs = sum(int((x & ~x.shift(fill_value=False)).sum()) for x in (pd.Series(here[df[c] == v]) for v in at))
            own = df.loc[df[c].isin(at)]
            stuck = (
                runs <= 0.1 * int(rows[at].sum())
                and not _PRICE.search(name)  # 요금은 딱 떨어지지 않아도(29.99) 정액일 수 있다
                and not _is_rounder(value, own.loc[own[name] != value, name])
                and not any(_is_sorted_by(own.loc[own[c] == v, name]) for v in at)
            )
            best = {"column": c, "at": [format_as_text(v) for v in at], "share": share, "stuck": stuck}
    return best


def count_far_rows(df: pd.DataFrame, columns: list[str]) -> dict[str, dict[str, Any]]:
    """숫자 열마다 가운데 절반의 폭에서 1.5배 넘게 벗어난 줄 수(상자그림의 흔한 잣대). 틀렸다는 뜻은 아니다."""
    out = {}
    for c in columns:
        if not is_number(df[c]) or df[c].nunique() < 3:
            continue
        if df[c].nunique() <= MAX_POINTS and (df[c].dropna() % 1 == 0).all():  # 1~5 점의 1점은 먼 값이 아니다
            continue
        v = df[c].dropna().to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        q1, q3 = np.percentile(v, [25, 75])
        wide = 1.5 * (q3 - q1)
        low, high = v < q1 - wide, v > q3 + wide
        if wide and (low.any() or high.any()):
            out[c] = {"low": int(low.sum()), "high": int(high.sum())}
    return out


def group_columns_by_kind(df: pd.DataFrame, facts: list[dict[str, Any]]) -> dict[str, list[str]]:
    """형식마다 열 이름."""
    names = {"number": "숫자", "date": "날짜", "category": "글자", "text": "긴 글", "empty": "빈 열"}
    out: dict[str, list[str]] = {}
    for c in facts:
        out.setdefault(names.get(c.get("kind", ""), "글자"), []).append(c["name"])
    return out


def _convert_to_plain(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    return value.item() if hasattr(value, "item") else value


# 누가 보아도 같은 뜻인 값 — 무슨 뜻인지 묻지 않는다
_PLAIN_CODES = ({"y", "n"}, {"t", "f"}, {"yes", "no"}, {"m", "f"}, {"o", "x"}, {"a", "b", "o", "ab"}, {"am", "pm"})
_CODE = re.compile(r"-?\d{1,3}(?:\.0)?|[A-Za-z][A-Za-z0-9+-]{0,2}")
MAX_CODES = 12
# 비율과 시각은 방향을 물을 것이 없다. '효율 점수'처럼 점수라고 적었으면 점수다
_SHARE = re.compile(r"(?i)[율률](?:\W|\Z)|비율|퍼센트|%|시간대|시각|(?:^|[\W_])(?:rate|ratio|percent|pct)(?:[\W_]|\Z)")
_SCORE = re.compile(r"(?i)점수|척도|정도|평점|만족|태도|(?:^|[\W_])(?:score|rating)(?:[\W_]|\Z)")
MAX_POINTS = 11  # 0~10 점, 1~7 점처럼 단계로 매긴 점수의 가장 많은 단계 수
_COUNTED = re.compile(
    r"(?:건수|횟수|개수|대수|명수|인원수?|마리 ?수|[가-힣] 수|"
    r"[가-힣]{2,}(?<![점지교우변계함상정접누방필특이보회검])수)(?:\s*[(\[].*)?\Z"
)


def is_count(values: pd.Series, meaning: str) -> bool:
    """0·1·2 가 종류의 번호가 아니라 센 수인지 — 뜻이나 이름이 '…건수'이고 값이 0 이상의 빈틈없는 정수일 때만."""
    v = values.dropna()
    said = (re.sub(r"['\"‘’]", "", str(t or "")).strip() for t in (meaning, values.name))
    if not is_number(values) or v.empty or not any(map(_COUNTED.search, said)):
        return False
    return bool((v >= 0).all() and (v % 1 == 0).all() and v.min() <= 1)


_KIND = re.compile(r"(?:코드|번호)(?:\s*[(\[].*)?\Z|(?:\A|[_\s])(?:code|cd|no|id)\Z", re.IGNORECASE)


_YES = {"예", "네", "y", "yes", "true", "t", "o", "1", "유", "있음", "함", "했음"}
_NO = {"아니요", "아니오", "n", "no", "false", "f", "x", "0", "무", "없음", "안함", "안 함", "안했음"}


def is_yes_no(values: Iterable[Any]) -> bool:
    """적힌 값이 예와 아니요의 짝 하나뿐인지."""
    words = {str(v).strip().lower().removesuffix(".0") for v in values}
    return len(words) == 2 and bool(words & _YES) and bool(words & _NO)


def is_category_number(meaning: str, name: str = "") -> bool:
    """숫자로 적혔어도 크기가 아니라 무엇인지를 가리키는 열인지. 뜻을 모를 때만 이름으로 본다."""
    return bool(_KIND.search(re.sub(r"['\"‘’]", "", meaning or name).strip()))


_SPLIT = re.compile(
    r"(?:train(?:ing)?|test(?:ing)?|valid(?:ation)?|val|dev|holdout|(?:학습|훈련|시험|검증|평가|테스트)(?:용|셋|세트|데이터)?)",
    re.IGNORECASE,
)


def is_split_ready(values: pd.Series) -> bool:
    """적힌 값이 모두 학습용·시험용을 가리키는 말인지. '시험' 하나만 적힌 열은 다른 뜻일 수 있어 둘 이상일 때만."""
    kinds = {str(v).strip() for v in values.dropna().unique()}
    return len(kinds) >= 2 and all(map(_SPLIT.fullmatch, kinds))


_DAY = re.compile(r"(?:[가-힣](?:일자|일시|날짜)|[가-힣]{2}일|(?:\A|[_\s])(?:date|dt))\Z", re.IGNORECASE)


def is_not_a_date(values: pd.Series, told: str, name: str) -> bool:
    """날짜라고 이름 붙었거나 날짜로 알려졌는데 날짜로 읽을 수 없는 숫자만 적힌 열인지('근무일 20'은 센 날수라 뺀다)."""
    if not is_number(values) or not (told == "date" or _DAY.search(name.strip())):
        return False
    v = values.dropna()
    if v.empty or v.median() <= 366:
        return False
    days = v.between(19000101, 21001231) | v.between(190001, 210012) | v.between(1900, 2100) | v.between(20000, 60000)
    return bool(days.mean() < 0.5 and not v.between(9e8, 2e9).all() and not v.between(9e11, 2e12).all())


# 뜻이 이 말로 끝날 때만이다. '불만족 사유 코드'·'등급 산정 기관 번호'는 매긴 단계가 아니다
# '난이도·숙련도·위험도'처럼 석 자 넘는 '-도'도 매긴 단계다('건축연도·주용도·실내온도'는 아니다)
_GRADED = re.compile(r"(?:등급|점수|단계|척도|수준|평점|만족|정도|순위|[가-힣]{2,}(?<![연년용온습각속위경빈])도)\Z")


def is_step_scale(values: pd.Series, k: dict[str, Any]) -> bool:
    """1~7 등급처럼 빈틈없이 매긴 단계인지. 값마다의 뜻이 아니라 클수록 무엇이 큰지를 알면 되는 열이다."""
    v = values.dropna()
    if not is_number(values) or not 3 <= v.nunique() <= MAX_POINTS or not (v % 1 == 0).all():
        return False
    said = re.sub(r"[(\[][^)\]]*[)\]]|['\"‘’]", "", k.get("meaning") or "").strip()
    return bool(_GRADED.search(said)) and v.max() - v.min() == v.nunique() - 1


# 재거나 붙인 것이라 클수록 무엇이 큰지 말 자체에 있는 뜻('콩알 크기(체 번호)'). 점수의 방향을 물을 것이 없다
_MEASURED = re.compile(r"(?:크기|길이|높이|깊이|너비|폭|두께|무게|부피|거리|나이|시간|기간|개월|번호|호수|층수?)\Z")


def find_point_scales(df: pd.DataFrame, known: dict[str, dict[str, Any]], skip: Iterable[str]) -> list[str]:
    """단계로 매긴 점수(1~7)인데 클수록 무엇이 큰지 뜻에 적혀 있지 않은 열. 값만 보아서는 방향을 알 수 없다."""
    skip, out = set(skip), []
    for c in map(str, df.columns):
        k = known.get(c) or {}
        scored = k.get("type") == "rate" or is_step_scale(df[c], k)
        if c in skip or k.get("codes") or not scored or "수록" in (k.get("meaning") or ""):
            continue
        if _MEASURED.search(re.sub(r"[(\[][^)\]]*[)\]]", "", k.get("meaning") or "").strip()):
            continue
        said = f"{c} {k.get('meaning') or ''}"
        if _SHARE.search(said) and not _SCORE.search(said):
            continue
        v = df[c].dropna()
        whole = is_number(df[c]) and 3 <= v.nunique() <= MAX_POINTS and (v % 1 == 0).all()
        if whole and v.max() - v.min() < MAX_POINTS:
            out.append(c)
    return out


TOLD = "told"  # 사람이 뜻을 새로 적어 종류를 모르는 열


def find_coded_columns(df: pd.DataFrame, known: dict[str, dict[str, Any]], skip: Iterable[str]) -> dict[str, list[str]]:
    """{열: 값들} — 값이 기호뿐이라 무엇을 가리키는지 값만 보고는 알 수 없는 열.

    숫자는 종류를 적은 열로 읽혔거나 사람이 뜻을 새로 적었을 때만 본다(횟수·점수의 1·2·3 은 그대로 뜻이 있다).
    예·아니오를 0·1 로 적은 열은 뺀다.
    """
    skip, out = set(skip), {}
    for c in map(str, df.columns):
        kind = (known.get(c) or {}).get("type") or ""
        if c in skip or c not in known or kind in ("date", "id", "count", "amount", "rate"):
            continue
        values = df[c].dropna().unique()
        if not 2 <= len(values) <= MAX_CODES:
            continue
        texts = sorted((format_as_text(v) for v in values), key=lambda t: (len(t), t))
        numbers = all(re.fullmatch(r"-?\d+(?:\.0)?", t) for t in texts)
        plain = {t.lower() for t in texts}
        if numbers and (kind not in ("category", "yesno", TOLD) or kind == "yesno" and plain == {"0", "1"}):
            continue
        if all(map(_CODE.fullmatch, texts)) and not any(plain <= p for p in _PLAIN_CODES):
            out[c] = texts
    return out


# 이름에 적힌 단위 → 흔히 대신 적는 단위와, 그 단위로 적으면 몇 배로 커지는지
_OTHER_UNITS: dict[str, list[tuple[str, float]]] = {
    "kg": [("g", 1000)], "t": [("kg", 1000)], "톤": [("kg", 1000)], "l": [("mL", 1000)], "리터": [("mL", 1000)],
    "km": [("m", 1000)], "m": [("cm", 100), ("mm", 1000)], "g": [("kg", 1e-3)], "ml": [("L", 1e-3)],
    "원": [("천원", 1e-3), ("만원", 1e-4)],  # mm·cm 는 본디 작은 수를 적는 단위라 보지 않는다
}  # fmt: skip
_NAMED_UNIT = re.compile(r"(?:[_\s(\[])(kg|km|ml|톤|리터|원|[tlmg])[)\]]?$", re.IGNORECASE)


def find_unit_suspects(df: pd.DataFrame, columns: Iterable[str]) -> list[dict[str, Any]]:
    """이름의 단위가 맞는지 확인해 볼 열 — 큰 단위인데 10 단위로 딱 떨어지는 큰 수, 작은 단위인데 소수가 붙은 작은 수.

    큰 단위로 재면 끝자리가 고르게 나온다. 끝이 0 으로만 떨어지는 2400kg 은 2400g 을 그대로 적은 것일 수 있다.
    """
    out = []
    for c in map(str, columns):
        m = _NAMED_UNIT.search(c)
        if not m or not is_number(df[c]):
            continue
        v = df[c].dropna().astype(float)
        v = v[v > 0]
        if len(v) < 20 or v.nunique() < 8:
            continue
        others = _OTHER_UNITS[m[1].casefold()]
        middle = float(v.median())
        large = [o for o in others if o[1] > 1] if middle >= 100 and (v % 10 == 0).mean() >= 0.95 else []
        tiny = [o for o in others if o[1] < 1] if middle < 100 and (v % 1 != 0).mean() >= 0.5 else []
        if large or tiny:
            out.append({"column": c, "unit": m[1], "middle": middle, "others": large or tiny})
    return out


def find_fitting_unit(x: dict[str, Any], said: dict[str, Any]) -> dict[str, Any] | None:
    """값을 못 본 채 짐작한 흔한 크기와 견주어, 다른 단위로 적었다고 볼 때만 그 단위. 열 배쯤은 짐작의 오차다."""
    try:
        low, high = sorted(float(said[k]) for k in ("low", "high"))
    except (KeyError, TypeError, ValueError):
        return None
    if low <= 0 or max(x["middle"] / high, low / x["middle"]) < 30:
        return None
    times = x["middle"] / (low * high) ** 0.5
    unit, factor = min(x["others"], key=lambda o: abs(np.log(times / o[1])))
    return {"unit": unit, "times": factor} if 0.2 <= times / factor <= 5 else None
