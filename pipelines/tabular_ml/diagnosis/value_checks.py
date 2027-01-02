"""이상한 값 찾기 — 무응답 표시, '재지 않음'을 뜻하는 0, 있을 수 없는 값, 표시 없이 섞인 단위, 잘라 적은 최댓값.

여기서는 의심만 한다. 실제 값인지는 자료만으로 알 수 없어 사람에게 묻는다(``value_questions``).
헛경보를 막는 원칙: 값 하나만 보지 않고 **나머지 값과 얼마나 동떨어져 있는지, 얼마나 유난히 잦은지**를 함께 본다.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.calculation_cache import cache_by_content
from pipelines.tabular_ml.diagnosis.column_names import is_named_like


class Counted(NamedTuple):
    """숫자 열을 값마다 센 것. 작은 값부터. 빈 값과 무한대는 뺀다."""

    values: np.ndarray
    times: np.ndarray

    @property
    def total(self) -> int:
        return int(self.times.sum())

    def drop_codes(self, codes: list[float]) -> Counted:
        keep = ~np.isin(self.values, codes)
        return Counted(self.values[keep], self.times[keep])


def count_values(s: pd.Series) -> Counted:
    v = s.to_numpy(dtype=float, na_value=np.nan)
    values, times = np.unique(v[np.isfinite(v)], return_counts=True)
    return Counted(values, times)


# ---------------------------------------------------------------------------
# 무응답 표시
# ---------------------------------------------------------------------------
_PRICE_NAME = re.compile(r"(?i)가격|단가|금액|요금|매출|price|amount|cost|fee|charge|fare|revenue|sales")
_SIGNED = re.compile(
    r"(?i)증감|증가|감소|변화|변동|차이|편차|성장|손익|이익|수익|마진|잔액|잔고|순|환불|조정|할인액|온도|기온|체감|고도|해발|"
    r"change|diff|delta|growth|profit|margin|net|balance|return|adjust|refund|temp|elevation|altitude|score|index|z_|log"
)


def _is_code_like(v: float) -> bool:
    """9·88·999·-99.9 처럼 같은 숫자만 되풀이한 값, 또는 -1."""
    digits = f"{abs(v):.10g}".replace(".", "")
    return v == -1 or (set(digits) in ({"9"}, {"8"}, {"7"}) and (len(digits) > 1 or digits == "9"))


def _is_in_code_run(v: float, top: float) -> bool:
    """가장 바깥 값이 99 일 때의 97·98, 99 옆의 88·77 처럼 표시 여러 개를 나란히 쓴 것."""
    near = v == int(v) and abs(v) > 6 and 0 < abs(top) - abs(v) <= 3
    return (near or _is_code_like(v)) and len(f"{abs(v):.15g}") == len(f"{abs(top):.15g}")


def find_missing_codes(c: Counted, name: str = "") -> list[float]:
    """무응답 표시로 보이는 값들. 나머지 값에서 홀로 떨어져 되풀이되는 값만 고른다."""
    if len(c.values) < 3:
        return []
    whole = bool((c.values % 1 == 0).all())
    if len(c.values) == 3:  # 0·1·9, 1·2·9 처럼 예/아니오 옆의 9 만 의심한다 (-1·0·1 은 흔한 분류다)
        two = [v for v in c.values if v == -1 or not _is_code_like(v)]
        if two not in ([0, 1], [1, 2]):
            return []
    strict = not whole or bool(is_named_like(_PRICE_NAME, name))
    found = _find_codes_above(c.values, c.times, strict)
    found += _find_codes_below(c.values, c.times, strict, bool(is_named_like(_SIGNED, name)))
    return sorted(found)


def _measure_spread(values: np.ndarray, times: np.ndarray) -> float:
    """가장 바깥 1%씩을 뺀 나머지 값의 폭."""
    low, high = np.interp(np.array([0.01, 0.99]) * times.sum(), np.cumsum(times), values)
    return max(float(high - low), 1e-12)


def _find_codes_above(uniq: np.ndarray, k: np.ndarray, strict: bool) -> list[float]:
    """큰 쪽 끝에서 동떨어진 표시들."""
    n, best = int(k.sum()), []
    for size in range(1, min(4, len(uniq) - 2) + 1):
        tail, rest, rest_k = uniq[-size:], uniq[:-size], k[:-size]
        coded = _is_code_like(tail[-1]) and all(_is_in_code_run(v, tail[-1]) for v in tail[:-1])
        if not coded or tail[0] <= 0:
            break
        times, gap = int(k[-size:].sum()), float(tail[0] - rest[-1])
        steps = np.diff(rest[-6:])
        step = float(steps.max()) if len(steps) else 0.0
        near = float(np.median(rest_k[-5:]))
        far = gap >= max(_measure_spread(rest, rest_k), step) and gap > 2 * step
        if far and (times >= 2 or gap >= 5 * _measure_spread(rest, rest_k)):
            best = list(tail)
        elif not strict and gap >= 2 and gap > step and times >= 0.01 * n:
            few = len(rest) <= 12 and rest[0] in (0, 1) and (np.diff(rest) == 1).all()  # 1~5 점 옆의 9
            alone = gap >= 10 * step and times >= 1.5 * near or gap >= 3 * step and times >= 3 * near
            # 99·999 처럼 9 로만 된 값이 멀리 떨어져 있으면 드물어도 의심한다(나이 18~65 옆의 99 가 2%) — 묻기만 한다
            nines = len(tail) == 1 and tail[0] >= 99 and set(str(int(tail[0]))) == {"9"}
            if few or alone or times >= 5 * near or (nines and gap >= 10 * step and times >= 0.5 * near):
                best = list(tail)
    return [float(v) for v in best]


def _find_codes_below(uniq: np.ndarray, k: np.ndarray, strict: bool, signed: bool) -> list[float]:
    """작은 쪽 끝의 음수 표시들(-1·-9·-200·-999)."""
    n, best = int(k.sum()), []
    for size in range(1, min(4, len(uniq) - 2) + 1):
        tail, rest, rest_k = uniq[:size], uniq[size:], k[size:]
        if tail[-1] >= 0:
            break
        coded = all(_is_code_like(v) or _is_in_code_run(v, tail[0]) for v in tail)
        times, gap = int(k[:size].sum()), float(rest[0] - tail[-1])
        steps = np.diff(rest[:6])
        step = float(steps.max()) if len(steps) else 0.0
        near = float(np.median(rest_k[:5]))
        enough = times >= max(5, min(0.005 * n, 50))
        far = gap >= max(_measure_spread(rest, rest_k), step) and gap > 2 * step
        if not coded:  # -200 처럼 모양으로는 알 수 없는 표시. 나머지가 모두 0 이상인데 음수 하나만 되풀이된다
            whole = size == 1 and rest[0] >= 0 and tail[0] == int(tail[0]) and len(rest) >= 15 and not signed
            if enough and (far or whole and gap > 2 * step and times >= 5 * near):
                best = list(tail)
            if size > 1:
                break
            continue
        if far and (times >= 2 or gap >= 5 * _measure_spread(rest, rest_k)):
            best = list(tail)
        elif rest[0] >= 0 and times >= 3 and (enough or not strict and times >= 0.002 * n):
            # 기온처럼 0 아래로 자연스럽게 이어지는 열이면 -1 도 0 보다 드물고, 0 도 가운데 값보다 드물다
            tapering = tail[0] == -1 and rest[0] <= 1 and k[size] < 0.5 * k.max() and times <= k[size]
            if not tapering and not (signed and times < 5 * near):
                best = list(tail)
        elif gap >= 2 and gap > 3 * step and enough and times >= 5 * near:  # 음수가 있는 열에서 유난히 잦은 -99
            best = list(tail)
    return [float(v) for v in best]


# ---------------------------------------------------------------------------
# '재지 않음'을 뜻하는 0
# ---------------------------------------------------------------------------
_NEVER_ZERO = re.compile(
    r"(?i)혈압|혈당|맥박|심박|호흡수|체온|체질량|체중|몸무게|신장$|^키$|키\(|콜레스테롤|헤모글로빈|혈색소|인슐린|피부\s*두께|"
    r"기압|산소\s*포화도|수축기|이완기|중성\s*지방|혈소판|백혈구|적혈구|triglycerid|platelet|(?:^|_)(?:sbp|dbp|wbc|rbc)(?:$|_)|blood_?\s?pressure|(?:^|_)bp(?:$|_)|systolic|diastolic|bmi$|^bmi|glucose|insulin|"
    r"heart_?\s?rate|pulse|cholesterol|h(?:a)?emoglobin|skin_?\s?thickness|body_?\s?(?:mass|weight|temp)|"
    r"(?:^|_)(?:height|weight)(?:$|_)|resp(?:iratory)?_?rate|spo2"
)
_ZERO_IS_FINE = re.compile(
    r"(?i)금액|요금|매출|구매|횟수|건수|개수|수량|회수|잔액|할인|마일리지|포인트|일수|개월|경력|투여|감량|"
    r"증감|변화|보너스|상여|count|cnt|num_|amount|fee|charge|fare|sales|revenue|balance|discount|days|months|years|"
    r"tenure|visits|orders|loss|lost|gain|dose|change|diff|delta|bonus|added|extra|lift|"
    r"배송비|운임|수수료|지연|연체|인원|delay|overdue|"
    # 대기압 · 대기온도 · shipping_weight 는 기다림이나 배송비가 아니다 — 뒤에 시간 · 사람 · 돈이 올 때만
    r"대기[\s_]?(?:시간|인원|건수|일수|자수|(?:초|분|일|자|열|건)(?![가-힣])|$)|wait(?:ing)?(?:[\s_]?(?:time|sec|min|hour|day|list|count)|$)|"
    r"shipping[\s_]?(?:cost|fee|price|charge|$)"
)


# 센 수의 0 은 '하나도 없음'이다. 아이가 없는 집이 많고 한 명보다 두 명인 집이 많아도 그렇다
_COUNTS = re.compile(
    r"(?i)(?:(?<![점지교우])수|인원|보유|운동일)(?:\s*[(\[].*|[_ ]?[명대건회개일])?\Z"
    r"|(?:^|[\W_])(?:n|cnt|count|visits)\Z"
)


def _is_apart_from_scale(zeros: int, rest: np.ndarray, times: np.ndarray) -> bool:
    """1·2·3 … 으로 매긴 점수에서 0 만 따로 솟았나 — 0 이 많고, 1 은 드물고, 그 위에서 다시 많아진다.

    횟수라면 0 에서 멀어질수록 줄어든다. 사이가 꺼졌다면 0 은 점수가 아니라 '매기지 않음'일 수 있다.
    """
    whole = 4 <= len(rest) <= 10 and np.array_equal(rest, np.arange(1, len(rest) + 1))
    return bool(whole and zeros >= 2 * times[0] and times[1:].max() >= 1.5 * times[0] and zeros >= 30)


def find_zero_as_missing(c: Counted, name: str) -> str | None:
    """0 이 '재지 않음'일 수 있는지. sure: 이름으로 보아 0 이 될 수 없다 / maybe: 0 만 홀로 떨어져 있다 / None."""
    at = np.searchsorted(c.values, 0.0)
    if at >= len(c.values) or c.values[at] != 0 or at > 0:
        return None
    zeros, rest, k = int(c.times[0]), c.values[1:], c.times[1:]
    if zeros < 2 or k.sum() < 30:
        return None
    fine = is_named_like(_ZERO_IS_FINE, name)
    several = fine or re.match(r"(?i)(?:n|num|number)[\W_]", name)
    counted = _COUNTS.search(name) or several and not is_named_like(_SCALE_NAME, name)
    if _is_apart_from_scale(zeros, rest, k) and not counted:
        return "maybe"
    if len(rest) < 10 or fine:
        return None
    low, mid, high = float(rest[0]), *np.interp(np.array([0.5, 0.99]) * k.sum(), np.cumsum(k), rest)
    if is_named_like(_NEVER_ZERO, name):
        return "sure" if low >= 0.02 * mid else None
    step = float(np.median(np.diff(rest[:10])))
    # 나머지 값이 0 에서 멀리 떨어져 모여 있어야 한다. 금액처럼 0 근처까지 이어지는 열은 0 이 실제 값이다
    lonely = low >= 0.1 * mid and high <= 20 * low and low >= 5 * step and len(rest) >= 15
    return "maybe" if lonely and zeros <= 0.6 * c.total else None


# ---------------------------------------------------------------------------
# 이름으로 보아 있을 수 없는 값
# ---------------------------------------------------------------------------
_PERCENT = "비율"
FAR_OFF = "동떨어진 값"
BY_MEANING = "열의 뜻에 맞는 값"
MISREAD = 0.9  # 이보다 많이 벗어나면 값이 아니라 우리가 열을 잘못 읽은 것이다
DOUBTFUL = 0.2  # 벗어난 값이 0·999 같은 표시 하나가 아니라 여러 가지이고 이보다 많으면, 뜻을 잘못 짐작했기 쉽다
# (이름, 가장 작은 값, 가장 큰 값, 쉬운 말, 물리적으로 있을 수 없는지)
_RULES: tuple[tuple[re.Pattern[str], float, float, str, bool], ...] = (
    (re.compile(r"(?i)(?<!average)(?<!mean)(?:^|_|\b)age$|^나이$|연령$|^만\s?나이$"), 0, 120, "나이", True),
    (re.compile(r"(?i)^위도$|(?:^|_)(?:lat|latitude)$"), -90, 90, "위도", True),
    (re.compile(r"(?i)^경도$|(?:^|_)(?:lon|lng|longitude)$"), -180, 180, "경도", True),
    (re.compile(r"(?:^|_)pH$|^ph$|산도$|^수소이온"), 0, 14, "산도(pH)", True),
    (re.compile(r"(?i)체온|body_?\s?temp"), 25, 45, "사람의 체온", True),
    (re.compile(r"(?i)심박|맥박|heart_?\s?rate|(?:^|_)pulse(?:$|_)"), 10, 300, "심박수", True),
    (
        re.compile(r"(?i)혈압|수축기|이완기|blood_?\s?pressure|systolic|diastolic|(?:^|_)(?:s|d)?bp(?:$|_)"),
        10, 350, "혈압", True,
    ),
    (re.compile(r"(?i)체질량|(?:^|_)bmi(?:$|_)"), 5, 150, "체질량지수", True),
    (re.compile(r"(?i)산소\s*포화도|spo2"), 0, 100, _PERCENT, True),
    (re.compile(r"(?i)^기온|외기\s*온도|air_?temp|outdoor_?temp"), -100, 140, "기온", True),
    (re.compile(r"(?i)^학점|평균\s*평점|(?:^|_)gpa$"), 0, 5, "학점", True),
    (re.compile(r"(?i)^(?:월|month|mon)$|(?<!per)(?<!of)_month$"), 0, 12, "월", True),
    (re.compile(r"(?i)^(?:시|시간대|hour|hh)$|(?<!per)_hour$"), 0, 24, "시각", True),
    (
        re.compile(
            r"(?i)수면\s*시간|하루\s*수면|(?:하루|일일|1일|일평균).{0,8}시간$|sleep_?\s?(?:hours?|hrs?|duration)|"
            r"(?:hours?|hrs?)_?\s?(?:of_?\s?)?sleep|(?:hours?|hrs?)_?\s?(?:per|a)_?\s?day|daily_\w*?_?(?:hours?|hrs?)$"
        ),
        0, 24, "하루 안의 시간", True,
    ),
    (
        re.compile(r"(?i)습도|humidity|(?:^|_)(?:battery|soc)(?:_(?:level|pct|percent|soc)|$)|배터리\s*(?:잔량|율)"),
        0, 100, _PERCENT, True,
    ),
    (re.compile(r"(?i)(?:^|[_.\s])(?:year|yr)(?:$|[_.\s])|연도$|년도$|연식$|년식$"), 1000, 2100, "연도", True),
    (
        re.compile(
            r"(?i)할인율|점유율|참석률|출석률|합격률|불량률|응답률|완료율|이용률|공실률|졸업률|확률|백분율|"
            r"discount_?(?:pct|percent|rate)|(?:pct|percent)_?discount|probability|"
            r"(?:attendance|defect|completion|grad(?:uation)?|occupancy|pass|response)[_.\s]?(?:rate|pct|percent)"
        ),
        0, 100, _PERCENT, False,
    ),
    (
        re.compile(
            r"(?i)^키$|신장$|체중|몸무게|무게|중량|길이|너비|폭$|두께|높이|면적|부피|횟수|건수|개수|인원|명수|일수|개월|기간|"
            r"소요\s*시간|체류\s*시간|대기\s*시간|근속|경력|"
            r"(?:^|_)(?:weight|height|length|width|thickness|area|volume|duration|count|cnt|visits|tenure|mileage)(?:$|_)"
        ),
        0, np.inf, "음수가 될 수 없는 값", True,
    ),
    (
        re.compile(
            r"(?i)가격|단가|정가|금액|매출|수량|결제|요금|거리|용량|(?:^|_)(?:price|amount|sales|revenue|quantity|qty|"
            r"payment|charges?|fare|fee|cost|adr|distance|depth|speed)(?:$|_)"
        ),
        0, np.inf, "음수", False,
    ),
)  # fmt: skip


_BY_NAME_ONLY = {"월", "시각", "연도", _PERCENT}


def find_impossible(c: Counted, name: str) -> dict[str, Any] | None:
    """이름으로 보아 있을 수 없는 값. {"low", "high", "count", "share", "what", "sure", "seen"} 또는 None.

    sure: 물리적으로 있을 수 없다. False 면 환불·취소·정산처럼 실제 값일 수도 있다.
    """
    if not len(c.values):
        return None
    for pattern, low, high, what, sure in _RULES:
        if not is_named_like(pattern, name) or (high == np.inf and is_named_like(_SIGNED, name)):
            continue
        usual = np.interp(0.95 * c.total, np.cumsum(c.times), c.values)
        if what == _PERCENT and usual <= 1:  # 0~1 로 적은 비율
            high = 1.0 if c.times[c.values > 1].sum() <= 0.05 * c.total else high
        bad = (c.values < low) | (c.values > high)
        count = int(c.times[bad].sum())
        if not count or count > MISREAD * c.total:
            return None
        # 이름만 보고 정한 범위는 벗어난 값이 여럿이면 이름을 잘못 읽은 것일 수 있다.
        # 나머지와 자연스럽게 이어지는 값(미리 내서 음수인 연체일수, 백 년 넘은 회사)도 잘못 적은 값이 아니다
        natural = _is_running_on(c, bad)
        if count > 0.05 * c.total and (high != np.inf or what in _BY_NAME_ONLY):
            # 콘크리트의 재령(일)·계약 개월처럼 이름은 같아도 다른 값일 수 있다 — 동떨어진 값이 아니면 확인만 받는다
            sure, good = False, c.values[~bad]
            gap = max(good[0] - c.values[c.values < good[0]].max(initial=-np.inf),
                      c.values[c.values > good[-1]].min(initial=np.inf) - good[-1],
                      key=lambda g: g if np.isfinite(g) else -1.0)  # fmt: skip
            natural = natural or gap < 2 * _measure_spread(good, c.times[~bad])
        sure = (
            sure and not natural and count <= 0.3 * c.total and (what not in _BY_NAME_ONLY or count <= 0.01 * c.total)
        )
        seen = c.values[bad][np.argsort(-c.times[bad], kind="stable")][:3]
        return {"low": low, "high": high, "count": count, "share": count / c.total, "what": what, "sure": sure,
                "natural": natural, "seen": [float(v) for v in seen]}  # fmt: skip
    return None


# 세거나 값을 매긴 것 — 되돌리는 거래를 음수로 적곤 한다(길이·나이의 음수는 잘못 적은 값이라 여기에 없다)
_TRADED = re.compile(
    r"(?i)수량|물량|개수|건수|판매|주문|출고|입고|금액|매출|매입|결제|공급가|부가세|세액|"
    r"(?:^|_)(?:qty|quantity|units?|sold|orders?|amount|amt|sales|revenue|payment|total|subtotal|vat|tax)(?:$|_)"
)
_AGAINST = re.compile(  # 견준 값 — 기준보다 적거나 이르면 원래 음수다
    r"(?i)대비|초과|미달|과부족|지연|오차|over_?under|(?:^|_)(?:vs|gap|variance|surplus|delay|delayed)(?:$|_)"
)
_REVERSED_SHARE = 0.3  # 음수가 이보다 흔하면 되돌린 몇 건이 아니라 원래 부호가 있는 값이다


_DAY = {"분": 1440.0, "시간": 24.0, "초": 86400.0}


def explain_over_midnight(values: Any) -> tuple[str, float, float] | None:
    """음수마다 하루를 더하면 모두 나머지 값의 자리에 드는가 — 자정을 넘긴 두 시각을 그냥 뺀 값이다.

    (단위, 더한 뒤 가장 작은 값, 가장 큰 값). 음수가 하루의 절반보다 0 에 가까우면 이른 것(-5분)일 수 있어 보지 않는다.
    """
    v = np.asarray(list(values), dtype=float)
    v = v[np.isfinite(v)]
    low, high = v[v < 0], v[v >= 0]
    if len(np.unique(low)) < 5 or len(high) < 10:
        return None
    if -low.max() <= high.max():  # 판 값만큼 되돌려 준 돈도 하루를 더하면 우연히 맞을 수 있다
        return None
    for unit, day in _DAY.items():
        moved = low + day
        if low.max() < -day / 2 and moved.min() >= 0 and moved.max() <= 1.2 * high.max() and high.max() < day:
            return unit, float(moved.min()), float(moved.max())
    return None


# 거래의 종류(취소·출고)를 적은 열이면 그 종류가 원래 음수다 — 적는 버릇이 다른 것이 아니다
_KIND_OF_DEAL = re.compile(r"(?i)구분|유형|종류|상태|거래|type|kind|status")
_TAKEN_BACK = re.compile(r"(?i)취소|반품|환불|출고|차감|cancel|return|refund|void|credit")


def find_signs_by_kind(df: pd.DataFrame, amounts: Iterable[str]) -> list[dict[str, Any]]:
    """한 사람·한 곳의 줄만 모두 음수이고, 부호를 떼면 나머지와 같은 범위인 숫자 열 — 그곳만 부호를 달리 적었다."""

    def is_number_column(s: pd.Series) -> bool:
        return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)

    out, kinds = [], None
    for c in amounts:
        if not is_number_column(df[c]):
            continue
        s = df[c].dropna().astype(float)
        minus = s < 0
        rows = int(minus.sum())
        if not 10 <= rows <= 0.4 * len(s) or s[~minus].nunique() < 5:
            continue
        if s[minus].abs().between(s[~minus].min(), s[~minus].max()).mean() < 0.95:
            continue
        if kinds is None:
            kinds = [
                k for k in df.columns
                if not is_number_column(df[k]) and not _KIND_OF_DEAL.search(str(k)) and 4 <= df[k].nunique() <= 200
            ]  # fmt: skip
        for k in kinds:
            at = df.loc[s.index, k]
            who = at[minus].unique()
            if len(who) == 1 and not _TAKEN_BACK.search(str(who[0])) and minus[at == who[0]].mean() >= 0.95:
                out.append({"column": c, "by": k, "kind": str(who[0]), "rows": rows})
                break
    return out


@cache_by_content
def find_reversals(df: pd.DataFrame, answered: bool = False) -> dict[str, Any] | None:
    """취소·반품을 음수로 적은 것으로 보이는 행. {"columns", "rows": 몇 번째 행들, "paired": 짝이 있는 행 수} 또는 None.

    대부분 양수인 수량·금액 열에 음수가 여럿이거나, 이름과 무관하게 글자 열이 모두 같고 부호만 반대인 행이
    음수마다 있을 때. 손익·온도처럼 원래 음수가 나오는 이름과, 한 값만 되풀이되는 음수(-1 표시)는 보지 않는다.
    answered: 이미 답한 질문이다 — 뜻을 안 뒤에도 같은 열을 찾아, 답을 조용히 버리지 않는다.
    """
    n, columns, paired = len(df), [], 0
    words = [
        c for c in df.columns
        if not pd.api.types.is_numeric_dtype(df[c]) and 1 < df[c].nunique() <= 0.5 * n and not _is_date_column(df[c])
    ]  # fmt: skip
    who = df[words].astype(str).agg("|".join, axis=1) if words else None

    def has_both_signs(c: str) -> bool:
        return bool(_AGAINST.search(c) or (_SIGNED.search(c) if answered else is_named_like(_SIGNED, c)))

    for c in df.columns:
        s = df[c]
        if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s) or has_both_signs(str(c)):
            continue
        below = (s < 0).to_numpy()
        count = int(below.sum())
        if not count or count > _REVERSED_SHARE * n or (s > 0).sum() < 0.5 * n:
            continue
        if explain_over_midnight(s.dropna()):
            continue
        twins = _count_mirrored(s, below, who) if who is not None else 0
        one_mark = s[below].value_counts().iloc[0] > 0.8 * count and count > 1
        if twins or ((_TRADED.search(str(c)) or is_named_like(_TRADED, str(c))) and count >= 3 and not one_mark):
            columns.append(str(c))
            paired = max(paired, twins)
    if columns and not answered:  # 한 사람이 부호만 달리 적은 것이면 되돌린 거래가 아니다
        other_way = {x["column"] for x in find_signs_by_kind(df, columns)}
        columns = [c for c in columns if c not in other_way]
    if not columns:
        return None
    return {"columns": columns, "rows": np.flatnonzero((df[columns] < 0).any(axis=1)), "paired": paired}


def _is_date_column(s: pd.Series) -> bool:
    """날짜를 적은 열 — 되돌린 날은 처음 거래한 날과 다르다."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    text = s.dropna().astype(str).head(200)
    return bool(len(text)) and text.str.match(r"\s*\d{2,4}\s*[-/.년]\s*\d{1,2}\s*[-/.월]\s*\d{1,4}").mean() > 0.8


def _count_mirrored(s: pd.Series, below: np.ndarray, who: pd.Series) -> int:
    """부호만 반대이고 글자 열이 모두 같은 행이 있는 음수의 수. 음수의 절반 넘게 그렇고 우연으로 볼 수 없을 때만."""
    if below.sum() < 2:
        return 0
    key = pd.Series(list(zip(who, s.abs(), strict=True)), index=s.index)
    good = key[~below]
    hit = int(key[below].isin(set(good)).sum())
    by_chance = float(good.duplicated(keep=False).mean())  # 되돌린 것이 아닌 행끼리도 이만큼은 겹친다
    share = hit / int(below.sum())
    return hit if share > 0.5 and share >= 3 * by_chance else 0


def _is_running_on(c: Counted, bad: np.ndarray) -> bool:
    """범위를 벗어난 값이 범위 안의 값과 끊기지 않고 이어지는지."""
    good, spread = c.values[~bad], _measure_spread(c.values[~bad], c.times[~bad])
    if len(good) < 10:
        return False
    below, above = c.values[bad & (c.values < good[0])][::-1], c.values[bad & (c.values > good[-1])]
    for tail, edge, near in ((below, good[0], good[:6]), (above, good[-1], good[-6:])):
        step = max(0.05 * spread, 1.5 * float(np.diff(near).max()))  # 꼬리는 듬성듬성 이어진다
        if len(tail) >= 2 and abs(tail[0] - edge) <= step and abs(tail[1] - tail[0]) <= step:
            return True
        if len(tail) >= 5 and np.abs(np.diff([edge, *tail])).max() <= 0.2 * spread:
            return True
    return False


_SCALE_NAME = re.compile(
    r"(?i)만족|평점|별점|평가|선호|동의|중요도|등급|척도|satisf|rating|stars|likert|agree|score$|점수$"
)


def find_off_scale(c: Counted, name: str) -> dict[str, Any] | None:
    """1~5 점처럼 정해진 눈금 밖의 값(0점·6점·55점)."""
    if not is_named_like(_SCALE_NAME, name) or not 4 <= len(c.values) <= 20 or (c.values % 1 != 0).any():
        return None
    for low, high in ((1, 3), (1, 4), (1, 5), (0, 5), (1, 7), (1, 10), (0, 10)):
        on = (c.values >= low) & (c.values <= high)
        off = int(c.times[~on].sum())
        # 눈금의 모든 점수가 쓰였고, 양 끝 점수도 밖의 값보다는 잦아야 이 눈금이라고 본다
        if on.sum() == high - low + 1 and 0 < off <= 0.05 * c.total and c.times[on].min() > 2 * c.times[~on].max():
            return {"low": low, "high": high, "count": off, "share": off / c.total, "sure": False,
                    "what": f"{low}~{high}점", "seen": [float(v) for v in c.values[~on][:3]]}  # fmt: skip
    return None


def find_out_of_range(c: Counted, low: float, high: float) -> dict[str, Any] | None:
    """AI 가 열의 뜻을 보고 말한 범위를 벗어난 값. 많이 벗어났는지는 부르는 쪽이 본다."""
    bad = (c.values < low) | (c.values > high)
    count = int(c.times[bad].sum())
    if not count:
        return None
    seen = c.values[bad][np.argsort(-c.times[bad], kind="stable")][:3]
    return {"low": low, "high": high, "count": count, "share": count / c.total, "what": BY_MEANING, "sure": False,
            "spread": bool(c.times[bad].max() < 0.5 * count), "seen": [float(v) for v in seen]}  # fmt: skip


def find_far_off(c: Counted) -> dict[str, Any] | None:
    """이름을 몰라도 자릿수를 잘못 적은 것으로 보이는 값 — 나머지가 퍼진 폭보다 훨씬 멀리 홀로 떨어져 있다."""
    if len(c.values) < 4 or c.total < 50:
        return None
    part = np.cumsum(c.times) / c.total
    q1, q3 = (float(c.values[np.searchsorted(part, q)]) for q in (0.25, 0.75))
    low, high = q1 - 3 * max(q3 - q1, 1e-12), q3 + 3 * max(q3 - q1, 1e-12)
    usual = (c.values >= low) & (c.values <= high)
    rest, k = c.values[usual], c.times[usual]
    if usual.all() or len(rest) < 4 or k.sum() < 0.75 * c.total:
        return None
    scale = len(rest) <= 12 and (np.diff(rest) == 1).all()  # 1~5 점 같은 눈금

    wide, ratio = 1.5 * _measure_spread(rest, k), 1.5 * _measure_spread(np.log(rest), k) if rest[0] > 0 else 0.0

    def list_beyond_gap(tail: np.ndarray, edge: float) -> list[float]:
        """바깥쪽으로 가며 값이 듬성듬성 이어지면 꼬리다. 크게 끊긴 자리부터가 동떨어진 값이다."""
        for i, v in enumerate(tail):
            # 소득처럼 한쪽으로 길게 늘어진 값은 로그로 보아도 멀어야 한다
            if abs(v - edge) >= wide and (scale or v <= 0 or edge <= 0 or abs(np.log(v / edge)) >= ratio):
                return list(tail[i:])
            edge = v
        return []

    under, over = c.values[c.values < low][::-1], c.values[c.values > high]
    bad = list_beyond_gap(under, float(rest[0])) + list_beyond_gap(over, float(rest[-1]))
    if not bad or rest[0] <= 0 and not scale and (rest == 0).any() and k[rest == 0][0] > 0.2 * c.total:
        return None  # 0 이 대부분인 열(자본 이득 등)은 드문 큰 값이 원래 멀리 있다
    count = int(c.times[np.isin(c.values, bad)].sum())
    good = c.values[~np.isin(c.values, bad)]
    return {"low": float(good[0]) if min(bad) < good[0] else -np.inf, "count": count, "share": count / c.total,
            "high": float(good[-1]) if max(bad) > good[-1] else np.inf, "what": FAR_OFF, "sure": False,
            "seen": [float(v) for v in bad[:3]]}  # fmt: skip


# ---------------------------------------------------------------------------
# 표시 없이 섞인 단위
# ---------------------------------------------------------------------------
_LENGTH = re.compile(r"(?i)길이|^키$|키\(|신장|높이|너비|폭|두께|거리|length|height|width|depth|distance|size|stature")
_WEIGHT = re.compile(r"(?i)무게|체중|중량|weight|mass|wt$")
_TEMPERATURE = re.compile(r"(?i)온도|체온|기온|temp")
_GLUCOSE = re.compile(r"(?i)혈당|glucose|glu$")
_CREATININE = re.compile(r"(?i)크레아티닌|creatinine")
# (곱, 더하기, 쉬운 이름, 이 이름일 때만). 큰 쪽 = 작은 쪽 x 곱 + 더하기.
# 10배보다 작은 차이는 서로 다른 무리에서도 흔해, 이름까지 맞을 때만 본다
_RATIOS: tuple[tuple[float, float, str, re.Pattern[str] | None], ...] = (
    (1000.0, 0.0, "1,000배(킬로그램·그램, 천 원·원 등)", None),
    (100.0, 0.0, "100배(미터·센티미터, 비율·퍼센트 등)", None),
    (10.0, 0.0, "10배(센티미터·밀리미터)", _LENGTH),
    (10.0, 0.0, "10배", None),
    (10000.0, 0.0, "10,000배(만 원·원 등)", None),
    (1_000_000.0, 0.0, "1,000,000배(백만 원·원 등)", None),
    (60.0, 0.0, "60배(분·초, 시간·분)", None),
    (3600.0, 0.0, "3,600배(시간·초)", None),
    (2.54, 0.0, "2.54배(인치·센티미터)", _LENGTH),
    (30.48, 0.0, "30.48배(피트·센티미터)", _LENGTH),
    (12.0, 0.0, "12배(피트·인치)", _LENGTH),
    (3.2808, 0.0, "3.28배(미터·피트)", _LENGTH),
    (1.8, 32.0, "섭씨·화씨", _TEMPERATURE),
    (2.2046, 0.0, "2.2배(킬로그램·파운드)", _WEIGHT),
    (18.0, 0.0, "18배(혈당 mmol/L·mg/dL)", _GLUCOSE),
    (88.4, 0.0, "88.4배(크레아티닌 mg/dL·µmol/L)", _CREATININE),
)


# 두 무리가 55배 넘게 비어 있고 퍼진 모양까지 같으면(만 원·원), 가운데가 단위 비율에서 조금 어긋나도 묻는다. 그보다
# 가까운 무리는 크기가 다른 대상(개인·법인 매출, 소형·대형차)일 때가 많아, 끝자리에 단위의 흔적이 있을 때만 넓힌다
_FAR_APART, _FAR_SLACK, _TRACED_SLACK = 4.0, 0.2, 0.3


def find_unit_mix(c: Counted, name: str = "") -> dict[str, Any] | None:
    """한 열의 값이 두 무리로 갈라지고, 작은 무리에 알려진 단위 비율을 곱하면 큰 무리와 모양이 겹치는지.

    {"cut": 두 무리를 가르는 값, "times", "plus", "how": 쉬운 이름, "small", "large": 건수} 또는 None.
    """
    good = c.values > 0
    values, times = c.values[good], c.times[good]
    n = int(times.sum())
    if n < 60 or n < 0.8 * c.total or len(values) < 20:
        return None
    if values[0] >= 100_000 and (values % 1 == 0).all() and (values % 10 == 0).mean() < 0.2:
        return None  # 530101 과 5290409 처럼 끝자리까지 다 적은 긴 정수는 잰 값이 아니라 번호다
    logs, below = np.log(values), np.cumsum(times)
    gaps = np.diff(logs)
    least = max(5, int(0.005 * n))
    at = np.arange(1, len(values))
    ok = (below[:-1] >= least) & (n - below[:-1] >= least) & (at >= 3) & (len(values) - at >= 3)
    if not ok.any():
        return None
    cut = int(np.argmax(np.where(ok, gaps, -1)))
    gap = float(gaps[cut])
    a, b = slice(0, cut + 1), slice(cut + 1, None)
    if gap < 0.15 or gap < 2.5 * max(_measure_widest_gap(logs[a], times[a]), _measure_widest_gap(logs[b], times[b])):
        return None
    small, large = int(below[cut]), n - int(below[cut])
    middle_b, width_b = _measure_center_and_spread(logs[b], times[b])
    for factor, plus, how, only in _RATIOS:
        if only is not None and not is_named_like(only, name):
            continue
        middle_a, width_a = _measure_center_and_spread(np.log(values[a] * factor + plus), times[a])
        slack = min(0.35, 0.06 + 1.6 * (width_a**2 / small + width_b**2 / large) ** 0.5)
        # 큰 무리만 그 비율로 나누어떨어지면(원으로 적은 금액은 모두 만 단위, 만 원으로 적은 것은 아님) 단위의 흔적이다
        whole = factor >= 10 and not plus and _measure_divisible_share(values[b], times[b], factor) >= 0.95
        traced = whole and _measure_divisible_share(values[a], times[a], factor) < 0.5
        same_shape = min(small, large) >= 12 and 0.8 <= (width_a + 0.005) / (width_b + 0.005) <= 1.25
        if same_shape and (gap >= _FAR_APART or traced):
            # 천 원·만 원처럼 큰 비율에 끝자리 흔적까지 있으면 우연일 때가 드물어 조금 더 넓힌다
            slack = max(slack, _TRACED_SLACK if traced and factor >= 1000 else _FAR_SLACK)
        alike = 2.0 if min(small, large) >= 12 else 3.5
        if abs(middle_a - middle_b) <= slack and 1 / alike <= (width_a + 0.005) / (width_b + 0.005) <= alike:
            return {"cut": float(np.exp((logs[cut] + logs[cut + 1]) / 2)), "times": factor, "plus": plus, "how": how,
                    "small": small, "large": large}  # fmt: skip
    return None


def _measure_divisible_share(values: np.ndarray, times: np.ndarray, by: float) -> float:
    """by 로 나누어떨어지는 값의 비율."""
    return float(times[values % by == 0].sum() / times.sum())


def _measure_widest_gap(logs: np.ndarray, times: np.ndarray) -> float:
    """한 무리의 가운데 90% 안에서 가장 넓은 빈틈."""
    part = np.cumsum(times) / times.sum()
    inside = (part[:-1] >= 0.05) & (part[:-1] <= 0.95)
    return float(np.max(np.diff(logs), where=inside, initial=0.0))


def _measure_center_and_spread(logs: np.ndarray, times: np.ndarray) -> tuple[float, float]:
    """(가운데, 흩어진 정도)."""
    q1, middle, q3 = np.interp(np.array([0.25, 0.5, 0.75]) * times.sum(), np.cumsum(times) - times / 2, logs)
    return float(middle), float(q3 - q1) / 1.35


# ---------------------------------------------------------------------------
# 잘라 적은 최댓값
# ---------------------------------------------------------------------------
def find_cap(c: Counted) -> int | None:
    """가장 큰 값에 유난히 많이 몰려 있으면 그 건수 — '그 이상'을 한 값으로 적은 것일 수 있다."""
    if len(c.values) < 10:
        return None
    if len(c.values) < 50:  # 센 수처럼 값의 종류가 적은 열. 줄어들던 끝에서 마지막 값만 다시 치솟았는지 본다
        steps, before = np.diff(c.values[-4:]), int(c.times[-4:-1].max())
        fading = before <= 0.5 * int(c.times[:-1].max()) and np.allclose(steps, steps[0])
        last = int(c.times[-1])
        jump = last >= 2 * before and last - before >= 6 * np.sqrt(before)  # 우연히 오르내리는 폭을 훌쩍 넘었나
        # 100점 만점의 100 은 잘라 적은 값이 아니라 그 잣대의 끝이다
        return last if fading and jump and c.values[-1] != 100 and last >= max(20, 0.01 * c.total) else None
    top, near = int(c.times[-1]), float(np.median(c.times[-11:-1]))
    return top if top >= max(20, 0.005 * c.total) and top >= 10 * near else None
