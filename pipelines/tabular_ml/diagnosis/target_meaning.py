"""정답의 뜻 — 적힌 글자가 무엇을 뜻하는지 확인하고, 배울 수 있는 정답으로 바꾸는 규칙을 만든다.

규칙(``plan["target_rule"]``)은 진단·에이전트의 도구·학습이 모두 ``apply_target_rule`` 하나로 적용한다.

    {"column": 열 이름,
     "values": {적힌 글자: 바꿀 이름 | None},   # None 이면 그 행을 뺀다. 여기 없는 글자는 그대로 둔다
     "present": 이름,                            # 값이 적혀 있기만 하면 이 이름
     "has": {"sep": ";", "tag": "A", "yes": 이름, "no": 이름},   # 여러 개를 한 칸에 적은 값
     "blank": 이름 | 0,                          # 빈칸의 뜻. 없으면 빈칸은 배우지 않는다
     "text": True}                               # 종류를 글자로 적는다
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import has_decimals, is_date, is_number
from pipelines.tabular_ml.diagnosis.column_names import is_named_like
from pipelines.tabular_ml.diagnosis.diagnosis_report import TARGET, UNKNOWN, DiagnosisReport, join_names

MIN_PER_CLASS = 20
MAX_KINDS = 20  # 종류가 이보다 많으면 지금의 학습으로는 배우지 못한다
TOO_FEW = 5  # 나눠 배우고 확인할 수 없는 건수
OTHER = "기타"
LATER = "later"  # 1단계는 있다는 것만 적고 지나간다 — 묶거나 빼는 규칙을 만들지 않는다

_KIND_NAME = re.compile(
    r"(?i)등급|만족도|평점|별점|점수$|유형|종류|구분|코드|단계|군집|그룹|grade|rating|level|stage|type|category|code|"
    r"(?:^|_)(?:class|label|target|cluster|group|y)$"
)
_RATE_NAME = re.compile(r"(?i)율$|률$|비율|비중|확률|pct|percent|rate$|ratio$|%")
_COUNT_NAME = re.compile(r"(?i)건수|횟수|개수|대수|(?:^|[_\s])(?:count|counts|cnt)(?:$|[_\s])")
_YES = {"y", "yes", "예", "네", "true", "t", "o", "1", "있음", "유"}
_NO = {"n", "no", "아니오", "아니요", "false", "f", "x", "0", "없음", "무"}
_NO_FOR = {"y": "N", "yes": "No", "예": "아니오", "네": "아니오", "true": "False", "t": "F", "o": "X", "1": "0",
           "있음": "없음", "유": "무"}  # fmt: skip
_ORDERS = (
    ("상", "중", "하"), ("낮음", "보통", "높음"), ("나쁨", "보통", "좋음"), ("low", "medium", "high"),
    ("low", "mid", "high"), ("small", "medium", "large"), ("s", "m", "l"), ("경증", "중등증", "중증"),
    ("초급", "중급", "고급"), ("a", "b", "c", "d"), ("불만족", "보통", "만족"), ("bad", "normal", "good"),
)  # fmt: skip


# ---------------------------------------------------------------------------
# 규칙 적용
# ---------------------------------------------------------------------------
def format_as_text(value: Any) -> str:
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value).strip()


def apply_target_rule(y: pd.Series, rule: dict[str, Any] | None) -> pd.Series:
    """정답 열을 규칙대로 바꾼다. 배우지 않을 행은 빈 값이 된다."""
    if not rule:
        return y
    blank = rule.get("blank")
    values, has = rule.get("values") or {}, rule.get("has")
    if not rule.get("text"):  # 크기는 숫자로 남긴다
        gone = [v for v in y.dropna().unique() if values.get(format_as_text(v), "") is None]
        out = y.where(~y.isin(gone)) if gone else y
        return out if blank is None else out.where(y.notna(), blank)
    names: dict[Any, Any] = {}
    for v in y.dropna().unique():
        word = format_as_text(v)
        if "present" in rule:
            names[v] = rule["present"]
        elif has:
            names[v] = has["yes"] if has["tag"] in split_tags(word, has["sep"]) else has["no"]
        else:
            names[v] = values.get(word, word)
    out = y.map(names).astype(object)
    if blank is not None:
        out = out.where(y.notna(), str(blank))
    return out.where(out.notna(), np.nan)


def can_mean_absence(s: pd.Series) -> bool:
    """값이 한 가지(또는 날짜)뿐이고 나머지는 빈칸인 열 — '적혀 있는지'를 맞힐 수 있다."""
    filled = int(s.notna().sum())
    if min(filled, len(s) - filled) < MIN_PER_CLASS:
        return False
    return is_date(s) or s.nunique() == 1


# ---------------------------------------------------------------------------
# 묻기
# ---------------------------------------------------------------------------
class _Meaning:
    """예측할 열 하나의 뜻을 차례로 묻고 규칙을 채운다. 질문은 언제나 원래 값으로 만든다."""

    def __init__(self, r: DiagnosisReport, y: pd.Series, name: str, unknown: pd.Series | None = None) -> None:
        self.r, self.y, self.name, self.unknown = r, y, name, unknown
        self.rule: dict[str, Any] = {"column": name}
        self.kind = "classification"

    def get_current_target(self) -> pd.Series:
        y = apply_target_rule(self.y, self.rule)
        return y if self.unknown is None else y.mask(self.unknown)

    def ask_question(self, qid: str, title: str, why: str, options: list[tuple[str, str]], **kw: Any) -> Any:
        return self.r.ask_question(qid, title, why, options, by_target=True, phase=TARGET, **kw)

    def rename_values(self, names: dict[str, str | None]) -> None:
        """지금 이름을 다른 이름으로. 앞에서 바꾼 것 위에 겹쳐 적는다."""
        values = dict(self.rule.get("values") or {})
        for v in self.y.dropna().unique():
            word = format_as_text(v)
            now = values.get(word, word)
            if now in names:
                values[word] = names[now]
        self.rule["values"] = values
        if any(v is not None for v in values.values()):  # 행을 빼기만 하면 숫자를 글자로 바꿀 까닭이 없다
            self.rule["text"] = True

    # ------------------------------------------------------------------
    def ask_blanks(self) -> None:
        y, name = self.y if self.unknown is None else self.y[~self.unknown], self.name
        missing, filled = int(y.isna().sum()), y.dropna()
        if not missing:
            return
        share = missing / len(y)
        drop = ("drop", "아직 모르거나 적지 않은 값입니다 — 그 행은 뺍니다")
        if can_mean_absence(y):
            dates = is_date(y)
            what = "날짜가 적혀 있는 행" if dates else f"'{format_as_text(filled.iloc[0])[:20]}' 이(가) 적힌 행"
            answer = self.ask_question(
                "target_blank", f"'{name}' 의 빈칸은 '아니오'라는 뜻인가요?",
                    f"{what} {len(filled):,}개, 빈칸 {missing:,}개입니다. "
                "빈칸이 '아니오'면 적혀 있는지를 맞힐 수 있습니다.",
                [("no", "네, 빈칸은 '아니오'(없음)입니다"), drop], blocking=True, default="no",
            )  # fmt: skip
            if answer == "no" and dates:
                self.rule.update(present="적혀 있음", blank="비어 있음", text=True)
            elif answer == "no" and is_number(y):
                self.rule["blank"] = 0 if float(filled.iloc[0]) != 0 else 1
            elif answer == "no":
                word = format_as_text(filled.iloc[0])
                opposite = _NO_FOR.get(word.lower(), "아니오" if word != "아니오" else "예")
                self.rule.update(blank=opposite, text=True)
            return
        number = is_number(y)
        if number:
            options = [drop, ("zero", "0 이라는 뜻입니다")]
        else:
            options = [drop, ("no", "해당 없음이라는 뜻입니다 — '없음'이라는 종류로 봅니다")]
        sure = share >= 0.05
        answer = self.ask_question(
            "target_blank", f"'{name}' 의 빈칸은 무슨 뜻인가요?",
            f"전체의 {share:.0%}인 {missing:,}행이 비어 있습니다. 정답이 없는 행은 배울 수 없습니다.",
            options, blocking=sure, default="drop",
            assumed="" if sure else f"'{name}' 이(가) 빈 {missing:,}행은 모르는 값으로 보고 뺐습니다.",
        )  # fmt: skip
        if answer == "zero":
            self.rule["blank"] = 0
        elif answer == "no":
            taken = {format_as_text(v) for v in filled.unique()}
            self.rule.update(blank="없음" if "없음" not in taken else "빈칸", text=True)

    # ------------------------------------------------------------------
    def ask_tags(self) -> None:
        found = find_tags(self.y)
        if not found or "present" in self.rule:
            return
        sep, counts, n = found
        top = [t for t, k in counts.items() if MIN_PER_CLASS <= k <= n - MIN_PER_CLASS][:5]
        options = [(f"has:{i}", f"'{t[:30]}' 이(가) 들어 있는지 맞힙니다 ({counts[t]:,}건)") for i, t in enumerate(top)]
        answer = self.ask_question(
            "target_tags", f"'{self.name}' 한 칸에 답이 여러 개 들어 있습니다. 무엇을 맞힐까요?",
            f"'{sep}' 로 이어 적은 값이 있고, 낱개는 {len(counts)}가지입니다. 한 번에 답 하나만 맞힐 수 있습니다.",
            [*options, ("stop", "모두 필요합니다 — 답마다 열을 나눠 다시 올리겠습니다")], blocking=True,
        )  # fmt: skip
        if answer == "stop":
            self.r.stop_analysis(f"'{self.name}' 을(를) 답마다 한 열씩 나눠 다시 올려 주세요.")
        elif answer:
            tag = top[int(answer.split(":")[1])]
            self.rule["has"] = {"sep": sep, "tag": tag, "yes": f"{tag} 있음", "no": f"{tag} 없음"}
            self.rule["text"] = True

    # ------------------------------------------------------------------
    def ask_spelling(self) -> None:
        if "has" in self.rule or "present" in self.rule:
            return
        counts = self.get_current_target().dropna().value_counts()
        same = group_same_words([str(v) for v in counts.index])
        if not same:
            return
        shown = " / ".join("·".join(f"'{w}'" for w in words[:4]) for words in same[:3])
        answer = self.ask_question(
            "target_spelling", f"'{self.name}' 에 표기만 다른 값을 하나로 합칠까요?",
            f"{shown} 은(는) 같은 뜻으로 보입니다. 나눠 두면 서로 다른 종류로 배웁니다.",
            [("merge", "네, 같은 뜻입니다"), ("keep", "아니요, 서로 다른 종류입니다")], blocking=False, default="merge",
            assumed=f"'{self.name}' 의 {shown} 은(는) 같은 뜻으로 보고 합쳤습니다.",
        )  # fmt: skip
        if answer == "merge":
            self.rename_values({w: words[0] for words in same for w in words})

    # ------------------------------------------------------------------
    def ask_amount_or_kind(self, guessed: str) -> str:
        """숫자 정답이 종류인지 크기인지."""
        y = self.get_current_target().dropna()
        kinds = int(y.nunique())
        if not is_number(y) or kinds <= 2:
            return "classification" if not is_number(y) or not has_decimals(y) or kinds <= 2 else guessed
        whole, named = not has_decimals(y), bool(is_named_like(_KIND_NAME, self.name))
        short = kinds <= 50 and is_maybe_few_kinds(y)
        if kinds > 50 or (not whole and not short):
            return "regression"
        bins = find_cut_points(y)
        options = [("classification", f"종류입니다 — {kinds}가지 가운데 하나를 맞힙니다")]
        if bins:
            options.append(("bins", f"크기입니다 — 구간({' / '.join(bins.values())})으로 나눠 맞힙니다"))
        options.append(("regression", "크기입니다 — 숫자 그대로 맞힙니다"))
        sure = short and not named
        default = None if sure else "classification" if short else "regression"
        answer = self.ask_question(
            "target_kind", f"'{self.name}' 의 숫자는 종류인가요, 크기인가요?",
            "1·2·3 이 등급 이름이면 '종류', 횟수나 금액처럼 많고 적음이면 '크기'입니다.",
            options, blocking=not (short and named), default=default,
            # 마리 수를 '적음·많음'이나 이름표로 바꾸면 맞히는 것이 달라진다 — 숫자 그대로 두는 답만 AI 가 정한다
            changes=("bins", "classification"),
            assumed=f"'{self.name}' 의 숫자는 종류로 보았습니다.",
        )  # fmt: skip
        if answer == "bins" and bins:
            edges = list(bins)
            names = {format_as_text(v): bins[next(e for e in edges if v <= e)] for v in y.unique()}
            self.rename_values(names)
        elif answer == "classification" and not whole:
            self.rule["text"] = True  # 1.5 처럼 소수로 적힌 종류는 글자로 적어야 배운다
        return "regression" if answer == "regression" else "classification"

    # ------------------------------------------------------------------
    def ask_many_kinds(self) -> None:
        counts = self.get_current_target().dropna().value_counts()
        if len(counts) <= MAX_KINDS or self.r.answers.get("target_many") == LATER:
            return
        top = list(counts.index[counts >= MIN_PER_CLASS][: MAX_KINDS - 1])
        rest = int(counts.sum() - counts[top].sum())
        answer = self.ask_question(
            "target_many", f"'{self.name}' 의 종류가 {len(counts):,}가지로 너무 많습니다. 어떻게 할까요?",
            f"한 번에 {MAX_KINDS}가지까지만 맞힐 수 있습니다.",
            [("top", f"많은 순서로 {len(top)}가지만 남기고 나머지 {rest:,}건은 '{OTHER}'로 묶습니다"),
             ("other", "다른 열을 예측하겠습니다"),
             (UNKNOWN, "모름")],
            blocking=True, default="top" if len(top) >= 2 else None,
        )  # fmt: skip
        if answer == "other":
            self.r.stop_analysis("예측할 열을 다른 열로 바꿔 주세요.")
        elif answer == "top":
            self.rename_values({format_as_text(k): OTHER for k in counts.index if k not in top})

    # ------------------------------------------------------------------
    def ask_rare(self) -> None:
        counts = self.get_current_target().dropna().value_counts()
        few = counts[counts < MIN_PER_CLASS]
        if not len(few) or len(counts) > MAX_KINDS or int((counts >= MIN_PER_CLASS).sum()) < 2:
            return
        if self.r.answers.get("rare") == LATER:
            return
        words = [format_as_text(v) for v in few.index]
        tiny = bool((few < TOO_FEW).any())
        merge = ("merge", f"드문 종류 {len(few)}가지를 '{OTHER}' 하나로 묶습니다 ({int(few.sum())}건)")
        options = [("drop", "그 행을 빼고 분석합니다")]
        if len(few) > 1 and few.sum() >= TOO_FEW:
            options.insert(0, merge)
        if tiny:
            options.append(("stop", "중요한 종류입니다 — 더 모아 다시 올리겠습니다"))
        else:
            options.insert(0, ("keep", "그대로 둡니다"))
        why = (
            f"{TOO_FEW}건도 안 되면 배우고 확인할 수 없습니다." if tiny
            else f"{MIN_PER_CLASS}건이 안 되면 점수를 믿기 어렵습니다."
        )  # fmt: skip
        shown = ", ".join(f"{w[:30]}({k}건)" for w, k in list(zip(words, few, strict=True))[:5])
        answer = self.ask_question(
            "rare", f"{'너무 ' if tiny else ''}드문 종류를 어떻게 할까요?",
            f"{shown}{' 등' if len(few) > 5 else ''}. {why}",
            options, blocking=tiny, default=options[0][0],
            assumed="" if tiny else f"드문 종류({join_names(w[:30] for w in words)})도 그대로 두었습니다.",
        )  # fmt: skip
        if answer == "stop":
            self.r.stop_analysis(
                f"드문 종류({join_names(w[:30] for w in words)})를 {MIN_PER_CLASS}건 이상 모아 다시 올려 주세요."
            )
        elif answer in ("merge", "drop"):
            self.rename_values({w: OTHER if answer == "merge" else None for w in words})


def ask_target_meaning(
    r: DiagnosisReport,
    y: pd.Series,
    name: str,
    guessed: str,
    *,
    unknown: pd.Series | None = None,
    known_blank: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    """(정답을 바꾸는 규칙 — 바꿀 것이 없으면 None, classification | regression).

    unknown: 모르는 값이라고 이미 정해 비운 칸. known_blank: 빈칸이 모르는 값이라는 답을 이미 받았다.
    """
    m = _Meaning(r, y, name, unknown)
    if not known_blank:
        m.ask_blanks()
    if is_number(y):
        kind = m.ask_amount_or_kind(guessed)
    else:
        kind = "classification"
        m.ask_tags()
        m.ask_spelling()
    # 종류인지 크기인지 답하기 전에 '종류가 너무 많다'고 말하지 않는다
    if kind == "classification" and not r.is_waiting("target_tags") and not r.is_waiting("target_kind"):
        m.ask_many_kinds()
        m.ask_rare()
    return (m.rule if len(m.rule) > 1 else None), kind


def note_target_shape(r: DiagnosisReport, y: pd.Series, name: str, kind: str) -> None:
    """답을 바꾸지는 않지만 알아 두어야 할 정답의 모양."""
    v = y.dropna()
    if v.empty:
        return
    if kind == "classification":
        counts = v.value_counts()
        share, against = float(counts.iloc[-1]) / len(v), float(counts.iloc[-1] / counts.iloc[0])
        if len(counts) >= 2 and against <= 0.2:
            r.add_finding(
                7, "imbalance", "caution" if share < 0.05 else "info",
                f"'{name}' 의 종류가 한쪽으로 쏠려 있습니다(불균형 — 가장 적은 종류 {int(counts.iloc[-1]):,}건, "
                f"{share:.1%}). "
                "정확도만 보면 모두 많은 쪽이라고 답해도 높게 나옵니다.", columns=[name],
            )  # fmt: skip
        if is_number(v) and len(counts) > 2:
            r.add_finding(7, "ordered", "info", f"'{name}' 은(는) 숫자로 적은 종류입니다. "
                   "숫자가 클수록 크거나 심하다는 순서가 있는지는 확인하지 않았습니다.", columns=[name])  # fmt: skip
        elif _is_ordered_words({str(k).strip().lower() for k in counts.index}):
            r.add_finding(
                7,
                "ordered",
                "info",
                f"'{name}' 은(는) 순서가 있는 종류입니다. 지금은 순서를 쓰지 않고 맞힙니다.",
                columns=[name],
            )
        return
    low, high = float(v.min()), float(v.max())
    if 0 <= low and high <= 1:
        r.add_finding(7, "ratio", "info", f"'{name}' 은(는) 0~1 사이의 비율입니다. 맞힌 값이 벗어날 수 있습니다.",
               columns=[name])  # fmt: skip
    elif 0 <= low and high <= 100 and is_named_like(_RATE_NAME, name):
        r.add_finding(7, "percent", "info", f"'{name}' 은(는) 0~100 사이의 비율입니다. 맞힌 값이 벗어날 수 있습니다.",
               columns=[name])  # fmt: skip
    elif 0 <= low and high <= 1000 and not has_decimals(v) and (
        low == 0 or is_named_like(_COUNT_NAME, name) or (low <= 3 and float(v.skew()) > 0.3)
    ):  # fmt: skip
        r.add_finding(7, "count", "info", f"'{name}' 은(는) 하나씩 세는 횟수로 보입니다.", columns=[name])
    top = float((v == v.max()).mean())
    told = any(f["code"] == "capped" and name in f["columns"] for f in r.findings)
    if not told and v.nunique() > MAX_KINDS and top >= 0.05 and top >= 5 * float((v == v[v < v.max()].max()).mean()):
        r.add_finding(
            7, "capped", "caution",
            f"'{name}' 의 {top:.0%}가 가장 큰 값 {v.max():g} 에 몰려 있습니다. 그보다 큰 값을 잘라 적었을 수 있습니다.",
            columns=[name],
        )  # fmt: skip
    if len(v) >= 100 and v.std() > 0 and float(v.skew()) > 3:
        r.add_finding(
            7, "skewed", "info", f"'{name}' 에 아주 큰 값이 몇 개 있어, 큰 값은 덜 정확할 수 있습니다.", columns=[name]
        )


# ---------------------------------------------------------------------------
# 계산
# ---------------------------------------------------------------------------
def split_tags(word: str, sep: str) -> list[str]:
    return [t.strip() for t in word.split(sep) if t.strip()]


def find_tags(y: pd.Series) -> tuple[str, dict[str, int], int] | None:
    """한 칸에 답을 여러 개 적은 열이면 (구분 기호, 낱개마다 건수, 값이 있는 행 수)."""
    v = y.dropna()
    if is_number(y) or is_date(y) or v.empty:
        return None
    counts = v.astype(str).str.strip().value_counts()
    for sep in (";", "|", ","):
        several = [w for w in counts.index if sep in w.strip(sep)]
        if not several or counts[several].sum() < 0.05 * len(v):
            continue
        tags: dict[str, int] = {}
        places: dict[str, set[int]] = {}
        for w, k in counts.items():
            for at, t in enumerate(dict.fromkeys(split_tags(str(w), sep))):
                tags[t] = tags.get(t, 0) + int(k)
                places.setdefault(t, set()).add(at)
        alone = {str(w).strip() for w in counts.index if sep not in w}
        inside = {t for w in several for t in split_tags(str(w), sep)}
        moving = sum(len(places[t]) > 1 or t in alone for t in inside)
        # '서울, 강남' 처럼 자리마다 다른 것을 적은 값이나 문장은 답을 여러 개 적은 것이 아니다
        if len(tags) <= 100 and len(tags) <= len(counts) and moving >= 0.5 * len(inside):
            return sep, dict(sorted(tags.items(), key=lambda kv: -kv[1])), len(v)
    return None


def group_same_words(words: list[str]) -> list[list[str]]:
    """표기만 다른 낱말 묶음(많이 나온 순서로 받은 낱말). 대소문자·띄어쓰기·전각과, 예/네/Y/1 만 같은 것으로 본다."""
    plain = {w: re.sub(r"\s+", "", unicodedata.normalize("NFKC", w)).lower() for w in words}
    yes_no = all(p in _YES | _NO for p in plain.values())
    groups: dict[str, list[str]] = {}
    for w, p in plain.items():
        groups.setdefault(("예" if p in _YES else "아니오") if yes_no else p, []).append(w)
    if len(groups) < 2:
        return []
    return [g for g in groups.values() if len(g) > 1]


def is_maybe_few_kinds(y: pd.Series, share: float = 0.8) -> bool:
    """학습 몫(80%)에 남는 값이 MAX_KINDS 가지 이하일 수 있는지(그럴 가능성이 1% 이상)."""
    counts = y.value_counts().to_numpy(dtype=float)
    spare = len(counts) - MAX_KINDS
    if spare <= 0:
        return True
    lost = np.zeros(spare)  # lost[i] = 값 i 가지가 학습 몫에서 빠질 확률 (spare 가지 이상은 나머지)
    lost[0] = 1.0
    for p in (1 - share) ** counts:
        lost = lost * (1 - p) + np.r_[0.0, lost[:-1]] * p
    return float(1 - lost.sum()) >= 0.01


def find_cut_points(y: pd.Series) -> dict[float, str]:
    """{구간의 끝 값: 이름}. 행 수가 고르게 세 구간(안 되면 두 구간). 나눌 수 없으면 빈 dict."""
    counts = y.value_counts().sort_index()
    total = int(counts.sum())
    for parts in (3, 2):
        edges: list[float] = []
        seen = last = 0
        for value, k in counts.items():
            seen += int(k)
            left = parts - len(edges) - 1
            if left and seen - last >= max(MIN_PER_CLASS, 0.9 * (total - last) / (left + 1)):
                edges.append(float(value))
                last = seen
        if len(edges) == parts - 1 and total - last >= MIN_PER_CLASS:
            names = ("적음", "보통", "많음") if parts == 3 else ("적음", "많음")
            edges.append(float(counts.index[-1]))
            out, low = {}, float(counts.index[0])
            for e, name in zip(edges, names, strict=True):
                out[e] = f"{name}({low:g})" if low == e else f"{name}({low:g}~{e:g})"
                low = float(next((v for v in counts.index if v > e), e))
            return out
    return {}


def _is_ordered_words(words: set[str]) -> bool:
    if len(words) >= 3 and all(re.fullmatch(r"\d\s*(?:등급|단계|급|점|기)", w) for w in words):
        return True
    return len(words) >= 3 and any(words <= set(order) for order in _ORDERS)
