"""분석 종류 가려내기 — 열 하나를 맞히는 예측으로 풀 수 없는 자료를 찾아, 이유와 바꾸는 방법을 알린다.

이 프로그램이 맡는 것은 '한 행이 한 대상이고, 다른 열로 열 하나를 맞히는' 분석이다. 묶기·추천·생존·앞날 예측 같은
다른 분석이 필요해 보이면 조용히 진행하지 않고 묻는다 — 사용자가 목적에 적은 분석이면 반드시 사람에게 묻는다.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import ENTITY_NAME, ID_NAME, is_number
from pipelines.tabular_ml.diagnosis.column_names import get_readable_name, is_named_like
from pipelines.tabular_ml.diagnosis.diagnosis_report import PURPOSE, TARGET, UNKNOWN, DiagnosisReport, join_names
from pipelines.tabular_ml.diagnosis.text_value_formats import explain_written_form
from pipelines.tabular_ml.diagnosis.time_checks import is_time_column
from tools.person_notes import INTENTS

# 이름 → 적힌 목적에서 찾는 낱말
OTHER_ANALYSIS = {
    "cluster": ("비슷한 것끼리 묶기(군집)", r"군집|클러스터|세분화|비슷한.{0,10}(?:묶|나누|그룹)|segment|cluster"),
    "anomaly": (
        "정답 없이 이상한 것 찾기",
        r"이상\s*(?:탐지|감지|징후)|이상치.{0,4}(?:찾|탐지)|anomal|outlier\s*detect",
    ),
    "recommend": ("추천", r"추천\s*(?:시스템|모델|해|하|분석|상품|알고)|recommend"),
    "survival": ("언제 일어날지 보기(생존 분석)", r"생존\s*분석|survival\s*analysis|time.to.event"),
    "causal": ("원인과 효과 확인(인과 분석)", r"인과|효과\s*(?:검증|측정|분석)|A/?B\s*테스트|causal|uplift"),
    "text": ("글의 뜻 분석", r"감성\s*분석|글\s*요약|토픽|번역|sentiment|summari[sz]"),
}
_WRITTEN = "적어 주신 목적을 보면"
_PREDICT = re.compile(r"(?i)예측|예상|분류|맞히|맞추|판별|predict|classif|regress|forecast")

_FOLLOW_NAME = re.compile(
    r"(?i)(?:추적|관찰|관측|생존|무병|무재발)[_\s]*(?:기간|시간|일수|개월|월수|일)"
    r"|follow[_\s-]*up|surviv\w*[_\s]*(?:time|days|months|years)|time[_\s]*to[_\s]*(?:event|death|failure)|^(?:os|pfs|dfs)[_\s]?"
    r"(?:days|months|time)$"
)
_LENGTH_NAME = re.compile(r"(?i)기간|개월수|일수|근속|tenure|duration|lifetime|수명|사용\s*시간|days$|months$")
_WHEN_NAME = re.compile(r"(?i)time|date|일시|시각")
_PLAIN_LENGTH = re.compile(r"(?i)^(?:time|duration|t|futime|기간|시간)$")  # 사건 열이 함께 있을 때만 추적 기간으로 본다
_PLAIN_EVENT = re.compile(r"(?i)^(?:status|event|fustat|delta|cens\w*|death\w*|dead|died|사건|사망\w*|상태)$")
_EVENT_NAME = re.compile(
    r"(?i)사건|사망|재발|절단|이탈|해지|탈퇴|고장|퇴사|발생|event|status|death|died|dead|censor|relapse|churn|fail|left$|attrition"
)

_YEAR = r"(?:19[5-9]\d|20[0-4]\d)"
_TIME_PARTS = (  # 열 이름 속의 시각. 앞의 것부터 맞춰 본다
    re.compile(rf"{_YEAR}[-./_]?(?:0[1-9]|1[0-2])[-./_]?(?:0[1-9]|[12]\d|3[01])(?!\d)"),
    re.compile(rf"{_YEAR}\s*[-./_년]\s*(?:0?[1-9]|1[0-2])(?!\d)\s*월?|{_YEAR}(?:0[1-9]|1[0-2])(?!\d)"),
    re.compile(rf"{_YEAR}\s*년?\s*[-_]?\s*(?:[1-4]\s*분기|[qQ][1-4])|[qQ][1-4]\s*[-_]?\s*{_YEAR}"),
    # c1950 처럼 글자 하나에 붙은 네 자리 수는 열 번호다 (y2024 는 연도)
    re.compile(rf"(?<!\d)(?<!(?<![A-Za-z])[A-XZa-xz]){_YEAR}(?!\d)\s*(?:년도|년)?"),
    re.compile(r"(?<!\d)(?:1[0-2]|0?[1-9])\s*월"),
    re.compile(r"(?<!\d)[1-4]\s*분기"),
    re.compile(
        r"(?i)(?<![a-z])(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
        r"(?:uary|ruary|ch|il|e|y|ust|t|tember|ober|ember)?(?![a-z])"
    ),
)  # fmt: skip
_MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()

_FILE_PATH = re.compile(r"(?i)\.(?:jpe?g|png|gif|bmp|tiff?|wav|mp3|mp4|avi|mov|pdf|docx?|dcm|npy|txt)\s*$|^https?://")
_TWO_VALUES = re.compile(r"-?\d+(?:\.\d+)?\s*[/~xX×*]\s*-?\d+(?:\.\d+)?\s*(?:mm|cm|m|mmhg)?\Z", re.I)


def ask_purpose(r: DiagnosisReport, purpose: str, analysis: str, target_by_person: bool) -> None:
    """적힌 목적이나 AI 의 판단이 '열 하나 맞히기'가 아니면 어떻게 할지 묻는다.

    target_by_person: 예측할 열을 사람이 골랐다 — AI 의 짐작보다 먼저다(AI 가 고른 열은 해당하지 않는다).
    """
    found, who = None, _WRITTEN
    if purpose and not _PREDICT.search(purpose):
        found = next((k for k, (_, words) in OTHER_ANALYSIS.items() if re.search(words, purpose, re.I)), None)
    if not found and analysis in OTHER_ANALYSIS and not target_by_person:
        found, who = analysis, "AI 가 조사해 보니"
    if not found:
        return
    label = OTHER_ANALYSIS[found][0]
    answer = r.ask_question(
        "purpose", f"{label} — 이 분석이 꼭 필요한가요?",
        f"{who} {label} 분석이 맞아 보입니다. 지금은 열 하나를 다른 열로 맞히는 예측만 할 수 있습니다.",
        [("predict", "아니요, 열 하나를 맞히는 예측으로 진행합니다"), ("other", "네, 그 분석이 꼭 필요합니다")],
        blocking=True, phase=PURPOSE, for_person="직접 적어 주신 내용과 달라지는 일이라" if who == _WRITTEN else "",
    )  # fmt: skip
    if answer == "other":
        r.stop_analysis(
            f"{label} 분석은 아직 할 수 없습니다. 맞힐 값이 든 열을 정해 예측으로 바꾸면 분석할 수 있습니다.",
            beyond=True,
        )


_INTENT_ASK = {  # 열쇠: (질문, 왜 묻나, 듣지 못했을 때 둔 가정)
    "when": ("언제 예측하나요?", "예측하는 때에 이미 아는 열만 쓸 수 있습니다. 결과 뒤에 적는 값을 가리는 기준입니다.",
             "언제 예측하는지 듣지 못해, 결과가 생기기 전에 미리 예측한다고 보았습니다. 결과 뒤 값인지는 열마다 따로 "
             "보았고, 그렇다고 판정하지 못한 열은 입력에 남아 있을 수 있습니다."),
    "horizon": ("얼마나 앞을 예측하나요?", "앞날을 맞힐수록 그 사이에 생기는 값은 쓸 수 없습니다.",
                "얼마나 앞을 예측하는지 듣지 못했습니다. 기간은 2단계에서 자료의 날짜로 다시 봅니다."),
    "success": ("어떤 결과면 성공인가요?", "놓치지 않기와 헛짚지 않기 가운데 무엇이 중요한지에 따라 평가 기준이 "
                "달라집니다.",
                "성공 기준을 듣지 못해, 전체를 고르게 맞히는 것을 기준으로 봅니다."),
}  # fmt: skip


def ask_intent(r: DiagnosisReport) -> None:
    """S7 사용자 의도 — 예측하는 때·기간·성공 기준. 고정 보기라 AI 가 대신 정하지 않고, 듣지 못하면 가정을 적는다."""
    for key, (title, why, assumed) in _INTENT_ASK.items():
        r.ask_question(
            f"intent_{key}", title, why, list(INTENTS[key][1].items()), blocking=False, default=None,
            assumed=assumed, group="intent", phase=PURPOSE,
        )  # fmt: skip


# ---------------------------------------------------------------------------
# 생존 자료
# ---------------------------------------------------------------------------
_EVENT_VALUES = (2, 3)  # 일어남·안 일어남, 또는 1 그 일로 끝남·2 살아 있음·3 다른 까닭으로 끝남


def _find_survival_columns(
    df: pd.DataFrame, columns: list[dict[str, Any]], target: str | None
) -> tuple[list[str], list[str]]:
    """(기간으로 보이는 열들, 사건 여부로 보이는 열들)."""
    by_name = {c["name"]: c for c in columns}

    def is_amount_name(name: str) -> bool:
        return is_number(df[name]) and by_name[name]["n_unique"] > 20

    lengths = [n for n in by_name if is_amount_name(n) and is_named_like(_FOLLOW_NAME, n)]
    if not lengths and any(
        c["n_unique"] in _EVENT_VALUES and is_named_like(_PLAIN_EVENT, n) for n, c in by_name.items()
    ):
        lengths = [n for n in by_name if is_amount_name(n) and is_named_like(_PLAIN_LENGTH, n)]
    if not lengths and target and is_amount_name(target) and is_named_like(_LENGTH_NAME, target):
        lengths = [target]
    events = [
        n for n, c in by_name.items()
        if n not in lengths and c["n_unique"] in _EVENT_VALUES and c["role"] in ("input", "id")
        and is_named_like(_EVENT_NAME, n)
    ]  # fmt: skip
    return lengths, events


def find_follow_up(df: pd.DataFrame, columns: list[dict[str, Any]]) -> tuple[str, str] | None:
    """(기간 열, 사건 여부 열)이 하나로 정해질 때만. 병력(heart_failure)과 사망(death)처럼 둘이면 짚지 않는다."""
    lengths, events = _find_survival_columns(df, columns, None)
    return (lengths[0], events[0]) if lengths and len(events) == 1 else None


def find_survival(df: pd.DataFrame, columns: list[dict[str, Any]], target: str | None) -> tuple[str, str] | None:
    """(기간 열, 사건 여부 열). 아직 일어나지 않은 대상의 기간은 '지금까지'일 뿐이라 그대로 배우면 틀린다."""
    lengths, events = _find_survival_columns(df, columns, target)
    if target is None:
        return (lengths[0], events[0]) if lengths and events else None
    for length in lengths:
        if target == length and events:
            return length, events[0]
        if target in events:
            return length, target
    return None


def _tell_survival(r: DiagnosisReport, length: str, event: str) -> None:
    r.add_finding(
        2, "survival", "caution",
        f"'{length}'(기간)과 '{event}'(일어났는지)가 함께 있습니다. 끝까지 지켜보지 못한 대상이 섞인 "
        "생존 자료(중도절단)일 수 있습니다.", columns=[length, event],
    )  # fmt: skip


def note_survival(r: DiagnosisReport, df: pd.DataFrame, columns: list[dict[str, Any]]) -> None:
    """맞힐 열을 정하지 않았어도, 기간과 사건이 함께 있다는 사정은 알린다."""
    found = find_survival(df, columns, None)
    if found:
        _tell_survival(r, *found)


def ask_survival(r: DiagnosisReport, df: pd.DataFrame, columns: list[dict[str, Any]], target: str) -> None:
    found = find_survival(df, columns, target)
    if not found:
        return
    length, event = found
    _tell_survival(r, length, event)
    answer = r.ask_question(
        "survival", "아직 일이 일어나지 않아 기간이 끝나지 않은 대상이 섞여 있나요?",
        f"'{event}' 이(가) 일어나지 않은 대상의 '{length}' 은(는) 지금까지의 기간일 뿐입니다. "
        "그대로 배우면 실제보다 짧게 맞힙니다.",
        [("plain", "아니요, 모두 정해진 기간을 끝까지 지켜본 기록입니다"),
         ("censored", "네, 섞여 있습니다"),
         (UNKNOWN, "모름")],
        blocking=True, by_target=True, phase=TARGET,
    )  # fmt: skip
    if answer == "censored":
        r.stop_analysis(
            "생존 분석은 아직 할 수 없습니다. '정해진 기간(예: 1년) 안에 일어났는지'를 적은 열을 만들고, "
            "그 기간을 다 지켜보지 못한 대상은 빼서 다시 올려 주세요.",
            beyond=True,
        )


# ---------------------------------------------------------------------------
# 시점이 열로 펼쳐진 표
# ---------------------------------------------------------------------------
def split_time_from_name(name: str) -> tuple[str, int, tuple[int, ...]] | None:
    """(시각을 뺀 나머지 이름, 시각의 종류, 시각의 차례)."""
    for i, pattern in enumerate(_TIME_PARTS):
        m = pattern.search(name)
        if m:
            text = m.group().lower()
            if i == 6:
                order: tuple[int, ...] = (_MONTHS.index(text[:3]) + 1,)
            else:
                digits = [int(d) for d in re.findall(r"\d{4}|\d{1,2}", text)]
                if i == 2 and text.startswith("q"):
                    digits = digits[::-1]
                order = tuple(digits)
            return re.sub(r"[\s_\-.]+", "", name[: m.start()] + "#" + name[m.end() :]), i, order
    return None


def find_wide_series(columns: list[dict[str, Any]]) -> list[list[str]]:
    """같은 값을 시점마다 한 열씩 적은 묶음들(시점 순서)."""
    groups: dict[tuple[str, int], list[tuple[tuple[int, ...], str]]] = {}
    bare_numbers = 0
    for c in columns:
        if c["kind"] not in ("number", "empty") or c["role"] == "id":
            continue
        bare_numbers += bool(re.fullmatch(r"\d+(?:\.\d+)?", get_readable_name(c["name"])))
        found = split_time_from_name(get_readable_name(c["name"]))
        if found:
            groups.setdefault(found[:2], []).append((found[2], c["name"]))
    out = []
    for (stem, _), items in groups.items():
        if len({order for order, _ in items}) < 3:
            continue
        if stem == "#" and all(get_readable_name(n).isdigit() for _, n in items) and bare_numbers > 1.5 * len(items):
            continue  # 400, 410 … 2490 처럼 파장·번호를 적은 제목이다
        out.append([name for _, name in sorted(items)])
    return out


def ask_wide_series(
    r: DiagnosisReport, columns: list[dict[str, Any]], target: str | None, plan: dict[str, Any]
) -> None:
    """정답이 펼쳐진 시점 가운데 하나인지 본다. 정답보다 뒤 시점인 열은 뺀다."""
    for series in find_wide_series(columns):
        r.add_finding(
            2, "wide_series", "caution" if target in series else "info",
            f"같은 값을 시점마다 한 열씩 적었습니다({join_names(series)}).", columns=series,
        )  # fmt: skip
        if target not in series:
            continue
        answer = r.ask_question(
            "wide_series", "시점이 열로 펼쳐져 있습니다. 이대로 분석할까요?",
            f"{join_names(series)} 은(는) 같은 값을 시점마다 적은 열입니다. '{target}' 을(를) 맞힐 때는 "
            "그보다 앞선 시점만 씁니다.",
            [("keep", "네, 앞선 시점들로 이 열을 맞힙니다"),
             ("reshape", "아니요, 한 행에 한 시점씩 바꿔 다시 올리겠습니다"),
             (UNKNOWN, "모름")],
            blocking=True, by_target=True, phase=TARGET,
        )  # fmt: skip
        late = series[series.index(target) + 1 :]
        if answer == "reshape":
            r.stop_analysis("시점 열을 행으로 바꿔(한 행에 한 시점) 다시 올려 주세요.")
        if late:
            plan["exclude"] = sorted({*plan["exclude"], *late})
            r.add_finding(
                7, "later_series", "info", f"'{target}' 보다 뒤 시점이라 뺀 열: {join_names(late)}", columns=late
            )


# ---------------------------------------------------------------------------
# 입력 열의 모양
# ---------------------------------------------------------------------------
def ask_only_ids(r: DiagnosisReport, columns: list[dict[str, Any]], inputs: list[str]) -> bool:
    """입력이 대상 번호뿐인지(사용자 x 상품 x 점수). 그렇다면 묻고 True."""
    by_name = {c["name"]: c for c in columns}
    plain = [c for c in inputs if by_name[c]["role"] != "date" and not is_named_like(_WHEN_NAME, c)]
    marks = [
        c for c in plain if (is_named_like(ENTITY_NAME, c) or is_named_like(ID_NAME, c)) and by_name[c]["n_unique"] > 20
    ]
    if len(marks) < 2 or len(marks) != len(plain):
        return False
    r.add_finding(2, "only_ids", "caution", f"예측에 쓸 열이 대상 번호뿐입니다({join_names(marks)}).", columns=marks)
    answer = r.ask_question(
        "only_ids", "대상 번호만으로 맞히려는 건가요?",
        f"{join_names(marks)} 은(는) 누구·무엇인지만 알려 줍니다. 이런 자료는 보통 추천 분석으로 풉니다.",
        [("stop", "추천 분석이 필요합니다 — 여기서 멈춥니다"),
         ("go", "그래도 진행합니다 — 이미 나온 번호만 맞힐 수 있습니다"),
         (UNKNOWN, "모름")],
        blocking=True, by_target=True, phase=TARGET, default="stop",
    )  # fmt: skip
    if answer == "stop" and not r.is_waiting("only_ids"):
        r.stop_analysis("추천 분석은 아직 할 수 없습니다. 나이·가격처럼 대상의 특징을 적은 열을 넣어 다시 올려 주세요.",
               beyond=True)  # fmt: skip
    return True


def ask_only_time(r: DiagnosisReport, df: pd.DataFrame, columns: list[dict[str, Any]], inputs: list[str]) -> bool:
    """입력이 날짜·시각뿐인지(날짜 x 매출). 설명할 값이 없으면 앞날을 이어 만드는 일이라, 묻고 True."""
    by_name = {c["name"]: c for c in columns}
    if not inputs or not all(is_time_column(df, by_name[c]) for c in inputs):
        return False
    r.add_finding(
        2, "only_time", "strong", f"예측에 쓸 열이 날짜뿐입니다({join_names(inputs)}). 값을 설명할 다른 열이 없습니다.",
        "날씨·행사·가격처럼 그때의 상황을 적은 열을 더하면 예측할 수 있습니다.", inputs,
    )  # fmt: skip
    answer = r.ask_question(
        "only_time", "날짜만으로 값을 맞히려는 건가요?",
        "날짜와 값뿐인 자료는 보통 앞으로의 값을 이어서 만드는 시계열 예측으로 풉니다. 그 분석은 아직 할 수 없습니다.",
        [("stop", "앞날의 값이 필요합니다 — 여기서 멈춥니다"),
         ("go", "그래도 예측합니다 — 요일·달처럼 되풀이되는 모양만 배웁니다")],
        blocking=True, by_target=True, phase=TARGET, default="stop",
        for_person="지금 기능으로는 할 수 없는 분석일 수 있어",
    )  # fmt: skip
    if answer == "stop" and not r.is_waiting("only_time"):
        r.stop_analysis(
            "날짜와 값만 있어, 앞날을 이어서 만드는 시계열 예측이 필요합니다. 아직 할 수 없는 분석입니다. 그때의 "
            "상황을 적은 열(날씨·행사·가격)을 더해 다시 올리면 예측할 수 있습니다.", beyond=True,
        )  # fmt: skip
    return True


def find_odd_inputs(r: DiagnosisReport, df: pd.DataFrame, columns: list[dict[str, Any]], inputs: list[str]) -> None:
    """글·파일 경로·두 값을 한 칸에 적은 열."""
    texts, pairs, example = [], [], ""
    for c in columns:
        if c["name"] not in inputs or c["kind"] not in ("text", "category"):
            continue
        v = df[c["name"]].dropna().astype(str)
        sample = v if len(v) <= 2000 else v.sample(2000, random_state=0)
        if c["kind"] == "text" or sample.str.contains(_FILE_PATH).mean() >= 0.8:
            texts.append(c["name"])
        elif explain_written_form(v) is not None:  # '14/3' 은 두 값이 아니라 해가 없는 날짜다. 이상한 값 단계가 말한다
            continue
        elif c["n_unique"] > 10 and sample.str.strip().str.fullmatch(_TWO_VALUES).mean() >= 0.8:
            pairs.append(c["name"])
            example = example or str(sample.iloc[0]).strip()
    if texts:
        r.add_finding(
            3, "text_columns", "caution",
            f"긴 글이나 파일 경로가 든 열입니다: {join_names(texts)}. 지금은 뜻을 읽지 못하고 똑같은 글인지만 봅니다.",
            "글에서 알아낸 것(분류·횟수 등)을 따로 열로 적으면 쓸 수 있습니다.", texts,
        )  # fmt: skip
    if pairs:
        r.add_finding(
            3, "two_in_one", "caution", f"한 칸에 두 값이 들어 있습니다(예: {example}): {join_names(pairs)}.",
            "두 열로 나눠 다시 올리면 더 정확해집니다.", pairs,
        )  # fmt: skip
    dates = {c["name"] for c in columns if c.get("kind") == "date" or c.get("role") == "date"}
    if texts and not set(inputs) - set(texts) - dates:  # 글과 날짜뿐 — 값이 적힌 열이 하나도 없다
        r.add_finding(
            8, "only_text", "reject",
            "예측에 쓸 열이 긴 글·파일 경로(와 날짜)뿐입니다. 글·그림의 뜻은 아직 분석하지 못합니다.",
            "나이·금액·지역처럼 값이 적힌 열을 넣어 다시 올려 주세요.",
        )  # fmt: skip
