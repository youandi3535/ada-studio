"""진단이 만든 질문을 처음 보는 사람도 바로 알아듣는 말로 — 보이는 글만 바꾸고, 고르는 값과 하는 일은 그대로 둔다."""

from __future__ import annotations

import re
from typing import Any

from pipelines.tabular_ml.diagnosis.column_names import get_display_name

_TOTAL = {
    "drop": "네. 합계나 평균을 적은 줄입니다",
    "keep": "아니요. 실제 기록입니다",
    "unknown": "모름",
}
# 질문 이름의 앞부분 → (제목, {고르는 값: 보기}). {c}: 열 이름, {v}: 값. 제목이 빈 글이면 원래 제목을 쓴다
_EASY: dict[str, tuple[str, dict[str, str]]] = {
    "intent_horizon": ("얼마나 먼 앞날을 맞힐지", {}),
    "intent_success": ("점수를 매기는 기준", {}),
    "target_kind": (
        "",
        {"regression": "크기입니다 (예: 3번, 120만원처럼 많고 적음이 있는 숫자)"},
    ),
    "hidden_entity": (
        "같은 사람이나 물건이 여러 줄에 나오는 표인가요?",
        {
            "separate": "아니요. 줄마다 다른 사람이나 물건입니다",
            "repeated": "네. 같은 사람이나 물건이 여러 줄에 나옵니다",
        },
    ),
    "entity": (
        "'{c}' 이(가) 같은 줄이 여러 개 있습니다. '{c}' 은(는) 어떤 열인가요?",
        {
            "group": "지점·지역·제품군처럼 묶어 부르는 이름입니다",
            "same": "사람·기계·물건 하나하나를 가리킵니다",
            "none": "보통 숫자나 값입니다. 우연히 같을 뿐입니다",
        },
    ),
    "range": (
        "'{c}' 에 이상해 보이는 값이 있습니다. 잘못 적힌 값인가요?",
        {
            "written": "크기는 맞고 적은 방식만 다릅니다",
            "missing": "네. 잘못 적힌 값입니다",
            "real": "아니요. 맞는 값입니다",
        },
    ),
    "row_date:": (
        "'{c}' 의 숫자가 클수록 나중에 일어난 일인가요?",
        {"time": "네. 시간 순서입니다", "sorted": "아니요. 번호 순서로 늘어놓았을 뿐입니다"},
    ),
    "row_date": ("일이 일어난 날은 어느 열에 적혀 있나요?", {}),
    "independent": (
        "같은 결과가 여러 줄 이어집니다. 이어진 줄들은 한 가지 일인가요?",
        {"rows": "아니요. 줄마다 다른 일입니다", "runs": "네. 이어진 한 덩어리가 한 가지 일입니다"},
    ),
    "survival": (
        "아직 지켜보는 중이라 끝을 모르는 줄이 섞여 있나요?",
        {"plain": "아니요. 모두 끝까지 지켜본 기록입니다"},
    ),
    "wide_series": ("1월, 2월처럼 때마다 열이 따로 있습니다. 앞선 때의 값으로 뒤의 값을 맞힐까요?", {}),
    "rare": ("건수가 아주 적은 결과가 있습니다", {}),
    "target_many": ("맞힐 값의 종류가 아주 많습니다", {}),
    "datemixed": ("'{c}' 에 날짜 순서가 다른 값이 섞여 있습니다", {}),
    "unit": ("'{c}' 에 단위가 섞여 있습니다", {}),
    "target_spelling": (
        "적힌 모양만 조금 다른 값이 있습니다. 같은 뜻인가요?",
        {"merge": "네. 같은 뜻입니다", "keep": "아니요. 서로 다른 종류입니다"},
    ),
    "total_rows": ("합계나 평균을 적은 줄로 보이는 것이 있습니다. 맞나요?", _TOTAL),
    "hidden_totals": ("번호나 이름 없이 합계나 평균만 적은 줄로 보이는 것이 있습니다. 맞나요?", _TOTAL),
    "pii": (
        "'{c}' 은(는) 사람을 알아볼 수 있는 개인정보인가요?",
        {"personal": "네. 개인정보입니다", "keep": "아니요. 직급·지역·상품 같은 분류 값입니다"},
    ),
    "grid": (
        "표에 적힌 숫자는 여러 건을 더하거나 평균 낸 것인가요?",
        {
            "summary": "네. 여러 건을 모은 숫자입니다. 한 건씩 맞히는 데는 쓸 수 없습니다",
            "unit": "네. 하지만 한 건이 아니라 그 묶음(지역·제품 등)의 값을 맞히려고 합니다",
            "records": "아니요. 실제로 있었던 일을 하나씩 적었습니다",
        },
    ),
    "copies": (
        "똑같은 줄이 또 있습니다. 잘못 복사된 줄인가요?",
        {
            "keep": "아니요. 따로 일어난 일입니다",
            "dedupe": "네. 복사된 줄입니다",
        },
    ),
}
_MARK = (
    "'{c}' 에 적힌 {v} 은(는) 진짜 값인가요, 값이 없다는 표시인가요?",
    {"missing": "값이 없다는 표시입니다", "real": "진짜 값입니다"},
)
_FILLED = (
    "'{c}' 에 {v} 이(가) 유난히 많습니다. 실제로 그런 값인가요?",
    {"missing": "아니요. 빈칸을 채웠거나 기본으로 들어간 값입니다", "real": "네. 실제 값입니다"},
)


# 1단계는 무엇인지만 정한다. 보기에 붙은 처리 방법(빼고 분석합니다, 빈 값으로 둡니다 …)은 보이지 않는다
_TREATMENT = re.compile(r"\s*[—-]\s[^—]*(?:뺍니다|맞춥니다|빼고|둡니다|봅니다|채워|남기|씁니다)[^—]*$")
_ONLY_TREATMENT = {
    "이 열을 빼고 분석합니다": "문제가 있는 열로 적어 둡니다",
    "그 행을 빼고 분석합니다": "문제가 있는 줄로 적어 둡니다",
    "그 값만 빈 값으로 둡니다": "잘못 적힌 값으로 적어 둡니다",
    "그대로 둡니다": "문제없는 값입니다",
}


# 문장 속에 남은 처리 방법 → 1단계가 실제로 한 일. 1단계는 열 이름 말고는 아무것도 바꾸지 않는다
_FACTS = (
    (r"가리고 분석에서 뺐습니다", "화면과 AI 에 값을 가렸습니다"),
    (r"가렸고, 학습에서도 뺍니다", "가렸습니다"),
    (r"예측에 쓸 수 없어 뺐습니다", "결과를 맞히는 단서가 되지 못합니다"),
    (r"번호·이름으로 보여 예측에서 뺐습니다", "번호·이름으로 보입니다"),
    (r"보고 번호를 입력에서 뺍니다", "봅니다"),
    (r"번호·이름으로 보고 뺐습니다", "번호·이름으로 보았습니다"),
    (r"행은 모르는 값으로 보고 뺐습니다", "행은 결과를 모르는 줄로 적었습니다"),
    (r"같은 뜻으로 보고 합쳤습니다", "같은 뜻으로 보았습니다"),
    (r"행은 학습에서 뺍니다", "행은 결과를 모르는 줄입니다"),
    (r" ?실제 값이라면 지우면 안 됩니다\.", ""),
    (r", 실제 값이라면 지우면 안 됩니다", ""),
    (r"빈 값으로 두는 것이 낫습니다", "잘못 적힌 값입니다"),
    (r"빈 값으로 두면", "잘못 적힌 값이면"),
    (r"이 열을 빼고 진행합니다", "확인이 필요한 열로 적어 둡니다"),
    (r"그 값만 빈 값으로 둡니다", "잘못 적힌 값으로 적어 둡니다"),
    (r"빈 값으로 보고 진행합니다|빈 값으로 봅니다", "값이 없다는 표시로 적어 둡니다"),
    (r"고르면 분석에서 뺍니다", "골라 주세요"),
    (r"빈 값으로 바꿨습니다", "값이 없는 칸으로 셌습니다"),
    (r" ?한 가지 순서로 맞춰 주세요\.", ""),
    (r"이미 아는 대상의 다른 기록을 예측하기에는 기록이 모자랍니다", "한 대상에 줄이 하나뿐인 것이 많습니다"),
    (r" ?어떻게 할까요\?", ""),
)


def keep_facts_only(text: str) -> str:
    """처리 방법을 말하는 글을 본 사실만 남긴 글로."""
    for old, new in _FACTS:
        text = re.sub(old, new, text)
    return text


def remove_advice(label: str) -> str:
    return _ONLY_TREATMENT.get(label) or keep_facts_only(_TREATMENT.sub("", label))


def say_easily(q: dict[str, Any]) -> dict[str, Any]:
    """질문 하나의 제목과 보기 글을 쉬운 말로 바꾼 사본. 모르는 질문은 그대로."""
    head, colon, rest = q["id"].partition(":")
    values = {str(o["value"]) for o in q["options"]}
    column, _, value = rest.partition("=")
    if head == "code":
        easy = _FILLED if "keep" in values else _MARK
    else:
        easy = _EASY.get(head + colon) or _EASY.get(head)
    # 구간으로 나눌지, 처음 보는 대상까지 맞힐지는 무엇인지가 아니라 어떻게 다룰지다 — 보기로 내지 않는다
    kept = [o for o in q["options"] if (head, o["value"]) not in {("target_kind", "bins"), ("entity", "new")}]
    q = {
        **q,
        "title": keep_facts_only(q["title"]),
        **{k: keep_facts_only(q[k]) for k in ("why", "reason") if q.get(k)},
        "options": [{**o, "label": remove_advice(o["label"])} for o in kept],
    }
    if not easy:
        return q
    title, labels = easy
    said = re.sub(r"\{([cv])\}", lambda m: get_display_name(column) if m[1] == "c" else value, title)
    options = [{**o, "label": labels.get(str(o["value"]), o["label"])} for o in q["options"]]
    return {**q, "title": said or q["title"], "options": options}


_PAIRS = {"은(는)": ("은", "는"), "이(가)": ("이", "가"), "을(를)": ("을", "를"), "(으)로": ("으로", "로")}
_JOSA = re.compile(r"([가-힣0-9])(['’)]*) ?(은\(는\)|이\(가\)|을\(를\)|\(으\)로)")
_DIGIT_ENDS = "013678"  # 영·일·삼·육·칠·팔은 받침이 있다


def fix_particles(text: str) -> str:
    """'은(는)' 처럼 둘 다 적은 토씨를 앞 글자에 맞는 하나로. 영어로 끝나면 읽는 법을 몰라 그대로 둔다."""

    def pick_particle(m: re.Match[str]) -> str:
        last, close, both = m.groups()
        end = (ord(last) - 0xAC00) % 28 if last >= "가" else int(last in _DIGIT_ENDS)
        if both == "(으)로" and (end == 8 or last in "178"):  # ㄹ 받침 뒤에는 '로'
            end = 0
        return last + close + _PAIRS[both][0 if end else 1]

    return _JOSA.sub(pick_particle, text)
