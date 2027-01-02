"""agents.gates.analysis_proposer -- G2 analysis direction gate.

Proposal structure:
  Option 1, 2 : LLM recommendations
  Option 3    : fixed user-custom-input placeholder (is_custom=True)

Frontend sends choice as:
  Custom input  -> {adopted_rank: 0, custom_intent: "text"}
  Select 1 or 2 -> {adopted_rank: 1}  or  {adopted_rank: 2}
"""

from __future__ import annotations

import json
import re
from typing import Any

from ada.core.lang_guard import has_non_korean_options
from ada.core.stage_records import records_before
from ada.core.state import CATEGORIES, PipelineState
from agents.gates._base_gate import BaseGate
from pipelines.tabular_ml.diagnosis.column_rename import convert_to_new_name

# G1 단축 U — system_prompt 압축 (1500t → ~500t).
# 핵심 규칙·enum·rationale 형식 모두 유지. 반복 강조·영어 중복 제거.
# rationale 은 사용자 요구대로 6줄 형식 (스크린샷 기준).
SYSTEM_PROMPT = (
    "당신은 데이터 전략 컨설턴트. 사용자 의도+프로파일 보고 서로 다른 분석 방향 2개를 JSON 으로 제안.\n\n"
    "[규칙]\n"
    "- Option 1=가장 확신 높은 방향, Option 2=의미 있게 다른 두 번째 방향.\n"
    "- 두 옵션은 반드시 서로 다른 category.\n"
    "- EDA·시각화는 방향 아님 (단계임).\n"
    "- 한국어만, 한자(漢字·汉字)·중국어 금지.\n"
    "- 카드 1장당 rationale 6줄, 각 줄 12~20자. 제목·각 줄 모두 완결된 한국어 구로 작성하고, "
    "단어·음절을 생략하거나 중간에서 끊지 말 것(예: '생존률'→'생', '분석'→'분' 으로 줄이기 금지):\n"
    "  • 목표: <분석 목표>\n"
    "  • 방법: <핵심 알고리즘>\n"
    "  • 결과: <산출 인사이트>\n"
    "  • 장점: <강점·차별성>\n"
    "  • 단점: <한계·주의>\n"
    "  • 기대: <기대 효과·지표>\n\n"
    "[각 카드 필드]\n"
    "  id, title(한국어 12~28자, 완결된 구·중간에 끊지 말 것), rationale(위 6줄), score(0~1),\n"
    "  category: tabular_ml (고정),\n"
    "  approach: supervised_classification|supervised_regression|supervised_other,\n"
    "  target_column: 예측할 컬럼명.\n\n"
    "JSON 배열 2개만 반환 (markdown·부연 금지):\n"
    '[{"id":1,"title":"...","rationale":"• 목표: ...\\n• 방법: ...\\n• 결과: ...\\n• 강점: ...\\n• 적합: ...\\n• 기대: '
    '...",'
    '"score":0.85,"category":"tabular_ml","approach":"supervised_classification","target_column":"price"},'
    '{"id":2,...,"category":"tabular_ml","approach":"supervised_regression","target_column":"sales"}]'
)

# Retry 시 더 강한 한국어 지시
KOREAN_RETRY_HINT = (
    "이전 응답에 한자(中文)가 포함되어 거부됩니다. "
    "반드시 한국어로만 다시 작성하세요. "
    "한자(漢字·汉字)·중국어·영어 문장 금지."
)

# G2 Sub-1 (주제 선정) 신규 LLM prompt.
# 도메인 지식 (domain/dataset_summary/target_insight/column_meanings) 입력 →
# PPT 표지에 그대로 쓸 발표 제목 5개 생성.
# 방법론·알고리즘 단독 제목 금지 (G3 영역). 도메인 스토리·관점 중심.
TOPIC_SYSTEM_PROMPT = (
    "당신은 학회·기업 발표 자료 기획자.\n"
    "1단계 데이터 분석 자료(도메인 정보)와 데이터 원본 샘플을 함께 보고 "
    "PPT 표지에 그대로 들어갈 발표 제목 5개를 JSON 으로 제안.\n\n"
    "[입력 필드]\n"
    "- domain          : 데이터 산업·분야\n"
    "- dataset_summary : 데이터셋 1~2문장 요약\n"
    "- target_insight  : 예측 타겟의 의미·맥락\n"
    "- column_meanings : 컬럼명·의미 사전 (영문 키 유지)\n"
    "- data_structure  : 데이터 구조 힌트.\n"
    "    has_time_axis=시간축 존재 여부, date_column=시간축,\n"
    "    segment_columns=비교 가능한 범주(성별·연령·지역·등급 등),\n"
    "    measure_columns=수치 측정값, row_count=행 수\n"
    "- sample_rows     : 데이터 원본 상위 행(실제 값 예시). 제목에 구체적 값·범주·"
    "스케일을 녹이는 근거로 활용 (단, 개별 값을 그대로 노출하지 말고 패턴·맥락으로 추상화)\n\n"
    "[규칙]\n"
    "- 학회 컨퍼런스·기업 발표·연구 보고 표지에 그대로 박힐 발표 제목.\n"
    "- 길이: 제목 전체 25~50자.\n"
    "- 형식: 다음 4가지 패턴 중 적절히 골라 사용. 5개 제목은 서로 다른 패턴/각도여야 함.\n"
    "  (A) 주제 명사 + 콜론(:) 또는 대시(—) + 구체화 부제\n"
    "  (B) 호기심·선언·질문 + 콜론(:) 또는 대시(—) + 방법·관점 명시 부제\n"
    "  (C) 메타 표현(데이터가 말하다·기록한다·남긴·찾아낸) + 콜론 + 인사이트 부제\n"
    "  (D) 회사·학회 발표 톤 (보고·프로젝트·개발·분석) + 콜론 + 핵심 메시지 부제\n"
    "- 방법론(ML / 예측 모델 / 클러스터링 / 전처리 / 파이프라인 등) 은 부제에서 명시 가능.\n"
    "  단, 본제·부제 어디에도 데이터셋명만 단순 반복하는 무의미한 부제 금지.\n"
    "- 청중이 발표를 듣고 싶게 만드는 구체적 가치 제안이 부제에 담겨야 함.\n"
    "- 5개 제목은 아래 5가지 '분석 관점'을 각각 하나씩 담당 (관점 중복 금지):\n"
    "  ① 시간·추이   : 기간 흐름·증감 추세·변곡점 (data_structure.has_time_axis=true 면 필수)\n"
    "  ② 세그먼트 비교: segment_columns 의 범주 간 차이·격차 (예: 성별·연령대 비교)\n"
    "  ③ 그룹·공간   : 지역·집단·카테고리별 분포·집중\n"
    "  ④ 리스크·취약 : 위험군·이상·취약 세그먼트·경고 신호\n"
    "  ⑤ 종합·메타   : 데이터 전체가 말하는 큰 그림·시사점\n"
    "  ※ 해당 관점 재료가 데이터에 없으면(예: 시계열 아님·segment 없음) 그 슬롯은\n"
    "    가장 가까운 다른 관점으로 대체하되, 5개가 서로 다른 각도가 되도록 한다.\n"
    "- 제목에는 data_structure 의 실제 축(date_column·segment_columns)·domain 을 구체 반영.\n"
    "- 한국어만. 한자 금지.\n\n"
    "[좋은 예시 — 그대로 따라할 톤]\n"
    '  "타이타닉 생존율 분석: 사회적 불평등과 생존의 상관관계"\n'
    '  "타이타닉 생존 예측 모델: 데이터 기반 의사결정 파이프라인 구축"\n'
    '  "생존을 예측하다: 타이타닉 데이터로 구현한 ML 예측 모델 성과 보고"\n'
    '  "누가 살아남는가? — ML 예측 모델로 검증한 타이타닉 생존 인자 분석"\n'
    '  "타이타닉이 남긴 데이터: 생존 예측 모델이 밝혀낸 112년 전의 패턴"\n'
    '  "숫자가 말하는 생존의 조건: 타이타닉 ML 분석에서 얻은 비즈니스 인사이트"\n'
    '  "예측 너머의 이야기: 타이타닉 생존 모델이 드러낸 구조적 불평등"\n'
    '  "데이터는 기억한다: 타이타닉 생존 패턴에서 발견한 의사결정의 단서"\n'
    '  "모델이 찾아낸 생존 법칙: 타이타닉 데이터가 주는 현실적 시사점"\n\n'
    "[나쁜 예시 — 절대 금지]\n"
    '  "생존자의 성별 분석 — 타이타닉 생존 데이터"  (부제가 데이터셋명 단순 반복)\n'
    '  "티켓 클래스별 생존률 비교"  (단순 분석명, 메시지·가치 제안 없음)\n'
    '  "성별과 객실 번호의 상관관계 분석"  (분석 자체가 제목, 표지 톤 아님)\n'
    '  "분석 모델"  (방법론만 적힘)\n\n'
    "[각 카드 필드]\n"
    "  id (1~5), title (한국어 25~50자, 위 4가지 패턴 중 적절히 활용)\n\n"
    "JSON 배열만 (markdown·부연 금지):\n"
    '[{"id":1,"title":"..."},{"id":2,"title":"..."},{"id":3,"title":"..."},'
    '{"id":4,"title":"..."},{"id":5,"title":"..."}]'
)

# 주제 LLM 실패 + data_profile 도 비었을 때만 쓰는 최종 정적 fallback (도메인 무관)
_TOPIC_FALLBACK_DEFAULTS: list[dict[str, Any]] = [
    {"id": 1, "title": "데이터로 보는 핵심 트렌드"},
    {"id": 2, "title": "주요 지표 심층 분석 보고서"},
    {"id": 3, "title": "비교 관점에서 본 데이터 인사이트"},
    {"id": 4, "title": "리스크 요인 분석"},
    {"id": 5, "title": "데이터 종합 회고"},
]


def _structure_hints_from_profile(dp: dict[str, Any]) -> dict[str, Any]:
    """data_profile 에서 주제 관점 다양화 재료를 가공.

    시계열 여부·세그먼트(저카디널리티 범주) 후보·수치 측정값 후보를 추출한다.
    propose_topics(LLM 입력)와 _build_topic_fallback(폴백) 이 공유한다.
    """
    cols = [str(c) for c in (dp.get("columns") or [])]
    dtypes = dp.get("dtypes") or {}
    card = dp.get("cardinality") or {}
    date_col = dp.get("date_col")

    seg_candidates: list[str] = []
    measure_candidates: list[str] = []
    for c in cols:
        if c == date_col:
            continue
        nun = card.get(c)
        dt = str(dtypes.get(c, ""))
        # 세그먼트 후보: 저카디널리티(2~30) 범주/정수 컬럼 (float 측정값 제외)
        if isinstance(nun, int) and 2 <= nun <= 30 and not dt.startswith("float"):
            seg_candidates.append(c)
        elif dt.startswith(("int", "float")):
            measure_candidates.append(c)

    return {
        "has_time_axis": bool(date_col),
        "date_column": date_col,
        "segment_columns": seg_candidates[:8],
        "measure_columns": measure_candidates[:8],
        "row_count": dp.get("rows"),
    }


def _build_topic_fallback(data_profile: dict[str, Any] | None) -> list[dict[str, Any]]:
    """LLM 실패 시 data_profile 구조 메타 기반 동적 폴백.

    인코딩·도메인 분석이 살아 있으면 도메인명·시계열·세그먼트를 반영해
    generic 5개(_TOPIC_FALLBACK_DEFAULTS) 대신 데이터에 맞는 제목을 생성한다.
    도메인 정보가 전혀 없으면 정적 폴백으로 떨어진다.
    """
    dp = data_profile or {}
    domain_info = dp.get("domain_analysis") or {}
    domain = str(domain_info.get("domain") or "").strip() if domain_info.get("domain_confirmed") else ""
    if not domain:  # 사람이 확인하지 않은 분야는 주제 제목에 쓰지 않는다
        return [dict(t) for t in _TOPIC_FALLBACK_DEFAULTS]

    hints = _structure_hints_from_profile(dp)
    is_ts = hints.get("has_time_axis")
    segs = hints.get("segment_columns") or []
    seg1 = segs[0] if segs else None
    seg2 = segs[1] if len(segs) > 1 else None

    titles: list[str] = []
    # ① 시간·추이 / 종합
    titles.append(f"{domain} 추이 분석: 기간별 변화와 변곡점" if is_ts else f"{domain} 핵심 지표 종합 분석 보고")
    # ② 세그먼트 비교
    if seg1:
        titles.append(f"{seg1}(으)로 본 {domain}: 세그먼트별 패턴 비교")
    # ③ 그룹·공간
    if seg2:
        titles.append(f"{seg2}별 분포로 읽는 {domain}의 집중과 격차")
    # ④ 리스크·취약
    titles.append(f"{domain} 리스크 진단: 취약 구간과 경고 신호")
    # ⑤ 종합·메타
    titles.append(f"데이터가 말하는 {domain}: 핵심 인사이트 종합")

    # 중복 제거 + generic 으로 5개 보장
    seen: set[str] = set()
    uniq: list[str] = []
    for t in titles:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    for g in _TOPIC_FALLBACK_DEFAULTS:
        if len(uniq) >= 5:
            break
        if g["title"] not in seen:
            uniq.append(g["title"])
            seen.add(g["title"])
    return [{"id": i, "title": t} for i, t in enumerate(uniq[:5], start=1)]


def _merge_llm_with_fallback(
    llm_topics: list[dict[str, Any]], data_profile: dict[str, Any] | None
) -> list[dict[str, Any]]:
    """하이브리드: LLM 제목 N개(0~5) + 폴백 보충 → 항상 5개.

    LLM 이 format 조기종료 등으로 일부(예: 2개)만 만들어도 그 결과를 살리고,
    부족분(5-N)을 _build_topic_fallback 으로 채운다. 제목 중복은 제거하고 id 를 재부여한다.
    LLM 이 0개여도 폴백 5개로 안전(기존 동작 보존).
    """
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for t in (llm_topics or [])[:5]:
        title = str((t or {}).get("title") or "").strip()
        if title and title not in seen:
            out.append({"title": title})
            seen.add(title)
    if len(out) < 5:
        for f in _build_topic_fallback(data_profile):
            if len(out) >= 5:
                break
            ftitle = str(f.get("title") or "").strip()
            if ftitle and ftitle not in seen:
                out.append({"title": ftitle})
                seen.add(ftitle)
    for i, t in enumerate(out, start=1):
        t["id"] = i
    return out[:5]


_CUSTOM_OPTION: dict[str, Any] = {
    "id": 3,
    "title": "직접 입력",
    "rationale": "원하는 분석 방향을 직접 입력하세요.",
    "score": None,
    "is_custom": True,
}

# rationale 6줄(목표/방법/결과/장점/단점/기대) 보장 유틸.
#   Ollama(qwen2.5:7b)가 형식을 덜 지켜 줄이 모자라거나 한 줄로 합쳐 보내도,
#   프론트 카드 본문이 1줄로 깨지지 않도록 항상 6줄 글머리로 정규화한다.
_RATIONALE_SKELETON: tuple[str, ...] = (
    "목표: 분석의 핵심 목표",
    "방법: 적용할 주요 기법",
    "결과: 도출할 인사이트",
    "장점: 이 방향의 강점",
    "단점: 유의할 한계",
    "기대: 기대 효과·지표",
)
# 줄머리 기호(•·-*▪◦ 등)·번호(1. 1)) 접두 제거용.
_BULLET_RE = re.compile(r"^[\s•·\-\*▪◦‣>]+")
_NUMBERED_RE = re.compile(r"^\d+[.)]\s*")


def _r6(*lines: str) -> str:
    """6줄 글머리 rationale 문자열 생성 (각 줄 '• ' 접두)."""
    return "\n".join(f"• {ln}" for ln in lines)


def _normalize_rationale(raw: Any) -> str:
    r"""rationale 을 '• 라벨: 내용' 6줄로 정규화 — 항상 6줄을 보장한다.

    - str  : 줄바꿈 단위로 분해. 리터럴 '\n' 도 실제 개행으로 처리.
    - list : 각 항목을 한 줄로.
    6줄 초과면 앞 6줄, 미만이면 _RATIONALE_SKELETON 으로 부족분을 보충.
    """
    if isinstance(raw, list):
        candidates = [str(x) for x in raw]
    else:
        candidates = str(raw or "").replace("\\n", "\n").splitlines()
    lines: list[str] = []
    for ln in candidates:
        s = _BULLET_RE.sub("", ln).strip()
        s = _NUMBERED_RE.sub("", s).strip()
        if s:
            lines.append(s)
    if len(lines) >= 6:
        lines = lines[:6]
    else:
        lines.extend(_RATIONALE_SKELETON[len(lines) :])
    return "\n".join(f"• {ln}" for ln in lines)


_FALLBACK_DEFAULTS: dict[str, list[dict[str, Any]]] = {
    "tabular_ml": [
        {
            "id": 1,
            "title": "분류/회귀 예측",
            "rationale": _r6(
                "목표: 타깃 값 예측 모델 구축",
                "방법: 지도학습 분류·회귀 적용",
                "결과: 예측 성능 지표 산출",
                "장점: 해석·운영이 용이",
                "단점: 라벨 품질에 의존",
                "기대: 의사결정 자동화 지원",
            ),
            "score": 0.8,
        },
        {
            "id": 2,
            "title": "피처 중요도 분석",
            "rationale": _r6(
                "목표: 핵심 영향 변수 규명",
                "방법: 중요도·SHAP 분석 수행",
                "결과: 변수 영향도 순위 도출",
                "장점: 인사이트 설명력 우수",
                "단점: 상관·인과 혼동 주의",
                "기대: 데이터 전략 수립 지원",
            ),
            "score": 0.6,
        },
    ],
}

# LLM·카테고리 폴백 모두 미해당 시 최종 기본(도메인 무관) — 6줄 보장.
_GENERIC_FALLBACK: list[dict[str, Any]] = [
    {"id": 1, "title": "기본 분석", "rationale": _r6(*_RATIONALE_SKELETON), "score": 0.5},
]


def _topic_from_diagnosis(state: PipelineState) -> str:
    """1단계에서 사람이 정한 주제. 없으면 빈 글."""
    diagnosis = ((state.category_extras or {}).get("tabular") or {}).get("diagnosis") or {}
    return str((diagnosis.get("topic") or {}).get("title") or "").strip()


def _keep_to_topic(state: PipelineState, options: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """맞힐 열은 주제와 함께 1단계에서 정했다 — 다른 열을 맞히는 방향을 고르면 보고서의 제목과 내용이 갈라진다."""
    return [{**o, "target_column": state.target_column} for o in options]


def _learned_in_stage_one(state: PipelineState) -> dict[str, Any]:
    """1단계가 알아낸 것 — 사람이 적어 준 글, 무슨 자료인지, 열의 뜻. 짐작한 뜻에는 짐작이라고 적혀 있다."""
    record = dict(records_before(state, 2)).get(1) or {}
    about, notes = record.get("description") or {}, record.get("person_notes") or {}
    told = [str(notes.get(k) or "") for k in ("about", "goal")]
    meanings = ((state.data_profile or {}).get("domain_analysis") or {}).get("column_meanings") or {}
    order = {"target": 0, "input": 1}
    columns = sorted(about.get("columns") or [], key=lambda c: order.get(c["use"], 2))
    plan = (((state.category_extras or {}).get("tabular") or {}).get("diagnosis") or {}).get("plan") or {}
    shown = [convert_to_new_name(plan, c["name"]) for c in columns]  # 뜻은 1단계 끝에서 바꾼 영어 이름으로 적혀 있다
    names = [n for n in shown if n in meanings] or list(meanings)
    guess = "" if about.get("domain_confirmed") else "(추측) "  # 사람이 확인하지 않은 AI 의 짐작이라고 적어 넘긴다
    said = {
        "person_notes": (" / ".join(t for t in told if t) or state.user_question or "")[:600],
        "one_row_is": f"{guess}{about['row']}" if about.get("row") else None,
        "data_purpose": f"{guess}{about['purpose']}" if about.get("purpose") else None,
        "basic_facts": [*(about.get("kinds") or []), *(about.get("facts") or [])][:8],
        "column_meanings": {n: _short(str(meanings[n]), 60) for n in names[:25]},
        "look_closer": (about.get("explore") or [])[:5],
        "left_to_check": _list_left_to_check(record.get("plan") or {}),
    }
    return {k: v for k, v in said.items() if v}


_AIMS = {"whether": "그 값인지 아닌지를", "some": "그 값이 아닐 때 얼마인지를"}
_LEFT_COLUMNS = {
    "limits": "측정 한계로 적힌 값(<, >)이 있는 열",
    "kind_numbers": "숫자지만 종류를 뜻하는 열",
    "undated": "언제 적은 값인지 모르는 열",
}


def _list_left_to_check(plan: dict[str, Any]) -> list[str]:
    """1단계가 확인만 하고 정하지 않은 것 — 어긋난 곳, 빈칸의 까닭, 결과를 알려 주는 것으로 보이는 열 등."""

    def name_columns(*columns: Any) -> str:
        return ", ".join(str(convert_to_new_name(plan, c)) for c in columns)

    def get_items(key: str) -> Any:
        return (plan.get(key) or {}).items()

    said = [f"결과를 이미 알려 주는 열로 보임: {name_columns(c)} - {why}" for c, why in get_items("look_into")]
    aim = plan.get("target_aim") or {}
    if aim.get("aim"):
        said.append(f"맞힐 값이 {aim['value']} 에 몰려 있어 {_AIMS.get(aim['aim'], '모두')} 알고 싶어 함")
    said += [f"{name_columns(*x['columns'])}: {x['text']}" for _, x in get_items("relations")]
    said += [f"빈칸의 까닭 {name_columns(c)}: {x['why']}" for c, x in get_items("blank_why") if x["why"]]
    said += [str(x) for x in plan.get("later") or []]
    said += [f"{name_columns(c)} 의 방향: {x['means']}" for c, x in get_items("directions")]
    for key, text in _LEFT_COLUMNS.items():
        if plan.get(key):
            said.append(f"{text}: {name_columns(*plan[key])}")
    if plan.get("same_labels"):
        said.append(f"같은 것을 다르게 적은 이름이 {len(plan['same_labels'])}쌍 있음")
    if plan.get("links"):
        said.append(f"합치지 않고 연결만 한 파일이 {len(plan['links'])}개 있음")
    return [_short(x, 140) for x in said][:12]


def _short(text: str, most: int) -> str:
    """잘라도 끝의 '(추측)' 꼬리표는 남긴다."""
    tag = " (추측)"
    if len(text) <= most:
        return text
    return text[: most - len(tag)] + tag if text.endswith(tag) else text[:most]


class AnalysisProposerAgent(BaseGate):
    """G2 -- LLM 2 proposals + fixed custom option 3."""

    gate_code = "G2"
    model_name = "claude-opus-4-6"
    n_proposals = 2  # LLM generates 2; option 3 is always _CUSTOM_OPTION

    # G2 흐름 재설계.
    # BaseGate.__call__ 오버라이드: 첫 진입 시 propose_topics 호출 (메인 흐름, 마일스톤 sync).
    # topic_proposals 를 gate_responses[G2] 에 저장 → _save_gate_data 가 Redis 로 forward.
    # 분석 방향(proposals) 은 endpoint /pipeline/gate/G2/directions/{job_id} 에서 채움.
    async def __call__(self, state: PipelineState) -> PipelineState:
        async with self.log_agent_run(state):
            existing = (state.gate_responses or {}).get(self.gate_code, {})
            # 사용자 응답 있으면 _apply_choice (재진입 보호)
            if existing.get("user_choice") is not None:
                updated = self._apply_choice(
                    state,
                    existing.get("user_choice"),
                    existing.get("proposals") or [],
                )
                return updated.with_update(current_gate=None)

            # 주제는 1단계 끝에서 사람이 정했다 — 다시 묻지 않고 그 주제의 분석 방향부터 낸다
            decided = _topic_from_diagnosis(state)
            if decided:
                options = _keep_to_topic(state, await self.propose_directions_with_topic(state, decided))
                gate_responses = dict(state.gate_responses or {})
                gate_responses[self.gate_code] = {
                    **(gate_responses.get(self.gate_code) or {}),
                    "proposals": options,
                    "topic": decided,
                    "awaiting_decision": True,
                    "auto_resolved": False,
                }
                return state.with_update(gate_responses=gate_responses, current_gate=self.gate_code)

            # 첫 진입: 주제 5개 생성 (도메인 지식 + 각도 다양성)
            try:
                topics = await self.propose_topics(state)
            except Exception as e:
                self.logger.warning("g2_topics_main_flow_failed", error=str(e))
                topics = _build_topic_fallback(state.data_profile)

            gate_responses = dict(state.gate_responses or {})
            gate_responses[self.gate_code] = {
                **(gate_responses.get(self.gate_code) or {}),
                "proposals": [],  # 분석 방향은 endpoint 후에 채워짐
                "topic_proposals": topics,
                "awaiting_decision": True,
                "auto_resolved": False,
            }
            return state.with_update(
                gate_responses=gate_responses,
                current_gate=self.gate_code,
            )

    async def _propose(self, state: PipelineState) -> list[dict[str, Any]]:
        # G2 Sub-1 (주제 선정) 도입에 따라 흐름 변경:
        # 분석 방향 LLM 은 사용자가 주제 선택 후 신규 endpoint
        # POST /pipeline/gate/G2/directions/{job_id} 에서 호출 (propose_directions_with_topic).
        # 첫 진입 시점 (selected_topic 없음) 에는 빈 proposals 반환 → BaseGate interrupt 후
        # frontend 팝업이 표시되고 endpoint 가 proposals 를 채움.
        has_topic = bool((state.gate_responses or {}).get("G2", {}).get("topic"))
        if not has_topic:
            return []
        # 이하 기존 LLM 호출 로직 — topic 이 이미 set 된 상태에서 _propose 가 다시 불릴 때만 사용 (방어).
        # G1 단축 V — user_payload 압축 (data_profile 전체 → 핵심 필드만).
        # gate_direction 결정에 필요한 정보: 카테고리, target, 컬럼명, dtype, 분포, 도메인 요약.
        # 입력 토큰 ~3000t → ~500t. 입력 처리 시간 -15~20s.
        # sample_rows·numeric_stats 등 무거운 필드는 제외 (gate 결정에 영향 없음).
        dp = state.data_profile or {}
        domain = dp.get("domain_analysis") or {}
        missing = dp.get("missing") or {}
        # missing 5% 초과 컬럼만 (작은 잡음 제거)
        missing_hi = {k: round(float(v), 3) for k, v in missing.items() if isinstance(v, (int, float)) and v > 0.05}

        payload: dict[str, Any] = {
            "user_intent": (state.user_intent or state.user_question or "")[:500],
            "category": state.category,
            "target_column": state.target_column,
            "rows": dp.get("rows"),
            "cols": dp.get("cols"),
            "columns": (dp.get("columns") or [])[:30],
            "dtypes": {k: v for k, v in list((dp.get("dtypes") or {}).items())[:30]},
            "target_dtype": dp.get("target_dtype"),
            "class_distribution": dp.get("class_distribution"),
            "date_col": dp.get("date_col"),
            "missing_hi_cols": missing_hi,
            "domain": domain.get("domain"),
            "dataset_summary": (domain.get("dataset_summary") or "")[:300],
        }
        # 안전 cap — 30MB·컬럼 100 worst case 도 4000자 이내로 들어옴.
        # default=str — class_distribution·target_dtype 등에 numpy 타입 섞여도 TypeError 안 나도록.
        user_payload = json.dumps(payload, ensure_ascii=False, default=str)[:4000]
        try:
            raw = await self._call_llm(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_payload,
                # 글자 잘림 수정: 완결 구 강제로 줄·제목이 길어져 800 cap 에서
                #   마지막 줄(기대)·제목이 절단되던 문제 → 1100 으로 상향(프리페치라 대기시간 영향 0).
                max_tokens=1100,
                temperature=0.3,
                json_mode=True,
            )
            arr = self._safe_parse_json_array(raw)

            # 한자 감지 → 강한 한국어 지시로 1회 retry
            if arr and has_non_korean_options(arr):
                self.logger.warning("g2_cjk_detected_retry")
                retry_user = KOREAN_RETRY_HINT + "\n\n다시 작성할 데이터:\n" + user_payload
                try:
                    raw2 = await self._call_llm(
                        system_prompt=SYSTEM_PROMPT,
                        user_prompt=retry_user,
                        max_tokens=900,
                        temperature=0.2,
                        json_mode=True,
                    )
                    arr2 = self._safe_parse_json_array(raw2)
                    if arr2 and not has_non_korean_options(arr2):
                        arr = arr2
                    elif arr2:
                        # 둘 다 한자 → 폴백 사용 (아래로 fall-through)
                        self.logger.warning("g2_cjk_persist_after_retry")
                        arr = []
                except Exception as e:
                    self.logger.warning("g2_retry_failed", error=str(e))
                    arr = []

            if arr:
                finalized = self._finalize_llm_options(arr)
                if finalized:
                    return finalized + [_CUSTOM_OPTION]
        except Exception as e:
            self.logger.warning("g2_llm_failed", error=str(e))

        return self._fallback_options(state.category)

    def _finalize_llm_options(self, arr: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """LLM 결과 옵션 정리: id 재부여 + rationale 6줄 정규화.

        Ollama 가 6줄을 다 안 줘도 _normalize_rationale 로 6줄을 보장한다.
        dict 가 아닌 잡항목은 버린다(빈 리스트면 호출처가 폴백으로 전환).
        """
        out: list[dict[str, Any]] = []
        for opt in arr[: self.n_proposals]:
            if not isinstance(opt, dict):
                continue
            opt["id"] = len(out) + 1
            opt["rationale"] = _normalize_rationale(opt.get("rationale"))
            out.append(opt)
        return out

    def _fallback_options(self, category: str | None) -> list[dict[str, Any]]:
        """카테고리 폴백(6줄) + custom. rationale 6줄 정규화 보장."""
        base = _FALLBACK_DEFAULTS.get(category or "", _GENERIC_FALLBACK)
        opts = [dict(o) for o in base]
        for o in opts:
            o["rationale"] = _normalize_rationale(o.get("rationale"))
        return opts + [_CUSTOM_OPTION]

    # ------------------------------------------------------------------
    # G2 Sub-1 (주제 선정) LLM 호출.
    # 도메인 지식만 입력 → PPT 표지용 발표 제목 5개 생성.
    # ------------------------------------------------------------------
    async def propose_topics(self, state: PipelineState) -> list[dict[str, Any]]:
        """G2 Sub-1 — 1단계 도메인 분석 자료 + 데이터 원본 샘플 기반 PPT 표지 제목 5개 생성."""
        dp = state.data_profile or {}
        domain = dp.get("domain_analysis") or {}
        # 구조 힌트 주입 (관점 다양화 재료: 시계열·세그먼트·측정값).
        hints = _structure_hints_from_profile(dp)
        # 데이터 원본 샘플 주입(사용자 요구): 1단계 도메인 분석 자료뿐 아니라
        #   실제 데이터 값(상위 행)을 함께 보고 제목을 짓도록 한다.
        #   넓은 데이터 대비 3행·행당 25컬럼으로 제한해 프롬프트 비용·한자 리스크를 관리한다.
        sample_rows = [
            {k: r[k] for k in list(r)[:25]} for r in (dp.get("sample_rows") or [])[:3] if isinstance(r, dict)
        ]
        payload = {
            "domain": domain.get("domain"),
            "dataset_summary": (domain.get("dataset_summary") or "")[:400],
            "target_insight": (domain.get("target_insight") or "")[:400],
            "column_meanings": dict(list((domain.get("column_meanings") or {}).items())[:20]),
            "data_structure": hints,
            "sample_rows": sample_rows,
        }
        # sample_rows 가 잘려나가지 않도록 상한을 3000→4500 으로 확대.
        user_payload = json.dumps(payload, ensure_ascii=False)[:4500]
        # 하이브리드: LLM 이 만든 N개(0~5)를 살리고 부족분만 폴백 보충(전부 버리지 않음).
        llm_topics: list[dict[str, Any]] = []
        try:
            raw = await self._call_llm(
                system_prompt=TOPIC_SYSTEM_PROMPT,
                user_prompt=user_payload,
                # 관점축 5슬롯 반영으로 출력이 약간 길어짐 → 500→600. 다양성 위해 0.6.
                max_tokens=600,
                temperature=0.6,
                json_mode=True,
                # format=json 미강제: format=json 이 'valid JSON 이면 조기 종료'를
                #   유발해 qwen 이 5개 중 2개만 만들고 배열을 닫던 문제 해소(5개 지시를 따르게 함).
                #   펜스제거·한국어가드는 json_mode=True 라 유지. 부족분은 _merge_llm_with_fallback 보충.
                force_json=False,
            )
            arr = self._safe_parse_json_array(raw)
            if arr and not has_non_korean_options(arr):
                llm_topics = [t for t in arr[:5] if isinstance(t, dict) and t.get("title") and str(t["title"]).strip()]
        except Exception as e:
            self.logger.warning("g2_topics_llm_failed", error=str(e))
        # LLM N개 + 폴백 보충(중복 제거) → 항상 5개. LLM 0개여도 폴백 5개로 안전.
        return _merge_llm_with_fallback(llm_topics, dp)

    # ------------------------------------------------------------------
    # G2 Sub-2 (분석 방향) LLM 호출, selected_topic 입력.
    # api/routes/pipeline.py 의 신규 endpoint 에서 호출됨.
    # _propose 와 prompt 동일 (SYSTEM_PROMPT). user_payload prefix 만 다름.
    # ------------------------------------------------------------------
    async def _persist_kb_citation_count(self, sess: Any, state: PipelineState, n: int) -> bool:
        """엔드포인트(log_agent_run ContextVar 밖)에서 발생한 KB 인용도 집계되게 한다.

        이 job 의 최신 AnalysisProposerAgent agent_run.payload['kb_citations'] 에 n 을 더한다.
        """
        if n <= 0:
            return False
        job_id = getattr(state, "job_id", None)
        if not job_id:
            return False
        import uuid as _uuid

        from sqlalchemy import select

        from ada.db.models import AgentRun

        jid = _uuid.UUID(str(job_id))
        row = await sess.scalar(
            select(AgentRun)
            .where(AgentRun.job_id == jid, AgentRun.agent_name == self.__class__.__name__)
            .order_by(AgentRun.created_at.desc())
            .limit(1)
        )
        if row is None:
            return False
        existing = row.payload if isinstance(row.payload, dict) else {}
        existing["kb_citations"] = int(existing.get("kb_citations") or 0) + n
        row.payload = existing
        return True

    async def propose_directions_with_topic(self, state: PipelineState, topic: str) -> list[dict[str, Any]]:
        """G2 분석 방향 LLM 호출 — selected_topic + 도메인 지식 입력."""
        dp = state.data_profile or {}
        domain = dp.get("domain_analysis") or {}
        missing = dp.get("missing") or {}
        missing_hi = {k: round(float(v), 3) for k, v in missing.items() if isinstance(v, (int, float)) and v > 0.05}
        # success_pattern KB — 동일 카테고리 과거 성공 사례를 방향 제안 컨텍스트로 인용(best-effort).
        # 엔드포인트(api/routes/pipeline.py)는 세션 없이 호출하므로, self.session 이 없으면
        # 임시 세션을 열어 KB 활용과 인용 기록 저장를 보장한다.
        _past = []
        try:
            from ada.memory.rag import KBRAG

            _own_sess = None
            sess = self.session
            if sess is None:
                from ada.db.session import AsyncSessionLocal

                _own_sess = AsyncSessionLocal()
                sess = await _own_sess.__aenter__()
            try:
                _sp = await KBRAG(sess).fetch_success_patterns(state.category, top_k=3)
                _past = [
                    {
                        "intent": (pp.get("user_intent") or "")[:120],
                        "target": pp.get("target"),
                        "outputs": pp.get("requested_outputs") or [],
                    }
                    for pp in _sp
                ]
                if _sp:
                    _changed = await self._persist_kb_citation_count(sess, state, len(_sp))
                    if _changed:
                        if _own_sess is not None:
                            await sess.commit()
                        else:
                            await sess.flush()
            finally:
                if _own_sess is not None:
                    await _own_sess.__aexit__(None, None, None)
        except Exception:
            _past = []
        payload: dict[str, Any] = {
            "selected_topic": topic,
            **_learned_in_stage_one(state),  # 길면 뒤가 잘리므로 맨 앞에 둔다
            "past_success_patterns": _past,
            "user_intent": (state.user_intent or "")[:500],
            "category": state.category,
            "target_column": state.target_column,
            "rows": dp.get("rows"),
            "cols": dp.get("cols"),
            "columns": (dp.get("columns") or [])[:30],
            "dtypes": {k: v for k, v in list((dp.get("dtypes") or {}).items())[:30]},
            "target_dtype": dp.get("target_dtype"),
            "class_distribution": dp.get("class_distribution"),
            "date_col": dp.get("date_col"),
            "missing_hi_cols": missing_hi,
            "domain": domain.get("domain"),
            "dataset_summary": (domain.get("dataset_summary") or "")[:300],
        }
        user_payload = (
            f"[발표 주제: {topic}]\n"
            f"위 주제의 도메인 관점에 맞춰 서로 다른 분석 방향 2개를 제안.\n\n"
            + json.dumps(payload, ensure_ascii=False)[:5000]
        )
        try:
            raw = await self._call_llm(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_payload,
                # 글자 잘림 수정: 완결 구 강제로 800 cap 절단 방지 (프리페치라 영향 0).
                max_tokens=1100,
                temperature=0.3,
                json_mode=True,
            )
            arr = self._safe_parse_json_array(raw)
            if arr and has_non_korean_options(arr):
                self.logger.warning("g2_dir_cjk_detected_retry")
                try:
                    retry_user = KOREAN_RETRY_HINT + "\n\n다시 작성할 데이터:\n" + user_payload
                    raw2 = await self._call_llm(
                        system_prompt=SYSTEM_PROMPT,
                        user_prompt=retry_user,
                        max_tokens=900,
                        temperature=0.2,
                        json_mode=True,
                    )
                    arr2 = self._safe_parse_json_array(raw2)
                    if arr2 and not has_non_korean_options(arr2):
                        arr = arr2
                    else:
                        arr = []
                except Exception:
                    arr = []
            if arr:
                finalized = self._finalize_llm_options(arr)
                if finalized:
                    return finalized + [_CUSTOM_OPTION]
        except Exception as e:
            self.logger.warning("g2_directions_with_topic_failed", error=str(e))
        return self._fallback_options(state.category)

    def _apply_choice(
        self,
        state: PipelineState,
        user_choice: Any,
        proposals: list[dict[str, Any]],
    ) -> PipelineState:
        """Apply G2 user selection to state.

        Frontend sends:
          Custom input  -> {adopted_rank: 0, custom_intent: "text"}
          Select 1 or 2 -> {adopted_rank: 1}  or  {adopted_rank: 2}
        Sub-1 주제 선정 결과(topic) 도 같이 들어옴.
        """
        uc = user_choice if isinstance(user_choice, dict) else {}
        updates: dict[str, Any] = {}

        # optional category / target override
        cat = uc.get("category")
        if isinstance(cat, str) and cat in CATEGORIES and cat != state.category:
            updates["category"] = cat

        # 1단계 진단이 예측할 수 있다고 확인한 열만 타깃으로 받는다(LLM 이 없는 열을 지어낼 수 있다)
        diagnosis = ((state.category_extras or {}).get("tabular") or {}).get("diagnosis") or {}
        plan = diagnosis.get("plan") or {}  # 1단계가 끝날 때 열 이름을 영어 소문자로 바꿨다 — 바뀐 이름으로 견준다
        allowed = {convert_to_new_name(plan, c) for c in diagnosis.get("target_options") or []} or set(
            (state.data_profile or {}).get("columns") or []
        )

        tgt = uc.get("target_column") or uc.get("target")
        if isinstance(tgt, str) and tgt in allowed:
            updates["target_column"] = tgt

        # 결과를 이미 알려 주는 것으로 보이는 열 — 사람이 화면에서 확인한 것만 학습에서 뺀다
        doubtful = plan.get("look_into") or {}
        if doubtful and isinstance(uc.get("leave_out"), list):
            extras = dict(state.category_extras or {})
            confirmed = {**plan, "leave_out": [c for c in doubtful if c in uc["leave_out"]]}
            extras["tabular"] = {**extras["tabular"], "diagnosis": {**diagnosis, "plan": confirmed}}
            updates["category_extras"] = extras

        # custom_intent 우선 확인 (adopted_rank=0 + custom_intent 조합)
        custom = uc.get("custom_intent")
        chosen = None
        if isinstance(custom, str) and custom.strip():
            updates["user_intent"] = custom.strip()
            decided = _topic_from_diagnosis(state)
            if decided:  # 보고서의 제목은 1단계에서 정한 주제다. 직접 적은 것은 분석 방향으로 덧붙인다
                from ada.core.intent_tags import append_intent_tag

                updates["user_intent"] = append_intent_tag(decided, "분석 방향", custom)
            self.logger.info("g2_custom_intent_applied", intent=custom.strip()[:120])
        else:
            # adopted_rank 로 선택한 LLM 제안 반영
            rank = uc.get("adopted_rank")
            chosen = next(
                (p for p in (proposals or []) if isinstance(p, dict) and p.get("id") == rank),
                None,
            )
            if chosen and isinstance(chosen.get("title"), str) and chosen["title"].strip():
                direction = chosen["title"].strip()
                base = (state.user_intent or "").strip()
                # 멱등 부착 (resume 누적 오염 수정)
                from ada.core.intent_tags import append_intent_tag

                updates["user_intent"] = append_intent_tag(base, "분석 방향", direction)

                # LLM 제안 target 반영
                if "target_column" not in updates:
                    new_tgt = chosen.get("target_column")
                    if isinstance(new_tgt, str) and new_tgt.strip() in allowed:
                        updates["target_column"] = new_tgt.strip()

                self.logger.info(
                    "g2_proposal_adopted",
                    rank=rank,
                    title=direction,
                    category=updates.get("category"),
                    target_column=updates.get("target_column"),
                )

        # Sub-1 주제 보존. user_intent prefix 로 반영해
        # 다음 노드(eda_agent 등)가 topic 도메인 인지하도록.
        topic = uc.get("topic") or (state.gate_responses or {}).get("G2", {}).get("topic")
        if isinstance(topic, str) and topic.strip():
            base = updates.get("user_intent") or state.user_intent or ""
            if topic.strip() not in (base or ""):
                from ada.core.intent_tags import append_intent_tag

                updates["user_intent"] = append_intent_tag(base, "주제", topic)
            self.logger.info("g2_topic_adopted", topic=topic.strip()[:80])

        self.logger.info(
            "g2_apply_done",
            old_category=state.category,
            new_category=updates.get("category", state.category),
            chosen_has_category=bool(chosen.get("category")) if chosen else False,
        )
        return state.with_update(**updates) if updates else state
