"""진단 결과의 모양. state 에 JSON 으로 저장됐다 돌아오므로 모두 보통 dict 이고, 여기서는 이름과 자료형만 정한다.

예전에 저장한 진단에는 나중에 더한 열쇠가 없다. 읽을 때는 ``.get`` 을 쓴다.
"""

from __future__ import annotations

from typing import Any, TypedDict


class Plan(TypedDict, total=False):
    """사람이 확정한 해석. ``apply_confirmed_plan`` 이 진단·AI 도구·학습에 똑같이 적용한다."""

    sheet: str | None  # 고른 표
    meanings: dict[str, str]  # 이름만으로 뜻을 알 수 없던 열 → 사람이 적은 뜻
    source_column: str | None  # 여러 표를 이어 붙였을 때 어느 표에서 왔는지 적은 열
    drop_totals: bool
    drop_hidden_totals: bool
    drop_test_rows: bool  # 시험 삼아 넣은 행('테스트' · TEST-01)을 뺀다 — 사람이 그렇다고 했을 때만
    drop_shifted_rows: bool  # 칸이 옆으로 밀린 행을 뺀다 — 사람이 그렇다고 했을 때만
    drop_reversals: list[str]  # 이 열이 음수인 행(취소·반품 전표)을 뺀다 — 사람이 그렇다고 했을 때만
    reversals: dict[str, Any]  # 음수로 적은 행을 물은 열과 답 {"columns", "answer"} — 같은 음수를 열마다 또 묻지 않는다
    fill_down: list[str]  # 위 칸의 값으로 채울 열
    point_thousands: dict[
        str, str
    ]  # 1.234 의 점을 천 단위 표시로 읽을 열 → all(모든 값에 점) | some(점 없는 값도 있다)
    comma_decimals: list[str]  # 5,12 를 5.12 로 읽을 열
    as_number: list[str]  # 글자가 몇 건 섞였지만 숫자로 읽을 열
    missing_codes: dict[str, list[Any]]  # 열 → 빈 값으로 볼 값들. 날짜는 '1900-01-01' 처럼 적는다
    unit_scale: dict[str, dict[str, Any]]  # 열 → {"side": above|below, "at"} 쪽 값에 times 를 곱하고 plus 를 더한다
    unit_by: list[dict[str, Any]]  # 통화 열에 따라 단위가 다른 금액 열 [{"by", "columns", "values"}]
    target_unknown: dict[str, Any]  # 정답 열의 모르는 값 {"column", "codes", "range"}. 원래 빈칸과 구별해 둔다
    valid_range: dict[str, list[float | None]]  # 열 → [가장 작은 값, 가장 큰 값]. 벗어나면 빈 값, None 은 끝이 없음
    odd_dates: dict[str, Any]  # 빈 값으로 둘 날짜 {"future": [열], "reversed": [[먼저인 열, 나중인 열]]}
    date_order: dict[str, str]  # 열 → mdy | dmy | unix_s | unix_ms | excel
    today: str  # 처음 진단한 날. 앞날인지 볼 때 쓴다 — 다시 진단해도 결과가 같게 한다
    id_columns: list[str]
    dedupe: bool  # 복사된 행을 하나만 남긴다
    copy_ignore: list[str]  # 같은 행인지 볼 때 세지 않는 열(번호, 이어 붙인 시트 이름)
    exclude: list[str]
    rename: dict[str, str]  # 원래 열 이름 → 영어 소문자·밑줄 이름. 1단계가 끝날 때 정하고 apply_plan 이 맨 끝에 바꾼다
    value_calls: list[dict[str, Any]]  # 전처리가 값·행을 바꾸게 될 판정과 누가 정했는지 — 1단계는 기록만 한다
    target: str | None
    target_rule: dict[str, Any] | None  # target_meaning 이 만든다
    group_column: str | None  # 여러 행에 걸쳐 되풀이되는 대상
    group_purpose: str | None  # new(처음 보는 대상) | same(이미 아는 대상)
    intent: dict[str, str]  # 사람이 팝업에서 고른 의도 {"when", "horizon", "success"} — 고르지 않은 것은 없다
    former_targets: list[str]  # 맞힐 열이었다가 바뀐 열들 — 새 맞힐 열과 함께 정해지는 결과인지 꼭 묻는다
    time_column: str | None
    censoring: dict[str, Any]  # 결과가 덜 정해진 최근 행 {"state", "why", "date_column", "after", "rows", "answer", …}
    split_column: str | None  # 학습/평가 나눔을 적은 열 — 입력에서 빼고, 3단계 이후 나눔에 참고한다
    drop_classes: list[str]  # 예전 진단에만 있다


class ColumnFact(TypedDict, total=False):
    """열 하나의 사실."""

    name: str
    kind: str  # number | category | text | date | empty
    role: str  # input | id | date | constant | unusable
    n_unique: int
    n_missing: int  # 빈칸의 수. 비율은 반올림되어 아주 적은 빈칸이 0 으로 보인다
    missing: float
    issues: list[dict[str, str]]
    stats: dict[str, float]
    top: list[list[Any]]
    date_problem: str  # ambiguous | mixed | zones
    pii: str
    read: dict[str, Any]


class Finding(TypedDict):
    """찾은 것 하나. level: info | caution | strong | hold | reject."""

    step: int
    step_id: str  # 고정 단계 번호 (diagnosis_steps.STEPS)
    code: str
    level: str
    text: str
    fix: str
    columns: list[str]


class Question(TypedDict):
    """정해야 할 것 하나. AI 가 먼저 정하고, AI 도 못 정한 것만 사람에게 묻는다."""

    id: str
    step_id: str
    title: str
    why: str
    kind: str  # single | multi | text | target
    blocking: bool
    default: Any
    options: list[dict[str, str]]
    answer: Any
    assumed: str
    by_target: bool
    group: str
    column: str
    reason: str
    phase: int
    safe: Any  # 확실히 정하지 못할 때 안전하게 진행하는 답. 없으면 None
    by: str | None  # 누가 답했나: person | ai
    bulk: bool  # 한 열씩 보지 않고 '모두 맞습니다'로 한 번에 넘긴 답
    alone: bool  # '모두 맞습니다'에 넣지 않고 따로 확인받을 질문(맞힐 값·나중 값 의심·개인정보 의심)
    suspects: int  # 여러 개 고르는 질문에서 앞에 둔 의심 열의 수 — 화면이 접지 않는다
    ai_why: str


class Diagnosis(TypedDict, total=False):
    """진단 한 번의 결과. 뒤쪽 열쇠는 1단계 에이전트가 더한다."""

    verdict: dict[str, Any]  # level(pass | caution | hold | reject), label, reasons
    stopped_by_answer: bool
    stops: list[str]  # 고른 답 때문에 분석할 수 없게 된 까닭
    beyond: bool  # 자료는 파악했지만, 지금 기능으로는 예측할 수 없다
    waiting_table: bool
    table: dict[str, Any]
    columns: list[ColumnFact]
    target: dict[str, Any] | None  # target_checks.check_target 의 결과
    target_options: list[str]
    inputs: list[str]
    findings: list[Finding]
    questions: list[Question]
    pii: dict[str, str]
    answers: dict[str, Any]  # 사람의 답만
    assumptions: list[str]
    facts: dict[str, Any]  # 기본 사실 (basic_facts.collect_facts)
    plan: Plan
    step_log: list[dict[str, Any]]  # 고정 단계마다 한 줄 (diagnosis_steps.build_step_log)
    held_steps: list[str]  # 고른 답 때문에 멈춘 단계
    agent_done: bool  # AI 진단을 마쳤나 — 아니면 AI 가 판정하는 단계는 '판정 못 함'
    ledger: dict[str, Any]  # 점검 장부 (check_ledger.ledger)

    agent: dict[str, Any] | None
    sheet: str | None
    gate: str
    round: int
    before_ai: bool
    decided: dict[str, dict[str, Any]]  # AI 가 정한 답과 근거
    looked_for: str | None  # AI 가 조사할 때의 예측할 열
    by_target: list[str]
    notes: dict[str, Any]  # 분석하는 동안 사람이 적어 준 글과 그 번호(version)
    understood: dict[str, Any]  # AI 가 알아낸 자료와 열의 뜻 {about, columns}
    description: dict[str, Any]  # 자료 설명서 (data_description.describe_data)
    scenes: list[dict[str, Any]]  # 화면에 보인 장면 (live_scenes)
    topics: list[dict[str, Any]]  # 추천 주제
    topics_for: dict[str, Any]  # 추천할 때의 예측할 열(target)과 사람 글의 번호(notes)
    waiting_topic: bool
    topic: dict[str, Any]  # 확정된 분석 주제
    topic_problem: str  # 적어 준 주제가 이 자료와 맞지 않는 이유
    passed: str
