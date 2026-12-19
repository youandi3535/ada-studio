# AGENTS.md — ADA 개발 규칙

> 코드와 PR 이 따르는 규칙 목록. 여기 적힌 규칙은 모두 코드에 구현돼 있다.
> 이름·모양 규칙은 [docs/CONVENTIONS.md](docs/CONVENTIONS.md).
> 규칙을 추가하거나 바꾸면 `ada/db/seeds.py` 의 `RULE_SEED` 목록도 함께 맞춘다.

## 범위

- 분석 카테고리: `tabular_ml` (정형 머신러닝) 하나.
- 산출물: `OUT-01` PPT(.pptx) 하나 — `outputs/report_plan_ppt.py` → `outputs/pptx_rendering/pptx_designer.py`.
- 오케스트레이션: LangGraph 그래프 (`orchestrator/graph.py`) + Celery 워커 (`orchestrator/runner.py`).
- 하네스(파이프라인을 감싸는 시스템 전체): 자기학습 기억 (`ada/memory/`) + 실패 기록 (`ada/failures/`) + 주기 관리 (`orchestrator/guardian_tasks.py`).

## R-001 ~ R-007 핵심

- **R-001** 시크릿은 `.env` 로만 관리한다. 코드에 하드코딩하지 않는다.
- **R-003** 에이전트는 `agents/base.py` 의 `BaseAgent` 를 상속한다.
- **R-004** LLM 호출은 `BaseAgent._call_llm()` 하나로만 한다. SDK 를 직접 부르지 않는다.
- **R-005** `PipelineState` 를 직접 바꾸지 않는다. `state.with_update(...)` 만 쓴다.
- **R-007** `agents/personas.py` 의 페르소나를 바꾸면 `ada/db/seeds.py` 의 `_PERSONA_VERSION_BUMPS` 도 올린다.

## R-101 ~ R-103 데이터

- **R-101** DB 스키마 변경은 Alembic 마이그레이션(`migrations/versions/`)으로만 한다.
- **R-102** JSONB 컬럼 값은 Pydantic 모델 직렬화 결과여야 한다.
- **R-103** PII(이메일·주민번호·전화)를 로그에 남기지 않는다 — `ada/core/logger.py` 의 `_pii_redactor` 가 자동 마스킹.

## R-201 ~ R-203 모델

- **R-201** 모든 학습은 MLflow run 으로 기록한다 (`pipelines/base.py`).
- **R-202** Celery `worker_prefetch_multiplier=1` (Bulkhead).
- **R-203** `is_best=True` 모델은 job 당 1개만 존재한다.

## R-501 ~ R-505 자기학습 기억(KB)

- **R-501** RAG 검색 결과를 쓰면 인용을 남긴다. 인용이 없으면 KB 비사용으로 표시한다.
- **R-502** KB confidence 상한은 0.95 (KB 오염 방지).
- **R-503** KB 를 쓴 결과는 `record_outcome` 으로 success/fail 을 기록한다.
- **R-504** confidence < 0.2 이고 최근 5회 실패면 자동 retraction.
- **R-505** 60일 미사용 KB 는 confidence 를 0.9배로 감쇠한다. 재루프는 최대 2회.

## R-704 ~ R-709 보안·안정성

- **R-704** 모델 SHA256 무결성 — `models.model_sha256` 을 비우지 않는다.
- **R-707** JWT 는 RS256 권장 (HS256 은 로컬 개발용) — `ada/security/jwt.py`.
- **R-708** 간접 프롬프트 인젝션 가드 — 입력 가드를 통과한 내용만 LLM 에 넣는다.
- **R-709** 외부 호출(Anthropic·Langfuse 등)은 pybreaker 회로차단기로 감싼다 — `ada/core/circuit_breaker.py`.

## R-901 ~ R-902 백업

- **R-901** 백업 인벤토리는 `backup_catalog` 테이블에 등록한다.
- **R-902** 백업 파일은 SHA256 무결성 값을 함께 기록한다.

## R-1001 ~ R-1006 도구

- **R-1001** Langfuse — 키가 설정돼 있으면 모든 LLM 호출을 trace 한다 (`ada/core/langfuse_client.py`).
- **R-1002** LLM Guard — 사용자 입력은 PII·인젝션 검사를 통과한 뒤 그래프에 들어간다 (`agents/security_guard.py`).
- **R-1005** (미구현) Guardrails — JSON 응답 스키마 검증. 지금은 `BaseAgent._parse_json()` 이 파싱만 하고 스키마는 검사하지 않는다.
- **R-1006** FLAML warm-start 설정으로 HPO 를 시작한다 (`pipelines/tabular_ml/search_space.py`).
