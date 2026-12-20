# 코드 규칙 — 이름 · 모양 · 검사

[Google Python Style Guide](https://google.github.io/styleguide/pyguide.html) 를 따른다.
일부러 다르게 하는 것은 3절에 이유와 함께 적는다. 동작 규칙(R-001 등)은 [AGENTS.md](../AGENTS.md)에 있다.

## 1. 이름

**기준: 이름만 보고 "이게 무엇을 하는지" 말할 수 있어야 한다.**

| 대상 | 모양 | 좋은 예 | 쓰지 않는 예 |
|---|---|---|---|
| 파일·폴더 | `snake_case`, 하는 일 | `circuit_breaker.py`, `table_reader.py` | `utils.py`, `helpers.py`, `common/`, `ppt_v2.py` |
| 클래스 | `CapWords`, 무엇인지 | `ReportPlanPresentationGenerator` | `PresentationGeneratorV2` |
| 함수 | `snake_case`, 동사로 시작 | `prefetch_eda_insights_task` | `g2_eda_prefetch_task` |
| 변수 | `snake_case`, 담긴 것 | `next_agent_after_gate` | `_PS`, `_OL`, `I` |
| 모듈 상수 | `UPPER_SNAKE` (함수 안 변수는 소문자) | `GATE_NODES` | 함수 안의 `_TIER_DESC` |

1. **번호로 이름 짓지 않는다.** 게이트 번호(`g2_`), 만든 날·단계(`day3`, `phase12`), 판 번호(`_v2`) 대신 하는 일을 쓴다.
2. **파일 이름의 `agent` 는 진짜 에이전트에만 쓴다.** 그 파일에 `BaseAgent` 계열 클래스가 있어야 한다.
   도구·계산·목록 모음에는 쓰지 않는다 (`diagnosis_tools.py`, `pipeline_node_registry.py`).
   `agents/` 바로 아래에는 에이전트와 그 공통 틀만 둔다. 계산은 `pipelines/` 에 둔다 (1단계부터 차례로 옮기는 중).
   - 스스로 도구를 골라 조사하고(`ToolUsingAgent` 상속) 자기만 쓰는 도구가 있는 에이전트는 폴더 하나로 둔다
     (`agents/data_diagnosis/`). 지시문·전용 도구·화면 표시도 그 폴더에 둔다. 그 밖의 에이전트는 파일 하나로 둔다.
   - 도구는 한 에이전트만 쓰면 그 에이전트 폴더에, 둘 이상이 쓰면 `tools/` 에 둔다. 다른 에이전트 폴더의 도구를
     가져다 쓰지 않는다. 함께 쓰게 되면 `tools/` 로 옮긴다.
3. **앞 밑줄(`_name`)은 그 파일 안에서만 쓴다는 뜻이다.** 다른 파일이 import 하면 밑줄을 뗀다.
4. 머신러닝 관례인 입력 행렬 `X`, `X_tr`, `X_val` 은 대문자를 그대로 쓴다.
5. 시험 파일은 `test_<시험하는 것>.py` 로 짓는다.

## 2. 바꾸지 않는 이름

아래 이름은 문자열로 이어져 있어, 한쪽만 바꾸면 **오류 없이 조용히 고장** 난다.
바꿔야 하면 쓰는 곳을 모두 고치고 `tests/test_frozen_names.py` 도 함께 고친다.

| 이름 | 쓰는 곳 |
|---|---|
| 그래프 노드 이름 (`gate_direction` 등 22개) | 화면 진행 표시, 재개, 실행 기록 |
| 에이전트 클래스 이름 | `agents/personas.py`, `ada/db/seeds.py`, `agent_runs` 테이블 |
| Celery 작업 이름 (`ada.pipeline.run` 등)·큐 이름 | api 와 워커 사이 |
| Redis 키 (`ada:full_state:*`, `ada:gate_data:*` 등) | api·워커·화면, 실행 중인 작업 |
| `PipelineState` 필드, `g4_status` 같은 중간 결과 키 | 저장된 상태, 화면 |
| 핸들러 기능 이름 (`profile`, `score`, `apply` 등) | `agents/handlers/_base.py` 자동 등록 |
| 문자열로 적은 모듈 경로 | `agents/insight.py`, `agents/hyperparameter_tuner.py` |
| 정형 ML 영역(NY)이 import 하는 공용 이름 | `agents/handlers/tabular/`, `pipelines/tabular_ml/` |

### 게이트 번호 ↔ 노드 ↔ 클래스

Redis 키·로그에는 게이트 번호가 남아 있다. 읽을 때 이 표를 본다.

| 번호 | 노드 | 클래스 | 사용자가 정하는 것 |
|---|---|---|---|
| G1 | `data_diagnosis` | `DataDiagnosisAgent` | 자료 해석, 예측할 열, 분석 주제 |
| G2 | `gate_direction` | `AnalysisProposerAgent` | 분석 방향 |
| G3 | `gate_methodology` | `MethodologyProposerAgent` | 방법론 |
| G4 | `gate_model_strategy` | `ModelStrategyProposerAgent` | 모델 전략 |
| G5 | `gate_best_model` | `ModelComparisonReporterAgent` | 최종 모델 |
| G6 | `gate_outputs` | `OutputTypeSelectorAgent` | 산출물 |

## 3. Google 규칙과 다르게 하는 것

| 항목 | Google | 우리 | 이유 |
|---|---|---|---|
| 줄 길이 | 80자 | 120자 | 한글은 한 글자가 두 칸이다 |
| docstring | 공개 함수에 필수 | 있으면 형식을 지킨다 | 억지로 채운 설명은 읽는 데 방해가 된다 |
| 함수 안 import | 쓰지 않음 | 순환 import·무거운 라이브러리일 때만 | api 컨테이너에는 pandas 등이 없다 |
| 전역 변수 변경 | 피함 | 싱글턴만, 줄에 이유를 적는다 | 클라이언트·모델을 프로세스당 하나만 만든다 |

## 4. 검사

```bash
ruff check <바꾼 경로>             # 규칙 (이름 N, 설명문 D, import, 버그 유형)
ruff format --check <바꾼 경로>    # 모양. 고치려면 --check 를 뺀다
pytest tests/ -q                   # 시험 (이름 규칙: test_naming_rules, test_frozen_names)
```

- 설정은 `pyproject.toml`(ruff)과 `pytest.ini`(pytest)에 있다.
- 규칙은 정형 ML 영역을 포함한 저장소 전체에 똑같이 적용한다.
- `tests/test_naming_rules.py` 에는 예외 목록이 없다. 걸리면 이름을 고친다.
- 이름·모양만 바꾼 커밋은 `.git-blame-ignore-revs` 에 적는다. 로컬에서 쓰려면 한 번 설정한다:
  `git config blame.ignoreRevsFile .git-blame-ignore-revs`
