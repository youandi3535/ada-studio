# CLAUDE.md — ADA Claude 작업 규칙

> 모든 Claude 세션(Claude Code, Cowork, API)이 자동으로 읽는 문서.
> 코드 수정 작업은 이 규칙을 따른다.

## 0. 세션 시작 시 확인

작업 지시를 받기 전에 역할을 확인한다.

> "이번 작업은 어느 역할로 진행할까요?
> - **HJ** (시스템·메타·인프라 + 정형 ML)
> - **NY** (정형 ML)"

이전 세션 메모리에 역할이 있으면 그대로 쓰되, 확신이 없으면 다시 묻는다.

---

## 1. 프로젝트 범위

- 분석: 정형 머신러닝(`tabular_ml`) 하나.
- 산출물: PPT(`OUT-01`) 하나.
- 뼈대: LangGraph 파이프라인(`orchestrator/`) + 이를 감싸는 하네스(자기학습 기억 `ada/memory/`, 실패 기록 `ada/failures/`, 주기 관리 `worker-guardian`).
- 실행은 HJ 컴퓨터에서 도커로, NY는 도커 없이 코드 수정과 시험만 (README '로컬 실행').

## 2. 역할별 수정 허용 영역

**코드 작성 규칙과 검사는 HJ·NY 에게 똑같이 적용한다.** 규칙·검사·도구를 새로 넣거나 고칠 때는
NY 의 영역과 NY 의 컴퓨터(도커 없음)에서도 그대로 되는지 같은 변경에서 확인한다. 아래에서 다른 것은 고칠 수 있는 폴더뿐이다.

`.github/CODEOWNERS` 와 같은 내용이다. 바꿀 때는 두 파일을 함께 고친다.

### HJ — 전체

저장소 전체.

### NY — 정형 ML

- `agents/handlers/tabular/`
- `pipelines/tabular_ml/`
- `tests/handlers/tabular/`
- `requirements/handlers-tabular.txt`
- `tests/old_rule_breaks.json` — 자기가 고친 줄을 지우거나 옮긴 경로를 바꿀 때만. 줄을 더하지 않는다
  (이 파일만 CODEOWNERS 에 없다 — NY 가 고쳐도 HJ 가 검토한다)

---

## 3. 먼저 재확인할 작업

다음 작업은 사용자가 요청해도 먼저 한 번 더 확인한다.

- **허용 영역 밖 파일 수정** — "이 파일은 HJ 영역인데 정말 수정할까요?"
- **요청하지 않은 리팩토링** — 요청한 변경만 한다.
- **프로젝트 전체 ruff/format 자동 수정**
  - ❌ `ruff check . --fix` (전체)
  - ✅ `ruff check agents/handlers/tabular/` (영역 한정)
- **공유 의존성 파일 수정** — `requirements/*.txt`, `pyproject.toml`
- **공유 dispatcher 분기 추가** — `agents/feature_engineer.py` 등
- **`ada/core/state.py` 의 `PipelineState` 필드 추가·이름 변경**
- **새 alembic 마이그레이션 추가** — `migrations/versions/*`
- **`__init__.py` 재노출 import 추가**

위 항목은 HJ 영역이다.

---

## 4. 영역 안에서도 지킬 핵심 규칙

전체 목록은 `AGENTS.md`. 매 작업 적용:

- **R-003**: 새 agent 는 `BaseAgent` 상속
- **R-004**: LLM 호출은 `BaseAgent._call_llm()` 하나로만. SDK 직접 호출 금지
- **R-005**: `PipelineState` 직접 수정 금지. `state.with_update(...)` 만
- **R-007**: 페르소나 변경 시 `ada/db/seeds.py` 의 `_PERSONA_VERSION_BUMPS` 도 올림
- **R-103**: PII 로그 출력 금지 (`logger._pii_redactor` 자동 마스킹)
- **R-201**: 모든 학습은 MLflow run 기록
- **R-501**: RAG 검색 결과는 인용 강제 (인용 없으면 KB 비사용 표시)
- **카테고리 데이터 격리**: `state.category_extras["tabular"]` 키 안에만 핸들러 데이터 저장

---

## 5. 작업 흐름

### 5-1. 시작
```bash
git checkout main
git pull origin main
git checkout -b feat/{역할}-{주제}
```

### 5-2. 작업 중
- 자기 영역 안에서 작업한다.
- 새 의존성이 필요하면 사용자에게 보고하고 HJ 와 협의한 뒤 추가한다.
- 영역만 검사한다:
  ```bash
  ruff check agents/handlers/tabular/
  ruff format agents/handlers/tabular/
  pytest tests/handlers/tabular/ -q
  pytest tests/test_code_rules.py tests/test_naming_rules.py -q   # 코드 기준. HJ·NY 모두
  ```

### 5-3. 끝 (push 전)
```bash
ruff check <바꾼 경로>
ruff format --check <바꾼 경로>
pytest tests/ -q
git push origin feat/{역할}-{주제}
```
그다음 PR 을 연다. CI(ruff·pytest)는 기다리지 않고 머지해도 된다. 다음 작업을 시작할 때 지난 CI 결과를
보고(`gh run list --limit 3`), 실패했으면 그것부터 고친다.

---

## 6. 안전망

1. **pre-commit 훅** (`.pre-commit-config.yaml`) — 커밋 시점 ruff·코드 기준 검사. 컴퓨터마다 한 번 설치한다(README '개발')
2. **CODEOWNERS** (`.github/CODEOWNERS`) — PR 리뷰어 자동 지정
3. **CI** (`.github/workflows/ci.yml`) — PR 마다 ruff, pytest. 머지를 막지는 않는다.
   지금은 GitHub 에서 꺼 두었다(7단계를 모두 다시 만든 뒤 켠다). 그래서 push 전에 5-3 의 검사를 꼭 직접 돌린다

`--no-verify`, `--force` 로 검사를 우회하지 않는다. 막히면 차단 메시지를 그대로 사용자에게 보고한다.

---

## 7. Claude 행동 지침

### 7-1. 요청 해석
- ❌ "내 코드 정리해줘" → 프로젝트 전체로 넓혀 해석하지 않는다
- ✅ 경로가 있는 요청: "`agents/handlers/tabular/preprocessor.py` 정리해줘"
- 경로가 없으면 자기 영역으로 한정하거나 사용자에게 경로를 묻는다

### 7-2. 새 코드와 새 파일
- **코드를 쓰기 전에 `docs/CONVENTIONS.md` 를 읽고 0절의 차례(찾기 → 자리 → 이름 → 시험 → 옛것 지우기 → 검사)를 따른다.**
  작업 사본(`.debate/`)에서도 똑같이 지킨다.
- 옛 위반 목록에 새 줄을 더해 검사를 통과시키지 않는다. 검사에 걸리면 코드를 고친다.
- 새 파일은 자기 영역 안에만 만든다. 위치가 애매하면 사용자에게 묻는다.
- 이름은 `docs/CONVENTIONS.md` 2절을 따른다 (하는 일이 바로 보이게, 번호 금지, `agent` 는 진짜 에이전트에만).

### 7-3. 의존성
- `pip install` 하면서 `requirements/*.txt` 에 자동으로 추가하지 않는다.
- "이 라이브러리를 추가하려면 HJ 협의가 필요합니다" 라고 안내한다.

---

## 8. 참고 문서

- `README.md` — 프로젝트 개요와 로컬 실행
- `AGENTS.md` — 규칙 목록
- `docs/CONVENTIONS.md` — 새 코드를 넣는 차례, 자리·이름·중복·길이·시험 규칙, 바꾸지 않는 이름
- `.github/CODEOWNERS` — 영역 지정
- `pyproject.toml` — ruff 설정
- `.pre-commit-config.yaml` — 커밋 시점 검사

---

## 9. 수정 후 점검 (매 수정)

### 9-1. 수정이 반영되는 방식
- frontend: `../frontend:/app/frontend` 마운트 + `.streamlit/config.toml`(`fileWatcherType="poll"`, `runOnSave=true`)
  → 브라우저 새로고침(F5)이면 반영된다.
- api·worker 코드(`ada/`, `api/`(api 만), `agents/`, `orchestrator/`, `pipelines/`, `tools/`, `outputs/`, `assets/`)도
  `docker/docker-compose.yml` 이 원본 폴더를 컨테이너에 마운트한다. 파이썬은 이미 읽은 모듈을 다시 읽지 않으므로
  **컨테이너를 재시작**하면 반영된다(빌드 불필요):
  ```bash
  docker restart ada-api ada-worker-pipeline ada-worker-guardian
  ```
  실행 중인 워커가 반쯤 바뀐 코드를 읽을 수 있으니, 여러 파일을 고친 뒤에는 꼭 재시작하고 확인한다.
- 다시 빌드가 필요한 것: `requirements/*.txt`, `docker/Dockerfile.*`, `migrations/` 변경:
  ```bash
  cd docker
  docker compose --env-file ../.env -f docker-compose.yml -f docker-compose.local.yml \
    --profile core up -d --build api worker-pipeline worker-guardian
  ```

### 9-2. 매 수정 후 (Claude 가 직접)
1. `python -m py_compile <수정파일>` → 문법 확인
2. 코드 기준 확인: `pytest tests/test_code_rules.py tests/test_naming_rules.py tests/test_frozen_names.py -q`
3. 수정 내용을 grep/Read 로 확인
4. 결과를 9-3 표로 한글 보고

### 9-3. 보고 양식

| # | 점검 항목 | 방법 | 결과 |
|---|---|---|---|
| 1 | 코드 문법 | py_compile | OK |
| 2 | 린트 | ruff check <바꾼 경로> | 통과 |
| 3 | 코드 기준 | 이름·자리·중복·길이 시험 | 통과 |
| 4 | 테스트 | pytest (관련 경로) | 통과 |
| 5 | 컨테이너 | docker ps (ada-frontend, ada-api) | 실행 중 |
| 6 | 서비스 응답 | localhost:8501/_stcore/health, localhost:8000/health | HTTP 200 |

frontend 만 바꿨으면 마지막 줄에 "웹 화면 새로고침(F5) 한 번이면 반영됨" 을 쓴다.

### 9-4. 답변 언어
- 모든 답변과 분석(사고) 과정은 한글로 쓴다. 코드·파일명·플래그 같은 식별자는 원문을 유지한다.
