# ADA Studio

정형 데이터(CSV 등)를 올리면 에이전트들이 분석·학습·평가를 진행하고, 결과를 **PPT 보고서**로 만들어 주는 머신러닝 분석 도구입니다.

- **분석**: 정형 머신러닝(`tabular_ml`) — 분류·회귀
- **산출물**: PPT(`OUT-01`, .pptx) 하나
- **뼈대**: LangGraph 파이프라인 + 이를 감싸는 하네스(자기학습 기억·실패 기록·가드레일·주기 관리)
- **실행**: localhost 에서 Docker 로 실행

## 팀

| 역할 | GitHub | 담당 |
|---|---|---|
| HJ | @youandi3535 | 전체 (시스템·인프라·하네스·PPT + 정형 ML) |
| NY | @oliviajain4-dev | 정형 ML (`agents/handlers/tabular/`, `pipelines/tabular_ml/`) |

영역은 [.github/CODEOWNERS](.github/CODEOWNERS) 로 지정합니다.

---

## 분석 흐름

LangGraph 그래프([orchestrator/graph.py](orchestrator/graph.py))가 에이전트를 순서대로 실행하고, G1~G6 게이트(굵게 표시)에서 멈춰 사용자 선택을 받습니다.

| 단계 | 하는 일 | 화면 단계 |
|---|---|---|
| 데이터 진단 | 정해진 세부 단계를 차례로 밟으며 파일·표·개인정보·열의 뜻·값·맞힐 값(타겟)을 파악. 확실한 것만 스스로 정하고, 애매하면 짐작을 보여 주며 사람에게 확인. 끝나면 AI 추천 3개나 직접 입력으로 분석 주제 선정 (`data_diagnosis`) | **G1** |
| 분석 방향 | 정한 주제에 맞는 분석 방향 제안 (`gate_direction`) | **G2** |
| 방법론 | EDA 후 방법론 제안 (`gate_methodology`) | **G3** |
| 전처리·모델 전략 | 전처리 계획·피처 생성, 모델 후보 제안 (`gate_model_strategy`) | **G4** |
| 학습·비교 | Optuna 튜닝 → 학습 → 지표 집계, 최고 모델 비교 (`gate_best_model`) | **G5** |
| 평가·해석 | 평가 판정, SHAP 설명, 인사이트 작성 | — |
| 보고서 | 보고서 설계 → PPT 생성 (`gate_outputs`) | **G6** |

- 모델: `Dummy`, `LogisticRegression`, `Ridge`, `RandomForest`, `XGBoost`, `LightGBM`, `CatBoost` ([pipelines/tabular_ml/pipeline.py](pipelines/tabular_ml/pipeline.py))
- 모든 학습은 MLflow 에 기록됩니다 (로컬은 `models_cache/mlruns` 파일 저장소).

## PPT 생성

[outputs/report_plan_ppt.py](outputs/report_plan_ppt.py) 가 진입점입니다.

1. `agents/report_architect.py` 가 분석 결과로 보고서 설계(report plan)를 만듭니다.
2. `outputs/architect/skeletons/ml_pitch.py` 가 슬라이드 뼈대를 채웁니다.
3. `outputs/pptx_rendering/pptx_designer.py` 가 python-pptx 로 슬라이드를 그립니다 (Pretendard 글꼴, Lucide 아이콘).

설계 단계가 실패하면 단순 버전(`outputs/fallback_ppt.py`)으로 대신 만들고 경고 로그를 남깁니다. `ADA_STRICT_PPT=1` 이면 대신 만들지 않고 오류를 냅니다.

## 하네스

| 구성 | 위치 | 하는 일 |
|---|---|---|
| 자기학습 기억(KB) | `ada/memory/`, `agents/self_learning.py` | 끝난 분석에서 교훈을 뽑아 KB 에 저장하고, 다음 분석에서 검색해 인용 |
| 실패 기록 | `ada/failures/`, `orchestrator/runner.py` | 실패한 작업을 failed 로 표시한 뒤 오류를 가려(redact) `failure_logs` 에 남기고, 화면에 오류 기록 ID 를 보여 줌 |
| 가드레일 | `ada/security/`, `agents/security_guard.py` | PII 마스킹, 입력 인젝션 검사, JSON 스키마 검증 |
| 주기 관리(guardian) | `orchestrator/guardian_tasks.py`, `worker-guardian` | KB 감쇠·정리, 정체 작업 감시 (보안 기능 아님) |

KB 감쇠·정리, 정체 작업 감시, 로컬 백업 같은 주기 작업은 `worker-guardian` 안의 Celery beat 가 예약합니다.

---

## 로컬 실행

필요한 것: Docker (Docker Desktop 또는 colima + docker compose 플러그인), 메모리 8GB 이상 권장.

### 1. 환경 변수

```bash
cp .env.example .env
```

`.env` 에서 `CHANGE_ME` 값을 아무 문자열로 바꿉니다.

1단계 데이터 진단은 열의 뜻 등을 AI 에게 꼭 물으므로 AI 연결이 하나는 있어야 합니다. `ANTHROPIC_API_KEY` 를 넣거나, 호스트에 Ollama 가 있으면 `USE_OLLAMA_FOR_ANALYSIS=true` 로 둡니다. 둘 다 없으면 1단계가 AI 에게 처음 묻는 자리에서 멈추고 까닭을 보여 줍니다. 연결한 뒤 그 자리부터 이어 갈 수 있습니다.

### 2. 로그인 설정 (구글 OAuth)

화면 로그인은 구글 계정으로 합니다. 처음 한 번 설정합니다.

1. Google Cloud Console → API 및 서비스 → 사용자 인증 정보 → OAuth 클라이언트 ID 만들기 (웹 애플리케이션)
2. 승인된 리디렉션 URI 에 `http://localhost:8000/auth/google/callback` 추가
3. 발급된 값을 `.env` 의 `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET` 에 넣기

API 만 쓸 때는 `POST /auth/register` 로 계정을 만들 수 있습니다 (`.env` 의 `ADA_ALLOW_SELF_REGISTRATION=true`).

### 3. 기동

```bash
cd docker
docker compose --env-file ../.env -f docker-compose.yml -f docker-compose.local.yml \
  --profile core up -d --build
```

첫 빌드는 오래 걸립니다. 기동되면:

| 주소 | 내용 |
|---|---|
| http://localhost:8501 | 분석 화면 |
| http://localhost:8000/docs | API 문서 |

DB 마이그레이션은 api 가 시작할 때 자동으로 실행됩니다 (`alembic upgrade head`).

처음 한 번, 자기학습 기억(KB) 검색에 쓰는 임베딩 모델(약 1.1GB)을 받아 둡니다. 컨테이너는 오프라인(`HF_HUB_OFFLINE=1`)으로 돌아서 스스로 받지 않습니다.

```bash
scripts/fetch_models.sh   # 저장소 루트에서, 인터넷 필요
```

받지 않으면 분석은 그대로 되지만, 기억 색인·검색은 건너뜁니다(로그 `rag_embedder_unavailable`).

### 4. 컨테이너

| 컨테이너 | 하는 일 |
|---|---|
| `ada-postgres` | DB (pgvector) |
| `ada-redis` | Celery 큐 |
| `ada-api` | FastAPI |
| `ada-frontend` | Streamlit 화면 |
| `ada-worker-pipeline` | 분석 파이프라인 실행, 로컬 백업 |
| `ada-worker-guardian` | 주기 관리 작업자(보안 아님) — KB 감쇠·정리, 정체 작업 감시, 주기 작업 예약(beat) |

업로드 파일·차트·모델·PPT 는 Docker 볼륨 `ada_files` 안의 로컬 폴더(`/app/storage`)에 저장됩니다 (`tools/file_store.py`).

### 로컬 백업

- 하루 1회 자동으로 저장소의 `backups/` 폴더에 쌓입니다 (git·이미지에는 넣지 않음).
  - `ada-db-<시각>.dump` — DB 전체 (`pg_dump -Fc`)
  - `ada-files-<시각>.tar.gz` — 파일 저장소 전체
- 1시간마다 확인해 마지막 성공 백업이 20시간 넘었으면 실행합니다. 종류별 최근 7개만 남깁니다.
- 기록은 DB `backup_catalog` 에 SHA256 과 함께 남고, 운영 콘솔의 "로컬 백업" 카드에서 봅니다. 실패하면 카드가 빨갛게 바뀝니다.
- 백업은 분석 워커에서 돌기 때문에, 백업 중에는 새 분석 시작이 몇 초 늦어질 수 있습니다.
- 백업이 같은 디스크에 있으므로 노트북 고장에는 대비하지 못합니다. 중요한 시점에는 `backups/` 를 외장 디스크 등에 복사해 두세요.
- 리눅스에서는 `backups/` 폴더 소유자를 컨테이너 사용자(uid 1001)로 맞춰야 합니다: `mkdir -p backups && sudo chown 1001 backups`

복원 (지금 DB·파일을 덮어씀):

```bash
scripts/restore_backup.sh backups/ada-db-<시각>.dump backups/ada-files-<시각>.tar.gz
```

### 5. 코드 수정 반영

- `frontend/` 는 컨테이너에 마운트돼 있어 브라우저 새로고침이면 반영됩니다.
- `ada/`·`api/`(api 만)·`agents/`·`orchestrator/`·`pipelines/`·`tools/`·`outputs/`·`assets/` 도 마운트돼 있어 컨테이너를 재시작하면 반영됩니다:
  ```bash
  docker restart ada-api ada-worker-pipeline ada-worker-guardian
  ```
- `requirements/`·`docker/Dockerfile.*`·`migrations/` 를 바꿨으면 다시 빌드합니다:
  ```bash
  docker compose --env-file ../.env -f docker-compose.yml -f docker-compose.local.yml \
    --profile core up -d --build api worker-pipeline worker-guardian
  ```

### 6. 종료

```bash
docker compose --env-file ../.env -f docker-compose.yml -f docker-compose.local.yml --profile core down
```

데이터까지 지우려면 끝에 `-v` 를 붙입니다 (DB·파일 저장소 볼륨이 지워짐, `backups/` 폴더는 남음).

---

## 개발

처음 한 번, 컴퓨터마다 Python 3.10 가상환경에서 시험 도구와 커밋 검사를 설치합니다 (HJ·NY 모두).

```bash
python -m pip install -r requirements/test.txt   # 시험이 쓰는 도구 모두. 빠진 것이 있으면 그 시험이 실패한다
python -m pip install pre-commit==3.7.1
python -m pre_commit install
```

커밋할 때마다 ruff 와 코드 기준을 검사하고(10초쯤), `git pull` 로 병합된 뒤에는 `requirements/test.txt` 를 자동으로 설치합니다.

```bash
git checkout -b feat/{역할}-{주제}
# 작업
ruff check <바꾼 경로>
pytest tests/ -q
git push origin feat/{역할}-{주제}   # → PR → 머지 (CI 는 기다리지 않음)
```

- 규칙: [AGENTS.md](AGENTS.md), 코드 작성 기준: [docs/CONVENTIONS.md](docs/CONVENTIONS.md) — HJ·NY 모두 같습니다
- Claude 작업 규칙: [CLAUDE.md](CLAUDE.md)
- CI: [.github/workflows/ci.yml](.github/workflows/ci.yml) (PR 마다 ruff, pytest — 실패하면 다음 작업에서 먼저 고침. 지금은 GitHub 에서 꺼 두었고, 7단계를 모두 다시 만든 뒤 켭니다)

## 폴더 구조

```
ada/            핵심 모듈 — 설정·상태·DB·보안·자기학습 기억(memory)·실패 기록
agents/         에이전트 (BaseAgent 상속), data_diagnosis/ 1단계 에이전트와 전용 부품, gates/ 게이트, handlers/tabular/ 정형 ML 핸들러
orchestrator/   LangGraph 그래프 + Celery 워커
pipelines/      학습 파이프라인 (tabular_ml), diagnosis/ 1단계 진단의 계산과 판정 기준
outputs/        PPT 생성 (report_plan_ppt → architect → pptx_rendering)
api/            FastAPI 라우트
frontend/       Streamlit 화면
tools/          여럿이 함께 쓰는 도구, 표 읽기, 파일 저장소, 글꼴·아이콘
assets/         글꼴(Pretendard), 아이콘(Lucide)
migrations/     Alembic 마이그레이션
docker/         Dockerfile, docker-compose
scripts/        백업 복원·임베딩 모델 받기 스크립트
requirements/   의존성 목록
tests/          테스트
```

## 라이선스 표기

- Pretendard 글꼴 — SIL Open Font License 1.1 ([assets/fonts/OFL.txt](assets/fonts/OFL.txt))
- Lucide 아이콘 — ISC ([assets/icons/lucide/LICENSE](assets/icons/lucide/LICENSE))
