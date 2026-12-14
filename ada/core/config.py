"""ada.core.config — Settings (pydantic-settings).

.env 파일에서 자동 로딩. 코드 하드코딩 금지 (R-001).
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ----- LLM -----
    anthropic_api_key: str = Field(default="", validation_alias="ANTHROPIC_API_KEY")
    langsmith_api_key: str = Field(default="", validation_alias="LANGSMITH_API_KEY")
    langsmith_project: str = Field(default="ada-pipeline", validation_alias="LANGSMITH_PROJECT")

    # ----- Database -----
    database_url: str = Field(
        default="postgresql://autoai:changeme@postgres:5432/autoai",
        validation_alias="DATABASE_URL",
    )

    # ----- Redis -----
    redis_url: str = Field(default="redis://redis:6379/0", validation_alias="REDIS_URL")

    # ----- 파일 저장소 -----
    #   경로는 ADA_STORE_DIR 환경 변수로만 받는다(tools/file_store.py). 설정이 없으면 저장소를 쓰지 않는
    #   컨테이너로 보고 예외를 낸다 — 기본값을 두지 않는 것이 의도.

    # ----- MLflow -----
    mlflow_tracking_uri: str = Field(
        default="file:///app/models_cache/mlruns", validation_alias="MLFLOW_TRACKING_URI"
    )

    # ----- Security -----
    secret_key: str = Field(default="dev-secret", validation_alias="SECRET_KEY")
    jwt_secret: str = Field(default="dev-jwt", validation_alias="JWT_SECRET")
    jwt_algo: str = Field(default="HS256", validation_alias="JWT_ALGO")
    # 토큰 유효시간 24시간(1440분). 시크릿이 아닌 설정값이므로 여기(코드)가 단일 소스다.
    #   ※ .env.sops 에는 JWT_EXPIRE_MIN 을 두지 않는다(두면 env 가 이 기본값을 덮어써 divergence 발생).
    jwt_expire_min: int = Field(default=1440, validation_alias="JWT_EXPIRE_MIN")

    # ----- Google OAuth (v1 소셜 로그인) -----
    # 값은 .env 에서 주입 (코드 하드코딩 금지 R-001). 미설정이면 구글 로그인만 비활성.
    google_client_id: str = Field(default="", validation_alias="GOOGLE_CLIENT_ID")
    google_client_secret: str = Field(default="", validation_alias="GOOGLE_CLIENT_SECRET")
    # 구글 콘솔의 '승인된 리디렉션 URI' 와 정확히 일치해야 함 (환경별로 다름).
    google_redirect_uri: str = Field(
        default="http://localhost:8000/auth/google/callback",
        validation_alias="GOOGLE_REDIRECT_URI",
    )
    # OAuth 콜백 성공 후 사용자를 돌려보낼 프론트(Streamlit) 주소.
    frontend_url: str = Field(default="http://localhost:8501", validation_alias="FRONTEND_URL")

    # ----- App -----
    log_level: str = Field(default="INFO", validation_alias="LOG_LEVEL")
    # 100 → 30 인하.
    # G1 단축 작업의 일부 — 30MB 상한 하에선 컬럼 수 상한 ~100, CPU 비용 ~25s 로
    # max_tokens cap 고정·worst case 통제 가능. 분석 카테고리 4종 모두 정상 사용 가능.
    max_upload_size_mb: int = Field(default=30, validation_alias="MAX_UPLOAD_SIZE_MB")
    # 30 → 60 상향.
    # 30 분은 GTX 1060 3GB + qwen2.5:7b 환경에서 카테고리 4종 모두 빈번히 초과.
    # training_started_at 도입 (state.py, training_executor, training_monitor) 으로
    # retry 별 clock 분리는 됐지만, 1회차 실행에서도 안전 마진 추가.
    # .env 의 PIPELINE_TIMEOUT_MIN 으로 override 가능.
    pipeline_timeout_min: int = Field(default=60, validation_alias="PIPELINE_TIMEOUT_MIN")
    # Heavy 모델을 worker-training 에 위임할 때 sync wait 타임아웃.
    # 타임아웃 시 TrainingExecutorAgent 가 CPU 인라인 폴백.
    training_task_timeout_sec: int = Field(default=900, validation_alias="TRAINING_TASK_TIMEOUT_SEC")
    environment: str = Field(default="development", validation_alias="ENVIRONMENT")
    max_daily_llm_usd: float = Field(default=20.0, validation_alias="MAX_DAILY_LLM_USD")

    # ----- Langfuse (Day03 §1.1 v2.4) -----
    langfuse_host: str = Field(default="", validation_alias="LANGFUSE_HOST")
    langfuse_public_key: str = Field(default="", validation_alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str = Field(default="", validation_alias="LANGFUSE_SECRET_KEY")

    # ----- Ollama (로컬 LLM 폴백) -----
    # Docker API 컨테이너 → 호스트 Ollama 접근:  http://host.docker.internal:11434
    # 호스트 직접 실행 시:                        http://localhost:11434
    ollama_base_url: str = Field(default="http://localhost:11434", validation_alias="OLLAMA_BASE_URL")
    ollama_model: str = Field(default="qwen2.5:7b", validation_alias="OLLAMA_MODEL")
    # 코드 오류 수정 전용 모델 (qwen2.5-coder 계열, diff 생성 특화)
    # GTX 1060 3GB 환경: num_gpu=0 CPU 전용, Ryzen 7 3800XT 16T → ~7 t/s
    ollama_coder_model: str = Field(default="qwen2.5-coder:7b", validation_alias="OLLAMA_CODER_MODEL")
    # ──────────────────────────────────────────────────────────
    # 분석 파이프라인 LLM 전환 토글 (G1~G6 + 산출물 전 과정)
    # ──────────────────────────────────────────────────────────
    # True 면 BaseAgent._call_llm 이 Anthropic 대신 Ollama 호출.
    # 에러 핸들러 (auto_error_handler / error_recovery) 의 3순위 Ollama 는
    # 별도 로직이므로 이 토글과 무관하게 유지.
    use_ollama_for_analysis: bool = Field(default=True, validation_alias="USE_OLLAMA_FOR_ANALYSIS")
    # 분석용 Ollama 모델 (Sonnet/Opus 대체) — qwen2.5:7b 고정 (서버·로컬 PC 성능 한계)
    # 14b 는 GTX 1060 3GB + Ryzen 7 환경에서 미지원. 변경 금지.
    ollama_model_analysis: str = Field(default="qwen2.5:7b", validation_alias="OLLAMA_MODEL_ANALYSIS")
    # ──────────────────────────────────────────────────────────
    # Ollama 추론 옵션 (속도 튜닝)
    # ──────────────────────────────────────────────────────────
    # GPU 레이어 수: 0=CPU 전용. GTX 1060 3GB 면 8~12 까지 시도 가능 (7b 32레이어 중 일부).
    ollama_num_gpu: int = Field(default=0, validation_alias="OLLAMA_NUM_GPU")
    # CPU 스레드 수: 순수 CPU 추론은 SMT 포함 가능한 한 많은 스레드가 효율적.
    # Ryzen 7 3800XT = 8C/16T → 14 (시스템용 2 여유).
    # ⚠️ 런타임에 _ollama_num_thread() 가 실제 가용 코어 수로 상한을 건다(코어보다 많은
    #    스레드 지정 시 oversubscription 으로 오히려 추론이 느려짐 — 저코어 환경 보호).
    ollama_num_thread: int = Field(default=14, validation_alias="OLLAMA_NUM_THREAD")
    # Ollama HTTP(urlopen) 호출 타임아웃(초). 기존 코드 하드코딩 220 을 분리·상향.
    #   저성능 서버(GPU 없음·저코어)에서 qwen2.5:7b CPU 추론이 단계당 220s 를 넘기면 urlopen 이
    #   강제 종료 → 예외 → 파이프라인이 '실패'로 굳던 회귀(로컬 4~5분 작업이 저사양 서버에선 220s 벽에
    #   걸려 중단)를 막는다. 진행 중이던 정상 추론은 더 기다려 완료시키고, 정말 멈춘 경우만
    #   Celery soft_time_limit(pipeline_timeout_min) 가 최종 안전망. .env OLLAMA_TIMEOUT_SEC 로 조정.
    ollama_timeout_sec: int = Field(default=300, validation_alias="OLLAMA_TIMEOUT_SEC")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
