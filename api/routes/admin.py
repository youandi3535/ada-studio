"""api.routes.admin — 관리자 전용 라우터.

엔드포인트:
    GET /admin/storage/overview   저장소(DB·파일·모델) 현황 — frontend/admin_dashboard.html

RBAC: admin 또는 service 역할만 허용.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from ada.db.session import get_db
from ada.security.rbac import require_perm

router = APIRouter()

# 'admin' 권한 — RBAC 매트릭스에서 admin/service 만 허용
_admin_only = require_perm("admin.audit.read")

# 테이블 → 데이터 카테고리 매핑 (운영 콘솔 분류 기준). models.py 의 30개 테이블 전수 포함.
_CATEGORY_DEFS: list[dict[str, Any]] = [
    {
        "key": "raw",
        "title": "원본 데이터 · 업로드",
        "icon": "📥",
        "desc": "사용자가 올린 원본 데이터셋과 의미 임베딩",
        "stores": ["파일 저장소", "PostgreSQL"],
        "tables": ["uploads", "dataset_embeddings"],
    },
    {
        "key": "jobs",
        "title": "분석 작업 · 실행 기록",
        "icon": "⚙️",
        "desc": "파이프라인 작업·에이전트 실행·게이트(HITL) 결정 이력",
        "stores": ["PostgreSQL"],
        "tables": [
            "jobs",
            "agent_runs",
            "experiments",
            "gate_decision_metrics",
            "decisions",
            "interactive_sessions",
            "intent_embeddings",
        ],
    },
    {
        "key": "outputs",
        "title": "산출물 · 학습 모델",
        "icon": "📦",
        "desc": "PPT 산출물과 학습된 모델 아티팩트",
        "stores": ["파일 저장소", "MLflow"],
        "tables": ["outputs", "artifacts", "output_recipes", "models", "model_artifact_catalog"],
    },
    {
        "key": "errors",
        "title": "오류 기록",
        "icon": "🛠️",
        "desc": "실패한 작업의 오류 기록 (원본은 AES-GCM 암호화 보관)",
        "stores": ["PostgreSQL (암호화)"],
        "tables": ["failure_logs"],
    },
    {
        "key": "learning",
        "title": "자기학습 KB",
        "icon": "🧠",
        "desc": "성공패턴·레시피·EDA·HPO·교훈 — 신규 작업에 재사용되는 학습 자산",
        "stores": ["PostgreSQL + pgvector"],
        "tables": ["self_learning_kb", "success_patterns", "rules", "lesson_embeddings", "job_distillation_log"],
    },
    {
        "key": "security",
        "title": "보안 · 계정 · 감사",
        "icon": "🔐",
        "desc": "로그인·감사 로그·계정·에이전트 레지스트리",
        "stores": ["PostgreSQL"],
        "tables": ["security_audit_log", "users", "oauth_accounts", "agent_registry"],
    },
    {
        "key": "backup",
        "title": "백업 카탈로그",
        "icon": "💾",
        "desc": "백업 적재 기록",
        "stores": ["PostgreSQL"],
        "tables": ["backup_catalog"],
    },
]

_ALL_TABLES: list[str] = [t for c in _CATEGORY_DEFS for t in c["tables"]]
# created_at 이 아닌 타임스탬프 컬럼을 쓰는 테이블 (신규 적재 감지·트렌드용)
_TS_COL: dict[str, str] = {"job_distillation_log": "distilled_at"}


def _ts_col(table: str) -> str:
    return _TS_COL.get(table, "created_at")


@router.get("/admin/storage/overview", tags=["Admin"])
async def storage_overview(
    db: AsyncSession = Depends(get_db),
    _user: dict = Depends(_admin_only),
) -> dict[str, Any]:
    """운영 콘솔 — 데이터 저장·DB·백업 실시간 통합 현황 (admin 전용).

    한 번의 호출로 ① 스토리지 연결 헬스(정상/경고/위험) ② 8개 카테고리별 행수·용량
    ③ 30개 테이블 전수 인벤토리 ④ 7일 적재 트렌드 ⑤ 백업 현황 을 모두 반환한다.
    각 스토리지는 개별 try/except + 타임아웃으로 격리 — 하나가 죽어도 나머지는 표시된다.
    """
    import asyncio
    import time
    import urllib.request

    from sqlalchemy import text

    from ada.core.config import settings
    from tools.file_store import get_store

    now = datetime.utcnow()
    out: dict[str, Any] = {"generated_at": now.isoformat() + "Z"}

    # ── 1) PostgreSQL: 정확한 행수 + 테이블 크기 + DB 총량 ──────────────────
    counts: dict[str, int] = {}
    sizes: dict[str, int] = {}
    recent24: dict[str, int] = {}
    db_total = 0
    pg_status = "down"
    pg_latency: float | None = None
    pg_detail = "연결 실패"
    try:
        t0 = time.time()
        cnt_sql = " UNION ALL ".join(f"SELECT '{t}' AS tbl, count(*)::bigint AS n FROM {t}" for t in _ALL_TABLES)
        for r in (await db.execute(text(cnt_sql))).all():
            counts[r.tbl] = int(r.n)
        for r in (
            await db.execute(text("SELECT relname, pg_total_relation_size(relid) AS b FROM pg_stat_user_tables"))
        ).all():
            sizes[r.relname] = int(r.b)
        db_total = int(await db.scalar(text("SELECT pg_database_size(current_database())")) or 0)
        pg_latency = round((time.time() - t0) * 1000, 1)
        pg_status = "ok"
        pg_detail = f"{len(_ALL_TABLES)}개 테이블 · 응답 {pg_latency}ms"
    except Exception as e:  # noqa: BLE001
        out["pg_error"] = str(e)[:200]

    # 최근 24시간 신규 적재 (실시간 저장 여부 감지) — 별도 격리
    try:
        rec_sql = " UNION ALL ".join(
            f"SELECT '{t}' AS tbl, count(*)::bigint AS n FROM {t} WHERE {_ts_col(t)} > now() - interval '24 hours'"
            for t in _ALL_TABLES
        )
        for r in (await db.execute(text(rec_sql))).all():
            recent24[r.tbl] = int(r.n)
    except Exception:  # noqa: BLE001
        recent24 = {}

    # 앱 관점 실제 저장 용량 (파일 저장소 적재 바이트)
    uploads_bytes = outputs_bytes = 0
    try:
        uploads_bytes = int(await db.scalar(text("SELECT coalesce(sum(size_bytes),0) FROM uploads")) or 0)
        outputs_bytes = int(await db.scalar(text("SELECT coalesce(sum(file_size_bytes),0) FROM outputs")) or 0)
    except Exception:  # noqa: BLE001
        pass

    # ── 2) 보조 스토리지 헬스 (파일 저장소 / Redis / MLflow) — 스레드 + 타임아웃 격리 ──
    def _scan_store() -> dict[str, Any]:
        st = get_store().stats()
        return {
            "root": str(get_store().root),
            "objects": sum(v["files"] for v in st.values()),
            "bytes": sum(v["bytes"] for v in st.values()),
            "prefixes": sorted(
                [{"name": k, "objects": v["files"], "bytes": v["bytes"]} for k, v in st.items()],
                key=lambda x: -x["bytes"],
            )[:12],
        }

    def _scan_redis() -> dict[str, Any]:
        import redis as _redis

        r = _redis.from_url(settings.redis_url, socket_connect_timeout=2, socket_timeout=2)
        r.ping()
        info = r.info()
        return {
            "keys": int(r.dbsize()),
            "used_memory": int(info.get("used_memory", 0)),
            "uptime_sec": int(info.get("uptime_in_seconds", 0)),
            "version": str(info.get("redis_version", "")),
        }

    def _check_mlflow() -> bool:
        uri = settings.mlflow_tracking_uri.rstrip("/")
        for path in ("/health", ""):
            try:
                with urllib.request.urlopen(uri + path, timeout=3) as resp:  # noqa: S310
                    if 200 <= resp.getcode() < 500:
                        return True
            except Exception:  # noqa: BLE001
                continue
        return False

    async def _safe(fn: Any, timeout: float = 5.0) -> tuple[bool, Any]:
        try:
            return True, await asyncio.wait_for(asyncio.to_thread(fn), timeout=timeout)
        except Exception as e:  # noqa: BLE001
            return False, str(e)[:160]

    (store_ok, store_res), (redis_ok, redis_res), (mlflow_ok, mlflow_res) = await asyncio.gather(
        _safe(_scan_store, timeout=10.0),
        _safe(_scan_redis),
        _safe(_check_mlflow, timeout=4.0),
    )

    # ── 3) 백업 현황 (backup_catalog — 파이프라인 워커가 하루 1회 자동 백업) ──────────
    backup_last: list[dict[str, Any]] = []
    last_backup_at: str | None = None
    try:
        from ada.db.models import BackupCatalog

        for bt in ("db", "files"):
            row = (
                await db.scalars(
                    select(BackupCatalog)
                    .where(BackupCatalog.backup_type == bt)
                    .order_by(desc(BackupCatalog.created_at))
                    .limit(1)
                )
            ).first()
            if row:
                backup_last.append(
                    {
                        "type": bt,
                        "at": row.created_at.isoformat() if row.created_at else None,
                        "size_bytes": int(row.size_bytes or 0),
                        "status": row.status or "ok",
                        "path": row.minio_path,
                        "note": row.note or "",
                    }
                )
    except Exception:  # noqa: BLE001
        backup_last = []

    # 백업 상태 판정: 최근 기록이 실패면 위험, 기록 없으면 경고, 있으면 신선도(>26h 경고/>48h 위험).
    #   last_backup_at 은 마지막 '성공' 시각만 쓴다(실패 행 제외).
    backup_status = "warn"
    backup_note = (
        "아직 백업 기록이 없습니다. 파이프라인 워커가 하루 1회 자동으로 백업합니다"
        "(기동 후 1시간 안에 첫 백업, 저장 위치: 저장소의 backups/ 폴더)."
    )
    backup_age_h: float | None = None
    _failed = [b for b in backup_last if b["status"] == "failed"]
    _ok_times = [b["at"] for b in backup_last if b["status"] == "ok" and b["at"]]
    last_backup_at = max(_ok_times) if _ok_times else None
    if last_backup_at:
        try:
            # created_at 은 tz-aware(+00:00)일 수 있어 naive now(utcnow)와 직접 빼면 TypeError →
            # tz 있으면 UTC 로 정규화 후 tzinfo 제거해 naive-UTC 끼리 비교한다.
            _p = datetime.fromisoformat(last_backup_at.replace("Z", "+00:00"))
            if _p.tzinfo is not None:
                _p = _p.astimezone(timezone.utc).replace(tzinfo=None)
            age = (now - _p).total_seconds() / 3600.0
            backup_age_h = round(age, 1)
            backup_status = "ok" if age <= 26 else ("warn" if age <= 48 else "down")
            backup_note = f"최근 백업 {backup_age_h}시간 전 · backups/ 폴더(같은 디스크) · 최근 7개 보관"
        except Exception:  # noqa: BLE001
            pass
    if _failed:
        backup_status = "down"
        backup_note = "최근 백업 실패: " + "; ".join(f"{b['type']} — {b['note'][:120]}" for b in _failed)

    # ── 4) 서비스 헬스 묶음 ────────────────────────────────────────────────
    services = [
        {
            "key": "postgres",
            "name": "PostgreSQL · 원본 DB",
            "where": "로컬 Docker · ada-postgres",
            "status": pg_status,
            "metric": _fmt_bytes(db_total) if pg_status == "ok" else "—",
            "detail": pg_detail,
        },
        {
            "key": "files",
            "name": "파일 저장소 · 업로드·차트·모델·PPT",
            "where": "로컬 Docker 볼륨 · ada_files",
            "status": "ok" if store_ok else "down",
            "metric": (_fmt_bytes(store_res["bytes"]) if store_ok else "—"),
            "detail": (f"{store_res['objects']:,}개 파일" if store_ok else f"확인 실패: {store_res}"),
        },
        {
            "key": "redis",
            "name": "Redis · 실시간 큐·캐시",
            "where": "로컬 Docker · ada-redis",
            "status": "ok" if redis_ok else "down",
            "metric": (_fmt_bytes(redis_res["used_memory"]) if redis_ok else "—"),
            "detail": (
                f"{redis_res['keys']:,}개 키 · v{redis_res['version']}" if redis_ok else f"연결 실패: {redis_res}"
            ),
        },
        {
            "key": "mlflow",
            "name": "MLflow · 학습 추적",
            "where": "models_cache/mlruns (파일 저장소)",
            "status": "ok" if mlflow_ok else "down",
            "metric": ("정상" if mlflow_ok else "—"),
            "detail": ("추적 서버 응답" if mlflow_ok else "응답 없음"),
        },
        {
            "key": "backup",
            "name": "로컬 백업",
            "where": "backups/ · backup_catalog",
            "status": backup_status,
            "metric": (f"{backup_age_h}h 전" if backup_age_h is not None else "기록 없음"),
            "detail": backup_note,
        },
    ]

    # ── 5) 카테고리 롤업 ───────────────────────────────────────────────────
    categories = []
    total_rows_all = 0
    for c in _CATEGORY_DEFS:
        rows = sum(counts.get(t, 0) for t in c["tables"])
        byts = sum(sizes.get(t, 0) for t in c["tables"])
        rec = sum(recent24.get(t, 0) for t in c["tables"])
        total_rows_all += rows
        cat_status = "ok" if pg_status == "ok" else "down"
        if c["key"] == "backup":
            cat_status = backup_status
        categories.append(
            {
                **{k: c[k] for k in ("key", "title", "icon", "desc", "stores")},
                "total_rows": rows,
                "total_bytes": byts,
                "recent_24h": rec,
                "status": cat_status,
                "tables": [
                    {
                        "name": t,
                        "rows": counts.get(t, 0),
                        "bytes": sizes.get(t, 0),
                        "recent_24h": recent24.get(t, 0),
                    }
                    for t in c["tables"]
                ],
            }
        )

    # ── 6) 7일 적재 트렌드 (차트용) ────────────────────────────────────────
    async def _daily(table: str) -> list[dict[str, Any]]:
        try:
            col = _ts_col(table)
            rows = (
                await db.execute(
                    text(
                        f"SELECT to_char(date_trunc('day', {col}),'MM-DD') AS d, count(*)::bigint AS n "
                        f"FROM {table} WHERE {col} > now() - interval '7 days' GROUP BY 1 ORDER BY 1"
                    )
                )
            ).all()
            return [{"d": r.d, "n": int(r.n)} for r in rows]
        except Exception:  # noqa: BLE001
            return []

    trends = {
        "jobs": await _daily("jobs"),
        "failures": await _daily("failure_logs"),
        "outputs": await _daily("outputs"),
    }

    # ── 6-b) 24시간 적재 트렌드 (시간 단위 · 1일 추이) ─────────────────────
    async def _hourly(table: str) -> list[dict[str, Any]]:
        try:
            col = _ts_col(table)
            rows = (
                await db.execute(
                    text(
                        f"SELECT to_char(date_trunc('hour', {col}),'HH24:00') AS d, count(*)::bigint AS n "
                        f"FROM {table} WHERE {col} > now() - interval '24 hours' GROUP BY 1 ORDER BY 1"
                    )
                )
            ).all()
            return [{"d": r.d, "n": int(r.n)} for r in rows]
        except Exception:  # noqa: BLE001
            return []

    trends_24h = {
        "jobs": await _hourly("jobs"),
        "failures": await _hourly("failure_logs"),
        "outputs": await _hourly("outputs"),
    }

    # ── 7) 오류 기록 · 학습 하이라이트 (요약 카드) ─────────────────────
    highlight: dict[str, Any] = {}
    try:
        fl_total = counts.get("failure_logs", 0)
        kb_by_type: dict[str, int] = {}
        for r in (await db.execute(text("SELECT kb_type, count(*) AS n FROM self_learning_kb GROUP BY kb_type"))).all():
            kb_by_type[str(r.kb_type)] = int(r.n)
        highlight = {
            "failures_total": fl_total,
            "kb_total": counts.get("self_learning_kb", 0),
            "kb_by_type": kb_by_type,
        }
    except Exception:  # noqa: BLE001
        highlight = {}

    # ── 7-b) 오류 기록·자기학습 활용 현황 ───────────
    self_healing: dict[str, Any] = {"errors": {}, "learning": {}}
    try:

        async def _c(sql: str) -> int:
            return int(await db.scalar(text(sql)) or 0)

        _d24 = "now() - interval '24 hours'"
        self_healing["errors"] = {
            "caught_total": counts.get("failure_logs", 0),
            "caught_24h": await _c(f"SELECT count(*) FROM failure_logs WHERE created_at > {_d24}"),
        }
        # 자기학습: 학습자산 수 + 재사용(누적 success_count 합) + 24h 활용(최근 갱신)
        self_healing["learning"] = {
            "assets": counts.get("self_learning_kb", 0),
            "reuse_total": await _c("SELECT coalesce(sum(success_count),0) FROM self_learning_kb"),
            "active_24h": await _c(f"SELECT count(*) FROM self_learning_kb WHERE updated_at > {_d24}"),
        }
    except Exception:  # noqa: BLE001
        pass

    # ── 8) 스토리지 토폴로지 (원본 → 백업) ────────────────────────
    storage_nodes = [
        {
            "role": "primary",
            "name": "로컬 Docker (원본 · 실시간)",
            "path": "ada-postgres · ada_files",
            "status": pg_status if pg_status == "ok" else "warn",
            "detail": f"DB {_fmt_bytes(db_total)}"
            + (f" · 파일 {_fmt_bytes(store_res['bytes'])}" if store_ok else " · 파일 저장소 점검필요"),
        },
        {
            "role": "backup",
            "name": "로컬 백업",
            "path": "backups/",
            "status": backup_status,
            "detail": backup_note,
        },
    ]

    # ── 6) 실시간 활동 로그 ────────────────────────────────────────────────
    # 여러 테이블의 최신 기록을 '실제 내용'으로 통합 — 무엇이 어디에 어떤 내용으로
    # 저장·학습·해결되는지 운영 콘솔 맨 아래 실시간 로그에 표시한다. 테이블별 try 격리.
    recent_activity: list[dict[str, Any]] = []

    def _clip(s: Any, n: int) -> str:
        t = "" if s is None else " ".join(str(s).split())  # 개행·연속공백 정리
        return (t[: n - 1] + "…") if len(t) > n else t

    def _push(ts: Any, icon: str, kind: str, where: str, title: str, detail: str) -> None:
        if ts is None:
            return
        recent_activity.append(
            {
                "ts": ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
                "icon": icon,
                "kind": kind,
                "where": where,
                "title": _clip(title, 80),
                "detail": _clip(detail, 160),
            }
        )

    rows_per_table = 12  # 테이블당 최신 N (내용 보강 — 더 풍부한 피드)
    output_labels = {
        "OUT-01": "PPT",
    }
    # '실시간 활동 로그' 비어 보임 수정 + '무엇이 어디에 어떻게 저장되는지' 전면 노출.
    #   기존 소스(오류·KB·산출물·백업·감사)는 모두 이벤트성이라 분석이 돌아도 거의 안 쌓임.
    #   정작 분석 중 실제로 쓰이는 jobs/agent_runs/models/experiments/artifacts 가 피드에 없었다.
    #   → 분석 활동(작업·에이전트 실행·모델·실험·아티팩트)을 추가하고, where 에 저장 위치
    #     (PostgreSQL·테이블 / 파일 저장소·경로 / MLflow)를 명시한다. 소스별 try 격리로 한 테이블 실패가
    #     전체 피드를 비우지 않게 한다(기존 단일 try 는 한 곳만 어긋나도 통째로 빈 배열이 됐다).
    try:
        from ada.db.models import (
            AgentRun as _AgentRun,
            Artifact as _Artifact,
            BackupCatalog as _BackupCatalog,
            Experiment as _Experiment,
            FailureLog as _FailureLog,
            Job as _Job,
            Model as _Model,
            Output as _Output,
            SecurityAuditLog as _SecurityAuditLog,
            SelfLearningKB as _SelfLearningKB,
        )
    except Exception:  # noqa: BLE001
        _AgentRun = _Artifact = _BackupCatalog = _Experiment = _FailureLog = None  # noqa: N806 — 모델 클래스 자리
        _Job = _Model = _Output = _SecurityAuditLog = _SelfLearningKB = None  # noqa: N806 — 모델 클래스 자리

    def _tail(s: Any, n: int = 56) -> str:
        t = "" if s is None else str(s)
        return ("…" + t[-(n - 1) :]) if len(t) > n else t

    # ── KB 학습: kb_type 한글 라벨 + payload 에서 '실제 학습 내용' 한 줄 추출 ──
    kb_type_labels = {
        "success_pattern": "성공 패턴",
        "recipe": "재사용 레시피",
        "hpo_warm_start": "HPO 시드",
        "eda_template": "EDA 템플릿",
        "failure_lesson": "실패 교훈",
    }

    def _kb_detail(kb_type: str, payload: Any) -> str:
        """self_learning_kb payload 에서 사람이 읽을 '실제 학습 내용' 한 줄."""
        p = payload if isinstance(payload, dict) else {}
        t = kb_type or ""
        if t == "success_pattern":
            return (
                f"{p.get('category') or '?'} / 타깃 {p.get('target') or '-'} / 의도: {_clip(p.get('user_intent'), 80)}"
            )
        if t == "recipe":
            m = p.get("metric") if isinstance(p.get("metric"), dict) else {}
            mtxt = f"{m.get('name', '')} {m.get('value', '')}".strip()
            base = f"{p.get('category') or '?'} → {p.get('best_model') or '?'}({p.get('framework') or '-'})"
            return base + (f" · {mtxt}" if mtxt else "")
        if t == "hpo_warm_start":
            bp = p.get("best_params") if isinstance(p.get("best_params"), dict) else {}
            keys = ", ".join(list(bp)[:6])
            return f"{p.get('model') or '?'} 하이퍼파라미터" + (f": {keys}" if keys else "")
        if t == "eda_template":
            return f"{p.get('category') or '?'} · {p.get('n_rows') or '?'}행 × {p.get('n_cols') or '?'}컬럼 EDA 절차"
        if t == "failure_lesson":
            return f"{p.get('category') or '?'} 실패 → {_clip(p.get('error'), 100)}"
        return _clip(", ".join(f"{k}={v}" for k, v in list(p.items())[:4]), 120) if p else "-"

    def _build_kb(r: Any) -> tuple:
        label = kb_type_labels.get(r.kb_type, r.kb_type or "?")
        cat = f" · {r.category}" if r.category else ""
        conf = f" · 신뢰도 {r.confidence:.2f}" if r.confidence is not None else ""
        reuse = f" · 재사용 {r.success_count}회" if (r.success_count or 0) > 1 else ""
        return (
            r.created_at,
            "🧠",
            "KB 학습",
            "PostgreSQL · self_learning_kb",
            f"{label}{cat}{conf}{reuse}",
            _kb_detail(r.kb_type, r.payload),
        )

    backup_descriptions = {
        "db": "PostgreSQL 전체 DB 덤프(pg_dump · 모든 테이블)",
        "files": "파일 저장소 압축본(업로드·차트·모델·PPT)",
    }

    def _build_bk(r: Any) -> tuple:
        bt = r.backup_type or "?"
        return (
            r.created_at,
            "💾",
            "백업",
            "로컬 · " + _tail(r.minio_path, 48),
            f"{backup_descriptions.get(bt, bt)} · {r.status or 'ok'}",
            f"{_fmt_bytes(r.size_bytes)} · {r.note or ''}",
        )

    # ── 나머지 항목도 '실제 내용'을 채우는 빌더 (한글 라벨 + 가용 컬럼 최대 노출) ──
    security_event_labels = {
        "login": "로그인",
        "logout": "로그아웃",
        "api": "API 호출",
        "agent": "에이전트",
        "kb": "KB 접근",
        "output": "산출물",
        "security": "보안",
        "pii_anonymized": "PII 마스킹",
    }
    artifact_labels = {
        "chart": "차트",
        "shap": "SHAP",
        "confusion_matrix": "혼동행렬",
        "calibration": "캘리브레이션",
        "data_card": "데이터카드",
        "report_context": "리포트 컨텍스트",
        "plotly": "Plotly 차트",
    }
    gate_stage_labels = {
        "G1": "1.데이터파악",
        "G2": "2.분석방향",
        "G3": "3.전처리·피처",
        "G4": "4.모델학습",
        "G5": "5.평가·인사이트",
        "G6": "6.산출물",
    }

    def _build_job(r: Any) -> tuple:
        intent = (getattr(r, "user_intent", None) or getattr(r, "user_question", None) or "").strip()
        n_out = len(r.requested_outputs or [])
        det = (f"주제: {_clip(intent, 55)} · " if intent else "") + (
            f"타깃 {r.target_column or '-'} · 게이트 {r.current_gate or 'G1'} · 산출물 {n_out}종 · 재시도 "
            f"{r.retry_count or 0}"
        )
        return (
            r.updated_at or r.created_at,
            "🚀",
            "분석 작업",
            "PostgreSQL · jobs",
            f"{r.category or '?'} · {r.status or 'pending'}",
            det,
        )

    def _build_agent(r: Any) -> tuple:
        stg = gate_stage_labels.get(r.gate or "", r.gate or "-")
        det = f"{stg} · {r.duration_ms or 0}ms · 토큰 in{r.input_tokens or 0}/out{r.output_tokens or 0}" + (
            f" · 오류 {_clip(r.error, 50)}" if r.error else ""
        )
        return (r.created_at, "⚙️", "에이전트 실행", "PostgreSQL · agent_runs", f"{r.agent_name} · {r.status}", det)

    def _build_fail(r: Any) -> tuple:
        sev = f"[{r.severity}] " if (r.severity and r.severity != "normal") else ""
        return (
            r.created_at,
            "⚠️",
            "오류 캐치",
            "PostgreSQL · failure_logs",
            r.error_category or "미분류",
            sev + (r.error_message or "(메시지 없음)"),
        )

    def _build_art(r: Any) -> tuple:
        nm = r.minio_path.split("/")[-1] if r.minio_path else ""
        return (
            r.created_at,
            "🗂️",
            "아티팩트 저장",
            "파일 · " + _tail(r.minio_path),
            artifact_labels.get(r.artifact_type, r.artifact_type) or "아티팩트",
            nm or _tail(r.minio_path, 80),
        )

    def _build_sec(r: Any) -> tuple:
        ev = security_event_labels.get(r.event_type or "", r.event_type or "?")
        res = f" · {_clip(r.resource, 30)}" if r.resource else ""
        ip = f" · IP {r.ip_address}" if r.ip_address else ""
        return (
            r.created_at,
            "🔐",
            "보안 감사",
            "PostgreSQL · security_audit_log",
            f"{ev} · {r.action or '-'}",
            f"{r.actor_role or '-'} · {r.result or '-'}{res}{ip}",
        )

    async def _src(model: Any, order_col: Any, build: Any) -> None:
        # 소스 1개 — 쿼리/행 변환 실패가 전체 피드를 비우지 않도록 개별 격리.
        if model is None:
            return
        try:
            rows = list((await db.scalars(select(model).order_by(desc(order_col)).limit(rows_per_table))).all())
        except Exception:  # noqa: BLE001
            return
        for r in rows:
            try:
                args = build(r)
                if args:
                    _push(*args)
            except Exception:  # noqa: BLE001
                continue

    # ── 분석 활동 (가장 빈번): 작업 진행 + 에이전트 실행 ─────────────────────
    await _src(_Job, _Job.updated_at if _Job is not None else None, _build_job)
    await _src(_AgentRun, _AgentRun.created_at if _AgentRun is not None else None, _build_agent)
    # ── 오류 / KB (이벤트성) ─────────────────────────────────────
    await _src(_FailureLog, _FailureLog.created_at if _FailureLog is not None else None, _build_fail)
    await _src(_SelfLearningKB, _SelfLearningKB.created_at if _SelfLearningKB is not None else None, _build_kb)
    # ── 파일/모델 실제 저장 위치 (저장소 경로 노출) ─────────────────────────
    await _src(
        _Output,
        _Output.created_at if _Output is not None else None,
        lambda r: (
            r.created_at,
            "📦",
            "산출물 저장",
            "파일 · " + _tail(r.minio_path),
            f"{output_labels.get(r.output_code, r.output_code)} · {r.status or 'completed'}",
            f"{_fmt_bytes(r.file_size_bytes)} · {r.generation_ms or 0}ms",
        ),
    )
    await _src(
        _Model,
        _Model.created_at if _Model is not None else None,
        lambda r: (
            r.created_at,
            "🤖",
            "모델 저장",
            "파일 · " + _tail(r.minio_path),
            f"{r.model_name} · {r.framework}" + (" · best" if r.is_best else ""),
            f"mlflow {(r.mlflow_run_id or '-')[:8]} · sha {(r.model_sha256 or '-')[:8]}",
        ),
    )
    await _src(_Artifact, _Artifact.created_at if _Artifact is not None else None, _build_art)
    await _src(
        _Experiment,
        _Experiment.created_at if _Experiment is not None else None,
        lambda r: (
            r.created_at,
            "🧪",
            "실험 기록",
            "MLflow · experiments",
            f"{r.category or '?'} · {r.status or 'created'}",
            f"mlflow_exp {r.mlflow_experiment_id or '-'}",
        ),
    )
    await _src(_BackupCatalog, _BackupCatalog.created_at if _BackupCatalog is not None else None, _build_bk)
    await _src(_SecurityAuditLog, _SecurityAuditLog.created_at if _SecurityAuditLog is not None else None, _build_sec)

    # 최신순 정렬 후 상위 40개 (프론트는 10줄 표시 + 자체 스크롤로 나머지 열람)
    recent_activity.sort(key=lambda x: x["ts"], reverse=True)
    recent_activity = recent_activity[:60]

    # ── 7) 시간에 따른 학습 효과 (얼마나 좋아지고 있나, %) ─────────────────────
    #   실제 영속 테이블만 사용: models.metrics(성능). 윈도별 값 + 최초 대비 Δ%.
    learning_trend: dict[str, Any] = {"windows": ["전체", "1년", "6개월", "1개월", "이번주"], "metrics": [], "note": ""}
    try:
        _aware = lambda t: t.replace(tzinfo=timezone.utc) if t is not None and t.tzinfo is None else t  # noqa: E731
        _wn = datetime.now(timezone.utc)
        trend_windows = [("all", None), ("year", 365), ("half", 180), ("month", 30), ("week", 7)]

        def _cutoff(days: int | None) -> datetime | None:
            return None if days is None else _wn - timedelta(days=days)

        def _avg_by_window(rows: list[tuple]) -> dict[str, float | None]:
            """rows=[(ts,val)] → 윈도별 평균(비율 metric 은 val 을 0/1 로 넣으면 비율)."""
            acc: dict[str, list[float]] = {k: [] for k, _ in trend_windows}
            t0 = None
            for ts, val in rows:
                ts = _aware(ts)
                if ts is None or val is None:
                    continue
                if t0 is None or ts < t0:
                    t0 = ts
                for k, days in trend_windows:
                    c = _cutoff(days)
                    if c is None or ts >= c:
                        acc[k].append(float(val))
            res: dict[str, float | None] = {}
            for k, _ in trend_windows:
                res[k] = (sum(acc[k]) / len(acc[k])) if acc[k] else None
            # 최초 30일 평균(first) — Δ% 기준선
            first_vals = [
                float(v) for ts, v in rows if v is not None and t0 is not None and _aware(ts) <= t0 + timedelta(days=30)
            ]
            res["_first"] = (sum(first_vals) / len(first_vals)) if first_vals else None
            return res

        def _delta(cur: float | None, first: float | None) -> float | None:
            if cur is None or first is None or first == 0:
                return None
            return round((cur - first) / abs(first) * 100, 1)

        def _primary_metric_val(m: Any) -> float | None:
            if not isinstance(m, dict):
                return None
            for k in ("val_f1", "val_accuracy", "val_roc_auc", "val_r2", "f1", "accuracy", "roc_auc", "r2"):
                if isinstance(m.get(k), (int, float)):
                    return float(m[k])
            return None

        # (1) 모델 평균 성능 — best 모델 primary metric
        try:
            from ada.db.models import Model as _Model

            mrows = list(
                (
                    await db.scalars(
                        select(_Model).where(_Model.is_best.is_(True)).order_by(desc(_Model.created_at)).limit(3000)
                    )
                ).all()
            )
            mv = _avg_by_window([(r.created_at, _primary_metric_val(r.metrics)) for r in mrows])
            learning_trend["metrics"].append(
                {
                    "label": "🤖 모델 평균 성능",
                    "icon": "🤖",
                    "fmt": "ratio",
                    "better": "up",
                    "vals": {k: mv[k] for k, _ in trend_windows},
                    "delta": _delta(mv["week"] or mv["month"], mv["_first"]),
                }
            )
        except Exception:  # noqa: BLE001
            pass

        learning_trend["note"] = (
            "모델 성능은 best 모델의 대표 지표 평균입니다. "
            "Δ% 는 '최초 30일' 대비 현재. 데이터가 짧으면 일부 구간은 '—'(축적 중)으로 표시됩니다."
        )
    except Exception:  # noqa: BLE001
        learning_trend = {"windows": [], "metrics": [], "note": "집계 실패"}

    # ── 8) API 운영 비용 (분석 단계별 LLM 추정비용 + 인프라 고정비) ───────────
    #   ⚠️ LLM 비용 = agent_runs 토큰 × 단가(추정). Ollama(1~3단계)=로컬·무료. 4~6단계=Claude(유료).
    #   ⚠️ 인프라 고정비(서버 등)는 데이터로 알 수 없어 '설정값' — 아래 _INFRA_MONTHLY_USD 에 실제 금액 입력.
    cost_overview: dict[str, Any] = {}
    try:
        from sqlalchemy import text as _sqltext

        # 분석 단계(1~7) ↔ 에이전트 매핑 + 백엔드(1~3 Ollama 무료 / 4~6 Claude 유료)
        analysis_stages = [
            (1, "데이터 진단", "Claude", ["data_diagnosis"]),
            (2, "분석 목표 설정", "Ollama", ["eda_agent"]),
            (3, "전처리·피처", "Ollama", ["preprocessing_strategist", "feature_engineer"]),
            (
                4,
                "모델 학습",
                "Claude",
                [
                    "model_selection",
                    "hyperparameter_tuner",
                    "training_executor",
                    "training_monitor",
                    "metrics_aggregator",
                ],
            ),
            (5, "평가·인사이트", "Claude", ["fine_tune_executor", "eval_agent", "explainability", "insight"]),
            (6, "리포트·산출물", "Claude", ["report_composer"]),
            (7, "학습·저장", "Ollama", ["self_learning", "security_guard"]),
        ]
        _agent_stage = {a: (sn, lbl, be) for sn, lbl, be, agents in analysis_stages for a in agents}
        # Claude 분석 단가(설정값) — 4~6단계 추정. 기본 sonnet 급(1K 토큰당 USD). 실제 모델에 맞게 조정 가능.
        claude_rate_per_1k = {"input": 0.003, "output": 0.015}

        # 인프라 고정비(월, USD) — ⚠️ 실제 금액으로 수정(기본 0 = 미입력, 허수 표시 안 함)
        infra_monthly_usd = [
            {"name": "서버", "usd": 0.0},
            {"name": "도메인", "usd": 0.0},
            {"name": "스토리지·백업·기타", "usd": 0.0},
        ]

        async def _tokens_since(days: int | None) -> dict[str, tuple]:
            """agent_name → (sum_in, sum_out), 최근 days 일(None=전체)."""
            where = "" if days is None else "WHERE created_at >= now() - (:d || ' days')::interval"
            sql = (
                f"SELECT agent_name, COALESCE(SUM(input_tokens),0), COALESCE(SUM(output_tokens),0) FROM agent_runs "
                f"{where} GROUP BY agent_name"
            )
            params = {} if days is None else {"d": str(days)}
            try:
                res = await db.execute(_sqltext(sql), params)
                return {row[0]: (int(row[1] or 0), int(row[2] or 0)) for row in res}
            except Exception:  # noqa: BLE001
                return {}

        def _stage_costs(tok: dict[str, tuple]) -> tuple:
            """토큰맵 → 단계별 비용/토큰 + LLM 합계 USD."""
            per = {
                sn: {"stage": sn, "label": lbl, "backend": be, "in": 0, "out": 0, "usd": 0.0}
                for sn, lbl, be, _ in analysis_stages
            }
            total = 0.0
            for agent, (ti, to) in tok.items():
                st = _agent_stage.get(agent)
                if not st:
                    continue
                sn, lbl, be = st
                per[sn]["in"] += ti
                per[sn]["out"] += to
                usd = (
                    ((ti / 1000.0) * claude_rate_per_1k["input"] + (to / 1000.0) * claude_rate_per_1k["output"])
                    if be == "Claude"
                    else 0.0
                )
                per[sn]["usd"] += usd
                total += usd
            return list(per.values()), round(total, 4)

        cost_windows = {"day": 1, "week": 7, "month": 30, "total": None}
        llm_by_win: dict[str, float] = {}
        stages_total: list = []
        for wk, wd in cost_windows.items():
            tok = await _tokens_since(wd)
            stages, llm_usd = _stage_costs(tok)
            llm_by_win[wk] = llm_usd
            if wk == "total":
                stages_total = stages

        # 인프라 비용: 월 합 → 일/주 환산, 총액 = 월합 × (서비스 가동개월). 가동개월은 최초 job 기준.
        infra_month = round(sum(x["usd"] for x in infra_monthly_usd), 2)
        try:
            _first_job = await db.scalar(_sqltext("SELECT MIN(created_at) FROM jobs"))
            _elapsed_days = (
                max(1.0, (datetime.now(timezone.utc) - _aware(_first_job)).total_seconds() / 86400.0)
                if _first_job
                else 30.0
            )
        except Exception:  # noqa: BLE001
            _elapsed_days = 30.0
        infra_by_win = {
            "day": round(infra_month / 30.0, 2),
            "week": round(infra_month / 30.0 * 7, 2),
            "month": round(infra_month, 2),
            "total": round(infra_month / 30.0 * _elapsed_days, 2),
        }
        cost_overview = {
            "stages": stages_total,
            "llm": llm_by_win,
            "infra_items": infra_monthly_usd,
            "infra": infra_by_win,
            "elapsed_days": round(_elapsed_days, 1),
            "totals": {wk: round(llm_by_win.get(wk, 0.0) + infra_by_win.get(wk, 0.0), 2) for wk in cost_windows},
            "note": (
                "LLM 비용은 agent_runs 토큰×단가 추정입니다. 1~3·7단계는 Ollama(로컬·무료), 4~6단계는 Claude(유료). "
                "인프라 고정비(서버 등)는 데이터로 알 수 없어 '설정값'이며, 현재 0(미입력)입니다 — 실제 금액 입력 시 "
                "합산됩니다."
            ),
        }
    except Exception:  # noqa: BLE001
        cost_overview = {"stages": [], "llm": {}, "infra": {}, "totals": {}, "note": "집계 실패"}

    out.update(
        {
            "services": services,
            "recent_activity": recent_activity,
            "learning_trend": learning_trend,
            "cost_overview": cost_overview,
            "kpis": {
                "db_total_bytes": db_total,
                "files_bytes": (store_res["bytes"] if store_ok else None),
                "files_count": (store_res["objects"] if store_ok else None),
                # 영구 저장소(PostgreSQL + 파일 저장소) 누적 총량 — '지금까지 저장된 모든 데이터'.
                # Redis(used_memory)는 휘발성 캐시이므로 누적 총량에서 제외한다.
                "persistent_total_bytes": db_total + (store_res["bytes"] if store_ok else 0),
                "total_rows": total_rows_all,
                "uploads_bytes": uploads_bytes,
                "outputs_bytes": outputs_bytes,
                "last_backup_at": last_backup_at,
                "backup_age_h": backup_age_h,
            },
            "categories": categories,
            "files": (store_res if store_ok else {"error": store_res}),
            "redis": (redis_res if redis_ok else {"error": redis_res}),
            "trends": trends,
            "trends_24h": trends_24h,
            "highlight": highlight,
            "self_healing": self_healing,
            "backup": {
                "schedule": "하루 1회 자동 (파이프라인 워커, 1시간마다 확인)",
                "method": "DB pg_dump -Fc + 파일 저장소 tar.gz · SHA256 기록",
                "retention": "최근 7개",
                "paths": ["backups/"],
                "status": backup_status,
                "note": backup_note,
                "last": backup_last,
            },
            "storage_nodes": storage_nodes,
            "db_total_bytes": db_total,
        }
    )
    return out


def _fmt_bytes(n: int | None) -> str:
    """바이트 → 사람이 읽는 단위 (KB/MB/GB)."""
    if not n:
        return "0 B"
    v = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if v < 1024 or unit == "TB":
            return f"{v:.1f} {unit}" if unit != "B" else f"{int(v)} B"
        v /= 1024
    return f"{v:.1f} TB"
