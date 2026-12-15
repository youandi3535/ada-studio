"""orchestrator.backup_tasks — 로컬 백업 (DB 덤프 + 파일 저장소 압축본).

beat 가 1시간마다 ``ada.backup.if_due`` 를 pipeline 큐로 보낸다. 마지막 성공 백업이
20시간보다 오래됐으면 백업을 한 번 돈다 → 컨테이너를 자주 껐다 켜도 하루 1회가 지켜진다.

pipeline 큐(worker-pipeline, 동시 1개)에서 도는 이유:
  - guardian 워커는 30초 오류 감시가 같은 풀을 쓰므로, 큰 압축 동안 감시가 멈춘다.
  - 분석 작업과 동시에 돌지 않아 압축 중 저장소 파일이 바뀌지 않는다.

순서: 쓰기 권한·판(버전) 확인 → pg_dump -Fc → pg_restore -l 검증 → 파일 저장소 tar.gz
→ SHA256 → backup_catalog 기록(R-901·R-902) → 종류별 최근 7개만 남김.
실패하면 status=failed 로 기록해 관리자 화면 백업 카드가 빨갛게 보인다.
복원: scripts/restore_backup.sh
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import subprocess
import tarfile
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from orchestrator.runner import celery_app

KEEP = 7
DUE_HOURS = 20
_TMP_PREFIX = ".tmp-"
_PREFIX = {"db": "ada-db-", "files": "ada-files-"}
_SUFFIX = {"db": ".dump", "files": ".tar.gz"}


def _log() -> Any:
    from ada.core.logger import get_logger

    return get_logger("backup")


def _backup_dir() -> Path:
    root = os.environ.get("ADA_BACKUP_DIR", "")
    if not root:
        raise RuntimeError("ADA_BACKUP_DIR 미설정 — 백업은 worker-pipeline 에서만 실행된다.")
    return Path(root)


def _pg_conn() -> tuple[list[str], dict[str, str]]:
    """DATABASE_URL → pg_dump 연결 인자 + 환경 변수(비밀번호는 명령줄에 싣지 않는다)."""
    from ada.core.config import settings

    u = urlsplit(re.sub(r"^postgresql\+\w+://", "postgresql://", settings.database_url))
    args = ["-h", u.hostname or "postgres", "-p", str(u.port or 5432), "-U", unquote(u.username or "")]
    env = {**os.environ, "PGPASSWORD": unquote(u.password or "")}
    return args + ["-d", u.path.lstrip("/")], env


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tool_major(tool: str) -> int:
    out = subprocess.run([tool, "--version"], capture_output=True, text=True, check=True).stdout
    m = re.search(r"\s(\d+)\.", out)
    if not m:
        raise RuntimeError(f"{tool} 판 확인 실패: {out.strip()}")
    return int(m.group(1))


# ---------------------------------------------------------------------------
# DB 기록
# ---------------------------------------------------------------------------
async def _db_server_major() -> int:
    from sqlalchemy import text

    from ada.db.session import AsyncSessionLocal

    async with AsyncSessionLocal() as s:
        return int(await s.scalar(text("SHOW server_version_num"))) // 10000


async def _last_ok_at() -> datetime | None:
    from sqlalchemy import desc, select

    from ada.db.models import BackupCatalog
    from ada.db.session import AsyncSessionLocal

    async with AsyncSessionLocal() as s:
        row = (
            await s.scalars(
                select(BackupCatalog)
                .where(BackupCatalog.backup_type == "db", BackupCatalog.status == "ok")
                .order_by(desc(BackupCatalog.created_at))
                .limit(1)
            )
        ).first()
    if row is None or row.created_at is None:
        return None
    return row.created_at.replace(tzinfo=None)


async def _record(rows: list[dict[str, Any]], pruned: list[str]) -> None:
    from sqlalchemy import update

    from ada.db.models import BackupCatalog
    from ada.db.session import AsyncSessionLocal

    async with AsyncSessionLocal() as s:
        for r in rows:
            s.add(BackupCatalog(**r))
        if pruned:
            await s.execute(
                update(BackupCatalog).where(BackupCatalog.minio_path.in_(pruned)).values(status="pruned")
            )
        await s.commit()


# ---------------------------------------------------------------------------
# 백업 본체
# ---------------------------------------------------------------------------
def _dump_db(dest: Path) -> None:
    conn, env = _pg_conn()
    tmp = dest.with_name(_TMP_PREFIX + dest.name)
    try:
        subprocess.run(
            ["pg_dump", "-Fc", "-f", str(tmp), *conn], env=env, check=True, capture_output=True, timeout=3600
        )
        # 덤프가 읽히는지 목차로 확인 (R-902 의 무결성과 별개로 형식 검증)
        subprocess.run(["pg_restore", "-l", str(tmp)], check=True, capture_output=True, timeout=600)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def _tar_store(dest: Path) -> None:
    from tools.file_store import get_store

    root = get_store().root
    tmp = dest.with_name(_TMP_PREFIX + dest.name)

    def _skip_tmp(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        return None if Path(info.name).name.startswith(_TMP_PREFIX) else info

    try:
        with tarfile.open(tmp, "w:gz", compresslevel=1) as tar:
            tar.add(root, arcname="storage", filter=_skip_tmp)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def _prune(bdir: Path) -> list[str]:
    """종류별로 최근 KEEP 개만 남기고 지운다. 지운 파일의 catalog 경로 목록 반환."""
    removed: list[str] = []
    for kind, prefix in _PREFIX.items():
        files = sorted(p for p in bdir.glob(f"{prefix}*{_SUFFIX[kind]}"))
        for p in files[:-KEEP]:
            p.unlink(missing_ok=True)
            removed.append(f"backups/{p.name}")
    return removed


def _failed(kind: str, note: str) -> dict[str, Any]:
    return {"id": uuid.uuid4(), "backup_type": kind, "minio_path": "", "status": "failed", "note": note[:500]}


def run_backup_now() -> dict[str, Any]:
    """백업 1회. 결과 요약을 돌려주고 catalog 에 기록한다(실패도 기록)."""
    log = _log()
    rows: list[dict[str, Any]] = []
    pruned: list[str] = []
    bdir: Path | None = None
    try:
        bdir = _backup_dir()
        probe = bdir / f"{_TMP_PREFIX}probe"
        try:
            probe.write_bytes(b"")
            probe.unlink()
        except OSError as e:
            raise RuntimeError(f"backups 쓰기 권한 없음 ({bdir}): {e} — README '로컬 백업' 참고") from e

        tool_major = _tool_major("pg_dump")
        server_major = asyncio.run(_db_server_major())
        if tool_major != server_major:
            raise RuntimeError(f"pg_dump {tool_major} 과 DB 서버 {server_major} 판이 다름 — Dockerfile.worker PG_IMAGE "
                               f"확인")

        stamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
        for kind, make in (("db", _dump_db), ("files", _tar_store)):
            dest = bdir / f"{_PREFIX[kind]}{stamp}{_SUFFIX[kind]}"
            try:
                make(dest)
                rows.append(
                    {
                        "id": uuid.uuid4(),
                        "backup_type": kind,
                        "minio_path": f"backups/{dest.name}",
                        "sha256": _sha256(dest),
                        "size_bytes": dest.stat().st_size,
                        "status": "ok",
                        "note": "로컬 자동 백업",
                    }
                )
            except subprocess.CalledProcessError as e:
                err = (e.stderr or b"").decode("utf-8", "replace").strip()
                rows.append(_failed(kind, f"{e.cmd[0]} 실패: {err}"))
            except Exception as e:  # noqa: BLE001
                rows.append(_failed(kind, f"{type(e).__name__}: {e}"))
    except Exception as e:  # noqa: BLE001
        rows = [_failed("db", str(e))]
    if bdir is not None and any(r["status"] == "ok" for r in rows):
        # 정리 실패가 이미 만든 백업 기록을 덮어쓰지 않게 따로 잡는다.
        try:
            pruned = _prune(bdir)
        except Exception as e:  # noqa: BLE001
            log.warning("backup_prune_failed", error=str(e))

    try:
        asyncio.run(_record(rows, pruned))
    except Exception as e:  # noqa: BLE001
        log.error("backup_record_failed", error=str(e))
    summary = {r["backup_type"]: r["status"] for r in rows}
    log.info("backup_done", result=summary, pruned=len(pruned))
    return {"result": summary, "files": [r["minio_path"] for r in rows if r["status"] == "ok"], "pruned": pruned}


@celery_app.task(name="ada.backup.run", queue="pipeline")
def run_backup() -> dict[str, Any]:
    """백업을 지금 바로 1회 실행."""
    return run_backup_now()


@celery_app.task(name="ada.backup.if_due", queue="pipeline")
def backup_if_due() -> dict[str, Any]:
    """마지막 성공 백업이 DUE_HOURS 보다 오래됐을 때만 백업한다(beat 1시간 주기)."""
    try:
        last = asyncio.run(_last_ok_at())
    except Exception as e:  # noqa: BLE001
        _log().warning("backup_due_check_failed", error=str(e))
        return {"skipped": "due_check_failed"}
    if last is not None and datetime.utcnow() - last < timedelta(hours=DUE_HOURS):
        return {"skipped": "recent", "last": last.isoformat()}
    return run_backup_now()
