"""api.routes.upload — 업로드/프로파일 라우터."""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.datastructures import UploadFile as ReceivedFile  # FastAPI 가 실제로 건네는 파일의 종류

from ada.core.config import settings
from ada.db.models import Upload
from ada.db.session import get_db
from api.schemas.upload import ProfileResponse, UploadResponse
from tools import table_size
from tools.file_bundle import BundleError, make_bundle
from tools.file_store import get_store

router = APIRouter()

ALLOWED_EXTENSIONS = {".csv", ".tsv", ".parquet", ".zip", ".xlsx", ".xls", ".json", ".pdf", ".txt", ".html"}

# Magic byte 검증
MAGIC_BYTES = {
    b"\x50\x4b\x03\x04": [".zip", ".xlsx"],  # ZIP (xlsx 포함)
    b"PAR1": [".parquet"],
    b"%PDF": [".pdf"],
    b"\xd0\xcf\x11\xe0": [".xls"],  # 옛 엑셀
}


_LOCKED_EXCEL = "암호가 걸린 엑셀 파일이라 열 수 없습니다. 엑셀에서 암호를 푼 뒤 다시 저장해 올려 주세요."
_OLD_EXCEL = "옛 엑셀 형식(.xls)의 파일입니다. 엑셀에서 .xlsx 로 다시 저장하거나 이름의 끝을 .xls 로 바꿔 주세요."


def _check_magic(content: bytes, ext: str) -> bool:
    head = content[:8]
    for magic, exts in MAGIC_BYTES.items():
        if head.startswith(magic):
            return ext in exts
    # 그 외 텍스트류는 자유
    return ext in (".csv", ".tsv", ".txt", ".json", ".html", ".xls")  # .xls — 표를 담은 글자 파일인 경우가 있다


@router.post("", response_model=UploadResponse)
async def upload_file(
    file: UploadFile | None = File(None),
    db: AsyncSession = Depends(get_db),
    files: list[UploadFile] = File([]),  # '| None' 을 붙이면 이 FastAPI 판은 여러 파일을 목록으로 읽지 못한다
) -> UploadResponse:
    # 함수를 직접 부르면 기본값(File(None))이 그대로 들어온다 — 실제로 받은 파일만 본다
    file = file if isinstance(file, ReceivedFile) else None
    many = [f for f in (files if isinstance(files, list) else []) if isinstance(f, ReceivedFile)]
    if file is not None:
        many = [file, *many] if many else []
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    if len(many) >= 2:  # 여러 파일 — 합계 기준으로 보고, 묶음 파일 하나로 저장한다(1단계 맨 앞에서 합친다)
        try:
            content, manifest = make_bundle([(f.filename or "", await f.read()) for f in many], max_bytes)
        except BundleError as e:
            raise HTTPException(413 if "범위" in str(e) else 422, detail=str(e)) from e
        names = [x["name"] for x in manifest["files"]]
        label = f"파일 {len(names)}개 — " + ", ".join(names)
        return await _save_upload(
            content, ".zip", label, "application/zip", db, filename=f"bundle-{len(names)}files.zip"
        )
    file = file or (many[0] if many else None)
    if file is None:
        raise HTTPException(422, detail="올린 파일이 없습니다.")
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(422, detail=f"지원하지 않는 확장자: {ext}")

    content = await file.read()
    if len(content) > max_bytes:
        actual_mb = len(content) / (1024 * 1024)
        raise HTTPException(
            413,
            detail=(
                f"파일 크기 초과 — 업로드 {actual_mb:.1f}MB > 상한 {settings.max_upload_size_mb}MB. "
                "큰 데이터는 샘플링 후 재업로드하거나 컬럼·기간을 좁혀 다시 시도해 주세요."
            ),
        )

    if content.startswith(b"\xd0\xcf\x11\xe0") and ext != ".xls":
        # 암호를 건 엑셀은 옛 엑셀과 같은 상자에 담기고, 그 안에 이 이름표가 있다
        locked = "EncryptedPackage".encode("utf-16-le") in content
        raise HTTPException(422, detail=_LOCKED_EXCEL if locked else _OLD_EXCEL)
    if not _check_magic(content, ext):
        raise HTTPException(422, detail="파일 내용이 확장자와 다릅니다. 원래 프로그램에서 다시 저장해 올려 주세요.")
    try:  # 이 컴퓨터가 감당할 수 없는 표는 올리는 자리에서 이유와 함께 돌려보낸다(1단계가 읽기 전에 한 번 더 본다)
        table_size.check_before_reading(content, ext, table_size.TableTooBigError)
    except table_size.TableTooBigError as e:
        raise HTTPException(413, detail=str(e)) from e

    return await _save_upload(content, ext, file.filename or "", file.content_type, db)


async def _save_upload(
    content: bytes, ext: str, shown: str, mime: str | None, db: AsyncSession, *, filename: str | None = None
) -> UploadResponse:
    """받은 내용을 저장하고 기록한다. 같은 내용(sha256)은 앞의 기록을 돌려준다."""
    sha = hashlib.sha256(content).hexdigest()

    # 중복 — sha256 기준
    dup = await db.scalar(select(Upload).where(Upload.sha256 == sha))
    if dup is not None:
        return UploadResponse(
            file_id=dup.file_id,
            filename=dup.filename,
            size_bytes=dup.size_bytes,
            sha256=dup.sha256,
            created_at=dup.created_at,
            minio_path=dup.minio_path,
            pii_columns=dup.pii_columns or [],
        )

    file_id = str(uuid.uuid4())
    # 파일 이름에서 폴더 부분을 잘라 낸다 — "../" 경로 조작 차단(저장소도 루트 밖 키를 거부).
    safe_name = filename or Path(shown.replace("\\", "/")).name or f"upload{ext}"
    if len(safe_name.encode("utf-8")) > 150:  # 파일 시스템 이름 길이 한도(255바이트) 여유
        safe_name = f"upload-{file_id[:8]}{ext}"
    object_name = f"uploads/{file_id}/{safe_name}"
    store = get_store()
    minio_path = store.upload_bytes(content, object_name, content_type=mime or "application/octet-stream")

    row = Upload(
        file_id=file_id,
        filename=safe_name,
        sha256=sha,
        size_bytes=len(content),
        minio_path=minio_path,
        original_mime=mime,
        status="uploaded",
    )
    db.add(row)
    await db.flush()

    return UploadResponse(
        file_id=file_id,
        filename=row.filename,
        size_bytes=row.size_bytes,
        sha256=row.sha256,
        created_at=row.created_at or datetime.utcnow(),
        minio_path=row.minio_path,
        pii_columns=[],
    )


@router.get("/profile/{file_id}", response_model=ProfileResponse)
async def get_profile(file_id: str, db: AsyncSession = Depends(get_db)) -> ProfileResponse:
    row = await db.scalar(select(Upload).where(Upload.file_id == file_id))
    if row is None:
        raise HTTPException(404, detail="upload not found")
    return ProfileResponse(file_id=file_id, profile={"size_bytes": row.size_bytes, "filename": row.filename})
