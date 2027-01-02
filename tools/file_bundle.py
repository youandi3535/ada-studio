"""tools.file_bundle — 함께 올린 여러 표 파일을 묶음 파일 하나로 만든다.

파일 하나로 저장하면 지금의 저장소·작업 번호(file_id)·표 읽기 길을 그대로 쓴다. 묶음은 압축하지 않고 담는다
(ZIP_STORED) — 묶음 크기가 곧 원본 크기의 합계라, 크기 범위를 합계로 보는 기준이 어긋나지 않는다.
안에 ``_bundle.json`` (원래 이름·순서·크기·sha256)을 넣어, 사용자가 직접 올린 압축 파일과 가린다.

크기 범위는 파일 수와 상관없이 합계로 본다(사용자가 정함): 파일 합계 ≤ 업로드 상한, 읽는 데 드는 예상 메모리 합계
≤ 1 GiB. 합친 표의 행·열·칸 범위는 표를 합친 뒤 표 읽기가 본다.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any

from tools import table_size

MANIFEST = "_bundle.json"
MAX_FILES = 10
TABLE_EXTENSIONS = (".csv", ".tsv", ".txt", ".xlsx", ".xls", ".json", ".parquet")
_FIXED_TIME = (1980, 1, 1, 0, 0, 0)  # 같은 파일이면 언제 묶어도 같은 묶음(중복 검사가 맞게)


class BundleError(table_size.TableRefusedError):
    """함께 올린 파일을 받을 수 없다 — 이유를 사용자에게 그대로 보인다."""


def _rename_duplicates(names: list[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for name in names:
        stem, ext = Path(name).stem, Path(name).suffix
        new, n = name, 2
        while new.lower() in seen:
            new, n = f"{stem} ({n}){ext}", n + 1
        seen.add(new.lower())
        out.append(new)
    return out


def make_bundle(files: list[tuple[str, bytes]], max_bytes: int) -> tuple[bytes, dict[str, Any]]:
    """[(파일 이름, 내용)] → (묶음 내용, 설명). 받을 수 없으면 이유와 함께 ``BundleError``."""
    if len(files) < 2:
        raise BundleError("여러 파일로 묶으려면 파일이 둘 이상이어야 합니다.")
    if len(files) > MAX_FILES:
        raise BundleError(f"한 번에 {MAX_FILES}개까지 올릴 수 있습니다(받은 파일 {len(files)}개).")
    files = sorted(
        files, key=lambda f: (Path((f[0] or "").replace("\\", "/")).name.lower(), f[1])
    )  # 올린 순서와 상관없이
    names = [Path((n or "").replace("\\", "/")).name or f"file{i}" for i, (n, _) in enumerate(files, 1)]
    wrong = [n for n in names if Path(n).suffix.lower() not in TABLE_EXTENSIONS]
    if wrong:
        raise BundleError(
            "여러 파일을 함께 올릴 때는 표 파일(CSV·TSV·엑셀·JSON·parquet)만 받습니다. 받을 수 없는 파일: "
            + ", ".join(wrong[:5])
            + ". 열 설명서는 아직 분석에 쓰지 못하니 빼고 올려 주세요."
        )
    shas = [hashlib.sha256(body).hexdigest() for _, body in files]
    twice = [names[i] for i, s in enumerate(shas) if s in shas[:i]]
    if twice:
        raise BundleError(f"같은 내용의 파일을 두 번 올렸습니다: {', '.join(twice[:5])}. 하나만 남겨 다시 올려 주세요.")
    empty = [n for n, (_, body) in zip(names, files, strict=True) if not body]
    if empty:
        raise BundleError(f"빈 파일이 있습니다: {', '.join(empty[:5])}")
    total = sum(len(body) for _, body in files)
    if total > max_bytes:
        each = ", ".join(f"{n} {len(b) / 2**20:.1f} MiB" for n, (_, b) in zip(names, files, strict=True))
        raise BundleError(
            f"올린 파일의 합계가 {total / 2**20:.1f} MiB 라"
            f" 받을 수 있는 범위({max_bytes / 2**20:.0f} MiB 이하)를 넘습니다"
            f"({each}). 필요한 파일만 남기거나 행·열을 줄여 다시 올려 주세요."
        )
    need = []
    for n, (_, body) in zip(names, files, strict=True):
        ext = Path(n).suffix.lower().lstrip(".")
        try:
            table_size.check_before_reading(body, ext, BundleError)
        except BundleError as e:
            raise BundleError(f"'{n}': {e}") from e
        need.append(table_size.memory_before_reading(body, ext))
    memory = table_size.bundle_memory(need)
    if memory > table_size.MAX_MEMORY:
        each = ", ".join(f"{n} 약 {m / table_size.GIB:.2f} GiB" for n, m in zip(names, need, strict=True))
        raise BundleError(
            f"모든 파일을 읽어 합치려면 메모리가 약 {memory / table_size.GIB:.2f} GiB 들 것으로 계산되어,"
            f" 받을 수 있는 범위({table_size.MAX_MEMORY / table_size.GIB:.0f} GiB 이하)를 넘습니다({each})."
            " 필요한 파일만 남기거나 행을 줄여"
            " 다시 올려 주세요."
        )
    names = _rename_duplicates(names)
    manifest = {
        "version": 1,
        "files": [{"name": n, "bytes": len(b), "sha256": s} for n, (_, b), s in zip(names, files, shas, strict=True)],
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, (_, body) in sorted(zip(names, files, strict=True), key=lambda x: x[0]):
            zf.writestr(zipfile.ZipInfo(name, date_time=_FIXED_TIME), body)
        zf.writestr(zipfile.ZipInfo(MANIFEST, date_time=_FIXED_TIME), json.dumps(manifest, ensure_ascii=False))
    return buf.getvalue(), manifest


def read_manifest(zf: zipfile.ZipFile) -> dict[str, Any] | None:
    """묶음 설명. 사용자가 직접 올린 압축 파일이면 None."""
    if MANIFEST not in zf.namelist():
        return None
    try:
        out = json.loads(zf.read(MANIFEST))
    except ValueError:
        return None
    return out if isinstance(out, dict) and isinstance(out.get("files"), list) else None
