"""tools.file_store — 로컬 폴더 파일 저장소.

업로드 원본·전처리본·차트·모델·산출물(PPT)을 ``ADA_STORE_DIR`` 폴더 아래에
상대 키(예: ``uploads/<file_id>/data.csv``)로 저장한다.

- 키는 항상 저장소 루트 안으로만 풀린다(``..``·절대 경로 거부).
- 쓰기는 같은 폴더의 ``.tmp-`` 임시 파일에 쓴 뒤 ``os.replace`` 로 바꿔 끼운다
  (다른 마운트의 /tmp 에서 옮기면 EXDEV 오류가 난다).
- ``ADA_STORE_DIR`` 가 없으면 예외 — 저장소 볼륨이 연결되지 않은 컨테이너가
  이미지 안 빈 폴더에 조용히 쓰는 일을 막는다(compose 에서 api·worker-pipeline 만 설정).
- 예전 ``s3://<bucket>/<key>`` 형식 경로도 ``object_key`` 가 키로 바꿔 읽는다.
"""

from __future__ import annotations

import io
import os
import shutil
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

_TMP_PREFIX = ".tmp-"


# 단계 간 동일 object 반복 로드 제거용 프로세스 로컬 캐시.
#   G4~G5 에서 tuner·training·eval·explainability 가 같은 parquet/csv 를 매번
#   재다운로드·재디코딩하던 낭비 제거. key=object|fmt — 같은 object=같은 bytes=
#   같은 DataFrame 이므로 결과는 비트 동일(무손실). maxsize·MB 상한으로 워커 메모리 보호.
#   주의: 반환 DataFrame 은 read-only 사용 (호출부는 select_dtypes/drop 등 새 객체 생성).
_DF_CACHE_MAXSIZE = 2
_DF_CACHE_MAX_MB = 600.0
_df_cache: OrderedDict[str, Any] = OrderedDict()
_df_cache_lock = threading.Lock()


def _df_cache_get(key: str) -> Any:
    with _df_cache_lock:
        if key in _df_cache:
            _df_cache.move_to_end(key)
            return _df_cache[key]
    return None


def _df_cache_put(key: str, value: tuple[Any, dict[str, Any]]) -> None:
    try:
        mb = float(value[0].memory_usage(deep=True).sum()) / (1024 * 1024)
    except Exception:  # noqa: BLE001
        mb = 0.0
    if mb > _DF_CACHE_MAX_MB:
        return  # 과대 DataFrame 은 캐시 제외 (워커 2.5GB 메모리 보호)
    with _df_cache_lock:
        _df_cache[key] = value
        _df_cache.move_to_end(key)
        while len(_df_cache) > _DF_CACHE_MAXSIZE:
            _df_cache.popitem(last=False)


class StoreNotConfiguredError(RuntimeError):
    """ADA_STORE_DIR 미설정 — 이 컨테이너에는 저장소가 연결되지 않았다."""


class LocalFileStore:
    """로컬 폴더 저장소. 싱글턴은 ``get_store()`` 사용."""

    def __init__(self, root: str | None = None) -> None:
        root = root or os.environ.get("ADA_STORE_DIR", "")
        if not root:
            raise StoreNotConfiguredError(
                "ADA_STORE_DIR 가 설정되지 않았습니다 — 이 컨테이너에는 파일 저장소가 연결되어 있지 않습니다."
            )
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    @staticmethod
    def object_key(path: str) -> str:
        """저장 경로 문자열 → 상대 키.

        새 형식은 상대 키 그대로. 예전 ``s3://<bucket>/<key>`` 형식은 접두 한 단계를 벗긴다.
        """
        if path.startswith("s3://"):
            parts = path.split("/", 3)  # ['s3:', '', '<bucket>', '<key>']
            return parts[3] if len(parts) >= 4 else ""
        return path

    def _path(self, key: str) -> Path:
        key = self.object_key(str(key)).lstrip("/")
        if not key:
            raise ValueError("빈 저장 키")
        p = (self.root / key).resolve()
        if p == self.root or not p.is_relative_to(self.root):
            raise ValueError(f"저장소 밖을 가리키는 키: {key!r}")
        return p

    def local_path(self, key: str) -> str:
        """키 → 실제 파일 경로(읽기 전용 용도)."""
        return str(self._path(key))

    def _atomic_write(self, dest: Path, writer: Any) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.parent / f"{_TMP_PREFIX}{uuid.uuid4().hex}-{dest.name}"
        try:
            writer(tmp)
            os.replace(tmp, dest)
        finally:
            if tmp.exists():
                tmp.unlink()

    # ------------------------------------------------------------------
    def upload_bytes(self, body: bytes, object_name: str, content_type: str = "application/octet-stream") -> str:
        dest = self._path(object_name)
        self._atomic_write(dest, lambda t: t.write_bytes(body))
        return self.object_key(object_name).lstrip("/")

    def upload_file(self, local_path: str, object_name: str) -> str:
        dest = self._path(object_name)
        self._atomic_write(dest, lambda t: shutil.copyfile(local_path, t))
        return self.object_key(object_name).lstrip("/")

    def download_bytes(self, object_name: str) -> bytes:
        return self._path(object_name).read_bytes()

    def size_of(self, object_name: str) -> int:
        """파일 크기(바이트). 없으면 0."""
        path = self._path(object_name)
        return path.stat().st_size if path.is_file() else 0

    def object_exists(self, object_name: str) -> bool:
        try:
            return self._path(object_name).is_file()
        except ValueError:
            return False

    def list_objects(self, prefix: str = "") -> list[str]:
        """prefix 로 시작하는 키 목록(정렬). 쓰는 중인 ``.tmp-`` 파일은 제외."""
        prefix = self.object_key(prefix).lstrip("/")
        base = self.root / prefix.rsplit("/", 1)[0] if "/" in prefix else self.root
        base = base.resolve()
        if not base.is_relative_to(self.root) or not base.is_dir():
            return []
        keys: list[str] = []
        for dirpath, _dirs, files in os.walk(base):
            for name in files:
                if name.startswith(_TMP_PREFIX):
                    continue
                key = (Path(dirpath) / name).relative_to(self.root).as_posix()
                if key.startswith(prefix):
                    keys.append(key)
        return sorted(keys)

    def stats(self) -> dict[str, dict[str, int]]:
        """최상위 폴더별 파일 수·바이트 (관리자 화면용)."""
        out: dict[str, dict[str, int]] = {}
        for dirpath, _dirs, files in os.walk(self.root):
            rel = Path(dirpath).relative_to(self.root)
            top = rel.parts[0] if rel.parts else "(root)"
            for name in files:
                if name.startswith((_TMP_PREFIX, ".")):
                    continue
                try:
                    size = (Path(dirpath) / name).stat().st_size
                except OSError:
                    continue
                d = out.setdefault(top, {"files": 0, "bytes": 0})
                d["files"] += 1
                d["bytes"] += size
        return out

    # ------------------------------------------------------------------
    def load_dataframe(self, object_name: str, fmt: str = "csv", *, sheet: str | None = None) -> Any:
        """표 파일 → DataFrame. 읽은 내역까지 필요하면 ``load_table``."""
        return self.load_table(object_name, fmt, sheet=sheet)[0]

    def load_table(self, object_name: str, fmt: str = "csv", *, sheet: str | None = None) -> tuple[Any, dict[str, Any]]:
        """표 파일 → (DataFrame, 읽은 내역).

        사용자가 올린 원본(``uploads/``)은 ``tools.table_reader`` 가 해석하고, 우리가 만든 중간 파일은
        저장한 그대로 읽는다. 동일 키 반복 로드는 프로세스 캐시에서 즉시 반환(같은 bytes → 같은 결과).
        """
        key = self.object_key(object_name).lstrip("/")
        cache_key = f"{key}|{fmt.lower()}|{sheet or ''}"
        cached = _df_cache_get(cache_key)
        if cached is not None:
            return cached
        body = self.download_bytes(object_name)
        if fmt.lower() == "parquet" and not key.startswith("uploads/"):
            import pandas as pd

            value = (pd.read_parquet(io.BytesIO(body)), {})
        else:
            from tools.table_reader import read_table

            value = read_table(body, fmt, sheet=sheet)
        _df_cache_put(cache_key, value)
        return value

    def save_dataframe(self, df: Any, object_name: str, fmt: str = "parquet") -> str:
        buf = io.BytesIO()
        if fmt == "parquet":
            df.to_parquet(buf, index=False)
        elif fmt == "csv":
            df.to_csv(buf, index=False)
        else:
            raise ValueError(f"Unknown format: {fmt}")
        return self.upload_bytes(buf.getvalue(), object_name)

    def save_model(self, model_obj: Any, object_name: str) -> str:
        import joblib

        dest = self._path(object_name)
        self._atomic_write(dest, lambda t: joblib.dump(model_obj, t))
        return self.object_key(object_name).lstrip("/")

    def save_artifact(self, local_path: str, artifact_type: str, job_id: str) -> str:
        name = Path(local_path).name
        return self.upload_file(local_path, f"{artifact_type}/{job_id}/{name}")


_singleton: LocalFileStore | None = None
_singleton_lock = threading.Lock()


def get_store() -> LocalFileStore:
    global _singleton  # noqa: PLW0603 — 프로세스 공용 싱글턴(잠금으로 보호)
    if _singleton is None:
        with _singleton_lock:
            if _singleton is None:
                _singleton = LocalFileStore()
    return _singleton


def _find_uploaded_key(file_id: str) -> str:
    keys = get_store().list_objects(prefix=f"uploads/{file_id}/")
    return keys[0] if keys else file_id  # 레거시: file_id 자체가 경로인 경우


def read_uploaded_file(file_id: str) -> tuple[bytes, str]:
    """사용자가 올린 원본 → (내용, 파일 이름)."""
    key = _find_uploaded_key(file_id)
    return get_store().download_bytes(key), Path(key).name


def load_raw_table(state: Any, sheet: str | None = None) -> tuple[Any, dict[str, Any]]:
    """사용자가 올린 원본 → (표, 읽은 내역)."""
    client = get_store()
    name = _find_uploaded_key(state.file_id)
    fmt = name.rsplit(".", 1)[-1].lower() if "." in name else "csv"
    df, info = client.load_table(name, fmt, sheet=sheet)
    return df, {**info, "bytes": client.size_of(name)}
