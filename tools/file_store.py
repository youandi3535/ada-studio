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
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

_TMP_PREFIX = ".tmp-"


def _looks_decoded_ok(df: Any) -> bool:
    """디코딩 검증 — 컬럼명에 한글이 복원됐거나 mojibake 흔적이 없으면 True.

    mojibake(예: '구분별' → '±¸ºÐº°') 는 CP949/EUC-KR 바이트를 latin 계열로
    잘못 디코딩했을 때 Latin-1 Supplement(U+00A0~U+00FF) 문자가 다수 나타난다.
    """
    try:
        text = " ".join(map(str, df.columns))
    except Exception:  # noqa: BLE001
        return True
    if not text:
        return True
    # 한글(가~힣)이 하나라도 있으면 정상 디코딩으로 판단
    if any("가" <= ch <= "힣" for ch in text):
        return True
    # Latin-1 Supplement(mojibake 흔적) 비율이 높으면 깨진 것으로 판단
    suspicious = sum(1 for ch in text if " " <= ch <= "ÿ")
    return suspicious < max(2, int(len(text) * 0.2))


def _read_csv_robust(body: bytes) -> Any:
    """한국어 CSV 강건 로딩 — utf-8 → cp949/euc-kr 검증 → chardet 보조.

    chardet 이 한국어 CP949/EUC-KR 을 latin 계열(Windows-1252/
    ISO-8859)로 오판하면 read_csv 가 에러 없이 mojibake 로 읽어 이후 컬럼 의미
    분석이 전부 깨진다. utf-8 실패 시 cp949/euc-kr 을 우선 시도하고 한글 복원을
    검증한 뒤 채택한다.
    """
    import pandas as pd  # noqa: WPS433

    # 1) BOM 포함 utf-8 우선 (정상 utf-8 CSV)
    for enc in ("utf-8-sig", "utf-8"):
        try:
            return pd.read_csv(io.BytesIO(body), encoding=enc)
        except UnicodeDecodeError:
            continue

    # 2) utf-8 실패 = 한국어 인코딩 가능성 높음 → cp949/euc-kr 명시 시도 + 검증
    for enc in ("cp949", "euc-kr"):
        try:
            df = pd.read_csv(io.BytesIO(body), encoding=enc)
        except Exception:  # noqa: BLE001
            continue
        if _looks_decoded_ok(df):
            return df

    # 3) chardet 보조 — 단, latin 계열 오판은 cp949 로 대체
    try:
        import chardet  # noqa: WPS433

        det = chardet.detect(body[:65536]) or {}
        enc = (det.get("encoding") or "").lower()
        if not enc or enc.startswith(("iso-8859", "windows-125", "latin")):
            enc = "cp949"
        return pd.read_csv(io.BytesIO(body), encoding=enc)
    except Exception:  # noqa: BLE001
        # 4) 최후 — cp949 강제
        return pd.read_csv(io.BytesIO(body), encoding="cp949")


# 단계 간 동일 object 반복 로드 제거용 프로세스 로컬 캐시.
#   G4~G5 에서 tuner·training·eval·explainability 가 같은 parquet/csv 를 매번
#   재다운로드·재디코딩하던 낭비 제거. key=object|fmt — 같은 object=같은 bytes=
#   같은 DataFrame 이므로 결과는 비트 동일(무손실). maxsize·MB 상한으로 워커 메모리 보호.
#   주의: 반환 DataFrame 은 read-only 사용 (호출부는 select_dtypes/drop 등 새 객체 생성).
_DF_CACHE_MAXSIZE = 2
_DF_CACHE_MAX_MB = 600.0
_df_cache: "OrderedDict[str, Any]" = OrderedDict()
_df_cache_lock = threading.Lock()


def _df_cache_get(key: str) -> Any:
    with _df_cache_lock:
        if key in _df_cache:
            _df_cache.move_to_end(key)
            return _df_cache[key]
    return None


def _df_cache_put(key: str, df: Any) -> None:
    try:
        mb = float(df.memory_usage(deep=True).sum()) / (1024 * 1024)
    except Exception:  # noqa: BLE001
        mb = 0.0
    if mb > _DF_CACHE_MAX_MB:
        return  # 과대 DataFrame 은 캐시 제외 (워커 2.5GB 메모리 보호)
    with _df_cache_lock:
        _df_cache[key] = df
        _df_cache.move_to_end(key)
        while len(_df_cache) > _DF_CACHE_MAXSIZE:
            _df_cache.popitem(last=False)


class StoreNotConfiguredError(RuntimeError):
    """ADA_STORE_DIR 미설정 — 이 컨테이너에는 저장소가 연결되지 않았다."""


class LocalFileStore:
    """로컬 폴더 저장소. 싱글턴은 ``get_store()`` 사용."""

    def __init__(self, root: Optional[str] = None) -> None:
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
    def load_dataframe(self, object_name: str, fmt: str = "csv") -> Any:
        """csv/parquet/xlsx/json/zip 자동 핸들링.

        동일 키 반복 로드는 프로세스 캐시에서 즉시 반환(같은 bytes → 같은 DataFrame).
        """
        cache_key = f"{self.object_key(object_name)}|{fmt.lower()}"
        cached = _df_cache_get(cache_key)
        if cached is not None:
            return cached
        df = self._load_dataframe_uncached(object_name, fmt)
        _df_cache_put(cache_key, df)
        return df

    def _load_dataframe_uncached(self, object_name: str, fmt: str = "csv") -> Any:
        import pandas as pd  # noqa: WPS433

        body = self.download_bytes(object_name)
        buf = io.BytesIO(body)
        fmt = fmt.lower()
        if fmt in ("csv", "txt"):
            return _read_csv_robust(body)
        if fmt == "parquet":
            return pd.read_parquet(buf)
        if fmt in ("xlsx", "xls"):
            return pd.read_excel(buf)
        if fmt == "json":
            return pd.read_json(buf)
        if fmt == "zip":
            with zipfile.ZipFile(buf) as zf:
                csvs = [n for n in zf.namelist() if n.lower().endswith(".csv")]
                if not csvs:
                    raise ValueError("ZIP 내부에 CSV 가 없습니다.")
                with zf.open(csvs[0]) as f:
                    return pd.read_csv(f)
        raise ValueError(f"Unknown format: {fmt}")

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
        import joblib  # noqa: WPS433

        dest = self._path(object_name)
        self._atomic_write(dest, lambda t: joblib.dump(model_obj, t))
        return self.object_key(object_name).lstrip("/")

    def save_artifact(self, local_path: str, artifact_type: str, job_id: str) -> str:
        name = Path(local_path).name
        return self.upload_file(local_path, f"{artifact_type}/{job_id}/{name}")


_singleton: Optional[LocalFileStore] = None
_singleton_lock = threading.Lock()


def get_store() -> LocalFileStore:
    global _singleton
    if _singleton is None:
        with _singleton_lock:
            if _singleton is None:
                _singleton = LocalFileStore()
    return _singleton
