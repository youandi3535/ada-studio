"""한 단계 안의 세부 단계 기록 — 과정과 결과를 하나씩 남기고, 다음 세부 단계가 앞의 것을 모두 받는다.

- ``steps/{job}/{번호}-{id}/{digest16}.json`` : 바꾸지 않는 기록. 받은 앞 기록들의 지문(based_on)을 함께 적는다.
- ``steps/{job}/PROGRESS.json`` : 지금 쓰는 기록들의 차례(done), 사람의 답을 기다리는 자리(waiting),
  앞 단계로 돌아가도 남는 것(kept). 한 파일이라 한 번에 바뀐다 — 쓰다 끊겨도 셋이 서로 어긋나지 않는다.
- ``steps/{job}/CHECKS.json`` : 사람이 단계마다 한 확인. 진단이 도는 동안 화면 쪽이 적으므로 따로 둔다.

앞 단계의 답을 고치면 그 단계부터 done 에서 빠진다. 파일은 지우지 않아 이력으로 남는다.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from ada.core.stage_records import StageChainError, digest_of

SCHEMA = "ada.step_record/v1"


class RecordStore(Protocol):
    def upload_bytes(self, data: bytes, key: str, content_type: str = ...) -> Any: ...
    def download_bytes(self, key: str) -> bytes: ...
    def object_exists(self, key: str) -> bool: ...


class FolderStore:
    """폴더 하나를 파일 저장소처럼 쓴다(혼자 돌려 볼 때). 쓰다 끊겨도 반쪽 파일이 남지 않게 바꿔 끼운다."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()

    def _resolve_path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"저장소 밖의 경로입니다: {key}")
        return path

    def upload_bytes(self, data: bytes, key: str, content_type: str = "") -> None:
        path = self._resolve_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(dir=path.parent)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(temp, path)

    def download_bytes(self, key: str) -> bytes:
        return self._resolve_path(key).read_bytes()

    def object_exists(self, key: str) -> bool:
        return self._resolve_path(key).is_file()


class SubstepRecords:
    """작업 하나의 세부 단계 기록. 쓰지 못하면 조용히 넘어가지 않고 오류를 올린다 — 기록이 곧 다음 단계의 입력이다."""

    def __init__(self, store: RecordStore, job_id: str) -> None:
        if not re.fullmatch(r"[\w-]{1,64}", job_id):
            raise ValueError("작업 번호에 쓸 수 없는 글자가 있습니다.")
        self._store, self._base = store, f"steps/{job_id}"
        saved = self._load_json("PROGRESS.json")
        self.done: list[dict[str, Any]] = self._load_records(saved.get("done") or [])
        self.waiting: dict[str, Any] | None = saved.get("waiting")
        # 되돌아가도 남는 것 — 시작한 날, 목적, 마지막으로 적용한 행동, 읽은 글, 아직 적용하지 않은 수정(corrections)
        self.kept: dict[str, Any] = saved.get("kept") or {}

    def add_record(self, step_id: str, name: str, body: dict[str, Any]) -> dict[str, Any]:
        """끝난 세부 단계를 더한다. ``save_progress`` 를 불러야 지금 쓰는 기록이 된다."""
        body = json.loads(_format_as_json(body))  # 저장한 모양과 메모리의 모양이 늘 같게
        envelope = {
            "schema": SCHEMA, "no": len(self.done) + 1, "step": step_id, "name": name,
            "at": datetime.now(timezone.utc).isoformat(),
            "based_on": [e["digest"] for e in self.done], "digest": digest_of(body), "body": body,
        }  # fmt: skip
        self._write_json(self._make_key(envelope), envelope)
        self.done = [*self.done, envelope]
        return envelope

    def back_to(self, step_id: str) -> list[dict[str, Any]]:
        """이 단계부터 다시 한다. 빠진 기록을 돌려준다(파일은 남는다). ``save_progress`` 를 불러야 적힌다."""
        at = next((i for i, e in enumerate(self.done) if e["step"] == step_id), len(self.done))
        dropped, self.done = self.done[at:], self.done[:at]
        return dropped

    def save_progress(self, waiting: dict[str, Any] | None) -> None:
        """끝난 기록의 차례와 기다리는 자리와 남길 것을 한 번에 적는다."""
        self.waiting = waiting
        done = [{"key": self._make_key(e), "digest": e["digest"]} for e in self.done]
        self._write_json(f"{self._base}/PROGRESS.json", {"done": done, "waiting": waiting, "kept": self.kept})

    def save_checks(self, checks: dict[str, Any]) -> None:
        self._write_json(f"{self._base}/CHECKS.json", checks)

    def load_checks(self) -> dict[str, Any]:
        """늘 저장소에서 새로 읽는다 — 적는 프로그램이 다르다."""
        return self._load_json("CHECKS.json")

    def make_fingerprint(self) -> str:
        """지금 쓰는 기록 전체의 지문."""
        return digest_of([e["digest"] for e in self.done])[:16]

    # ------------------------------------------------------------------
    def _make_key(self, e: dict[str, Any]) -> str:
        stamp = digest_of([e["based_on"], e["digest"]])  # 같은 내용이라도 받은 앞 기록이 다르면 다른 기록이다
        return f"{self._base}/{e['no']:02d}-{e['step']}/{stamp[:16]}.json"

    def _write_json(self, key: str, value: Any) -> None:
        self._store.upload_bytes(_format_as_json(value).encode("utf-8"), key, "application/json")

    def _load_json(self, name: str) -> dict[str, Any]:
        key = f"{self._base}/{name}"
        return json.loads(self._store.download_bytes(key)) if self._store.object_exists(key) else {}

    def _load_records(self, done: list[dict[str, str]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for at in done:
            e = json.loads(self._store.download_bytes(at["key"]))
            if digest_of(e["body"]) != e["digest"] or e["digest"] != at["digest"]:
                raise StageChainError(f"'{e['name']}' 기록의 내용이 지문과 다릅니다(깨진 기록).")
            if e["based_on"] != [x["digest"] for x in out]:
                raise StageChainError(f"'{e['name']}' 기록이 받은 앞 기록이 지금과 다릅니다.")
            out.append(e)
        return out


def _format_as_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=_convert_plain_value, allow_nan=False)


def _convert_plain_value(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (set, frozenset, tuple)):
        return sorted(value, key=str) if isinstance(value, (set, frozenset)) else list(value)
    return str(value)
