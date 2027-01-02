"""1단계를 혼자 돌려 보는 작은 서버 — 이 컴퓨터(127.0.0.1)에서만 열린다. 도커·Redis·DB 없이 화면까지 확인할 때 쓴다.

    python scripts/run_diagnosis_server.py [표 파일] [--port 8765] [--records 기록 폴더]

사람의 행동은 서비스와 똑같이 ``diagnosis_session.run_with_action`` 으로 적용한다 — 여기서 본 대로 서비스에서도 돈다.
기록 폴더를 그대로 두고 같은 파일로 다시 켜면 멈춘 곳부터 이어 간다.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
import sys
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("REDIS_URL", "redis://127.0.0.1:1/0")  # 화면 표시는 이 서버가 한다 — 다른 Redis 에 붙지 않게

import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from starlette.middleware.trustedhost import TrustedHostMiddleware  # noqa: E402

from ada.core.config import settings  # noqa: E402
from ada.core.substep_records import FolderStore, SubstepRecords  # noqa: E402
from agents.data_diagnosis.data_diagnosis_agent import DataDiagnosisAgent  # noqa: E402
from agents.data_diagnosis.diagnosis_session import read_action, run_with_action
from agents.data_diagnosis.substep_review import WrongCheckError, describe_review, mark_step
from agents.data_diagnosis.substep_runner import SubstepRunner, build_screen_view
from agents.data_diagnosis.substep_tasks import TASKS
from agents.data_diagnosis.substep_work import WrongAnswerError

PAGE = ROOT / "frontend" / "step_diagnosis.html"
SHARED = (
    "diagnosis_screen.css",
    "diagnosis_screen.js",
    "final_check.css",
    "final_check.js",
)  # 앱(app.py)과 함께 쓰는 화면
LARGEST = 200 * 1024 * 1024


class Desk:
    """진단 하나를 따로 도는 줄(thread)에서 처리한다 — 계산하는 동안에도 화면이 멈추지 않게."""

    def __init__(self, records: Path, today: str) -> None:
        self.records, self.today = records, today
        self.runner: SubstepRunner | None = None
        self.error = self.notice = ""
        self._job: Any = None
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()

    def open_table(self, body: bytes, name: str, goal: str) -> None:
        self.stop_diagnosis()
        job = hashlib.sha256(body + name.encode() + goal.encode()).hexdigest()[:16]
        self.runner = SubstepRunner(
            DataDiagnosisAgent(), SubstepRecords(FolderStore(self.records), job), body, name, TASKS,
            goal=goal, today=self.today,
        )  # fmt: skip
        self.start_diagnosis()

    def start_diagnosis(self, action: dict[str, Any] | None = None) -> None:
        self.error = self.notice = ""
        self._job = asyncio.run_coroutine_threadsafe(self._run_until_blocked(self.runner, action), self.loop)

    async def _run_until_blocked(self, runner: SubstepRunner, action: dict[str, Any] | None) -> None:
        try:
            self.notice = await run_with_action(runner, action)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 — 화면에 그대로 알린다
            import traceback

            traceback.print_exc()
            self.error = f"처리하다 오류가 났습니다: {type(e).__name__}"
        runner.notify_change()

    def take_action(self, said: dict[str, Any]) -> None:
        """화면에서 한 행동 하나. 보고 있는 중이면 되돌리기만 받는다(하던 일을 멈추고 돌아간다)."""
        action = read_action(said)
        if self.runner is None:
            raise WrongAnswerError("먼저 표를 열어 주세요.")
        if action is None:
            raise WrongAnswerError("알 수 없는 행동입니다.")
        if self.is_busy():
            if action["do"] != "redo":
                raise WrongAnswerError("지금은 받을 수 없습니다. 보고 있는 것이 끝난 뒤에 눌러 주세요.")
            self.stop_diagnosis()
        self.start_diagnosis(action)

    def is_busy(self) -> bool:
        """보고 있는 중인가. 이때는 되돌리기만 받는다."""
        return self._job is not None and not self._job.done()

    def mark_check(self, said: dict[str, Any]) -> dict[str, Any]:
        """단계 하나의 확인. 진단이 도는 동안에도 받는다."""
        if self.runner is None:
            raise WrongCheckError("먼저 표를 열어 주세요.")
        texts = [str(said.get(k) or "") for k in ("step", "state", "note", "seen")]
        mark_step(self.runner.records, *texts)
        return describe_review(self.runner.records)

    def stop_diagnosis(self) -> None:
        if self.is_busy():
            self._job.cancel()


def make_app(desk: Desk, port: int) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    ours = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}

    @app.middleware("http")
    async def only_our_page(request: Request, go: Any) -> Any:
        if (
            request.method != "GET" and request.headers.get("origin") not in ours
        ):  # 다른 누리집이 답을 대신 보내지 못하게
            return JSONResponse({"error": "이 화면에서 보낸 것이 아닙니다."}, 403)
        return await go(request)

    @app.exception_handler(WrongAnswerError)
    @app.exception_handler(WrongCheckError)
    async def wrong(_: Request, e: ValueError) -> JSONResponse:
        return JSONResponse({"error": str(e)}, 409)

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(PAGE, headers={"Cache-Control": "no-store"})

    @app.get("/{name}")
    def shared(name: str) -> FileResponse:
        if name not in SHARED:
            raise HTTPException(404)
        return FileResponse(PAGE.parent / name, headers={"Cache-Control": "no-store"})

    @app.get("/api/state")
    def state() -> dict[str, Any]:
        view = build_screen_view(desk.runner) if desk.runner else {"steps": []}
        return {**view, "error": desk.error, "notice": desk.notice}

    @app.post("/api/open")
    def open_file(file: UploadFile, goal: str = "") -> dict[str, Any]:
        body = file.file.read(LARGEST + 1)
        if len(body) > LARGEST:
            raise WrongAnswerError("파일이 너무 큽니다.")
        desk.open_table(body, Path(file.filename or "표.csv").name, goal.strip()[:300])
        return {"ok": True}

    @app.post("/api/action")
    def take_action(said: dict[str, Any]) -> dict[str, Any]:
        desk.take_action(said)
        return {"ok": True}

    @app.post("/api/checks/mark")
    def mark_check(said: dict[str, Any]) -> dict[str, Any]:
        return desk.mark_check(said)

    return app


def use_local_model(model: str) -> None:
    settings.ollama_base_url = "http://127.0.0.1:11434"
    settings.ollama_model_analysis = model
    settings.use_ollama_for_analysis = True
    settings.ollama_think = False


def run_server() -> None:
    from datetime import date

    p = argparse.ArgumentParser()
    p.add_argument("table", nargs="?")
    p.add_argument("--goal", default="")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--records", default=str(ROOT / ".step_records"))
    p.add_argument("--model", default="gemma4:12b")
    p.add_argument("--today", default=date.today().isoformat())
    a = p.parse_args()
    use_local_model(a.model)
    desk = Desk(Path(a.records), a.today)
    if a.table:
        desk.open_table(Path(a.table).read_bytes(), Path(a.table).name, a.goal)
    uvicorn.run(make_app(desk, a.port), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    run_server()
