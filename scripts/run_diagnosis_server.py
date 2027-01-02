"""1단계를 혼자 돌려 보는 작은 서버 — 이 컴퓨터(127.0.0.1)에서만 열린다. 도커·Redis·DB 없이 화면까지 확인할 때 쓴다.

    python scripts/run_diagnosis_server.py [표 파일] [--port 8765] [--records 기록 폴더]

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
from fastapi import FastAPI, Request, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from starlette.middleware.trustedhost import TrustedHostMiddleware  # noqa: E402

from ada.core.config import settings  # noqa: E402
from ada.core.substep_records import FolderStore, SubstepRecords  # noqa: E402
from agents.data_diagnosis.data_diagnosis_agent import DataDiagnosisAgent  # noqa: E402
from agents.data_diagnosis.substep_runner import SubstepRunner, build_screen_view
from agents.data_diagnosis.substep_tasks import TASKS
from agents.data_diagnosis.substep_work import WrongAnswerError

PAGE = ROOT / "frontend" / "step_diagnosis.html"
LARGEST = 200 * 1024 * 1024


class Desk:
    """진단 하나를 따로 도는 줄(thread)에서 처리한다 — 계산하는 동안에도 화면이 멈추지 않게."""

    def __init__(self, records: Path, today: str) -> None:
        self.records, self.today = records, today
        self.runner: SubstepRunner | None = None
        self.error = ""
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

    def start_diagnosis(self) -> None:
        self.error = ""
        self._job = asyncio.run_coroutine_threadsafe(self._run_until_blocked(self.runner), self.loop)

    async def _run_until_blocked(self, runner: SubstepRunner) -> None:
        try:
            await runner.run_until_blocked()
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 — 화면에 그대로 알린다
            import traceback

            traceback.print_exc()
            self.error = f"처리하다 오류가 났습니다: {type(e).__name__}"
            runner.notify_change()

    def stop_diagnosis(self) -> None:
        if self._job and not self._job.done():
            self._job.cancel()

    def wait_for_answer(self, coroutine: Any) -> Any:
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop).result(timeout=150)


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
    async def wrong(_: Request, e: WrongAnswerError) -> JSONResponse:
        return JSONResponse({"error": str(e)}, 409)

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(PAGE, headers={"Cache-Control": "no-store"})

    @app.get("/api/state")
    def state() -> dict[str, Any]:
        return {**(build_screen_view(desk.runner) if desk.runner else {"steps": []}), "error": desk.error}

    @app.post("/api/open")
    def open_file(file: UploadFile, goal: str = "") -> dict[str, Any]:
        body = file.file.read(LARGEST + 1)
        if len(body) > LARGEST:
            raise WrongAnswerError("파일이 너무 큽니다.")
        desk.open_table(body, Path(file.filename or "표.csv").name, goal.strip()[:300])
        return {"ok": True}

    @app.post("/api/answer")
    def answer(said: dict[str, Any]) -> dict[str, Any]:
        if desk.runner is None:
            raise WrongAnswerError("먼저 표를 열어 주세요.")
        desk.runner.accept_answers(str(said.get("step")), said.get("answers") or {})
        desk.start_diagnosis()
        return {"ok": True}

    @app.post("/api/redo")
    def redo(said: dict[str, Any]) -> dict[str, Any]:
        if desk.runner is None or said.get("step") not in {s["step"] for s in desk.runner.records.done} | (
            {desk.runner.now.spec["id"]} if desk.runner.now else set()
        ):
            raise WrongAnswerError("아직 하지 않은 단계입니다.")
        desk.stop_diagnosis()
        desk.runner.go_back(said["step"])
        desk.start_diagnosis()
        return {"ok": True}

    @app.post("/api/again")
    def again(said: dict[str, Any]) -> dict[str, Any]:
        """AI 의 답을 받지 못해 멈춘 자리에서 다시 시도한다."""
        if desk.runner is None:
            raise WrongAnswerError("먼저 표를 열어 주세요.")
        desk.runner.try_again(go_without=bool(said.get("go_without")))
        desk.start_diagnosis()
        return {"ok": True}

    @app.post("/api/fix")
    def fix(said: dict[str, Any]) -> dict[str, Any]:
        if desk.runner is None or desk.runner.busy:
            raise WrongAnswerError("지금은 고칠 수 없습니다. 보고 있는 단계가 끝난 뒤에 눌러 주세요.")
        desk.stop_diagnosis()
        desk.runner.correct_by_person(str(said.get("column") or ""), str(said.get("text") or ""))
        desk.start_diagnosis()
        return {"ok": True}

    @app.post("/api/read")
    def read_words(said: dict[str, Any]) -> dict[str, Any]:
        if desk.runner is None:
            raise WrongAnswerError("먼저 표를 열어 주세요.")
        return desk.wait_for_answer(desk.runner.read_words(str(said.get("id")), str(said.get("text") or "")))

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
