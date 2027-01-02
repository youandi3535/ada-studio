"""실행 한 번의 출입 관리 — 같은 답 두 번, 거듭 죽는 일, 그만두기, 답을 기다리는 작업."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from orchestrator import run_control as rc

JOB = "00000000-0000-0000-0000-0000000000c1"


class _Redis:
    def __init__(self):
        self.data: dict = {}

    def get(self, k):
        return self.data.get(k)

    def exists(self, k):
        return int(k in self.data)

    def set(self, k, v, nx=False, ex=None):
        if nx and k in self.data:
            return None
        self.data[k] = v.encode() if isinstance(v, str) else v
        return True

    def delete(self, *ks):
        for k in ks:
            self.data.pop(k, None)

    def incr(self, k):
        self.data[k] = int(self.data.get(k, 0)) + 1
        return self.data[k]

    def sadd(self, k, v):
        new = v not in self.data.setdefault(k, set())
        self.data[k].add(v)
        return int(new)

    def srem(self, k, v):
        self.data.get(k, set()).discard(v)

    def expire(self, *a):
        return True


def test_the_same_answer_is_used_once():
    r, turn = _Redis(), rc.new_turn()
    assert rc.take_turn(r, JOB, turn) and not rc.take_turn(r, JOB, turn)
    assert rc.take_turn(r, JOB, rc.new_turn()) and rc.take_turn(r, JOB, None)
    rc.give_back_turn(r, JOB, turn)
    assert rc.take_turn(r, JOB, turn)
    rc.forget_turns(r, JOB)
    assert rc.take_turn(r, JOB, turn)


def test_only_the_same_task_comes_back_in():
    r = _Redis()
    assert rc.enter(r, JOB, "a") and rc.enter(r, JOB, "a") and not rc.enter(r, JOB, "b")
    rc.leave(r, JOB, "b")
    assert not rc.enter(r, JOB, "b")
    rc.leave(r, JOB, "a")
    assert rc.enter(r, JOB, "b")


@pytest.fixture
def runner(monkeypatch):
    pytest.importorskip("celery")
    import orchestrator.runner as runner

    r, said = _Redis(), []

    async def failed(job_id, error, tb, source):
        said.append((source, error))

    monkeypatch.setattr(runner, "get_redis", lambda: r)
    monkeypatch.setattr("ada.core.job_progress.get_redis", lambda: r)  # api 가 쓰는 것
    monkeypatch.setattr(runner, "_finalize_failed", failed)
    monkeypatch.setattr(runner, "publish_progress", lambda *a, **k: said.append((k.get("pipeline_status"), a[2])))
    runner.test_redis, runner.test_said = r, said
    return runner


def test_a_task_that_keeps_killing_the_worker_stops(runner):
    assert runner._not_to_start(JOB, "t") is None and runner._not_to_start(JOB, "t") is None
    assert runner._not_to_start(JOB, "t")["status"] == "failed"
    assert runner.test_said[0] == ("runner_restarts", rc.DIED_TWICE)
    assert runner._not_to_start(JOB, "other") is None


def test_an_old_answer_delivered_again_does_not_undo_the_new_one(runner):
    new = rc.newest(runner.test_redis, JOB)
    assert runner._not_to_start(JOB, "old")["status"] == "skipped" and not runner.test_said
    assert runner._not_to_start(JOB, new) is None


def test_cancelled_before_it_starts(runner):
    rc.ask_to_cancel(runner.test_redis, JOB)
    assert runner._not_to_start(JOB, "t") == {"status": "cancelled"}


async def test_cancel_cuts_the_running_ai_call(monkeypatch):
    """모델이 답하는 중이어도 1~2초 안에 끊기고, 모델 쪽 연결도 닫힌다."""
    from ada.core.config import settings
    from agents.data_diagnosis.data_diagnosis_agent import DataDiagnosisAgent

    closed = asyncio.Event()

    async def slow_model(reader, writer):
        while await reader.read(4096):
            pass
        closed.set()
        writer.close()

    server = await asyncio.start_server(slow_model, "127.0.0.1", 0)
    monkeypatch.setattr(settings, "ollama_base_url", f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}")
    asked = iter([False, True, True])
    work = DataDiagnosisAgent()._call_llm_ollama(system_prompt="s", user_prompt="u")
    assert await asyncio.wait_for(rc.run_unless_cancelled(work, lambda: next(asked), every=0.1), 5) is None
    await asyncio.wait_for(closed.wait(), 2)
    server.close()


async def test_ai_answer_has_a_time_limit(monkeypatch):
    from ada.core.config import settings
    from agents.data_diagnosis import time_plan
    from agents.data_diagnosis.data_diagnosis_agent import DataDiagnosisAgent

    agent = DataDiagnosisAgent()
    assert agent._answer_limit_sec() == time_plan.ONE_ANSWER
    agent._clock = time_plan.Clock(used=900, wall=900)  # 이미 오래 걸렸어도 답을 기다리는 시간은 줄지 않는다
    assert agent._answer_limit_sec() == time_plan.ONE_ANSWER

    async def silent(reader, writer):
        await asyncio.sleep(5)

    server = await asyncio.start_server(silent, "127.0.0.1", 0)
    monkeypatch.setattr(settings, "ollama_base_url", f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}")
    monkeypatch.setattr(agent, "_answer_limit_sec", lambda: 0.2)
    with pytest.raises(httpx.TimeoutException):
        await agent._call_llm_ollama(system_prompt="s", user_prompt="u")
    server.close()


async def test_result_of_finished_work_is_returned():
    async def work():
        return {"status": "completed"}

    assert await rc.run_unless_cancelled(work(), lambda: False) == {"status": "completed"}


# ── API ────────────────────────────────────────────────────────
class _Job:
    def __init__(self, **kw):
        self.status, self.current_gate, self.error_message, self.updated_at = "running", "G1", None, None
        self.__dict__.update(kw)

    @property
    def is_terminal(self):
        return self.status in ("completed", "failed", "cancelled")


class _DB:
    def __init__(self, job):
        self.job = job

    async def scalar(self, *_):
        return self.job

    async def commit(self):
        pass


@pytest.fixture
def api(runner, monkeypatch):
    pytest.importorskip("fastapi")
    import api.routes.pipeline as routes

    sent = []
    monkeypatch.setattr(runner.resume_pipeline_task, "apply_async", lambda **kw: sent.append(kw["args"]))
    runner.test_redis.set(f"ada:full_state:{JOB}", "{}")
    return routes, sent, runner.test_redis


async def test_double_click_runs_once(api):
    from api.schemas.pipeline import PipelineResumeRequest

    routes, sent, _ = api
    job = _Job()
    req = PipelineResumeRequest(gate="G1", choice={"answers": {}}, turn="t1")
    assert (await routes.resume(JOB, req, _DB(job)))["queued"] is True
    assert job.current_gate is None and job.updated_at is not None
    assert (await routes.resume(JOB, req, _DB(job)))["queued"] is False
    assert len(sent) == 1


async def test_stage_one_answer_is_refused_while_it_is_still_running(api):
    """줄 세워 두면 한참 뒤에 지난 질문의 답으로 적용된다. 다른 단계의 선택은 앞 실행이 끝나기를 기다린다."""
    from fastapi import HTTPException

    from api.schemas.pipeline import PipelineResumeRequest

    routes, sent, r = api
    rc.enter(r, JOB, "running")
    with pytest.raises(HTTPException) as e:
        await routes.resume(JOB, PipelineResumeRequest(gate="G1", choice={"do": "again"}, turn="t1"), _DB(_Job()))
    assert e.value.status_code == 409 and not sent
    rc.leave(r, JOB, "running")
    job = _Job(status="failed", current_gate=None, error_message="멈춤")  # 멈춘 작업은 그 자리부터 잇는다
    again = PipelineResumeRequest(gate="G1", choice={"do": "continue"}, turn="t1")
    assert (await routes.resume(JOB, again, _DB(job)))["queued"] is True and job.error_message is None


async def test_old_completion_is_cleared_before_the_run_is_queued(api, runner, monkeypatch):
    """끝난 뒤 앞 단계로 돌아가 다시 고르면, 실행기가 바빠도 옛 완료 화면으로 튀지 않는다."""
    from api.schemas.pipeline import PipelineResumeRequest

    routes, sent, r = api
    screen, progress = f"ada:gate_data:{JOB}", f"ada:progress:{JOB}"
    req = PipelineResumeRequest(gate="G2", choice={}, turn="t1")
    r.set(screen, '{"pipeline_status": "completed"}')
    r.set(progress, '{"status": "completed"}')

    def broken(**kw):
        raise ConnectionError("no broker")

    with monkeypatch.context() as m:
        m.setattr(runner.resume_pipeline_task, "apply_async", broken)
        job = _Job(status="completed", current_gate=None)
        with pytest.raises(ConnectionError):
            await routes.resume(JOB, req, _DB(job))
        assert r.get(screen) and job.status == "completed"  # 맡기지 못했으면 보던 화면 그대로
    assert (await routes.resume(JOB, req, _DB(job)))["queued"] is True
    assert not r.get(screen) and not r.get(progress) and len(sent) == 1


def test_answer_is_not_thrown_away_while_a_dead_run_holds_the_lock(runner, monkeypatch):
    from celery.exceptions import Retry

    tries = []

    def retry(**kw):
        tries.append(kw)
        return Retry()

    monkeypatch.setattr(runner.resume_pipeline_task, "retry", retry)
    rc.enter(runner.test_redis, JOB, "dead")
    with pytest.raises(Retry):
        runner.resume_pipeline_task.run(JOB, {"gate": "G2", "choice": {}})
    assert tries[0]["countdown"] * tries[0]["max_retries"] > rc.HOLD_SEC


async def test_expired_and_cancelled_jobs_do_not_resume(api):
    from fastapi import HTTPException

    from api.schemas.pipeline import PipelineResumeRequest

    routes, sent, r = api
    req = PipelineResumeRequest(gate="G1", choice={}, turn="t1")
    job = _Job()
    assert (await routes.cancel(JOB, _DB(job)))["status"] == "cancelled" and rc.is_cancelled(r, JOB)
    with pytest.raises(HTTPException) as e:
        await routes.resume(JOB, req, _DB(job))
    assert e.value.status_code == 409
    r.delete(f"ada:full_state:{JOB}")
    with pytest.raises(HTTPException) as e:
        await routes.resume(JOB, req, _DB(_Job()))
    assert e.value.status_code == 410 and not sent


def test_the_waiting_screen_carries_a_new_turn_each_time(runner):
    turns = set()
    for _ in range(2):
        runner._save_gate_data(JOB, {"current_gate": "G1"})
        turns.add(json.loads(runner.test_redis.get(f"ada:gate_data:{JOB}"))["turn"])
    assert len(turns) == 2


@pytest.mark.parametrize(("inside", "say"), [("EncryptedPackage", "암호"), ("Workbook", ".xls")])
async def test_excel_that_cannot_be_opened_says_why(inside, say):
    import io

    pytest.importorskip("fastapi")
    from fastapi import HTTPException, UploadFile

    from api.routes.upload import upload_file

    body = b"\xd0\xcf\x11\xe0" + b"\0" * 600 + inside.encode("utf-16-le")
    with pytest.raises(HTTPException) as e:
        await upload_file(UploadFile(io.BytesIO(body), filename="sales.xlsx"), _DB(None))
    assert e.value.status_code == 422 and say in e.value.detail
