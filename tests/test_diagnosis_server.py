"""이 컴퓨터에서만 여는 1단계 화면 서버 — 다른 곳에서 온 요청과 엉뚱한 답을 받지 않는다."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from scripts import run_diagnosis_server as server
from tests.diagnosis_fakes import FakeAI, table

PORT = 8765
OURS = {"origin": f"http://127.0.0.1:{PORT}"}


@pytest.fixture
def page(tmp_path, monkeypatch):
    fake = FakeAI()
    monkeypatch.setattr(server.DataDiagnosisAgent, "_ask_model", lambda self, *a: fake(*a))
    desk = server.Desk(tmp_path, "2026-12-28")
    client = TestClient(server.make_app(desk, PORT), base_url=f"http://127.0.0.1:{PORT}")
    client.desk = desk
    yield client
    desk.stop_diagnosis()


def wait(page, done):
    """방금 한 행동의 처리가 끝난 뒤의 화면 값. 끝나기 전에 읽으면 답하기 전의 물음이 그대로 보인다."""
    until = time.monotonic() + 60  # 컴퓨터가 바빠도 기다린다
    while time.monotonic() < until:
        busy = page.desk.is_busy()
        state = page.get("/api/state").json()
        assert not state["error"], state["error"]
        if not busy and done(state):
            return state
        time.sleep(0.02)
    raise AssertionError("기다리던 상태가 되지 않는다")


def send(page, state):
    step = next(s["id"] for s in state["steps"] if s["status"] == "ask")
    answers = {a["id"]: {"how": "yes" if a["suggest"] is not None else "unknown"} for a in state["asks"]}
    seen = {a["id"]: a["mark"] for a in state["asks"]}
    return act(page, "answer", step=step, answers=answers, seen=seen)


def act(page, do, **more):
    return page.post("/api/action", json={"do": do, "at": time.time(), **more}, headers=OURS)


def mark(page, step, state="ok", **more):
    return page.post("/api/checks/mark", json={"step": step, "state": state, **more}, headers=OURS)


def pass_final_check(page, state):
    """주제 앞의 단계를 모두 '문제없음' 으로 확인하고 주제로 간다."""
    for step in state["review"]["steps"]:
        assert mark(page, step, seen=state["review"]["seen"][step]).status_code == 200
    assert act(page, "pass").status_code == 200


def open_table(page):
    body = table().to_csv(index=False).encode()
    return page.post("/api/open", files={"file": ("../../t.csv", body)}, headers=OURS)


def test_only_our_own_page_may_send(page):
    assert page.post("/api/action", json={}).status_code == 403
    assert (
        page.post("/api/open", files={"file": ("t.csv", b"a")}, headers={"origin": "http://evil.test"}).status_code
        == 403
    )
    assert page.get("/", headers={"host": "evil.test"}).status_code == 400
    assert "1단계 데이터 진단" in page.get("/").text


def test_answers_before_a_table_are_refused(page):
    assert act(page, "answer", step="file", answers={}).status_code == 409
    assert act(page, "redo", step="file").status_code == 409
    assert act(page, "again").status_code == 409


def test_only_the_shared_screen_files_are_served(page):
    assert "DiagnosisScreen" in page.get("/diagnosis_screen.js").text
    assert "FinalCheck" in page.get("/final_check.js").text
    assert page.get("/app.py").status_code == 404


def test_a_missing_answer_can_be_tried_again_on_the_page(page, monkeypatch):
    fake, down = FakeAI(), [True]

    async def ask(self, *a):
        if down[0]:
            raise ConnectionError("끊김")
        return await fake(*a)

    monkeypatch.setattr(server.DataDiagnosisAgent, "_ask_model", ask)
    assert open_table(page).status_code == 200
    state = wait(page, lambda s: s["stopped"])
    assert state["no_answer"] and not state["may_go_without"] and state["steps"][0]["status"] == "stop"
    assert act(page, "without").status_code == 200
    state = wait(page, lambda s: s["notice"])
    assert "다시 시도할 것이 없습니다" in state["notice"] and state["stopped"]  # 한 번은 다시 해 본 뒤에만 건너뛴다
    down[0] = False
    assert act(page, "again").status_code == 200
    assert not wait(page, lambda s: s["asks"] or s["finished"])["no_answer"]


def needs_person(state):
    return state["asks"] or state["finished"] or state["stopped"] or state["review"]["waiting"]


def test_whole_walk_over_the_page(page):
    assert open_table(page).status_code == 200
    state = wait(page, lambda s: s["steps"] and s["asks"])
    assert state["file"] == "t.csv"
    old = state
    for _ in range(40):
        if state["review"]["waiting"]:
            pass_final_check(page, state)
        else:
            assert send(page, state).status_code == 200
        state = wait(page, needs_person)
        if state["finished"]:
            break
    assert state["finished"] and all(s["status"] == "done" for s in state["steps"])
    done = state["steps"]
    send(page, old)  # 지난 창에서 늦게 온 답
    assert wait(page, lambda s: s["notice"])["steps"] == done
    assert act(page, "redo", step="target").status_code == 200
    again = wait(page, lambda s: s["asks"])
    assert again["asks"][0]["earlier"]["how"] == "yes" and again["replaced"] > 0


def test_a_meaning_can_be_corrected_on_the_page(page, monkeypatch):
    fake = FakeAI(first={})  # 표의 모양을 답하지 못해 첫 단계부터 묻는다
    monkeypatch.setattr(server.DataDiagnosisAgent, "_ask_model", lambda self, *a: fake(*a))
    assert open_table(page).status_code == 200
    state = wait(page, lambda s: s["steps"] and s["asks"])
    fix = {"column": "amount", "text": "물건값"}
    act(page, "fix", **fix)
    assert wait(page, lambda s: s["notice"])["asks"]  # 아직 뜻을 읽지 않았다
    for _ in range(40):
        pass_final_check(page, state) if state["review"]["waiting"] else send(page, state)
        state = wait(page, needs_person)
        if state["finished"]:
            break
    act(page, "fix", **{**fix, "column": "없는 열"})
    assert "확인해 주세요" in wait(page, lambda s: s["notice"])["notice"]
    assert page.post("/api/action", json={"do": "fix", **fix}).status_code == 403  # 다른 누리집에서 보낸 것
    assert act(page, "fix", **fix).status_code == 200

    def cards(s):
        at = next(x for x in s["steps"] if x["id"] == "meaning")
        drawn = [c for c in at.get("charts") or [] if c["title"].startswith("열마다")]
        return {c["name"]: c for c in drawn[0]["cards"]} if at["status"] == "done" and drawn else {}

    state = wait(page, lambda s: cards(s).get("amount", {}).get("say") == "물건값")
    assert cards(state)["amount"]["state"] == "ok"
