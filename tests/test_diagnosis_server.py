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
    yield TestClient(server.make_app(desk, PORT), base_url=f"http://127.0.0.1:{PORT}")
    desk.stop_diagnosis()


def wait(page, done):
    for _ in range(300):
        state = page.get("/api/state").json()
        assert not state["error"], state["error"]
        if done(state):
            return state
        time.sleep(0.05)
    raise AssertionError("기다리던 상태가 되지 않는다")


def send(page, state):
    step = next(s["id"] for s in state["steps"] if s["status"] == "ask")
    answers = {a["id"]: {"how": "yes" if a["suggest"] is not None else "unknown"} for a in state["asks"]}
    return page.post("/api/answer", json={"step": step, "answers": answers}, headers=OURS)


def open_table(page):
    body = table().to_csv(index=False).encode()
    return page.post("/api/open", files={"file": ("../../t.csv", body)}, headers=OURS)


def test_only_our_own_page_may_send(page):
    assert page.post("/api/answer", json={}).status_code == 403
    assert (
        page.post("/api/open", files={"file": ("t.csv", b"a")}, headers={"origin": "http://evil.test"}).status_code
        == 403
    )
    assert page.get("/", headers={"host": "evil.test"}).status_code == 400
    assert "1단계 데이터 진단" in page.get("/").text


def test_answers_before_a_table_are_refused(page):
    assert page.post("/api/answer", json={"step": "file", "answers": {}}, headers=OURS).status_code == 409
    assert page.post("/api/redo", json={"step": "file"}, headers=OURS).status_code == 409
    assert page.post("/api/again", json={}, headers=OURS).status_code == 409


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
    assert page.post("/api/again", json={"go_without": True}, headers=OURS).status_code == 409
    down[0] = False
    assert page.post("/api/again", json={}, headers=OURS).status_code == 200
    assert not wait(page, lambda s: s["asks"] or s["finished"])["no_answer"]


def test_whole_walk_over_the_page(page):
    assert open_table(page).status_code == 200
    state = wait(page, lambda s: s["steps"] and s["asks"])
    assert state["file"] == "t.csv"
    old = state
    for _ in range(40):
        assert send(page, state).status_code == 200
        state = wait(page, lambda s: s["asks"] or s["finished"] or s["stopped"])
        if state["finished"]:
            break
    assert state["finished"] and all(s["status"] == "done" for s in state["steps"])
    assert send(page, old).status_code == 409  # 지난 창에서 늦게 온 답
    assert page.post("/api/redo", json={"step": "target"}, headers=OURS).status_code == 200
    again = wait(page, lambda s: s["asks"])
    assert again["asks"][0]["earlier"]["how"] == "yes" and again["replaced"] > 0


def test_a_meaning_can_be_corrected_on_the_page(page, monkeypatch):
    fake = FakeAI(first={})  # 표의 모양을 답하지 못해 첫 단계부터 묻는다
    monkeypatch.setattr(server.DataDiagnosisAgent, "_ask_model", lambda self, *a: fake(*a))
    assert open_table(page).status_code == 200
    state = wait(page, lambda s: s["steps"] and s["asks"])
    fix = {"column": "amount", "text": "물건값"}
    assert page.post("/api/fix", json=fix, headers=OURS).status_code == 409  # 아직 뜻을 읽지 않았다
    for _ in range(40):
        send(page, state)
        state = wait(page, lambda s: s["asks"] or s["finished"] or s["stopped"])
        if state["finished"]:
            break
    assert page.post("/api/fix", json={**fix, "column": "없는 열"}, headers=OURS).status_code == 409
    assert page.post("/api/fix", json=fix).status_code == 403  # 다른 누리집에서 보낸 것
    assert page.post("/api/fix", json=fix, headers=OURS).status_code == 200

    def cards(s):
        at = next(x for x in s["steps"] if x["id"] == "meaning")
        drawn = [c for c in at.get("charts") or [] if c["title"].startswith("열마다")]
        return {c["name"]: c for c in drawn[0]["cards"]} if at["status"] == "done" and drawn else {}

    state = wait(page, lambda s: cards(s).get("amount", {}).get("say") == "물건값")
    assert cards(state)["amount"]["state"] == "ok"
