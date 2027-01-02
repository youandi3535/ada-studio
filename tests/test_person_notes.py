"""분석하는 동안 사람이 적어 준 글 — 개인정보를 가려 남기고, 남기지 못하면 그렇다고 알리는지."""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from api.routes.pipeline import tell_about_data
from api.schemas.pipeline import PersonNotesRequest
from tools.person_notes import MAX_NOTE, PersonNotes, clean_note, load_notes, read_notes, save_notes


@pytest.fixture
def redis(monkeypatch):
    kept = {}
    store = SimpleNamespace(
        get=kept.get, set=lambda key, value, **_: kept.update({key: value}), delete=lambda key: kept.pop(key, None)
    )
    monkeypatch.setattr("tools.person_notes.get_redis", lambda: store)
    monkeypatch.setattr("ada.core.job_progress.get_redis", lambda: store)  # api 가 쓰는 것
    return store


def test_notes_are_cleaned_before_they_are_kept(redis):
    said = save_notes(redis, "j", "고객 자료\n전화 010-1234-5678 \ud800로 연락", "가" * 900)
    kept = redis.get("ada:person_notes:j")
    assert "010-1234" not in kept and "\\n" not in kept and len(said.goal) == MAX_NOTE
    assert load_notes("j") == said and said.version > 1_700_000_000_000
    assert clean_note(None) == "" and read_notes("이상한 값") == PersonNotes()
    assert read_notes({"about": 3, "goal": "x", "version": "어제"}) == PersonNotes(goal="x")


def test_no_redis_means_no_notes(monkeypatch):
    def off():
        raise ConnectionError

    monkeypatch.setattr("tools.person_notes.get_redis", off)
    assert load_notes("j") == PersonNotes()


class _Database:
    found = None

    async def scalar(self, _):
        return self.found

    async def flush(self):
        pass


async def test_api_saves_the_notes_and_says_so_when_it_cannot(redis, monkeypatch):
    job, job_id, database = SimpleNamespace(user_question=None), str(uuid.uuid4()), _Database()
    database.found = job
    sent = PersonNotesRequest(about="배 승객 명단", goal="누가 살았는지")
    answer = await tell_about_data(job_id, sent, database)
    assert load_notes(job_id).version == answer["version"] and load_notes(job_id).about == "배 승객 명단"
    assert "누가 살았는지" in job.user_question
    await tell_about_data(job_id, PersonNotesRequest(), database)  # 둘 다 '없음'
    assert load_notes(job_id).text == "" and "누가 살았는지" in job.user_question

    def down(*_, **__):
        raise ConnectionError

    monkeypatch.setattr(redis, "set", down)
    with pytest.raises(HTTPException) as lost:
        await tell_about_data(job_id, sent, database)
    assert lost.value.status_code == 503
    database.found = None
    with pytest.raises(HTTPException) as missing:
        await tell_about_data(job_id, sent, database)
    assert missing.value.status_code == 404
