"""분석하는 동안 사람이 적어 준 글 — 어떤 자료인지, 무엇을 알고 싶은지.

분석은 이미 돌고 있으므로 글은 Redis 에 적어 두고, 1단계가 확인 지점마다 읽어 간다.
``version`` 은 적은 시각이다. 화면은 진단 결과에 적힌 번호와 견주어, 늦게 적은 글이 반영됐는지 안다.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from typing import Any

from ada.core.job_progress import get_redis
from ada.core.logger import get_logger
from ada.security.pii_masking import mask_text, redact

log = get_logger(__name__)

MAX_NOTE = 500  # 질문 하나에 적는 글자 수
KEEP_SECONDS = 86_400
GOAL_LABEL = "알고 싶은 것:"  # 글에 이 말이 있으면 사람이 목적을 적은 것이다
# 사용자 의도 — 고정 보기라 AI 없이 받는다. {열쇠: (AI 에게 보일 이름, {값: 보기})}
INTENTS: dict[str, tuple[str, dict[str, str]]] = {
    "when": ("예측하는 때", {
        "before": "결과가 생기기 전에 미리 (예: 해지하기 전·고장 나기 전)",
        "at_record": "기록이 들어오는 그때 바로 (예: 신청이 들어온 순간)",
        "explain": "예측보다, 다 모인 자료로 무엇이 영향을 줬는지 설명하려고",
    }),
    "horizon": ("얼마나 앞을 예측하나", {
        "now": "지금 상태 (앞날이 아님)", "days": "며칠 안", "months": "몇 달 안", "year": "1년 넘게",
    }),
    "success": ("성공의 기준", {
        "catch": "해당하는 것을 놓치지 않기 (헛짚어도 괜찮음)",
        "precise": "맞다고 한 것이 정확하기 (조금 놓쳐도 괜찮음)",
        "balanced": "전체를 고르게 맞히기",
        "explain": "무엇이 결과에 영향을 주는지 알기",
    }),
}  # fmt: skip


@dataclass(frozen=True)
class PersonNotes:
    """about: 어떤 자료인지. goal: 이 자료로 알고 싶은 것. 적지 않았으면 빈 글이다."""

    about: str = ""
    goal: str = ""
    version: int = 0
    when: str = ""  # INTENTS 의 값. 고르지 않았으면 빈 글
    horizon: str = ""
    success: str = ""

    @property
    def intent(self) -> dict[str, str]:
        """고른 의도만 {열쇠: 값}."""
        written = asdict(self)
        return {k: written[k] for k in INTENTS if written[k]}

    @property
    def text(self) -> str:
        """AI 에게 보일 글. 아무것도 적지 않았으면 빈 글."""
        parts = [
            f"어떤 자료인지: {self.about}" if self.about else "",
            f"{GOAL_LABEL} {self.goal}" if self.goal else "",
            *(f"{INTENTS[k][0]}: {INTENTS[k][1][v]}" for k, v in self.intent.items()),
        ]
        return " / ".join(p for p in parts if p)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def read_notes(saved: Any) -> PersonNotes:
    """저장해 둔 모양에서 되살린다. 모양이 다르면 적지 않은 것으로 본다."""
    if not isinstance(saved, dict):
        return PersonNotes()
    version = saved.get("version")
    return PersonNotes(
        clean_note(saved.get("about")),
        clean_note(saved.get("goal")),
        version if isinstance(version, int) else 0,
        **clean_intent(saved),
    )


def clean_intent(saved: Any) -> dict[str, str]:
    """보기에 있는 의도만 남긴다."""
    saved = saved if isinstance(saved, dict) else {}
    return {k: v for k, (_, options) in INTENTS.items() if (v := saved.get(k)) in options}


def clean_note(text: Any) -> str:
    """한 줄로 다듬고 개인정보를 가린다."""
    line = re.sub(r"[\x00-\x1f\x7f`]+", " ", text if isinstance(text, str) else "")
    line = line.encode("utf-8", "ignore").decode("utf-8")  # 짝이 깨진 글자는 저장할 때 오류가 난다
    return mask_text(redact(re.sub(r"\s+", " ", line).strip())[0])[:MAX_NOTE].strip()


def save_notes(redis: Any, job_id: str, about: str, goal: str, intent: dict[str, Any] | None = None) -> PersonNotes:
    """적은 글과 고른 의도를 남긴다. 모두 비어 있으면 '적을 것이 없다'는 답이다."""
    notes = PersonNotes(clean_note(about), clean_note(goal), int(time.time() * 1000), **clean_intent(intent))
    redis.set(_redis_key(job_id), json.dumps(notes.as_dict(), ensure_ascii=False), ex=KEEP_SECONDS)
    return notes


def load_notes(job_id: str) -> PersonNotes:
    """지금까지 적어 준 글. 없거나 읽지 못하면 빈 글 — 진단은 그대로 이어 간다."""
    try:
        raw = get_redis().get(_redis_key(job_id))
        return read_notes(json.loads(raw)) if raw else PersonNotes()
    except Exception as e:  # noqa: BLE001 — 글을 듣지 못해도 진단은 한다
        log.warning("person_notes_read_failed", job_id=job_id, error=type(e).__name__)
        return PersonNotes()


def _redis_key(job_id: str) -> str:
    return f"ada:person_notes:{job_id}"
