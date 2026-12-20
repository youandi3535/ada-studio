"""한 번 들은 AI 의 답을 Redis 에 남겨, 같은 질문을 다시 묻지 않는다.

모델·지시·자료·질문이 글자 그대로 같을 때만 쓴다. 자료나 적어 준 글이 조금이라도 다르면 새로 묻는다.
질문은 지문(해시)으로만 남기고, 답은 이미 개인정보를 가린 글로 물어 얻은 것이다.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

KEEP_SECONDS = 7 * 86_400


def _redis() -> Any:
    from orchestrator.runner import get_redis

    return get_redis()


def answer_key(*asked: Any) -> str:
    """물은 것의 지문."""
    text = json.dumps(asked, ensure_ascii=False, default=str)
    return "ada:ai_answer:" + hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def load_answer(key: str) -> str | None:
    try:
        saved = _redis().get(key)
    except Exception:  # noqa: BLE001 — 저장소가 없으면 그냥 새로 묻는다
        return None
    return saved.decode("utf-8") if isinstance(saved, bytes) else saved


def forget_answers(keys: list[str]) -> None:
    """쓸모없던 답을 지운다 — 다시 진단할 때 같은 실패를 되풀이하지 않게."""
    try:
        if keys:
            _redis().delete(*keys)
    except Exception:  # noqa: BLE001
        return


def save_answer(key: str, answer: str) -> None:
    try:
        if not isinstance(json.loads(answer), dict):  # 중간에 잘렸거나 알아들을 수 없는 답은 남기지 않는다
            return
        _redis().set(key, answer, ex=KEEP_SECONDS)
    except Exception:  # noqa: BLE001 — 남기지 못해도 이번 답은 쓴다
        return
