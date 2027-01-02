"""진단 한 번에서 찾은 것과 사람에게 물을 것을 모으는 공책."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from pipelines.tabular_ml.diagnosis.column_names import MAX_MEANING, clean_meaning, get_display_name, show_meanings
from pipelines.tabular_ml.diagnosis.diagnosis_steps import find_step_of_finding, find_step_of_question

UNKNOWN = "unknown"
ASK_PERSON = "ask_person"  # 안전하게 넘어갈 답이 없어 사람에게 묻는다는 표시
CARRIED = "__carried__"  # 앞 맞힐 값을 두고 고른 열을 새 맞힐 값으로 옮겨 온 답이라는 표시
SHOWN = "future_shown"  # '아직 모르는 열이 있나요'에 답할 때 접히지 않고 보인 열들
BULK = "bulk_agreed"  # 사람의 답 가운데, 한 열씩 보지 않고 '모두 맞습니다'로 넘긴 질문 번호들
NOTHING = "__none__"  # 고를 것이 하나도 없다는 답(여러 개 고르는 질문)

# 질문을 묻는 차례. 앞 차례의 답이 뒤 차례의 질문을 바꾸므로, 앞 차례가 남아 있으면 그것만 먼저 묻는다
TABLE, NAMES, PURPOSE, MEANING, TARGET = 1, 2, 3, 4, 5


class DiagnosisReport:
    """찾은 것과 물어볼 것을 모은다.

    decided: AI 가 먼저 본 질문 {번호: {"value": 답, "why": 근거}}. 사람의 답이 있으면 사람의 것을 쓴다.
    value 가 None 이면 AI 도 정하지 못해 사람에게 넘긴 질문이다.
    """

    def __init__(
        self,
        answers: dict[str, Any],
        decided: dict[str, dict[str, Any]] | None = None,
        again: dict[str, Any] | None = None,
    ) -> None:
        # 사람이 답했지만 그 뒤에 뜻을 고쳐 적어 다시 물을 것 {번호: 앞서 한 답}
        self.again = {k: v for k, v in (again or {}).items() if answers.get(k) is None}
        self.decided = {k: d for k, d in (decided or {}).items() if answers.get(k) is None}
        by_ai = {k: d["value"] for k, d in self.decided.items() if d.get("value") is not None}
        self.answers = {**answers, **by_ai}
        self.findings: list[dict[str, Any]] = []
        self.questions: list[dict[str, Any]] = []
        self.assumptions: list[str] = []
        self.holds: list[str] = []
        self.stops: list[str] = []  # 고른 답 때문에 멈춘 이유 — 더 조사해도 바뀌지 않는다
        self.held_steps: list[str] = []  # 멈춘 단계 — 멈춤은 거의 늘 바로 앞에서 물은 질문의 답에서 나온다
        self._step = "S12"  # 지금 묻고 있는 단계
        self.beyond = False  # 자료는 파악했지만 지금 기능으로는 할 수 없는 분석이라 멈췄다
        self.rejects: list[str] = []

    def add_finding(
        self, step: int, code: str, level: str, text: str, fix: str = "", columns: Iterable[str] = ()
    ) -> None:
        """level: info | caution | strong | hold | reject."""
        self.findings.append(
            {
                "step": step,
                "step_id": find_step_of_finding(code, step),
                "code": code,
                "level": level,
                "text": show_meanings(text),
                "fix": show_meanings(fix),
                "columns": [str(c) for c in columns],
            }
        )
        if level == "reject":
            self.rejects.append(show_meanings(text))

    def stop_analysis(self, text: str, *, beyond: bool = False) -> None:
        """이 답으로는 분석할 수 없다. 답을 바꾸거나 자료를 고쳐야 풀린다. beyond: 아직 없는 기능 탓이다."""
        self.beyond = self.beyond or beyond
        self.stops.append(show_meanings(text))
        self.holds.append(show_meanings(text))
        self.held_steps.append(self._step)

    def is_answered(self, qid: str) -> bool:
        """사람이나 AI 가 이미 답했거나, 답한 뒤에 뜻이 바뀌어 다시 물을 질문인지. 의심이 풀려도 없애지 않는다."""
        return self.answers.get(qid) is not None or qid in self.again

    def ask_question(
        self,
        qid: str,
        title: str,
        why: str,
        options: list[tuple[str, str]],
        *,
        blocking: bool,
        default: Any = None,
        kind: str = "single",
        unknown_ok: str | None = None,
        assumed: str = "",
        by_target: bool = False,
        group: str = "",
        column: str = "",
        reason: str = "",
        phase: int = MEANING,
        safe: Any = None,
        for_person: str = "",
        hard_to_know: bool = False,
        longest: int = MAX_MEANING,
        changes: tuple[Any, ...] = (),
        backed: bool = False,
        calc: Any = None,
    ) -> Any:
        """질문을 등록하고 지금 답(없으면 기본값)을 돌려준다.

        blocking 질문은 답이 없거나 '모름'이면 보류다. unknown_ok 를 주면 '모름'일 때 그 가정으로 진행하고 기록한다
        (빈 글이면 기록 없이 진행한다).
        kind: single(하나 고르기) | multi(여러 개 고르기) | text(직접 적기) | target(예측할 열).
        assumed: 사람이 손대지 않으면 기본값으로 진행하며 남길 가정. 화면은 이런 기본값을 사람의 답으로 보내지 않는다.
        by_target: 예측할 열에 달린 질문이라, 예측할 열이 바뀌면 다시 묻는다.
        group·column·reason: 화면이 같은 종류의 질문을 한 쪽에 모아 열 이름과 이유만 짧게 보일 때 쓴다.
        phase: 묻는 차례(TABLE → NAMES → PURPOSE → MEANING → TARGET).
        safe: 누구도 확실히 정하지 못할 때 안전하게 진행하는 답. 적지 않으면 unknown_ok 가 있을 때 '모름'이다.
            '모름'으로 넘어가면 결과가 크게 달라지는 질문은 ASK_PERSON 을 적어 사람에게 묻는다.
            꼭 답해야 하는 질문에 unknown_ok 도 safe 도 없으면 ASK_PERSON 과 같다.
        for_person: AI 가 대신 정하지 않는 까닭. 사용자가 직접 적은 말을 뒤집거나, 잘못 정하면 자격 미달인 자료가
            통과하는 질문에 적는다.
        hard_to_know: 값만 보아서는 알 수 없을 때가 많은 질문 — AI 가 처음부터 '가릴 수 없다'도 고를 수 있게 한다.
        longest: 직접 적는 답의 글자 수.
        changes: 고르면 표의 값·행이 바뀌는 답. AI 가 정하지 못해 채운 답(안전한 답 등)이 여기 들면 사람에게 묻는다.
        backed: 계산이 그 바꿈을 확실히 받친다 — 이때만 AI 가 직접 고른 바꾸는 답을 따른다.
        calc: 계산이 가리키는 답. AI 가 직접 고른 답이 이와 다르면 AI 혼자 닫지 않고 사람에게 묻는다
            (합계 행을 남기는 답 등).
        꼭 답해야 하는 질문(blocking)만 AI 가 정한다. 나머지는 기본값으로 두고 화면에서 바꿀 수 있게 한다.
        """
        values = [v for v, _ in options]
        if safe not in (None, ASK_PERSON, *values):
            raise ValueError(f"{qid}: 안전한 답 '{safe}' 이(가) 보기에 없습니다")
        if calc not in (None, *values):
            raise ValueError(f"{qid}: 계산이 가리키는 답 '{calc}' 이(가) 보기에 없습니다")
        raw = self.answers.get(qid)
        if kind == "multi":
            picked = [v for v in raw if v in values] if isinstance(raw, list) else []
            answer: Any = [v for v in picked if v != NOTHING] or picked or None  # 아무것도 고르지 않은 것은 답이 아니다
        elif kind == "text":
            answer = None if not isinstance(raw, str) else clean_meaning(raw, longest) or UNKNOWN
        else:
            answer = raw if raw in values else None
        seen = self.decided.get(qid) or {}
        if qid in self.again and answer is None:
            before = next((label for v, label in options if v == self.again[qid]), "")
            why = f"앞에서는 '{before}'(이)라고 답하셨는데, 그 뒤에 열의 뜻을 고쳐 주셨습니다. {why}"
            for_person = for_person or "앞서 답하신 것을 바꿀 수 있는 질문입니다."
        self._step = find_step_of_question(qid, phase)
        by = None if answer is None else "ai" if seen.get("value") is not None else "person"
        if safe is None and unknown_ok is not None:
            safe = UNKNOWN
        elif safe == ASK_PERSON:
            safe = None
        self.questions.append(
            {
                "id": qid, "step_id": find_step_of_question(qid, phase),
                "title": show_meanings(title), "why": show_meanings(why), "kind": kind,
                "blocking": blocking, "default": default,
                "answer": answer,
                "options": [{"value": v, "label": show_meanings(label)} for v, label in options],
                "assumed": assumed, "by_target": by_target, "group": group, "column": column,
                "reason": show_meanings(reason),
                "phase": phase, "safe": safe, "by": by, "ai_why": seen.get("why") or "",
                "for_person": for_person, "hard_to_know": hard_to_know,
                "changes": list(changes), "backed": backed, "calc": calc,
                "carried": isinstance(raw, list) and CARRIED in raw,
                "unknown_stops": blocking and unknown_ok is None,  # '모름'을 그대로 답으로 적으면 분석이 끝난다
            }
        )  # fmt: skip
        title = show_meanings(title)
        if answer == UNKNOWN and unknown_ok is not None:
            if unknown_ok:
                who = "AI 도 확실히 정하지 못했습니다" if by == "ai" else "모름"
                self.assumptions.append(f"{title} → {who}. {unknown_ok}")
        elif blocking and answer == UNKNOWN:
            self.stop_analysis(title)
        elif blocking and answer is None:
            self.holds.append(title)
        elif answer is None and assumed:
            self.assumptions.append(show_meanings(assumed))
        return answer if answer is not None else default

    def is_handed_over(self, qid: str) -> bool:
        """AI 도 정하지 못해 사람에게 넘긴 질문인지."""
        return qid in self.decided and self.decided[qid].get("value") is None

    def ask_only(self, qid: str) -> None:
        """이 질문 하나만 남기고, 아직 답하지 않은 다른 질문은 꼭 답하지 않아도 되게 한다."""
        later = {q["title"] for q in self.questions if q["id"] != qid and q["blocking"] and q["answer"] is None}
        self.holds = [x for x in self.holds if x not in later]
        for q in self.questions:
            q["blocking"] = q["blocking"] and q["title"] not in later

    def is_waiting(self, qid: str) -> bool:
        """꼭 답해야 하는데 아직 답하지 않은 질문인지."""
        return any(q["id"] == qid and q["blocking"] and q["answer"] is None for q in self.questions)


def join_names(names: Iterable[str], limit: int = 5) -> str:
    names = [get_display_name(str(n)) for n in names]
    return ", ".join(names[:limit]) + (f" 외 {len(names) - limit}개" if len(names) > limit else "")
