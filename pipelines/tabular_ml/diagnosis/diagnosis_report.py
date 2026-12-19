"""진단 한 번에서 찾은 것과 사람에게 물을 것을 모으는 공책."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

UNKNOWN = "unknown"

# 질문을 묻는 차례. 앞 차례의 답이 뒤 차례의 질문을 바꾸므로, 앞 차례가 남아 있으면 그것만 먼저 묻는다
TABLE, PURPOSE, MEANING, TARGET = 1, 2, 3, 4


class DiagnosisReport:
    """찾은 것과 물어볼 것을 모은다."""

    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers = answers
        self.findings: list[dict[str, Any]] = []
        self.questions: list[dict[str, Any]] = []
        self.assumptions: list[str] = []
        self.holds: list[str] = []
        self.stops: list[str] = []  # 사람의 답 때문에 멈춘 이유 — 더 조사해도 바뀌지 않는다
        self.rejects: list[str] = []

    def find(self, step: int, code: str, level: str, text: str, fix: str = "", columns: Iterable[str] = ()) -> None:
        """level: info | caution | strong | hold | reject."""
        self.findings.append(
            {"step": step, "code": code, "level": level, "text": text, "fix": fix, "columns": [str(c) for c in columns]}
        )
        if level == "reject":
            self.rejects.append(text)

    def stop(self, text: str) -> None:
        """이 답으로는 분석할 수 없다. 답을 바꾸거나 자료를 고쳐야 풀린다."""
        self.stops.append(text)
        self.holds.append(text)

    def ask(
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
    ) -> Any:
        """질문을 등록하고 지금 답(없으면 기본값)을 돌려준다.

        blocking 질문은 답이 없거나 '모름'이면 보류다. unknown_ok 를 주면 '모름'일 때 그 가정으로 진행하고 기록한다.
        assumed: 사람이 손대지 않으면 기본값으로 진행하며 남길 가정. 화면은 이런 기본값을 사람의 답으로 보내지 않는다.
        by_target: 예측할 열에 달린 질문이라, 예측할 열이 바뀌면 다시 묻는다.
        group·column·reason: 화면이 같은 종류의 질문을 한 쪽에 모아 열 이름과 이유만 짧게 보일 때 쓴다.
        phase: 묻는 차례(TABLE → PURPOSE → MEANING → TARGET).
        """
        values = [v for v, _ in options]
        raw = self.answers.get(qid)
        if kind == "multi":
            answer = [v for v in raw if v in values] if isinstance(raw, list) else None
        else:
            answer = raw if raw in values else None
        self.questions.append(
            {
                "id": qid, "title": title, "why": why, "kind": kind, "blocking": blocking, "default": default,
                "options": [{"value": v, "label": label} for v, label in options], "answer": answer,
                "assumed": assumed, "by_target": by_target, "group": group, "column": column, "reason": reason,
                "phase": phase,
            }
        )  # fmt: skip
        if answer == UNKNOWN and unknown_ok:
            self.assumptions.append(f"{title} → 모름. {unknown_ok}")
        elif blocking and answer == UNKNOWN:
            self.stop(title)
        elif blocking and answer is None:
            self.holds.append(title)
        elif answer is None and assumed:
            self.assumptions.append(assumed)
        return answer if answer is not None else default

    def waiting(self, qid: str) -> bool:
        """꼭 답해야 하는데 아직 답하지 않은 질문인지."""
        return any(q["id"] == qid and q["blocking"] and q["answer"] is None for q in self.questions)


def names_of(names: Iterable[str], limit: int = 5) -> str:
    names = [str(n) for n in names]
    return ", ".join(names[:limit]) + (f" 외 {len(names) - limit}개" if len(names) > limit else "")
