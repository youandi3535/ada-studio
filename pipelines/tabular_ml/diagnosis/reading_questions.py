"""파일을 두 가지로 읽을 수 있을 때 어느 쪽이 맞는지 묻는다 — 첫 줄, 나란한 표, 합친 칸의 숫자, 쉼표, '없음·모름'."""

from __future__ import annotations

from typing import Any

from pipelines.tabular_ml.diagnosis.diagnosis_report import TABLE, UNKNOWN, DiagnosisReport, join_names

# 읽기 정보의 열쇠, 질문 번호, 질문, 설명, 지금 읽은 대로가 맞다는 답, 아니라는 답, 아닐 때 할 일
_TWO_WAYS = (
    (
        "header_guess", "first_row", "첫 줄은 열 이름인가요, 자료인가요?",
        "첫 줄({value})이 숫자뿐이라 열 이름인지 자료의 첫 행인지 확실하지 않습니다. 지금은 열 이름으로 읽었습니다.",
        "열 이름입니다", "자료의 첫 행입니다 — 제목 줄을 넣어 다시 올리겠습니다",
        "첫 줄에 열 이름을 적은 제목 줄을 넣어 다시 올려 주세요.",
    ),
    (
        "header_two", "header_two", "열 이름을 적은 줄이 맞나요?",
        "열 이름처럼 보이는 줄이 두 줄 이어집니다: '{value}'. 지금은 아랫줄을 열 이름으로 읽었습니다.",
        "아랫줄이 열 이름입니다", "윗줄이 열 이름이고, 아랫줄은 첫 기록입니다",
        "열 이름 바로 아래에 첫 기록의 숫자가 오게 하거나, 숫자가 없는 칸을 비워 다시 올려 주세요.",
    ),
    (
        "header_up", "header_two", "열 이름을 적은 줄이 맞나요?",
        "열 이름처럼 보이는 줄이 두 줄 이어집니다: '{value}'. 지금은 윗줄을 열 이름으로 읽었습니다.",
        "윗줄이 열 이름이고, 아랫줄은 첫 기록입니다", "아랫줄이 열 이름입니다",
        "열 이름을 적은 줄을 하나만 남겨 다시 올려 주세요.",
    ),
    (
        "header_maybe", "first_row", "첫 줄은 열 이름인가요, 자료인가요?",
        "첫 줄({value})이 열 이름인지 자료의 첫 행인지 확실하지 않습니다. 지금은 자료의 첫 행으로 읽었습니다.",
        "자료의 첫 행입니다", "열 이름입니다 — 글자가 든 이름으로 바꿔 다시 올리겠습니다",
        "열 이름에 글자를 넣어(예: 400 → 파장400) 다시 올려 주세요.",
    ),
    (
        "row_names_maybe", "short_header", "첫 칸은 줄마다 붙인 이름인가요?",
        "열 이름이 자료보다 한 칸 적습니다. 지금은 첫 칸을 '줄 이름', 둘째 칸을 '{value}' (으)로 읽었습니다.",
        "네, 첫 칸은 줄 이름입니다", "아니요, 마지막 칸의 이름이 빠졌습니다 — 제목 줄을 채워 다시 올리겠습니다",
        "제목 줄에 빠진 이름을 채워 다시 올려 주세요.",
    ),
    (
        "last_name_missing", "short_header", "이름이 빠진 칸은 마지막 칸인가요?",
        "열 이름이 자료보다 한 칸 적습니다. 지금은 '{value}' 다음의 마지막 칸에 이름이 없는 것으로 읽었습니다.",
        "네, 마지막 칸의 이름이 빠졌습니다", "아니요, 다른 칸의 이름이 빠졌습니다 — 제목 줄을 채워 다시 올리겠습니다",
        "제목 줄에 빠진 이름을 채워 다시 올려 주세요.",
    ),
    (
        "side_by_side", "side_by_side", "빈 열을 사이에 둔 양쪽은 한 표인가요?",
        "같은 줄에 있는 왼쪽 값과 오른쪽 값이 같은 대상의 것이어야 합니다. 지금은 한 표로 읽었습니다.",
        "네, 같은 줄은 같은 대상입니다", "아니요, 서로 다른 표입니다 — 시트를 나눠 다시 올리겠습니다",
        "서로 다른 표를 시트나 파일로 나눠 다시 올려 주세요.",
    ),
    (
        "long_table", "long_table", "한 행이 '대상 하나의 항목 하나'인 표가 맞나요?",
        "항목 이름이 한 열에 세로로 적혀 있습니다. 대상마다 한 행인 표로 펼쳐야 대상을 맞히는 분석을 할 수 있습니다.",
        "지금 모양 그대로 분석합니다", "항목을 열로 펼쳐 다시 올리겠습니다",
        "대상마다 한 행이 되도록 항목을 열로 펼쳐(피벗) 다시 올려 주세요.",
    ),
    (
        "merged_numbers", "merged_numbers", "합쳐진 칸의 숫자는 줄마다 같은 값인가요?",
        "합쳐진 칸 {value}곳에 숫자가 있어({at}), 아래 줄까지 같은 값으로 채워 읽었습니다.",
        "네, 행마다 같은 값입니다", "아니요, 여러 행을 더한 값입니다 — 나눠 적어 다시 올리겠습니다",
        "합쳐진 칸의 합계를 행별 값으로 나눠 적어 다시 올려 주세요.",
    ),
)  # fmt: skip


def ask_reading(r: DiagnosisReport, info: dict[str, Any]) -> None:
    """어떻게 읽었는지에 따라 표 전체가 달라지는 것. 다시 올려야 하는 답이면 여기서 멈춘다."""
    for key, qid, title, why, right, wrong, fix in _TWO_WAYS:
        if not info.get(key):
            continue
        at = f"({info['merged_at']})" if info.get("merged_at") else ""
        answer = r.ask_question(
            qid, title, why.replace("{value}", str(info[key])).replace("({at})", at),
            [("right", right), ("wrong", wrong)],
            blocking=True, phase=TABLE,
            # 항목-값 긴 형식을 '그대로 분석'으로 잘못 닫으면 분석할 수 없는 표가 통과한다 — AI 가 대신 정하지 않는다
            for_person="항목-값 긴 형식을 그대로 분석할지는 사람이 정합니다." if key == "long_table" else "",
        )  # fmt: skip
        if answer == "wrong":
            r.stop_analysis(fix)
    notes = info.get("columns") or {}
    commas = [c for c, note in notes.items() if note.get("comma_unsure")]
    if commas:
        answer = r.ask_question(
            "comma", f"{join_names(commas)} 의 쉼표는 천 단위 표시인가요, 소수점인가요?",
            "1,234 는 천이백삼십사일 수도, 1.234 일 수도 있습니다. 지금은 천 단위 표시로 읽었습니다.",
            [("thousand", "천 단위 표시입니다 (1,234 = 천이백삼십사)"),
             ("point", "소수점입니다 (1,234 = 1.234) — 점으로 적어 다시 올리겠습니다"),
             (UNKNOWN, "모름")],
            blocking=True, phase=TABLE, unknown_ok="천 단위 표시로 보고 진행합니다.",
        )  # fmt: skip
        if answer == "point":
            r.stop_analysis("소수점을 쉼표가 아니라 점(1.234)으로 적어 다시 올려 주세요.")


def ask_blank_words(r: DiagnosisReport, info: dict[str, Any], plan: dict[str, Any], target: str | None) -> None:
    """'없음·모름' 같은 글자를 빈 값으로 볼지. 그대로 두어도 한 종류로 배우므로 마지막 확인에서 보인다."""
    notes = info.get("columns") or {}
    found = {c: list(note["maybe_missing"]) for c, note in notes.items() if note.get("maybe_missing") and c != target}
    if not found:
        return
    words = list(dict.fromkeys(w for ws in found.values() for w in ws))
    answer = r.ask_question(
        "blank_words", f"'{join_names(words, 3)}' 같은 글자는 빈 값인가요?",
        f"{join_names(found)} 에 적혀 있습니다. '해당 없음'처럼 뜻이 있으면 그대로 두는 것이 낫습니다.",
        [("keep", "뜻이 있는 값입니다 — 그대로 둡니다"), ("missing", "적지 않은 것입니다 — 빈 값으로 둡니다")],
        blocking=False, default="keep", changes=("missing",),
    )  # fmt: skip
    if answer == "missing":
        for c, ws in found.items():
            codes = plan["missing_codes"].setdefault(c, [])
            codes += [w for w in ws if w not in codes]
