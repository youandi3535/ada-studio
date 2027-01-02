"""① 읽기 — 파일을 어떻게 해석해 읽었는지 공개한다."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from pipelines.tabular_ml.diagnosis.diagnosis_report import DiagnosisReport, join_names

# 읽기 정보의 열쇠 → (등급, 글, 고치는 법). 글은 그 값을 받아 만든다. 적은 순서대로 보여 준다
_Text = Callable[[Any], str]
_NOTES: tuple[tuple[str, str, str, _Text, str], ...] = (
    ("two_row_header", "two_row_header", "info",
     lambda v: f"제목 바로 아래 줄은 기록이 아니라 단위나 적는 꼴({', '.join(v['units'])})이라, 이름 뒤에 붙이고 "
     "기록에서는 뺐습니다."
     if isinstance(v, dict) and v["units"]
     else "두 줄로 적힌 제목을 한 이름으로 합쳤습니다.", ""),
    ("repeated_headers", "repeated_header", "info",
     lambda v: f"자료 중간에 다시 나온 제목 줄 {v}개를 뺐습니다.", ""),
)  # fmt: skip
_NAME_NOTES: tuple[tuple[str, str, str, _Text, str], ...] = (
    ("row_names", "row_names", "info",
     lambda v: "열 이름이 자료보다 한 칸 적어, 번호가 적힌 첫 칸을 '줄 이름'으로 읽었습니다.", ""),
    ("row_names_maybe", "row_names", "caution",
     lambda v: "열 이름이 자료보다 한 칸 적어, 첫 칸을 '줄 이름'으로 읽었습니다.", ""),
    ("last_name_missing", "last_name_missing", "caution",
     lambda v: "열 이름이 자료보다 한 칸 적어, 마지막 칸을 '이름 없는 열'로 읽었습니다.", ""),
)  # fmt: skip
_SHAPE_NOTES: tuple[tuple[str, str, str, _Text, str], ...] = (
    ("side_by_side", "side_by_side", "caution",
     lambda v: "빈 열을 사이에 둔 양쪽을 한 표로 읽었습니다. 같은 줄이 서로 다른 대상이면 결과가 틀립니다.",
     "서로 다른 표라면 시트를 나눠 다시 올려 주세요."),
    ("long_table", "long_table", "caution",
     lambda v: "항목 이름이 한 열에 세로로 적힌 표입니다. 한 행이 한 대상이 아니라 '대상 하나의 항목 하나'입니다.",
     "대상마다 한 행이 되도록 항목을 열로 펼쳐(피벗) 다시 올리면 대상 단위로 분석할 수 있습니다."),
)  # fmt: skip
_LOSS_NOTES: tuple[tuple[str, str, str, _Text, str], ...] = (
    ("truncated", "truncated", "strong", lambda v: v, "원본에서 다시 내려받거나 CSV 로 저장해 올려 주세요."),
    ("skipped_members", "members", "caution",
     lambda v: f"압축 파일 안에서 표로 읽지 못했거나 너무 커서 건너뛴 파일: {join_names(v, 3)}", ""),
    ("maybe_totals", "maybe_totals", "caution",
     lambda v: f"합계처럼 이름 붙은 행이 있지만 숫자로 확인되지 않아 그대로 두었습니다: {join_names(v, 3)}",
     "합계 행이라면 지우고 다시 올려 주세요."),
    ("ragged_rows", "ragged", "caution",
     lambda v: f"칸 수가 맞지 않는 줄 {v:,}개를 빈칸으로 채우거나 잘라 맞췄습니다. "
     "값 속에 쉼표가 있는 줄이면 그 뒤의 값이 옆 열로 밀렸을 수 있습니다.",
     "원본에서 그 줄을 확인해 고쳐 올리면 가장 정확합니다."),
)  # fmt: skip
_CELL_NOTES: tuple[tuple[str, str, str, _Text, str], ...] = (
    ("header_guess", "header_guess", "caution",
     lambda v: f"첫 줄({v})을 숫자로 된 열 이름으로 보고 읽었습니다.", ""),
    ("unit_row", "unit_row", "info", lambda v: f"제목 아래 단위 줄({v})은 자료에서 뺐습니다.", ""),
    ("merged_cells", "merged", "info",
     lambda v: f"세로로 합쳐진 칸 {v:,}곳은 아래 칸까지 같은 값으로 채워 읽었습니다.", ""),
    ("merged_numbers", "merged_numbers", "caution",
     lambda v: f"합쳐진 칸 {v:,}곳은 숫자입니다. "
     "여러 행의 합계를 한 칸에 적은 것이면 값이 행마다 반복돼 실제보다 커집니다.",
     "합계라면 행별 값으로 나눠 적어 다시 올려 주세요."),
    ("renamed_columns", "renamed", "info",
     lambda v: f"이름이 겹치거나 비어 있는 열 {len(v)}개의 이름을 바꿨습니다.", ""),
)  # fmt: skip
# 열마다 남긴 읽기 기록 (코드, 등급, 글)
_NOTHING_THERE = re.compile(r"(?:해당 ?)?없음\Z|none\Z")
_COLUMN_NOTES = (
    ("hidden_missing", "info", "빈 값 표시('-', 'NA' 등)를 빈 값으로 읽었습니다"),
    ("maybe_missing", "caution", "'없음·모름' 같은 글자를 빈 값이 아닌 실제 값으로 두었습니다"),
    ("open_date", "info", "9999-12-31 은 '아직 끝나지 않음' 표시로 보고 빈 값으로 읽었습니다"),
    ("thousands", "info", "쉼표가 든 숫자(1,234)를 숫자로 읽었습니다"),
    ("limits", "caution", "끝만 적은 값을 그 숫자로 읽었습니다. 실제 값은 그보다 작거나 큽니다"),
    ("unit", "info", "같은 단위가 붙은 값에서 단위를 떼고 숫자로 읽었습니다"),
    ("decimal_comma", "caution", "쉼표를 소수점으로 읽었습니다(3,14 → 3.14)"),
    ("decimal_mixed", "caution", "소수점을 점으로도 쉼표로도 적어 모두 소수로 읽었습니다"),
    ("point_thousands", "caution", "점을 천 단위 표시로 읽었습니다(1.234 → 1234)"),
    ("euro_amount", "caution", "점은 천 단위, 쉼표는 소수점으로 읽었습니다(1.234,56 → 1234.56)"),
    ("shortened", "caution", "K·M·만처럼 줄여 적은 숫자를 원래 크기로 읽었습니다(1.2K → 1200)"),
    ("sign_last", "info", "뒤에 붙은 빼기 표시를 음수로 읽었습니다(100- → -100)"),
    ("leading_zero", "info", "0으로 시작하는 값은 번호로 보고 글자로 두었습니다"),
    ("triangle_sign", "caution", "세모(△)를 붙인 숫자를 음수로 읽었습니다(△1,000 → -1000)"),
    ("paren_negative", "caution", "괄호 친 숫자를 음수로 읽었습니다((1,000) → -1000)"),
    ("version_like", "caution", "점 뒤를 하나씩 센 번호로 보이는데 소수로 읽어, 1.10 과 1.1 이 같은 값이 되었습니다"),
    ("code_like", "info", "'10E0' 같은 값은 번호로 보고 글자로 두었습니다"),
    ("long_number", "info", "16자리 이상 긴 번호는 글자로 두었습니다"),
    ("nested", "caution", "한 칸에 목록이 들어 있어 글자로 두었습니다"),
)


def note_reading(r: DiagnosisReport, info: dict[str, Any]) -> None:
    """해석한 내역을 읽은 순서대로 적는다."""
    _note_layout(r, info)
    _note_hidden_cells(r, info)
    _note_each(r, info, 2, _SHAPE_NOTES)
    _note_each(r, info, 1, _LOSS_NOTES)
    _note_text(r, info)
    _note_header(r, info)
    _note_each(r, info, 1, _NAME_NOTES)
    _note_each(r, info, 1, _CELL_NOTES)
    _note_blanks(r, info)
    _note_columns(r, info)


def _note_each(r: DiagnosisReport, info: dict[str, Any], step: int, notes: tuple[Any, ...]) -> None:
    for key, code, level, text, fix in notes:
        if info.get(key):
            r.add_finding(step, code, level, text(info[key]), fix)


def _note_layout(r: DiagnosisReport, info: dict[str, Any]) -> None:
    if info.get("joined"):
        r.add_finding(
            1, "joined", "info",
            f"같은 모양의 표 {len(info['joined'])}개를 이어 붙이고, 어느 표에서 왔는지를 "
            f"'{info.get('source_column')}' 열에 적었습니다.",
        )  # fmt: skip
    if renamed := info.get("renamed_to_stack"):
        pairs = ", ".join(f"{x['part']} 의 '{x['from']}' → '{x['to']}'" for x in renamed[:6])
        r.add_finding(
            1, "joined", "caution", f"값의 모양과 크기가 비슷해 이름만 다른 같은 열로 보고 이었습니다: {pairs}."
        )
    if info.get("reshaped"):
        rows, cols = info["reshaped"]
        r.add_finding(
            1, "reshaped", "info", f"{rows:,}행 x {cols:,}열이던 표의 모양을 바꿔 읽었습니다({info.get('sheet')})."
        )
    _note_each(r, info, 1, _NOTES)


def _note_hidden_cells(r: DiagnosisReport, info: dict[str, Any]) -> None:
    hidden = [f"숨긴 줄 {info['hidden_rows']:,}개"] if info.get("hidden_rows") else []
    hidden += ["숨긴 시트"] if info.get("hidden_sheet") else []
    if hidden:
        r.add_finding(
            1, "hidden_cells", "caution", f"엑셀에서 {', '.join(hidden)}도 함께 읽었습니다.",
            "쓰지 않을 자료라면 지우고 다시 올려 주세요.",
        )  # fmt: skip


def _note_text(r: DiagnosisReport, info: dict[str, Any]) -> None:
    if "추정" in str(info.get("encoding")) or "깨짐" in str(info.get("encoding")):
        r.add_finding(
            1,
            "encoding",
            "caution",
            f"글자 방식이 확실하지 않아 {info['encoding']}로 읽었습니다. 글자가 깨졌는지 확인해 주세요.",
        )
    if info.get("skipped_lines"):
        r.add_finding(1, "skipped", "info", f"제목 위 설명 줄 {len(info['skipped_lines'])}개를 건너뛰었습니다.")


def _note_header(r: DiagnosisReport, info: dict[str, Any]) -> None:
    if info.get("header_row", 1) is not None:
        return
    r.add_finding(1, "no_header", "caution", "제목 줄이 없어 열 이름을 '열1, 열2 …'로 붙였습니다.")
    if info.get("header_maybe"):
        r.add_finding(
            1, "header_maybe", "caution",
            f"첫 줄({info['header_maybe']})을 자료의 첫 행으로 읽었습니다. 숫자로 된 열 이름이라면 "
            "첫 줄을 글자로 바꿔 다시 올려 주세요.",
        )  # fmt: skip


def _note_blanks(r: DiagnosisReport, info: dict[str, Any]) -> None:
    blank = [f"{info[k]}개 {label}" for k, label in (("blank_rows", "줄"), ("blank_columns", "열")) if info.get(k)]
    if blank:
        r.add_finding(1, "blank", "info", f"완전히 빈 {', '.join(blank)}을 뺐습니다.")


def _note_columns(r: DiagnosisReport, info: dict[str, Any]) -> None:
    notes = info.get("columns") or {}
    for code, level, text in _COLUMN_NOTES:
        cols = [c for c, note in notes.items() if note.get(code)]
        if cols:
            seen = (
                ", ".join(dict.fromkeys(str(x) for c in cols for x in notes[c][code]["examples"][:2]))
                if code in ("limits", "decimal_mixed")
                else ""
            )
            if code == "maybe_missing" and all(map(_NOTHING_THERE.match, (v for c in cols for v in notes[c][code]))):
                level = "info"  # '후가공: 없음' 은 하지 않았다는 값일 때가 많다. '모름·미입력'과 다르다
            r.add_finding(
                1, code, level, f"{text}: {join_names(cols)}" + (f" (예: {seen[:80]})" if seen else ""), columns=cols
            )
