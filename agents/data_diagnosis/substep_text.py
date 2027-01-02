"""여러 세부 단계가 함께 쓰는 짧은 글 — 이름에 뜻을 붙이고, 숫자와 까닭을 짧게 적는다."""

from __future__ import annotations

from typing import Any

from ada.core.stage_records import digest_of
from ada.security.pii_masking import pii_kind
from agents.data_diagnosis.substep_work import SubstepWork
from pipelines.tabular_ml.diagnosis.column_names import get_display_name


def make_short_id(read: dict[str, str]) -> str:
    return f"short_names:{digest_of(read)[:12]}"


def take_first_rows(s: SubstepWork, df: Any, n: int) -> list[list[str]]:
    masker = s.get_masker()
    out = []
    for r in df.head(n).to_dict("records"):
        cells = [str(masker.value(str(c), "" if v != v else v, limit=24)) for c, v in r.items()]
        if pii_kind("", cells[1:]) == "이름":  # 사람마다 한 열인 표에서 이름이 적힌 줄
            cells[1:] = ["(가린 이름)" if c else "" for c in cells[1:]]
        out.append(cells)
    return out


def read_kind_word(one: Any) -> str:
    return str(one.get("is") if isinstance(one, dict) else one or "").strip()


def split_word_and_note(one: Any) -> tuple[str, str]:
    """'later: 까닭' 처럼 한 줄로 답한 것을 (말, 덧붙인 글)로."""
    if isinstance(one, dict):
        return read_kind_word(one), shorten_line(one.get("why") or one.get("value"))
    head, _, tail = str(one or "").partition(":")
    return head.strip(), shorten_line(tail)


def get_note(one: Any) -> str:
    return shorten_line(one.get("why")) if isinstance(one, dict) else ""


def shorten_line(value: Any, limit: int = 120) -> str:
    if isinstance(value, dict):
        value = value.get("why")
    return " ".join(str(value).split())[:limit] if value not in (None, "null") else ""


def name_with_meaning(column: str, meanings: dict[str, str]) -> str:
    text = meanings.get(column)
    return (
        f"{column} ({text})"
        if text and text.replace(" ", "") != column.replace("_", "").replace(" ", "")
        else get_display_name(column)
    )


def add_unit(k: dict[str, Any]) -> str:
    unit = k.get("unit") or ""
    return (f"{k['meaning']} ({unit})" if unit and unit not in k["meaning"] else k["meaning"]) or "모름"


def format_average(v: float) -> str:
    """여러 줄을 평균 낸 값 — 잰 값이 아니라 어림이므로 짧게 적는다."""
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.3g}"


def format_number(v: float | None) -> str:
    return "-" if v is None else f"{v:,.6g}"
