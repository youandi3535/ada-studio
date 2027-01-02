"""세부 단계 1~5 — 파일을 읽고, 합치고, 형식과 개인정보를 살핀다."""

from __future__ import annotations

import re
from datetime import date
from typing import Any

import pandas as pd

from ada.security.pii_masking import find_pii_columns
from agents.data_diagnosis.substep_text import shorten_line, take_first_rows
from agents.data_diagnosis.substep_work import (
    AI,
    CALC,
    GUESS,
    MADE,
    NOBODY,
    OK,
    PERSON,
    UNSEEN,
    WARN,
    StopDiagnosisError,
    SubstepWork,
)
from agents.data_diagnosis.table_choice import choose_table
from agents.data_diagnosis.table_prompts import JUDGE_RULES
from pipelines.tabular_ml.diagnosis import substep_charts as charts
from pipelines.tabular_ml.diagnosis.column_checks import is_number
from pipelines.tabular_ml.diagnosis.column_measurements import (
    group_columns_by_kind,
)
from pipelines.tabular_ml.diagnosis.date_and_number_patterns import convert_to_dates, measure_future_share
from pipelines.tabular_ml.diagnosis.row_checks import find_full_cross, find_test_results, find_worked_out
from pipelines.tabular_ml.diagnosis.table_questions import LINKED
from pipelines.tabular_ml.diagnosis.target_checks import MIN_ROWS
from tools import table_size
from tools.table_combine import base_of, combine_name, label_of
from tools.table_finder import TURNED, turned_name
from tools.table_keys import key_label
from tools.table_reader import TableReadError

SHAPES_SEEN = ("record", "flipped", "grouped", "fixed", "planned")


ASK_SHAPE = {  # 무엇으로 보이나 → 묻는 말
    "grouped": "이 표의 숫자는 여러 건을 합치거나 평균 낸 것인가요?",
    "cross": "이 표의 숫자는 여러 건을 합치거나 평균 낸 것인가요?",
    "tested": "이 표는 여러 건을 모아 통계 검정을 마친 결과표인가요?",
    "rates": "이 표의 숫자는 여러 건을 합치거나 평균 낸 것인가요?",
    "flipped": "이 표는 행과 열이 뒤바뀌어 있나요?",
    "fixed": "이 표는 실제 기록이 아니라, 정해 둔 값이나 빈 양식인가요?",
    "planned": "이 표는 아직 일어나지 않은 일을 적은 계획표인가요?",
    "nothing": "이 표는 실제로 있었던 일을 적은 기록인가요, 아니면 정해 둔 목록인가요?",
    "": "이 표는 무엇을 적은 표인가요?",
}


SUMMARY_SIGNS = {"summary_table", "summary_report", "pair_matrix"}  # 여러 건을 묶어 센 표로 보이는 점


GOOD_MATCH = 0.9  # 이만큼 짝이 맞아야 합치자고 짐작한다. 모자라면 연결만 해 두자고 한다


KIND_TONES = {"숫자": "a", "글자": "c", "날짜": "b"}  # 나머지는 회색


FIRST_TASK = """[할 일] 표를 처음 받은 분석가로서 세 가지를 짐작합니다.
- goal: 이 자료로 무엇을 알아보려는 것 같은지 한 구절
- row: 한 줄이 무엇 하나인지 짧게(예: 신청 한 건)
- shape: record(한 줄이 대상 하나나 일 하나인 기록) | flipped(한 줄이 항목 이름이고 열이 대상이라 행과 열이 뒤바뀐 표)
  | grouped(이미 합계·평균·비율로 묶은 표)
  | fixed(일어난 일의 기록이 아니라 사람이 정해 둔 값: 요금표·기준표·코드표·부품이나 제품의 목록과 구성·설계 사양,
    아직 채우지 않은 양식)
[표] {n}줄, 값이 적힌 칸 {filled}
{rows}
답: {{"goal": "…", "row": "…", "shape": "…", "shape_why": "까닭 한 구절"}}"""


HAPPENED_TASK = """[할 일] 아래 표에서, 일이 일어나면서 재거나 세거나 적은 열을 고릅니다
(잰 값, 결과, 실제 횟수, 걸린 시간, 사람이 한 답, 일어난 날짜).
미리 정해 두거나 붙인 것은 고르지 않습니다(이름, 번호, 분류, 규격, 정해 둔 가격이나 수량, 설계한 내용).
{rows}
답: {{"happened": ["열 이름", …]}} 없으면 빈 목록입니다."""


NATURE_TASK = """[할 일] 아래 표가 무엇인지 하나 고릅니다. 먼저 한 줄이 무엇인지 적고 고릅니다.
[표] {n}줄
{rows}
- happened: 실제로 벌어진 일이나 실제로 있는 사람·물건을 살펴 재거나 세어 적은 것
- script: 앞으로 쓰려고 지어 둔 글·문제·대본·안내 순서·악보
- rule: 정해 둔 규칙·기준·요금·사양·배치·권한
- plan: 앞으로 할 일이나 쓸 돈, 누구에게 무엇을 할지 미리 정한 것
- computed: 식이나 모의 계산으로 만들어 낸 값
- summary: 여럿을 이미 평균·합계·비율로 묶은 것
답: {{"row": "…", "is": "happened | script | rule | plan | computed | summary", "why": "까닭 한 구절"}}"""


# summary 는 쓰지 않는다. 달마다 적은 기록도 요약이라고 해, 묶은 표인지는 계산으로 본다
NATURES = {"script": "fixed", "rule": "fixed", "computed": "fixed", "plan": "planned"}


PAPER_TASK = """[할 일] 표의 열마다, 아무 일도 벌어지지 않았을 때 미리 적을 수 있는 값인지 가립니다.
{rows}
- paper: 설계도·배치도·규격서·가격표·조리법만 보고 적을 수 있다(이름, 번호, 분류, 자리, 거리, 크기, 정한 값이나 양)
- event: 실제로 써 보거나 해 보거나 겪은 뒤에야 적을 수 있다(걸린 시간, 센 사람 수, 시험하여 잰 값, 답, 고장, 판 날)
먼저 한 줄이 무엇인지 적고, 열마다 고릅니다.
답: {{"row": "…", "columns": {{"열 이름": "paper | event", …}}}}"""


SHAPES = {  # 분석할 수 없는 모양과 그 까닭
    "grouped": "이미 묶어 센 표입니다. 묶기 전의 원자료(한 건씩 적은 표)를 올려 주세요.",
    "planned": "아직 일어나지 않은 일을 적은 계획표입니다. 배울 결과가 없으니 이미 끝난 일의 기록을 올려 주세요.",
    "fixed": "일어난 일을 적은 기록이 아니라 정해 둔 값이 적힌 표입니다. 배울 결과가 없으니 실제 기록을 올려 주세요.",
}


class FileGate:
    """1번 단계의 기준표. 기준마다 통과인지 적고, 하나라도 안 되면 까닭을 말하고 거기서 끝낸다."""

    def __init__(self, s: SubstepWork) -> None:
        self.s, self.seen = s, {}
        s.add_chart("gate", charts.make_gate_chart(self.seen))

    def mark_criterion(self, key: str, value: str, ok: bool = True, share: float | None = None, why: str = "") -> None:
        self.seen[key] = {"value": value, "ok": ok, "share": share}
        self.s.add_chart("gate", charts.make_gate_chart(self.seen))
        if why:
            raise StopDiagnosisError(why)

    def mark_size(self, rows: int, columns: int, memory: int, about: str = "") -> None:
        cells = rows * columns
        for key, n, most, text in (
            ("rows", rows, table_size.MAX_ROWS, f"{rows:,}줄"),
            ("columns", columns, table_size.MAX_COLUMNS, f"{columns:,}열"),
            ("cells", cells, table_size.MAX_CELLS, f"{cells:,}칸"),
            ("memory", memory, table_size.MAX_MEMORY, f"{memory / table_size.GIB:.2f}GB"),
        ):
            self.mark_criterion(key, about + text, n <= most, n / most)


def _report_too_big(gate: FileGate, e: Exception) -> bool:
    """크기 때문에 거절됐으면 어느 기준을 넘었는지 그린다."""
    size = getattr(e, "size", None)
    if not size:
        return False
    gate.mark_criterion("open", f"{gate.s.runner.fmt.upper()}, 표로 보임")
    rows, columns, memory, rough = size
    gate.mark_size(rows, columns, memory, "약 " if rough else "")
    return True


def _open_file(s: SubstepWork, gate: FileGate) -> tuple[Any, dict[str, Any]]:
    """표를 열고 크기를 기준에 견준다. 열 수 없거나 넘치면 끝낸다."""
    try:
        df, info = s.get_table()
    except TableReadError as e:
        if not _report_too_big(gate, e):
            gate.mark_criterion("open", "표로 읽을 수 없음", False)
        raise StopDiagnosisError(str(e)) from e
    gate.mark_criterion("open", f"{s.runner.fmt.upper()}, 표로 읽음")
    excel = info.get("format") in ("xlsx", "xls", "parquet")
    gate.mark_size(
        len(df), df.shape[1], table_size.estimate_memory(len(df), df.shape[1], len(s.runner.body), excel=excel)
    )
    s.save_decision(pii=find_pii_columns(df))  # AI 에게 앞 줄을 보이기 전에 가린다
    return df, info


def _find_flipped_name(info: dict[str, Any]) -> str | None:
    return next((t["name"] for t in info.get("tables") or [] if t["name"].endswith(TURNED)), None)


_WHERE = {  # 거절한 까닭 → (기준, 적을 말)
    "few_rows": ("rows", ""),
    "no_inputs": ("inputs", "없음"),
    "only_text": ("inputs", "긴 글뿐"),
    "no_target": ("outcome", "없음"),
    "pair_matrix": ("shape", "둘씩 짝지은 표"),
    "summary_report": ("shape", "요약한 표"),
}


async def _settle_file_questions(s: SubstepWork, gate: FileGate) -> bool:
    """질문을 모두 정한다. 그 답으로 분석할 수 없게 되면 어느 기준 때문인지 그리고 끝낸다."""
    try:
        done = await s.settle_questions()
        for a in s.asks:
            if a["id"] == "sheet":  # 다른 표를 고르면 그 표를 처음부터 본다. 무엇을 물었는지는 남긴다
                s.draft["sheet_ask"] = a
        return done
    except TableReadError as e:
        if not _report_too_big(gate, e):
            gate.mark_criterion("open", "표로 읽을 수 없음", False)
        raise
    except StopDiagnosisError:
        codes = [f["code"] for f in s.get_report()["findings"] if f["level"] == "reject"]
        key, value = next((_WHERE[c] for c in codes if c in _WHERE), ("outcome", "예측할 수 있는 분석이 아님"))
        gate.mark_criterion(key, value or gate.seen.get(key, {}).get("value", ""), False)
        raise


async def check_file(s: SubstepWork) -> None:
    """분석할 수 있는 표인지 여기서 모두 가린다. 안 되는 표에는 뒤 단계를 하나도 쓰지 않는다."""
    gate, size = FileGate(s), len(s.runner.body)
    s.save_decision(goal=s.runner.goal)
    mb = f"{size / 1024**2:,.1f}MB"
    share = size / table_size.MAX_FILE_BYTES
    if share > 1:  # 열어 보지도 않는다
        limit = table_size.MAX_FILE_BYTES // 1024**2
        gate.mark_criterion("bytes", mb, False, share, f"파일이 {mb}라 받을 수 있는 크기({limit}MB 이하)를 넘습니다.")
    gate.mark_criterion("bytes", mb, True, share)
    df, info = _open_file(s, gate)
    must = (info.get("table_question") or {}).get("must")
    changed = (s.draft["answers"].get("sheet") or {}).get("value") if not must else None
    if must:
        said = await s.run_once(
            "table", lambda: choose_table(s.runner.agent._ask_model, info, s.state.get("goal", "")), {}
        )
        if (said or {}).get("value"):
            s.hints["sheet"] = said
        if not await _settle_file_questions(s, gate):
            return
        df, info = _open_file(s, gate)
    elif changed:  # 처음 읽은 표로는 안 되어 다른 표를 골랐다. 그 표를 처음부터 다시 본다
        if s.draft.get("sheet_ask"):
            s.ask_person(s.draft["sheet_ask"])
        s.save_decision(answers={"sheet": changed})
        df, info = _open_file(s, gate)
    few = len(df) < MIN_ROWS
    if few and df.shape[1] <= MIN_ROWS and not _find_flipped_name(info):  # 뒤집어도 모자라다. AI 에게 묻지도 않는다
        _report_too_few(s, gate, len(df))
    if not await _check_table_shape(s, gate, df, info, changed or ""):
        return
    df, info = s.get_table()
    if len(df) < MIN_ROWS:
        _report_too_few(s, gate, len(df))
    if not await _settle_file_questions(s, gate) or not await _has_enough_columns(s, gate):
        return
    df, _ = s.get_table()
    s.add_check("크기", f"{len(df):,}줄 × {df.shape[1]}열. 받을 수 있는 범위 안")
    s.add_check("들어 있는 표", f"{max(1, len(info.get('tables') or []))}개")
    s.finish_substep("분석할 수 있는 표입니다.", f"분석 가능, {len(df):,}줄 × {df.shape[1]}열, {s.state['row']}씩 적음")


async def _has_enough_columns(s: SubstepWork, gate: FileGate) -> bool:
    """맞힐 열 하나와, 그것 말고 배우는 데 쓸 열이 하나는 있는지. 답을 기다리면 거짓."""
    report = s.get_report()
    usable = {*report["inputs"], *report["target_options"]}
    # 전화번호처럼 값의 모양이 뚜렷한 것은 묻지 않는다. 이름처럼 짐작으로 가린 것만 사람이 풀 수 있다
    hidden = [c for c in report["pii"] if any(q["id"] == f"pii:{c}" for q in report["questions"])]
    if len(usable) < 2 and hidden:  # 가린 열이 개인정보가 아니라면 분석할 수 있다
        a = s.ask_person(
            {
                "id": "hidden_needed",
                "chart": None,
                "title": f"{', '.join(hidden[:5])} 은(는) 개인정보인가요?",
                "guess": "네, 개인정보입니다",
                "suggest": "hide",
                "why": "개인정보로 보이는 열을 가리고 나니 살펴볼 열이 모자랍니다.",
                "options": [
                    {"value": "hide", "label": "네, 개인정보입니다"},
                    {"value": "keep", "label": "아니요, 개인정보가 아니니 분석에 씁니다"},
                ],
                "effects": {
                    "yes": "분석에 쓸 열이 모자라 여기서 끝냅니다.",
                    "unknown": "안전하게 개인정보로 보고 여기서 끝냅니다.",
                },
            }
        )
        if a is None:
            return False
        if a["value"] == "keep":
            s.save_decision(answers={f"pii:{c}": "keep" for c in hidden})
            if not await _settle_file_questions(s, gate):
                return False
            report = s.get_report()
            usable = {*report["inputs"], *report["target_options"]}
    options = report["target_options"]
    later = [q for q in report["questions"] if q["answer"] is None and q["blocking"]]
    if (len(usable) < 2 or not options) and later:  # 뒤에서 물을 답에 달렸다. 안 된다고 잘라 말하지 않는다
        s.add_check("배우고 맞힐 열", "아직 모자라 보임. 뒤에서 여쭤볼 답에 따라 생길 수 있음", UNSEEN, NOBODY)
        return True
    why = "맞힐 값으로 쓸 수 있는 열이 없습니다. 결과가 적힌 열을 넣어 다시 올려 주세요."
    gate.mark_criterion(
        "outcome", f"{len(options)}개" if options else "없음", bool(options), why="" if options else why
    )
    rest = len(usable) - 1
    why = "맞힐 열을 빼면 배우는 데 쓸 열이 없습니다. 결과에 영향을 줄 만한 열을 넣어 다시 올려 주세요."
    if report["pii"]:
        why += f" (개인정보로 보여 뺀 열: {', '.join(list(report['pii'])[:5])})"
    numbers = [c["name"] for c in report["columns"] if c["role"] == "id" and c["name"] not in report["pii"]]
    if numbers:
        why += f" (줄마다 값이 달라 번호로 보고 뺀 열: {', '.join(numbers[:5])})"
    gate.mark_criterion("inputs", f"맞힐 열 말고 {rest}개" if rest else "없음", rest > 0, why="" if rest else why)
    if len(options) <= 3 and s.get_table()[0].size <= 500_000:  # 무엇을 맞히든 안 되는 표(긴 글뿐 등)
        tried = [s.get_report(target=c)["verdict"] for c in options]
        if all(v["level"] == "reject" for v in tried):
            gate.mark_criterion("inputs", "쓸 수 없음", False, why=tried[0]["reasons"][0])
    return True


def _report_too_few(s: SubstepWork, gate: FileGate, rows: int) -> None:
    report = s.get_report()
    why = (report["verdict"]["reasons"] or [""])[0] if report["verdict"]["level"] == "reject" else ""
    why = why or f"분석할 줄이 {rows}개뿐입니다(최소 {MIN_ROWS}개). 줄을 더 모아 다시 올려 주세요."
    gate.mark_criterion("rows", f"{rows}줄", False, rows / table_size.MAX_ROWS, why)


async def _check_table_shape(s: SubstepWork, gate: FileGate, df: Any, info: dict[str, Any], table: str = "") -> bool:
    """실제 기록을 하나씩 적은 표인지 본다. 달리 볼 점이 있을 때만 묻는다. 답을 기다리면 거짓.

    table: 바꿔 고른 표. 앞 표에 한 답을 쓰지 않는다.
    """
    tail = f":{table}" if table else ""
    turned = str(info.get("sheet") or "").endswith(TURNED)
    middle = df.iloc[len(df) // 2 :]  # 앞 줄만 예시로 채운 양식도 있다
    filled, first = await _ask_what_rows_are(s, df, middle, tail)
    row = shorten_line(first.get("row")) or "기록 하나"
    options = {
        "record": f"실제로 있었던 일을 하나씩 적었습니다 ({row})",
        "grouped": "여러 건을 더하거나 평균 낸 숫자입니다",
        "flipped": "행과 열이 뒤바뀌어 있습니다 (한 건이 가로 줄이 아니라 세로 열에 적혀 있음)",
        "fixed": "사람이 정해 둔 값이거나, 아직 채우지 않은 양식입니다 (요금표, 기준표, 부품·제품 목록)",
        "planned": "앞으로 할 일을 미리 적었습니다 (일정표, 예약 목록)",
    }
    if turned:  # 이미 뒤집어 읽었다
        options.pop("flipped")
    shape = first.get("shape") if first.get("shape") in options else "record"
    s.add_chart("shape", charts.make_row_shape_chart(shape))
    doubt = _find_odd_shape(s, df, first, shape, filled)
    chosen = (s.draft["answers"].get("sheet") or {}).get("how") == "no"  # 뒤집지 않은 표를 사람이 직접 골랐다
    if shape == "record" and not turned and not chosen and _find_flipped_name(info):
        shape = "flipped"
        doubt = shape, "한 줄에 한 항목이 가로로 이어지고, 열마다 여러 단위의 값이 섞여 있습니다."
    if not doubt and not s.draft["ask_all"]:  # 달리 볼 점이 없다. 묻지 않고 보여 주기만 한다
        number = _find_row_number_column(s, df, info)
        gate.mark_criterion("shape", f"{row}씩 적음")
        s.add_check(
            "무엇을 하나씩 적은 표인가",
            row + (f". '{number}' 이(가) 줄마다 다름" if number else ". 합치거나 뒤바뀐 표로 보이는 점이 없음"),
            MADE if number else GUESS,
            AI,
        )
        s.save_decision(first=first, row=row, row_by="number" if number else "ai")
        return True
    suspect, why = doubt or ("", "")
    shape, agreed, a = _ask_row_shape(s, suspect, first, shape, options, tail, why)
    if a is None:
        return False
    # '모름'은 AI 판단으로 진행하라는 답이다. 계산과 AI 가 함께 분석할 수 없다고 본 표를 끝까지 끌고 가지 않는다
    said = a["value"] if a["how"] != "unknown" else shape if agreed else "record"
    s.add_chart("shape", charts.make_row_shape_chart(said))
    if a["how"] == "unknown" and said == "record":
        s.save_decision(unknowns={"row_shape": "실제 기록을 적은 표인지"})
    if a.get("text"):
        row = a["text"]
    row = _apply_row_shape(s, said, info, gate, row)
    gate.mark_criterion("shape", "확인 못 함" if a["how"] == "unknown" else f"{row}씩 적음")
    # 방금 확인한 것을 뒤 단계에서 다른 말로 또 묻지 않는다
    combined = suspect in ("cross", "rates")  # '모름' 이면 약속한 대로 기록으로 보고 가되 확인 못 함으로 남긴다
    same = {"summary_table": "records", **({"grid": "records"} if combined else {})}
    s.save_decision(first=first, row=row, row_by="person", answers=same)
    # 답을 따르되, 계산으로 본 의심은 판정까지 남긴다. AI 만 달리 본 것은 사람이 바로잡은 것이다
    if said == "record" and a["how"] != "unknown" and suspect and first.get("shape") in ("record", "planned", None, ""):
        s.save_decision(doubted=why)
    return True


def _apply_row_shape(s: SubstepWork, said: str, info: dict[str, Any], gate: FileGate, row: str) -> str:
    """뒤바뀐 표는 바로 세워 다시 읽고, 기록이 아닌 표는 까닭을 적고 멈춘다."""
    if said == "flipped":
        s.save_decision(answers={"sheet": _find_flipped_name(info) or turned_name(info.get("sheet"))})
        try:
            _open_file(s, gate)
        except StopDiagnosisError as e:
            # 바로 세우면 기록 수도 모자란 표에 '열을 빼라'고 하면, 다시 올려도 또 거절된다
            turned = next((t for t in info.get("tables") or [] if t["name"].endswith(TURNED)), None)
            rows = int(turned["rows"]) if turned else MIN_ROWS
            why = (
                f"바로 세우면 기록이 {rows:,}줄뿐이라 분석할 수 없습니다(최소 {MIN_ROWS}줄). 기록을 더 모아 주세요."
                if rows < MIN_ROWS
                else f"바꿔서 읽어 보았지만 쓸 수 없습니다. {e}"
            )
            raise StopDiagnosisError(f"행과 열이 뒤바뀐 표입니다. {why}") from e
        s.add_check("표의 모양", "행과 열을 바꿔 읽었습니다", OK, PERSON)
        row = "기록 하나"
    elif said != "record":
        gate.mark_criterion(
            "shape",
            {"grouped": "묶어 센 표", "fixed": "정해 둔 값", "planned": "앞으로 할 일"}[said],
            False,
            why=SHAPES[said],
        )
    return row


def _ask_row_shape(
    s: SubstepWork, suspect: str, first: dict[str, Any], shape: str, options: dict[str, str], tail: str, why: str
) -> tuple[str, bool, dict[str, Any] | None]:
    """달리 볼 점이 있는 표가 실제 기록이 맞는지 사람에게 묻는다. (짐작한 모양, 짐작을 권했는지, 답)을 준다."""
    # 날짜가 모두 앞날이어도 만기일·다음 점검일만 적은 실제 기록일 수 있다. AI 도 그렇게 볼 때만 계획표를 권한다
    sided = suspect != "planned" or first.get("shape") == "planned"
    # 여러 건을 모아 계산한 값이 보이는데 '실제 기록'을 권하면, 까닭과 반대되는 답을 고르게 된다
    # 정해 둔 표로 보면서도 실제로 잰 열이 있다고 하면 스스로 어긋난 것이다. '네' 한 번으로 좋은 표가 끝나지 않게 한다
    mixed = suspect == "nothing" or suspect == "fixed" and bool(_describe_happened(first))
    if suspect == "tested":  # 이름과 값이 셋 넘게 맞은 것이라 계산이 더 믿을 만하다. 까닭과 반대인 답을 권하지 않는다
        shape = "grouped"
    agreed = (
        not (suspect in ("rates", "cross") and shape == "record")
        and suspect != "rates"
        and not (suspect == "grouped" and shape == "record")
        and not mixed
        and sided
        and (suspect == "tested" or first.get("shape") == shape or shape == "record" and first.get("shape") in options)
    )
    a = s.ask_person(
        {
            "id": f"row_shape{tail}",
            "chart": None,
            "title": ASK_SHAPE[suspect],
            # 지점마다 규모가 다른 표도 뒤바뀐 표처럼 보인다 — 계산과 AI 가 같게 볼 때만 그쪽을 권한다
            "guess": options[shape] if agreed else "",
            "suggest": shape if agreed else None,
            "why": why,
            "options": [{"value": k, "label": v} for k, v in options.items()],
            "effects": {
                "yes": "분석할 수 있는 표라 이대로 갑니다."
                if shape == "record"
                else "행과 열을 바꿔 읽어 보고, 그래도 안 되면 여기서 끝냅니다."
                if shape == "flipped"
                else "분석할 수 없는 표라 까닭을 알려 드리고 여기서 끝냅니다.",
                "unknown": "실제 기록으로 보고 가되 '확인 못 함'으로 적습니다."
                if not agreed or shape == "record"
                else "AI 가 본 대로 진행합니다. "
                + ("행과 열을 바꿔 읽습니다." if shape == "flipped" else "분석할 수 없는 표로 보고 여기서 끝냅니다."),
            },
        }
    )
    return shape, agreed, a


async def _ask_what_rows_are(s: SubstepWork, df: Any, middle: Any, tail: str) -> tuple[float, dict[str, Any]]:
    """표의 첫 줄과 가운데 줄을 보이고, 무엇을 하나씩 적은 표인지 AI 에게 묻는다. (채운 칸의 비율, 답)을 준다."""
    lines = [list(map(str, df.columns)), *take_first_rows(s, df, 4), ["(가운데 줄)"], *take_first_rows(s, middle, 2)]
    some = df.iloc[:: max(1, len(df) // 2000)]
    filled = float((some.notna() & (some != "")).to_numpy().mean())
    task = FIRST_TASK.format(
        rows="\n".join(" | ".join(r)[:600] for r in lines), n=f"{len(df):,}", filled=f"{filled:.0%}"
    )
    first = await s.ask_ai(f"first{tail}", task, 260, must="shape")
    if first.get("shape") in ("record", "fixed"):  # 답이 길어 잘리면 일어난 일이 많다는 뜻이라 의심하지 않는다
        listed = "\n".join(" | ".join(r)[:600] for r in lines)
        seen = await s.ask_ai(f"happened{tail}", HAPPENED_TASK.format(rows=listed), 100, must="happened")
        if isinstance(seen.get("happened"), list):  # 물음에 든 예시를 베껴, 표에 없는 열을 적기도 한다
            seen = {**seen, "happened": _keep_names_in_table(seen["happened"], df)}
        first = {**first, **seen}
        if first.get("happened") and df.shape[1] <= 30 and not _has_dates(s, df):
            # 날짜가 없는 표는 자리·물건을 늘어놓은 목록일 수 있다. 거리를 '잰 값'으로 읽기 쉬워 달리 묻는다
            paper = await s.ask_ai(
                f"paper{tail}", PAPER_TASK.format(rows=listed), 40 + 14 * df.shape[1], must="columns"
            )
            kinds = paper.get("columns")
            if isinstance(kinds, dict) and len(kinds) >= 0.8 * df.shape[1]:
                if all(str(v).strip() == "paper" for v in kinds.values()):
                    first["happened"] = []
    if first.get("shape") == "record":
        # '기록이 맞나'를 물으면 거의 늘 맞다고 한다. 자료의 설명을 떼고 표만 보여, 무엇인지 고르게 한다
        listed = "\n".join(" | ".join(r)[:500] for r in lines)
        ask = lambda: s.runner.agent._ask_model(JUDGE_RULES, NATURE_TASK.format(rows=listed, n=f"{len(df):,}"), 200)  # noqa: E731
        nature = await s.run_once(f"nature{tail}", ask, {})
        if isinstance(nature, dict) and (other := NATURES.get(str(nature.get("is")))):
            first = {**first, "shape": other, "shape_why": nature.get("why")}
    return filled, first


def _find_odd_shape(
    s: SubstepWork, df: Any, first: dict[str, Any], shape: str, filled: float
) -> tuple[str, str] | None:
    """실제 기록을 하나씩 적은 표가 아닐 수 있는 점과 그 근거. (무엇으로 보이나, 근거). 없으면 None.

    AI 는 앞과 가운데의 몇 줄만 본다. 모든 줄로 계산한 것을 함께 본다.
    """
    ahead = measure_future_share(df, s.runner.today or f"{date.today()}")
    if any(x["filled"] >= 0.9 for x in ahead) and all(x["ahead"] >= 0.95 for x in ahead):
        return "planned", (
            f"적힌 날짜({', '.join(x['column'] for x in ahead[:3])})가 거의 모두 오늘보다 뒤입니다. "
            f"가장 이른 날짜가 {min(x['first'] for x in ahead)} 입니다. "
            "앞으로 할 일만 적었다면 배울 결과가 없습니다. "
            "만기일이나 다음 점검일처럼 앞날의 날짜가 함께 적힌 실제 기록이라면 분석할 수 있습니다."
        )
    if first.get("shape") not in SHAPES_SEEN:
        return "", "AI 가 이 표를 읽지 못했습니다. 무엇을 적은 표인지 알려 주세요."
    if shape != "record":
        why = f"AI 가 그렇게 본 까닭: {shorten_line(first.get('shape_why')) or '적지 않음'}"
        if shape == "fixed" and _describe_happened(first):
            why += f" 다만 '{_describe_happened(first)}' 은(는) 실제로 재거나 겪은 결과일 수 있습니다."
        return shape, why
    if first.get("happened") == []:
        return "nothing", (
            "적힌 열이 모두 미리 정해 두거나 붙인 것(이름·번호·분류·규격)으로 보입니다. "
            "실제로 재거나 겪은 결과를 적은 열을 찾지 못했습니다. 결과가 적혀 있지 않으면 맞힐 것이 없습니다."
        )
    for f in s.get_report()["findings"]:
        if f["code"] in SUMMARY_SIGNS:
            return "grouped", f["text"]
    if tested := find_test_results(df):
        return "tested", (
            f"{', '.join(tested.values())} 은(는) 여러 건을 모아 통계 검정을 마쳐야 나오는 값입니다. "
            "검정 결과를 모은 표라면 한 건 한 건의 기록이 남아 있지 않습니다."
        )
    if filled < 0.5:
        return "fixed", f"값이 적힌 칸이 {filled:.0%}뿐이라, 아직 채우지 않은 양식일 수 있습니다."
    if found := find_worked_out(df):
        keys, value = found
        return "rates", (
            f"{', '.join(keys)} 의 조합이 한 번씩만 나오고, '{value}' 은(는) 한 건에서 잰 값이 아니라 여러 건을 모아 "
            "계산한 비율이나 평균으로 보입니다."
        )
    if cross := find_full_cross(df):
        return "cross", (
            f"{', '.join(cross)} 의 조합이 거의 빠짐없이 한 번씩만 나옵니다. "
            "조합마다 몇 건인지 센 표나 요금표일 수도 있고, 조합마다 한 번씩 시험한 기록일 수도 있습니다."
        )
    return None


def _has_dates(s: SubstepWork, df: Any) -> bool:
    """때를 적은 열이 있는지. 언제 있었던 일인지 적혀 있으면 목록이 아니라 기록이다."""
    kinds = {c["name"] for c in s.get_report()["columns"] if c.get("kind") == "date"}
    return bool(kinds) or any(_SAYS_WHEN.search(str(c)) for c in df.columns)


_SAYS_WHEN = re.compile(
    r"날짜|일자|일시|시각|연도|년도|(?:^|[_\s])(?:년|월|일|date|day|month|year|week|time)(?:$|[_\s])", re.I
)


def _keep_names_in_table(names: list[Any], df: Any) -> list[str]:
    """AI 가 적은 이름 가운데 표에 있는 열. 단위나 띄어쓰기를 빼고 적은 것은 봐준다."""

    def normalize_name(x: Any) -> str:
        return re.sub(r"[\W_]+", "", str(x)).casefold()

    found = []
    for n in names:
        # 'amount (금액)', 'amount: 금액', "'amount' 열" 처럼 설명을 붙여 적기도 한다
        short = re.sub(r"\s*(?:열|칼럼|컬럼|column)\s*$", "", re.split(r"[(:]", str(n))[0])
        said = {normalize_name(n), normalize_name(short)} - {""}
        close = [
            str(c)
            for c in df.columns
            if normalize_name(c) in said or normalize_name(re.split(r"[_(\[]", str(c))[0]) in said
        ]
        found += close[:1]
    return list(dict.fromkeys(found))


def _describe_happened(first: dict[str, Any]) -> str:
    """AI 가 '일이 일어나면서 적은 열'로 꼽은 것. 없다고 하면 빈 글."""
    said = first.get("happened")
    return shorten_line(said[0], 60) if isinstance(said, list) and said else ""


def keep_data_rows(df: Any, info: dict[str, Any]) -> Any:
    """합계 줄과 설명 줄을 뺀, 실제 기록이 적힌 줄."""
    other = {*(info.get("note_rows") or []), *(info.get("total_rows") or [])}
    return df.drop(index=[i for i in other if i in df.index]) if other else df


def _find_row_number_column(s: SubstepWork, df: Any, info: dict[str, Any]) -> str:
    """줄마다 다른 번호가 적힌 열. 0 이나 1 부터 이어지는 줄 번호는 어떤 표에나 붙일 수 있어 근거로 치지 않는다."""
    rows = keep_data_rows(df, info)
    for c in (c["name"] for c in s.get_report()["columns"] if c["role"] == "id"):
        v = rows[c]
        if v.isna().any() or not v.is_unique or is_number(v) and v.min() in (0, 1) and v.max() - v.min() + 1 == len(v):
            continue
        return c
    return ""


async def check_reading(s: SubstepWork) -> None:
    if not await s.settle_questions():
        return
    df, info = s.get_table()
    question = info.get("table_question") or {}
    if info.get("encoding"):
        s.add_check("글자 방식", info["encoding"])
    if info.get("sheet"):
        picked = question.get("must") and (s.state.get("answers") or {}).get("sheet")
        s.add_check("읽은 표", info.get("sheet_label") or info["sheet"], OK, PERSON if picked else CALC)
    row = info.get("header_row")
    s.add_check("제목 줄", f"{row}번째 줄, 이름 {df.shape[1]}개" if row else f"이름 {df.shape[1]}개")
    s.show_findings()
    s.add_table("표의 앞 줄", list(map(str, df.columns)), take_first_rows(s, df, 5), fold=False)
    s.finish_substep(f"제목 {df.shape[1]}개와 {len(df):,}줄을 읽었습니다.", f"{len(df):,}줄 × {df.shape[1]}열로 읽음")


HOW_FILES_MEET = {
    "stack": "아래로 이어 붙임",
    "join": "옆으로 합침",
    "link": "합치지 않고 연결만 해 둠",
    "skip": "쓰지 않음",
}


async def join_files(s: SubstepWork) -> None:
    """함께 올린 파일마다 넷 중 하나로 정한다: 아래로 잇기, 옆으로 합치기, 연결만 해 두기, 쓰지 않기."""
    before, info = s.get_table()
    if told := info.get("described"):
        names = "', '".join(told["files"])
        s.add_check("열의 뜻을 적은 설명표", f"'{names}'. 기록이 아니라 잇지 않고, 적힌 말을 열의 뜻으로 씀", OK)
    if not await _has_files_to_join(s, info):
        return
    stacked = info.get("stacked") or []
    if stacked:
        if not _ask_stacked_files(s, info, stacked):
            return
    if not await _settle_join_ways(s):
        return
    df, info = s.get_table()
    links: dict[str, Any] = dict(s.state.get("rewritten") or {})
    _record_join_ways(s, info, links)
    _report_unmatched_rows(s, info)
    s.save_decision(links=links)
    s.add_chart("files", _make_files_chart(s))
    if len(df) == len(before) and df.shape[1] > before.shape[1]:
        s.add_check("합친 뒤 줄 수", f"{len(df):,}줄. 합치기 전과 같음")
    s.show_findings()
    added = df.shape[1] - before.shape[1]
    s.finish_substep(
        f"{len(df):,}줄 × {df.shape[1]}열을 봅니다."
        + (f" 열 {added}개가 옆으로 붙었습니다." if added > 0 else "")
        + (f" 연결만 해 둔 파일은 {len(links)}개입니다." if links else ""),
        f"{len(df):,}줄 × {df.shape[1]}열 · 연결만 {len(links)}개",
    )


def _record_join_ways(s: SubstepWork, info: dict[str, Any], links: dict[str, Any]) -> None:
    """파일마다 정해진 것을 적고, 연결만 해 둔 파일을 모은다."""
    for o in info.get("combine_offers") or []:
        qid = f"combine:{o['part']}"
        if o["part"] in links:  # 고쳐 적은 줄이라고 이미 정했다
            continue
        how = _read_join_way(s, o)
        text = HOW_FILES_MEET[how]
        if how == "join":
            text += f". '{key_label(o['key'])}' 로 짝을 찾은 줄 {o['match']:.0%}"
            if period := o.get("period"):
                text += f". '{period['date']}' 이(가) 든 기간의 줄을 붙임"
            if twice := o.get("twice"):
                names = ", ".join(twice["keys"][:5]) + (" 등" if len(twice["keys"]) > 5 else "")
                text += f". 두 번 적힌 {names} 은(는) " + (
                    f"{twice['by']} 이(가) 늦은 줄의 값을 붙임" if twice["by"] else "두 줄이 똑같아 한 번만 붙임"
                )
        if how == "link":
            links[o["part"]] = {
                "key": o["key"],
                "other_key": o.get("other_key") or o["key"],
                "kind": o["kind"],
                "rows": o["rows"],
            }
            text += f". '{key_label(o['key'])}' 로 이어짐"
        s.add_check(o["part"], text, *s.find_who_decided(qid))


async def _settle_join_ways(s: SubstepWork) -> bool:
    """파일마다 옆으로 붙일지, 연결만 해 둘지 묻는다. 답을 기다리면 거짓."""
    for _ in range(20):  # 이은 뒤에 새로 이을 길이 보이는 파일이 있어, 물을 때마다 짐작을 다시 적는다
        offers = s.get_table()[1].get("combine_offers") or []
        s.hints.update({f"combine:{o['part']}": _guess_join_way(o) for o in offers})
        for o in offers:  # 붙이고 나면 어디서 온 값인지 잊는다. 계산해 둔 열은 여기서 적어 둔다
            for w in o.get("worked") or []:
                text = f"'{o['part']}' 의 이 열은 '{w['of']}' 을(를) 번호마다 {w['how']} 값과 같음"
                s.save_decision(worked={f"{o['part']}|{w['column']}": {"of": w["of"], "text": text}})
        s.add_chart("files", _make_files_chart(s))
        known = len(s.state.get("answers") or {})
        if await s.settle_questions():
            break
        if len(s.state.get("answers") or {}) == known:
            return False
    return True


def _ask_stacked_files(s: SubstepWork, info: dict[str, Any], stacked: list[dict[str, Any]]) -> bool:
    """열이 똑같은 파일을 아래로 이어 붙일지 묻는다. 답을 기다리면 거짓."""
    # 앞 파일의 줄을 값만 고쳐 다시 적은 파일은 새 기록이 아니다. 이어 붙이면 같은 일이 두 번 들어간다
    rewritten = info.get("stacked_rewritten") or []
    fixed = {x["name"] for x in rewritten}
    first = [x["name"] for x in stacked if x["name"] not in fixed]
    keep = combine_name({"stack": first}) if len(first) > 1 else first[0]
    added = sum(x["all"] - x["rows"] for x in rewritten)  # 앞 파일에 없던 번호. 함께 빼면 안 된다
    # 몇 줄만 다시 적었으면 고친 것으로, 거의 모두 다시 적었거나 새 번호도 있으면 새로 적은 기록으로 짐작한다.
    # 날짜까지 모두 새로 적었으면 다시 찾아온 사람일 수 있다. 모르면서 그 줄을 빼지 않는다
    few = bool(rewritten) and not added and all(x["covered"] < 0.5 and not x["dated"] for x in rewritten)
    s.add_chart("files", _make_files_chart(s))
    again = info.get("stacked_again") or 0
    other = [f"{x['part']} 의 '{x['from']}' → '{x['to']}'" for x in info.get("renamed_to_stack") or []]
    a = s.ask_person(
        {
            "id": "stacked",
            "title": f"열이 {'이름 몇 개만 빼고 ' if other else ''}똑같은 파일 {len(stacked)}개입니다. "
            "아래로 이어 붙여 한 표로 볼까요?",
            "guess": "" if rewritten else "네, 이어 붙입니다",
            "suggest": None if rewritten else "stack",
            "chart": None,
            "why": " / ".join(f"{x['name']} {x['rows']:,}줄" for x in stacked)
            + "".join(f". {_describe_rewritten(x).rstrip('.')}" for x in rewritten)
            + (
                f". 두 파일에 똑같이 들어 있는 줄이 {again:,}개 있습니다. 같은 기록이 두 번 세어질 수 있습니다."
                if again
                else "."
                if rewritten
                else ". 파일끼리 똑같은 줄은 없습니다."
            )
            + (
                f" 값의 모양과 크기가 비슷해 이름만 다른 같은 열로 보았습니다: {', '.join(other[:6])}." if other else ""
            ),
            "options": [
                *(
                    [
                        {
                            "value": "rewritten",
                            "label": f"고쳐 적은 줄입니다. {', '.join(first)} 만 보고, 고친 줄이 있다고 적어 둡니다"
                            + (f" (앞 파일에 없던 {added:,}줄도 이번 분석에서 빠집니다)" if added else ""),
                        }
                    ]
                    if rewritten
                    else []
                ),
                {
                    "value": "stack",
                    "label": "서로 다른 기록입니다. 이어 붙입니다" if rewritten else "네, 이어 붙입니다",
                },
                *({"value": x["name"], "label": f"{x['name']} 만 봅니다"} for x in stacked),
            ],
            "effects": {
                "yes": "이어 붙이고, 줄마다 어느 파일에서 왔는지 적습니다. 겹친 줄은 지우지 않습니다.",
                "unknown": f"{', '.join(first)} 만 보고, 고친 줄은 적어 둡니다."
                if few
                else "이어 붙이고 '추정'으로 적습니다."
                + (" 두 번 적힌 번호가 있다고 함께 적습니다." if rewritten else ""),
            },
        }
    )
    if a is None:
        return False
    if few and a["value"] is None:  # 모르면 두 번 세지 않는 쪽으로 간다. 앞 파일의 번호는 하나도 빠지지 않는다
        a = {**a, "value": "rewritten"}
    _apply_stacked_answer(s, a, keep, fixed, rewritten, stacked, first)
    if other and a["value"] in (None, "stack"):
        s.add_check(
            "이름만 다른 열", f"같은 열로 보고 이름을 맞춤: {', '.join(other[:6])}", *s.find_who_decided("stacked")
        )
    if again:
        s.add_check("파일끼리 똑같은 줄", f"{again:,}줄. 지우지 않고 2단계에 알림", WARN)
    return True


async def _has_files_to_join(s: SubstepWork, info: dict[str, Any]) -> bool:
    """합칠 파일이 있는지. 없으면 그렇다고 적고 이 단계를 끝낸다."""
    if not info.get("combine_offers") and not info.get("stacked"):
        if not await s.settle_questions():
            return False
        rest = [
            t["name"]
            for t in info.get("tables") or []
            if t["kind"] in ("sheet", "file", "part") and t["name"] != info.get("sheet")
        ]
        if rest:  # 이어지는 열이 하나도 없는 시트 — 말없이 빼지 않는다
            names = ", ".join(rest[:6]) + (f" 외 {len(rest) - 6}개" if len(rest) > 6 else "")
            s.add_check("쓰지 않는 표", f"{names}. 고른 표와 이어지는 열이 없음", WARN)
            s.show_findings()
            s.finish_substep(
                f"고른 표만 봅니다. 나머지 표 {len(rest)}개는 이어지는 열이 없어 쓰지 않습니다.",
                f"표 {len(rest)}개는 쓰지 않음",
            )
            return False
        s.add_check("함께 올린 다른 파일", "없음. 합칠 것이 없음")
        s.show_findings()
        s.finish_substep("파일이 하나라 합칠 것이 없습니다.", "합치지 않음")
        return False
    return True


def _apply_stacked_answer(
    s: SubstepWork,
    a: dict[str, Any],
    keep: str,
    fixed: set[str],
    rewritten: list[dict[str, Any]],
    stacked: list[dict[str, Any]],
    first: list[str],
) -> None:
    """열이 같은 파일을 이을지, 하나만 볼지 들은 답을 적는다."""
    if a["value"] == "rewritten":
        s.save_decision(answers={"sheet": keep, **{f"combine:{n}": "skip" for n in fixed}})
        # 버린 것이 아니다. 어느 줄을 바꿔 넣을지 알 수 있게 번호와 함께 넘긴다
        s.save_decision(
            rewritten={
                x["name"]: {"key": x["key"], "other_key": x["key"], "kind": "rewritten", "rows": x["rows"]}
                for x in rewritten
            }
        )
    elif a["value"] not in (None, "stack"):
        rest = {f"combine:{x['name']}": "skip" for x in stacked if x["name"] != a["value"]}
        s.save_decision(answers={"sheet": a["value"], **rest})
    how = {None: "이어 붙임", "stack": "이어 붙임", "rewritten": f"{', '.join(first)} 만 봄"}
    s.add_check("열이 같은 파일", how.get(a["value"], f"{a['value']} 만 봄"), *s.find_who_decided("stacked"))
    for x in rewritten:
        text = _describe_rewritten(x) + (" 고친 줄이라고 적어 다음 단계에 넘김" if a["value"] == "rewritten" else "")
        s.add_check(f"다시 적은 줄: {x['name']}", text, WARN)
        s.save_decision(relations={f"rewritten:{x['name']}": {"columns": [x["key"]], "text": text, "warn": True}})


def _report_unmatched_rows(s: SubstepWork, info: dict[str, Any]) -> None:
    """붙는 파일에만 있어 들어가지 않은 줄(오지 않은 예약 등). 말없이 버리면 무엇을 뺀 자료인지 아무도 모른다."""
    for j in (info.get("combined") or {}).get("joined") or []:
        n, rows = j.get("left_over") or 0, j.get("rows") or 0
        if n < max(1, 0.01 * rows):
            continue
        text = (
            f"{rows:,}줄 가운데 {n:,}줄({n / rows:.0%})은 '{key_label(j['key'])}' 의 짝이 기준 표에 없어 넣지 않음. "
            "일이 일어나지 않은 줄(오지 않은 예약 등)인지, 기준 표에서 빠진 기록인지 볼 것"
        )
        s.add_check(f"{j['part']} 에만 있는 줄", text, WARN if n >= max(20, 0.05 * rows) else GUESS)
        s.save_decision(
            relations={f"left_over:{j['part']}": {"columns": [], "text": f"{j['part']}: {text}", "warn": False}}
        )


def _describe_rewritten(x: dict[str, Any]) -> str:
    names = ", ".join(x["columns"][:4]) + (f" 외 {len(x['columns']) - 4}개" if len(x["columns"]) > 4 else "")
    new = x["all"] - x["rows"]
    return (
        f"'{x['name']}' 의 {x['all']:,}줄 가운데 {x['rows']:,}줄은 '{x['of']}' 에 이미 있는 '{x['key']}' 입니다"
        + (f"(나머지 {new:,}줄은 새 번호)" if new else "")
        + f". 그 가운데 {x['changed']:,}줄은 {names} 의 값이 다릅니다. "
        f"고쳐 적은 줄이라면 이어 붙일 때 같은 '{x['key']}' 이(가) 두 번 들어갑니다."
    )


def _guess_join_way(o: dict[str, Any]) -> dict[str, str]:
    """계산으로 본 파일 사이의 관계 → 짐작. AI 의 느낌이 아니라 짝이 맞는 정도로 정한다."""
    if o["kind"] == "join":
        if worked := {w["column"] for w in o.get("worked") or []}:  # 답을 평균 낸 열일 수 있다. 붙이기를 권하지 않는다
            return {"value": "link" if set(o["columns"]) - worked else "skip", "why": ""}
        sure = (
            max(o["match"], (o.get("lonely") or {}).get("match", 0)) >= GOOD_MATCH  # 번호가 없는 줄만 짝이 없어도 된다
            and not o.get("serial")
            and not o.get("loose")
            and not o.get("digits")
            and not (o.get("period") and not o["period"]["end"])  # 시작일만 있으면 쌓인 기록일 수도 있다
        )  # 숫자만 맞은 열은 우연일 수 있다
        return {"value": "join" if sure else "link", "why": ""}
    if o["kind"] == "stack":
        return {"value": "stack" if o.get("same") else "skip", "why": ""}
    return {"value": "link" if o["kind"] in LINKED else "skip", "why": ""}


def _read_join_way(s: SubstepWork, o: dict[str, Any], open_: str = "skip") -> str:
    """그 파일을 어떻게 하기로 했나. 모름이면 합치지 않는다. 관계가 있으면 연결만 해 둔다."""
    qid = f"combine:{o['part']}"
    said = (s.state.get("answers") or {}).get(qid)
    if said in HOW_FILES_MEET:
        return said
    if qid not in s.draft["answers"]:
        return open_
    return "link" if o["kind"] in (*LINKED, "join") else "skip"


def _make_files_chart(s: SubstepWork) -> dict[str, Any]:
    """기준 파일과 다른 파일이 어떻게 만나는지."""
    df, info = s.get_table()
    items = [{"name": x["name"], "rows": x["rows"], "how": "stack", "text": ""} for x in info.get("stacked") or []]
    for o in info.get("combine_offers") or []:
        how = _read_join_way(s, o, "ask")
        key = o.get("key")
        text = f"{key_label(key)}" if key else ""
        items.append(
            {
                "name": o["part"],
                "rows": o["rows"],
                "how": how,
                "text": text,
                "match": o.get("match"),
            }
        )
    base = label_of(base_of(info["sheet"])) if not info.get("stacked") else "이어 붙인 표"
    return charts.make_file_join_chart(base, len(df), items)


async def check_column_formats(s: SubstepWork) -> None:
    if not await s.settle_questions():
        return
    kinds = group_columns_by_kind(s.get_table()[0], s.get_report()["columns"])
    for kind, names in kinds.items():
        s.add_check(
            f"{kind} 열 {len(names)}개", ", ".join(names[:12]) + (f" 외 {len(names) - 12}개" if len(names) > 12 else "")
        )
    s.add_chart(
        "kinds",
        charts.make_tile_chart(
            "열 하나가 조각 하나입니다", [(k, KIND_TONES.get(k, "off"), v) for k, v in kinds.items()]
        ),
    )
    s.show_findings()
    said = " · ".join(f"{k} {len(v)}" for k, v in kinds.items())
    s.finish_substep(f"열의 형식은 {said} 입니다.", said)


async def check_personal_data(s: SubstepWork) -> None:
    if not await s.settle_questions():
        return
    hidden = s.get_report()["pii"]
    seen = [str(c) for c in s.get_table()[0].columns]
    s.add_chart(
        "hidden",
        charts.make_tile_chart(
            "값을 가린 열",
            [
                ("값을 가림", "warn", [c for c in seen if c in hidden]),
                ("그대로 봄", "off", [c for c in seen if c not in hidden]),
            ],
        ),
    )
    s.add_check("이름·값의 모양을 본 열", f"{s.get_table()[0].shape[1]}개 모두")
    for c, kind in hidden.items():
        s.add_check(c, f"{kind}(으)로 보여 화면과 AI 에 값을 가림", OK if f"pii:{c}" in s.draft["answers"] else GUESS)
    s.show_findings(skip=("pii",))
    s.finish_substep(
        f"가린 열: {', '.join(hidden)}" if hidden else "가릴 열을 찾지 못했습니다. 열의 뜻을 안 뒤에 한 번 더 봅니다.",
        f"가린 열 {len(hidden)}개",
    )


def keep_filled_rows(s: SubstepWork, df: Any) -> Any:
    """아직 결과를 적지 않은 줄로 밝혀진 것을 뺀 표. 그 줄의 0 을 두고 또 '이상하다'고 말하지 않는다. 표는 그대로다."""
    gone = s.state.get("not_yet")
    if not gone or gone["date"] not in df:
        return df
    return df[~(convert_to_dates(df[gone["date"]]) >= pd.Timestamp(gone["from"]))]
