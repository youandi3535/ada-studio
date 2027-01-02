"""정답이 새는 열을 열마다 묻는다 — 예측하기 전에 이미 아는 값인지."""

from __future__ import annotations

from typing import Any

import pandas as pd

from pipelines.tabular_ml.diagnosis.column_names import find_nameless, get_display_name, get_person_meaning
from pipelines.tabular_ml.diagnosis.diagnosis_report import ASK_PERSON, UNKNOWN, DiagnosisReport, join_names
from pipelines.tabular_ml.diagnosis.leak_checks import FORMULA
from pipelines.tabular_ml.diagnosis.target_checks import NOTABLE, check_target, look_for_leak

WORKED_OUT = "함께 정해지는 값이면 예측이 아니라 계산이 됩니다."


def ask_leaks(
    r: DiagnosisReport,
    work: pd.DataFrame,
    target: str,
    inputs: list[str],
    ids: list[str],
    kind: str,
    memo: dict[Any, dict[str, Any]] | None,
    late: dict[str, str],
    all_at_once: bool = False,
    made: list[dict[str, Any]] | None = None,
    firm: dict[str, str] | None = None,
) -> tuple[list[str], set[str], dict[str, Any], dict[str, str], set[str]]:
    """정답이 새는 열을 찾아 열마다 묻는다. (남는 입력 열, 뺄 열, 타깃 점검 결과, 약하게 의심한 열과 이유, 물은 열).

    all_at_once: 모든 열을 한 쪽에서 확인받을 차례다 — 약한 의심은 따로 묻지 않고 그 쪽에 이유만 적는다.
    made: 다른 열로 계산해 적은 열들(``find_computed``). 새는 열을 재료로 만든 열도 함께 묻는다.
    firm: 계산이 아닌 사실로 의심한 열과 그 이유(이름의 때가 맞힐 값과 같다, 앞서 맞힐 값이었다) — 꼭 묻는다.
    """
    later = r.answers.get("future_cols") if isinstance(r.answers.get("future_cols"), list) else []
    gone = {c for c in later if c in inputs}  # 사람이 이미 빼기로 한 열은 다시 묻지 않는다
    drop = set(gone)
    asked = set()
    hints: dict[str, str] = {}

    def ask_one_column(column: str, reason: str, *, sure: bool) -> None:
        asked.add(column)
        if all_at_once and not sure and f"leak:{column}" not in r.answers:
            hints[column] = reason
            return
        hints.pop(column, None)
        if _ask_leak(r, column, reason, sure=sure) in ("later", UNKNOWN):
            drop.add(column)

    for c, why in (firm or {}).items():
        if c in inputs and c not in gone:
            ask_one_column(c, why, sure=True)

    # AI 가 의심한 열과 이미 답한 열 — 답이 있으면 점검하기 전에 먼저 뺀다
    answered = [k.removeprefix("leak:") for k in r.answers if k.startswith("leak:")]
    for c in dict.fromkeys([*late, *answered]):
        if c not in inputs or c in gone or c in asked:
            continue
        score, found = look_for_leak(work, c, target, kind)
        seen = f"(이 열만으로 맞힌 정도 {score:.0%})"
        if c in late:
            # 우연히 나올 만한 점수면 급히 물을 일이 아니다 — 마지막 확인에서 함께 보여 준다
            # 모든 열을 한 쪽에서 확인받을 때는 계산으로도 새는 것이 분명한 열만 따로 묻는다
            clear = bool(found and found["sure"]) if all_at_once else score >= _score_by_chance(work[target], kind)
            ask_one_column(c, f"AI 가 본 이유: {late[c]} {seen}", sure=clear)
            # 정답을 거의 맞히지 못하는 열이면 새더라도 결과를 바꾸지 않는다 — 조심할 점으로만 적는다
            r.add_finding(
                7, "leak_by_meaning", "strong" if score >= NOTABLE else "caution",
                f"AI 의견: '{c}' 은(는) 결과가 나온 뒤에 적는 값일 수 있습니다. {late[c]}",
                "예측하는 시점에 알 수 있는 값인지 확인해 주세요.", [c],
            )  # fmt: skip
        else:
            ask_one_column(
                c,
                f"{found['why']} {seen}." if found else f"앞에서 답한 열입니다 {seen}.",
                sure=not found or found["sure"],
            )

    for _ in range(4):  # 열을 빼면 다른 계산식이 드러날 수 있다
        kept = [c for c in inputs if c not in drop]
        out = check_target(work, target, kept, ids, kind=kind, memo=memo)
        # 약하게만 물어 둔 열이라도 계산으로 분명해지면 따로 묻는다
        fresh = [s for s in out.get("leaks") or [] if s["column"] not in asked or s["sure"] and s["column"] in hints]
        for s in fresh:
            ask_one_column(s["column"], f"{s['why']} (이 열만으로 맞힌 정도 {s['score']:.0%}).", sure=s["sure"])
        formula = out.get("formula")
        # 약하게 의심해 둔 열이라도 계산식을 이루면 따로 묻는다
        parts = [c for c in formula["columns"] if c not in asked or c in hints] if formula else []
        for c in parts:
            ask_one_column(c, f"{_write_formula(target, formula)} {WORKED_OUT}", sure=True)
        for c in out.get("pair") or []:
            if c not in asked or c in hints:
                ask_one_column(c, f"{join_names(out['pair'])} 을(를) 함께 보면 답이 정해집니다.", sure=True)
        leaky = drop | {s["column"] for s in out.get("leaks") or [] if s["sure"]}
        for x in made or []:
            used = set(x["parts"]) & leaky
            # 재료가 모두 새는 열이면 처음 값을 나눠 적은 것일 수 있다(대출액 = 잔액 + 갚은 원금)
            if x["column"] in kept and x["column"] not in asked and used and not set(x["parts"]) <= leaky:
                ask_one_column(x["column"], f"새는 열로 의심되는 {join_names(sorted(used))} 을(를) 재료로 만든 값입니다"
                                 f"({x['text']}).", sure=True)  # fmt: skip
        if not drop & set(kept):
            break
    _note_leaks(out, r, target)
    return kept, drop, out, hints, asked - set(hints)


def _note_leaks(out: list[dict[str, Any]], r: DiagnosisReport, target: str) -> None:
    """정답이 새는 것으로 보이는 열과 계산식을 적는다."""
    for s in out.get("leaks") or []:
        c, copied = s["column"], s["code"] == "copy"
        r.add_finding(
            7,
            "leak" if copied else "leak_check",
            "strong",
            f"'{c}' 하나만으로 '{target}' 을(를) 거의 맞힙니다." if copied else f"'{c}': {s['why']}.",
            "정답을 옮겨 적은 열인지 확인해 주세요." if copied else "예측하는 시점에 알 수 있는 값인지 확인해 주세요.",
            [c],
        )
    if out.get("pair"):
        r.add_finding(
            7,
            "leak_pair",
            "strong",
            f"{join_names(out['pair'])} 을(를) 함께 보면 '{target}' 이(가) 정해집니다.",
            "예측하는 시점에 이 열들을 이미 아는지 확인해 주세요.",
            out["pair"],
        )
    if out.get("formula"):
        text = f"{_write_formula(target, out['formula'])} (설명되는 정도 {out['formula']['fit']:.1%})"
        r.add_finding(7, "formula", "strong", text, "예측하는 시점에 이 열들을 이미 아는지 확인해 주세요.",
               out["formula"]["columns"])  # fmt: skip


def _score_by_chance(y: pd.Series, kind: str) -> float:
    """정답과 무관한 열도 우연히 얻는 점수(100번 가운데 99번은 이보다 낮다). 행이 적고 정답이 쏠릴수록 크다."""
    n = float(y.notna().sum())
    if kind == "classification" and n:
        least = float(y.value_counts().min())
        n = 4 * least * (n - least) / n
    return min(0.1, 2.3 / max(n, 1.0) ** 0.5)


def _ask_leak(r: DiagnosisReport, column: str, reason: str, *, sure: bool) -> Any:
    return r.ask_question(
        f"leak:{column}", f"'{column}' 은(는) 예측하기 전에 이미 아는 값인가요?",
        f"{reason} 결과가 나온 뒤에 적는 값이면 실제로 예측할 때는 쓸 수 없습니다.",
        [("known", "네, 미리 압니다"),
         ("later", "아니요, 나중에 적습니다 — 뺍니다"),
         (UNKNOWN, "모름 — 뺍니다")],
        blocking=sure, default=None if sure else "known",
        unknown_ok="예측 시점을 확인할 때까지 이 열을 빼고 진행합니다.",
        safe=ASK_PERSON,  # 정답을 거의 맞히는 열이라 넣고 빼는 데 따라 결과가 통째로 달라진다
        hard_to_know=bool(find_nameless([column])) and not get_person_meaning(column),
        assumed=f"'{column}' 은(는) 예측하기 전에 이미 아는 값으로 보았습니다.",
        group="leak", column=get_display_name(column), reason=reason, by_target=True,
    )  # fmt: skip


def _write_formula(target: str, formula: dict[str, Any]) -> str:
    how = {"sum": "더하거나 뺀", "product": "곱하거나 나눈", "mixed": "곱하고 더한"}[formula["how"]]
    close = "거의" if formula["fit"] >= FORMULA else "대체로"
    return f"'{target}' 은(는) {join_names(formula['columns'], 10)} 을(를) {how} 값과 {close} 같습니다."
