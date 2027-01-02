"""점검 장부 — 모든 성질 × 모든 열에 판정 칸이 있고, '찾지 못함 = 통과'가 생기지 않는다.

AI 없이 계산만 돈다. 깨끗한 표는 경보 없이 통과하고, 함정을 심으면 그 칸이 드러나며,
탐지기가 고장 나면 그 칸은 '확인 못 함'으로 남는다(조용히 'ok' 가 되지 않는다).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ada.security.pii_masking import find_pii_columns
from agents.data_diagnosis.own_decisions import CANARY, _read_scan
from pipelines.tabular_ml.diagnosis import check_ledger as cl, date_value_checks, value_shape_checks
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table
from pipelines.tabular_ml.diagnosis.diagnosis_steps import is_known_finding
from tools.table_reader import read_table

N = 1200


def _clean(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    income = rng.normal(300, 60, N).round(1)
    return pd.DataFrame({
        "나이": rng.integers(20, 70, N),
        "소득": income,
        "지역": rng.choice(["서울", "부산", "대구", "광주"], N),
        "체중": rng.normal(65, 10, N).round(1),
        "가입일": (pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 300 * 86400, N), unit="s"))
        .strftime("%Y-%m-%d %H:%M"),
        "이탈": np.where(income + rng.normal(0, 60, N) > 300, "예", "아니오"),
    })  # fmt: skip


def _run(df: pd.DataFrame, target: str = "이탈") -> dict:
    table, info = read_table(df.to_csv(index=False).encode(), "csv")
    return diagnose_table(
        table, info, target=target, pii=find_pii_columns(table)
    )  # 운영처럼 개인정보를 먼저 찾아 넘긴다


def _cell(report: dict, p: str, col: str | None = None) -> dict:
    return next(c for c in report["ledger"]["cells"] if c["p"] == p and c["col"] == col)


def _names(rng: np.random.Generator) -> list[str]:
    """사람 이름처럼 생긴 세 글자 값(개인정보 함정)."""
    parts = [rng.choice(list(x), N) for x in ("김이박최정", "민서지현우", "수아훈영진")]
    return ["".join(t) for t in zip(*parts, strict=True)]


def _shown(cell: dict) -> bool:
    """사람 눈에 드러난 칸 — 문제로 찍혔거나, 계산이 의심해 질문·확인으로 남긴 칸."""
    return cell["v"] == "issue" or (cell["v"] == "unknown" and cell["by"] not in ("not_checked",))


def _no_finding_lost(r: dict) -> None:
    """주의 이상의 발견은 모두 장부의 문제 칸(제 칸 또는 '기타')으로 드러난다.

    발견은 있는데 장부는 '문제없음'인 일이 없다.
    """
    cells = {(c["p"], c["col"]): c for c in r["ledger"]["cells"]}
    for f in r["findings"]:
        if f["level"] not in ("caution", "strong") or f["code"] in cl.NOTE_ONLY:
            continue
        p = cl.FINDING_PROP.get(f["code"])
        cols = [c for c in f.get("columns") or [] if (p, c) in cells] if p and cl.PROPS[p][1] == "col" else [None]
        spots = [cells.get((p, c)) for c in cols] if p else []
        assert any(x and x["v"] != "ok" and x["v"] != "na" for x in spots) or cells[("other", None)]["v"] == "issue", f


def test_every_property_has_a_cell_for_every_column_and_nothing_unchecked_is_ok():
    r = _run(_clean())
    assert cl.check_complete(r["ledger"], [c["name"] for c in r["columns"]]) == []
    _no_finding_lost(r)
    small = _run(_clean().head(150))  # 1,000행 미만 — 주의 발견이 '기타' 칸으로 드러난다
    _no_finding_lost(small)
    assert _cell(small, "other")["v"] == "issue"


def test_clean_table_passes_and_only_ai_cells_stay_open():
    r = _run(_clean())
    assert r["verdict"]["level"] == "pass", r["verdict"]
    assert cl.list_caution_reasons(r["ledger"], r["inputs"]) == []
    open_ = {c["p"] for c in r["ledger"]["cells"] if c["by"] == "not_checked" and c["v"] != "na"}
    assert open_ <= {"meaning", "known_at_prediction"}  # AI 가 볼 칸만 남는다 — 계산 칸은 모두 판정됨
    assert _cell(r, "time_column")["v"] == "ok" and r["plan"]["time_column"] == "가입일"


@pytest.mark.parametrize(
    ("trap", "cell"),
    [
        ("multi", ("multi_value", "증상")),
        ("codes", ("code_label_mix", "보험")),
        ("spelling", ("label_variants", "지역")),
        ("pct", ("unit", "할인율")),
        ("fahrenheit", ("unit_shift", "체중")),
        ("excel", ("hidden_missing", "소득")),
        ("names", ("pii", "고객명")),
    ],
)
def test_each_trap_shows_up_as_an_issue_cell(trap, cell):
    rng = np.random.default_rng(11)
    df = _clean()
    if trap == "multi":
        pool = ["기침", "발열", "두통", "피로", "근육통"]
        df["증상"] = [";".join(rng.choice(pool, rng.integers(1, 4), replace=False)) for _ in range(N)]
    elif trap == "codes":
        df["보험"] = rng.choice(["건강보험", "의료급여", "01", "02", "자동차보험"], N)
    elif trap == "spelling":
        df.loc[:40, "지역"] = "서울 "
        df.loc[41:80, "지역"] = "SEOUL"
        df.loc[81:120, "지역"] = "seoul"
    elif trap == "pct":
        rate = rng.uniform(5, 40, N).round(1)
        df["할인율"] = np.where(np.arange(N) % 3 == 0, rate / 100, rate)
    elif trap == "fahrenheit":
        late = pd.to_datetime(df["가입일"]) >= pd.to_datetime(df["가입일"]).median()  # 시간 순서로 뒤쪽 절반
        df["체중"] = np.where(late, df["체중"] * 1.8 + 32, df["체중"]).round(1)
    elif trap == "excel":
        df = df.astype({"소득": object})
        df.loc[df.sample(8, random_state=2).index, "소득"] = "#N/A"
    elif trap == "names":
        df["고객명"] = _names(rng)
    r = _run(df)
    got = _cell(r, *cell)
    assert _shown(got), got
    assert cl.check_complete(r["ledger"], [c["name"] for c in r["columns"]]) == []
    _no_finding_lost(r)


def test_split_marker_is_found_kept_out_of_inputs_and_raises_caution():
    df = _clean()
    df["구분"] = np.where(np.arange(N) % 5 == 0, "test", "train")
    r = _run(df)
    assert _cell(r, "test_split")["v"] == "issue" and "구분" not in r["inputs"]
    assert r["plan"]["split_column"] == "구분"
    assert r["verdict"]["level"] in ("caution", "hold")


def _waiting(target: str = "30일내이탈", days: int = 30) -> pd.DataFrame:
    """마지막 days 일의 행은 아직 결과가 나지 않아 '아니오'로 적힌 표."""
    df = _clean().rename(columns={"이탈": target})
    when = pd.to_datetime(df["가입일"])
    df.loc[when > when.max() - pd.Timedelta(days=days), target] = "아니오"
    return df


def _answered(df: pd.DataFrame, target: str, answer: str | None, **more: str) -> dict:
    table, info = read_table(df.to_csv(index=False).encode(), "csv")
    answers = {**more, **({"censoring": answer} if answer else {})}
    return diagnose_table(table, info, target=target, answers=answers)


def test_rows_still_inside_the_target_window_raise_caution():
    r = _run(_waiting(), "30일내이탈")
    assert _cell(r, "censoring")["v"] == "issue" and r["verdict"]["level"] == "caution"


def test_a_window_in_the_name_alone_is_not_censoring():
    """기간이 다 지난 뒤에 뽑은 자료는 이름에 '30일'이 있어도 걸지 않는다. 't2d'(병 이름)를 2일로 읽어도 마찬가지다."""
    for name in ("30일내이탈", "t2d"):
        r = _run(_clean().rename(columns={"이탈": name}), name)
        assert _cell(r, "censoring")["v"] != "issue" and r["verdict"]["level"] == "pass", name


@pytest.mark.parametrize(
    ("answer", "cell", "level"),
    [
        (None, ("issue", "calc_candidate"), "caution"),  # 답이 없다고 찾은 문제가 사라지지 않는다
        ("unknown", ("issue", "calc_candidate"), "caution"),
        ("yes", ("issue", "person"), "pass"),
        ("no", ("ok", "person"), "pass"),
    ],
)
def test_the_answer_about_unsettled_rows_decides_the_cell(answer, cell, level):
    r = _answered(_waiting(), "30일내이탈", answer)
    got = _cell(r, "censoring")
    assert (got["v"], got["by"]) == cell and r["verdict"]["level"] == level
    q = next(q for q in r["questions"] if q["id"] == "censoring")
    assert not q["blocking"] and q["step_id"] == "S8"
    assert any(f["code"] == "censoring" for f in r["findings"]) is (answer != "no")
    carried = r["plan"]["censoring"]
    assert carried["date_column"] == "가입일" and carried["after"] and carried["rows"] > 50
    assert carried["answer"] == (answer if answer in ("yes", "no") else None)
    assert [c["answer"] for c in r["plan"]["value_calls"] if c["id"] == "censoring"] == (["yes"] * (answer == "yes"))


def test_explaining_or_judging_the_present_does_not_ask_about_unsettled_rows():
    told = _answered(_waiting(), "30일내이탈", None, intent_when="explain")
    assert any(f["code"] == "censoring" for f in told["findings"])
    now = _answered(_waiting("이탈"), "이탈", None, intent_horizon="now")
    assert _cell(now, "censoring")["v"] == "na"
    assert not any(q["id"] == "censoring" for r in (told, now) for q in r["questions"])


def test_no_date_column_leaves_censoring_unknown_not_ok():
    r = _run(_clean().drop(columns="가입일"))
    assert (_cell(r, "censoring")["v"], _cell(r, "censoring")["by"]) == ("unknown", "assumed")
    assert r["verdict"]["level"] == "pass" and not any("날짜 열이 없어" in a for a in r["assumptions"])
    r = _run(_clean().drop(columns="가입일").rename(columns={"이탈": "30일내이탈"}), "30일내이탈")
    assert any("날짜 열이 없어" in a for a in r["assumptions"])  # 기다려야 하는 결과면 가정으로도 알린다


def test_a_broken_censoring_check_is_not_ok(monkeypatch):
    monkeypatch.setattr(date_value_checks, "find_unsettled_rows", lambda *a: 1 / 0)
    r = _run(_waiting(), "30일내이탈")
    assert (_cell(r, "censoring")["v"], _cell(r, "censoring")["by"]) == ("unknown", "not_checked")


def test_unsettled_rows_are_not_told_twice_as_drift():
    """끝 구간이 비어 앞뒤 모양이 달라진 것은 한 번만 말한다."""
    r = _run(_waiting("이탈", days=110), "이탈")
    assert _shown(_cell(r, "censoring"))
    assert not [f for f in r["findings"] if f["code"] == "drift" and "이탈" in f["columns"]]


def test_season_is_told_apart_when_last_year_is_there():
    rng, n = np.random.default_rng(5), 4000
    when = pd.Series(pd.Timestamp("2025-12-31") - pd.to_timedelta(rng.integers(0, 1000, n), unit="D"))
    draw, winter = rng.random(n), when.dt.month.isin([11, 12])
    season = pd.Series(np.where(draw < np.where(winter, 0.05, 0.3), "Y", "N"))
    assert date_value_checks.find_unsettled_rows(season, when)["state"] == "ok"  # 해마다 떨어지는 때다
    last = pd.Series(np.where(draw < np.where(when > "2025-10-31", 0.05, 0.3), "Y", "N"))
    assert date_value_checks.find_unsettled_rows(last, when)["state"] == "issue"  # 올해만 떨어졌다
    rising = pd.Series(np.where(draw < np.where(when > "2025-10-31", 0.6, 0.3), "Y", "N"))
    assert date_value_checks.find_unsettled_rows(rising, when)["state"] == "ok"  # 늘어난 것은 덜 정해진 것이 아니다


def test_a_slight_or_thin_fall_is_not_called_ok():
    """행이 적거나 조금만 줄어 걸지 못한 것을 '문제없음'으로 닫지 않는다."""
    rng = np.random.default_rng(11)
    age = pd.Series(rng.integers(0, 1095, 2000))
    when, share = pd.Timestamp("2025-12-31") - pd.to_timedelta(age, unit="D"), (age / 120).clip(0, 1)
    cost = pd.Series(500 + 300 * share + rng.normal(0, 40, 2000))  # 바탕값이 커서 비율로는 조금 준 합계
    assert date_value_checks.find_unsettled_rows(cost, pd.Series(when))["state"] == "unknown"
    for seed in range(5):
        rng = np.random.default_rng(seed)
        age = pd.Series(rng.integers(0, 1095, 800))
        when = pd.Series(pd.Timestamp("2025-12-31") - pd.to_timedelta(age, unit="D"))
        y = pd.Series(np.where(rng.random(800) < 0.3 * (age / 120).clip(0, 1), "Y", "N"))
        assert date_value_checks.find_unsettled_rows(y, when)["state"] != "ok", seed


def test_too_few_rows_in_the_window_stay_unknown():
    df = _clean().rename(columns={"이탈": "3일내이탈"})
    r = _run(df, "3일내이탈")
    assert (_cell(r, "censoring")["v"], _cell(r, "censoring")["by"]) == ("unknown", "assumed")


def test_duplicate_rows_hidden_by_an_id_are_found():
    df = _clean()
    df = pd.concat([df, df.iloc[:30]], ignore_index=True)
    df.insert(0, "접수번호", [f"R{i:05d}" for i in range(len(df))])
    r = _run(df)
    assert _shown(_cell(r, "duplicates")) and r["verdict"]["level"] in ("caution", "hold")


def test_a_date_always_later_than_the_row_time_is_suspected_as_known_after():
    df = _clean()
    df["처리일"] = (pd.to_datetime(df["가입일"]) + pd.Timedelta(days=3)).dt.strftime("%Y-%m-%d %H:%M")
    r = _run(df)
    assert r["plan"]["time_column"] == "가입일"
    assert _cell(r, "known_at_prediction", "처리일")["v"] == "issue" and r["verdict"]["level"] == "caution"


def test_time_column_is_always_concluded():
    df = _clean().drop(columns="가입일")
    df.insert(0, "일차", np.repeat(np.arange(N // 4), 4))
    r = _run(df)
    assert r["plan"]["time_column"] == "일차" and _cell(r, "time_column")["by"] == "calc_candidate"
    df = _clean().drop(columns="가입일")
    df.insert(0, "번호", np.arange(N))
    r = _run(df)
    assert not r["plan"].get("time_column") and _cell(r, "time_column")["by"] == "assumed"
    r = _run(_clean().drop(columns="가입일"))
    assert _cell(r, "time_column")["v"] == "na"


def test_text_and_dates_only_is_rejected():
    rng = np.random.default_rng(1)
    words = ["배송이 늦었어요 다음엔 빨리", "포장이 꼼꼼해서 좋았습니다", "색이 사진과 달라요 교환 원함", "그냥 그래요"]
    df = pd.DataFrame({
        "접수시각": pd.date_range("2025-01-01", periods=N, freq="h").strftime("%Y-%m-%d %H:%M"),
        "내용": [f"{rng.choice(words)} {i}번째 의견입니다 자세히 적어 보면 이렇습니다" for i in range(N)],
        "답변": [f"고객님 불편을 드려 죄송합니다 {i}" for i in range(N)],
    })  # fmt: skip
    table, info = read_table(df.to_csv(index=False).encode(), "csv")
    r = diagnose_table(table, info)
    assert r["verdict"]["level"] == "reject"


def test_a_broken_detector_leaves_its_cells_unchecked(monkeypatch):
    monkeypatch.setattr(value_shape_checks, "find_multi_values", lambda s: 1 / 0)
    r = _run(_clean())
    cell = _cell(r, "multi_value", "지역")
    assert cell["by"] == "not_checked" and cell["v"] == "unknown"
    assert cl.check_complete(r["ledger"], [c["name"] for c in r["columns"]]) == []


def test_settle_writes_what_ai_saw_without_changing_the_verdict():
    r = _run(_clean())
    scan = {"소득": ("before", "표시하지 않음"), "체중": ("after", "결과 뒤")}
    out = cl.record_ai_views(r["ledger"], meanings={"나이": {"meaning": "나이(세)", "sure": True}}, scan=scan,
                    shortened_steps=["S11"], skipped_steps=[])  # fmt: skip
    cells = {(c["p"], c["col"]): c for c in out["cells"]}
    assert cells[("meaning", "나이")]["by"] == "ai" and cells[("meaning", "나이")]["v"] == "ok"
    assert cells[("known_at_prediction", "체중")] | {} and cells[("known_at_prediction", "체중")]["by"] == "ai_scan"
    assert cells[("known_at_prediction", "나이")]["by"] == "too_many"
    assert cl.list_caution_reasons(out, r["inputs"]) == []  # AI 만 본 칸은 판정을 올리지 않는다


def test_scan_answer_is_trusted_only_when_the_canary_is_marked():
    ids = {"s1": "소득", "s2": CANARY[0], "s3": "체중"}
    assert _read_scan({"scan": {"after": [], "unsure": []}}, ids) is None
    got = _read_scan({"scan": {"after": ["s2", "s3"], "unsure": []}}, ids)
    assert got == {
        "소득": ["before", "표시하지 않음(미리 아는 값으로 봄)"],
        "체중": ["after", "결과가 나온 뒤에 적히는 값으로 표시"],
    }
    assert _read_scan({}, ids) is None


def test_calc_cells_do_not_depend_on_column_names_or_row_order():
    """이름을 c1…로 바꾸고 행을 섞어도, 이름에 기대지 않는 계산 칸의 판정은 그대로다."""
    rng = np.random.default_rng(5)
    df = _clean()
    pool = ["기침", "발열", "두통", "피로", "근육통"]
    df["증상"] = [";".join(rng.choice(pool, rng.integers(1, 4), replace=False)) for _ in range(N)]
    names = {c: (c if c in ("이탈", "가입일") else f"c{i}") for i, c in enumerate(df.columns)}
    a = _run(df)
    b = _run(df.sample(frac=1, random_state=3).rename(columns=names))
    keep = ("type", "text_in_number", "unit", "unit_shift", "label_variants", "code_label_mix", "multi_value", "range")

    def calc(r: dict, rename: dict) -> dict:
        return {(c["p"], rename.get(c["col"], c["col"])): c["v"] for c in r["ledger"]["cells"]
                if c["p"] in keep and c["by"] in ("calc", "calc_candidate")}  # fmt: skip

    assert calc(a, names) == calc(b, {})


def test_finding_codes_used_by_the_ledger_are_real_codes():
    codes = [*cl.FINDING_PROP, *cl.NOTE_ONLY]
    assert all(is_known_finding(code) for code in codes), [c for c in codes if not is_known_finding(c)]
    assert all(is_known_finding(code) for code in cl.RECORD_ONLY)


def test_stage_record_carries_plan_ledger_and_steps_without_personal_values():
    from pipelines.tabular_ml.diagnosis.data_description import build_stage_record

    df = _clean()
    df["고객명"] = _names(np.random.default_rng(3))
    r = _run(df)
    r.update(description="표 설명", notes={})
    rec = build_stage_record(r)
    assert rec["plan"]["time_column"] == "가입일" and rec["inputs"] == r["inputs"]
    assert [s["step_id"] for s in rec["steps"]][:2] == ["G0", "S1"]
    assert len(rec["ledger"]["cells"]) == len(r["ledger"]["cells"])
    names = set(df["고객명"])
    blob = str(rec)
    assert not any(n in blob for n in names)  # 개인정보 값은 기록에 들어가지 않는다


def test_new_general_traps_are_visible():
    """뒤바뀐 두 열, 숫자로 읽힌 번호, 이름에 기간이 없는 관찰 기간 미달, 생년월일·면허번호·여러 이름 칸."""
    rng = np.random.default_rng(21)
    df = _clean()
    temp, salt = rng.normal(19, 2.5, N).round(1), rng.normal(32, 1.0, N).round(1)
    idx = rng.choice(N, 80, replace=False)
    temp[idx], salt[idx] = salt[idx], temp[idx]
    df["수온"], df["염분"] = temp, salt
    df["노선"] = rng.choice([143, 740, 6614, 9707, 2231, 518, 3307], N)
    born = pd.Timestamp("1945-01-01") + pd.to_timedelta(rng.integers(0, 60 * 365, N), unit="D")
    df["생년월일"] = born.strftime("%Y-%m-%d")
    df["면허"] = [f"{a}-{b}-{c}-{d}" for a, b, c, d in zip(rng.integers(11, 29, N), rng.integers(10, 99, N),
                                                         rng.integers(100000, 999999, N), rng.integers(10, 99, N),
                                                         strict=True)]  # fmt: skip
    one = _names(rng)
    df["참석자"] = [", ".join(one[i : i + k]) for i, k in enumerate(rng.integers(1, 4, N))]
    r = _run(df)
    assert _shown(_cell(r, "range", "수온")) and _shown(_cell(r, "range", "염분"))
    assert _shown(_cell(r, "type", "노선"))
    for col in ("생년월일", "면허", "참석자"):
        assert _cell(r, "pii", col)["v"] == "issue", col
    _no_finding_lost(r)


def test_outcome_rate_falling_only_at_the_end_is_shown():
    """한 해가 안 되는 자료는 계절과 가릴 수 없다 — 드러내고 묻되 판정은 올리지 않는다."""
    rng = np.random.default_rng(4)
    df = _clean()
    when = pd.to_datetime(df["가입일"])
    late = when.rank(pct=True)
    p = np.where(late > 0.875, 0.1, np.where(late > 0.75, 0.35, 0.6))
    df["승인여부"] = np.where(rng.random(N) < p, "Y", "N")
    r = _run(df.drop(columns="이탈"), "승인여부")
    assert _shown(_cell(r, "censoring")) and any(q["id"] == "censoring" for q in r["questions"])


def test_clean_table_with_steady_outcome_is_not_censoring():
    r = _run(_clean())
    assert _cell(r, "censoring")["v"] == "ok"


def _monthly(rows: int = 150) -> pd.DataFrame:
    rng = np.random.default_rng(8)
    out = pd.DataFrame({"지점": [f"{i}호점" for i in range(rows)]})
    for m in range(1, 13):
        out[f"{m}월"] = rng.integers(100, 900, rows)
    return out


def test_a_large_crosstab_report_is_rejected_but_a_raw_table_with_one_total_line_is_not():
    df = _monthly()
    report = diagnose_table(df.copy(), {"total_rows": [149], "header_row": 3, "sheet": "s"}, target="12월")
    assert report["verdict"]["level"] == "reject"
    assert "summary_report" in {f["code"] for f in report["findings"]}
    raw = diagnose_table(df.copy(), {"total_rows": [149], "sheet": "s"}, target="12월")
    assert "summary_report" not in {f["code"] for f in raw["findings"]}


def test_ai_cannot_close_the_long_table_question_and_the_ledger_shows_it():
    r = diagnose_table(_clean(), {"long_table": True}, target="이탈")
    q = next(q for q in r["questions"] if q["id"] == "long_table")
    assert q["for_person"] and q["answer"] is None and r["verdict"]["level"] == "hold"
    assert _shown(_cell(r, "analyzable"))


def test_value_decisions_and_dropped_columns_are_written_with_who_decided():
    """AI 가 정한 빈 값 표시·'결과 뒤 값'으로 뺀 열이 장부에 드러난다(뺀 열이 '해당 없음'으로 숨지 않는다)."""
    columns = [{"name": n, "kind": k, "role": "input"} for n, k in (("점검일", "date"), ("처리결과", "category"))]
    ask = {"title": "?", "by": "ai", "column": ""}
    questions = [
        {**ask, "id": "code:점검일=1900-01-01", "answer": "missing"},
        {**ask, "id": "leak:처리결과", "answer": "later"},
    ]
    plan = {"missing_codes": {"점검일": ["1900-01-01"]}, "exclude": ["처리결과"]}
    made = cl.build_ledger(columns=columns, findings=[], questions=questions, pii={}, plan=plan, inputs=["점검일"],
                           target=None, seen={}, time=None)  # fmt: skip
    cells = {(c["p"], c["col"]): c for c in made["cells"]}
    assert (cells["hidden_missing", "점검일"]["v"], cells["hidden_missing", "점검일"]["by"]) == ("issue", "ai")
    assert (cells["role", "처리결과"]["v"], cells["role", "처리결과"]["by"]) == ("issue", "ai")
    assert cells["known_at_prediction", "처리결과"]["by"] == "ai"
