"""세부 단계마다 화면에 그릴 그래프의 숫자 — 계산만 하고, 그리는 일은 화면이 한다.

어떤 표든 같은 단계에는 같은 그래프를 그린다. 숫자는 표에서 그대로 센 것이고, 줄이거나 어림한 것은 그래프에 적는다.
가린 열의 값은 여기에 넣지 않는다.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import is_number
from pipelines.tabular_ml.diagnosis.column_measurements import MANY_KINDS
from pipelines.tabular_ml.diagnosis.target_checks import MIN_ROWS
from pipelines.tabular_ml.diagnosis.target_meaning import format_as_text
from tools import table_size

BINS = 24
FEW_NUMBERS = 6  # 숫자라도 이만큼뿐이면 값마다 막대로 보인다
TOPS = 5
MAP_ROWS = 40
MAP_COLUMNS = 40
BARS_SHOWN = 20

Chart = dict[str, Any]


GATE = (  # 분석할 수 있는 표의 기준: (열쇠, 이름, 받는 범위)
    ("bytes", "파일 크기", f"{table_size.MAX_FILE_BYTES // 1024**2}MB 이하"),
    ("open", "파일 형식", "표로 읽을 수 있음"),
    ("rows", "줄", f"{MIN_ROWS}~{table_size.MAX_ROWS:,}줄"),
    ("columns", "열", f"2~{table_size.MAX_COLUMNS}열"),
    ("cells", "칸 (줄 × 열)", f"{table_size.MAX_CELLS:,}칸 이하"),
    ("memory", "읽는 데 드는 메모리", f"{table_size.MAX_MEMORY // table_size.GIB}GB 이하"),
    ("shape", "표의 모양", "있었던 일을 하나씩 적은 기록"),
    ("inputs", "배우는 데 쓸 열", "1개 이상"),
    ("outcome", "맞힐 수 있는 열", "1개 이상"),
)


def make_gate_chart(seen: dict[str, dict[str, Any]]) -> Chart:
    """분석할 수 있는지 본 기준마다 한 줄. seen: {열쇠: {value, ok, share}}. 아직 보지 않은 기준은 ok 가 없다."""
    rows = [{"name": n, "limit": lim, "value": "", "ok": None, "share": None, **seen.get(k, {})} for k, n, lim in GATE]
    return {"type": "gate", "title": "분석할 수 있는 표의 기준", "rows": rows}


def make_tile_chart(title: str, groups: list[tuple[str, str, list[str]]]) -> Chart:
    """열 하나가 조각 하나. groups: (묶음 이름, 색 이름, 열 이름들). 빈 묶음도 0개로 보인다."""
    return {"type": "tiles", "title": title, "groups": [{"name": n, "tone": t, "items": list(i)} for n, t, i in groups]}


def make_split_chart(title: str, unit: str, parts: list[tuple[str, int, str]]) -> Chart:
    """전체 하나가 어떻게 나뉘나. parts: (이름, 수, 색 이름)."""
    return {
        "type": "split",
        "title": title,
        "unit": unit,
        "parts": [{"name": n, "n": int(k), "tone": t} for n, k, t in parts if k],
    }


def make_bar_chart(title: str, unit: str, rows: list[tuple[str, int, str]], note: str = "", whole: int = 0) -> Chart:
    """whole: 비율을 낼 전체 수. 0 이면 막대를 모두 더한 수."""
    return {
        "whole": whole,
        "type": "bars",
        "title": title,
        "unit": unit,
        "note": note,
        "rows": [{"name": n, "n": int(k), "tone": t} for n, k, t in rows],
    }


def make_stack_chart(
    title: str, keys: list[tuple[str, str]], rows: list[tuple[str, list[int]]], full: int, unit: str
) -> Chart:
    """줄마다 여러 갈래를 이어 붙인 막대. full: 막대가 꽉 찼을 때의 수."""
    return {
        "type": "stacks",
        "title": title,
        "unit": unit,
        "full": int(full),
        "keys": [{"name": n, "tone": t} for n, t in keys],
        "rows": [{"name": n, "v": [int(x) for x in v]} for n, v in rows],
    }


def learn_and_guess() -> Chart:
    """표의 다른 열들을 단서로 결과 열을 맞힌다는 그림."""
    return {"type": "learn", "title": "이 분석이 하는 일"}


def make_used_columns_chart(target: str, plain: list[str], look: list[str]) -> Chart:
    """결과를 그대로 알려 주는 것으로 보이는 열과 나머지 열. 빼는 열은 없다."""
    return {
        "type": "record",
        "title": f"'{target}' 을(를) 그대로 알려 주는 열이 있나",
        "target": target,
        "known": plain,
        "later": look,
        "labels": ["그런 모습이 없는 열", "2단계에서 살펴볼 열"],
    }


def make_column_power_chart(target: str, scores: dict[str, float], columns: list[str], out: list[str]) -> Chart | None:
    """열 하나만 보고 결과를 맞히는 정도. 유난히 높은 열은 답을 그대로 알려 주는 열일 수 있다."""
    rows = [(c, round(100 * float(v)), "b" if c in out else "a") for c, v in scores.items() if c in columns]
    if not rows:
        return None
    rows.sort(key=lambda r: -r[1])
    return make_bar_chart(
        f"열 하나만 보고 '{target}' 을(를) 맞히는 정도",
        "%",
        rows[:BARS_SHOWN],
        "0%는 찍는 것과 같고 100%는 모두 맞힙니다. 주황은 2단계에서 살펴볼 열입니다.",
    )


def make_file_join_chart(base: str, rows: int, items: list[dict[str, Any]]) -> Chart:
    """기준 표와 다른 파일이 만나는 모습(아래로 · 옆으로 · 연결만 · 쓰지 않음)."""
    return {"type": "files", "title": "파일이 어떻게 만나나", "base": base, "rows": rows, "items": items}


def make_row_shape_chart(picked: str | None) -> Chart:
    return {"type": "shapes", "title": "표의 모양", "picked": picked}


def make_missing_bars_chart(facts: list[dict[str, Any]]) -> Chart | None:
    """결측이 있는 열만, 많은 것부터. 정말 빈칸 · 결측으로 적은 글자 · 결측인지 모르는 글자."""
    rows = []
    for f in facts:
        parts = [f["empty"], sum(f["written"].values()), sum(f["words"].values())]
        if sum(parts):
            rows.append((f["name"], parts))
    if not rows:
        return None
    rows.sort(key=lambda r: -sum(r[1]))
    keys = [("빈칸", "a"), ("None·- 처럼 적은 결측", "b"), ("결측일지 모르는 글자", "c")]
    title = f"열마다 비어 있는 줄 (빈값이 있는 열 {len(rows)} / {len(facts)}개)"
    if len(rows) > BARS_SHOWN:
        title += f", 많은 {BARS_SHOWN}개만"
    return make_stack_chart(title, keys, rows[:BARS_SHOWN], facts[0]["rows"], "줄")


def make_filled_cells_chart(facts: list[dict[str, Any]]) -> Chart:
    """표의 모든 칸 가운데 채워진 칸과 빈칸."""
    total, holes = sum(f["rows"] for f in facts), sum(f["blank"] for f in facts)
    return make_split_chart("표의 모든 칸", "칸", [("채워진 칸", total - holes, "a"), ("빈칸", holes, "b")])


def make_missing_map_chart(df: pd.DataFrame) -> Chart | None:
    """어느 줄에서 함께 비어 있나 — 표를 위에서 아래로 몇 토막으로 나눠 토막마다 빈칸의 비율."""
    holes = df.isna()
    names = [c for c in df.columns if holes[c].any()]
    if not names or len(df) < 2:
        return None
    picked = sorted(names, key=lambda c: -int(holes[c].sum()))[:MAP_COLUMNS]
    picked = [c for c in df.columns if c in picked]
    parts = np.array_split(holes[picked].to_numpy(dtype=float), min(MAP_ROWS, len(df)))
    return {
        "type": "map",
        "title": "어느 줄에서 비어 있나 (위가 첫 줄)",
        "columns": [str(c) for c in picked],
        "rows": len(df),
        "cells": [[round(float(x), 2) for x in p.mean(axis=0)] for p in parts],
    }


def make_blank_share_chart(df: pd.DataFrame, column: str, other: str, show: Callable[[Any], str]) -> Chart:
    """other 의 값마다 column 이 비어 있는 줄. 빈칸이 어디에 몰려 있는지 보인다."""
    hole = df[column].isna()
    counts = df[other].value_counts()
    inside = df.loc[hole, other].value_counts()
    order = sorted(counts.index, key=lambda v: (-int(inside.get(v, 0)), -int(counts[v])))[:6]
    rows = [(show(v), [int(inside.get(v, 0)), int(counts[v]) - int(inside.get(v, 0))]) for v in order]
    title = f"'{other}' 값마다 '{column}' 이 빈 줄"
    if len(counts) > len(order):
        title += f" (값 {len(counts)}가지 가운데 {len(order)}가지)"
    return make_stack_chart(title, [("빈 줄", "b"), ("적힌 줄", "off")], rows, int(counts.max()), "줄")


def make_spike_chart(title: str, common: list[dict[str, Any]]) -> Chart:
    """열마다 가장 흔한 값과 둘째로 흔한 값의 줄 수를 나란히."""
    return {
        "type": "pairs",
        "title": title,
        "unit": "줄",
        "keys": [{"name": "가장 흔한 값", "tone": "b"}, {"name": "둘째로 흔한 값", "tone": "off"}],
        "rows": [
            {"name": f"{x['name']} = {format_as_text(x['value'])}", "v": [int(x["rows"]), int(x["next"])]}
            for x in common
        ],
    }


def make_column_card(s: pd.Series, name: str, show: Callable[[Any], str], mark: str | None = None) -> Chart:
    """열 하나의 생김새. 숫자는 분포, 종류가 적으면 흔한 값, 줄마다 다르면 그렇다고.

    mark: 표시할 값(글자). 유난한 값은 상자그림의 잣대(가운데 절반의 폭에서 1.5배)로 칠한다.
    """
    v = s.dropna()
    card: Chart = {"name": name, "rows": len(s), "blank": int(s.isna().sum()), "kinds": int(v.nunique())}
    if not len(v):
        return {**card, "kind": "none", "text": "모두 비어 있음"}
    dates = pd.api.types.is_datetime64_any_dtype(v)
    if dates or is_number(v) and card["kinds"] > FEW_NUMBERS:
        x = v.astype("int64").to_numpy(dtype=float) if dates else v.to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        if len(x) and x.min() < x.max():
            return {**card, **_make_value_shape(x, dates, mark)}
    if card["kinds"] > MANY_KINDS and card["kinds"] > 0.5 * len(v):
        return {**card, "kind": "none", "text": f"거의 줄마다 다름 ({card['kinds']:,}가지)"}
    counts = v.value_counts()
    if is_number(v) and card["kinds"] <= FEW_NUMBERS:  # 숫자는 크기 순서가 뜻이 있다
        counts = counts.sort_index()
    shown = FEW_NUMBERS if is_number(v) else TOPS
    top = [
        {"name": show(k), "n": int(n), "mark": mark is not None and format_as_text(k) == mark}
        for k, n in counts.head(shown).items()
    ]
    return {
        **card,
        "kind": "top",
        "top": top,
        "rest": int(counts.iloc[shown:].sum()),
        "more": max(0, len(counts) - shown),
    }


def _make_value_shape(x: np.ndarray, dates: bool, mark: str | None) -> Chart:
    low, high = float(x.min()), float(x.max())
    whole = not dates and bool(np.all(x == np.round(x)))
    # 정수가 몇 가지뿐이면 값 하나가 막대 하나가 되게 — 아니면 빈 막대가 섞여 없는 골이 보인다
    count = int(high - low) + 1 if whole and high - low < BINS else BINS
    edges = (
        np.linspace(low - 0.5, high + 0.5, count + 1)
        if count != BINS or whole and high - low < BINS
        else np.linspace(low, high, BINS + 1)
    )
    n, edges = np.histogram(x, bins=edges)
    q1, q3 = np.percentile(x, [25, 75])
    wide = 1.5 * (q3 - q1)
    far = [
        bool(not dates and wide and (b <= q1 - wide or a >= q3 + wide)) for a, b in zip(edges, edges[1:], strict=False)
    ]
    at = None
    if mark is not None and not dates:
        try:
            m = float(mark.replace(",", ""))
            at = int(np.clip(np.searchsorted(edges, m, side="right") - 1, 0, len(n) - 1)) if low <= m <= high else None
        except ValueError:
            at = None
    say = (
        (lambda t: str(pd.Timestamp(int(t)).date()))
        if dates
        else (lambda t: f"{t:,.0f}" if abs(t) >= 1e5 else f"{t:,.6g}")
    )
    return {
        "kind": "hist",
        "n": [int(k) for k in n],
        "far": far,
        "dates": dates,
        "at": at,
        "mark": mark if at is not None else None,
        "low": say(low),
        "mid": say(float(np.median(x))),
        "high": say(high),
        "edges": [say(e) for e in edges],
        "far_rows": int(((x < q1 - wide) | (x > q3 + wide)).sum()) if wide and not dates else 0,
    }
