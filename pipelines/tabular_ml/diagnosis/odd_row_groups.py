"""나머지와 다르게 생긴 줄 묶음을 열마다 빠짐없이 찾고, 그 묶음이 어디·언제·어떤 결과와 겹치는지 적는다.

무엇이 잘못됐는지 미리 정해 두지 않는다. 적은 꼴·한 값에 몰림·동떨어짐·빈칸, 네 가지로 묶음을 만들 뿐이다.
뜻풀이는 AI 와 사람이 한다. 값은 하나도 바꾸지 않는다.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable
from typing import Any

import numpy as np
import pandas as pd

from pipelines.tabular_ml.diagnosis.column_checks import is_date, is_number
from pipelines.tabular_ml.diagnosis.target_meaning import format_as_text

ENOUGH = 5  # 이보다 적은 줄은 우연히 튄 값이다
MINOR = 0.4  # 이보다 많으면 나머지가 아니라 그쪽이 보통이다
SPIKE = 2.5  # 둘째로 흔한 값보다 이만큼 많아야 몰린 것이다
MANY = 12  # 값의 종류가 이보다 적으면 한 값에 몰리는 것이 자연스럽다
_WORD, _DIGIT = re.compile(r"[^\W\d_]+"), re.compile(r"\d+(?:[.,]\d+)*")
_JOINS = re.compile(r"[~+/;,&|→-]")  # 둘을 이어 적은 표시


def describe_shape(text: str) -> str:
    """적은 꼴 — 'B03+B04' → 'A9+A9', '30대' → '9가'. 글자 수는 보지 않는다."""

    def replace_letters(m: re.Match[str]) -> str:
        w = m[0]
        return "가" if re.match(r"[가-힣]", w) else "A" if w.isascii() else "ⓧ"

    return _WORD.sub(replace_letters, _DIGIT.sub("9", text.strip()))


def _find_by_shape(s: pd.Series) -> list[tuple[str, np.ndarray]]:
    """글자 열에서 드물게 쓴 꼴."""
    kinds = pd.Series(s.dropna().unique())
    if len(kinds) < 3:
        return []
    shape = s.map(dict(zip(kinds, kinds.astype(str).map(describe_shape), strict=True)))
    count = shape.value_counts()
    if count.iloc[0] < 0.5 * count.sum() or len(count) < 2:  # 꼴이 저마다인 글은 드문 꼴이 따로 없다
        return []
    # 종류가 몇 안 되는 분류는 이름의 꼴이 달라도 이상하지 않다. 숫자가 든 꼴과 읽을 수 없는 글자만 본다
    few = len(kinds) <= MANY
    out = []
    for k in count.index[1:6]:
        if _simplify_shape(k) == _simplify_shape(count.index[0]):  # '윗마을' 과 '언덕 위' 는 띄어 썼을 뿐이다
            continue
        if not re.search(r"\w|ⓧ", k):  # 〃 · ? 처럼 글자가 하나도 없는 표시는 종류가 몇이든 이름이 아니다
            out.append(("mark", (shape == k).to_numpy()))
            continue
        joined = bool(_JOINS.search(k)) and not _JOINS.search(count.index[0])
        if few and "ⓧ" not in k and not joined and ("9" not in k or "9" in count.index[0]):
            continue
        out.append(("shape", (shape == k).to_numpy()))
    return out


def _simplify_shape(shape: str) -> str:
    return re.sub(r"(가|A)(?: \1)+", r"\1", shape)


def _find_by_name(s: pd.Series) -> list[tuple[str, np.ndarray]]:
    """되풀이되는 이름 몇 가지 사이에 한두 번씩만 적힌 이름들, 그리고 하루를 넘긴 시각."""
    out: list[tuple[str, np.ndarray]] = []
    count = s.value_counts()
    rare, main = count.index[count <= 2], count.index[count >= 10]
    if len(rare) >= ENOUGH and 2 <= len(main) <= 60 and count[main].sum() >= 0.9 * count.sum():
        if len(count) - len(rare) - len(main) <= 0.2 * len(rare):  # 드문 정도가 고르게 이어지면 원래 그런 이름이다
            out.append(("rare", s.isin(rare).to_numpy()))
    clock = s.dropna().astype(str).str.extract(r"^\s*(\d{1,2}):\d{2}(?::\d{2})?\s*$")[0]
    if len(clock) and clock.notna().mean() >= 0.8:
        late = clock.astype(float) >= 24
        out.append(("late", s.index.isin(late.index[late])))
    return out


def _find_by_value(s: pd.Series) -> list[tuple[str, np.ndarray]]:
    """한 값에 몰렸거나, 나머지와 뚝 떨어져 있는 줄."""
    out: list[tuple[str, np.ndarray]] = []
    count = s.value_counts()
    if len(count) >= MANY:
        top, second = count.iloc[0], count.iloc[1]
        if top >= SPIKE * second and top >= 0.005 * len(s):
            out.append(("spike", (s == count.index[0]).to_numpy(dtype=bool, na_value=False)))
    if not is_number(s) or len(count) < 3:
        return out
    v = np.sort(count.index.to_numpy(dtype=float))
    v = v[np.isfinite(v)]
    rows = count.sort_index().to_numpy(dtype=float)[: len(v)]
    x = s.to_numpy(dtype=float, na_value=np.nan)
    for low_side in (True, False):
        # 끝에서부터 줄의 40% 안에서 가장 넓은 틈. 틈이 나머지 폭과 견줄 만하고, 보통 간격의 여러 배여야 한다
        gaps = np.diff(v)
        inside = np.cumsum(rows)[:-1] if low_side else np.cumsum(rows[::-1])[::-1][1:]
        ok = (inside <= MINOR * rows.sum()) & (inside >= ENOUGH)
        if not ok.any():
            continue
        i = int(np.argmax(np.where(ok, gaps, -1)))
        rest = v[i + 1 :] if low_side else v[: i + 1]
        step = float(np.median(np.diff(rest))) if len(rest) > 2 else np.inf
        if gaps[i] >= 0.35 * (rest[-1] - rest[0]) and gaps[i] >= 4 * step:
            out.append(("apart", x <= v[i] if low_side else x >= v[i + 1]))
        elif low_side and v[0] < 0 <= v[-1] and ENOUGH <= rows[v < 0].sum() <= MINOR * rows.sum():
            out.append(("minus", x < 0))
    # 맨 끝 값에 갑자기 쌓였다 — 그보다 큰 값을 잘라 적었을 수 있다
    if len(v) >= 8 and rows[-1] >= ENOUGH and rows[-1] >= SPIKE * max(rows[-2], rows[-3], 1):
        out.append(("edge", x == v[-1]))
    return out


def _list_text_categories(
    df: pd.DataFrame, skip: Collection[str]
) -> dict[str, tuple[np.ndarray, pd.Index, np.ndarray]]:
    """겹치는 곳을 견줄 열 — 종류가 너무 많지 않은 열과 날짜의 해·달·요일."""
    sides: dict[str, pd.Series] = {}
    for c in df.columns:
        if c in skip:
            continue
        s = df[c]
        if is_date(s):
            sides[f"{c} 의 해"], sides[f"{c} 의 달"] = s.dt.year, s.dt.to_period("M").astype(str).where(s.notna())
            sides[f"{c} 의 요일"] = s.dt.dayofweek.map(dict(enumerate("월화수목금토일")))
        elif 2 <= s.nunique() <= max(60, min(400, len(df) // 20)):
            sides[str(c)] = s
    out = {}
    for name, s in sides.items():
        code, kinds = pd.factorize(s)
        if len(kinds) >= 2:
            out[name] = (code, kinds, np.bincount(code[code >= 0], minlength=len(kinds)))
    return out


def _find_places(here: np.ndarray, own: str, sides: dict[str, Any]) -> list[dict[str, Any]]:
    """묶음이 거의 모두 들어 있는 몇 곳. whole: 그 몇 곳의 줄이 거꾸로 거의 모두 이 묶음이다."""
    n, total, found = int(here.sum()), len(here), []
    for name, (code, kinds, size) in sides.items():
        if name == own or name.startswith(f"{own} 의 "):
            continue
        at = code[here]
        inside = np.bincount(at[at >= 0], minlength=len(kinds))
        order = np.argsort(-inside)[:3]
        order = order[inside[order] >= 0.1 * n]
        if not len(order) or inside[order].sum() < 0.95 * n:
            continue
        usual = size[order].sum() / total
        if usual > 0.5 or n * (1 - usual) < 4:
            continue
        whole = float(inside[order].sum() / max(1, size[order].sum()))
        found.append(
            {
                "column": name,
                "at": [format_as_text(kinds[i]) for i in order],
                "usual": float(usual),
                "whole": whole >= 0.95,
                "score": whole + (1 - usual),
            }
        )
    return sorted(found, key=lambda x: -x["score"])[:3]


def _compare_target(here: np.ndarray, y: pd.Series | None) -> dict[str, Any] | None:
    """이 묶음에서 맞힐 값이 나머지와 얼마나 다른가."""
    if y is None:
        return None
    known = y.notna().to_numpy()
    a, b = y[here & known], y[~here & known]
    if len(a) < ENOUGH or len(b) < ENOUGH:
        return {"blank": True} if len(a) == 0 else None
    if is_number(y) and y.nunique() > MANY:
        spread = float(b.std()) or 1.0
        far = abs(float(a.mean()) - float(b.mean())) / spread
        one = a.nunique() == 1
        return {"here": float(a.median()), "rest": float(b.median()), "far": far, "fixed": one and len(a) >= 10}
    shares = b.value_counts(normalize=True)
    mine = a.value_counts(normalize=True)
    kind = (mine - shares.reindex(mine.index).fillna(0)).abs().idxmax()
    p, q = float(mine[kind]), float(shares.get(kind, 0.0))
    z = abs(p - q) / max(1e-9, float(np.sqrt(max(q * (1 - q), 1e-4) / len(a))))
    return {
        "kind": format_as_text(kind),
        "here": p,
        "rest": q,
        "far": z / 10,
        "fixed": p == 1.0 and q <= 0.6 and len(a) >= 10,
    }


def find_odd_groups(
    df: pd.DataFrame, target: str | None = None, hidden: Collection[str] = (), ids: Iterable[str] = ()
) -> list[dict[str, Any]]:
    """[{"column", "how", "rows", "share", "example", "usual", "where", "result", "mask", "also"}] — 눈에 띄는 것부터.

    hidden: 개인정보 열. ids: 줄마다 다른 번호 열 — 겹치는 곳을 견주는 데 쓰지 않는다.
    """
    df = df.set_axis([str(c) for c in df.columns], axis=1).reset_index(drop=True)
    n, hidden = len(df), set(hidden)
    sides = _list_text_categories(df, {*hidden, *ids, target})
    y = df[target] if target in df.columns else None
    found: list[dict[str, Any]] = []
    for c in df.columns:
        if c in hidden or df[c].nunique() < 2:
            continue
        s = df[c]
        groups = _find_by_value(s)
        if not is_number(s) and not is_date(s):
            groups += _find_by_shape(s) + _find_by_name(s)
        if ENOUGH <= s.isna().sum() <= 0.95 * n:
            groups.append(("blank", s.isna().to_numpy()))
        for how, here in groups:
            rows = int(here.sum())
            if rows < ENOUGH or (how != "blank" and rows > MINOR * n):
                continue
            where, result = _find_places(here, c, sides), _compare_target(here, None if c == target else y)
            found.append(
                {
                    "column": c, "how": how, "rows": rows, "share": rows / n,
                    "example": [format_as_text(v) for v in s[here].dropna().unique()[:3]],
                    "usual": [format_as_text(v) for v in s[~here].dropna().unique()[:3]],
                    "where": where, "result": result, "mask": here, "also": [],
                }
            )  # fmt: skip
    return _merge_same_groups(found + _find_joint_zeros(df, hidden, sides))


def _find_joint_zeros(df: pd.DataFrame, hidden: Collection[str], sides: dict[str, Any]) -> list[dict[str, Any]]:
    """다른 곳에는 0 이 없는데, 한 곳의 줄에서만 둘 넘는 숫자 열이 함께 0 이다('기타' 동네의 거리 0, 신호등 0)."""
    masks: dict[bytes, list[str]] = {}
    for c in df.columns:
        if c in hidden or not is_number(df[c]) or df[c].min() < 0 or df[c].nunique() < 4:
            continue
        here = (df[c] == 0).to_numpy(dtype=bool, na_value=False)
        if ENOUGH <= here.sum() <= MINOR * len(df):
            masks.setdefault(here.tobytes(), []).append(str(c))
    out = []
    for key, columns in masks.items():
        here = np.frombuffer(key, dtype=bool)
        places = [w for w in _find_places(here, columns[0], sides) if w["whole"] and len(w["at"]) == 1]
        places = [w for w in places if w["column"] not in columns and len(sides[w["column"]][1]) >= 8]
        if len(columns) < 2 or not places:
            continue
        out.append(
            {
                "column": columns[0], "how": "zeros", "rows": int(here.sum()), "share": here.mean(), "example": ["0"],
                "usual": [], "where": places[:1], "result": None, "mask": here, "also": columns[1:],
            }
        )  # fmt: skip
    return out


def say_group(g: dict[str, Any]) -> str:
    """묶음을 쉬운 말 한 문장으로."""
    if g.get("text"):  # 두 열 사이의 약속을 어긴 줄(column_pair_oddities)은 찾을 때 이미 적었다
        return f"{g['text']}. 같은 줄에서 {', '.join(g['merged'][:3])} 도 다름" if g.get("merged") else str(g["text"])
    example, usual = ", ".join(g["example"][:3]), ", ".join(g["usual"][:3])
    text = {
        "shape": f"{g['rows']:,}줄은 '{example}' 처럼 적혀 있어 나머지('{usual}')와 적은 꼴이 다름",
        "spike": f"{example} 이(가) {g['rows']:,}줄로 유난히 많음",
        "apart": f"{g['rows']:,}줄(예: {example})이 나머지(예: {usual})와 뚝 떨어져 있음",
        "minus": f"{g['rows']:,}줄만 0보다 작음(예: {example})",
        "edge": f"가장 큰 값 {example} 에 {g['rows']:,}줄이 쌓여 있음",
        "blank": f"{g['rows']:,}줄이 비어 있음",
        "mark": f"{g['rows']:,}줄에는 이름 대신 '{example}' 표시만 적혀 있음. 윗줄과 같거나 모른다는 표시일 수 있음",
        "zeros": f"{g['rows']:,}줄은 여러 열이 함께 0 임. 잰 값이 아니라 자리만 채워 둔 0 일 수 있음",
        "rare": f"{g['rows']:,}줄에는 한두 번씩만 나온 이름({example} 등)이 적혀 있고, 나머지는 몇 가지가 되풀이됨",
        "late": f"{g['rows']:,}줄은 '{example}' 처럼 24시를 넘긴 시각임. 다음 날 새벽을 그날에 붙여 적었을 수 있음",
    }[g["how"]]
    if g["where"]:
        w = g["where"][0]
        text += f". 거의 모두 '{w['column']}' 이(가) {', '.join(w['at'])} 인 줄"
        text += "이고, 그런 줄은 거의 모두 이러함" if w["whole"] else "에만 있음"
    if g["also"]:
        text += f". 같은 줄에서 {', '.join(g['also'][:3])} 도 나머지와 다름"
    return text


def write_group_label(g: dict[str, Any]) -> str:
    """고르는 칸과 막대에 적을 짧은 이름."""
    c, other, how = g["column"], (g["also"] or [""])[0], g["how"].partition(":")[0]
    return {
        "late": f"{c}: 24시를 넘긴 시각",
        "rare": f"{c}: 한두 번만 나온 이름({', '.join(g['example'][:2])} 등)",
        "zeros": f"{c}: {other} 와(과) 함께 0",
        "flat": f"{c}: 같은 {other} 안에서 모두 똑같음",
        "step": f"{c}: 어느 날부터 한 번에 옮겨 앉음",
        "order": f"{c}: {other} 와(과) 앞뒤가 뒤집힘",
        "fixed": f"{c}: 같은 {c} 인데 {other} 이(가) 다름",
        "times": f"{c}: {other} 와(과)의 배수가 다름",
        "scaled": f"{c}: 한 {other} 만 몇 배",
        "date_part": f"{c}: {other} 와(과) 맞지 않음",
        "hour_min": f"{c}: 소수가 아니라 시간과 분",
        "capped": f"{c}: {other} 에서 막힌 값",
        "one_only": f"{c}: 한 {other} 만 모두 같음",
        "pair": f"{c}: {other} 와(과)의 짝이 다름",
        "sum": f"{c}: 셈이 안 맞음",
        "span": f"{c}: 시각의 차이와 안 맞음",
        "line": f"{c}: {other} 에서 짐작한 값과 멀리 떨어짐",
        "only_one": f"{c}: {other} 와(과) 둘 다 적힘",
        "band": f"{c}: {other} 의 기준과 어긋남",
        "restart": f"{c}: 중간에 1 부터 다시 시작",
        "year": f"{c}: 앞뒤 줄과 1년 차이",
        "chain": f"{c}: 앞 줄과 이어지지 않음",
        "copied": f"{c}: 다른 구간과 차례까지 똑같음",
        "turned": f"{c}: 한 종류에서만 {other} 와(과) 거꾸로",
        "same_here": f"{c}: 한 구간에서만 {other} 와(과) 똑같음",
        "after_end": f"{c}: 끝난 뒤에도 이어진 기록",
        "never": f"{c}: {other} 와(과) 함께 있기 어려운 짝",
        "part_over": f"{c}: {other} 의 일부인데 더 큼",
        "signs": f"{c}: 한 {other} 에서 부호가 섞임",
        "none_too": f"{c}: 다른 표시와 함께 1",
        "verdict": f"{c}: {other} 의 기준 범위와 반대",
        "same_pick": f"{c}: {other} 와(과) 같은 답",
        "ratio": f"{c}: {other} 와(과) 함께 보면 있기 어려운 값",
        "slipped": f"{c}: 한 줄씩 밀림",
        "overlap": f"{c}: 다음 {other} 와(과) 기간이 겹침",
        "jump": f"{c}: 앞뒤 줄과 동떨어진 값",
        "clock": f"{c}: 한 {other} 만 다른 시간대",
        "one_zero": f"{c}: 한 {other} 에서만 0",
    }.get(how, f"{c} = {', '.join(g['example'][:2])}")


def _merge_same_groups(found: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """같은 줄을 가리키는 묶음은 하나로 — 한 까닭이 여러 열에 남긴 흔적이다."""

    def score_strength(x: dict[str, Any]) -> float:
        r, w = x["result"] or {}, x["where"]
        clear = {
            "apart": 1.0,
            "shape": 1.0,
            "minus": 0.8,
            "spike": 0.8,
            "edge": 0.5,
            "blank": 0.3,
            "rare": 1.5,
            "late": 2.0,
            "mark": 2.0,
            "zeros": 1.5,
        }[x["how"]]
        return clear + (w[0]["score"] if w else 0) + min(1.5, r.get("far") or 0) + bool(r.get("fixed"))

    out: list[dict[str, Any]] = []
    for x in sorted(found, key=score_strength, reverse=True):
        same = next((o for o in out if _is_same_rows(o["mask"], x["mask"])), None)
        if same is not None:
            if x["column"] != same["column"] and x["column"] not in same["also"]:
                same["also"].append(x["column"])
            continue
        out.append({**x, "score": round(score_strength(x), 2)})
    return out


def _is_same_rows(a: np.ndarray, b: np.ndarray) -> bool:
    both = int((a & b).sum())
    return both >= 0.95 * int((a | b).sum())
