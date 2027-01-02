"""tools.table_combine — 여러 파일을 함께 올렸을 때, 표들을 어떻게 이을 수 있는지 보고 정한 대로 합친다.

함께 올린 파일은 묶음(``tools.file_bundle``) 하나로 저장되고, 표 읽기가 그 안의 표를 모두 읽는다. 여기서는

- 기준 표(맞힐 값이 든 표)와 다른 표 사이의 관계를 계산으로 본다: 이어 붙일 수 있나, 같은 이름의 열로 이을 수 있나,
  한 대상에 여러 행인 표(일대다)·여러 대 여러(다대다)·이을 열이 없는 표인가.
- 사람이 정한 합치는 법(recipe)대로 원본 그대로의 표를 합친다. 값은 바꾸지 않는다.

합치는 법은 고른 표 이름(sheet) 자리에 ``합친 표 {...}`` 글로 적는다. 그래서 진단 기록·캐시·뒤 단계의 표 읽기가
지금 길을 그대로 타면서 언제나 같은 합친 표를 다시 만든다.

조용히 틀리지 않게 지키는 것:
- 이름이 같은 열, 또는 이름이 다른 표를 가리키는 열(통번호 → 통목록의 번호)을 이을 열 후보로 본다.
  값이 우연히 겹치는 열(주문번호 1~5000 과 고객번호 1~5000)로는 잇지 않는다.
- 붙는 표에서 이을 열의 값이 모두 다를 때만 잇는다(다대일). 행 수와 순서가 그대로인지 검사한다.
- 이을 열은 원본 글자 그대로 견준다("00123" 과 123 은 다르다). 맞춰 바꾸지 않는다.
- 잇기는 언제나 사람이 확인한다. AI 가 혼자 잇지 않는다.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from ada.security.pii_masking import find_pii_columns
from tools.table_keys import (
    CLOSE,
    ENOUGH_KEYS,
    clean_rows,
    find_best_key,
    find_unmatched_pile,
    has_dates,
    holds_dates,
    is_empty_value,
    key_head,
    key_label,
    key_texts,
    keys_of,
    normalize_column_name,
    numbers_overlap,
    once_per_key,
    period_rows,
    row_numbers,
    told_twice,
)

COMBINED = "합친 표"


_SAMPLE_ROWS = 3


def combine_name(recipe: dict[str, Any]) -> str:
    """합치는 법 → 고른 표 이름 자리에 적는 글. 같은 법이면 언제나 같은 글."""
    clean = {"stack": list(recipe.get("stack") or []), "join": [dict(j) for j in recipe.get("join") or []]}
    return f"{COMBINED} " + json.dumps(clean, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def parse_combine(sheet: Any) -> dict[str, Any] | None:
    """고른 표 이름이 합치는 법이면 그 법, 아니면 None."""
    if not isinstance(sheet, str) or not sheet.startswith(COMBINED + " {"):
        return None
    try:
        recipe = json.loads(sheet[len(COMBINED) + 1 :])
    except ValueError:
        return None
    if not isinstance(recipe, dict) or not recipe.get("stack"):
        return None
    return {"stack": list(recipe["stack"]), "join": list(recipe.get("join") or [])}


def base_of(sheet: Any) -> Any:
    """합친 표의 기준(이어 붙인 표들). 기준이 같으면 같은 자료로 본다 — 앞에서 받은 답을 이어 쓴다."""
    recipe = parse_combine(sheet)
    if recipe is None:
        return sheet
    return recipe["stack"][0] if len(recipe["stack"]) == 1 else combine_name({"stack": recipe["stack"]})


def label_of(sheet: Any) -> Any:
    """화면에 보일 이름. 합친 표면 '주문.csv + 고객.csv(고객번호로 이음)'."""
    recipe = parse_combine(sheet)
    if recipe is None:
        return sheet
    text = " + ".join(recipe["stack"]) if len(recipe["stack"]) > 1 else recipe["stack"][0]
    for j in recipe["join"]:
        text += f" + {j['part']}('{key_label(j['key'])}' 로 이음)"
    return text


_UNIT_TITLE = re.compile(r"(?i)^(?:단위|units?|uom)$")


_MOST_DESCRIBED = 2000  # 이보다 긴 표는 설명표가 아니라 기록이다


def described_columns(table: pd.DataFrame, names: Iterable[Any]) -> dict[str, str]:
    """다른 표의 열 이름과 그 뜻을 한 줄에 하나씩 적은 표면 {열 이름: 적힌 뜻}. 그런 표가 아니면 빈 것.

    한 열에 다른 표의 열 이름이 겹치지 않게 적혀 있고, 다른 열에 그 설명이 글로 적혀 있어야 한다.
    """
    if table.shape[1] < 2 or not 2 <= len(table) <= _MOST_DESCRIBED:
        return {}
    known = {normalize_column_name(c): str(c) for c in names}
    # 제목 줄이 없는 설명표는 첫 줄이 열 이름으로 읽힌다 — 그 줄도 함께 본다
    rows = [list(map(str, table.columns)), *table.astype(object).where(table.notna(), "").astype(str).values.tolist()]
    cells = [[v.strip() for v in row] for row in rows]
    hits = [sum(normalize_column_name(r[i]) in known for r in cells) for i in range(table.shape[1])]
    at = max(range(len(hits)), key=hits.__getitem__)
    filled = [r[at] for r in cells[1:] if r[at]]
    if hits[at] < max(3, 0.4 * len(filled)) or len(set(filled)) < 0.9 * len(filled):
        return {}
    mine = [r for r in cells if normalize_column_name(r[at]) in known]

    def says(i: int) -> float:
        """설명다운 정도 — 줄마다 다른 글의 평균 길이. 숫자나 되풀이되는 말(단위·형식)은 설명이 아니다."""
        texts = [r[i] for r in mine if r[i]]
        words = [t for t in texts if re.search(r"[^\W\d_]{2,}", t) and normalize_column_name(t) not in known]
        if len(words) < 0.6 * len(mine) or len(set(words)) < 0.6 * len(words):
            return 0.0
        return sum(map(len, words)) / len(words)

    best = max((i for i in range(table.shape[1]) if i != at), key=says)
    if not says(best):
        return {}
    unit = next((i for i, c in enumerate(cells[0]) if _UNIT_TITLE.match(c) and i not in (at, best)), None)
    out = {}
    for r in mine:
        if text := re.sub(r"\s+", " ", r[best]):
            with_unit = unit is not None and r[unit] and r[unit] not in text
            out[known[normalize_column_name(r[at])]] = text[:200] + (f" ({r[unit][:20]})" if with_unit else "")
    return out


def recipe_from(base: str, offers: list[dict[str, Any]], answers: dict[str, Any]) -> dict[str, Any]:
    """기준 표와 사람의 답 → 합치는 법. 답하지 않았거나 잇지 않기로 한 표는 넣지 않는다."""
    current = parse_combine(base) or {"stack": [base], "join": []}
    stack, join = list(current["stack"]), []
    for o in offers:
        said = answers.get(f"combine:{o['part']}")
        if o["kind"] == "stack" and said == "stack" and o["part"] not in stack:
            stack.append(o["part"])
        elif o["kind"] == "join" and said == "join":
            one = {"part": o["part"], "key": o["key"]}
            if o.get("by_values"):  # 이름이 다른 열로 잇는다 — 붙는 표의 열 이름도 적어 둔다
                one["other_key"] = o["other_key"]
            if o.get("zeros"):  # 한쪽에서 앞자리 0 이 사라진 번호 — 0 을 떼고 견준다(값은 그대로 둔다)
                one["zeros"] = o["zeros"]
            if o.get("period"):  # 기간마다 한 줄인 표 — 날짜가 든 기간의 줄을 붙인다
                one["period"] = o["period"]
            if o.get("twice"):  # 번호 몇 개가 두 번 적힌 목록 — 번호마다 한 줄만 붙인다
                one["once"] = True
            join.append(one)
    return {"stack": stack, "join": join}


def _list_safe_columns(df: pd.DataFrame, columns: list[str]) -> list[str]:
    hidden = find_pii_columns(df[[c for c in df.columns if str(c) in set(map(str, columns))]])
    return [c for c in columns if str(c) not in hidden][:2]


def _make_join_examples(
    base: pd.DataFrame, other: pd.DataFrame, key: Any, other_key: Any, added: list[str], zeros: bool | str = False
) -> list[str]:
    """이은 모습 예시 몇 줄: 기준 표의 이을 값 → 붙는 값. 사람 이름이나 연락처가 든 열은 보기로 쓰지 않는다."""
    show = _list_safe_columns(other, added)
    if not show or find_pii_columns(base[[*(key if isinstance(key, list) else [key])]]):
        return []
    left = keys_of(base, key, zeros)
    right = other.assign(__k=keys_of(other, other_key, zeros)).dropna(subset=["__k"]).drop_duplicates("__k")
    found = right.set_index("__k")
    lines = []
    for k in left.dropna().unique()[:50]:
        if k in found.index:
            vals = ", ".join(f"{c}={str(found.at[k, c])[:20]}" for c in show)
            lines.append(f"{key_label(key)}={str(k).replace(chr(31), ' + ')} → {vals}")
        if len(lines) >= _SAMPLE_ROWS:
            break
    return lines


def _blank_columns(raw: pd.DataFrame) -> set[str]:
    """값이 하나도 없는 열(견줄 모양의 이름)."""
    return {normalize_column_name(c) for c in raw.columns if raw[c].map(is_empty_value).all()}


def stack_gap(base: pd.DataFrame, raw: pd.DataFrame, part: str) -> list[str]:
    """같은 열인데 한쪽에서만 모두 비어 있는 열 — 평가용 파일의 비워 둔 맞힐 값(타겟)일 수 있다."""
    a, b = _blank_columns(base), _blank_columns(raw)
    names = {normalize_column_name(c): c for c in [*base.columns, *raw.columns]}
    both = {normalize_column_name(c) for c in base.columns} & {normalize_column_name(c) for c in raw.columns}
    out = [f"'{names[c]}' 열이 '{part}' 에서는 모두 비어 있습니다" for c in sorted((b - a) & both)]
    return out + [f"'{names[c]}' 열이 기준 표에서는 모두 비어 있습니다" for c in sorted((a - b) & both)]


def stacked_files(df: pd.DataFrame, source: str) -> tuple[list[dict[str, Any]], int]:
    """이어 붙인 표에서 (파일마다 이름과 줄 수, 앞 파일에 이미 있는 똑같은 줄 수)."""
    marks = pd.util.hash_pandas_object(df.drop(columns=[source]).astype(str), index=False)
    seen: set[int] = set()
    files, again = [], 0
    for name in df[source].unique():
        here = marks[(df[source] == name).to_numpy()]
        again += int(here.isin(seen).sum())
        seen.update(here)
        files.append({"name": str(name), "rows": len(here)})
    return files, again


def rewritten_rows(df: pd.DataFrame, source: str) -> list[dict[str, Any]]:
    """열이 같은 파일 가운데, 앞 파일에 이미 있는 번호를 값만 달리해 다시 적은 것. 이어 붙이면 같은 일이 두 번 들어간다.

    [{"name", "of", "key", "rows": 겹친 줄, "all": 그 파일의 줄, "changed": 값이 다른 줄, "columns": 달라진 열,
      "dated": 날짜도 모두 새로 적었나}]
    해마다 같은 사람을 다시 적은 파일은 때를 적은 열이 모두 다르다. 그런 것은 새 기록이다.
    """
    names = [str(n) for n in df[source].dropna().unique()]
    whole = {n: df[df[source] == n].drop(columns=[source]).reset_index(drop=True) for n in names}
    names.sort(key=lambda n: -len(whole[n]))  # 고친 줄만 모은 파일이 더 작다
    out = []
    for at, name in enumerate(names):
        for of in names[:at]:
            if (found := _written_again(whole[of], whole[name])) and found["changed"]:
                out.append({"name": name, "of": of, "all": len(whole[name]), **found})
                break
    return out


FILLED_LATER = 0.9  # 다른 칸의 이만큼이 '한쪽은 빈칸, 한쪽은 적힘'이면 나중에 채운 것이다


def copied_from(whole: pd.DataFrame, part: pd.DataFrame, name: str, of: str) -> str:
    """part 의 줄이 모두 whole 에도 있는 사본이면 그 까닭. 덜 채워진 채 먼저 뽑아 둔 옛 파일도 사본이다. 아니면 빈 글.

    겹치는 줄이 있어도 새 번호가 한 줄이라도 있거나, 빈칸을 채운 것이 아니라 값을 고쳐 적었으면 사본이 아니다.
    """
    theirs = {normalize_column_name(c): c for c in part.columns}
    both = [c for c in whole.columns if normalize_column_name(c) in theirs]
    if len(part) > len(whole) or len(both) < len(part.columns):
        return ""
    again = part[[theirs[normalize_column_name(c)] for c in both]].set_axis(both, axis=1).reset_index(drop=True)
    found = _written_again(whole[both].reset_index(drop=True), again)
    if not found or found["rows"] < len(part) or found["changed"] and found["filled"] < FILLED_LATER:
        return ""
    text = f"'{name}' 의 {len(part):,}줄은 '{found['key']}' 로 보면 모두 '{of}' 에도 있습니다."
    if found["changed"]:
        names = ", ".join(found["columns"][:4]) + (" 등" if len(found["columns"]) > 4 else "")
        text += f" 값이 다른 {found['changed']:,}줄은 이 파일에서 비어 있던 칸({names})이 '{of}' 에는 채워져 있어,"
        text += " 먼저 뽑아 둔 옛 파일로 보입니다."
    else:
        text += " 값도 똑같아 사본으로 보입니다."
    return text + " 이어 붙이면 같은 기록이 두 번 들어갑니다."


def _is_measured_number(column: pd.Series) -> bool:
    """소수나 큰 금액처럼 잰 값인가. 잰 값 둘을 묶으면 무엇이든 하나로 정해져 번호처럼 보인다."""
    v = _as_numbers(column)
    return v is not None and (bool((v.dropna() % 1 != 0).any()) or float(v.abs().max()) >= 1000 and v.nunique() > 50)


def _written_again(first: pd.DataFrame, again: pd.DataFrame) -> dict[str, Any] | None:
    names = list(first.columns)
    if len(names) < 3 or len(first) < ENOUGH_KEYS:
        return None
    # 주문번호와 순번처럼 두 열이 함께 번호인 표도 있다. 혼자 번호인 열이 있으면 그 열만 본다(새 번호면 새 기록이다)
    alone = [c for c in names if key_texts(first[c]).nunique() >= ENOUGH_KEYS and not holds_dates(first[c])]
    single = [c for c in alone if key_texts(first[c]).dropna().duplicated().mean() <= 0.01]
    # 10001 처럼 큰 숫자라도 이름이 '주문번호'면 번호다
    parts = [
        c
        for c in names[:6]
        if not holds_dates(first[c]) and (key_head(c) is not None or not _is_measured_number(first[c]))
    ]
    pairs = [[a, b] for a, b in combinations(parts, 2) if a in alone or b in alone]
    for c in single or pairs:
        a, b = keys_of(first, c).dropna(), keys_of(again, c).dropna()
        if a.duplicated().mean() > 0.01 or b.empty or b.duplicated().any():  # 앞 파일에 겹친 줄 몇 개는 봐준다
            continue
        a = a[~a.duplicated(keep="last")]
        both = b[b.isin(set(a))]
        if len(both) < min(5, CLOSE * len(b)) or len(both) < 0.1 * len(b):
            continue
        used = c if isinstance(c, list) else [c]
        rest = [x for x in names if x not in used]
        rows = pd.Series(a.index, index=a.to_numpy())[both.to_numpy()].to_numpy()
        old = first.loc[rows, rest].astype(str).to_numpy()
        new = again.loc[both.index, rest].astype(str).to_numpy()
        same = old == new
        # 따로 매긴 1, 2, 3… 은 번호만 겹치고 내용은 남남이다
        other = first.sample(len(rows), random_state=0, replace=True)[rest].astype(str).to_numpy()
        chance = float(np.mean(other == new))
        if same.mean() < CLOSE or same.mean() < chance + 0.3 * (1 - chance):
            continue
        if same.all() and len(both) < len(b):
            continue
        covered = len(both) / len(a)
        moved_on = [n for n in range(len(rest)) if not same[:, n].any()]
        dated = [n for n in moved_on if holds_dates(first[rest[n]]) or len({*old[:, n]}) == len({*new[:, n]}) == 1]
        # 때가 모두 다르면 새로 적은 기록이다. 다만 몇 줄만, 날짜 말고는 거의 그대로면 고친 날을 적은 것일 수 있다
        if dated and (covered >= CLOSE or np.delete(same, dated, axis=1).mean() < 0.8):
            continue
        moved = [str(x) for n, x in enumerate(rest) if not same[:, n].all()]
        # 어느 쪽 칸이 비었나. 읽기 전의 표에서는 빈칸이 빈 글이다
        blank = [
            (d.isna() | d.astype(str).apply(lambda c: c.str.strip().isin(["", "nan", "None"]))).to_numpy()
            for d in (again.loc[both.index, rest], first.loc[rows, rest])
        ]
        filled = float((blank[0] & ~blank[1])[~same].mean()) if moved else 0.0
        return {"key": key_label(c), "rows": len(both), "changed": int((~same.all(axis=1)).sum()), "columns": moved,
                "same": round(float(same.mean()), 3), "covered": round(covered, 3), "dated": bool(dated),
                "filled": round(filled, 3)}  # fmt: skip
    return None


def _period_sample(base: pd.DataFrame, clean: pd.DataFrame, how: dict[str, Any], added: list[str]) -> list[str]:
    met = period_rows(base, clean, how["key"], how["other_key"], how["period"]).dropna()
    lines, p, show = [], how["period"], _list_safe_columns(clean, added)
    if not show or find_pii_columns(base[[how["key"]]]):
        return []
    for i in met.index[:: max(1, len(met) // _SAMPLE_ROWS)][:_SAMPLE_ROWS]:
        row = clean.iloc[int(met[i])]
        span = f"{row[p['start']]} ~ {row[p['end']] if p['end'] else ''}".strip()
        values = ", ".join(f"{c}={str(row[c])[:20]}" for c in show)
        lines.append(f"{how['key']}={base.at[i, how['key']]}, {p['date']}={base.at[i, p['date']]} → {span} 의 {values}")
    return lines


def _strip_key_format(keys: pd.Series) -> set[str]:
    """적는 형식을 뺀 모양(C0012 · 0012 · 12 를 같게). 형식만 다른지 볼 때만 쓰고, 이 모양으로 잇지는 않는다."""
    return {re.sub(r"^0+(?=.)", "", re.sub(r"[^0-9]", "", k)) or k.lower() for k in keys.dropna().unique()}


def _as_numbers(column: pd.Series) -> pd.Series | None:
    v = pd.to_numeric(column, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return v if v.notna().sum() >= 0.9 * max(1, column.notna().sum()) else None


def worked_from(
    base: pd.DataFrame, clean: pd.DataFrame, key: str, other_key: str, added: list[str]
) -> list[dict[str, str]]:
    """붙을 열이 기준 표의 어떤 열을 번호마다 평균 내거나 더한 값인지. [{"column", "of", "how"}].

    그 열이 맞힐 값이면 답이 그대로 들어온다. 날짜가 있든 없든, 값만 견주면 안다.
    """
    left = key_texts(base[key])
    right = key_texts(clean[other_key])
    if left.nunique() < 5 or len(left.dropna()) < 2 * left.nunique():
        return []
    codes, keys = pd.factorize(left)
    numbers: dict[str, pd.Series] = {}
    how: dict[str, tuple[str, str]] = {}
    for c in map(str, base.columns):
        if c == key:
            continue
        v = _as_numbers(base[c])
        # 번호마다 하나로 정해진 값(상품의 단가)은 평균을 내도 그 값이다. 계산한 값이 아니라 같은 값을 두 번 적은 것이다
        if v is not None and v.nunique() > 2:
            if (v.groupby(codes).nunique() > 1).mean() >= 0.5:
                numbers[c], how[c] = v, (c, "")
        elif base[c].nunique() <= 6:
            for n, k in enumerate(base[c].dropna().unique()):
                name = f"{c}={n}"
                numbers[name], how[name] = (base[c] == k).where(base[c].notna()).astype(float), (c, f"'{k}' 의 몫을 센")
    if not numbers:
        return []
    by = pd.DataFrame(numbers).groupby(codes)
    shares = [n for n in numbers if how[n][1]]
    amounts = [n for n in numbers if not how[n][1]]
    made: list[tuple[pd.DataFrame, str]] = []
    if amounts:
        made += [(by[amounts].mean(), "평균 낸"), (by[amounts].sum(), "모두 더한")]
        made.append((by[amounts].median(), "가운데 값을 고른"))
    if shares:
        made += [(by[shares].mean(), ""), (by[shares].mean() * 100, "")]
    out = []
    for a in added:
        theirs = _as_numbers(clean[a]) if a in clean else None
        if theirs is None or theirs.nunique() < 5:
            continue
        theirs = theirs.groupby(right).first().dropna()
        want = theirs.reindex(keys).dropna().iloc[:MOST_KEYS]
        if len(want) < 5:
            continue
        digits = max((len(t.partition(".")[2]) for t in want.map(lambda v: f"{v:.10g}")), default=0)
        step, at = 10.0**-digits, keys.get_indexer(want.index)
        for table, said in made:
            if table.shape[1] and (c := _same_as(table.loc[at], want.to_numpy(dtype=float), step)):
                out.append({"column": a, "of": how[c][0], "how": how[c][1] or said})
                break
    return out


MOST_KEYS = 2000


def _same_as(table: pd.DataFrame, want: np.ndarray, step: float) -> str | None:
    """적은 자릿수까지 그 값과 같은 열. 반올림한 폭이 값의 퍼진 폭에 견주어 넓으면 우연히 맞기 쉬워 보지 않는다."""
    off = table.to_numpy(dtype=float) - want[:, None]
    have = np.isfinite(off)
    exact, near = np.abs(off) <= 1e-6 * np.maximum(1, np.abs(want[:, None])), np.abs(off) <= 0.501 * step + 1e-9
    for n, c in enumerate(table.columns):
        some = have[:, n]
        if some.sum() < 5 or len(np.unique(want[some])) < 5:
            continue
        if exact[some, n].mean() >= 0.95:
            return str(c)
        # 반올림해 적었다면 어긋난 폭이 고르게 퍼진다. 정해 둔 온도와 잰 온도의 평균은 가운데로 몰린다
        rounded = near[some, n].mean() >= 0.95 and off[some, n].std() >= 0.2 * step
        if rounded and step <= 0.2 * want[some].std():
            return str(c)
    return None


def offers_for(
    base: pd.DataFrame,
    others: list[tuple[str, pd.DataFrame]],
    drop_rows: Callable[[pd.DataFrame], list[int]] | None = None,
    base_name: str = "",
) -> list[dict[str, Any]]:
    """기준 표와 다른 표마다, 어떻게 합칠 수 있는지(또는 왜 못 하는지).

    base_name: 기준 표의 이름(이어 붙였으면 모두).
    """
    names = {normalize_column_name(c): c for c in base.columns}
    out = []
    for part, raw in others:
        theirs = {normalize_column_name(c): c for c in raw.columns}
        same = set(names) & set(theirs)
        only_base, only_other = sorted(set(names) - set(theirs)), sorted(set(theirs) - set(names))
        if same and len(same) >= 0.8 * max(len(names), len(theirs)):
            _offer_to_stack(only_base, only_other, base, raw, part, names, theirs, base_name, out)
            continue
        best: dict[str, Any] | None = None
        child, many, clean, named, best = find_best_key(
            raw, drop_rows, base, base_name, part, same, names, theirs, best
        )
        if best and best["match"] > 0:
            _offer_to_join(best, base, clean, named, out, part, raw)
            continue
        if best:
            ours, others_ = key_texts(base[best["key"]]), key_texts(raw[best["other_key"]])
            a, b = _strip_key_format(ours), _strip_key_format(others_)
            alike = bool(a) and len(a & b) >= 0.5 * len(a)
            left, right = ours.dropna().head(3).tolist(), others_.dropna().head(3).tolist()
            why = (
                f"같은 이름의 열 '{best['key']}' 이(가) 있지만 값이 하나도 맞지 않습니다"
                f"(기준 표: {left}, '{part}': {right}). 적는 형식이 다를 수 있습니다(예: 00123 과 123)."
                " 1단계는 값을 바꾸지 않으므로 형식을 맞춰 다시 올려 주세요."
            )
            if alike:
                out.append({"part": part, "kind": "format", "key": best["key"], "why": why, "rows": len(raw)})
                continue
        elif child:
            why = (
                f"'{child}' 하나에 '{part}' 의 행이 여러 개입니다(한 대상에 여러 기록)."
                " 이으려면 기록을 묶어 요약해야 하는데,"
                " 이것은 값을 새로 만드는 일이라 1단계에서 하지 않습니다."
            )
        elif many:
            why = f"'{many}' 값이 두 표 모두에서 겹쳐 나와, 이으면 행이 불어납니다."
            if not named and (told := told_twice(clean, theirs[normalize_column_name(many)])):
                why += f" '{part}' 에는 {told} 어느 줄이 맞는지 표만으로는 알 수 없습니다."
        else:
            why = "기준 표와 이름이 같은 열이 없어 이을 수 없습니다(값이 우연히 겹치는 열로는 잇지 않습니다)."
            if over := numbers_overlap(base, clean):
                why += (
                    f" 다만 '{over[0]}' 과(와) '{part}' 의 '{over[1]}' 은(는) 번호가 겹칩니다."
                    " 같은 것의 번호라면 두 열의 이름을 같게 적어 다시 올려 주세요."
                )
        if named and not best:
            why = (
                f"이름이 다른 두 열 '{named['key']}' 과(와) '{part}' 의 '{named['other_key']}' 이(가) 이어집니다. "
                + why
            )
        kind = "child" if child and not best else "many" if many and not best else "none"
        out.append({"part": part, "kind": kind, "key": {"child": child, "many": many}.get(kind),
                    "other_key": named["other_key"] if named else None, "why": why, "rows": len(raw)})  # fmt: skip
    return out


def _offer_to_join(
    best: dict[str, Any] | None,
    base: pd.DataFrame,
    clean: pd.DataFrame,
    named: Any,
    out: list[dict[str, Any]],
    part: str,
    raw: pd.DataFrame,
) -> None:
    """옆으로 이을 수 있는 표를 짝이 맞는 정도와 함께 적는다."""
    added = [str(c) for c in best["added"]]
    left = keys_of(base, best["key"])
    alone = find_unmatched_pile(left, keys_of(clean, best["other_key"])) if not isinstance(best["key"], list) else None
    single_key = not isinstance(best["key"], list) and not best.get("period") and not best.get("zeros")
    serial = not named and row_numbers(left) and row_numbers(keys_of(clean, best["other_key"]))
    out.append({
        "part": part, "kind": "join", "key": best["key"], "other_key": best["other_key"],
        "by_values": bool(best.get("by_values")), "digits": bool(best.get("digits")),
        "named": bool(named),
        "loose": bool(named and best.get("loose")),
        "worked": worked_from(base, clean, best["key"], best["other_key"], added) if single_key else [],
        "twice": {**best["twice"], "why": told_twice(clean, best["other_key"])} if best.get("twice") else None,
        "zeros": best.get("zeros") or False,
        "period": best.get("period"),
        "lonely": None if best.get("zeros") or best.get("period") else alone,
        "match": round(best["match"], 4), "columns": added, "rows": len(clean), "undated": not has_dates(raw),
        "blank_keys": int(left.isna().sum()), "serial": serial,
        "sample": _make_join_examples(base, clean, best["key"], best["other_key"], added, best.get("zeros") or False)
        if not best.get("period") else _period_sample(base, clean, best, added),
    })  # fmt: skip


def _offer_to_stack(
    only_base: Any,
    only_other: Any,
    base: pd.DataFrame,
    raw: pd.DataFrame,
    part: str,
    names: list[str],
    theirs: Any,
    base_name: str,
    out: list[dict[str, Any]],
) -> None:
    """열 구성이 같은 표를 아래로 이어 붙일 수 있는지 적는다."""
    why = "열 구성이 같은 표입니다." if not only_base and not only_other else "열 구성이 거의 같습니다."
    gap = stack_gap(base, raw, part)
    if gap:
        why += " " + " / ".join(gap[:3]) + "."
        why += " 맞힐 값(타겟)을 비워 둔 평가용 파일이면 이어 붙이면 안 됩니다."
    if only_base or only_other:
        gap = []
        if only_base:
            gap.append(f"기준 표에만 있는 열: {', '.join(names[c] for c in only_base[:5])}")
        if only_other:
            gap.append(f"'{part}' 에만 있는 열: {', '.join(theirs[c] for c in only_other[:5])}")
        why += " " + " / ".join(gap) + "."
        why += " 맞힐 값(타겟)이 한쪽에만 있으면 학습용·평가용 파일일 수 있어, 이어 붙이면 안 됩니다."
    copy = copied_from(base, raw, part, base_name or "기준 표")
    same_shape = not only_base and not only_other and not gap and not copy
    one = {"part": part, "kind": "stack", "why": copy or why, "rows": len(raw), "same": same_shape}
    out.append({**one, "copy": bool(copy)})


def join_one(
    base: pd.DataFrame,
    other: pd.DataFrame,
    key: Any,
    part: str,
    drop_rows: Callable[[pd.DataFrame], list[int]],
    other_key: str | None = None,
    zeros: bool | str = False,
    once: bool = False,
    period: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """붙는 표의 열을 기준 표 옆에 잇는다(다대일, 왼쪽 기준). 행 수와 순서는 그대로다."""
    theirs = {normalize_column_name(c): c for c in other.columns}
    ours = key if isinstance(key, list) else [key]
    used = [theirs.get(normalize_column_name(k)) for k in ours] if other_key is None else [other_key]
    if any(u is None or u not in other.columns for u in used) or any(k not in base.columns for k in ours):
        raise ValueError(f"'{part}' 표에 이을 열 '{key_label(key)}' 이(가) 없습니다.")
    other = clean_rows(other, drop_rows)  # 붙는 표의 빈 줄·합계·설명 줄은 잇기 전에 뺀다
    if once and len(used) == 1 and (single := once_per_key(other, used[0])):
        other = single[0]
    if period:
        if any(c and c not in other.columns for c in (period["start"], period["end"])) or period["date"] not in base:
            raise ValueError(f"'{part}' 표를 기간으로 이을 열이 없습니다.")
        right = other.assign(__k=[float(i) for i in range(len(other))])
        left = base.assign(__k=period_rows(base, other, key, used[0], period).astype(float))
        used = [*used, *(c for c in (period["start"], period["end"]) if c)]
    else:
        right = other.assign(__k=keys_of(other, used if len(used) > 1 else used[0], zeros)).dropna(subset=["__k"])
        left = base.assign(__k=keys_of(base, key, zeros))
    if right["__k"].duplicated().any():
        raise ValueError(f"'{part}' 표에서 '{key_label(key)}' 값이 겹쳐, 이으면 행이 불어납니다.")
    stem = re.sub(r"\.[A-Za-z0-9]+$", "", part.rsplit(" › ", 1)[0]) or part
    taken = {normalize_column_name(c) for c in base.columns}
    rename = {}
    for c in other.columns:
        if c in used:
            continue
        new = str(c) if normalize_column_name(c) not in taken else f"{stem}_{c}"
        n = 2
        while normalize_column_name(new) in taken:
            new, n = f"{stem}_{c}_{n}", n + 1
        taken.add(normalize_column_name(new))
        rename[c] = new
    right = right.drop(columns=used).rename(columns=rename)
    out = left.merge(right, how="left", on="__k", validate="many_to_one", sort=False)
    if len(out) != len(base):  # 왼쪽 기준 다대일이면 일어나지 않는다 — 일어나면 조용히 넘어가지 않는다
        raise ValueError(f"'{part}' 표를 이으니 행 수가 {len(base):,} → {len(out):,} 로 바뀌었습니다.")
    matched = float(left["__k"].isin(set(right["__k"])).mean()) if len(left) else 0.0
    left_over = int((~right["__k"].isin(set(left["__k"].dropna()))).sum())  # 붙는 표에만 있는 줄 — 들어가지 않는다
    out = out.drop(columns=["__k"])
    out.index = base.index
    return out, {"part": part, "key": key, "match": round(matched, 4), "columns": list(rename.values()),
                 "left_over": left_over, "rows": len(right),
                 "from": {str(c): new for c, new in rename.items()}}  # fmt: skip
