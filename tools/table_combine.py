"""tools.table_combine — 여러 파일을 함께 올렸을 때, 표들을 어떻게 이을 수 있는지 보고 정한 대로 합친다.

함께 올린 파일은 묶음(``tools.file_bundle``) 하나로 저장되고, 표 읽기가 그 안의 표를 모두 읽는다. 여기서는

- 기준 표(맞힐 값이 든 표)와 다른 표 사이의 관계를 계산으로 본다: 이어 붙일 수 있나, 같은 이름의 열로 이을 수 있나,
  한 대상에 여러 행인 표(일대다)·여러 대 여러(다대다)·이을 열이 없는 표인가.
- 사람이 정한 합치는 법(recipe)대로 원본 그대로의 표를 합친다. 값은 바꾸지 않는다.

합치는 법은 고른 표 이름(sheet) 자리에 ``합친 표 {...}`` 글로 적는다. 그래서 진단 기록·캐시·뒤 단계의 표 읽기가
지금 길을 그대로 타면서 언제나 같은 합친 표를 다시 만든다.

조용히 틀리지 않게 지키는 것:
- 이름이 같은 열만 이을 열 후보로 본다. 값이 우연히 겹치는 열(주문번호 1~5000 과 고객번호 1~5000)로는 잇지 않는다.
- 붙는 표에서 이을 열의 값이 모두 다를 때만 잇는다(다대일). 행 수와 순서가 그대로인지 검사한다.
- 이을 열은 원본 글자 그대로 견준다("00123" 과 123 은 다르다). 맞춰 바꾸지 않는다.
- 잇기는 언제나 사람이 확인한다. AI 가 혼자 잇지 않는다.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

import pandas as pd

COMBINED = "합친 표"
_DATE = re.compile(r"(?:19|20)\d\d[-/.]\d{1,2}(?:[-/.]\d{1,2})?(?:[ T].*)?\Z|(?:19|20)\d\d(?:0[1-9]|1[0-2])\d\d\Z")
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
        text += f" + {j['part']}('{j['key']}' 로 이음)"
    return text


def recipe_from(base: str, offers: list[dict[str, Any]], answers: dict[str, Any]) -> dict[str, Any]:
    """기준 표와 사람의 답 → 합치는 법. 답하지 않았거나 잇지 않기로 한 표는 넣지 않는다."""
    current = parse_combine(base) or {"stack": [base], "join": []}
    stack, join = list(current["stack"]), []
    for o in offers:
        said = answers.get(f"combine:{o['part']}")
        if o["kind"] == "stack" and said == "stack" and o["part"] not in stack:
            stack.append(o["part"])
        elif o["kind"] == "join" and said == "join":
            join.append({"part": o["part"], "key": o["key"]})
    return {"stack": stack, "join": join}


# ---------------------------------------------------------------------------
# 관계 보기
# ---------------------------------------------------------------------------
def plain(name: Any) -> str:
    """열 이름을 견줄 모양으로(띄어쓰기·밑줄·대소문자 무시)."""
    return re.sub(r"[\s_\-]+", "", str(name)).lower()


def key_texts(column: pd.Series) -> pd.Series:
    """이을 열의 값을 원본 글자로 견줄 모양으로. 빈 칸은 None. 엑셀이 숫자로 적은 123 은 '123'(앞자리 0 은 살린다)."""

    def one(v: Any) -> Any:
        if v is None or (isinstance(v, float) and v != v):
            return None
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        text = str(v).strip()
        return text or None

    codes, uniques = pd.factorize(column, use_na_sentinel=True)
    words = [one(u) for u in uniques] + [None]
    return pd.Series([words[c] for c in codes], index=column.index, dtype=object)


def _has_dates(raw: pd.DataFrame) -> bool:
    """날짜로 보이는 열이 있나(이름이나 값). 없으면 그 표의 값이 언제 적힌 것인지 알 수 없다."""
    for c in raw.columns:
        if re.search(r"(?i)날짜|일자|일시|date|time|월$|연도|year", str(c)):
            return True
        s = raw[c].dropna().head(200)
        if len(s) and pd.api.types.is_datetime64_any_dtype(s):
            return True
        texts = s.astype(str).str.strip()
        if len(texts) and texts.str.match(_DATE).mean() >= 0.8:
            return True
    return False


def _sample(base: pd.DataFrame, other: pd.DataFrame, key: str, other_key: str, added: list[str]) -> list[str]:
    """이은 모습 예시 몇 줄: 기준 표의 이을 값 → 붙는 값. 값은 개인정보를 가린 뒤 보인다(화면에서)."""
    show = added[:2]
    left = key_texts(base[key])
    right = other.assign(__k=key_texts(other[other_key])).dropna(subset=["__k"]).drop_duplicates("__k")
    found = right.set_index("__k")
    lines = []
    for k in left.dropna().unique()[:50]:
        if k in found.index:
            vals = ", ".join(f"{c}={str(found.at[k, c])[:20]}" for c in show)
            lines.append(f"{key}={k} → {vals}")
        if len(lines) >= _SAMPLE_ROWS:
            break
    return lines


def _empty(v: Any) -> bool:
    return v is None or (isinstance(v, float) and v != v) or str(v).strip() == ""


def clean_rows(raw: pd.DataFrame, drop_rows: Callable[[pd.DataFrame], list[int]] | None) -> pd.DataFrame:
    """붙는 표에서 빈 줄과 합계·설명 줄을 뺀다(잇기 전에, 그리고 이을 수 있는지 볼 때 똑같이)."""
    out = raw.loc[~raw.map(_empty).all(axis=1)].reset_index(drop=True)
    gone = drop_rows(out) if drop_rows else []
    return out.drop(index=gone, errors="ignore").reset_index(drop=True)


def _blank_columns(raw: pd.DataFrame) -> set[str]:
    """값이 하나도 없는 열(견줄 모양의 이름)."""
    return {plain(c) for c in raw.columns if raw[c].map(_empty).all()}


def _row_numbers(keys: pd.Series) -> bool:
    """0 이나 1 부터 차례로 매긴 번호인가 — 행 번호일 수 있다."""
    filled = keys.dropna()
    digits = filled[filled.str.fullmatch(r"\d{1,9}")]
    if not len(digits) or len(filled) - len(digits) > max(3, 0.01 * len(filled)):  # 합계·소계 몇 줄은 봐준다
        return False
    nums = digits.astype(int)
    return nums.is_unique and nums.min() in (0, 1) and nums.max() - nums.min() + 1 == len(nums)


def stack_gap(base: pd.DataFrame, raw: pd.DataFrame, part: str) -> list[str]:
    """같은 열인데 한쪽에서만 모두 비어 있는 열 — 평가용 파일의 비워 둔 맞힐 값(타겟)일 수 있다."""
    a, b = _blank_columns(base), _blank_columns(raw)
    names = {plain(c): c for c in [*base.columns, *raw.columns]}
    both = {plain(c) for c in base.columns} & {plain(c) for c in raw.columns}
    out = [f"'{names[c]}' 열이 '{part}' 에서는 모두 비어 있습니다" for c in sorted((b - a) & both)]
    return out + [f"'{names[c]}' 열이 기준 표에서는 모두 비어 있습니다" for c in sorted((a - b) & both)]


def offers_for(
    base: pd.DataFrame,
    others: list[tuple[str, pd.DataFrame]],
    drop_rows: Callable[[pd.DataFrame], list[int]] | None = None,
) -> list[dict[str, Any]]:
    """기준 표와 다른 표마다, 어떻게 합칠 수 있는지(또는 왜 못 하는지)."""
    names = {plain(c): c for c in base.columns}
    out = []
    for part, raw in others:
        theirs = {plain(c): c for c in raw.columns}
        same = set(names) & set(theirs)
        only_base, only_other = sorted(set(names) - set(theirs)), sorted(set(theirs) - set(names))
        if same and len(same) >= 0.8 * max(len(names), len(theirs)):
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
            same_shape = not only_base and not only_other and not gap
            out.append({"part": part, "kind": "stack", "why": why, "rows": len(raw), "same": same_shape})
            continue
        best: dict[str, Any] | None = None
        child = many = None
        clean = clean_rows(raw, drop_rows) if same else raw
        for k in sorted(same):
            left, right = key_texts(base[names[k]]), key_texts(clean[theirs[k]])
            filled = right.dropna()
            if not len(filled) or not left.notna().any():
                continue
            unique_right = not filled.duplicated().any()
            matched = float(left.isin(set(filled)).mean())  # 열쇠가 빈 행도 분모에 — 그 행은 짝이 없다
            if unique_right:
                if best is None or matched > best["match"]:
                    added = [c for c in raw.columns if plain(c) != k]
                    best = {"key": names[k], "other_key": theirs[k], "match": matched, "added": added}
            elif not left.dropna().duplicated().any():
                child = child or names[k]
            else:
                many = many or names[k]
        if best and best["match"] > 0:
            added = [str(c) for c in best["added"]]
            left = key_texts(base[best["key"]])
            serial = _row_numbers(left) and _row_numbers(key_texts(clean[best["other_key"]]))
            out.append({
                "part": part, "kind": "join", "key": str(best["key"]), "other_key": str(best["other_key"]),
                "match": round(best["match"], 4), "columns": added, "rows": len(clean), "undated": not _has_dates(raw),
                "blank_keys": int(left.isna().sum()), "serial": serial,
                "sample": _sample(base, clean, best["key"], best["other_key"], added),
            })  # fmt: skip
            continue
        if best:
            left = key_texts(base[best["key"]]).dropna().head(3).tolist()
            right = key_texts(raw[best["other_key"]]).dropna().head(3).tolist()
            why = (
                f"같은 이름의 열 '{best['key']}' 이(가) 있지만 값이 하나도 맞지 않습니다"
                f"(기준 표: {left}, '{part}': {right}). 적는 형식이 다를 수 있습니다(예: 00123 과 123)."
                " 1단계는 값을 바꾸지 않으므로 형식을 맞춰 다시 올려 주세요."
            )
        elif child:
            why = (
                f"'{child}' 하나에 '{part}' 의 행이 여러 개입니다(한 대상에 여러 기록)."
                " 이으려면 기록을 묶어 요약해야 하는데,"
                " 이것은 값을 새로 만드는 일이라 1단계에서 하지 않습니다."
            )
        elif many:
            why = f"'{many}' 값이 두 표 모두에서 겹쳐 나와, 이으면 행이 불어납니다."
        else:
            why = "기준 표와 이름이 같은 열이 없어 이을 수 없습니다(값이 우연히 겹치는 열로는 잇지 않습니다)."
        out.append({"part": part, "kind": "child" if child and not best else "many" if many and not best else "none",
                    "why": why, "rows": len(raw)})  # fmt: skip
    return out


# ---------------------------------------------------------------------------
# 합치기
# ---------------------------------------------------------------------------
def join_one(
    base: pd.DataFrame,
    other: pd.DataFrame,
    key: str,
    part: str,
    drop_rows: Callable[[pd.DataFrame], list[int]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """붙는 표의 열을 기준 표 옆에 잇는다(다대일, 왼쪽 기준). 행 수와 순서는 그대로다."""
    theirs = {plain(c): c for c in other.columns}
    other_key = theirs.get(plain(key))
    if other_key is None or key not in base.columns:
        raise ValueError(f"'{part}' 표에 이을 열 '{key}' 이(가) 없습니다.")
    other = clean_rows(other, drop_rows)  # 붙는 표의 빈 줄·합계·설명 줄은 잇기 전에 뺀다
    right = other.assign(__k=key_texts(other[other_key])).dropna(subset=["__k"])
    if right["__k"].duplicated().any():
        raise ValueError(f"'{part}' 표에서 '{key}' 값이 겹쳐, 이으면 행이 불어납니다.")
    stem = re.sub(r"\.[A-Za-z0-9]+$", "", part.rsplit(" › ", 1)[0]) or part
    taken = {plain(c) for c in base.columns}
    rename = {}
    for c in other.columns:
        if c == other_key:
            continue
        new = str(c) if plain(c) not in taken else f"{stem}_{c}"
        n = 2
        while plain(new) in taken:
            new, n = f"{stem}_{c}_{n}", n + 1
        taken.add(plain(new))
        rename[c] = new
    right = right.drop(columns=[other_key]).rename(columns=rename)
    left = base.assign(__k=key_texts(base[key]))
    out = left.merge(right, how="left", on="__k", validate="many_to_one", sort=False)
    if len(out) != len(base):  # 왼쪽 기준 다대일이면 일어나지 않는다 — 일어나면 조용히 넘어가지 않는다
        raise ValueError(f"'{part}' 표를 이으니 행 수가 {len(base):,} → {len(out):,} 로 바뀌었습니다.")
    matched = float(left["__k"].isin(set(right["__k"])).mean()) if len(left) else 0.0
    out = out.drop(columns=["__k"])
    out.index = base.index
    return out, {"part": part, "key": key, "match": round(matched, 4), "columns": list(rename.values())}
