"""진단하는 동안 화면에 보일 장면 — 그래프·표 하나와 친숙한 멘트.

숫자와 숫자를 읽은 말은 모두 여기서 계산한다. AI 의 글은 열의 뜻과 이유에만 쓴다.
개인정보 열은 개수만 세고 값은 싣지 않는다. 열이 수천 개여도 장면의 크기는 일정하다.

장면 = {"id", "at"(``RAIL`` 의 몇 번째), "title", "note", "doing"(지금 하는 일), "kind"(그리는 모양), "data"}
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from ada.security.pii_masking import Masker, mask_text
from pipelines.tabular_ml.diagnosis.column_checks import is_date, is_number
from pipelines.tabular_ml.diagnosis.data_description import (
    can_measure_far,
    count_known,
    list_far_values,
    list_late_columns,
)

Scene = dict[str, Any]
RAIL = ("파일 열기", "크기와 구성", "상태 훑기", "열의 뜻 파악", "맞힐 값", "판정")
OPEN, SIZE, STATE, MEANING, TARGET, VERDICT = range(6)
HIDDEN = "●●●●"
BINS = 24
_FIRST_ROWS, _FIRST_COLUMNS, _BARS, _CARDS, _STRIP = 4, 8, 8, 120, 56
_DATE = r"(?:\d{4}\s*[-./년]\s*\d{1,2}\s*[-./월]\s*\d{1,2}|\d{1,2}[-./]\d{1,2}[-./]\d{4})(?!\d)"
_ODD_DOING = "이상한 값을 찾는 중"
# AI 에게 시킬 때 쓰는 이름이 생각에 섞여 나온다 — 화면에는 우리말로 바꿔 보인다
_INNER_WORDS = {
    "late_columns": "결과 뒤에 적히는 열", "fixed_meanings": "고친 뜻", "past_cases": "지난 사례",
    "unsure_columns": "뜻이 불확실한 열", "target_options": "맞힐 수 있는 열", "leaks": "정답 누출",
    "leak": "정답 누출",
}  # fmt: skip
_INNER = re.compile(rf"(?<![\w'\"‘])({'|'.join(_INNER_WORDS)})(?![a-z_'\"’])", re.IGNORECASE)
_KIND = {"number": "숫자", "category": "글자", "text": "긴 글", "date": "날짜", "empty": "빈 열"}
_KNOWN = {"told": "알려 주신 뜻", "named": "이름으로 파악", "guess": "추정", "unknown": "모름"}


def make_scene(sid: str, at: int, title: str, note: str, doing: str, kind: str, data: dict[str, Any]) -> Scene:
    return {"id": sid, "at": at, "title": title, "note": note, "doing": doing, "kind": kind, "data": data}


def open_scene(df: pd.DataFrame, info: dict[str, Any], masker: Masker) -> Scene:
    """표를 열었다 — 처음 몇 줄."""
    names = [str(c) for c in df.columns[:_FIRST_COLUMNS]]
    private = [masker.hides(c) for c in names]
    alone = [_is_different_by_row(df.iloc[:, i]) for i in range(len(names))]
    rows = [[_show_cell(masker, c, v, hide) for c, v, hide in zip(names, row, alone, strict=True)]
            for row in df.iloc[:_FIRST_ROWS, :_FIRST_COLUMNS].itertuples(index=False)]  # fmt: skip
    left = df.shape[1] - len(names)
    foot = [f"열 {df.shape[1]:,}개 가운데 {len(names)}개만 보여 드려요."] if left > 0 else []
    if any(private):
        foot.append("개인정보로 보이는 열은 가렸어요.")
    if any(a and not p for a, p in zip(alone, private, strict=True)):
        foot.append("줄마다 다른 글자도 누구인지 드러날 수 있어 가렸어요.")
    heading = "제목 줄을 찾았고, 그 아래부터 자료네요."
    if info.get("header_row", 1) is None:
        heading = "제목 줄이 없어서 열마다 임시 이름을 붙였어요."
    totals = len(info.get("total_rows") or [])
    about = f"합계로 보이는 줄이 {totals}개 있어요." if totals else "합계 줄은 따로 없어요."
    return make_scene(
        "open", OPEN, "표를 잘 열었어요!", f"{heading} {about}", "표를 여는 중", "table",
        {"columns": names, "rows": rows, "foot": " ".join(foot)},
    )  # fmt: skip


def size_scene(df: pd.DataFrame, report: dict[str, Any], info: dict[str, Any]) -> Scene:
    """크기와 열의 구성."""
    rows, columns = len(df), report["columns"]
    kinds: dict[str, int] = {}
    for c in columns:
        kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
    counts = [{"kind": k, "label": _KIND[k], "count": kinds[k]} for k in _KIND if kinds.get(k)]
    size = (
        "작은 편이라 결과가 흔들릴 수 있고,"
        if rows < 1_000
        else "아담해서 금방 볼 수 있고,"
        if rows < 10_000
        else "넉넉하고,"
        if rows < 200_000
        else "꽤 크고,"
    )
    tiles = [_make_tile(f"{rows:,}", "행 (줄)"), _make_tile(f"{len(columns):,}", "열 (칸)")]
    if info.get("bytes"):
        tiles.append(_make_tile(_format_file_size(info["bytes"]), "파일 크기"))
    return make_scene(
        "size", SIZE, f"{rows:,}줄, {len(columns):,}칸짜리 표네요.",
        f"크기가 {size} " + ", ".join(f"{c['label']} {c['count']:,}개" for c in counts) + "로 이루어져 있어요.",
        "크기를 세는 중", "size",
        {"tiles": tiles, "counts": counts, "more": max(0, len(columns) - _STRIP),
         "columns": [{"name": c["name"], "kind": c["kind"]} for c in columns[:_STRIP]]},
    )  # fmt: skip


def missing_scene(report: dict[str, Any]) -> Scene:
    """빈칸이 어디에 많은지."""
    rows = report["table"]["rows"]
    blank = sorted((c for c in report["columns"] if c["n_missing"]), key=lambda c: -c["n_missing"])
    doing = "빈칸을 세는 중"
    if not blank:
        return make_scene("missing", STATE, "빈칸이 하나도 없어요!", "모든 칸이 채워져 있네요.", doing, "tiles",
                     {"tiles": [_make_tile("0", "빈칸"),
                                _make_tile(f"{rows * len(report['columns']):,}", "살펴본 칸")]})  # fmt: skip
    top = blank[0]
    full = len(report["columns"]) - len(blank)
    foot = f"나머지 {full:,}개 열은 빈칸이 없어요." if full else "모든 열에 빈칸이 조금씩 있어요."
    title = f"빈칸은 ‘{top['name']}’ 열에 제일 많네요."
    return make_scene(
        "missing",
        STATE,
        title,
        f"{_say_share_in_words(top['missing'])} 비었어요. 빈칸이 있는 열은 모두 {len(blank):,}개예요.",
        doing,
        "bars",
        {
            "heading": f"열마다 빈칸이 몇 개인지 (전체 {rows:,}줄)",
            "foot": foot,
            "bars": [
                _make_bar(c["name"], c["missing"], f"{c['n_missing']:,}개 ({_format_percent(c['missing'])})", i == 0)
                for i, c in enumerate(blank[:_BARS])
            ],
        },
    )


def odd_scene(table: pd.DataFrame, report: dict[str, Any], masker: Masker) -> Scene:
    """유난히 튀는 값이 어느 열에 많은지."""
    doing = _ODD_DOING
    every = list_far_values(table, report, masker)
    found = [f for f in every if not f["long_tail"]]
    copies = int(table.duplicated().sum()) if table.shape[1] else 0
    tiles = [_make_tile(f"{len(found):,}", "튀는 값이 있는 열"), _make_tile(f"{copies:,}", "똑같은 줄"),
             _make_tile(f"{len(report['pii']):,}", "개인정보 열")]  # fmt: skip
    numbers = [c for c in report["columns"] if c["kind"] == "number" and c["role"] == "input" and not c.get("pii")]
    if not numbers:
        title = "숫자를 잰 열이 없어서 튀는 값은 볼 게 없어요."
        return make_scene("odd", STATE, title, _describe_copies(copies), doing, "tiles", {"tiles": tiles})
    measured = [c for c in numbers if can_measure_far(c)]
    if not measured:
        title = "튀는 값을 잴 만한 숫자 열이 없어요."
        note = f"숫자 열의 값이 몇 가지뿐이거나 대부분 같은 값이에요. {_describe_copies(copies)}"
        return make_scene("odd", STATE, title, note, doing, "tiles", {"tiles": tiles})
    flat = sum(c["n_unique"] >= 10 for c in numbers) - len(measured)
    flat_note = f" 열 {flat:,}개는 대부분 같은 값이라 재지 않았어요." if flat else ""
    if not found:
        tail = every[0] if every else None
        name = tail["name"] if tail else max(measured, key=lambda c: c["n_unique"])["name"]
        title, note = "유난히 튀는 값은 보이지 않아요.", _describe_copies(copies) + flat_note
        if tail:
            title = f"튀는 값이라기보다 ‘{name}’ 열이 한쪽으로 길게 퍼져 있어요."
            note = f"멀리 떨어진 값이 {_format_percent(tail['share'])}나 돼요. 다음 단계에 알려 둘게요.{flat_note}"
        shape = make_histogram(table[name], tail["low"], tail["high"]) if tail else make_histogram(table[name])
        data = {"heading": f"‘{name}’ 열의 값이 퍼진 모양", "tiles": tiles, **shape}
        return make_scene("odd", STATE, title, note, doing, "histogram", data)
    top = found[0]
    side = "크거나 작은" if top["low_count"] and top["high_count"] else "큰" if top["high_count"] else "작은"
    note = f"나머지 값보다 훨씬 {side} 값이에요. 실제 값일 수도 있어서 고치지 않고 다음 단계에 알려 둘게요.{flat_note}"
    title = f"유난히 튀는 값은 ‘{top['name']}’ 열에 제일 많네요. {top['count']:,}개예요."
    return make_scene(
        "odd", STATE, title, note, doing, "histogram",
        {"heading": f"‘{top['name']}’ 열의 값이 퍼진 모양", "tiles": tiles,
         **make_histogram(table[top["name"]], top["low"], top["high"]),
         "bars": [_make_bar(f["name"], f["count"] / top["count"], f"{f['count']:,}개", i == 0)
                  for i, f in enumerate(found[:5])]},
    )  # fmt: skip


def meaning_scene(report: dict[str, Any], understood: dict[str, Any], *, finished: bool) -> Scene:
    """무슨 자료이고 열마다 무슨 뜻인지."""
    about, known = understood.get("about") or {}, understood.get("columns") or {}
    names = [c["name"] for c in report["columns"]]
    ordered = [c for c in names if c in known] + [c for c in names if c not in known]
    cards = []
    for c in ordered[:_CARDS]:
        k = known.get(c)
        cards.append({"name": c, "state": k["state"], "meaning": k["meaning"] or k.get("why") or "", "unit": k["unit"],
                      "basis": k["basis"]}
                     if k else {"name": c, "state": "wait", "meaning": "", "unit": "", "basis": ""})  # fmt: skip
    count = count_known(list(known.values()))
    title = f"‘{about['what']}’ 같아요." if about.get("what") else "어떤 자료인지 알아보고 있어요."
    if about.get("row"):
        title += (
            f" 한 줄이 ‘{about['row']}’이네요." if _has_batchim(about["row"]) else f" 한 줄이 ‘{about['row']}’네요."
        )
    tally = " · ".join(f"{_KNOWN[s]} {n:,}개" for s, n in count.items() if n)
    note = f"열 {len(names):,}개의 뜻을 모두 살펴봤어요. {tally}"
    if not finished:
        note = f"열의 뜻을 하나씩 알아보고 있어요. {len(names):,}개 중 {len(known):,}개" + (
            f" ({tally})" if tally else ""
        )
    return make_scene("meaning", MEANING, title, note, "열의 뜻을 알아보는 중", "cards",
                 {"cards": cards, "more": max(0, len(names) - _CARDS), "counts": count})  # fmt: skip


def target_scene(table: pd.DataFrame, report: dict[str, Any], known: dict[str, Any], why: str) -> Scene | None:
    """맞힐 값 하나와 그 값이 나뉜 모양. known: 그 열의 뜻(``understood``)."""
    meaning, codes = known.get("meaning") or "", known.get("codes") or {}
    found = report["target"] or {}
    name = found.get("name")
    if not name or not found.get("type"):
        return None
    title = f"맞힐 값은 ‘{name}’ 열로 잡았어요."
    data: dict[str, Any] = {"name": name, "meaning": meaning}
    if found["type"] == "classification" and found.get("classes"):
        total = max(1, found["rows"])
        top = found["classes"][:5]
        rest = total - sum(n for _, n in top)
        data["split"] = [{"label": _add_meaning_to_value(k, codes), "count": n, "share": n / total} for k, n in top]
        if rest > 0:
            label = f"나머지 {found['n_unique'] - len(top)}가지"
            data["split"].append({"label": label, "count": rest, "share": rest / total})
        data["heading"] = f"값마다 몇 줄인지 (전체 {total:,}줄)"
    elif name in table and is_number(table[name]):
        data.update(make_histogram(table[name]), heading=f"‘{name}’ 열의 값이 퍼진 모양")
    scores = sorted((found.get("scores") or {}).items(), key=lambda kv: -kv[1])[:5]
    data["strong"] = [_make_bar(c, s, f"{s:.0%}", i == 0) for i, (c, s) in enumerate(scores) if s > 0.02]
    data["late"] = sorted(list_late_columns(report))[:8]
    note = mask_text(" ".join(x for x in (f"{meaning}." if meaning else "", why) if x))[:300]
    return make_scene("target", TARGET, title, note, "맞힐 값을 정하는 중", "target", data)


def look_scene(step: int, thought: str, columns: list[str], table: pd.DataFrame, masker: Masker, label: str) -> Scene:
    """AI 가 확인한 것 하나 — 생각과 들여다본 열의 그림."""
    data: dict[str, Any] = {"label": label}
    for name in columns:
        if name not in table:
            continue
        if masker.hides(name):
            data["heading"] = f"‘{name}’ 열은 개인정보라 값을 보여 드리지 않아요."
            continue
        data.update(column_chart(table[name], name, masker))
        break
    title = f"{label}: ‘{columns[0]}’ 열" if columns else label
    return make_scene(f"look-{step}", TARGET, title, _take_first_sentences(mask_text(thought)),
                 f"의심스러운 곳을 조사하는 중 ({label})", "look", data)  # fmt: skip


def replace_internal_words(thought: str) -> str:
    """AI 의 생각에 섞인 내부 이름을 우리말로."""
    return _INNER.sub(lambda m: _INNER_WORDS[m[1].lower()], thought)


def _take_first_sentences(thought: str) -> str:
    """장면에는 앞의 두 문장만 보인다. 전체는 끝난 뒤 'AI 가 조사한 과정'에서 본다."""
    return " ".join(re.split(r"(?<=[다요]\.)\s+", replace_internal_words(thought).strip())[:2])[:200]


def column_chart(s: pd.Series, name: str, masker: Masker) -> dict[str, Any]:
    """열 하나의 모양. 숫자는 막대가 이어진 그림, 글자는 많은 값부터."""
    if is_number(s) and s.nunique() > 12:
        return {"heading": f"‘{name}’ 열의 값이 퍼진 모양", **make_histogram(s)}
    values = s.dropna()
    if values.empty:
        return {"heading": f"‘{name}’ 열은 비어 있어요."}
    if _is_different_by_row(values):
        return {"heading": f"‘{name}’ 열은 줄마다 값이 달라서 그림으로 볼 게 없어요."}
    if is_date(values):
        values = values.dt.strftime("%Y-%m")
    counts = values.value_counts()
    most = int(counts.iloc[0])
    return {
        "heading": f"‘{name}’ 열에 많은 값",
        "bars": [_make_bar(_show_masked(masker, name, k), int(n) / most, f"{int(n):,}개", i == 0)
                 for i, (k, n) in enumerate(counts.head(6).items())],
        "foot": f"모두 {len(counts):,}가지 값이 있어요." if len(counts) > 6 else "",
    }  # fmt: skip


def decide_scene(items: list[dict[str, str]]) -> Scene:
    """애매한 것을 스스로 정했다."""
    n = len(items)
    return make_scene("decide", TARGET, f"애매한 것 {n}가지는 제가 먼저 정했어요.",
                 "근거도 함께 적어 둘게요. 다르면 끝난 뒤에 바꾸실 수 있어요.", "애매한 것을 정하는 중", "decisions",
                 {"items": items[:20], "more": max(0, n - 20)})  # fmt: skip


def verdict_scene(report: dict[str, Any]) -> Scene:
    """마지막 판정."""
    d, agent = report["description"], report.get("agent") or {}
    stopped = d["ready"] == "ask" and (agent.get("cut") or agent.get("status") in ("offline", "failed"))
    title = {
        "ready": "진단이 끝났어요. 바로 분석할 수 있는 자료예요!",
        "fixable": "진단이 끝났어요. 조금 고치면 분석할 수 있는 자료예요!",
        "ask": "거의 다 봤어요. 몇 가지만 확인해 주세요.",
        "known": "자료 파악은 끝났어요. 다만 지금 기능으로는 예측할 수 없는 자료예요.",
        "unfit": "아쉽지만 이 자료로는 분석할 수 없어요.",
    }[d["ready"]]
    label, watch = d["ready_label"], d["watch"]
    if watch and d["ready"] in ("ready", "fixable"):
        how = "분석할 수 있지만" if d["ready"] == "ready" else "조금 고치면 분석할 수 있지만"
        title = f"진단이 끝났어요. {how} 주의할 점이 있어요."
        label = "주의하며 분석할 수 있음" if d["ready"] == "ready" else label
    if stopped:
        title, label = "AI 가 살펴보지 못해서 진단을 마치지 못했어요.", "진단을 마치지 못함"
    reasons = [str(x) for x in report["verdict"]["reasons"]]
    note = (
        reasons[0]
        if d["ready"] in ("ask", "known", "unfit") and reasons
        else "살펴본 내용은 모두 다음 단계로 넘길게요."
    )
    return make_scene(
        "verdict", VERDICT, title, note, "판정하는 중", "verdict",
        {"ready": d["ready"], "label": label, "reasons": reasons[:6], "fix": d["fix"][:6], "watch": watch[:4],
         "explore": d["explore"][:6], "what": d["what"], "row": d["row"], "rows": d["rows"], "cols": d["cols"],
         "target": d["target"], "counts": d["counts"], "facts": d["facts"][:4]},
    )  # fmt: skip


def make_histogram(s: pd.Series, low: float | None = None, high: float | None = None) -> dict[str, Any]:
    """값이 퍼진 모양. 값의 절반 넘게 low·high 밖에 있는 칸은 강조한다."""
    values = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"counts": [], "hot": [], "ends": []}
    span = float(values.max()) - float(values.min())
    if not np.isfinite(span) or span == 0:
        return {
            "counts": [int(len(values))],
            "hot": [],
            "ends": [_format_number(values.min()), _format_number(values.max())],
        }
    counts, edges = np.histogram(values, bins=BINS)
    far = np.zeros(len(values), dtype=bool)
    if low is not None and high is not None:
        far = (values < low) | (values > high)
    outside = np.histogram(values[far], bins=edges)[0]
    hot = [i for i in range(BINS) if outside[i] * 2 > counts[i]]
    return {
        "counts": [int(n) for n in counts],
        "hot": hot,
        "edges": [_format_number(e) for e in edges],
        "ends": [_format_number(edges[0]), _format_number(edges[BINS // 2]), _format_number(edges[-1])],
    }


# ---------------------------------------------------------------------------
def _add_meaning_to_value(value: str, codes: dict[str, str]) -> str:
    """값에 뜻을 붙인다. 빈칸이 섞인 열은 1 이 1.0 으로 읽힌다."""
    meaning = codes.get(value) or codes.get(value.removesuffix(".0"))
    return f"{value} ({meaning})" if meaning else value


def _make_tile(value: str, label: str) -> dict[str, str]:
    return {"value": value, "label": label}


def _make_bar(name: str, share: float, text: str, hot: bool) -> dict[str, Any]:
    return {"name": str(name)[:60], "share": round(float(share), 4), "text": text, "hot": hot}


def _is_different_by_row(s: pd.Series) -> bool:
    """줄마다 다른 글자인지. 이름·전화·메모처럼 한 사람을 가리킬 수 있는데, 열 이름만으로는 알 수 없는 것이 있다."""
    if is_number(s) or is_date(s) or pd.api.types.is_bool_dtype(s.dtype):
        return False
    some = s.dropna().head(2000)
    words = some.astype(str)
    if words.str.match(_DATE).mean() > 0.8:  # 파일을 막 열었을 때는 날짜도 아직 글자다
        return False
    return len(words) >= 20 and words.nunique() > len(words) / 2


def _show_cell(masker: Masker, column: str, value: Any, hide: bool) -> str | None:
    if value is None or value is pd.NaT or (isinstance(value, float) and np.isnan(value)) or value is pd.NA:
        return None
    return HIDDEN if hide or masker.hides(column) else _show_masked(masker, column, value)


def _show_masked(masker: Masker, column: str, value: Any) -> str:
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    value = value.item() if hasattr(value, "item") else value
    if isinstance(value, float):
        return f"{value:.10g}"  # 표에 적힌 그대로
    return str(masker.value(column, value, limit=24))


def _format_number(value: float) -> str:
    value = float(value)
    return f"{value:,.0f}" if abs(value) >= 1000 or value == int(value) else f"{value:.4g}"


def _format_percent(share: float) -> str:
    return "0.1% 미만" if share < 0.001 else f"{share:.1%}" if share < 0.1 else f"{share:.0%}"


def _say_share_in_words(share: float) -> str:
    """비율을 눈에 그려지게."""
    if share >= 0.95:
        return "거의 모든 칸이"
    if share >= 0.1:
        return f"10칸 중 {round(share * 10)}칸쯤이"
    return f"100칸 중 {round(share * 100)}칸쯤이" if share >= 0.01 else "아주 조금만"


def _describe_copies(copies: int) -> str:
    return f"똑같은 줄이 {copies:,}개 있어요." if copies else "똑같은 줄도 없어요."


def _format_file_size(size: int) -> str:
    return f"{size / 1_048_576:,.1f}MB" if size >= 1_048_576 else f"{max(1, round(size / 1024)):,}KB"


def _has_batchim(text: str) -> bool:
    last = text.rstrip()[-1:] or "가"
    return "가" <= last <= "힣" and (ord(last) - ord("가")) % 28 > 0
