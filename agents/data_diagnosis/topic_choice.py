"""분석의 주제 — 1단계를 마친 AI 가 셋을 권하고, 사람이 고르거나 직접 적는다.

고른 주제는 모든 단계가 따르는 주제이자 보고서의 제목이다. 그래서 AI 가 대신 확정하지 않는다.
권하는 주제마다 어느 열을 맞히는지 정해 두고, 그 열로 정말 분석할 수 있는지 계산으로 확인한 것만 보인다.
"""

from __future__ import annotations

import re
from typing import Any

from ada.security.pii_masking import Masker, mask_text
from agents.data_diagnosis.investigation_prompt import describe_table, outcome_options, short_list
from agents.data_diagnosis.own_decisions import JUDGE_RULES, AskModel
from agents.data_diagnosis.read_once import with_table
from pipelines.tabular_ml.diagnosis.column_names import plain_meaning
from tools.person_notes import PersonNotes, clean_note

HOW_MANY = 3
MAX_TITLE = 40  # 보고서 표지의 제목 칸에 들어가는 글자 수

Topic = dict[str, Any]  # {"title", "target", "why", "by": ai | person | computed}

SUGGEST_TASK = """[할 일] 이 자료로 할 분석의 주제를 세 가지 권합니다.
사람이 하나를 골라 보고서의 제목으로 씁니다.
- 열 하나(target)를 나머지 열로 미리 알아내거나, 그 값이 무엇에 따라 달라지는지 밝히는 주제만 적습니다.
- 첫째는 '이미 확인을 마친 열'을 맞히는 주제입니다. 사람이 적은 '알고 싶은 것'이 있으면 그 말에 가깝게 적습니다.
- 세 주제는 서로 다른 물음이어야 합니다. 말만 바꾼 것은 안 됩니다.
- title: 처음 보는 사람도 아는 우리말 제목(10~30자). 열 이름 대신 뜻을 쓰고, 자료에 없는 것을 약속하지 않습니다.
- why: 왜 권하는지 한 문장(짧게).
답: {"topics": [{"title": "…", "target": "열 이름", "why": "…"}, {…}, {…}]}"""
READ_TASK = """[할 일] 사람이 분석 주제를 직접 적었습니다.
이 주제를 다루려면 어느 열을 맞히거나 설명해야 하는지 고릅니다.
- 지금 정해 둔 열로 다룰 수 있으면 그 열을 그대로 고릅니다.
- 그 결과를 적은 열이 자료에 없거나, 열 하나를 맞히는 일로 다룰 수 없으면 target 을 null 로 둡니다.
답: {"why": "그렇게 본 이유 한 문장", "target": "열 이름 또는 null"}"""


async def suggest_topics(
    ask: AskModel,
    report: dict[str, Any],
    masker: Masker,
    notes: PersonNotes,
    *,
    fixed: bool,
) -> list[Topic]:
    """권하는 주제 셋. AI 가 모자라게 주거나 연결되지 않으면 계산으로 채운다.

    여기서는 값이 모자라지 않은 열(``target_options``)인지만 본다. 끝까지 보는 판정은 무거워서, 고른 주제에만 한다.
    fixed: 맞힐 열을 사람이 정했다 — 다른 열은 권하지 않는다.
    """
    now = report["plan"]["target"]
    options = [now] if fixed else [now, *(c for c in outcome_options(report, notes.text) if c != now)]
    text = with_table(
        describe_table(report, masker, notes.text),
        f"{SUGGEST_TASK}\n\n이미 확인을 마친 열: '{now}'\ntarget 으로 쓸 수 있는 열: {short_list(options, report)}",
    )
    try:
        said = (await ask(JUDGE_RULES, text, 600)).get("topics")
    except Exception:  # noqa: BLE001 — 주제는 사람이 직접 적을 수도 있다. 계산으로 채운 것을 보인다
        said = None
    out: list[Topic] = []
    for t in said if isinstance(said, list) else []:
        title = clean_title(t.get("title")) if isinstance(t, dict) else ""
        target = t.get("target") if isinstance(t, dict) else None
        if len(re.sub(r"\W|_", "", title)) < 4 or target not in options or _same(title, out):
            continue
        out.append({"title": title, "target": target, "why": mask_text(str(t.get("why") or ""))[:160], "by": "ai"})
        if len(out) == HOW_MANY:
            break
    # 맞힐 값으로 정한 열의 주제가 맨 앞이다 — 애써 정한 열이 주제를 고르는 사이에 바뀌지 않게 한다
    out.sort(key=lambda t: t["target"] != now)
    if out and out[0]["target"] != now:
        out = [plain_topics(report)[0], *out][:HOW_MANY]
    return fill_topics(out, report)


def fill_topics(topics: list[Topic], report: dict[str, Any]) -> list[Topic]:
    """모자라는 자리를 계산으로 만든 주제로 채운다."""
    out = list(topics)
    for t in plain_topics(report):
        if len(out) >= HOW_MANY:
            break
        if not _same(t["title"], out):
            out.append(t)
    return out[:HOW_MANY]


def plain_topics(report: dict[str, Any]) -> list[Topic]:
    """지금 정한 열로 늘 할 수 있는 주제."""
    target = report["plan"]["target"]
    known = ((report.get("understood") or {}).get("columns") or {}).get(target) or {}
    sure = known.get("meaning") if known.get("state") == "sure" else ""  # 짐작한 뜻은 제목에 쓰지 않고 열 이름으로
    said = (report["plan"].get("meanings") or {}).get(target) or sure or ""
    name = plain_meaning(said)[:22].rstrip() or target[:22]
    chose = "사람이 고른" if (report.get("answers") or {}).get("target") == target else "AI 가 고른(사람 확인 전)"
    return [
        {"title": clean_title(title), "target": target, "why": why, "by": "computed"}
        for title, why in (
            (f"{name} 미리 알아내기", f"1단계에서 {chose} 맞힐 값(타겟)입니다."),
            (f"{name}에 영향을 주는 요인 찾기", "어떤 열이 이 값과 관계가 깊은지 밝힙니다."),
            (f"{name}에 따라 달라지는 특징 비교", "값이 다른 대상끼리 무엇이 다른지 견줍니다."),
        )
    ]


async def read_topic(
    ask: AskModel, report: dict[str, Any], masker: Masker, notes: PersonNotes, title: str
) -> dict[str, Any]:
    """직접 적은 주제가 어느 열을 맞히는 일인지. {"target": 열 또는 None, "why"}. 연결이 끊기면 오류를 올린다.

    target 이 None 이면 다룰 수 없거나 무엇을 맞힐지 모르는 주제다 — 부른 쪽이 까닭(why)을 보이고 다시 묻는다.
    """
    now = report["plan"]["target"]
    options = [now, *(c for c in report["target_options"] if c != now)]
    text = with_table(
        describe_table(report, masker, notes.text),
        f"{READ_TASK}\n\n사람이 적은 주제: {title}\n"
        f"지금 정해 둔 열: '{now}'\ntarget 으로 쓸 수 있는 열: {short_list(options, report)}",
    )
    answer = await ask(JUDGE_RULES, text, 300)
    target = answer.get("target") if answer.get("target") in options else None
    why = mask_text(str(answer.get("why") or ""))[:200]
    named = named_columns(title, options)
    # 주제가 열 하나를 이름으로 적었는데 AI 는 다른 열로 읽었다. 적힌 열이 맞힐 값인지(prate 값 알아내기),
    # 조건인지(age별 이탈 예측) 코드로는 가릴 수 없다 — 혼자 정하지 않고 두 열을 보기로 내어 사람이 고른다.
    # 글을 다시 적게 하면 같은 글이 다시 와서 끝나지 않는다
    if len(named) == 1 and target is not None and target != named[0]:
        return {"target": None, "choices": [named[0], target],
                "why": f"주제에 적힌 ‘{named[0]}’ 과(와) AI 가 읽은 ‘{target}’ 가운데 무엇을 맞힐지 정하지 못했어요. "
                "AI 추천 맨 앞 두 주제 가운데 맞힐 값이 맞는 쪽을 골라 주세요."}  # fmt: skip
    return {"target": target, "why": why}


def choice_topics(title: str, choices: list[str], offered: list[Topic]) -> list[Topic]:
    """같은 제목을 두 열 가운데 무엇을 맞히는 일로 볼지 고르는 보기. 나머지 자리는 권한 주제로 채운다."""
    mine = [{"title": title, "target": c, "why": f"적어 주신 주제를 ‘{c}’ 을(를) 맞히는 일로 봅니다.", "by": "person"}
            for c in choices]  # fmt: skip
    return [*mine, *(t for t in offered if t["target"] not in choices)][: max(HOW_MANY, len(mine))]


def columns_to_choose(title: str, report: dict[str, Any]) -> list[str]:
    """AI 가 주제를 읽지 못했을 때 사람이 고를 열 넷까지.

    주제에 적힌 열, 뜻이나 이름이 주제의 말과 겹치는 열(많이 겹치는 순서), 지금 정한 열, 결과로 보이는 열 순서다.
    """
    now, options = report["plan"]["target"], report["target_options"]
    known = (report.get("understood") or {}).get("columns") or {}
    loose = title.replace("_", " ").lower()
    named = [
        *named_columns(title, options),
        *(c for c in options if len(c) > 3 and c.replace("_", " ").lower() in loose),
    ]
    asked = _pairs(_ASKING.sub(" ", title))
    alike = {c: len(asked & _pairs(f"{c} {(known.get(c) or {}).get('meaning') or ''}")) for c in options}
    near = sorted((c for c in options if alike[c]), key=lambda c: -alike[c])
    first = list(dict.fromkeys([*named, *near]))
    first = first if now in first[:4] else first[:3]
    return list(dict.fromkeys([*first, now, *outcome_options(report, "")]))[:4]


_ASKING = re.compile(
    r"미리|알아\s?내기|알아\s?보기|알기|예측(?:하기)?|맞히기|찾기|분석(?:하기)?|값[을를]?|영향|요인|비교"
)


def _pairs(text: str) -> set[str]:
    """글을 견줄 조각 — 한글은 두 글자씩, 영어는 낱말."""
    hangul = {w[i : i + 2] for w in re.findall(r"[가-힣]{2,}", text) for i in range(len(w) - 1)}
    return hangul | {w for w in re.findall(r"[a-z]{3,}", text.lower())}


_PARTICLE = (
    r"(?:(?:을|를|이|가|은|는|의|로|으로|에|와|과|도|만)(?![가-힣])|값)"  # 토씨 뒤에 낱말이 이어지면 토씨가 아니다
)


def named_columns(title: str, options: list[str]) -> list[str]:
    """주제 글이 그대로 적은 열 이름. 다른 낱말의 일부(rate 안의 prate, 매출액 안의 매출)는 세지 않는다.

    영어 이름 뒤에 바로 붙은 한글은 토씨로 보고(prate를), 한글 이름 뒤에는 토씨만 붙을 수 있다(매출을).
    """
    text, found = title.lower(), []
    for c in dict.fromkeys(options):
        name = str(c).strip().lower()
        if len(name) < 2:
            continue
        after = rf"(?:{_PARTICLE}|(?![가-힣]))" if re.search(r"[가-힣]$", name) else ""
        if re.search(rf"(?<![0-9a-z_가-힣]){re.escape(name)}{after}(?![0-9a-z_])", text):
            found.append(c)
    return found


def picked_topic(choice: Any, previous: dict[str, Any]) -> Topic | None:
    """화면에서 고른 주제. 권한 주제는 번호만 받고 내용은 저장해 둔 것을 쓴다.

    target 이 None 이면 어느 열을 맞히는 일인지 아직 모른다. keep: 다루기 어렵다고 해도 이 제목으로 진행한다.
    """
    said = choice.get("topic") if isinstance(choice, dict) else None
    if not isinstance(said, dict):
        return None
    offered, at = previous.get("topics") or [], said.get("pick")
    ok = said.get("domain_ok") if isinstance(said.get("domain_ok"), str) else ""  # '분야가 맞아요'를 누른 분야 글
    if isinstance(at, int) and not isinstance(at, bool) and 1 <= at <= len(offered):
        return {**offered[at - 1], **({"domain_ok": ok} if ok else {})}
    title = clean_title(said.get("text"))
    if not title:
        return None
    topic: Topic = {"title": title, "target": None, "why": "", "by": "person", "keep": said.get("keep") is True}
    return {**topic, **({"domain_ok": ok} if ok else {})}


def clean_title(text: Any) -> str:
    """제목으로 쓸 한 줄. 뒤 단계가 덧붙이는 '(분석 방향: …)' 꼴과 헷갈리지 않게 쌍점 앞말을 뗀다."""
    line = re.sub(r"^(?:분석\s*)?(?:주제|제목|방향)\s*:\s*", "", clean_note(text)).strip(" .\"'")
    if not re.search(r"[^\W_]", line):  # 기호뿐이면 제목이 아니다
        return ""
    return line if len(line) <= MAX_TITLE else line[:MAX_TITLE].rsplit(" ", 1)[0].rstrip()


def _same(title: str, others: list[Topic]) -> bool:
    plain = re.sub(r"\W+", "", title)
    return any(re.sub(r"\W+", "", t["title"]) == plain for t in others)
