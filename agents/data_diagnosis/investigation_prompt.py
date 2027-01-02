"""조사할 때 AI 에게 주는 글 — 목표, 마지막에 낼 답의 모양, 기본 검진 요약."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ada.security.pii_masking import Masker
from agents.data_diagnosis.saved_diagnosis import answer_label
from pipelines.tabular_ml.diagnosis.basic_facts import write_fact_lines
from pipelines.tabular_ml.diagnosis.column_names import find_places, get_family_name, group_alike

GOAL = """처음 보는 표를 진단해, 머신러닝으로 분석해도 되는 자료인지 판단할 근거를 모읍니다.
무슨 자료이고 열마다 무슨 뜻인지는 이미 파악해 두었습니다.
1) 무엇을 예측하는 것이 자연스러운지 정하고 check_target 으로 확인합니다.
2) 예측하는 시점에는 알 수 없는 열(결과가 나온 뒤에 적히는 값)을 빠짐없이 찾습니다. 점수가 낮아도 열의 뜻을 보고
   의심합니다. 예측할 값이 정해지는 바로 그 일이 끝나야 알 수 있는 걸린 시간·처리 건수·정산 금액도 여기에 듭니다.
   그보다 앞서 끝난 일의 길이·횟수와 그때까지 쌓인 기록(여태 이용한 기간·횟수·금액)은 이미 적혀 있으므로
   넣지 않습니다.
   찾으면 note_doubt(doubt="late") 로 남기고 마지막 답의 late_columns 에도 적습니다.
3) 열 하나를 맞히는 분석으로 풀 수 있는지 봅니다. 맞힐 값이 없거나 추천·생존·글 분석이 맞는 자료면
   analysis 에 적고 target 은 null 로 둡니다.
4) 자동 검진이 놓친 문제(뜻이 이상한 값, 섞인 단위, 이름과 내용이 다른 열, 숨은 반복)를 찾습니다.
   몇몇 값만 이상하면 note_doubt(doubt="wrong", values=[그 값]) 로 남겨 열을 살립니다.
계산으로 알 수 없고 결과를 바꾸는 것만 note_doubt 로 남깁니다. 어떻게 할지는 조사가 끝난 뒤에 한꺼번에 정합니다.
조심할 점은 add_caution 으로 남깁니다.
자동 검진과 예측 대상 점검에서 이미 계산한 것은 다시 계산하지 않고, 뜻으로 보아 의심스러운 것만 확인합니다.
대개 두세 차례면 충분합니다.
파악해 둔 열의 뜻이 실제 값과 어긋나면 마지막 답의 fixed_meanings 에 고쳐 적습니다."""

SHOWN = 80  # 표 설명에 한 줄씩 적는 열의 수. 넘으면 이름이 번호만 다른 열을 한 줄로 모은다
LISTED = 40  # 이보다 많은 열 이름은 모아서 적는다
MAX_RANGES = 30  # 있을 수 있는 값의 범위를 답하게 할 열의 수
ENGLISH_NAMES = """표의 열 이름을 머신러닝 도구가 읽기 쉬운 짧은 영어 이름으로 옮깁니다.
- 열 이름과 그 뜻을 보고, 뜻이 드러나는 영어 낱말 1~4개를 밑줄로 이어 씁니다(영어 소문자·숫자·밑줄만).
- 단위가 이름에 있으면 살립니다. 예: 낙찰가_만원 → bid_price_10k_won, 외래환자수 → outpatient_count
- 뜻을 모르면 소리 나는 대로 로마자로 씁니다. 지어내지 않습니다.
- JSON 객체 하나로만 답합니다. 열쇠는 열의 번호, 값은 영어 이름. 예: {"1": "outpatient_count", "2": "…"}"""


RANGE_RULES = """열의 뜻을 보고, 그 값이 현실에서 벗어날 수 없는 최솟값과 최댓값을 답합니다.
- 자료를 짐작하지 말고 물리·제도·상식의 한계로 정합니다. 예: 하루의 시간은 0~24, 비율(%)은 0~100, 사람의 나이는 0~120.
- 드물어도 있을 수 있는 값은 범위 안에 넣습니다. 한계가 없거나 확실하지 않으면 null.
- 살아 있는 사람의 혈압처럼 0 일 수 없는 값은 최솟값을 0 보다 크게 적습니다.
JSON 하나로만 답합니다: {"열 이름": [최솟값, 최댓값], ...}"""

FINISH = {
    "analysis": "predict(열 하나 맞히기) | cluster(묶기) | anomaly(정답 없이 이상 찾기) | recommend(추천) "
    "| survival(생존 분석) | causal(인과 분석) | text(글의 뜻)",
    "target": "예측할 열 이름. 정할 수 없으면 null",
    "target_reason": "그 열을 고른 근거 한 문장",
    "late_columns": [
        {"column": "결과가 나온 뒤에 적히는 열 이름", "why": "그렇게 본 이유. 그런 열이 없으면 빈 목록 []"}
    ],
    "fixed_about": {
        "what": "조사해 보니 파악해 둔 '무슨 자료'가 틀렸을 때만 고친 것",
        "row": "한 줄이 가리키는 것. 맞으면 {}",
    },
    "fixed_meanings": {"열 이름": "값을 보니 파악해 둔 뜻이 틀렸을 때만 고친 뜻(짧게). 없으면 {}"},
    "past_cases": ["참고한 과거 사례 번호"],
}


def wide_columns(report: dict[str, Any]) -> list[str]:
    """0 이 섞였거나 한쪽 끝이 유난히 먼 숫자 열 — 있을 수 없는 값이 숨어 있다면 이 가운데 있다."""
    asked = {q["id"] for q in report["questions"]}
    far: dict[str, float] = {}
    for c in report["columns"]:
        name, s = c["name"], c.get("stats")
        known = any(i == f"scale:{name}" or i.startswith(f"code:{name}=") for i in asked)
        if not s or c["role"] != "input" or c.get("pii") or c["n_unique"] < 8 or known:
            continue
        width = max(s["q3"] - s["q1"], 1e-12)
        ends = max(s["max"] - s["q3"], s["q1"] - s["min"]) / width
        if ends >= 1.5 or s["min"] <= 0:
            far[name] = ends + (10 if s["min"] <= 0 < s["q1"] else 0)
    return sorted(far, key=lambda c: -far[c])[:MAX_RANGES]


def write_range_question(report: dict[str, Any], guesses: dict[str, str], only: Sequence[str] | None = None) -> str:
    """열의 뜻과 보통 값만 적은 글. 없으면 빈 글.

    자료의 가장 작은 값과 큰 값을 보이면 그대로 베껴 답하므로, 조사와 따로 묻고 그 값들을 감춘다.
    only: 이 열만 묻는다(사람이 뜻을 고쳐 준 열).
    """
    meanings = {**guesses, **(report["plan"].get("meanings") or {})}
    stats = {c["name"]: c.get("stats") for c in report["columns"]}
    return "\n".join(
        f"- {c}: {meanings.get(c) or '이름으로 짐작'} (보통 값 {stats[c]['median']:.3g})"
        for c in wide_columns(report)
        if only is None or c in only
    )


def describe_table(report: dict[str, Any], masker: Masker, asked: str) -> str:
    """무슨 표인지 — 목적, 크기, 열마다 종류와 값의 범위. 개인정보 값은 들어가지 않는다.

    앞부분이 같으면 모델이 읽어 둔 것을 다시 쓰므로, 진단하는 동안 바뀌는 것은 뒤에 적는다.
    """
    understood = report.get("understood") or {}
    known, about = understood.get("columns") or {}, understood.get("about") or {}
    lines, meanings = [], []  # 뜻은 나중에 알게 되므로 따로 적는다 — 이미 읽은 열 목록을 다시 읽지 않는다
    facts = {c["name"]: c for c in report["columns"]}
    items = [[c] for c in facts] if len(facts) <= SHOWN else group_alike(list(facts), facts)
    for item in items[:SHOWN]:
        c = facts[item[0]]
        bits = [c["kind"], c["role"], f"종류 {c['n_unique']}", f"빈 값 {c['missing']:.0%}"]
        if c.get("pii"):
            bits.append(f"개인정보({c['pii']})")
        ends = [facts[m]["stats"] for m in item if facts[m].get("stats")]
        if ends:
            bits.append(f"{min(x['min'] for x in ends):g}~{max(x['max'] for x in ends):g}")
        elif c.get("top"):
            bits.append("예: " + ", ".join(str(masker.value(c["name"], v, limit=20)) for v, _ in c["top"][:4]))
        lines.append(f"- {c['name'] if len(item) == 1 else get_family_name(item)}: {' | '.join(bits)}")
        told, k = (report["plan"].get("meanings") or {}).get(c["name"]), known.get(c["name"]) or {}
        if told or k.get("meaning"):
            together = k.get("together")  # 여럿을 한 번에 '맞다'고 한 뜻은 틀린 것이 섞이기 쉽다
            how = "짐작" if together else "사람이 알려 줌" if told else "" if k["state"] == "sure" else "짐작"
            meanings.append(f"- {c['name']} = {told or k['meaning']}{f' ({how})' if how else ''}")
    if len(items) > SHOWN:
        lines.append(f"- … 외 {sum(map(len, items[SHOWN:]))}개 열")
    table = report["table"]
    what = [f"무슨 자료: {about['what']}. 한 행의 뜻: {about.get('row') or '모름'}"] if about.get("what") else []
    return "\n".join(
        [
            f"크기: {table['rows']:,}행 x {table['cols']}열",
            "열:",
            *lines,
            f"사람이 알려 준 것: {asked[:1000] or '없음'}",
            *what,
            *(["열의 뜻:", *meanings] if meanings else []),
        ]
    )


def list_outcome_options(report: dict[str, Any], asked: str) -> list[str]:
    """AI 가 고를 수 있는 예측할 열. 좌표는 뺀다 — 사람은 ``target_options`` 에서 무엇이든 고를 수 있다.

    asked: 사람이 적어 준 글. 좌표를 맞히고 싶다는 말일 수 있으므로, 글이 있으면 빼지 않는다.
    """
    if asked:
        return report["target_options"]
    places = find_places(c["name"] for c in report["columns"])
    return [c for c in report["target_options"] if c not in places] or report["target_options"]


def write_column_list(names: list[str], report: dict[str, Any]) -> str:
    """열 이름 목록. 많으면 이름이 번호만 다른 열을 모아 적어, 어느 열도 빠지지 않게 한다."""
    if len(names) <= LISTED:
        return str(names)
    return ", ".join(get_family_name(item) for item in group_alike(names, {c["name"]: c for c in report["columns"]}))


def describe_calculated_facts(report: dict[str, Any]) -> str:
    """계산으로 알아낸 기본 사실 — 무슨 자료이고 무엇을 맞힐지 정할 때 함께 본다."""
    lines = write_fact_lines(report.get("facts") or {})
    return "\n".join(["", "[계산으로 알아낸 것]", *(f"- {x}" for x in lines)]) if lines else ""


def write_briefing(report: dict[str, Any], asked: str = "") -> str:
    """조사를 시작할 때 주는 글 — 기본 검진에서 찾은 것. 표 설명은 앞에 따로 준다."""
    scores = (report["target"] or {}).get("scores") or {}
    blanks = (report["target"] or {}).get("blank_scores") or {}
    settled = [f"{q['title']} → {answer_label(q, q['answer'])}" for q in report["questions"] if q["answer"] is not None]
    return "\n".join(
        [
            "자동 검진에서 찾은 것:",
            *(f"- [{f['level']}] {f['text']}" for f in report["findings"] if f["code"] not in ("label_variants",)),
            "이미 정한 것: " + (" / ".join(settled[:20]) or "없음"),
            *(f"- {x}" for x in write_fact_lines(report.get("facts") or {})),
            f"예측할 값으로 쓸 수 있는 열: {write_column_list(list_outcome_options(report, asked), report)}",
            f"이름으로 짐작한 예측 대상: {(report['target'] or {}).get('name') or '정하지 못함'}",
            f"그 대상을 혼자서 맞히는 정도(0~1): {dict(list(scores.items())[:8]) or '아직 계산하지 않음'}",
            *([f"적혀 있는지 비어 있는지만 봐도 맞히는 정도(0~1): {dict(list(blanks.items())[:8])}"] if blanks else []),
        ]
    )
