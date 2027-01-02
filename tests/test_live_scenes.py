"""진단 화면의 장면과 자료 설명서 — 숫자는 계산과 같고, 개인정보는 나가지 않고, 어떤 표에서도 깨지지 않는지."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ada.security.pii_masking import Masker, find_pii_columns
from agents.data_diagnosis.live_scenes import (
    RAIL,
    column_chart,
    look_scene,
    make_histogram,
    meaning_scene,
    missing_scene,
    odd_scene,
    open_scene,
    replace_internal_words,
    size_scene,
    target_scene,
    verdict_scene,
)
from agents.data_diagnosis.progress_display import LiveScreen
from pipelines.tabular_ml.diagnosis.data_description import build_stage_record, describe_data, list_far_values
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table


def _people(n=400):
    rng = np.random.default_rng(0)
    fare = rng.normal(30, 5, n).round(1)
    fare[:6] = [500, 510, 520, 530, 540, 550]
    return pd.DataFrame(
        {
            "name": [f"김{'가나다라마바사'[i % 7]}{'수호민지'[i % 4]}" for i in range(n)],
            "age": np.where(np.arange(n) % 5 == 0, np.nan, rng.integers(1, 80, n)),
            "fare": fare,
            "cabin": np.where(np.arange(n) % 10 < 9, None, "B5"),
            "survived": rng.integers(0, 2, n),
        }
    )


def _scenes(df, info=None, target=None):
    info = info or {}
    pii = find_pii_columns(df)
    report = diagnose_table(df, info, pii=pii, target=target)
    masker = Masker(pii)
    names = [c["name"] for c in report["columns"]]
    known = {
        "about": {"what": "승객 명단", "row": "승객"},
        "columns": {
            c: {"meaning": "뜻", "unit": "", "state": "guess", "codes": {}, "basis": "guess", "why": ""} for c in names
        },
    }
    report["understood"] = known
    report["description"] = describe_data(report, list_far_values(df, report, masker))
    out = [
        open_scene(df, info, masker), size_scene(df, report, info), missing_scene(report),
        odd_scene(df, report, masker),
        meaning_scene(report, known, finished=True), target_scene(df, report, {"meaning": "뜻"}, "근거"),
        look_scene(1, "생각", names[:2], df, masker, "열 살펴보기"), verdict_scene(report),
    ]  # fmt: skip
    return {s["id"]: s for s in out if s}, report


def test_scenes_say_what_the_numbers_say():
    df = _people()
    scenes, report = _scenes(df, {"bytes": 2_500_000}, target="survived")
    assert scenes["size"]["title"] == "400줄, 5칸짜리 표네요."
    assert [t["value"] for t in scenes["size"]["data"]["tiles"]] == ["400", "5", "2.4MB"]
    missing = scenes["missing"]
    assert missing["title"] == "빈칸은 ‘cabin’ 열에 제일 많네요." and "10칸 중 9칸" in missing["note"]
    assert [(b["name"], b["hot"]) for b in missing["data"]["bars"]] == [("cabin", True), ("age", False)]
    assert missing["data"]["bars"][1]["text"] == "80개 (20%)"
    odd = scenes["odd"]
    assert "‘fare’ 열에 제일 많네요. 6개" in odd["title"] and "훨씬 큰 값" in odd["note"]
    assert sum(odd["data"]["counts"]) == 400
    assert sum(odd["data"]["counts"][i] for i in odd["data"]["hot"]) == 6
    split = scenes["target"]["data"]["split"]
    assert sum(s["count"] for s in split) == 400 and abs(sum(s["share"] for s in split) - 1) < 1e-9
    assert scenes["verdict"]["data"]["ready"] == {"hold": "ask", "caution": "fixable"}[report["verdict"]["level"]]
    assert report["description"]["fix"][0] == "빈칸이 있는 열: cabin, age"  # cabin 은 적혀 있는지가 단서다


def test_classes_are_shown_with_their_meaning():
    df = _people().assign(survived=[1.0, 0.0, None, 0.0] * 100)
    report = diagnose_table(df, {}, target="survived")
    known = {"meaning": "살아남았는지", "codes": {"1": "생존", "0": "사망"}}
    data = target_scene(df, report, known, "")["data"]
    assert {s["label"].split(" ")[-1] for s in data["split"]} == {"(생존)", "(사망)"}
    assert all("(" not in s["label"] for s in target_scene(df, report, {}, "")["data"]["split"])


def test_screen_files_match_the_scenes():
    """화면 쪽 단계 이름이 장면의 번호와 어긋나면 진행 칸이 틀리게 켜진다."""
    folder = Path(__file__).resolve().parents[1] / "frontend"
    script = (folder / "live_diagnosis.js").read_text(encoding="utf-8")
    assert "const RAIL=[" + ",".join(f"'{x}'" for x in RAIL) + "]" in script
    page = (folder / "app.py").read_text(encoding="utf-8")
    assert "/*__LIVE_DIAGNOSIS_CSS__*/" in page and "/*__LIVE_DIAGNOSIS_JS__*/" in page


def test_personal_values_stay_out_of_every_scene():
    df = _people().assign(phone=[f"010-1234-{i:04d}" for i in range(400)])
    scenes, report = _scenes(df, target="survived")
    sent = json.dumps([list(scenes.values()), report["description"]], ensure_ascii=False)
    assert not any(n in sent for n in df["name"].unique()) and "010-1234" not in sent
    assert "●●●●" in json.dumps(scenes["open"], ensure_ascii=False)
    assert next(t for t in scenes["odd"]["data"]["tiles"] if t["label"] == "개인정보 열")["value"] == "2"
    assert "개인정보라" in scenes["look-1"]["data"]["heading"] or "counts" in scenes["look-1"]["data"]


def test_any_kind_of_table_can_be_drawn():
    n = 200
    letters = pd.DataFrame({"색": ["빨강", "파랑"] * 100, "모양": ["원", "네모", "세모", "별"] * 50})
    dates = pd.DataFrame({"날": pd.date_range("2024-01-01", periods=n), "값": np.arange(n) * 1.5, "끝": [np.inf] * n})
    same = pd.DataFrame({"a": [1.0] * n, "b": np.arange(n) % 2, "빈": [None] * n})
    tiny = pd.DataFrame({"a": [1, 2], "b": ["x", None]})
    for df in (letters, dates, same, tiny, _people()):
        scenes, _ = _scenes(df)
        json.dumps(list(scenes.values()), ensure_ascii=False, allow_nan=False)
        assert all(s["title"] and s["doing"] for s in scenes.values())
    assert _scenes(letters)[0]["missing"]["title"] == "빈칸이 하나도 없어요!"
    assert "숫자를 잰 열이 없어서" in _scenes(letters)[0]["odd"]["title"]
    assert make_histogram(pd.Series([np.nan, np.inf]))["counts"] == []
    assert column_chart(pd.Series([None, None]), "빈", Masker({}))["heading"].endswith("비어 있어요.")


def test_scenes_stay_small_for_thousands_of_columns():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(150, 2000)), columns=[f"열{i}" for i in range(2000)])
    df.iloc[::7] = np.nan
    scenes, report = _scenes(df)
    sizes = {k: len(json.dumps(s, ensure_ascii=False)) for k, s in scenes.items()}
    assert max(sizes.values()) < 20_000, sizes
    assert scenes["meaning"]["data"]["more"] == 2000 - 120 and len(report["description"]["columns"]) == 2000


def test_refused_table_still_gets_scenes_and_a_reason():
    scenes, report = _scenes(_people(40))
    assert report["verdict"]["level"] == "reject" and scenes["verdict"]["data"]["ready"] == "unfit"
    assert "행이 40개뿐" in scenes["verdict"]["note"]


def test_words_never_hide_what_the_numbers_warn():
    df = _people().drop(columns="name")
    scenes, report = _scenes(df, {"header_row": None}, target="survived")
    assert "제목 줄이 없어서" in scenes["open"]["note"]
    report["findings"].append(
        {"level": "strong", "code": "few_rows", "text": "행이 적어 결과가 흔들립니다", "columns": []}
    )
    report["verdict"] = {"level": "caution", "label": "주의", "reasons": []}
    report["description"] = describe_data(report)
    made = verdict_scene(report)
    assert "주의할 점이 있어요" in made["title"] and "바로" not in made["title"]
    assert "행이 적어 결과가 흔들립니다" in made["data"]["watch"]


def test_small_numbers_are_not_rounded_away():
    n = 250_000
    df = pd.DataFrame({"a": np.arange(n) % 97 + 0.5, "lat": [37.566535, 152.75, 999.5, 1234.56] * (n // 4),
                       "y": np.arange(n) % 2})  # fmt: skip
    df.loc[:11, "a"] = np.nan
    df.loc[20:22, "a"] = np.inf
    scenes, report = _scenes(df, target="y")
    assert scenes["missing"]["title"] == "빈칸은 ‘a’ 열에 제일 많네요."
    assert scenes["missing"]["data"]["bars"][0]["text"].startswith("15개")  # 무한대도 잰 값이 아니라 빈칸으로 본다
    assert report["description"]["fix"][0] == "빈칸이 있는 열: a"
    assert [r[1] for r in scenes["open"]["data"]["rows"]] == ["37.566535", "152.75", "999.5", "1234.56"]
    assert list_far_values(df, report, Masker({})) == []


def test_text_that_differs_by_row_stays_out_even_when_the_name_tells_nothing():
    names = [f"{a}{b} {c}" for a in ("Ann", "Bob", "Cid", "Dan") for b in "abcdefghij" for c in ("Kim", "Lee", "Fox")]
    df = pd.DataFrame({"v7": names * 2, "grade": ["A", "B", "C"] * 80, "y": [0, 1] * 120})
    df["v7"] = [f"{x}{i}" for i, x in enumerate(df["v7"])]
    df["언제"] = [f"2024-{i % 12 + 1:02d}-{i % 28 + 1:02d} {i % 24:02d}:{i % 60:02d}" for i in range(240)]
    scenes, _ = _scenes(df, target="y")
    sent = json.dumps(list(scenes.values()), ensure_ascii=False)
    assert not any(x in sent for x in df["v7"]) and '"A"' in sent
    assert "2024-01-01" in sent  # 날짜는 줄마다 달라도 사람을 가리키지 않는다
    assert "줄마다 다른 글자" in scenes["open"]["data"]["foot"]


def test_lost_ai_is_not_told_as_almost_done():
    df = _people().drop(columns="name")
    report = diagnose_table(df, {})
    report.update(agent={"status": "offline"}, target=None, inputs=[])
    report["description"] = describe_data(report)
    made = verdict_scene(report)
    assert "마치지 못했어요" in made["title"] and made["data"]["label"] == "진단을 마치지 못함"
    assert {c["use"] for c in report["description"]["columns"]} == {"undecided"}


def test_every_column_is_in_the_description_and_the_persons_word_wins():
    df = _people().rename(columns={"fare": "x3"})
    report = diagnose_table(df, {}, answers={"meaning:x3": "낸 요금"}, pii=find_pii_columns(df), target="survived")
    report["understood"] = {"about": {}, "columns": {"x3": {
        "meaning": "온도", "unit": "도", "state": "guess", "codes": {}, "basis": "guess", "why": "?"}}}  # fmt: skip
    d = describe_data(report)
    columns = {c["name"]: c for c in d["columns"]}
    assert list(columns) == list(df.columns)
    assert (columns["x3"]["meaning"], columns["x3"]["state"]) == ("낸 요금", "sure")
    assert columns["age"]["state"] == "unknown" and columns["survived"]["use"] == "target"
    assert sum(d["counts"].values()) == 5
    report.update(description=d, notes={"about": "배"}, topic={"title": "생존 예측"})
    record = build_stage_record(report)
    assert record["topic"]["title"] == "생존 예측" and record["description"]["columns"] == d["columns"]
    json.dumps(record, ensure_ascii=False, default=str)


def _odd(df):
    report = diagnose_table(df, {}, target="y")
    return odd_scene(df, report, Masker({})), report, list_far_values(df, report, Masker({}))


def test_columns_that_cannot_be_measured_are_not_called_clean():
    """대부분 0 인 금액처럼 잴 자가 없는 열을 두고 '튀는 값이 없다'고 말하지 않는다."""
    rng = np.random.default_rng(1)
    y, size = rng.integers(0, 2, 600), rng.normal(50, 5, 600).round(1)
    mostly_zero = np.where(np.arange(600) % 8 == 0, np.arange(600) * 10, 0)
    only, _, _ = _odd(pd.DataFrame({"fee": mostly_zero, "y": y}))
    assert only["title"] == "튀는 값을 잴 만한 숫자 열이 없어요." and only["kind"] == "tiles"
    both, _, _ = _odd(pd.DataFrame({"fee": mostly_zero, "size": size, "y": y}))
    assert "보이지 않아요" in both["title"] and "열 1개는 대부분 같은 값이라 재지 않았어요" in both["note"]


def test_long_tail_is_not_told_as_odd_values():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 1000)
    tail = np.where(np.arange(1000) % 10 == 0, 500 + np.arange(1000), rng.normal(10, 1, 1000)).round(2)
    few = rng.normal(30, 2, 1000).round(2)
    few[:3] = 900
    alone, report, far = _odd(pd.DataFrame({"pay": tail, "y": y}))
    assert far[0]["long_tail"] and "길게 퍼져" in alone["title"] and alone["data"]["hot"]
    assert any("길게 퍼진 열" in x for x in describe_data(report, far)["explore"])
    mixed, _, _ = _odd(pd.DataFrame({"pay": tail, "few": few, "y": y}))
    assert "‘few’" in mixed["title"] and [b["name"] for b in mixed["data"]["bars"]] == ["few"]


def test_spellings_and_same_columns_are_handed_to_the_fixing_stage_with_the_numbers():
    rng = np.random.default_rng(3)
    kg = rng.normal(60, 9, 400).round(1)
    df = pd.DataFrame({"city": [["Seoul", "seoul", "Busan"][i % 3] for i in range(400)], "kg": kg, "g": kg * 1000,
                       "phone": [f"010-1234-{i:04d}" for i in range(400)], "y": rng.integers(0, 2, 400)})  # fmt: skip
    report = diagnose_table(df, {}, target="y", pii=find_pii_columns(df))
    report["understood"] = {"about": {}, "columns": {}}
    report["description"] = describe_data(report)
    fix = report["description"]["fix"]
    assert any("같은 값을 다르게 적은 열: city" in x for x in fix) and any("내용이 같은 열" in x for x in fix)
    numbers = build_stage_record(report)["statistics"]
    assert numbers["city"]["top"][0][1] >= 133 and numbers["kg"]["min"] == kg.min() and "phone" not in numbers


def test_inner_names_do_not_reach_the_screen():
    df = _people()
    said = "boat 는 결과 뒤의 값입니다. 두 열 모두를 late_columns로 분류합니다. "
    said += "leak 검증을 마칩니다. 'leak' 열은 그대로입니다."
    note = look_scene(1, said, ["age"], df, Masker({}), "살펴보기")["note"]
    assert note == "boat 는 결과 뒤의 값입니다. 두 열 모두를 결과 뒤에 적히는 열로 분류합니다."
    assert replace_internal_words(said).endswith("정답 누출 검증을 마칩니다. 'leak' 열은 그대로입니다.")


def test_what_the_person_told_is_counted_apart_from_what_the_name_told():
    df = pd.DataFrame({"a": [1, 2], "b": [1, 2], "c": [1, 2], "d": [1, 2]})
    word = {"meaning": "뜻", "unit": "", "codes": {}, "why": ""}
    known = {"a": {**word, "state": "sure", "basis": "notes"}, "b": {**word, "state": "sure", "basis": "name"},
             "c": {**word, "state": "guess", "basis": "guess"}}  # fmt: skip
    report = {"columns": [{"name": c} for c in df.columns]}
    got = meaning_scene(report, {"about": {}, "columns": known}, finished=True)
    assert "알려 주신 뜻 1개 · 이름으로 파악 1개 · 추정 1개" in got["note"]


def test_screen_replaces_scenes_and_never_stops_the_diagnosis(monkeypatch):
    import orchestrator.runner as runner

    sent = []
    monkeypatch.setattr(runner, "publish_stage_partial", lambda job, part: sent.append(json.loads(json.dumps(part))))
    monkeypatch.setattr(runner, "publish_progress", lambda *a, **k: None)
    made = {"id": "a", "doing": "", "title": "하나"}
    screen = LiveScreen("j", [{"id": "verdict", "doing": ""}, {"id": "open", "doing": ""}])
    screen.show_scene(lambda: made, 0.1)
    screen.show_scene(lambda: {**made, "title": "둘"}, 0.2)
    screen.show_scene(lambda: 1 / 0, 0.3)
    screen.show_scene(lambda: {**made, "id": "b", "data": float("nan")}, 0.3)
    screen.show_scene(lambda: None, 0.3)
    assert [s["id"] for s in screen.scenes] == ["open", "a"] and sent[-1]["diagnosis_scenes"][1]["title"] == "둘"

    screen.scenes = [{"id": "open", "at": 0}, {"id": "target", "at": 4}, {"id": "look-1", "at": 4}]
    screen.drop_target()
    screen.say_progress("알아보는 중")
    assert sent[-1] == {"diagnosis_scenes": [{"id": "open", "at": 0}], "diagnosis_doing": "알아보는 중"}

    def down(*_):
        raise ConnectionError

    monkeypatch.setattr(runner, "publish_stage_partial", down)
    screen.show_scene(lambda: {**made, "id": "c"}, 0.4)
    assert screen.has_scene("c")


def test_known_but_not_predictable_yet_is_not_called_unfit():
    _, report = _scenes(_people().drop(columns="name"), target="survived")
    report["verdict"], report["beyond"] = {"level": "hold", "label": "", "reasons": ["앞날 예측이 필요합니다"]}, True
    report["description"] = describe_data(report)
    made = verdict_scene(report)
    assert made["data"]["ready"] == "known" and made["note"] == "앞날 예측이 필요합니다"
    assert "파악은 끝났" in made["title"] and "예측할 수 없음" in made["data"]["label"]
