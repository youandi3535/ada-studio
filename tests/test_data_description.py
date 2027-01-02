"""자료 설명서 — 모든 열이 들어 있고, 사람의 말이 앞서고, 숫자는 계산과 같은지."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ada.security.pii_masking import Masker, find_pii_columns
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
