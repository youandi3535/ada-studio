"""tools.table_reader — 어떤 모양의 파일이든 첫 줄이 열 이름인 표로 읽는다."""

from __future__ import annotations

import io
import json
import zipfile

import pandas as pd
import pytest

from tools.table_reader import TableReadError, read_table


def _csv(rows: list[str], encoding: str = "utf-8") -> bytes:
    return "\n".join(rows).encode(encoding)


def test_plain_csv_matches_pandas(titanic_df):
    body = titanic_df.to_csv(index=False).encode()
    df, info = read_table(body, "csv")
    pd.testing.assert_frame_equal(df, pd.read_csv(io.BytesIO(body)))
    assert info["total_rows"] == []


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp949", "utf-16"])
def test_korean_encodings(encoding):
    df, _ = read_table(_csv(["지역,금액", "서울,10", "부산,20", "대구,30"], encoding), "csv")
    assert list(df.columns) == ["지역", "금액"]
    assert df["금액"].tolist() == [10, 20, 30]


@pytest.mark.parametrize("sep", [";", "\t", "|"])
def test_delimiters(sep):
    df, info = read_table(_csv([sep.join(r) for r in (["a", "b"], ["1", "x"], ["2", "y"], ["3", "z"])]), "csv")
    assert info["delimiter"] == sep
    assert df.shape == (3, 2)


def test_title_lines_totals_and_money():
    rows = ["2026년 매출 현황,,", ",,", "지점,월,매출", '가,1,"1,200"', '나,1,"3,400"', '다,1,"5,000"', '합계,,"9,600"']
    df, info = read_table(_csv(rows), "csv")
    assert list(df.columns) == ["지점", "월", "매출"]
    assert info["skipped_lines"]
    assert len(info["total_rows"]) == 1  # 자동으로 지우지 않고 표시만 한다 — 지울지는 진단이 정한다
    assert df["매출"].tolist()[:3] == [1200, 3400, 5000]


def test_hidden_missing_words_become_empty():
    df, info = read_table(_csv(["a,b", "1,x", "-,y", "N/A,z", "4,x", "5,y"]), "csv")
    assert df["a"].isna().sum() == 2
    assert info["columns"]["a"]["hidden_missing"]


def test_leading_zero_code_is_kept_as_text():
    df, _ = read_table(_csv(["code,v", "00123,1", "00456,2", "07890,3"]), "csv")
    assert df["code"].tolist() == ["00123", "00456", "07890"]


def test_zip_with_one_table():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("data.csv", "a,b\n1,2\n3,4\n")
    df, info = read_table(buf.getvalue(), "zip")
    assert df.shape == (2, 2) and info["member"] == "data.csv"


@pytest.mark.parametrize("body", [b"", b"\x00\x01\x02\x03" * 50, b"just one line of words"])
def test_not_a_table_is_refused(body):
    with pytest.raises(TableReadError):
        read_table(body, "csv")


def test_years_in_the_header_next_to_a_named_number_column():
    body = "지역,면적,2015,2020,2023\n" + "".join(f"r{i},{i * 3},{i},{i + 1},{i + 2}\n" for i in range(1, 40))
    df, info = read_table(body.encode(), "csv")
    assert list(df.columns) == ["지역", "면적", "2015", "2020", "2023"] and len(df) == 39


def test_data_without_a_header_is_still_noticed():
    body = "".join(f"r{i % 5},{i * 3},{i},{i + 1}\n" for i in range(1, 60))
    df, info = read_table(body.encode(), "csv")
    assert info["header_row"] is None and len(df) == 59


def test_short_lines_are_reported():
    body = "a,b,c\n" + "".join(f"{i},{i * 2},{i * 3}\n" if i % 5 else f"{i},{i * 2}\n" for i in range(1, 51))
    df, info = read_table(body.encode(), "csv")
    assert info["ragged_rows"] == 10 and len(df) == 50


def test_header_only_file_is_refused_with_a_reason():
    for body in (b"a,b,c\n", b"a,b,c"):
        with pytest.raises(TableReadError, match="자료가 없습니다"):
            read_table(body, "csv")


def test_unit_row_under_the_header_does_not_replace_the_names():
    body = "age_m,fee,grade,target\n(세),(원),(구분),(0/1)\n" + "".join(
        f"{20 + i},{i * 100},A,{i % 2}\n" for i in range(40)
    )
    df, info = read_table(body.encode(), "csv")
    assert list(df.columns) == ["age_m", "fee", "grade", "target"] and len(df) == 40
    assert "(원)" in info["unit_row"] and info["skipped_lines"] == []


def test_changed_numbers_are_reported_and_codes_are_left_alone():
    body = "amount,code,power\n" + "".join(
        f"{'(1000)' if i % 4 == 0 else i},{i}E0,1.5E+0{i % 5}\n" for i in range(1, 41)
    )
    df, info = read_table(body.encode(), "csv")
    assert df["amount"].min() == -1000 and info["columns"]["amount"]["paren_negative"]
    assert df["code"].iloc[0] == "1E0" and info["columns"]["code"]["code_like"]
    assert df["power"].max() == 15000


def test_old_mac_line_breaks():
    body = "a,b\r" + "".join(f"{i},{i * 2}\r" for i in range(30))
    df, _ = read_table(body.encode(), "csv")
    assert len(df) == 30 and list(df.columns) == ["a", "b"]


@pytest.mark.parametrize("names", [None, ["2019", "2020", "2021", "2022", "2023"]])
def test_number_titles_after_a_blank_index_title_are_kept(names):
    import numpy as np

    r = np.random.default_rng(0)
    df = pd.DataFrame(r.normal(size=(300, 5)), columns=names)
    df["target"] = r.integers(0, 2, 300)
    out, info = read_table(df.to_csv().encode(), "csv")
    assert len(out) == 300 and list(out.columns)[1:] == [*map(str, df.columns)]
    plain, _ = read_table(df.to_csv(header=False).encode(), "csv")
    assert len(plain) == 300


def test_one_word_in_the_first_row_of_data_is_not_a_title():
    rows = ["12.5,33.1,측정불가"] + [f"{i}.5,{i * 2}.1,{i * 3}.7" for i in range(1, 60)]
    out, info = read_table("\n".join(rows).encode(), "csv")
    assert len(out) == 60 and info["header_row"] is None


def test_unit_row_without_brackets_is_not_the_title():
    rows = ["나이,소득,등급,가입", "세,원,구분,0/1"]
    rows += [f"{20 + i},{i * 1000},{'AB'[i % 2]},{i % 2}" for i in range(50)]
    out, info = read_table("\n".join(rows).encode(), "csv")
    assert list(out.columns) == ["나이", "소득", "등급", "가입"] and len(out) == 50


@pytest.mark.parametrize(
    "names",
    [
        "400 410 420 430 440",
        "10 20 30 40 50",
        "0.5 1.0 1.5 2.0 2.5",
        "1 2 3 5 8",
        "2023 2022 2021 2020 2019",
        "7 3 9 1 5",
    ],
)
@pytest.mark.parametrize("index", [False, True])
def test_number_titles_with_one_word_are_titles(names, index):
    import numpy as np

    r = np.random.default_rng(0)
    df = pd.DataFrame(r.normal(size=(300, 5)), columns=names.split())
    df["label"] = r.integers(0, 2, 300)
    out, _ = read_table(df.to_csv(index=index).encode(), "csv")
    assert len(out) == 300 and list(out.columns)[int(index) :] == [*names.split(), "label"]


def test_year_month_titles_are_not_a_unit_row():
    rows = ["기간,기간2,장소,결과", "년,월,지점,해지"]
    rows += [f"{2000 + i % 20},{i % 12 + 1},{'AB'[i % 2]},{i % 2}" for i in range(60)]
    out, _ = read_table("\n".join(rows).encode(), "csv")
    assert list(out.columns) == ["년", "월", "지점", "해지"]


@pytest.mark.parametrize("index", [False, True])
def test_number_titles_with_a_text_target_are_titles(index):
    import numpy as np

    r = np.random.default_rng(0)
    df = pd.DataFrame(r.normal(size=(300, 5)), columns=["400", "410", "420", "430", "440"])
    df["label"] = r.choice(["yes", "no"], 300)
    out, _ = read_table(df.to_csv(index=index).encode(), "csv")
    assert len(out) == 300 and list(out.columns)[int(index) :] == list(df.columns)
    plain, _ = read_table(df.to_csv(index=index, header=False).encode(), "csv")
    assert len(plain) == 300


def test_rising_numbers_in_a_headerless_table_are_not_titles():
    rows = ["-3.1,2.4,8.0,Z"] + [f"{-5 + i % 7},{1 + i % 9},{10 + i % 5},{'ABCD'[i % 4]}" for i in range(200)]
    out, info = read_table("\n".join(rows).encode(), "csv")
    assert len(out) == 201 and info["header_row"] is None


def test_number_titles_guessed_from_a_text_column_are_flagged():
    import numpy as np

    r = np.random.default_rng(0)
    df = pd.DataFrame(r.normal(size=(300, 5)), columns=["400", "410", "420", "430", "440"])
    df["label"] = r.choice(["yes", "no"], 300)
    out, info = read_table(df.to_csv(index=False).encode(), "csv")
    assert len(out) == 300 and info["header_guess"].startswith("400")
    df["label"] = r.normal(size=300)  # 숫자 열만 있어도 첫 줄이 아래와 딴판이면 알린다
    _, info = read_table(df.drop(columns="label").to_csv(index=False).encode(), "csv")
    assert info["header_guess"].startswith("400")


@pytest.mark.parametrize("top", ["400,410,425,440,490", "1101,1205,1103,1300,1250"])
def test_number_titles_over_only_numbers_are_flagged(top):
    """글자 열이 하나도 없어도 값이 0~1 인데 첫 줄만 400, 410 이면 사람에게 확인한다."""
    import random

    random.seed(1)
    rows = [",".join(f"{random.random():.3f}" for _ in range(5)) for _ in range(300)]
    _, info = read_table(_csv([top, *rows]), "csv")
    assert info["header_row"] == 1 and info["header_guess"].startswith(top.split(",")[0])
    _, info = read_table(_csv(["id," + top, *(f"s{i},{r}" for i, r in enumerate(rows))]), "csv")
    assert info["header_row"] == 1 and top.split(",")[0] in info["header_guess"]


def test_number_title_edge_cases():
    """차례대로인 0~9 는 묻지 않고, 합계 줄은 제목이 아니며, 고르지 않아도 차례대로면 묻는다."""
    import random

    random.seed(5)
    small = [",".join(f"{random.random():.3f}" for _ in range(10)) for _ in range(200)]
    _, info = read_table(_csv([",".join(map(str, range(10))), *small]), "csv")
    assert info["header_row"] == 1 and "header_guess" not in info
    total = [f"a{i}," + ",".join(str(random.randint(1, 9)) for _ in range(4)) for i in range(200)]
    _, info = read_table(_csv(["합계,1001,998,1012,990", *total]), "csv")
    assert info["header_row"] is None
    wide = [",".join(str(random.randint(0, 900)) for _ in range(6)) for _ in range(40)]
    _, info = read_table(_csv(["412,443,470,512,530,588", *wide]), "csv")
    assert "header_maybe" in info
    dice = [",".join(str(random.randint(1, 4)) for _ in range(3)) for _ in range(100)]
    _, info = read_table(_csv(["1,2,3", *dice]), "csv")
    assert "header_guess" in info


def test_evenly_spaced_first_row_inside_the_usual_range_is_flagged():
    """첫 줄만 10,20,30,40 으로 고르면 자료로 읽되 제목인지 묻는다."""
    import random

    random.seed(2)
    rows = [",".join(f"{random.uniform(0, 100):.1f}" for _ in range(4)) for _ in range(300)]
    df, info = read_table(_csv(["10,20,30,40", *rows]), "csv")
    assert len(df) == 301 and info["header_maybe"] == "10 20 30 40"


@pytest.mark.parametrize("first", [[1, 50, 300, 7], [2000, 100, 5, 1000], [0, 0, 0, 0]])
def test_ordinary_numbers_without_titles_are_not_flagged(first):
    """해마다 늘어나는 숫자 표의 첫 행은 제목이 아니다."""
    rows = [",".join(str(v + i * (k + 1)) for k, v in enumerate(first)) for i in range(200)]
    _, info = read_table(_csv(rows), "csv")
    assert "header_maybe" not in info and "header_guess" not in info


def test_unevenly_spaced_number_titles_read_as_data_are_flagged():
    """400,410,425,440 처럼 간격이 고르지 않은 숫자 제목은 자료로 읽되, 제목일 수 있다고 알린다."""
    import random

    random.seed(3)
    lines = ["4.0,4.1,4.25,4.4,lab"]
    for _ in range(200):
        lines.append(",".join(f"{random.uniform(0, 4):.3f}" for _ in range(4)) + "," + random.choice(["a", "b"]))
    df, info = read_table(_csv(lines), "csv")
    assert info["header_row"] is None and len(df) == 201
    assert info["header_maybe"].startswith("4.0 4.1 4.25 4.4")


def test_ordinary_first_data_row_is_not_flagged_as_titles():
    """0.31,-1.20,2.05 처럼 차례가 없는 숫자 첫 줄은 제목일 수 있다고 알리지 않는다."""
    import random

    random.seed(4)
    lines = ["0.31,-1.20,2.05,Z"]
    for _ in range(200):
        lines.append(",".join(f"{random.uniform(-2, 2):.2f}" for _ in range(3)) + "," + random.choice(["a", "b"]))
    df, info = read_table(_csv(lines), "csv")
    assert info["header_row"] is None and len(df) == 201
    assert "header_maybe" not in info


def test_columns_split_by_spaces_are_read():
    rows = [
        "15.26  14.84 0.871   Kama",
        "14.88 14.57   0.8811 Rosa",
        "14.29\t14.09 0.905 Kama",
        "13.84 13.94 0.8955 Rosa",
    ]
    df, _ = read_table(_csv(["area  perimeter compact kind", *(r.replace("\t", " ") for r in rows)]), "csv")
    assert list(df.columns) == ["area", "perimeter", "compact", "kind"]
    assert df["area"].tolist() == [15.26, 14.88, 14.29, 13.84]


def test_plain_sentences_are_still_not_a_table():
    words = [
        "오늘은 날씨가 맑았습니다",
        "내일은 비가 많이 온다고 합니다",
        "우산을 챙기세요",
        "모레는 다시 맑겠습니다 아마도",
    ]
    with pytest.raises(TableReadError):
        read_table(_csv(words), "csv")


def test_cells_with_only_spaces_are_reported_as_hidden_blanks():
    rows = ["고객,요금,월"] + [f"A{i},{i * 3.5},{i}" for i in range(40)] + ["B1, ,3", "B2,  ,4"]
    df, info = read_table(_csv(rows), "csv")
    assert df["요금"].isna().sum() == 2
    assert df["요금"].dtype.kind == "f"
    assert any("(빈칸 글자)" in str(v) for v in info.values())


def test_lists_inside_json_cells_become_text():
    rows = [{"id": i, "tags": ["a", "b"] if i % 2 else [], "more": [{"k": i}], "y": i % 3} for i in range(40)]
    df, _ = read_table(json.dumps(rows).encode(), "json")
    assert df["tags"].tolist()[1] == "a, b" and df["tags"].isna().sum() == 20
    assert df["more"].tolist()[0] == '[{"k": 0}]' and df["more"].nunique() == 40
