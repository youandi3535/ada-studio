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


def test_every_list_inside_a_json_file_is_offered():
    """목록이 여럿이면 하나만 조용히 읽지 않고, 나머지도 고를 수 있게 알린다."""
    orders = [{"id": i, "금액": i * 3} for i in range(80)]
    body = {"meta": {"v": 1}, "orders": orders, "customers": [{"id": i, "이름": f"손{i}"} for i in range(70)]}
    df, info = read_table(json.dumps(body).encode(), "json")
    assert len(info["tables"]) >= 2 and len(df) in (70, 80)
    inner = {"result": {"items": orders}}
    assert len(read_table(json.dumps(inner).encode(), "json")[0]) == 80
    assert len(read_table(json.dumps(inner).encode(), "csv")[0]) == 80  # 이름만 csv 인 파일


@pytest.mark.parametrize(
    "shape",
    [
        lambda rows: {"response": {"header": {"code": "00"}, "body": {"items": {"item": rows}, "total": len(rows)}}},
        lambda rows: {"list": [None, *rows]},
        lambda rows: {f"A{i:03d}": r for i, r in enumerate(rows)},
    ],
)
def test_json_records_are_found_wherever_they_are(shape):
    rows = [{"지역": f"구{i % 5}", "농도": i * 1.5} for i in range(40)]
    df, _ = read_table(json.dumps(shape(rows), ensure_ascii=False).encode(), "json")
    assert len(df) == 40 and {"지역", "농도"} <= {str(c).split(".")[-1] for c in df.columns}


# ---------------------------------------------------------------------------
# 줄 하나가 망가져도 나머지는 그대로 읽는다
# ---------------------------------------------------------------------------
def _orders(rows: int = 60) -> list[str]:
    return [f"{i % 28 + 1:02d}/01/2024,0{i % 9}:30,{i % 5},K-{1000 + i},$4{i % 7}.50,신발 {i % 6}" for i in range(rows)]


@pytest.mark.parametrize("at", [0, 1, 2, 11, 30, 59])
@pytest.mark.parametrize("broken", ["less", "more", "quote", "other"])
def test_one_broken_line_does_not_cut_the_table(at, broken):
    lines = _orders()
    cells = lines[at].split(",")
    lines[at] = {
        "less": ",".join(cells[:2]) + cells[2] + "," + ",".join(cells[3:]),
        "more": ",".join([*cells[:3], "", *cells[3:]]),
        "quote": ",".join([cells[0], f'"{cells[1]}"x', *cells[2:]]),
        "other": ";".join(cells),
    }[broken]
    names = ["날짜", "시각", "수량", "상품번호", "단가", "상품"]
    df, info = read_table("\n".join([",".join(names), *lines]).encode(), "csv")
    assert list(df.columns) == names and len(df) == 60 and info["header_row"] == 1


def test_data_that_starts_with_blanks_is_not_a_header():
    """제목 없는 기록의 앞쪽이 NaN 이면, 값이 나오기 바로 전 줄을 제목으로 잘못 보았다."""
    lines = [f"2/{d}/2008,{h}:00:00,{'NaN' if d == 1 else 50 + h}" for d in range(1, 9) for h in range(10, 24)]
    df, info = read_table("\n".join(lines).encode(), "csv")
    assert info["header_row"] is None and len(df) == len(lines)


def test_two_row_header_with_money_below():
    top = "제목,,,,,,\n,,,,,,\n날짜,행선지,목적,교통비,,기타,합계\n,,,항공,철도,,\n"
    body = "\n".join(f"0{i % 9 + 1}/04/2014,도시{i},회의,,£{i}.60,,£{i}.60" for i in range(60))
    df, _ = read_table((top + body).encode(), "csv")
    assert list(df.columns)[:5] == ["날짜", "행선지", "목적", "교통비 항공", "교통비 철도"] and len(df) == 60


@pytest.mark.parametrize("sep, mark", [(", ", '"'), (",", "'")])
def test_quotes_after_a_space_and_single_quotes(sep, mark):
    body = [["이름", "설명", "점수"], *([f"a{i}", f"{mark}좋음, 빠름 {i}{mark}", str(i % 9)] for i in range(60))]
    df, _ = read_table("\n".join(sep.join(r) for r in body).encode(), "csv")
    assert list(df.columns) == ["이름", "설명", "점수"] and df["설명"][3] == "좋음, 빠름 3"


def test_two_different_tables_are_still_split():
    a = [f"0{i % 9 + 1}/01/2024,{i}" for i in range(30)]
    b = [f"0{i % 9 + 1}/01/2024,{i * 7}" for i in range(40)]
    df, info = read_table("\n".join(["날짜,판매", *a, "", "일자,방문", *b]).encode(), "csv")
    assert len(info["tables"]) >= 2 and len(df) == 40


def test_a_date_written_above_the_table_is_not_data():
    top = "조회일,2024-12-01,,\n번호,일자,수량,금액\n"
    body = "\n".join(f"{i},2024-01-{i % 28 + 1:02d},{i % 7},{i * 10}" for i in range(1, 61))
    df, info = read_table((top + body).encode(), "csv")
    assert list(df.columns) == ["번호", "일자", "수량", "금액"] and info["header_row"] == 2


@pytest.mark.parametrize("note", ["", ","])
@pytest.mark.parametrize("gap", [2, 0])
def test_stacked_tables_with_an_unnamed_index_are_split(note, gap):
    a = [f",판매,재고{note and ',비고'}", *(f"{i},{i * 3},{i % 7}{note}" for i in range(30))]
    b = [f",방문,체류{note and ',비고'}", *(f"{i},{i * 5},{i % 9}{note}" for i in range(40))]
    df, info = read_table("\n".join([*a, *[f",,{note}"] * gap, *b]).encode(), "csv")
    assert len(info["tables"]) >= 2 and len(df) == 40 and "방문" in df.columns


def test_the_first_price_is_not_part_of_the_name():
    body = "\n".join(f"물건{i},$4{i % 10}0,{'할인' if i % 20 == 5 else ''}" for i in range(60))
    df, _ = read_table(f'상품,가격,비고\n가방,"$1,250",\n{body}'.encode(), "csv")
    assert list(df.columns) == ["상품", "가격", "비고"] and len(df) == 61


@pytest.mark.parametrize(
    "top, names, line",
    [
        ("조회기간,2024-01-01,2024-12-31,,", "번호,일자,품목,수량,금액", "{i},2024-01-{d:02d},사과{k},{k},{i}00"),
        ("조회일,2024-12-01,", "지점,일자,매출", "지점{k},2024-01-{d:02d},{i}00"),
        ("조회기간,2024-01-01,2024-12-31", "지점,일자,담당", "지점{k},2024-01-{d:02d},담당{k}"),
        ("조회기간,2024-01-01,2024-12-31\n\n", "지점,일자,매출", "지점{k},2024-01-{d:02d},{i}00"),
    ],
)
def test_dates_written_above_a_narrow_table_are_not_its_first_row(top, names, line):
    """열이 적으면 표 위에 적은 조회 기간도 자료 한 줄만큼 칸이 찬다."""
    lines = [line.format(i=i, d=i % 28 + 1, k=i % 7) for i in range(1, 80)]
    df = read_table("\n".join([top, names, *lines]).encode(), "csv")[0]
    assert list(df.columns) == names.split(",") and len(df) == 79


def test_a_table_without_names_is_not_given_one_of_its_rows():
    """날짜를 비운 줄이 섞여 있어도, 이름 없는 표의 자료 줄을 제목으로 삼지 않는다."""
    lines = [f"지점{i % 7},{'미정' if i == 2 else f'2024-01-{i % 28 + 1:02d}'},담당{i % 5}" for i in range(80)]
    df = read_table("\n".join(lines).encode(), "csv")[0]
    assert len(df) == 80 and "미정" not in df.columns


def test_columns_that_are_always_empty_do_not_hide_the_title():
    """엑셀에서 내보낸 문서에는 오른쪽에 늘 빈 열이 딸려 오고, 같은 칸은 첫 줄에만 적는 일이 많다."""
    lines = [
        f"{'김담당,10월' if i % 4 == 0 else ','},기관{i},{'교육 논의' if i % 4 == 0 else ''},,," for i in range(60)
    ]
    df = read_table("\n".join(["회의 목록,,,,,,", "담당,날짜,만난 곳,목적,,,", *lines]).encode(), "csv")[0]
    assert list(df.columns)[:4] == ["담당", "날짜", "만난 곳", "목적"] and len(df) == 60


def test_title_that_comes_again_in_a_table_of_words_is_still_a_title():
    """글자만 있는 표에서 제목 줄이 중간에 한 번 더 나와도 제목이다. 값이 자주 되풀이되면 제목이 아니다."""
    rows = [f"담당{i % 9},기관{i},목적{i % 13}" for i in range(80)]
    df = read_table("\n".join(["담당,만난 곳,목적", *rows[:40], "담당,만난 곳,목적", *rows[40:]]).encode(), "csv")[0]
    assert list(df.columns) == ["담당", "만난 곳", "목적"]
    plain = [f"{'가나다'[i % 3]},{'남여'[i % 2]},{'상중하'[i % 3]}" for i in range(80)]
    assert len(read_table("\n".join(plain).encode(), "csv")[0]) == 80


def test_places_that_share_a_city_are_not_taken_for_repeated_titles():
    """이름 없는 주소 자료 — 시와 구가 첫 줄과 같은 줄이 드물게 있어도, 첫 줄은 제목이 아니라 자료다."""
    rows = [
        f"서울특별시,{'가나다라마바사아자차카타파하거너더러머버서어저처커'[i % 25]}구,동{i % 60},식당{i}"
        for i in range(400)
    ]
    assert len(read_table("\n".join(rows).encode(), "csv")[0]) == 400


def test_dates_above_a_table_whose_title_comes_again_on_every_page():
    names = "번호,일자,품목,수량,금액"
    rows = [f"{i},2024-01-{i % 28 + 1:02d},사과{i % 5},{i % 7},{i}00" for i in range(1, 121)]
    pages = [line for k in range(0, 120, 40) for line in (names, *rows[k : k + 40])]
    df = read_table("\n".join(["조회기간,2024-01-01,2024-12-31,,", *pages]).encode(), "csv")[0]
    assert list(df.columns) == names.split(",") and len(df) == 120


def test_short_tables_with_their_own_title_after_a_blank_line_are_split_off():
    """회의 내역 아래에 제목 한 줄과 다른 열 이름으로 시작하는 짧은 표(출장·접대)가 붙어 있으면 따로 뗀다."""
    rows = ["Meetings,,,,", "Minister,Date,Organisation,Purpose,"]
    rows += [f"Minister {i % 3},Oct-14,Org {i},Talk {i}," for i in range(20)]
    rows += [",,,,", "Overseas Travel,,,,", "Minister,Date of trip,Destination,Purpose,Cost"]
    rows += ["Minister 1,12 October 2014,Cairo,Conference,3271.41", ",,,,", "Hospitality,,,,"]
    rows += ["Minister,Date,Offered by,Type,", "Minister 2,Nil return,,,"]
    df, info = read_table(_csv(rows), "csv")
    assert list(df.columns) == ["Minister", "Date", "Organisation", "Purpose"] and len(df) == 20
    assert len(info["tables"]) == 3


def test_group_name_lines_between_blank_lines_do_not_split_a_table():
    """빈 줄 뒤의 한 칸짜리 부서 이름 아래에 같은 모양의 자료가 이어지면 한 표다."""
    rows = ["이름,부서,도시"]
    for team in ("영업", "생산", "연구"):
        rows += [",,", f"{team},,"] + [f"사람{team}{i},{team},{'서울' if i % 2 else '부산'}" for i in range(6)]
    df, info = read_table(_csv(rows), "csv")
    assert list(df.columns) == ["이름", "부서", "도시"] and not info["tables"]
    rows = ["이름,직급,담당,비고"]  # 비고가 빈 자료 줄은 칸 수가 제목과 다르다
    people = iter("김철수 이영희 박민수 최지우 정하나 강도윤 조은비 윤서준 장미래 임하늘 한결 오세훈".split())
    for team, work in (
        ("영업", "기획 판매 관리 상담"),
        ("생산", "조립 검사 포장 운반"),
        ("연구", "설계 시험 분석 보고"),
    ):
        rank = ["과장", "대리", "사원", "부장"]
        rows += [",,,", f"{team},,,"] + [f"{next(people)},{rank[i]},{w}," for i, w in enumerate(work.split())]
    df, info = read_table(_csv(rows), "csv")
    assert list(df.columns) == ["이름", "직급", "담당", "비고"] and len(df) == 15 and not info["tables"]
