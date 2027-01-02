"""tools.table_finder — 파일에 든 표를 모두 찾고, 고른 이름으로 언제나 같은 표를 만든다."""

from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from tools.table_finder import AS_IS, JOINED, SPREAD, TURNED, UNDER
from tools.table_reader import TableReadError, read_table


def _people(n=200, seed=0, names=("나이", "지역", "매출")):
    g = np.random.default_rng(seed)
    table = {"a": g.integers(20, 70, n), "b": g.choice(["서울", "부산"], n), "c": g.gamma(3, 50, n).round(1)}
    return pd.DataFrame(dict(zip(names, table.values(), strict=True)))


def _machines(n=80, seed=1):
    g = np.random.default_rng(seed)
    return pd.DataFrame(
        {"설비": [f"M{i}" for i in range(n)], "온도": g.normal(60, 5, n).round(1), "압력": g.normal(3, 1, n).round(2),
         "불량": g.choice(["Y", "N"], n)}
    )  # fmt: skip


def _csv(df):
    return df.to_csv(index=False)


def _read(text, sheet=None):
    return read_table(text.encode(), "csv", sheet=sheet)


def _beside(left, right, gap):
    a, b = _csv(left).strip().split("\n"), _csv(right).strip().split("\n")
    empty = "," * (right.shape[1] - 1)
    return "\n".join(f"{x}{',' * (gap + 1)}{b[i] if i < len(b) else empty}" for i, x in enumerate(a))


def _names(info):
    return [t["name"] for t in info["tables"]]


@pytest.mark.parametrize("gap", ["\n\n", ""])
def test_two_tables_one_under_another(gap):
    text = _csv(_people()) + gap + _csv(_machines())
    df, info = _read(text)
    assert _names(info) == ["표 1", "표 2"] and info["table_question"]["must"] and len(df) == 200
    second, info = _read(text, "표 2")
    pd.testing.assert_frame_equal(second, _machines(), check_dtype=False)
    assert info["sheet"] == "표 2"


@pytest.mark.parametrize(
    "text",
    [
        _csv(_people()) + "\n" + _csv(_people(seed=3)),  # 같은 제목이 다시 나온 것
        "서울팀,,\n" + _csv(_people()) + "부산팀,,\n" + _csv(_people(seed=3)),  # 부서 이름 줄
    ],
)
def test_the_same_header_again_is_still_one_table(text):
    df, info = _read(text)
    assert info["tables"] == [] and info["repeated_headers"] == 1
    assert df["나이"].notna().sum() == 400 and pd.api.types.is_numeric_dtype(df["매출"])


def test_tables_side_by_side_are_split_only_when_they_differ():
    df, info = _read(_beside(_people(), _machines(), 1))  # 길이가 다르다
    assert _names(info) == ["표 1", "표 2"] and list(df.columns) == ["나이", "지역", "매출"]
    other = _people(seed=4, names=("키", "과", "몸무게"))
    df, info = _read(_beside(_people(), other, 1))  # 길이가 같고 빈 열 하나 — 보기 좋으라고 띄운 한 표일 수 있다
    assert df.shape == (200, 6) and info["tables"] == [] and info["side_by_side"]
    assert len(_read(_beside(_people(), other, 2))[1]["tables"]) == 2


def test_table_with_rows_and_columns_swapped():
    g = np.random.default_rng(0)
    right = pd.DataFrame(g.normal(50, 10, (300, 8)).round(2), columns=[f"검사{i}" for i in range(8)])
    right["판정"] = g.choice(["양성", "음성"], 300)
    swapped = _csv(right.T.set_axis([f"S{i}" for i in range(300)], axis=1).reset_index(names="항목"))
    _, info = _read(swapped)
    assert _names(info) == [AS_IS, TURNED] and info["table_question"]["default"] == TURNED
    df, _ = _read(swapped, TURNED)
    pd.testing.assert_frame_equal(df[list(right.columns)], right, check_dtype=False)


def test_normal_wide_tables_are_not_called_swapped():
    g = np.random.default_rng(0)
    genes = pd.DataFrame(g.normal(size=(150, 95)).round(3), columns=[f"g{i}" for i in range(95)])  # 열은 100개까지
    genes.insert(0, "환자", [f"P{i}" for i in range(150)])
    genes["label"] = g.choice(["암", "정상"], 150)
    years = pd.DataFrame(
        {"지역": [f"r{i}" for i in range(120)], **{str(y): g.gamma(3, 50, 120) for y in range(2000, 2024)}}
    )
    for table in (genes, years):
        assert _read(_csv(table))[1]["tables"] == []


def _items(fixed=True):
    g = np.random.default_rng(0)
    lots = [(f"L{i}", g.choice(["합격", "불합격"])) for i in range(150)]
    rows = [(lot, k, round(g.normal(), 2), v if fixed else g.choice(["합격", "불합격"]))
            for lot, v in lots for k in ("두께", "경도", "무게")]  # fmt: skip
    return pd.DataFrame(rows, columns=["LOT", "검사항목", "측정값", "판정"])


def test_items_in_one_column_can_be_spread():
    _, info = _read(_csv(_items()))
    assert _names(info) == [AS_IS, SPREAD]
    df, _ = _read(_csv(_items()), SPREAD)
    assert list(df.columns) == ["LOT", "판정", "두께", "경도", "무게"] and len(df) == 150
    first = _items().iloc[:3]["측정값"].tolist()
    assert df.loc[0, ["두께", "경도", "무게"]].tolist() == first


def test_items_are_not_spread_when_a_value_would_be_lost():
    _, info = _read(_csv(_items(fixed=False)))  # 판정이 항목마다 다르다
    assert info["tables"] == [] and info["long_table"]
    rating = pd.DataFrame({"user": [1, 1, 2, 2] * 50, "item": [1, 2, 3, 4] * 50, "rating": [5, 3, 4, 1] * 50})
    assert _read(_csv(rating))[1]["tables"] == []


def _zip(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, df in files.items():
            z.writestr(name, df if isinstance(df, bytes) else _csv(df))
    return out.getvalue()


def test_files_of_the_same_shape_can_be_joined():
    body = _zip({f"{m}월.csv": _people(150, m) for m in (1, 2, 3)})
    _, info = read_table(body, "zip")
    # 압축 파일도 따로 올린 파일들과 같은 길로 간다 — 열이 모두 같으면 묻지 않고 이어 붙인다
    assert _names(info)[:3] == ["1월.csv", "2월.csv", "3월.csv"] and not info["table_question"]["must"]
    assert [x["rows"] for x in info["stacked"]] == [150, 150, 150]
    df, info = read_table(body, "zip", sheet=JOINED)  # 예전에 적어 둔 이름도 그대로 열린다
    assert len(df) == 450 and df["파일"].value_counts().to_dict() == {"1월.csv": 150, "2월.csv": 150, "3월.csv": 150}
    assert info["source_column"] == "파일"


def test_different_files_are_listed_but_not_joined():
    _, info = read_table(_zip({"고객.csv": _people(), "설비.csv": _machines()}), "zip")
    assert _names(info) == ["고객.csv", "설비.csv"]


def test_every_choice_gives_the_same_table_again_and_lists_the_same_choices():
    bodies = [(_csv(_people()) + "\n" + _csv(_machines())).encode(), _csv(_items()).encode()]
    for body in bodies:
        names = _names(read_table(body, "csv")[1])
        for name in names:
            (a, first), (b, second) = read_table(body, "csv", sheet=name), read_table(body, "csv", sheet=name)
            pd.testing.assert_frame_equal(a, b)
            assert first["sheet"] == second["sheet"] == name and _names(first) == names


def test_unknown_table_name_is_an_error():
    with pytest.raises(TableReadError):
        _read(_csv(_people()), "없는 표")


@pytest.fixture
def book(monkeypatch):
    """openpyxl 이 없는 곳에서도 시트 여러 개를 시험한다."""

    def _book(sheets):
        grids = {
            name: pd.DataFrame([list(d.columns), *d.astype(object).to_numpy().tolist()], dtype=object)
            for name, d in sheets.items()
        }
        monkeypatch.setattr(pd, "read_excel", lambda *a, **k: {n: g.copy() for n, g in grids.items()})
        return b"PK\x03\x04"

    return _book


def test_sheets_are_choices_and_tables_inside_a_sheet_too(book):
    body = book({"1월": _people(150, 1), "2월": _people(140, 2), "표지": pd.DataFrame({"메모": ["설명"]})})
    _, info = read_table(body, "xlsx")
    assert _names(info) == ["1월", "2월", JOINED] and info["table_question"]["must"]
    assert len(read_table(body, "xlsx", sheet=JOINED)[0]) == 290
    swapped = _people(150).T.set_axis([f"S{i}" for i in range(150)], axis=1).reset_index(names="항목")
    _, info = read_table(book({"2024": _people(150), "2025": swapped}), "xlsx")
    assert f"2025{UNDER}{TURNED}" in _names(info)  # 고르지 않은 시트의 모양도 미리 알려 준다


def test_single_sheet_keeps_its_name(book):
    _, info = read_table(book({"Sheet1": _people()}), "xlsx")
    assert info["sheet"] == "Sheet1" and info["tables"] == []
    assert len(read_table(b"PK\x03\x04", "xlsx", sheet="Sheet1")[0]) == 200


# ---------------------------------------------------------------------------
# 제목·합계·날짜 표시
# ---------------------------------------------------------------------------
def test_header_written_on_two_lines():
    rows = "\n".join(f"r{i},{i},{i + 1},{i + 2},{i + 3}" for i in range(50))
    df, info = _read(f"지역,2023년,,2024년,\n,매출,비용,매출,비용\n{rows}")
    assert list(df.columns) == ["지역", "2023년 매출", "2023년 비용", "2024년 매출", "2024년 비용"]
    assert info["two_row_header"] and len(df) == 50
    df, info = _read("2024년 매출 현황,,\n" + _csv(_people()))  # 큰 제목 하나는 이름에 붙이지 않는다
    assert list(df.columns) == ["나이", "지역", "매출"] and not info.get("two_row_header")


@pytest.mark.parametrize("word", ["소계", "전체"])
def test_many_subtotals_are_found_by_adding_up(word):
    g = np.random.default_rng(0)
    rows = []
    for region in ("서울", "부산", "대구"):
        for day in range(30):
            a, b = g.integers(10, 99, 2)
            rows += [
                (region, day, "A", a, a * 2),
                (region, day, "B", b, b * 2),
                (region, day, word, a + b, (a + b) * 2),
            ]
    _, info = _read(_csv(pd.DataFrame(rows, columns=["지역", "날", "품목", "수량", "금액"])))
    assert len(info["total_rows"]) == 90


def test_a_value_called_whole_is_not_a_total():
    g = np.random.default_rng(0)
    df = pd.DataFrame(
        {"채널": g.choice(["전체", "웹", "앱"], 300), "금액": g.gamma(3, 50, 300).round(1), "나이": range(300)}
    )
    assert _read(_csv(df))[1]["total_rows"] == []
    assert len(_read(_csv(_people()) + "평균,,151.2\n")[1]["total_rows"]) == 1


def test_endless_date_is_an_empty_value():
    df = _people().assign(해지일=[f"2024-{i % 12 + 1:02d}-11" if i % 3 else "9999-12-31" for i in range(200)])
    got, info = _read(_csv(df))
    assert got["해지일"].isna().sum() == 67 and info["columns"]["해지일"]["open_date"] == 67


def _two_sides(left, right, gap=1):
    rows = []
    for i in range(max(len(left), len(right)) + 1):
        sides = [[str(c) for c in (d.columns if i == 0 else d.iloc[i - 1])] if i <= len(d) else [""] * d.shape[1]
                 for d in (left, right)]  # fmt: skip
        rows.append(",".join([*sides[0], *[""] * gap, *sides[1]]))
    return "\n".join(rows).encode()


def test_side_by_side_tables_of_words_only():
    g = np.random.default_rng(3)
    words = pd.DataFrame({"담당자": [f"담당{i % 9}" for i in range(60)], "부서": g.choice(["영업", "개발"], 60)})
    _, info = read_table(_two_sides(_people(200), words), "csv")
    assert len(info["tables"]) == 2 and [t["rows"] for t in info["tables"]] == [200, 60]
    _, info = read_table(_two_sides(_people(60), words), "csv")  # 높이가 같으면 한 표로 읽고 알린다
    assert info["tables"] == [] and info["side_by_side"]


def test_long_table_whose_value_column_has_an_unusual_name():
    g = np.random.default_rng(0)
    size = {"키": 170, "몸무게": 65, "혈압": 120}
    long = pd.DataFrame([(f"P{p}", k, round(g.normal(v, v / 20), 1)) for p in range(80) for k, v in size.items()],
                        columns=["환자", "검사항목", "농도"])  # fmt: skip
    _, info = read_table(_csv(long).encode(), "csv")
    assert info["table_question"]["must"] and info["table_question"]["default"] == SPREAD
    both = long.assign(판정=g.choice(["정상", "이상"], len(long)))  # 항목마다 다른 판정은 펼치면 갈 곳이 없다
    _, info = read_table(_csv(both).encode(), "csv")
    assert info["tables"] == [] and info["long_table"]
    spending = pd.DataFrame({"날짜": g.integers(1, 29, 600), "항목": g.choice(["식비", "교통", "의류"], 600),
                             "금액": g.gamma(3, 9000, 600).round(), "카드": g.choice(list("AB"), 600)})  # fmt: skip
    _, info = read_table(_csv(spending).encode(), "csv")  # 이름이 '항목'일 뿐 한 행이 한 건인 자료다
    assert info["tables"] == [] and not info.get("long_table")


def test_old_sheet_names_inside_a_zip():
    pytest.importorskip("openpyxl")

    def book(**sheets):
        out = io.BytesIO()
        with pd.ExcelWriter(out) as w:
            for name, df in sheets.items():
                df.to_excel(w, sheet_name=name, index=False)
        return out.getvalue()

    body = _zip({"가.xlsx": book(고객=_people(150)), "나.xlsx": book(설비=_machines())})
    assert list(read_table(body, "zip", sheet="설비")[0].columns)[0] == "설비"
    body = _zip({"가.xlsx": book(고객=_people(150)), "나.xlsx": book(고객=_people(90, 2), 설비=_machines())})
    with pytest.raises(TableReadError):  # 두 파일에 다 있는 이름이면 조용히 한쪽을 고르지 않는다
        read_table(body, "zip", sheet="고객")
