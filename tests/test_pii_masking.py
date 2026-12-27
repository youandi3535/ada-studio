"""ada.security.pii_masking — 개인정보 열을 찾아 값을 가린다."""

from __future__ import annotations

import pandas as pd
import pytest

from ada.security.pii_masking import Masker, find_pii_columns


def _people(n: int = 60) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "이름": [f"김{'가나다라마바사아자차'[i % 10]}{'수호민지'[i % 4]}" for i in range(n)],
            "연락처": [f"010-{1000 + i}-{2000 + i}" for i in range(n)],
            "email": [f"user{i}@example.com" for i in range(n)],
            "등급": ["A", "B", "C"] * (n // 3),
            "금액": range(n),
        }
    )


def test_finds_personal_columns_only():
    found = find_pii_columns(_people())
    assert {"이름", "연락처", "email"} <= set(found)
    assert not {"등급", "금액"} & set(found)


def test_masker_never_shows_real_value_and_is_stable():
    df = _people()
    m = Masker(find_pii_columns(df))
    shown = [m.value("연락처", v) for v in df["연락처"]]
    assert not any("010" in str(s) for s in shown)
    assert m.value("연락처", df["연락처"][0]) == shown[0]  # 같은 값은 같은 가명
    assert len(set(shown)) == len(df)
    rows = m.rows(df.head(3).to_dict("records"))
    assert all("example.com" not in str(r) for r in rows)
    assert rows[0]["등급"] == "A"


def test_lookalike_columns_are_not_personal():
    df = pd.DataFrame(
        {
            "own_telephone": ["yes", "none"] * 50,
            "stab": [0.0553474891727752 - i * 1.23456789012e-05 for i in range(100)],
        }
    )
    assert find_pii_columns(df) == {}
    assert find_pii_columns(df.astype(str)) == {}


def test_numbers_are_recognised_without_a_hint_in_the_name():
    import numpy as np

    n = 60
    birth = [f"{80 + i % 19}{1 + i % 12:02d}{1 + i % 28:02d}" for i in range(n)]
    df = pd.DataFrame(
        {
            "a": [f"010-{1000 + i}-{5000 + i}" for i in range(n)],
            "b": [f"02-{300 + i}-{5000 + i}" for i in range(n)],
            "c": [int(f"{b}5{i:06d}") for i, b in enumerate(birth)],  # 외국인등록번호, 구분 기호 없음
            "memo": [f"문의 010.1234.{5000 + i}입니다" if i % 3 == 0 else "없음" for i in range(n)],
            "amount": np.arange(n) * 12345.5,
            "stamp": 1_700_000_000_000 + np.arange(n) * 86_400_000,
        }
    )
    assert find_pii_columns(df) == {"a": "전화번호", "b": "전화번호", "c": "주민번호", "memo": "전화번호"}


def test_product_barcodes_are_not_personal():
    def ean(body: str) -> int:
        total = sum(int(d) * (3 if i % 2 else 1) for i, d in enumerate(body))
        return int(body + str((10 - total % 10) % 10))

    df = pd.DataFrame({"code": [ean(f"8801043{i:05d}") for i in range(200)]})
    assert find_pii_columns(df) == {}


def test_phone_inside_free_text_is_masked():
    from ada.security.pii_masking import Masker

    shown = Masker({}).value("memo", "홍보 문의 010 1234 5678입니다")
    assert "5678" not in shown


def test_people_are_recognised_by_column_hint_and_shape():
    df = pd.DataFrame(
        {
            "보호자": ["김민", "이서준", "박하나", "최영", "정다은"] * 8,
            "customer": [
                f"{a} {b}"
                for a in ("John", "Mary", "Paul", "Anna")
                for b in ("Smith", "Brown", "Jones", "Clark", "Davis") * 2
            ],
            "주민": [f"90010{i % 9 + 1}1{i:06d}" for i in range(40)],
            "customer_type": ["일반", "기업", "공공", "단체"] * 10,
            "product": ["Apple Juice", "Orange Soda", "Green Tea", "Milk Coffee"] * 10,
        }
    )
    assert find_pii_columns(df) == {"보호자": "이름", "customer": "이름", "주민": "주민번호"}


def test_categories_about_people_are_not_names():
    import random

    r = random.Random(0)
    n = 400
    columns = {
        "직원직급": ["차장", "이사", "전무", "사원", "대리"],
        "직원": ["차장", "이사", "전무", "사원", "대리"],
        "신청방법": ["전화", "방문", "인터넷", "우편"],
        "고객등급": ["우수", "최우수", "일반", "신규"],
        "고객지역": ["서울", "강원도", "전라도", "제주도", "경기도"],
        "담당부서": ["영업부", "인사부", "총무부", "기획부", "홍보부"],
        "회원구분": ["정회원", "준회원", "명예"],
        "주소지 유형": ["자택", "회사", "기타"],
        "employee_title": ["Sales Manager", "Data Analyst", "Vice President"],
        "customer_segment": ["High Value", "Low Value", "At Risk"],
        "customer_city": ["New York", "Los Angeles", "San Diego"],
        "product_name": ["Apple Juice", "Orange Soda", "Green Tea"],
        "company_name": ["Acme Corp", "Blue Ocean", "Red Hat"],
        "email_opened": ["opened", "not opened", "bounced"],
    }
    df = pd.DataFrame({c: [r.choice(v) for _ in range(n)] for c, v in columns.items()})
    df["mobile_usage"] = [r.randint(100_000, 9_999_999) for _ in range(n)]
    df["전화통화량"] = [r.randint(100_000, 9_999_999) for _ in range(n)]
    assert find_pii_columns(df) == {}


def test_times_and_order_numbers_are_not_resident_numbers():
    import random

    r = random.Random(0)
    months = pd.date_range("2022-01-01", periods=700, freq="h")
    numbers = [f"24{r.randint(1, 12):02d}{r.randint(1, 28):02d}{r.randint(0, 9999999):07d}" for _ in range(700)]
    df = pd.DataFrame(
        {
            "y22": [int(t.strftime("%Y%m%d%H%M")) for t in months],
            "y23": [int(t.strftime("%Y%m%d%H%M")) for t in months + pd.Timedelta(days=365)],
            "ms_day": [1704067200000 + i * 120_000 for i in range(700)],
            "ms_hour": [1704067200000 + i * 5_000 for i in range(700)],
            "order": [f"ORD-{v}" for v in numbers],
            "order_no": [int(v) for v in numbers],
        }
    )
    assert find_pii_columns(df) == {}
    born = [f"{y:02d}{r.randint(1, 12):02d}{r.randint(1, 28):02d}" for y in (3, 5, 88, 71, 99) * 40]
    real = pd.DataFrame({"code": [int(f"{b}{3 if b < '30' else 2}{r.randint(0, 999999):06d}") for b in born]})
    assert find_pii_columns(real) == {"code": "주민번호"}


def test_roman_names_are_found_with_or_without_a_hint():
    df = pd.DataFrame(
        {
            "영문성명": ["HONG GILDONG", "KIM MINSU", "SMITH JOHN", "PARK JI YOUNG"] * 10,
            "rep": ["John Kim", "Mary Smith", "Paul Jones", "Anna Brown"] * 10,
            "x1": ["LEE SOOJIN", "Choi Minho", "Kim Yuna", "Jung Hana"] * 10,
            "carrier": ["BLUE DART", "RED STAR", "SUN EXPRESS", "FAST SHIP"] * 10,
        }
    )
    assert find_pii_columns(df) == {"영문성명": "이름", "rep": "이름", "x1": "이름"}


_FEW_NAMES = ["김민준", "이서아", "박지호", "최현우", "정수진"]


@pytest.mark.parametrize(
    "title",
    "customer_name_kr user_nm customer_nm 고객명1 담당자_1 담당자(정) 보호자_이름(한글)"
    " CustomerFullName customers emp_nm"
    " cust_nm 판매원 기사명 예금주 선수 passenger 이름 성명 담당 고객 환자명 x1 비고2 worker 성명(국문)".split(),
)
def test_a_few_repeated_korean_names_are_found_under_any_title(title):
    assert find_pii_columns(pd.DataFrame({title: _FEW_NAMES * 40})) == {title: "이름"}


@pytest.mark.parametrize("title", ["성명(영문)", "name_en", "CustomerFullName", "customers", "staff", "고객명(영문)"])
def test_roman_names_are_found_under_decorated_titles(title):
    df = pd.DataFrame({title: ["KIM MINSU", "Lee Sooyoung", "HONG GILDONG", "Park Jiho"] * 40})
    assert find_pii_columns(df) == {title: "이름"}


@pytest.mark.parametrize(
    "values",
    [
        ["남성용", "여성용", "유아용", "공용"],
        ["강원도", "전라도", "제주도", "경기도", "충청도"],
        ["신정동", "이태동", "방배동", "연남동", "용산동"],
        ["정규직", "계약직", "임시직", "일용직"],
        ["영업부", "인사부", "총무부", "기획부", "홍보부"],
        ["강남점", "서초점", "송파점", "마포점"],
        ["정회원", "준회원", "우수회원", "일반회원"],
        ["현금", "신용카드", "계좌이체", "간편결제"],
        ["고혈압", "당뇨병", "심장병", "정상인"],
        ["New Moon", "Full Moon", "Half Moon"],
        ["Love Song", "Folk Song", "Pop Song", "Jazz"],
        ["Hyde Park", "Central Park", "Grand Park"],
    ],
)
def test_ordinary_categories_are_not_names(values):
    assert find_pii_columns(pd.DataFrame({"분류": values * 40})) == {}


def test_finds_birth_dates_licence_numbers_and_several_names_in_one_cell():
    names = [a + b + c for a in "김이박최정" for b in "민서지현" for c in "우진영수호"][:70]
    df = pd.DataFrame(
        {
            "생년월일": pd.date_range("1950-01-01", periods=60, freq="200D").strftime("%Y-%m-%d"),
            "번호": [f"{11 + i % 15}-{10 + i}-{100000 + i * 37}-{10 + i}" for i in range(60)],
            "참석자": [", ".join(names[i : i + 1 + i % 3]) for i in range(60)],
        }
    )
    assert find_pii_columns(df) == {"생년월일": "생년월일", "번호": "운전면허번호", "참석자": "이름"}


def test_values_that_only_look_personal_are_left_alone():
    """나이로 쓰는 출생 연도, 생일과 상관있는 구분, 가입일, 여러 증상을 적은 칸은 개인정보가 아니다."""
    df = pd.DataFrame(
        {
            "birth_year": [1960 + i % 40 for i in range(60)],
            "생일쿠폰": ["Y", "N"] * 30,
            "가입일": pd.date_range("2020-01-01", periods=60).strftime("%Y-%m-%d"),
            "증상": ["기침, 발열", "두통, 피로", "기침"] * 20,
        }
    )
    assert find_pii_columns(df) == {}
