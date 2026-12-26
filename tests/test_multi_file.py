"""여러 파일을 함께 올렸을 때 — 1단계 맨 앞에서 합친다. 정답지(경우 목록)."""

from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from ada.security.pii_masking import find_pii_columns
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import apply_plan
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose
from tools import table_size
from tools.file_bundle import MANIFEST, BundleError, make_bundle
from tools.table_combine import base_of, combine_name, label_of, parse_combine, recipe_from
from tools.table_reader import TableReadError, read_table

BIG = 100 * 2**20
N = 400


def csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def bundle(*files: tuple[str, pd.DataFrame | bytes]) -> bytes:
    body, _ = make_bundle([(n, f if isinstance(f, bytes) else csv(f)) for n, f in files], BIG)
    return body


def offers(info, kind=None):
    return [o for o in info.get("combine_offers") or [] if kind is None or o["kind"] == kind]


def ask(r, qid):
    return next((q for q in r["questions"] if q["id"] == qid), None)


@pytest.fixture
def rng():
    return np.random.default_rng(7)


@pytest.fixture
def orders(rng):
    return pd.DataFrame(
        {
            "order_id": np.arange(1, N + 1),
            "customer_id": rng.integers(1001, 1101, N),
            "order_date": pd.date_range("2024-01-01", periods=N, freq="D").strftime("%Y-%m-%d"),
            "amount": rng.normal(50, 10, N).round(2),
            "returned": rng.choice(["yes", "no"], N),
        }
    )


@pytest.fixture
def customers(rng):
    return pd.DataFrame(
        {
            "customer_id": np.arange(1001, 1101),
            "grade": rng.choice(["A", "B", "C"], 100),
            "age": rng.integers(20, 70, 100),
        }
    )


# --- 받기: 묶음 파일 ---------------------------------------------------------------
def test_bundle_is_stored_uncompressed_with_a_manifest_and_is_the_same_every_time(orders, customers):
    a = bundle(("orders.csv", orders), ("customers.csv", customers))
    assert a == bundle(("orders.csv", orders), ("customers.csv", customers))  # 같은 파일이면 같은 묶음(중복 검사)
    with zipfile.ZipFile(io.BytesIO(a)) as zf:
        assert all(i.compress_type == zipfile.ZIP_STORED for i in zf.infolist())
        assert MANIFEST in zf.namelist()
    assert len(a) >= len(csv(orders)) + len(csv(customers))  # 묶음 크기 = 원본 합계 이상


def test_same_file_names_from_different_folders_are_kept_apart(orders, customers):
    _, manifest = make_bundle([("a/data.csv", csv(orders)), ("b/data.csv", csv(customers))], BIG)
    assert [f["name"] for f in manifest["files"]] == ["data.csv", "data (2).csv"]


@pytest.mark.parametrize(
    ("files", "say"),
    [
        ([("only.csv", b"a,b\n1,2\n")], "둘 이상"),
        ([("a.csv", b"a,b\n1,2\n"), ("report.pdf", b"%PDF-1.4")], "표 파일"),
        ([("a.csv", b"a,b\n1,2\n"), ("inner.zip", b"PK\x03\x04")], "표 파일"),
        ([("a.csv", b"a,b\n1,2\n"), ("copy.csv", b"a,b\n1,2\n")], "두 번"),
        ([(f"f{i}.csv", f"a,b\n{i},2\n".encode()) for i in range(11)], "10개까지"),
    ],
)
def test_files_that_cannot_go_together_are_refused_with_the_reason(files, say):
    with pytest.raises(BundleError, match=say):
        make_bundle(files, BIG)


def test_size_limit_is_the_total_of_all_files(orders, customers):
    a, b = csv(orders), csv(customers)
    make_bundle([("orders.csv", a), ("customers.csv", b)], len(a) + len(b))  # 경계값은 받는다
    with pytest.raises(BundleError, match="합계") as e:
        make_bundle([("orders.csv", a), ("customers.csv", b)], len(a) + len(b) - 1)
    assert "orders.csv" in str(e.value) and "customers.csv" in str(e.value)  # 어느 파일이 얼마인지


def test_memory_limit_is_the_total_of_all_files(monkeypatch, orders, customers):
    monkeypatch.setattr(table_size, "memory_before_reading", lambda body, fmt: table_size.GIB // 3)
    with pytest.raises(BundleError, match="메모리") as e:
        make_bundle([("orders.csv", csv(orders)), ("customers.csv", csv(customers))], BIG)
    assert "orders.csv" in str(e.value)


def test_a_file_that_cannot_be_read_stops_the_bundle_instead_of_being_dropped(orders):
    body = bundle(("orders.csv", orders), ("broken.json", b"{not json"))
    with pytest.raises(TableReadError, match="broken.json"):
        read_table(body, "zip")


def test_upload_takes_several_files_and_answers_with_one_file_id(orders, customers, monkeypatch):
    pytest.importorskip("fastapi")
    import asyncio

    from fastapi import UploadFile

    import api.routes.upload as up

    saved = {}

    class Store:
        def upload_bytes(self, content, name, content_type=None):
            saved[name] = content
            return name

    class DB:
        async def scalar(self, *_):
            return None

        def add(self, row):
            saved["row"] = row

        async def flush(self):
            pass

    monkeypatch.setattr(up, "get_store", lambda: Store())
    files = [
        UploadFile(io.BytesIO(csv(orders)), filename="orders.csv"),
        UploadFile(io.BytesIO(csv(customers)), filename="customers.csv"),
    ]
    out = asyncio.run(up.upload_file(None, DB(), files))
    assert out.filename.endswith(".zip") and len([k for k in saved if k.startswith("uploads/")]) == 1
    body = next(v for k, v in saved.items() if k.startswith("uploads/"))
    df, info = read_table(body, "zip")
    assert info["bundle"] == ["customers.csv", "orders.csv"]  # 올린 순서와 상관없이 이름 순


# --- 합치기 ---------------------------------------------------------------------
def test_files_with_the_same_columns_are_stacked_without_asking(orders):
    jan, feb = orders.iloc[:200], orders.iloc[200:]
    df, info = read_table(bundle(("jan.csv", jan), ("feb.csv", feb)), "zip")
    assert len(df) == N and not info["table_question"]["must"]
    assert parse_combine(info["sheet"]) == {"stack": ["feb.csv", "jan.csv"], "join": []}  # 파일 이름 순
    assert set(df[info["source_column"]]) == {"jan.csv", "feb.csv"}  # 어느 파일에서 왔는지 남는다


def test_train_and_test_files_are_never_stacked_by_themselves(orders):
    train, test = orders.iloc[:300], orders.iloc[300:].drop(columns=["returned"])
    df, info = read_table(bundle(("train.csv", train), ("test.csv", test)), "zip")
    assert info["table_question"]["must"] and len(df) in (300, 100)  # 이어 붙이지 않았다
    df, info = read_table(bundle(("train.csv", train), ("test.csv", test)), "zip", sheet="train.csv")
    [o] = offers(info)
    assert o["kind"] == "stack" and "returned" in o["why"] and "학습용·평가용" in o["why"]
    r = diagnose(df, info, target="returned", pii=find_pii_columns(df))
    q = ask(r, "combine:test.csv")
    assert q["blocking"] and q["answer"] is None and q["for_person"]  # AI 가 대신 정하지 않는다


def test_a_lookup_table_is_joined_only_after_the_person_says_so(orders, customers):
    body = bundle(("orders.csv", orders), ("customers.csv", customers))
    df, info = read_table(body, "zip", sheet="orders.csv")
    [o] = offers(info, "join")
    assert o["key"] == "customer_id" and o["match"] == 1.0 and o["columns"] == ["grade", "age"]
    assert list(df.columns) == list(orders.columns)  # 묻기 전에는 잇지 않는다
    r = diagnose(df, info, target="returned", pii=find_pii_columns(df))
    q = ask(r, "combine:customers.csv")
    assert q["blocking"] and q["for_person"] and "100%" in q["why"] and "customer_id=" in q["why"]
    recipe = recipe_from("orders.csv", info["combine_offers"], {"combine:customers.csv": "join"})
    joined, info2 = read_table(body, "zip", sheet=combine_name(recipe))
    assert len(joined) == N and list(joined["order_id"]) == list(range(1, N + 1))  # 행 수와 순서 그대로
    lookup = customers.set_index("customer_id")["grade"]
    assert (joined["grade"] == orders["customer_id"].map(lookup)).all()  # 짝이 맞다
    assert base_of(info2["sheet"]) == "orders.csv" and "customers.csv" in label_of(info2["sheet"])
    r = diagnose(
        joined, info2, answers={"combine:customers.csv": "join"}, target="returned", pii=find_pii_columns(joined)
    )
    assert ask(r, "combine:customers.csv")["answer"] == "join"
    again, _ = read_table(body, "zip", sheet=combine_name(recipe))
    pd.testing.assert_frame_equal(again, joined)  # 같은 법이면 언제나 같은 표(뒤 단계도 같은 표)


def test_a_coincidental_number_column_is_never_used_as_a_key(customers):
    orders = pd.DataFrame({"order_id": np.arange(1001, 1101), "amount": np.arange(100) * 1.5, "returned": ["no"] * 100})
    df, info = read_table(bundle(("orders.csv", orders), ("customers.csv", customers)), "zip", sheet="orders.csv")
    [o] = offers(info)
    assert (
        o["kind"] == "none" and "이름이 같은 열이 없어" in o["why"]
    )  # order_id 와 customer_id 값이 겹쳐도 잇지 않는다
    r = diagnose(df, info, target="returned", pii=find_pii_columns(df))
    q = ask(r, "combine:customers.csv")
    assert q["blocking"] and "들어가지 않습니다" in q["title"]
    stopped = diagnose(df, info, answers={"combine:customers.csv": "stop"}, target="returned", pii=find_pii_columns(df))
    assert stopped["verdict"]["level"] == "hold" and any("다시 올리" in x for x in stopped["verdict"]["reasons"])
    fine = diagnose(df, info, answers={"combine:customers.csv": "skip"}, target="returned", pii=find_pii_columns(df))
    assert not any("customers.csv" in x for x in fine["verdict"]["reasons"])


def test_keys_are_compared_as_written_so_leading_zeros_do_not_match(orders, customers):
    orders = orders.assign(customer_id=orders["customer_id"].map(lambda v: f"00{v}"))
    df, info = read_table(bundle(("orders.csv", orders), ("customers.csv", customers)), "zip", sheet="orders.csv")
    [o] = offers(info)
    assert o["kind"] == "none" and "형식" in o["why"] and "'00" in o["why"] and "'1001'" in o["why"]


def test_one_customer_with_many_orders_is_not_joined_and_is_told(orders, customers):
    df, info = read_table(bundle(("orders.csv", orders), ("customers.csv", customers)), "zip", sheet="customers.csv")
    [o] = offers(info)
    assert o["kind"] == "child" and "여러" in o["why"] and "1단계에서 하지 않습니다" in o["why"]


def test_keys_repeated_on_both_sides_are_not_joined(orders):
    visits = pd.DataFrame({"customer_id": orders["customer_id"].iloc[:150].to_numpy(), "page": ["home"] * 150})
    df, info = read_table(bundle(("orders.csv", orders), ("visits.csv", visits)), "zip", sheet="orders.csv")
    [o] = offers(info)
    assert o["kind"] == "many" and "불어납니다" in o["why"]


def test_columns_from_a_table_without_dates_are_asked_about_as_possible_leaks(orders, customers):
    body = bundle(("orders.csv", orders), ("customers.csv", customers))
    recipe = {"stack": ["orders.csv"], "join": [{"part": "customers.csv", "key": "customer_id"}]}
    df, info = read_table(body, "zip", sheet=combine_name(recipe))
    assert info["undated_columns"] == {"grade": "customers.csv", "age": "customers.csv"}
    [o] = offers(info, "join")
    assert o["undated"]
    r = diagnose(df, info, answers={"combine:customers.csv": "join"}, target="returned", pii=find_pii_columns(df))
    q = ask(r, "future_cols")
    assert q is not None and q["blocking"] and "날짜가 없는" in q["why"]


def test_same_column_names_get_the_file_name_in_front(orders, customers):
    customers = customers.assign(order_date=["2020-01-01"] * 100)  # 가입일인데 이름이 같다
    body = bundle(("orders.csv", orders), ("customers.csv", customers))
    recipe = {"stack": ["orders.csv"], "join": [{"part": "customers.csv", "key": "customer_id"}]}
    df, info = read_table(body, "zip", sheet=combine_name(recipe))
    assert "customers_order_date" in df.columns and (df["order_date"] == orders["order_date"]).all()


def test_total_rows_in_a_lookup_table_do_not_break_the_join(orders, customers):
    total = pd.DataFrame({"customer_id": ["합계"], "grade": [""], "age": [customers["age"].sum()]})
    customers = pd.concat([customers.astype(object), total], ignore_index=True)
    body = bundle(("orders.csv", orders), ("customers.csv", customers))
    recipe = {"stack": ["orders.csv"], "join": [{"part": "customers.csv", "key": "customer_id"}]}
    df, _ = read_table(body, "zip", sheet=combine_name(recipe))
    assert len(df) == N and df["age"].notna().all()


def test_a_combined_table_with_too_many_columns_is_refused_with_the_reason(orders, rng):
    wide = pd.DataFrame({"customer_id": np.arange(1001, 1101), **{f"x{i}": rng.normal(size=100) for i in range(99)}})
    body = bundle(("orders.csv", orders), ("wide.csv", wide))
    recipe = {"stack": ["orders.csv"], "join": [{"part": "wide.csv", "key": "customer_id"}]}
    with pytest.raises(TableReadError, match="합치면"):
        read_table(body, "zip", sheet=combine_name(recipe))


def test_the_analysis_table_of_later_stages_is_the_combined_one(orders, customers):
    body = bundle(("orders.csv", orders), ("customers.csv", customers))
    recipe = {"stack": ["orders.csv"], "join": [{"part": "customers.csv", "key": "customer_id"}]}
    df, info = read_table(body, "zip", sheet=combine_name(recipe))
    r = diagnose(df, info, answers={"combine:customers.csv": "join"}, target="returned", pii=find_pii_columns(df))
    assert r["plan"]["sheet"] == combine_name(recipe)  # 뒤 단계는 이 이름으로 같은 합친 표를 다시 읽는다
    raw, again = read_table(body, "zip", sheet=r["plan"]["sheet"])
    assert {"grade", "age"} <= set(apply_plan(raw, again, r["plan"]).columns)


def test_recipe_follows_the_answers():
    o = [
        {"part": "c.csv", "kind": "join", "key": "id"},
        {"part": "t.csv", "kind": "stack"},
        {"part": "x.csv", "kind": "none"},
    ]
    assert recipe_from("a.csv", o, {}) == {"stack": ["a.csv"], "join": []}
    assert recipe_from("a.csv", o, {"combine:c.csv": "join", "combine:t.csv": "stack", "combine:x.csv": "skip"}) == {
        "stack": ["a.csv", "t.csv"],
        "join": [{"part": "c.csv", "key": "id"}],
    }
    assert recipe_from("a.csv", o, {"combine:c.csv": "skip"}) == {"stack": ["a.csv"], "join": []}


def test_the_agent_opens_the_combined_table_once_the_person_says_join(orders, customers, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    import agents.data_diagnosis.data_diagnosis_agent as agent_module

    body = bundle(("orders.csv", orders), ("customers.csv", customers))
    monkeypatch.setattr(agent_module, "load_raw_table", lambda state, sheet=None: read_table(body, "zip", sheet=sheet))
    me = SimpleNamespace(_clock=agent_module.Clock())
    answers = {"sheet": "orders.csv", "combine:customers.csv": "join"}
    df, info, _ = asyncio.run(agent_module.DataDiagnosisAgent._open_table(me, SimpleNamespace(), answers, {}, ""))
    assert {"grade", "age"} <= set(df.columns) and base_of(info["sheet"]) == "orders.csv"
    df, info, _ = asyncio.run(
        agent_module.DataDiagnosisAgent._open_table(
            me, SimpleNamespace(), {**answers, "combine:customers.csv": "skip"}, {}, ""
        )
    )
    assert "grade" not in df.columns and info["sheet"] == "orders.csv"


# --- 검토자(verifier)가 찾은 경우 ---------------------------------------------------------
def test_upload_order_does_not_change_the_bundle(orders, customers):
    assert bundle(("orders.csv", orders), ("customers.csv", customers)) == bundle(
        ("customers.csv", customers), ("orders.csv", orders)
    )


def test_rows_with_a_blank_key_count_as_not_matched(orders, customers):
    o = orders.astype(object)
    o.loc[::2, "customer_id"] = None
    df, info = read_table(bundle(("orders.csv", o), ("customers.csv", customers)), "zip", sheet="orders.csv")
    [offer] = offers(info, "join")
    assert offer["match"] == 0.5 and offer["blank_keys"] == N // 2
    r = diagnose(df, info, target="returned", pii=find_pii_columns(df))
    why = ask(r, "combine:customers.csv")["why"]
    assert "50%" in why and f"빈 {N // 2:,}행" in why


def test_two_row_number_columns_are_joined_only_with_a_clear_warning(orders, customers):
    left = orders.drop(columns=["order_id"]).iloc[:100].assign(id=np.arange(1, 101))
    right = customers.drop(columns=["customer_id"]).assign(id=np.arange(1, 101))
    df, info = read_table(bundle(("orders.csv", left), ("customers.csv", right)), "zip", sheet="orders.csv")
    [offer] = offers(info, "join")
    assert offer["serial"]
    r = diagnose(df, info, target="returned", pii=find_pii_columns(df))
    q = ask(r, "combine:customers.csv")
    assert q["blocking"] and q["for_person"] and "행 번호라면" in q["why"]


def test_test_file_with_an_empty_target_column_is_not_stacked_without_asking(orders):
    train, test = orders.iloc[:150], orders.iloc[150:].assign(returned="")
    body = bundle(("train.csv", train), ("test.csv", test))
    df, info = read_table(body, "zip")
    assert info["table_question"]["must"] and len(df) != N
    assert not any(t["kind"] == "joined" for t in info["tables"])  # 이어 붙인 표를 고를 거리로도 내놓지 않는다
    df, info = read_table(body, "zip", sheet="train.csv")
    [o] = offers(info)
    assert o["kind"] == "stack" and not o["same"] and "모두 비어 있습니다" in o["why"]


def test_subtotal_rows_in_a_lookup_table_do_not_make_it_look_repeated(orders, customers):
    sub = pd.DataFrame({"customer_id": ["소계", "소계"], "grade": ["", ""], "age": [1000, 2000]})
    c = pd.concat([customers.iloc[:50].astype(object), sub.iloc[:1], customers.iloc[50:].astype(object), sub.iloc[1:]])
    df, info = read_table(bundle(("orders.csv", orders), ("customers.csv", c)), "zip", sheet="orders.csv")
    [o] = offers(info)
    assert o["kind"] == "join" and o["match"] == 1.0


def test_a_sheet_that_is_not_a_table_is_mentioned_not_dropped(orders, customers):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as w:
        customers.to_excel(w, sheet_name="고객", index=False)
        pd.DataFrame({"메모": ["작성자 확인", "2024년 기준"]}).to_excel(w, sheet_name="메모", index=False)
    body = bundle(("orders.csv", orders), ("customers.xlsx", buf.getvalue()))
    df, info = read_table(body, "zip", sheet="orders.csv")
    r = diagnose(df, info, target="returned", pii=find_pii_columns(df))
    assert any("메모" in f["text"] for f in r["findings"] if f["code"] == "not_tables")


def test_a_total_row_in_the_main_table_does_not_hide_the_row_number_warning(orders, customers):
    left = orders.drop(columns=["order_id"]).iloc[:100].assign(id=np.arange(1, 101)).astype(object)
    left = pd.concat([left, pd.DataFrame({"id": ["합계"], "amount": [left["amount"].sum()]})], ignore_index=True)
    right = customers.drop(columns=["customer_id"]).assign(id=np.arange(1, 101))
    _, info = read_table(bundle(("orders.csv", left), ("customers.csv", right)), "zip", sheet="orders.csv")
    [offer] = offers(info, "join")
    assert offer["serial"]


def test_stacking_that_would_go_over_the_range_lets_the_person_pick_one(monkeypatch, orders):
    monkeypatch.setattr(table_size, "MAX_CELLS", len(orders) * orders.shape[1])  # 둘을 이어 붙이면 넘는다
    df, info = read_table(bundle(("jan.csv", orders.iloc[:200]), ("feb.csv", orders.iloc[200:])), "zip")
    assert info["table_question"]["must"] and len(df) == 200
