"""여러 파일을 함께 올렸을 때 — 1단계 맨 앞에서 합친다. 정답지(경우 목록)."""

from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from ada.security.pii_masking import find_pii_columns
from pipelines.tabular_ml.diagnosis.apply_confirmed_plan import apply_plan
from pipelines.tabular_ml.diagnosis.diagnose_table import diagnose_table
from tools import table_size
from tools.file_bundle import MANIFEST, BundleError, make_bundle
from tools.table_combine import base_of, combine_name, join_one, label_of, offers_for, parse_combine, recipe_from
from tools.table_keys import once_per_key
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
    r = diagnose_table(df, info, target="returned", pii=find_pii_columns(df))
    q = ask(r, "combine:test.csv")
    assert q["blocking"] and q["answer"] is None and q["for_person"]  # AI 가 대신 정하지 않는다


def test_a_lookup_table_is_joined_only_after_the_person_says_so(orders, customers):
    body = bundle(("orders.csv", orders), ("customers.csv", customers))
    df, info = read_table(body, "zip", sheet="orders.csv")
    [o] = offers(info, "join")
    assert o["key"] == "customer_id" and o["match"] == 1.0 and o["columns"] == ["grade", "age"]
    assert list(df.columns) == list(orders.columns)  # 묻기 전에는 잇지 않는다
    r = diagnose_table(df, info, target="returned", pii=find_pii_columns(df))
    q = ask(r, "combine:customers.csv")
    assert q["blocking"] and q["for_person"] and "100%" in q["why"] and "customer_id=" in q["why"]
    recipe = recipe_from("orders.csv", info["combine_offers"], {"combine:customers.csv": "join"})
    joined, info2 = read_table(body, "zip", sheet=combine_name(recipe))
    assert len(joined) == N and list(joined["order_id"]) == list(range(1, N + 1))  # 행 수와 순서 그대로
    lookup = customers.set_index("customer_id")["grade"]
    assert (joined["grade"] == orders["customer_id"].map(lookup)).all()  # 짝이 맞다
    assert base_of(info2["sheet"]) == "orders.csv" and "customers.csv" in label_of(info2["sheet"])
    r = diagnose_table(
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
    r = diagnose_table(df, info, target="returned", pii=find_pii_columns(df))
    q = ask(r, "combine:customers.csv")
    assert q["blocking"] and "들어가지 않습니다" in q["title"]
    stopped = diagnose_table(
        df, info, answers={"combine:customers.csv": "stop"}, target="returned", pii=find_pii_columns(df)
    )
    assert stopped["verdict"]["level"] == "hold" and any("다시 올리" in x for x in stopped["verdict"]["reasons"])
    fine = diagnose_table(
        df, info, answers={"combine:customers.csv": "skip"}, target="returned", pii=find_pii_columns(df)
    )
    assert not any("customers.csv" in x for x in fine["verdict"]["reasons"])


def test_keys_that_lost_their_leading_zeros_are_offered_and_the_reason_is_told(orders, customers):
    orders = orders.assign(customer_id=orders["customer_id"].map(lambda v: f"00{v}"))
    df, info = read_table(bundle(("orders.csv", orders), ("customers.csv", customers)), "zip", sheet="orders.csv")
    [o] = offers(info)
    assert o["kind"] == "join" and o["zeros"]  # 잇자고 제안만 한다. 잇는 것은 사람이 고른다
    assert "region" not in df.columns and df["customer_id"].astype(str).str.startswith("00").all()  # 값은 그대로
    q = ask(diagnose_table(df, info, target="returned"), "combine:customers.csv")
    assert "0 을" in q["why"] or "0을" in q["why"]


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
    r = diagnose_table(df, info, answers={"combine:customers.csv": "join"}, target="returned", pii=find_pii_columns(df))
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
    r = diagnose_table(df, info, answers={"combine:customers.csv": "join"}, target="returned", pii=find_pii_columns(df))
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
    r = diagnose_table(df, info, target="returned", pii=find_pii_columns(df))
    why = ask(r, "combine:customers.csv")["why"]
    assert "50%" in why and f"빈 {N // 2:,}행" in why


def test_two_row_number_columns_are_joined_only_with_a_clear_warning(orders, customers):
    left = orders.drop(columns=["order_id"]).iloc[:100].assign(id=np.arange(1, 101))
    right = customers.drop(columns=["customer_id"]).assign(id=np.arange(1, 101))
    df, info = read_table(bundle(("orders.csv", left), ("customers.csv", right)), "zip", sheet="orders.csv")
    [offer] = offers(info, "join")
    assert offer["serial"]
    r = diagnose_table(df, info, target="returned", pii=find_pii_columns(df))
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
    r = diagnose_table(df, info, target="returned", pii=find_pii_columns(df))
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


# --- 합치지 않고 연결만 · 놓치기 쉬운 이을 열 -------------------------------------------------
@pytest.fixture
def coded(orders, customers):
    """번호가 C1001 처럼 글자로 된 주문과 고객."""
    c = lambda s: "C" + s.astype(str)  # noqa: E731
    return orders.assign(customer_id=c(orders["customer_id"])), customers.assign(
        customer_id=c(customers["customer_id"])
    )


def test_key_with_another_name_is_offered_with_a_warning_and_joined_as_said(coded):
    o, c = coded
    body = bundle(("orders.csv", o), ("customers.csv", c.rename(columns={"customer_id": "고객번호"})))
    df, info = read_table(body, "zip", sheet="orders.csv")
    [offer] = offers(info, "join")
    assert offer["by_values"] and offer["other_key"] == "고객번호"
    q = ask(diagnose_table(df, info, target="returned", pii={}), "combine:customers.csv")
    assert "이름이 다릅니다" in q["why"] and {"join", "link", "skip"} <= {x["value"] for x in q["options"]}
    name = combine_name(recipe_from("orders.csv", [offer], {"combine:customers.csv": "join"}))
    out, _ = read_table(body, "zip", sheet=name)
    truth = o.merge(c, on="customer_id", how="left")
    assert out["grade"].tolist() == truth["grade"].tolist() and len(out) == len(o)


def test_two_columns_together_can_be_the_key(orders, rng):
    o = orders.assign(
        store=rng.choice(["가", "나"], N), order_date=np.repeat(orders["order_date"].head(N // 4), 4).values
    )
    w = o[["order_date", "store"]].drop_duplicates().reset_index(drop=True)
    w["temp"] = [f"t{i}" for i in range(len(w))]
    body = bundle(("orders.csv", o), ("weather.csv", w))
    _, info = read_table(body, "zip", sheet="orders.csv")
    [offer] = offers(info, "join")
    assert offer["key"] == ["order_date", "store"] and offer["match"] == 1
    out, _ = read_table(
        body, "zip", sheet=combine_name(recipe_from("orders.csv", [offer], {"combine:weather.csv": "join"}))
    )
    assert out["temp"].tolist() == o.merge(w, on=["order_date", "store"], how="left")["temp"].tolist()


def test_repeated_records_can_be_linked_without_merging(coded, rng):
    o, _ = coded
    visits = pd.DataFrame({"customer_id": rng.choice(o["customer_id"], 700), "minutes": rng.integers(1, 9, 700)})
    df, info = read_table(bundle(("orders.csv", o), ("visits.csv", visits)), "zip", sheet="orders.csv")
    q = ask(diagnose_table(df, info, target="returned", pii={}), "combine:visits.csv")
    assert [x["value"] for x in q["options"]][:2] == ["link", "skip"] and "customer_id" in q["title"]
    told = diagnose_table(df, info, answers={"combine:visits.csv": "link"}, target="returned", pii={})
    assert any(f["code"] == "linked" for f in told["findings"]) and len(df) == len(o)


def test_a_file_that_only_renamed_a_column_is_stacked(orders):
    col = next(c for c in orders.columns if orders[c].nunique() > 20)
    new = orders.rename(columns={col: "새 이름"})
    df, info = read_table(bundle(("a.csv", orders), ("b.csv", new.tail(100))), "zip")
    assert len(df) == N + 100 and "새 이름" not in df and df[col].notna().all()
    assert info["renamed_to_stack"] == [{"part": "b.csv", "from": "새 이름", "to": col}]


@pytest.mark.parametrize(
    "change",
    [lambda d: d.assign(y=None), lambda d: d.assign(y=[f"메모 {i} 번 {'가' * (i % 7)}" for i in range(len(d))]),
     lambda d: d.assign(y=np.arange(len(d)) * 1e6 + 9e6)],
    ids=["비어 있음", "글", "크기가 다름"],
)  # fmt: skip
def test_a_column_with_other_values_is_not_a_renamed_one(orders, change):
    a = orders.assign(x=np.arange(len(orders)) % 40)
    b = change(orders)
    _, info = read_table(bundle(("a.csv", a), ("b.csv", b)), "zip")
    assert not info.get("stacked") and info["table_question"]["must"]


def test_rows_found_in_both_stacked_files_are_counted(orders):
    fresh = orders.tail(30).assign(order_id=range(N + 1, N + 31))
    df, info = read_table(bundle(("a.csv", orders), ("b.csv", pd.concat([orders.tail(50), fresh]))), "zip")
    assert info["stacked_again"] == 50 and [f["rows"] for f in info["stacked"]] == [N, 80]
    assert len(df) == N + 80  # 겹쳐도 지우지 않는다


@pytest.mark.parametrize("filled_later", [False, True])
def test_a_file_whose_rows_are_all_in_another_is_an_old_copy(orders, filled_later):
    old = orders.head(N // 2)
    if filled_later:  # 먼저 뽑은 파일에는 아직 비어 있던 칸이 있다
        old = old.assign(returned=old["returned"].where(np.arange(len(old)) < len(old) - 20))
    body = bundle(("a_0930.csv", old), ("b.csv", orders))
    df, info = read_table(body, "zip")
    assert len(df) == N and info["sheet"] == "b.csv" and list(info["copies"]) == ["a_0930.csv"]
    assert not [t for t in info["tables"] if t["kind"] == "joined"]
    [o] = info["combine_offers"]
    assert o["copy"] and not o["same"] and ("옛 파일" in o["why"]) == filled_later
    assert "두 번 들어갑니다" in info["table_question"]["why"]


def test_a_file_that_corrects_values_is_not_a_copy(orders):
    fixed = orders.head(60).assign(amount=orders["amount"].head(60) + 5)
    _, info = read_table(bundle(("a.csv", orders), ("b.csv", fixed)), "zip")
    assert not info.get("copies") and info["stacked_rewritten"]


# --- 이름이 다른 표를 가리키는 번호 · 고른 기준 표와 상관없이 -----------------------------------
def factory(rng):
    """제조기록(번호, 통번호) · 판정결과(제조번호) · 통목록(번호) · 상관없는 차림표."""
    made = pd.DataFrame(
        {"번호": range(1, 401), "통번호": rng.integers(1, 21, 400), "원유량": rng.integers(300, 900, 400)}
    )
    judged = pd.DataFrame({"제조번호": rng.permutation(np.arange(1, 401))[:380], "등급": rng.choice(["상", "중"], 380)})
    vats = pd.DataFrame({"번호": range(1, 21), "재질": ["구리", "나무"] * 10})
    meals = pd.DataFrame({"점심": ["국수", "비빔밥"] * 40, "저녁": ["떡국", "볶음밥"] * 40})
    return ("제조기록.csv", made), ("판정결과.csv", judged), ("통목록.csv", vats), ("차림표.csv", meals)


def test_a_number_column_that_names_the_other_file_is_the_key(rng):
    body = bundle(*factory(rng))
    _, info = read_table(body, "zip", sheet="제조기록.csv")
    found = {o["part"]: o for o in offers(info)}
    assert (found["판정결과.csv"]["key"], found["판정결과.csv"]["other_key"]) == ("번호", "제조번호")
    # 두 표에 모두 있는 '번호' 가 아니라 통목록을 가리키는 '통번호' 로 잇는다
    assert (found["통목록.csv"]["key"], found["통목록.csv"]["other_key"]) == ("통번호", "번호")
    assert found["통목록.csv"]["match"] == 1 and not found["통목록.csv"]["serial"]
    assert found["차림표.csv"]["kind"] == "none"


def test_files_reached_through_another_file_are_found_from_any_base(rng):
    body = bundle(*factory(rng))
    _, info = read_table(body, "zip", sheet="판정결과.csv")
    said = {"combine:제조기록.csv": "join"}
    name = combine_name(recipe_from("판정결과.csv", offers(info), said))
    df, info = read_table(body, "zip", sheet=name)
    vats = next(o for o in offers(info) if o["part"] == "통목록.csv")
    assert vats["kind"] == "join" and vats["key"] == "통번호" and len(df) == 380
    _, info = read_table(body, "zip", sheet="통목록.csv")
    made = next(o for o in offers(info) if o["part"] == "제조기록.csv")
    assert (made["kind"], made["key"], made["other_key"]) == ("child", "번호", "통번호")


def test_zipped_files_are_never_dropped_whatever_base_is_picked(rng):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, d in factory(rng):
            z.writestr(name, d.to_csv(index=False))
    for name, _ in factory(rng):
        _, info = read_table(out.getvalue(), "zip", sheet=name)
        assert len(info["combine_offers"]) == 3, name


def test_numbers_that_only_overlap_are_told_but_not_joined(customers):
    orders = pd.DataFrame({"order_id": np.arange(1001, 1101), "amount": np.arange(100) * 1.5})
    _, info = read_table(bundle(("orders.csv", orders), ("customers.csv", customers)), "zip", sheet="orders.csv")
    [o] = offers(info)
    assert o["kind"] == "none" and "번호가 겹칩니다" in o["why"]


# ---------------------------------------------------------------------------
# 번호 몇 개가 두 번 적힌 목록
# ---------------------------------------------------------------------------
def _flights():
    return pd.DataFrame({"비행번호": range(1, 61), "장소번호": [f"L{i % 10:02d}" for i in range(60)]})


def _places(**more):
    base = {"장소번호": [f"L{i:02d}" for i in range(10)] + ["L04"], "높이": [*range(100, 110), 999]}
    return pd.DataFrame({**base, **more})


def test_a_list_with_an_old_line_left_in_is_joined_by_the_later_line():
    places = _places(수정일=["2024-01-15"] * 4 + ["2021-05-20"] + ["2024-01-15"] * 6)
    (o,) = offers_for(_flights(), [("장소.csv", places)])
    assert o["kind"] == "join" and o["twice"]["keys"] == ["L04"] and o["twice"]["by"] == "수정일"
    assert "L04" in o["twice"]["why"] and "999" in o["twice"]["why"]
    recipe = recipe_from("비행.csv", [o], {"combine:장소.csv": "join"})
    assert recipe["join"][0]["once"] is True
    out, done = join_one(_flights(), places, o["key"], "장소.csv", lambda df: [], once=True)
    assert len(out) == 60 and set(out.loc[out["장소번호"] == "L04", "높이"]) == {999}
    with pytest.raises(ValueError, match="겹쳐"):  # 한 줄만 본다고 정하지 않았으면 지금처럼 멈춘다
        join_one(_flights(), places, o["key"], "장소.csv", lambda df: [])


def test_a_list_whose_repeated_lines_cannot_be_told_apart_is_not_joined():
    (o,) = offers_for(_flights(), [("장소.csv", _places())])
    assert o["kind"] == "many" and "L04" in o["why"] and "999" in o["why"]
    tie = _places(수정일=["2024-01-15"] * 11)
    assert offers_for(_flights(), [("장소.csv", tie)])[0]["kind"] == "many"
    days = ["2024-01-15"] * 4 + ["2021-05-20"] + ["2024-01-15"] * 6
    clash = _places(수정일=days, 확인일=["2020-01-01"] * 4 + ["2024-02-02"] + ["2020-01-01"] * 6)
    assert offers_for(_flights(), [("장소.csv", clash)])[0]["kind"] == "many"  # 날짜마다 다른 줄을 가리킨다


def test_the_very_same_line_written_twice_does_not_stop_the_join():
    places = _places()
    places.loc[10, "높이"] = 104
    (o,) = offers_for(_flights(), [("장소.csv", places)])
    assert o["kind"] == "join" and o["twice"]["by"] is None
    out, _ = join_one(_flights(), places, o["key"], "장소.csv", lambda df: [], once=True)
    assert len(out) == 60 and out["높이"].notna().all()


def test_many_records_of_one_thing_are_not_taken_for_a_list():
    log = pd.DataFrame(
        {"장소번호": [f"L{i % 10:02d}" for i in range(30)], "점검일": pd.date_range("2024-01-01", periods=30)}
    )
    assert offers_for(_flights(), [("점검.csv", log)])[0]["kind"] == "many"


# ---------------------------------------------------------------------------
# 기간마다 한 줄인 표 · 적는 형식만 다른 번호 · 세 열로 정해지는 표
# ---------------------------------------------------------------------------
def _sales(n=300):
    rng = np.random.default_rng(3)
    day = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 180, n), unit="D")
    return pd.DataFrame({"판매번호": range(n), "판매일": day.strftime("%Y-%m-%d"), "품목": rng.choice(["가", "나"], n)})


def _prices(**more):
    base = {
        "품목": ["나", "가", "가", "나"],
        "시작일": ["2025-03-01", "2025-01-01", "2025-04-15", "2025-01-01"],
        "끝일": ["2025-12-31", "2025-04-14", None, "2025-02-28"],
        "단가": [400, 100, 200, 300],
    }
    return pd.DataFrame({**base, **more})


def _right_price(row, prices):
    for _, p in prices[prices["품목"] == row["품목"]].iterrows():
        if p["시작일"] <= row["판매일"][:10] and (p["끝일"] is None or row["판매일"][:10] <= p["끝일"]):
            return p["단가"]
    return None


@pytest.mark.parametrize("hour", ["", " 17:30"])
def test_a_price_list_with_periods_is_joined_by_the_date(hour):
    sales, prices = _sales(), _prices()
    sales["판매일"] += hour  # 끝나는 날 오후에 판 것도 그 기간이다
    (o,) = offers_for(sales, [("단가.csv", prices)])
    assert o["kind"] == "join" and o["period"] == {"start": "시작일", "end": "끝일", "date": "판매일"}
    assert o["match"] == 1.0 and o["columns"] == ["단가"]
    recipe = recipe_from("판매.csv", [o], {"combine:단가.csv": "join"})
    out, done = join_one(sales, prices, o["key"], "단가.csv", lambda df: [], period=recipe["join"][0]["period"])
    assert len(out) == len(sales) and done["match"] == 1.0
    assert list(out["단가"]) == [_right_price(r, prices) for _, r in sales.iterrows()]


def test_a_date_outside_every_period_gets_no_line():
    sales = _sales()
    prices = _prices(끝일=["2025-12-31", "2025-03-31", None, "2025-02-28"])  # 4월 1~14일에는 '가' 의 단가가 없다
    (o,) = offers_for(sales, [("단가.csv", prices)])
    out, _ = join_one(sales, prices, o["key"], "단가.csv", lambda df: [], period=o["period"])
    hole = (sales["품목"] == "가") & sales["판매일"].between("2025-04-01", "2025-04-14")
    assert hole.any() and (out["단가"].isna() == hole).all()


def test_overlapping_periods_and_piled_up_records_are_not_joined():
    crossed = _prices(끝일=["2025-12-31", "2025-05-31", "2025-12-31", "2025-02-28"])  # '가' 의 두 기간이 겹친다
    assert offers_for(_sales(), [("단가.csv", crossed)])[0]["kind"] == "many"
    visits = pd.DataFrame(
        {"품목": ["가", "나"] * 20, "점검일": pd.date_range("2025-02-01", periods=40).strftime("%Y-%m-%d")}
    )
    assert offers_for(_sales(), [("점검.csv", visits)])[0]["kind"] == "many"  # 앞선 점검이 없는 판매가 많다


def test_numbers_written_in_another_form_are_matched_as_they_mean():
    base = pd.DataFrame({"기계": [f"W-{i % 9 + 1:02d}" for i in range(90)], "값": range(90)})
    machines = pd.DataFrame({"기계": [f"w{i:02d}" for i in range(1, 10)], "산해": range(2010, 2019)})
    (o,) = offers_for(base, [("기계.csv", machines)])
    assert o["kind"] == "join" and o["match"] == 1.0
    recipe = recipe_from("기록.csv", [o], {"combine:기계.csv": "join"})
    out, _ = join_one(base, machines, o["key"], "기계.csv", lambda df: [], zeros=recipe["join"][0]["zeros"])
    assert list(out["산해"]) == [2010 + i % 9 for i in range(90)] and out["기계"].equals(base["기계"])
    mixed = pd.DataFrame(
        {"기계": ["a-1", "a1", *[f"b{i}" for i in range(8)]], "산해": range(10)}
    )  # 서로 다른 두 번호가 같아진다
    assert offers_for(base.assign(기계="A-1"), [("기계.csv", mixed)])[0]["kind"] != "join"


def test_three_columns_together_can_name_one_line():
    grid = pd.MultiIndex.from_product(
        [["서울", "부산"], [2023, 2024], ["봄", "가을"]], names=["지점", "해", "철"]
    ).to_frame(index=False)
    plan = grid.assign(목표=range(100, 108))
    base = grid.loc[np.random.default_rng(0).integers(0, 8, 200)].reset_index(drop=True).assign(매출=range(200))
    (o,) = offers_for(base, [("목표.csv", plan)])
    assert o["kind"] == "join" and sorted(o["key"]) == sorted(["지점", "해", "철"]) and o["match"] == 1.0


def _orders(n=600):
    r = np.random.default_rng(5)
    return pd.DataFrame(
        {"order_id": range(1, n + 1), "customer_id": r.integers(1, 201, n), "won": r.integers(1, 90, n)}
    )


def test_a_review_number_is_not_the_customer_it_is_about():
    r = np.random.default_rng(6)
    reviews = pd.DataFrame({"id": range(1, 201), "customer_id": r.permutation(200) + 1, "stars": r.integers(1, 6, 200)})
    [one] = offers_for(_orders(), [("customer_reviews.csv", reviews)], base_name="orders.csv")
    assert (one["key"], one["other_key"]) == ("customer_id", "customer_id")
    items = pd.DataFrame(
        {"id": range(1, 1201), "order_id": np.repeat(range(1, 601), 2), "item": r.integers(1, 9, 1200)}
    )
    [one] = offers_for(_orders(), [("order_items.csv", items)], base_name="orders.csv")
    assert one["kind"] != "join" and one["key"] == "order_id"


def test_a_list_named_after_something_else_is_doubted():
    r = np.random.default_rng(6)
    reviews = pd.DataFrame({"id": range(1, 201), "cust": r.permutation(200) + 1, "stars": r.integers(1, 6, 200)})
    [one] = offers_for(_orders(), [("customer_reviews.csv", reviews)], base_name="orders.csv")
    assert one["kind"] != "join" or one["loose"]
    people = pd.DataFrame({"id": range(1, 201), "city": r.integers(1, 6, 200)})
    [one] = offers_for(_orders(), [("customers.csv", people)], base_name="orders.csv")
    assert one["kind"] == "join" and not one["loose"]


@pytest.mark.parametrize("number", [True, False])
def test_two_people_with_one_name_are_not_one_person(number):
    r = np.random.default_rng(8)
    staff = pd.DataFrame(
        {
            "직원번호": [f"E{i:03d}" for i in range(40)],
            "이름": [*(f"사람{i}" for i in range(38)), "사람0", "사람1"],
            "입사일": pd.date_range("2015-01-01", periods=40, freq="40D").astype(str),
            "부서": r.integers(1, 9, 40),
        }
    )
    sold = staff.iloc[r.integers(0, 40, 600)][["이름", "직원번호"]].reset_index(drop=True)
    sold = sold.assign(금액=r.integers(1, 99, 600))
    sold = sold if number else sold.drop(columns="직원번호")
    [one] = offers_for(sold, [("staff.csv", staff)], base_name="sales.csv")
    assert (one["kind"], one["key"]) == ("join", "직원번호") if number else one["kind"] != "join"


def test_birthday_does_not_say_which_line_is_later():
    who = pd.DataFrame(
        {
            "회원": [*(f"회원{i}" for i in range(30)), "회원0"],
            "생년월일": pd.date_range("1980-01-01", periods=31, freq="90D").astype(str),
            "등급": [*("가나다" * 10), "다"],
        }
    )
    assert once_per_key(who, "회원") is None


def test_day_a_list_was_edited_is_not_the_day_of_the_row():
    r = np.random.default_rng(9)
    n = 500
    base = pd.DataFrame(
        {
            "비행일": (pd.Timestamp("2025-01-01") + pd.to_timedelta(np.arange(n) // 2, unit="D")).astype(str),
            "장소번호": [f"L{i:02d}" for i in r.integers(0, 20, n)],
            "바람": r.normal(3, 1, n).round(1),
            "취소": r.choice(["Y", "N"], n),
        }
    )
    places = pd.DataFrame(
        {
            "장소번호": [f"L{i:02d}" for i in range(20)],
            "목록수정일": pd.date_range("2021-01-01", periods=20, freq="30D").astype(str),
            "높이": r.integers(5, 300, 20),
        }
    )
    recipe = {"stack": ["비행.csv"], "join": [{"part": "장소.csv", "key": "장소번호"}]}
    df, info = read_table(bundle(("비행.csv", base), ("장소.csv", places)), "zip", sheet=combine_name(recipe))
    assert "목록수정일" in df
    d = diagnose_table(df, info, target="취소", ask_when=True)
    assert d["plan"]["time_column"] == "비행일" and ask(d, "row_date") is None


def test_the_example_of_a_join_never_shows_a_persons_name():
    """개인정보를 가리는 단계보다 먼저 묻는 질문이다. 보기에 손님 이름이 나오면 안 된다."""
    names = ["김도원", "이서연", "박지훈", "최민서", "정하윤", "강지우", "조은서", "윤도현", "장수빈", "임채원"] * 4
    base = pd.DataFrame({"고객번호": [f"C{i % 40:03d}" for i in range(400)], "금액": range(400)})
    people = pd.DataFrame({"고객번호": [f"C{i:03d}" for i in range(40)], "고객이름": names})
    people = people.assign(전화번호=[f"010-{1000 + i}-{5678 - i}" for i in range(40)], 등급=["가", "나"] * 20)
    [o] = offers_for(base, [("고객.csv", people)])
    assert "등급=" in str(o["sample"]) and "김도원" not in str(o) and "010-" not in str(o)
    [o] = offers_for(base, [("고객.csv", people[["고객번호", "고객이름"]])])
    assert o["sample"] == []
