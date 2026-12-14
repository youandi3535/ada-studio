"""tools.file_store — 로컬 파일 저장소 단위 테스트."""

from __future__ import annotations

import pytest

from tools.file_store import LocalFileStore, StoreNotConfiguredError


@pytest.fixture
def store(tmp_path):
    return LocalFileStore(str(tmp_path / "store"))


def test_roundtrip_returns_relative_key(store):
    key = store.upload_bytes(b"a,b\n1,2\n", "uploads/f1/data.csv")
    assert key == "uploads/f1/data.csv"
    assert store.download_bytes(key) == b"a,b\n1,2\n"
    assert store.object_exists(key)
    assert list(store.load_dataframe(key, fmt="csv").columns) == ["a", "b"]


def test_old_s3_path_is_read_as_key(store):
    store.upload_bytes(b"x", "outputs/OUT-01/j/x.pptx")
    assert store.download_bytes("s3://old-bucket/outputs/OUT-01/j/x.pptx") == b"x"


@pytest.mark.parametrize("bad", ["../escape.txt", "uploads/../../escape.txt", "/", ""])
def test_keys_outside_root_are_rejected(store, bad):
    with pytest.raises(ValueError):
        store.upload_bytes(b"x", bad)
    assert not store.object_exists(bad)


def test_list_objects_skips_temp_files(store):
    store.upload_bytes(b"1", "eda/j/a.png")
    (store.root / "eda" / "j" / ".tmp-half.png").write_bytes(b"partial")
    assert store.list_objects("eda/j/") == ["eda/j/a.png"]
    assert store.list_objects("nothing/") == []


def test_stats_counts_top_level_folders(store):
    store.upload_bytes(b"12", "uploads/a/x.csv")
    store.upload_bytes(b"345", "models/j/m.joblib")
    assert store.stats() == {"uploads": {"files": 1, "bytes": 2}, "models": {"files": 1, "bytes": 3}}


def test_missing_store_dir_raises(monkeypatch):
    monkeypatch.delenv("ADA_STORE_DIR", raising=False)
    with pytest.raises(StoreNotConfiguredError):
        LocalFileStore()
