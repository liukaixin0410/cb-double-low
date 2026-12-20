"""PIT 契约与数据仓库的单元测试。"""
from __future__ import annotations

import pandas as pd
import pytest

from cbquant.data import schema
from cbquant.data.store import ParquetStore


def _base_frame(**overrides) -> pd.DataFrame:
    data = {
        "cb_code": ["110001", "110001"],
        "trade_date": [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")],
        "open": [100.0, 101.0],
        "high": [101.0, 102.0],
        "low": [99.0, 100.0],
        "close": [100.5, 101.5],
        "volume": [1000.0, 1100.0],
        "amount": [1.0e7, 1.1e7],
        "pct_chg": [0.5, 1.0],
        "turnover": [1.0, 1.1],
        "effective_date": [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")],
        "available_date": [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")],
        "ingest_time": [pd.Timestamp("2026-12-20")] * 2,
        "data_version": ["v1"] * 2,
        "source": ["test"] * 2,
        "completeness_flag": ["ok", "ok"],
    }
    data.update(overrides)
    return pd.DataFrame(data)


def test_validate_requires_pit_columns():
    df = _base_frame().drop(columns=["available_date"])
    with pytest.raises(schema.SchemaError):
        schema.validate("cb_daily", df)


def test_validate_rejects_future_available_before_effective():
    df = _base_frame(available_date=[pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-03")])
    with pytest.raises(schema.SchemaError):
        schema.validate("cb_daily", df)


def test_validate_rejects_empty_table():
    with pytest.raises(schema.SchemaError):
        schema.validate("cb_daily", _base_frame().iloc[0:0])


def test_validate_rejects_duplicate_primary_key():
    df = _base_frame()
    df.loc[1, "trade_date"] = df.loc[0, "trade_date"]
    with pytest.raises(schema.SchemaError):
        schema.validate("cb_daily", df)


def test_validate_marks_partial_when_required_field_missing():
    # volume 允许为空，close 不允许
    df = _base_frame(close=[100.5, None])
    out = schema.validate("cb_daily", df)
    assert out["completeness_flag"].tolist() == ["ok", "partial"]


def test_store_as_of_filters_future_rows(tmp_path):
    store = ParquetStore(parquet_dir=tmp_path / "pq", manifest_path=tmp_path / "manifest.json")
    df = _base_frame()
    # 第二行数据在 1 月 5 日才可获得
    df["available_date"] = [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-05")]
    store.write("cb_daily", df)

    got = store.as_of("cb_daily", "2020-01-03")
    assert len(got) == 1
    assert got.iloc[0]["trade_date"] == pd.Timestamp("2020-01-02")

    got_all = store.as_of("cb_daily", "2020-01-06")
    assert len(got_all) == 2


def test_event_allows_early_announcement():
    """事件表：公告日可以早于事件生效日（如提前公告强赎），不应报错。"""
    df = pd.DataFrame(
        {
            "cb_code": ["110001"],
            "event_type": ["call_announce"],
            "announce_date": [pd.Timestamp("2021-01-05")],
            "event_date": [pd.Timestamp("2021-02-01")],
            "detail": ["提前赎回公告"],
            "effective_date": [pd.Timestamp("2021-02-01")],
            "available_date": [pd.Timestamp("2021-01-05")],
            "ingest_time": [pd.Timestamp("2026-12-20")],
            "data_version": ["v1"],
            "source": ["test"],
            "completeness_flag": ["ok"],
        }
    )
    out = schema.validate("cb_event", df)
    assert len(out) == 1 and out.iloc[0]["available_date"] < out.iloc[0]["effective_date"]


def test_store_rejects_empty_overwrite(tmp_path):
    store = ParquetStore(parquet_dir=tmp_path / "pq", manifest_path=tmp_path / "manifest.json")
    store.write("cb_daily", _base_frame())
    with pytest.raises(schema.SchemaError):
        store.write("cb_daily", _base_frame().iloc[0:0])
    # 旧数据仍在
    assert len(store.read("cb_daily")) == 2
