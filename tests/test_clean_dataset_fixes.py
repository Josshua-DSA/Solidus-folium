import datetime as dt
import gzip
import json
import math
import pathlib

import polars as pl
import pytest

from scripts import build_clean_folium_datasets as bcfd


def _write_gz_json(path: pathlib.Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as f:
        f.write(json.dumps(payload).encode("utf-8"))


def _patch_roots(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    raw_root = tmp_path / "raw"
    univ_root = tmp_path / "universes"
    clean_root = tmp_path / "clean_parquet"
    raw_root.mkdir(parents=True, exist_ok=True)
    univ_root.mkdir(parents=True, exist_ok=True)
    clean_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(bcfd, "RAW_ROOT", raw_root)
    monkeypatch.setattr(bcfd, "UNIVERSE_ROOT", univ_root)
    monkeypatch.setattr(bcfd, "CLEAN_ROOT", clean_root)
    return raw_root, univ_root, clean_root


def test_us_candles_filter_usd_only(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw_root, univ_root, clean_root = _patch_roots(monkeypatch, tmp_path)

    (univ_root / "us_sp500_and_ipo.json").write_text(json.dumps([]), encoding="utf-8")
    (univ_root / "sp500_historical_exited.json").write_text(
        json.dumps([{"symbol": "AAA"}, {"symbol": "BBB"}, {"symbol": "CCC"}]),
        encoding="utf-8",
    )

    _write_gz_json(
        raw_root / "sp500_exited" / "candles" / "AAA.json.gz",
        [
            {"date": "2025-01-02", "open": 10.0, "high": 11.0, "low": 9.5, "close": 10.5, "adjusted_close": 10.5, "volume": 1000, "currency": "USD"},
            {"date": "2025-01-03", "open": 10.5, "high": 11.5, "low": 10.0, "close": 11.0, "adjusted_close": 11.0, "volume": 1200, "currency": "USD"},
        ],
    )
    _write_gz_json(
        raw_root / "sp500_exited" / "candles" / "BBB.json.gz",
        [
            {"date": "2025-01-02", "open": 20.0, "high": 21.0, "low": 19.5, "close": 20.5, "adjusted_close": 20.5, "volume": 500, "currency": "EUR"},
        ],
    )
    _write_gz_json(
        raw_root / "sp500_exited" / "candles" / "CCC.json.gz",
        [
            {"date": "2025-01-02", "open": 30.0, "high": 31.0, "low": 29.5, "close": 30.5, "adjusted_close": 30.5, "volume": 500, "currency": None},
        ],
    )

    clean_df, stats = bcfd.build_us_candles()
    assert stats["symbols"] == 1
    assert stats["sp500_exited_symbols"] == 1
    assert clean_df["symbol"].unique().to_list() == ["AAA"]
    assert clean_df["currency"].unique().to_list() == ["USD"]
    assert clean_df["currency"].null_count() == 0

    report = bcfd.verify_and_audit({"us_sp500_candles_clean.parquet": stats})
    assert report["all_assertions_passed"] is True
    names = {a["name"] for a in report["assertions"]}
    assert "us_sp500_candles_clean.parquet:usd_only" in names


def test_ksei_normalizes_indr_and_kopi_to_idr(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw_root, _, clean_root = _patch_roots(monkeypatch, tmp_path)

    for sym, cur in (("BBCA.JK", "INDR"), ("KOPI.JK", "KOPI"), ("TLKM.JK", ""), ("ASII.JK", "IDR")):
        _write_gz_json(
            raw_root / "idx500" / "ksei_investor_types" / f"{sym}.json.gz",
            [{"date": "2025-01-31", "securities": 1000.0, "local_individual": 400.0, "foreign_other": 600.0}],
        )
        _write_gz_json(
            raw_root / "idx500" / "ksei_securities" / f"{sym}.json.gz",
            [{"date": "2025-01-31", "currency": cur, "closing_price": 5000.0}],
        )

    stats = bcfd.build_idx_ksei_pit()
    assert stats["rows"] == 4
    df = pl.read_parquet(clean_root / "idx_ksei_pit.parquet")
    assert df["currency"].unique().to_list() == ["IDR"]
    assert df["currency"].null_count() == 0

    report = bcfd.verify_and_audit({"idx_ksei_pit.parquet": stats})
    assert report["all_assertions_passed"] is True
    names = {a["name"] for a in report["assertions"]}
    assert "idx_ksei_pit.parquet:idr_only" in names


def test_ksei_raises_on_unknown_currency(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw_root, _, _ = _patch_roots(monkeypatch, tmp_path)

    _write_gz_json(
        raw_root / "idx500" / "ksei_investor_types" / "ZZZZ.JK.json.gz",
        [{"date": "2025-01-31", "securities": 1000.0, "local_individual": 400.0, "foreign_other": 600.0}],
    )
    _write_gz_json(
        raw_root / "idx500" / "ksei_securities" / "ZZZZ.JK.json.gz",
        [{"date": "2025-01-31", "currency": "USD", "closing_price": 5000.0}],
    )

    with pytest.raises(ValueError, match="USD"):
        bcfd.build_idx_ksei_pit()


def test_commodities_per_row_cadence_lag_and_returns(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw_root, _, clean_root = _patch_roots(monkeypatch, tmp_path)

    series = [
        {"date": "2024-01-31", "price": 100.0, "unit": "USD/oz", "currency": "USD"},
        {"date": "2024-03-01", "price": 110.0, "unit": "USD/oz", "currency": "USD"},  # gap 30d -> low_freq
        {"date": "2024-03-31", "price": 120.0, "unit": "USD/oz", "currency": "USD"},  # gap 30d -> low_freq
        {"date": "2025-01-07", "price": 130.0, "unit": "USD/oz", "currency": "USD"},  # gap 282d -> low_freq
        {"date": "2025-01-14", "price": 135.0, "unit": "USD/oz", "currency": "USD"},  # gap 7d -> low_freq
        {"date": "2026-01-02", "price": 140.0, "unit": "USD/oz", "currency": "USD"},  # gap 353d -> low_freq
        {"date": "2026-01-05", "price": 145.0, "unit": "USD/oz", "currency": "USD"},  # gap 3d -> daily, prev low_freq -> log_ret_1p null
        {"date": "2026-01-06", "price": 150.0, "unit": "USD/oz", "currency": "USD"},  # gap 1d -> daily, prev daily -> log_ret_1p populated
        {"date": "2026-01-10", "price": 155.0, "unit": "USD/oz", "currency": "USD"},  # gap 4d -> daily, prev daily -> log_ret_1p populated
    ]
    _write_gz_json(raw_root / "macro" / "commodity_hist" / "XAU.json.gz", series)

    stats = bcfd.build_commodities()
    assert stats["rows"] == len(series)

    df = pl.read_parquet(clean_root / "commodities_clean.parquet").sort("date")
    assert "gap_days" in df.columns
    assert "row_freq" in df.columns
    assert "log_ret_obs" in df.columns
    assert "log_ret_1p" in df.columns

    rows = {r["date"]: r for r in df.to_dicts()}

    # Row 0 uses next row's gap (30d) -> low_freq
    assert rows[dt.date(2024, 1, 31)]["gap_days"] == 30
    assert rows[dt.date(2024, 1, 31)]["row_freq"] == "low_freq"
    assert rows[dt.date(2024, 1, 31)]["avail_date"] == dt.date(2024, 1, 31) + dt.timedelta(days=35)
    assert rows[dt.date(2024, 1, 31)]["log_ret_obs"] is None
    assert rows[dt.date(2024, 1, 31)]["log_ret_1p"] is None

    # Weekly gap (7d) -> low_freq + 35d lag, log_ret_1p null, log_ret_obs populated
    assert rows[dt.date(2025, 1, 14)]["gap_days"] == 7
    assert rows[dt.date(2025, 1, 14)]["row_freq"] == "low_freq"
    assert rows[dt.date(2025, 1, 14)]["avail_date"] == dt.date(2025, 1, 14) + dt.timedelta(days=35)
    assert rows[dt.date(2025, 1, 14)]["log_ret_1p"] is None
    assert math.isclose(rows[dt.date(2025, 1, 14)]["log_ret_obs"], math.log(135.0 / 130.0))

    # Transition to daily: 2026-01-05 (gap 3d, prev was low_freq) -> daily + 1d lag, log_ret_1p still None
    assert rows[dt.date(2026, 1, 5)]["gap_days"] == 3
    assert rows[dt.date(2026, 1, 5)]["row_freq"] == "daily"
    assert rows[dt.date(2026, 1, 5)]["avail_date"] == dt.date(2026, 1, 5) + dt.timedelta(days=1)
    assert rows[dt.date(2026, 1, 5)]["log_ret_1p"] is None
    assert math.isclose(rows[dt.date(2026, 1, 5)]["log_ret_obs"], math.log(145.0 / 140.0))

    # Consecutive daily bars: 1d and 4d gaps -> daily + 1d lag, log_ret_1p populated
    assert rows[dt.date(2026, 1, 6)]["gap_days"] == 1
    assert rows[dt.date(2026, 1, 6)]["row_freq"] == "daily"
    assert rows[dt.date(2026, 1, 6)]["avail_date"] == dt.date(2026, 1, 6) + dt.timedelta(days=1)
    assert math.isclose(rows[dt.date(2026, 1, 6)]["log_ret_1p"], math.log(150.0 / 145.0))

    assert rows[dt.date(2026, 1, 10)]["gap_days"] == 4
    assert rows[dt.date(2026, 1, 10)]["row_freq"] == "daily"
    assert rows[dt.date(2026, 1, 10)]["avail_date"] == dt.date(2026, 1, 10) + dt.timedelta(days=1)
    assert math.isclose(rows[dt.date(2026, 1, 10)]["log_ret_1p"], math.log(155.0 / 150.0))

    report = bcfd.verify_and_audit({"commodities_clean.parquet": stats})
    assert report["all_assertions_passed"] is True
    names = {a["name"] for a in report["assertions"]}
    assert "commodities_clean.parquet:no_cross_cadence_ret" in names
