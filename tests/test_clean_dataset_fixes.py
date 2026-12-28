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


def test_pit_builders_drop_future_avail_date_after_window_math(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw_root, _, clean_root = _patch_roots(monkeypatch, tmp_path)

    # 1. Commodities: 2026-12-24 -> 2026-12-25 (kept) -> 2026-12-28 (avail 2026-12-29 -> dropped)
    _write_gz_json(
        raw_root / "macro" / "commodity_hist" / "WTI.json.gz",
        [
            {"date": "2026-12-24", "price": 70.0, "unit": "USD/bbl", "currency": "USD"},
            {"date": "2026-12-25", "price": 71.0, "unit": "USD/bbl", "currency": "USD"},
            {"date": "2026-12-28", "price": 72.0, "unit": "USD/bbl", "currency": "USD"},
        ],
    )
    com_stats = bcfd.build_commodities()
    com_df = pl.read_parquet(clean_root / "commodities_clean.parquet").sort("date")
    assert com_stats["rows"] == 2
    assert com_df["date"].to_list() == [dt.date(2026, 12, 24), dt.date(2026, 12, 25)]
    assert com_df["avail_date"].max() <= bcfd.AUDIT_CUTOFF_DATE
    assert math.isclose(com_df["log_ret_1p"][1], math.log(71.0 / 70.0))

    # 2. FX USD/IDR: 2026-12-25 kept, 2026-12-28 dropped
    _write_gz_json(
        raw_root / "shard_news_msci_energy" / "macro_cb_fx_id" / "USD.json.gz",
        [
            {"date": "2026-12-24", "rate": 16000.0, "kind": "mid"},
            {"date": "2026-12-25", "rate": 16100.0, "kind": "mid"},
            {"date": "2026-12-28", "rate": 16200.0, "kind": "mid"},
        ],
    )
    fx_df, fx_stats = bcfd.build_fx_usdidr()
    assert fx_stats["rows"] == 2
    assert fx_df["avail_date"].max() <= bcfd.AUDIT_CUTOFF_DATE

    # 3. IDX KSEI: 2026-12-22 (+7d = 2026-12-29) dropped, 2026-11-30 (+7d = 2026-12-07) kept
    _write_gz_json(
        raw_root / "idx500" / "ksei_investor_types" / "BBCA.JK.json.gz",
        [
            {"date": "2026-11-30", "securities": 1000.0, "local_individual": 400.0, "foreign_other": 600.0},
            {"date": "2026-12-22", "securities": 1000.0, "local_individual": 390.0, "foreign_other": 610.0},
        ],
    )
    ksei_stats = bcfd.build_idx_ksei_pit()
    assert ksei_stats["rows"] == 1
    ksei_df = pl.read_parquet(clean_root / "idx_ksei_pit.parquet")
    assert ksei_df["avail_date"].max() <= bcfd.AUDIT_CUTOFF_DATE

    # 4. Risk factors & US long history macro
    _write_gz_json(
        raw_root / "macro" / "risk_factor_returns" / "rf.json.gz",
        {"factors": [{"id": "MKT", "returns": [{"date": "2026-12-25", "value": 0.01}, {"date": "2026-12-28", "value": 0.02}]}]},
    )
    rf_stats = bcfd.build_risk_factors()
    assert rf_stats["rows"] == 1
    assert pl.read_parquet(clean_root / "risk_factor_returns_clean.parquet")["avail_date"].max() <= bcfd.AUDIT_CUTOFF_DATE

    _write_gz_json(
        raw_root / "shard_news_msci_energy" / "macro_us_long_history" / "CPI.json.gz",
        [
            {"date": "2026-10-01", "series": "CPI", "value": 300.0},
            {"date": "2026-12-01", "series": "CPI", "value": 301.0},  # monthly +45d > 2026-12-28
        ],
    )
    lh_stats = bcfd.build_us_long_history_macro()
    assert lh_stats["rows"] == 1
    assert pl.read_parquet(clean_root / "us_long_history_macro_clean.parquet")["avail_date"].max() <= bcfd.AUDIT_CUTOFF_DATE

    # 5. PIHPS food index: 2026-12-25 kept, 2026-12-28 (+1d = 2026-12-29) dropped
    _write_gz_json(
        raw_root / "macro" / "id_food_prices" / "rice.json.gz",
        [
            {"date": "2026-12-25", "price_type": "all", "commodity": "Beras", "price_idr": 15000.0},
            {"date": "2026-12-28", "price_type": "all", "commodity": "Beras", "price_idr": 15200.0},
        ],
    )
    pihps_stats = bcfd.build_pihps_food_index()
    assert pihps_stats["rows"] == 1
    assert pl.read_parquet(clean_root / "pihps_food_index_clean.parquet")["avail_date"].max() <= bcfd.AUDIT_CUTOFF_DATE

    # 6. ETF daily (idx_avail_date = +1d) & ETF flows (idx_avail_date = +2d)
    _write_gz_json(
        raw_root / "shard_macro_etf_fx" / "etf_candles" / "SPY.json.gz",
        [
            {"date": "2026-12-25", "open": 500.0, "high": 505.0, "low": 499.0, "close": 504.0, "adjusted_close": 504.0, "volume": 1000, "currency": "USD"},
            {"date": "2026-12-28", "open": 504.0, "high": 506.0, "low": 503.0, "close": 505.0, "adjusted_close": 505.0, "volume": 1000, "currency": "USD"},
        ],
    )
    _write_gz_json(
        raw_root / "shard_macro_etf_fx" / "etf_flows_daily" / "SPY.json.gz",
        [
            {"date": f"2026-12-{day:02d}", "nav": 500.0, "shares": 100.0, "assets": 50000.0, "flow": 1000.0}
            for day in range(15, 29)
        ],
    )
    etf_stats = bcfd.build_etf_tables()
    etf_daily = pl.read_parquet(clean_root / "etf_daily_clean.parquet")
    etf_flows = pl.read_parquet(clean_root / "etf_flows_clean.parquet")
    assert etf_stats["etf_daily_clean.parquet"]["rows"] == 1
    assert etf_daily["idx_avail_date"].max() <= bcfd.AUDIT_CUTOFF_DATE
    assert etf_flows["idx_avail_date"].max() <= bcfd.AUDIT_CUTOFF_DATE
    assert etf_flows["date"].max() == dt.date(2026, 12, 26)

    report = bcfd.verify_and_audit({
        "commodities_clean.parquet": com_stats,
        "macro_fx_usdidr_clean.parquet": fx_stats,
        "idx_ksei_pit.parquet": ksei_stats,
        "risk_factor_returns_clean.parquet": rf_stats,
        "us_long_history_macro_clean.parquet": lh_stats,
        "pihps_food_index_clean.parquet": pihps_stats,
        **etf_stats,
    })
    assert report["all_assertions_passed"] is True
    names = {a["name"] for a in report["assertions"]}
    for expected in (
        "commodities_clean.parquet:no_future_avail_date",
        "macro_fx_usdidr_clean.parquet:no_future_avail_date",
        "idx_ksei_pit.parquet:no_future_avail_date",
        "risk_factor_returns_clean.parquet:no_future_avail_date",
        "us_long_history_macro_clean.parquet:no_future_avail_date",
        "pihps_food_index_clean.parquet:no_future_avail_date",
        "etf_flows_clean.parquet:no_future_us_avail_date",
        "etf_flows_clean.parquet:no_future_idx_avail_date",
        "etf_daily_clean.parquet:no_future_us_avail_date",
        "etf_daily_clean.parquet:no_future_idx_avail_date",
    ):
        assert expected in names


def test_verify_and_audit_rejects_future_avail_date(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, clean_root = _patch_roots(monkeypatch, tmp_path)

    # Plant a clean-looking commodities table that illegally leaks avail_date == 2026-12-29
    bad_df = pl.DataFrame({
        "symbol": ["XAU"],
        "date": [dt.date(2026, 12, 28)],
        "avail_date": [dt.date(2026, 12, 29)],
        "price": [2000.0],
        "unit": ["USD/oz"],
        "currency": ["USD"],
        "gap_days": [1],
        "row_freq": ["daily"],
        "log_ret_obs": [None],
        "log_ret_1p": [None],
    }, schema={
        "symbol": pl.String,
        "date": pl.Date,
        "avail_date": pl.Date,
        "price": pl.Float64,
        "unit": pl.String,
        "currency": pl.String,
        "gap_days": pl.Int64,
        "row_freq": pl.String,
        "log_ret_obs": pl.Float64,
        "log_ret_1p": pl.Float64,
    })
    bad_df.write_parquet(clean_root / "commodities_clean.parquet")

    with pytest.raises(AssertionError, match="no_future_avail_date"):
        bcfd.verify_and_audit({})

