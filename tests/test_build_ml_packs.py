"""Unit tests for Wave 1 ML dataset pack builder and Hard Pre-Upload Gate."""

from __future__ import annotations

import hashlib
import json
import pathlib
from datetime import date, datetime, timezone

import polars as pl
import pytest


def _write_valid_pack(
    pack_dir: pathlib.Path,
    audit_path: pathlib.Path,
    canonical_targets: pathlib.Path,
    *,
    table_name: str = "sample.parquet",
    table_df: pl.DataFrame | None = None,
    targets_bytes: bytes | None = None,
    audit_overrides: dict | None = None,
) -> None:
    tables_dir = pack_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    if table_df is None:
        table_df = pl.DataFrame(
            {
                "symbol": ["BBCA.JK"],
                "date": [date(2026, 12, 20)],
                "avail_date": [date(2026, 12, 21)],
                "period": ["2026-09-30"],
                "close": pl.Series([9500.0], dtype=pl.Float32),
            }
        )
    table_df.write_parquet(tables_dir / table_name, compression="zstd", compression_level=6)
    (pack_dir / "targets.py").write_bytes(
        canonical_targets.read_bytes() if targets_bytes is None else targets_bytes
    )

    audit_payload = {
        "all_assertions_passed": True,
        "assertions": [
            {"name": "us_sp500_candles_clean.parquet:usd_only", "passed": True, "detail": 0},
            {"name": "commodities_clean.parquet:no_cross_cadence_ret", "passed": True, "detail": 0},
            {"name": "idx_ksei_pit.parquet:idr_only", "passed": True, "detail": 0},
        ],
    }
    if audit_overrides:
        audit_payload.update(audit_overrides)
    audit_path.write_text(json.dumps(audit_payload), encoding="utf-8")


def _ms(iso_utc: str) -> int:
    dt = datetime.fromisoformat(iso_utc.replace("Z", "+00:00")).astimezone(timezone.utc)
    return int(dt.timestamp() * 1000)


def test_crypto_top50_dedup_and_utc_close(tmp_path: pathlib.Path) -> None:
    from scripts.build_ml_packs import build_crypto_top50_daily

    crypto_dir = tmp_path / "crypto_quotes"
    fx_dir = tmp_path / "fx_hourly"
    crypto_dir.mkdir()
    fx_dir.mkdir()

    crypto_rows = [
        # BLOCK with two sub-daily observations on 2026-12-10 -> must keep 23:00Z (1.25)
        {"timestamp": _ms("2026-12-10T00:00:00Z"), "price": 1.10, "symbol": "BLOCK", "ticker": "BLOCK"},
        {"timestamp": _ms("2026-12-10T23:00:00Z"), "price": 1.25, "symbol": "BLOCK", "ticker": "BLOCK"},
        {"timestamp": _ms("2026-12-11T12:00:00Z"), "price": 1.30, "symbol": "BLOCK", "ticker": "BLOCK"},
        # Numeric-suffixed duplicate alias with identical prices
        {"timestamp": _ms("2026-12-10T00:00:00Z"), "price": 1.10, "symbol": "BLOCK_15752", "ticker": "BLOCK_15752"},
        {"timestamp": _ms("2026-12-10T23:00:00Z"), "price": 1.25, "symbol": "BLOCK_15752", "ticker": "BLOCK_15752"},
        {"timestamp": _ms("2026-12-11T12:00:00Z"), "price": 1.30, "symbol": "BLOCK_15752", "ticker": "BLOCK_15752"},
        # BNB + numeric-suffixed duplicate alias
        {"timestamp": _ms("2026-12-10T00:00:00Z"), "price": 600.0, "symbol": "BNB", "ticker": "BNB"},
        {"timestamp": _ms("2026-12-11T00:00:00Z"), "price": 610.0, "symbol": "BNB", "ticker": "BNB"},
        {"timestamp": _ms("2026-12-10T00:00:00Z"), "price": 600.0, "symbol": "BNB_38210", "ticker": "BNB_38210"},
        {"timestamp": _ms("2026-12-11T00:00:00Z"), "price": 610.0, "symbol": "BNB_38210", "ticker": "BNB_38210"},
        # Non-underscore duplicate alias with identical price fingerprint
        {"timestamp": _ms("2026-12-10T00:00:00Z"), "price": 0.16, "symbol": "AMB", "ticker": "AMB"},
        {"timestamp": _ms("2026-12-11T00:00:00Z"), "price": 0.17, "symbol": "AMB", "ticker": "AMB"},
        {"timestamp": _ms("2026-12-10T00:00:00Z"), "price": 0.16, "symbol": "AMBER", "ticker": "AMBER"},
        {"timestamp": _ms("2026-12-11T00:00:00Z"), "price": 0.17, "symbol": "AMBER", "ticker": "AMBER"},
        # Inactive old token (max_date < 2026-12-01) -> must be excluded
        {"timestamp": _ms("2026-11-15T00:00:00Z"), "price": 2.0, "symbol": "OLDCOIN", "ticker": "OLDCOIN"},
        {"timestamp": _ms("2026-11-16T00:00:00Z"), "price": 2.1, "symbol": "OLDCOIN", "ticker": "OLDCOIN"},
    ]
    pl.DataFrame(crypto_rows).write_parquet(crypto_dir / "part0.parquet")

    fx_rows = [
        {"ts": "2026-11-30T00:00:00.000Z", "symbol": "BTCUSD", "open": 90000.0, "high": 91000.0, "low": 89500.0, "close": 90500.0, "close_ask": 90510.0, "avg_spread": 10.0, "quotes": 100, "ticker": "BTCUSD_p00"},
        {"ts": "2026-11-30T23:00:00.000Z", "symbol": "BTCUSD", "open": 91000.0, "high": 92000.0, "low": 90800.0, "close": 91900.0, "close_ask": 91910.0, "avg_spread": 10.0, "quotes": 120, "ticker": "BTCUSD_p00"},
        {"ts": "2026-11-30T23:00:00.000Z", "symbol": "ETHUSD", "open": 3100.0, "high": 3200.0, "low": 3090.0, "close": 3150.0, "close_ask": 3151.0, "avg_spread": 1.0, "quotes": 95, "ticker": "ETHUSD_p00"},
        {"ts": "2026-11-30T23:00:00.000Z", "symbol": "EURUSD", "open": 1.05, "high": 1.06, "low": 1.04, "close": 1.055, "close_ask": 1.0551, "avg_spread": 0.0001, "quotes": 80, "ticker": "EURUSD_p00"},
    ]
    pl.DataFrame(fx_rows).write_parquet(fx_dir / "part0.parquet")

    out = build_crypto_top50_daily(crypto_dir, fx_dir)
    syms = set(out["symbol"].unique().to_list())

    # Zero duplicate alias suffixes and inactive token excluded
    assert not any(s.endswith(("_15752", "_38210")) for s in syms)
    assert out.filter(pl.col("symbol").str.contains(r"_\d+$")).is_empty()
    assert "OLDCOIN" not in syms
    assert "EURUSD" not in syms
    assert {"BLOCK", "BNB", "AMB", "BTCUSD", "ETHUSD"} == syms

    # Zero identical series fingerprints among non-fx crypto symbols
    crypto_only = out.filter(pl.col("source") == "crypto_quotes").sort(["symbol", "date"])
    fps = [
        hashlib.sha256(
            "|".join(f"{v:.12g}" for v in grp["close"].to_list()).encode("utf-8")
        ).hexdigest()
        for grp in crypto_only.partition_by("symbol", maintain_order=True)
    ]
    assert len(fps) == len(set(fps))

    # 1 row per (symbol, date) equal to latest UTC timestamp
    assert out.group_by(["symbol", "date"]).len().filter(pl.col("len") > 1).is_empty()
    block_1210 = out.filter((pl.col("symbol") == "BLOCK") & (pl.col("date") == date(2026, 12, 10)))
    assert block_1210.height == 1
    assert block_1210["close"][0] == pytest.approx(1.25)

    # BTCUSD and ETHUSD present with source == "fx_hourly" and latest UTC close
    btc = out.filter(pl.col("symbol") == "BTCUSD")
    eth = out.filter(pl.col("symbol") == "ETHUSD")
    assert btc.height == 1 and btc["source"][0] == "fx_hourly" and btc["close"][0] == pytest.approx(91900.0)
    assert eth.height == 1 and eth["source"][0] == "fx_hourly" and eth["close"][0] == pytest.approx(3150.0)


def test_pre_upload_gate_rejects_future_and_valuation_history(tmp_path: pathlib.Path) -> None:
    from scripts.build_ml_packs import validate_pre_upload_gate

    canonical = pathlib.Path("ml_lab/src/ml_lab/packs/targets.py")
    assert canonical.exists()

    # Baseline valid pack passes
    good_pack = tmp_path / "good"
    good_audit = tmp_path / "good_audit.json"
    _write_valid_pack(good_pack, good_audit, canonical)
    res = validate_pre_upload_gate(good_pack, good_audit, canonical)
    assert res["passed"] is True

    # (a) Rejects *valuation_history*.parquet
    val_pack = tmp_path / "val_hist"
    val_audit = tmp_path / "val_audit.json"
    _write_valid_pack(val_pack, val_audit, canonical, table_name="idx_valuation_history.parquet")
    with pytest.raises(ValueError, match="valuation_history"):
        validate_pre_upload_gate(val_pack, val_audit, canonical)

    # (b1) Rejects date > 2026-12-28 (e.g., GDPPOT 2036-10-01)
    fut_date_pack = tmp_path / "fut_date"
    fut_date_audit = tmp_path / "fut_date_audit.json"
    _write_valid_pack(
        fut_date_pack,
        fut_date_audit,
        canonical,
        table_df=pl.DataFrame(
            {"symbol": ["GDPPOT"], "date": [date(2036, 10, 1)], "value": pl.Series([25000.0], dtype=pl.Float32)}
        ),
    )
    with pytest.raises(ValueError, match="2026-12-28"):
        validate_pre_upload_gate(fut_date_pack, fut_date_audit, canonical)

    # (b2) Rejects avail_date > 2026-12-28 (e.g., 2026-11 insider sentiment +35d -> 2027-01-04)
    fut_avail_pack = tmp_path / "fut_avail"
    fut_avail_audit = tmp_path / "fut_avail_audit.json"
    _write_valid_pack(
        fut_avail_pack,
        fut_avail_audit,
        canonical,
        table_df=pl.DataFrame(
            {
                "symbol": ["AAPL"],
                "date": [date(2026, 11, 30)],
                "avail_date": [date(2027, 1, 4)],
                "mspr": pl.Series([12.5], dtype=pl.Float32),
            }
        ),
    )
    with pytest.raises(ValueError, match="2026-12-28"):
        validate_pre_upload_gate(fut_avail_pack, fut_avail_audit, canonical)

    # (c) Rejects period ending in 'e' / 'E'
    est_pack = tmp_path / "est_period"
    est_audit = tmp_path / "est_audit.json"
    _write_valid_pack(
        est_pack,
        est_audit,
        canonical,
        table_df=pl.DataFrame(
            {"symbol": ["BBCA.JK"], "period": ["2026-12-31e"], "date": [date(2026, 12, 1)]}
        ),
    )
    with pytest.raises(ValueError, match="period"):
        validate_pre_upload_gate(est_pack, est_audit, canonical)

    # (d) Rejects mismatched targets.py SHA-256
    bad_tgt_pack = tmp_path / "bad_tgt"
    bad_tgt_audit = tmp_path / "bad_tgt_audit.json"
    _write_valid_pack(bad_tgt_pack, bad_tgt_audit, canonical, targets_bytes=b"# tampered targets\n")
    with pytest.raises(ValueError, match="SHA-256"):
        validate_pre_upload_gate(bad_tgt_pack, bad_tgt_audit, canonical)

    # (e) Rejects missing fix assertions in audit_report.json
    bad_audit_pack = tmp_path / "bad_audit"
    bad_audit_path = tmp_path / "bad_audit.json"
    _write_valid_pack(
        bad_audit_pack,
        bad_audit_path,
        canonical,
        audit_overrides={
            "assertions": [
                {"name": "us_sp500_candles_clean.parquet:usd_only", "passed": True, "detail": 0},
            ]
        },
    )
    with pytest.raises(ValueError, match="assertion"):
        validate_pre_upload_gate(bad_audit_pack, bad_audit_path, canonical)


def test_cast_float32_preserves_dates_and_strings() -> None:
    from scripts.build_ml_packs import cast_float32

    df = pl.DataFrame(
        {
            "symbol": ["BBCA.JK", "BMRI.JK"],
            "date": [date(2026, 12, 1), date(2026, 12, 2)],
            "in_idx500": [True, False],
            "close": pl.Series([9500.5, 6200.25], dtype=pl.Float64),
            "log_ret": pl.Series([0.01, -0.02], dtype=pl.Float64),
            "count": pl.Series([10, 20], dtype=pl.Int64),
        }
    )

    casted = cast_float32(df)
    assert casted.schema["close"] == pl.Float32
    assert casted.schema["log_ret"] == pl.Float32
    assert casted.schema["date"] == pl.Date
    assert casted.schema["symbol"] == pl.String
    assert casted.schema["in_idx500"] == pl.Boolean
    assert casted.schema["count"] == pl.Int64


def test_build_macro_obs_core_lags_exclusions_and_determinism(tmp_path: pathlib.Path) -> None:
    from scripts.build_ml_packs import ECB_CORE_LAGS, build_macro_obs_core

    cutoff = date(2026, 12, 28)
    obs_a = tmp_path / "obs_a"
    obs_b = tmp_path / "obs_b"
    obs_a.mkdir()
    obs_b.mkdir()

    rows = [
        # Excluded projection series (even if explicitly passed in lag map)
        {"date": "2026-10-01", "value": 24000.0, "symbol": "GDPPOT", "ticker": "GDPPOT"},
        {"date": "2036-10-01", "value": 28000.0, "symbol": "GDPPOT", "ticker": "GDPPOT"},
        {"date": "2026-10-01", "value": 4.2, "symbol": "NROU", "ticker": "NROU"},
        # Underscore ECB symbol matched against slash key in ECB_CORE_LAGS (+1d)
        {"date": "2026-12-27", "value": 19500.0, "symbol": "EXR_D.IDR.EUR.SP00.A", "ticker": "EXR_D.IDR.EUR.SP00.A"},
        # date == cutoff but avail_date = cutoff + 1d -> must be dropped
        {"date": "2026-12-28", "value": 19600.0, "symbol": "EXR_D.IDR.EUR.SP00.A", "ticker": "EXR_D.IDR.EUR.SP00.A"},
        # Substring U2_10Y.YLD and 10Y.YLD rules (+35d)
        {"date": "2026-11-20", "value": 2.85, "symbol": "FM_M.U2.EUR.4F.BB.U2_10Y.YLD", "ticker": "FM_M.U2.EUR.4F.BB.U2_10Y.YLD"},
        {"date": "2026-12-01", "value": 2.90, "symbol": "FM_M.U2.EUR.4F.BB.U2_10Y.YLD", "ticker": "FM_M.U2.EUR.4F.BB.U2_10Y.YLD"},
        {"date": "2026-11-01", "value": 3.10, "symbol": "ALT_M.10Y.YLD", "ticker": "ALT_M.10Y.YLD"},
        # Duplicate (symbol, date) with different values -> deterministic regardless of row order
        {"date": "2026-12-10", "value": 1.05, "symbol": "EXR_D.USD.EUR.SP00.A", "ticker": "EXR_D.USD.EUR.SP00.A"},
        {"date": "2026-12-10", "value": 1.09, "symbol": "EXR_D.USD.EUR.SP00.A", "ticker": "EXR_D.USD.EUR.SP00.A"},
        # Unrequested series ignored
        {"date": "2026-12-01", "value": 99.0, "symbol": "UNLISTED_SERIES", "ticker": "UNLISTED_SERIES"},
    ]
    pl.DataFrame(rows).write_parquet(obs_a / "part0.parquet")
    pl.DataFrame(list(reversed(rows))).write_parquet(obs_b / "part0.parquet")

    lag_map = {**ECB_CORE_LAGS, "GDPPOT": 1, "NROU": 1}
    out_a = build_macro_obs_core(obs_a, lag_map, cutoff=cutoff)
    out_b = build_macro_obs_core(obs_b, lag_map, cutoff=cutoff)

    assert out_a.equals(out_b)
    syms = set(out_a["symbol"].unique().to_list())
    assert syms == {
        "EXR_D.IDR.EUR.SP00.A",
        "EXR_D.USD.EUR.SP00.A",
        "FM_M.U2.EUR.4F.BB.U2_10Y.YLD",
        "ALT_M.10Y.YLD",
    }
    assert out_a.filter(pl.col("date") > cutoff).is_empty()
    assert out_a.filter(pl.col("avail_date") > cutoff).is_empty()

    idr_row = out_a.filter(pl.col("symbol") == "EXR_D.IDR.EUR.SP00.A")
    assert idr_row.height == 1
    assert idr_row["lag_days"][0] == 1
    assert idr_row["avail_date"][0] == date(2026, 12, 28)

    u2_row = out_a.filter(pl.col("symbol") == "FM_M.U2.EUR.4F.BB.U2_10Y.YLD")
    assert u2_row.height == 1
    assert u2_row["lag_days"][0] == 35
    assert u2_row["date"][0] == date(2026, 11, 20)
    assert u2_row["avail_date"][0] == date(2026, 12, 25)

    alt_row = out_a.filter(pl.col("symbol") == "ALT_M.10Y.YLD")
    assert alt_row.height == 1
    assert alt_row["lag_days"][0] == 35
    assert alt_row["avail_date"][0] == date(2026, 12, 6)

    usd_row = out_a.filter(pl.col("symbol") == "EXR_D.USD.EUR.SP00.A")
    assert usd_row.height == 1
    assert usd_row["value"][0] == pytest.approx(1.09)
