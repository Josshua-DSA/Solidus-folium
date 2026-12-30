from __future__ import annotations

import datetime as dt
import hashlib
import json
import pathlib
import sqlite3

import polars as pl
import pytest

from scripts.build_folium_snapshot import build_snapshot

MAX_SNAPSHOT_BYTES = 5_242_880


def _write_synthetic_clean_dir(clean_dir: pathlib.Path) -> str:
    clean_dir.mkdir(parents=True, exist_ok=True)
    audit = {
        "generated_at_utc": "2026-12-28T00:00:00+00:00",
        "cutoff_date": "2026-12-28",
        "all_assertions_passed": True,
        "assertions": [],
        "tables": {},
    }
    audit_bytes = json.dumps(audit).encode("utf-8")
    (clean_dir / "audit_report.json").write_bytes(audit_bytes)
    audit_sha = hashlib.sha256(audit_bytes).hexdigest()

    dates = [dt.date(2026, 12, 23) - dt.timedelta(days=i) for i in range(69, -1, -1)]
    symbols = [
        ("SMMT.JK", True, 2210.0),
        ("BBCA.JK", True, 6000.0),
        ("BMRI.JK", True, 5000.0),
        ("BBRI.JK", True, 4500.0),
        ("SPAR.JK", True, 1000.0),  # < 3 non-null pillars -> NULL rank
        ("OUTS.JK", False, 500.0),  # in_idx500 == False -> NULL rank
    ]
    candle_rows = []
    for sym, in500, px in symbols:
        for i, d in enumerate(dates):
            close_val = px * (1.0 + 0.001 * i) if i < len(dates) - 1 else px
            candle_rows.append(
                {
                    "symbol": sym,
                    "date": d,
                    "open": close_val,
                    "high": close_val,
                    "low": close_val,
                    "close": close_val,
                    "adjusted_close": close_val,
                    "volume": 100_000.0,
                    "currency": "IDR",
                    "in_idx500": in500,
                    "adj_factor": 1.0,
                    "open_adj": close_val,
                    "high_adj": close_val,
                    "low_adj": close_val,
                    "close_adj": close_val,
                    "dollar_volume": close_val * 100_000.0,
                    "is_zero_volume": False,
                    "log_return": 0.001 if i > 0 else None,
                }
            )
    pl.DataFrame(candle_rows).write_parquet(clean_dir / "idx_candles_clean.parquet")

    # 15 monthly KSEI snapshots per symbol so 12m cap and 3m deltas are exercised.
    month_ends = [
        dt.date(2025, 9, 30),
        dt.date(2025, 10, 31),
        dt.date(2025, 11, 30),
        dt.date(2025, 12, 31),
        dt.date(2026, 1, 31),
        dt.date(2026, 2, 28),
        dt.date(2026, 3, 31),
        dt.date(2026, 4, 30),
        dt.date(2026, 5, 31),
        dt.date(2026, 6, 30),
        dt.date(2026, 7, 31),
        dt.date(2026, 8, 31),
        dt.date(2026, 9, 30),
        dt.date(2026, 10, 31),
        dt.date(2026, 11, 30),
    ]
    ksei_rows = []
    for sym, in500, _ in symbols:
        code = sym.replace(".JK", "")
        for i, d in enumerate(month_ends):
            f_inst = 0.20 + 0.005 * i
            l_inst = 0.50 + 0.002 * i
            l_ret = 0.25 - 0.007 * i
            ksei_rows.append(
                {
                    "symbol": sym,
                    "code": code,
                    "isin": f"ID1000{code}",
                    "sector": "BANKING" if code.startswith("BB") or code == "BMRI" else "MINING",
                    "currency": "IDR",
                    "in_idx500": in500,
                    "date": d,
                    "avail_date": d + dt.timedelta(days=7),
                    "securities": 1_000_000_000.0,
                    "ksei_price": 1000.0,
                    "foreign_pct_calc": f_inst + 0.05,
                    "local_pct_calc": l_inst + l_ret,
                    "foreign_inst_pct": f_inst,
                    "local_inst_pct": l_inst,
                    "local_retail_pct": l_ret,
                    "foreign_other_pct": 0.05,
                    "foreign_pct_d1m": 0.005 if i >= 1 else None,
                    "foreign_pct_d3m": 0.015 if i >= 3 else None,
                    "foreign_inst_pct_d1m": 0.005 if i >= 1 else None,
                    "local_retail_pct_d1m": -0.007 if i >= 1 else None,
                }
            )
    pl.DataFrame(ksei_rows).write_parquet(clean_dir / "idx_ksei_pit.parquet")

    fund_rows = [
        {
            "symbol": "SMMT.JK",
            "period": dt.date(2026, 3, 31),
            "avail_date": dt.date(2026, 6, 4),
            "avail_source": "statutory_lag",
            "profile_currency": "IDR",
            "detected_currency": "USD",
            "currency_switched_flag": True,
            "revenue_quarantined": False,
            "roe_ann": 0.15,
            "net_margin": 0.10,
            "debt_to_equity": 0.5,
            "rev_yoy": 0.12,
            "earn_yoy": 0.18,
            "ocf_to_net_income": 1.1,
            "diluted_eps_norm": 1_071_850_000.0,  # (eps*4)/2210 == 1.94e6 -> quarantined
        },
        {
            "symbol": "BBCA.JK",
            "period": dt.date(2026, 9, 30),
            "avail_date": dt.date(2026, 10, 25),
            "avail_source": "earnings_cal",
            "profile_currency": "IDR",
            "detected_currency": "IDR",
            "currency_switched_flag": False,
            "revenue_quarantined": False,
            "roe_ann": 0.22,
            "net_margin": 0.35,
            "debt_to_equity": 0.2,
            "rev_yoy": 0.10,
            "earn_yoy": 0.11,
            "ocf_to_net_income": 1.2,
            "diluted_eps_norm": 120.0,
        },
        {
            "symbol": "BMRI.JK",
            "period": dt.date(2026, 9, 30),
            "avail_date": dt.date(2026, 10, 28),
            "avail_source": "earnings_cal",
            "profile_currency": "IDR",
            "detected_currency": "IDR",
            "currency_switched_flag": False,
            "revenue_quarantined": False,
            "roe_ann": 0.19,
            "net_margin": 0.30,
            "debt_to_equity": 0.3,
            "rev_yoy": 0.08,
            "earn_yoy": 0.09,
            "ocf_to_net_income": 0.9,
            "diluted_eps_norm": 110.0,
        },
        {
            "symbol": "BBRI.JK",
            "period": dt.date(2026, 9, 30),
            "avail_date": dt.date(2026, 10, 30),
            "avail_source": "earnings_cal",
            "profile_currency": "IDR",
            "detected_currency": "IDR",
            "currency_switched_flag": False,
            "revenue_quarantined": True,
            "roe_ann": 0.18,
            "net_margin": 0.28,
            "debt_to_equity": 0.4,
            "rev_yoy": None,
            "earn_yoy": 0.05,
            "ocf_to_net_income": 0.8,
            "diluted_eps_norm": 95.0,
        },
        {
            "symbol": "SPAR.JK",
            "period": dt.date(2026, 9, 30),
            "avail_date": dt.date(2026, 11, 1),
            "avail_source": "statutory_lag",
            "profile_currency": "IDR",
            "detected_currency": "IDR",
            "currency_switched_flag": False,
            "revenue_quarantined": False,
            "roe_ann": 0.10,
            "net_margin": 0.05,
            "debt_to_equity": 0.6,
            "rev_yoy": None,
            "earn_yoy": None,
            "ocf_to_net_income": None,
            "diluted_eps_norm": None,  # Only roe_ann + smart_vs_retail_d3m -> 2 pillars < 3
        },
        {
            "symbol": "OUTS.JK",
            "period": dt.date(2026, 9, 30),
            "avail_date": dt.date(2026, 11, 1),
            "avail_source": "statutory_lag",
            "profile_currency": "IDR",
            "detected_currency": "IDR",
            "currency_switched_flag": False,
            "revenue_quarantined": False,
            "roe_ann": 0.14,
            "net_margin": 0.08,
            "debt_to_equity": 0.4,
            "rev_yoy": 0.05,
            "earn_yoy": 0.06,
            "ocf_to_net_income": 1.0,
            "diluted_eps_norm": 10.0,
        },
        # Future row beyond price_date must NOT be used.
        {
            "symbol": "BBCA.JK",
            "period": dt.date(2026, 12, 31),
            "avail_date": dt.date(2026, 12, 27),
            "avail_source": "statutory_lag",
            "profile_currency": "IDR",
            "detected_currency": "IDR",
            "currency_switched_flag": False,
            "revenue_quarantined": False,
            "roe_ann": 0.99,
            "net_margin": 0.99,
            "debt_to_equity": 0.1,
            "rev_yoy": 0.99,
            "earn_yoy": 0.99,
            "ocf_to_net_income": 9.9,
            "diluted_eps_norm": 999.0,
        },
    ]
    pl.DataFrame(fund_rows).write_parquet(clean_dir / "idx_fundamentals_pit.parquet")

    macro_dates = [dt.date(2026, 12, 25) - dt.timedelta(days=i) for i in range(34, -1, -1)]
    pl.DataFrame(
        [
            {
                "date": d,
                "usdidr_mid": 16000.0 + i * 5.0,
                "source": "fx_daily",
                "avail_date": d + dt.timedelta(days=1),
                "log_ret_1d": 0.0003 if i > 0 else None,
            }
            for i, d in enumerate(macro_dates)
        ]
    ).write_parquet(clean_dir / "macro_fx_usdidr_clean.parquet")

    etf_rows = []
    for sym, base_px in [("EIDO", 20.0), ("GLD", 200.0), ("IDX", 16.0)]:
        for i, d in enumerate(macro_dates):
            px = base_px * (1.0 + 0.002 * i)
            etf_rows.append(
                {
                    "symbol": sym,
                    "date": d,
                    "close_adj": px,
                    "us_avail_date": d,
                    "idx_avail_date": d + dt.timedelta(days=1),
                }
            )
    pl.DataFrame(etf_rows).write_parquet(clean_dir / "etf_daily_clean.parquet")

    flow_rows = []
    for sym, val in [("EIDO", 0.015), ("IDX", -0.004)]:
        for i, d in enumerate(macro_dates):
            flow_rows.append(
                {
                    "symbol": sym,
                    "date": d,
                    "us_avail_date": d + dt.timedelta(days=1),
                    "idx_avail_date": d + dt.timedelta(days=2),
                    "flow_pct_20d_sum": val + 0.0001 * i,
                }
            )
    pl.DataFrame(flow_rows).write_parquet(clean_dir / "etf_flows_clean.parquet")

    pl.DataFrame(
        [
            {
                "symbol": "BRENT_CRUDE",
                "date": d,
                "avail_date": d + dt.timedelta(days=1),
                "price": 75.0 + 0.2 * i,
                "unit": "USD/bbl",
                "currency": "USD",
                "gap_days": 1,
                "row_freq": "daily",
                "log_ret_obs": 0.002 if i > 0 else None,
                "log_ret_1p": 0.002 if i > 0 else None,
            }
            for i, d in enumerate(macro_dates)
        ]
    ).write_parquet(clean_dir / "commodities_clean.parquet")

    pihps_rows = []
    for ptype, mom in [("traditional market", 0.012), ("modern market", 0.09)]:
        for d in macro_dates:
            pihps_rows.append(
                {
                    "date": d,
                    "price_type": ptype,
                    "n_items": 29,
                    "food_price_index": 120.0,
                    "mean_price_idr": 50000.0,
                    "avail_date": d + dt.timedelta(days=1),
                    "food_mom_21d": mom,
                    "food_yoy_252d": 0.04,
                }
            )
    pl.DataFrame(pihps_rows).write_parquet(clean_dir / "pihps_food_index_clean.parquet")

    usm_rows = []
    for i, d in enumerate(macro_dates):
        usm_rows.append(
            {
                "date": d,
                "avail_date": d + dt.timedelta(days=1),
                "series": "yield_10_year",
                "freq": "daily",
                "value": 4.5 + 0.01 * i,
            }
        )
        usm_rows.append(
            {
                "date": d,
                "avail_date": d + dt.timedelta(days=1),
                "series": "yield_2_year",
                "freq": "daily",
                "value": 4.2 + 0.005 * i,
            }
        )
    pl.DataFrame(usm_rows).write_parquet(clean_dir / "us_long_history_macro_clean.parquet")
    return audit_sha


def _write_research_bundle(
    bundle_dir: pathlib.Path,
    *,
    model_id: str,
    track: str,
    data_end_date: str,
    n_dates: int = 270,
    n_drivers: int = 4,
) -> pathlib.Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model_id": model_id,
        "track": track,
        "model_type": "lightgbm",
        "data_end_date": data_end_date,
        "feature_spec_version": "idx-multimodal-r1",
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    end_dt = dt.date.fromisoformat(data_end_date)
    pred_dates = [end_dt - dt.timedelta(days=i) for i in range(n_dates - 1, -1, -1)]
    drivers = [{"f": f"feat_{j}", "v": round(0.5 - 0.1 * j, 2)} for j in range(n_drivers)]
    rows = [
        {
            "date": d,
            "ticker": "BBCA.JK",
            "fold_id": 1,
            "p_loss": 0.2,
            "p_neutral": 0.3,
            "p_profit": 0.5,
            "alpha_z": 1.1,
            "confidence_1_5": 4,
            "top_drivers": json.dumps(drivers),
        }
        for d in pred_dates
    ]
    pl.DataFrame(rows).write_parquet(bundle_dir / "oos_predictions.parquet")
    return bundle_dir


def _open_ro(db_path: pathlib.Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)


def test_snapshot_quarantines_ey_and_handles_no_bundle(tmp_path: pathlib.Path) -> None:
    clean_dir = tmp_path / "clean"
    audit_sha = _write_synthetic_clean_dir(clean_dir)
    out_path = tmp_path / "folium_snapshot.db"

    summary = build_snapshot(out_path, research_bundles=None, clean_dir=clean_dir)

    assert out_path.exists()
    assert out_path.stat().st_size < MAX_SNAPSHOT_BYTES
    assert summary["size_bytes"] == out_path.stat().st_size
    assert not out_path.with_suffix(".db.tmp").exists()

    with _open_ro(out_path) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)

        meta = dict(conn.execute("SELECT key, value FROM snapshot_meta").fetchall())
        assert meta["schema_version"] == "1"
        assert meta["data_as_of"] == "2026-12-28"
        assert meta["idx_survivorship_note"]
        assert "survivorship" in meta["idx_survivorship_note"].lower()
        assert meta["source_audit_sha256"] == audit_sha
        assert meta["active_research_model_id"] == ""
        assert meta["built_at_utc"]

        smmt = conn.execute(
            """
            SELECT ey_quarantined, earnings_yield_pit, currency_switched, detected_currency, factor_rank_pct
            FROM screener_pit_latest WHERE symbol = 'SMMT.JK'
            """
        ).fetchone()
        assert smmt is not None
        assert smmt[0] == 1
        assert smmt[1] is None
        assert smmt[2] == 1
        assert smmt[3] == "USD"
        assert smmt[4] is not None and 0.0 <= smmt[4] <= 100.0

        # BBCA.JK must use avail_date <= price_date (2026-12-23), not 2026-12-27 row.
        bbca = conn.execute(
            "SELECT period, roe_ann, ey_quarantined, earnings_yield_pit, factor_rank_pct FROM screener_pit_latest WHERE symbol = 'BBCA.JK'"
        ).fetchone()
        assert bbca is not None
        assert bbca[0] == "2026-09-30"
        assert bbca[1] == pytest.approx(0.22)
        assert bbca[2] == 0
        assert bbca[3] == pytest.approx((120.0 * 4.0) / 6000.0)
        assert bbca[4] is not None and 0.0 <= bbca[4] <= 100.0

        bbri_q = conn.execute(
            "SELECT revenue_quarantined FROM screener_pit_latest WHERE symbol = 'BBRI.JK'"
        ).fetchone()
        assert bbri_q == (1,)

        spar_rank = conn.execute(
            "SELECT factor_rank_pct FROM screener_pit_latest WHERE symbol = 'SPAR.JK'"
        ).fetchone()
        assert spar_rank == (None,)

        outs_rank = conn.execute(
            "SELECT factor_rank_pct FROM screener_pit_latest WHERE symbol = 'OUTS.JK'"
        ).fetchone()
        assert outs_rank == (None,)

        ksei_count = conn.execute(
            "SELECT COUNT(*) FROM ksei_flow_deltas WHERE symbol = 'SMMT.JK'"
        ).fetchone()
        assert ksei_count == (12,)
        latest_ksei = conn.execute(
            "SELECT smart_vs_retail_d3m FROM ksei_flow_deltas WHERE symbol = 'SMMT.JK' ORDER BY date DESC LIMIT 1"
        ).fetchone()
        # d3m: f_inst (+0.015) + l_inst (+0.006) - l_ret (-0.021) = +0.042
        assert latest_ksei is not None
        assert latest_ksei[0] == pytest.approx(0.042)

        macro_last = conn.execute(
            """
            SELECT eido_flow_pct_20d, idx_etf_flow_pct_20d, gld_ret_20d, brent_ret_20d, pihps_trad_mom_21d, us_10y_2y_spread, regime_tag
            FROM macro_regime_daily ORDER BY date DESC LIMIT 1
            """
        ).fetchone()
        assert macro_last is not None
        assert macro_last[0] is not None
        assert macro_last[1] is not None and macro_last[1] < 0
        assert macro_last[2] is not None and macro_last[2] > 0
        assert macro_last[3] is not None and macro_last[3] > 0
        assert macro_last[4] == pytest.approx(0.012)
        assert macro_last[5] is not None and macro_last[5] > 0
        assert macro_last[6] in {"RISK_ON", "NEUTRAL", "FX_STRESS", "INFLATION_PRESSURE"}

        assert conn.execute("SELECT COUNT(*) FROM research_oos_replay").fetchone() == (0,)


def test_snapshot_atomic_on_error_and_rejects_non_research(tmp_path: pathlib.Path) -> None:
    clean_dir = tmp_path / "clean"
    _write_synthetic_clean_dir(clean_dir)
    out_path = tmp_path / "folium_snapshot.db"

    build_snapshot(out_path, research_bundles=None, clean_dir=clean_dir)
    with sqlite3.connect(out_path) as conn:
        conn.execute("INSERT OR REPLACE INTO snapshot_meta (key, value) VALUES ('schema_version', '1')")
        conn.execute("INSERT OR REPLACE INTO snapshot_meta (key, value) VALUES ('sentinel', 'keep-me')")
        conn.commit()

    prod_bundle = _write_research_bundle(
        tmp_path / "prod_bundle",
        model_id="prod-model-1",
        track="production",
        data_end_date="2026-12-28",
        n_dates=10,
    )
    with pytest.raises(ValueError, match="research"):
        build_snapshot(out_path, research_bundles=[prod_bundle], clean_dir=clean_dir)

    assert not out_path.with_suffix(".db.tmp").exists()
    with _open_ro(out_path) as conn:
        meta = dict(conn.execute("SELECT key, value FROM snapshot_meta").fetchall())
        assert meta["schema_version"] == "1"
        assert meta["sentinel"] == "keep-me"


def test_snapshot_imports_research_bundle_and_caps_models(tmp_path: pathlib.Path) -> None:
    clean_dir = tmp_path / "clean"
    _write_synthetic_clean_dir(clean_dir)
    out_path = tmp_path / "folium_snapshot.db"

    bundles = [
        _write_research_bundle(
            tmp_path / f"b{i}",
            model_id=f"model_{i}",
            track="research",
            data_end_date=end_date,
            n_dates=270,
            n_drivers=4,
        )
        for i, end_date in enumerate(
            ["2026-09-30", "2026-10-31", "2026-11-30", "2026-12-28"], start=1
        )
    ]

    build_snapshot(out_path, research_bundles=bundles, clean_dir=clean_dir)
    assert not out_path.with_suffix(".db.tmp").exists()

    with _open_ro(out_path) as conn:
        models = {
            r[0]
            for r in conn.execute("SELECT DISTINCT model_id FROM research_oos_replay").fetchall()
        }
        assert models == {"model_2", "model_3", "model_4"}

        counts = dict(
            conn.execute(
                "SELECT model_id, COUNT(DISTINCT date) FROM research_oos_replay GROUP BY model_id"
            ).fetchall()
        )
        assert counts == {"model_2": 252, "model_3": 252, "model_4": 252}

        sample_drivers = conn.execute(
            "SELECT top_drivers FROM research_oos_replay WHERE model_id = 'model_4' LIMIT 1"
        ).fetchone()[0]
        parsed = json.loads(sample_drivers)
        assert isinstance(parsed, list)
        assert len(parsed) == 3

        active_id = conn.execute(
            "SELECT value FROM snapshot_meta WHERE key = 'active_research_model_id'"
        ).fetchone()[0]
        assert active_id == "model_4"


def test_macro_join_asof_tie_break_keeps_latest_date(tmp_path: pathlib.Path) -> None:
    clean_dir = tmp_path / "clean"
    _write_synthetic_clean_dir(clean_dir)
    out_path = tmp_path / "folium_snapshot.db"

    shared_avail = dt.date(2026, 12, 26)
    newer_date = dt.date(2026, 12, 25)
    older_date = dt.date(2026, 12, 24)

    # Put the newer date BEFORE the older date so unsorted/non-deduped tie-breaking fails.
    pihps = pl.read_parquet(clean_dir / "pihps_food_index_clean.parquet").filter(
        ~(
            (pl.col("price_type") == "traditional market")
            & (pl.col("avail_date") == shared_avail)
        )
    )
    pihps_tied = pl.DataFrame(
        [
            {
                "date": newer_date,
                "price_type": "traditional market",
                "n_items": 29,
                "food_price_index": 125.0,
                "mean_price_idr": 51000.0,
                "avail_date": shared_avail,
                "food_mom_21d": 0.044,
                "food_yoy_252d": 0.05,
            },
            {
                "date": older_date,
                "price_type": "traditional market",
                "n_items": 29,
                "food_price_index": 115.0,
                "mean_price_idr": 49000.0,
                "avail_date": shared_avail,
                "food_mom_21d": 0.011,
                "food_yoy_252d": 0.03,
            },
        ]
    )
    pl.concat([pihps, pihps_tied], how="vertical").write_parquet(
        clean_dir / "pihps_food_index_clean.parquet"
    )

    flows = pl.read_parquet(clean_dir / "etf_flows_clean.parquet").filter(
        ~((pl.col("symbol") == "EIDO") & (pl.col("idx_avail_date") == shared_avail))
    )
    flows_tied = pl.DataFrame(
        [
            {
                "symbol": "EIDO",
                "date": newer_date,
                "us_avail_date": newer_date + dt.timedelta(days=1),
                "idx_avail_date": shared_avail,
                "flow_pct_20d_sum": 0.077,
            },
            {
                "symbol": "EIDO",
                "date": older_date,
                "us_avail_date": older_date + dt.timedelta(days=1),
                "idx_avail_date": shared_avail,
                "flow_pct_20d_sum": -0.022,
            },
        ]
    )
    pl.concat([flows, flows_tied], how="vertical").write_parquet(
        clean_dir / "etf_flows_clean.parquet"
    )

    build_snapshot(out_path, research_bundles=None, clean_dir=clean_dir)

    with _open_ro(out_path) as conn:
        row = conn.execute(
            """
            SELECT pihps_trad_mom_21d, eido_flow_pct_20d
            FROM macro_regime_daily
            WHERE date = '2026-12-25'
            """
        ).fetchone()
    assert row is not None
    assert row[0] == pytest.approx(0.044)
    assert row[1] == pytest.approx(0.077)


def _write_custom_research_bundle(
    bundle_dir: pathlib.Path,
    *,
    model_id: str,
    rows: list[dict[str, object]],
    data_end_date: str = "2026-12-28",
) -> pathlib.Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model_id": model_id,
        "track": "research",
        "model_type": "lightgbm",
        "data_end_date": data_end_date,
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    pl.DataFrame(rows).write_parquet(bundle_dir / "oos_predictions.parquet")
    return bundle_dir


@pytest.mark.parametrize("bad_prob", [float("inf"), float("nan")])
def test_snapshot_rejects_non_finite_probability_and_keeps_existing_db(
    tmp_path: pathlib.Path, bad_prob: float
) -> None:
    clean_dir = tmp_path / "clean"
    _write_synthetic_clean_dir(clean_dir)
    out_path = tmp_path / "folium_snapshot.db"

    build_snapshot(out_path, research_bundles=None, clean_dir=clean_dir)
    with sqlite3.connect(out_path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO snapshot_meta (key, value) VALUES ('sentinel', 'keep-me')"
        )
        conn.commit()

    bad_bundle = _write_custom_research_bundle(
        tmp_path / "bad_prob_bundle",
        model_id="bad_prob_model",
        rows=[
            {
                "date": dt.date(2026, 12, 23),
                "ticker": "BBCA.JK",
                "fold_id": 1,
                "p_loss": bad_prob,
                "p_neutral": 0.3,
                "p_profit": 0.5,
                "alpha_z": 0.1,
                "confidence_1_5": 3,
                "top_drivers": None,
            }
        ],
    )

    with pytest.raises(ValueError, match="p_loss"):
        build_snapshot(out_path, research_bundles=[bad_bundle], clean_dir=clean_dir)

    assert not out_path.with_suffix(".db.tmp").exists()
    with _open_ro(out_path) as conn:
        meta = dict(conn.execute("SELECT key, value FROM snapshot_meta").fetchall())
        assert meta["sentinel"] == "keep-me"


def test_snapshot_rejects_non_finite_confidence_and_maps_nan_to_null(
    tmp_path: pathlib.Path,
) -> None:
    clean_dir = tmp_path / "clean"
    _write_synthetic_clean_dir(clean_dir)
    out_path = tmp_path / "folium_snapshot.db"

    nan_conf_bundle = _write_custom_research_bundle(
        tmp_path / "nan_conf_bundle",
        model_id="nan_conf_model",
        rows=[
            {
                "date": dt.date(2026, 12, 23),
                "ticker": "BBCA.JK",
                "fold_id": 1,
                "p_loss": 0.2,
                "p_neutral": 0.3,
                "p_profit": 0.5,
                "alpha_z": 0.5,
                "confidence_1_5": float("nan"),
                "top_drivers": None,
            }
        ],
    )

    build_snapshot(out_path, research_bundles=[nan_conf_bundle], clean_dir=clean_dir)
    with _open_ro(out_path) as conn:
        conf_val = conn.execute(
            "SELECT confidence_1_5 FROM research_oos_replay WHERE model_id = 'nan_conf_model'"
        ).fetchone()
    assert conf_val == (None,)

    inf_conf_bundle = _write_custom_research_bundle(
        tmp_path / "inf_conf_bundle",
        model_id="inf_conf_model",
        rows=[
            {
                "date": dt.date(2026, 12, 23),
                "ticker": "BBCA.JK",
                "fold_id": 1,
                "p_loss": 0.2,
                "p_neutral": 0.3,
                "p_profit": 0.5,
                "alpha_z": 0.5,
                "confidence_1_5": float("inf"),
                "top_drivers": None,
            }
        ],
    )
    with pytest.raises(ValueError, match="confidence_1_5"):
        build_snapshot(out_path, research_bundles=[inf_conf_bundle], clean_dir=clean_dir)


def test_snapshot_dedup_prefers_highest_fold_id_deterministically(
    tmp_path: pathlib.Path,
) -> None:
    clean_dir = tmp_path / "clean"
    _write_synthetic_clean_dir(clean_dir)
    out_path = tmp_path / "folium_snapshot.db"

    # Put fold_id=3 BEFORE fold_id=1 so insertion-order dedup would pick fold_id=1.
    dup_bundle = _write_custom_research_bundle(
        tmp_path / "dup_fold_bundle",
        model_id="dup_fold_model",
        rows=[
            {
                "date": dt.date(2026, 12, 23),
                "ticker": "BBCA.JK",
                "fold_id": 3,
                "p_loss": 0.11,
                "p_neutral": 0.22,
                "p_profit": 0.67,
                "alpha_z": 1.5,
                "confidence_1_5": 5,
                "top_drivers": None,
            },
            {
                "date": dt.date(2026, 12, 23),
                "ticker": "BBCA.JK",
                "fold_id": 1,
                "p_loss": 0.60,
                "p_neutral": 0.25,
                "p_profit": 0.15,
                "alpha_z": -0.5,
                "confidence_1_5": 2,
                "top_drivers": None,
            },
        ],
    )

    build_snapshot(out_path, research_bundles=[dup_bundle], clean_dir=clean_dir)
    with _open_ro(out_path) as conn:
        row = conn.execute(
            """
            SELECT fold_id, p_loss, p_neutral, p_profit, confidence_1_5
            FROM research_oos_replay
            WHERE model_id = 'dup_fold_model' AND date = '2026-12-23' AND ticker = 'BBCA.JK'
            """
        ).fetchone()
    assert row is not None
    assert row[0] == 3
    assert row[1] == pytest.approx(0.11)
    assert row[2] == pytest.approx(0.22)
    assert row[3] == pytest.approx(0.67)
    assert row[4] == 5


