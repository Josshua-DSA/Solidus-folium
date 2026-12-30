"""Unit tests for PIT multimodal feature pipeline, scoring, driver attribution & registration."""
from __future__ import annotations

import datetime as dt
import json
import math
import pathlib
import sqlite3

import numpy as np
import polars as pl
import pytest

from ml_lab.multimodal_research import (
    MULTIMODAL_FEATURES,
    build_multimodal_panel,
    cap_oos_predictions,
    compute_cross_sectional_scores,
    format_top_drivers,
    register_research_bundle,
    train_multimodal_research_bundle,
)


def _synthetic_pack(pack_dir: pathlib.Path, *, n_tickers: int = 8, n_days: int = 160) -> None:
    pack_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    start = dt.date(2026, 1, 1)
    dates = [start + dt.timedelta(days=i) for i in range(n_days)]
    # Ensure a date > cutoff_date is present to test cutoff filtering
    dates_with_future = dates + [dt.date(2026, 12, 30)]

    candle_rows = []
    ksei_rows = []
    fund_rows = []
    for t_idx in range(n_tickers):
        sym = f"T{t_idx:02d}.JK"
        in_idx = t_idx < (n_tickers - 1)  # last ticker excluded (in_idx500 == False)
        price = 1000.0 + 50.0 * t_idx
        for d in dates_with_future:
            ret = float(rng.normal(0.001, 0.025))
            price = max(250.0, price * (1.0 + ret))
            hi = price * (1.0 + abs(float(rng.normal(0.01, 0.01))))
            lo = price * (1.0 - abs(float(rng.normal(0.01, 0.01))))
            vol = float(rng.uniform(1e5, 5e6)) * (1.0 + t_idx)
            candle_rows.append(
                {
                    "symbol": sym,
                    "date": d,
                    "open": price,
                    "high": hi,
                    "low": lo,
                    "close": price,
                    "adjusted_close": price,
                    "volume": vol,
                    "currency": "IDR",
                    "in_idx500": in_idx,
                    "adj_factor": 1.0,
                    "open_adj": price,
                    "high_adj": hi,
                    "low_adj": lo,
                    "close_adj": price,
                    "dollar_volume": price * vol,
                    "is_zero_volume": False,
                    "log_return": ret,
                }
            )
        for m_idx in range(5):
            kd = start + dt.timedelta(days=m_idx * 30)
            ksei_rows.append(
                {
                    "symbol": sym,
                    "code": sym[:3],
                    "isin": f"ID{t_idx:010d}",
                    "sector": "FINANCE",
                    "currency": "IDR",
                    "in_idx500": in_idx,
                    "date": kd,
                    "avail_date": kd + dt.timedelta(days=5),
                    "securities": 1e9,
                    "ksei_price": 1000.0,
                    "foreign_pct_calc": 0.30 + 0.01 * m_idx,
                    "local_pct_calc": 0.70 - 0.01 * m_idx,
                    "foreign_inst_pct": 0.25 + 0.01 * m_idx,
                    "local_inst_pct": 0.35,
                    "local_retail_pct": 0.40 - 0.01 * m_idx,
                    "foreign_other_pct": 0.05,
                    "foreign_pct_d1m": 0.01 * (1 if m_idx % 2 == 0 else -1),
                    "foreign_pct_d3m": 0.02,
                    "foreign_inst_pct_d1m": 0.01,
                    "local_retail_pct_d1m": -0.01,
                }
            )
        for q_idx in range(3):
            pd_dt = start + dt.timedelta(days=q_idx * 50)
            fund_rows.append(
                {
                    "symbol": sym,
                    "period": pd_dt,
                    "avail_date": pd_dt + dt.timedelta(days=15),
                    "roe_ann": 0.12 + 0.01 * t_idx,
                    "net_margin": 0.15,
                    "debt_to_equity": 0.8,
                    "rev_yoy": 0.10,
                    "earn_yoy": 0.12,
                    "ocf_to_net_income": 1.1,
                    "fcf_margin": 0.08,
                    "diluted_eps_norm": 40.0,
                    "in_idx500": in_idx,
                }
            )

    fx_rows = [
        {
            "date": d,
            "usdidr_mid": 15800.0 + i * 2.0,
            "source": "bi",
            "avail_date": d + dt.timedelta(days=1),
            "log_ret_1d": 0.0005,
        }
        for i, d in enumerate(dates_with_future)
    ]
    etf_rows = []
    for sym_etf in ("EIDO", "IDX"):
        for i, d in enumerate(dates_with_future):
            etf_rows.append(
                {
                    "symbol": sym_etf,
                    "date": d,
                    "idx_avail_date": d + dt.timedelta(days=2),
                    "nav": 20.0,
                    "shares": 1e6,
                    "assets": 2e7,
                    "flow": 1e5,
                    "source": "ishares",
                    "flow_pct_aum": 0.005,
                    "flow_pct_5d_sum": 0.01,
                    "flow_pct_20d_sum": 0.02 * (1 if sym_etf == "EIDO" else -1),
                }
            )
    pihps_rows = [
        {
            "date": d,
            "price_type": "traditional market",
            "n_items": 20,
            "food_price_index": 105.0,
            "mean_price_idr": 50000.0,
            "avail_date": d + dt.timedelta(days=1),
            "food_mom_21d": 0.01,
            "food_yoy_252d": 0.03,
        }
        for d in dates_with_future
    ]

    pl.DataFrame(candle_rows).write_parquet(pack_dir / "idx_candles.parquet")
    pl.DataFrame(ksei_rows).write_parquet(pack_dir / "idx_ksei_pit.parquet")
    pl.DataFrame(fund_rows).write_parquet(pack_dir / "idx_fundamentals_pit.parquet")
    pl.DataFrame(fx_rows).write_parquet(pack_dir / "macro_fx_usdidr.parquet")
    pl.DataFrame(etf_rows).write_parquet(pack_dir / "etf_flows_idx.parquet")
    pl.DataFrame(pihps_rows).write_parquet(pack_dir / "pihps_food_index.parquet")


def test_pit_backward_join_no_future_leak():
    d0 = dt.date(2026, 1, 1)
    candles = pl.DataFrame(
        [
            {
                "symbol": "BBCA.JK",
                "date": d0 + dt.timedelta(days=i),
                "open": 1000.0,
                "high": 1010.0,
                "low": 990.0,
                "close": 1000.0,
                "adjusted_close": 1000.0,
                "volume": 1e6,
                "currency": "IDR",
                "in_idx500": True,
                "adj_factor": 1.0,
                "open_adj": 1000.0,
                "high_adj": 1010.0,
                "low_adj": 990.0,
                "close_adj": 1000.0,
                "dollar_volume": 1e9,
                "is_zero_volume": False,
                "log_return": 0.0,
            }
            for i in range(65)
        ]
        + [
            {
                "symbol": "EXCL.JK",
                "date": d0,
                "open": 1000.0,
                "high": 1010.0,
                "low": 990.0,
                "close": 1000.0,
                "adjusted_close": 1000.0,
                "volume": 1e6,
                "currency": "IDR",
                "in_idx500": False,
                "adj_factor": 1.0,
                "open_adj": 1000.0,
                "high_adj": 1010.0,
                "low_adj": 990.0,
                "close_adj": 1000.0,
                "dollar_volume": 1e9,
                "is_zero_volume": False,
                "log_return": 0.0,
            }
        ]
    )
    # KSEI row with date=2026-01-05 but avail_date=2026-01-20 -> must NOT be visible on 2026-01-10
    ksei = pl.DataFrame(
        [
            {
                "symbol": "BBCA.JK",
                "code": "BBCA",
                "isin": "ID0001",
                "sector": "FIN",
                "currency": "IDR",
                "in_idx500": True,
                "date": dt.date(2026, 1, 5),
                "avail_date": dt.date(2026, 1, 20),
                "securities": 1e9,
                "ksei_price": 1000.0,
                "foreign_pct_calc": 0.55,
                "local_pct_calc": 0.45,
                "foreign_inst_pct": 0.50,
                "local_inst_pct": 0.25,
                "local_retail_pct": 0.20,
                "foreign_other_pct": 0.05,
                "foreign_pct_d1m": 0.11,
                "foreign_pct_d3m": 0.22,
                "foreign_inst_pct_d1m": 0.05,
                "local_retail_pct_d1m": -0.02,
            }
        ]
    )
    fund = pl.DataFrame(
        [
            {
                "symbol": "BBCA.JK",
                "period": dt.date(2025, 12, 31),
                "avail_date": dt.date(2026, 2, 1),
                "roe_ann": 0.21,
                "net_margin": 0.30,
                "debt_to_equity": 0.5,
                "rev_yoy": 0.15,
                "earn_yoy": 0.18,
                "ocf_to_net_income": 1.0,
                "fcf_margin": 0.2,
                "diluted_eps_norm": 50.0,
                "in_idx500": True,
            }
        ]
    )
    fx = pl.DataFrame(
        [
            {
                "date": d0 + dt.timedelta(days=i),
                "usdidr_mid": 15000.0 + i * 10.0,
                "source": "bi",
                "avail_date": d0 + dt.timedelta(days=i + 2),
                "log_ret_1d": 0.001,
            }
            for i in range(40)
        ]
    )
    # ETF flow uses idx_avail_date strictly: date=Jan 10, idx_avail_date=Jan 15
    etf_flows = pl.DataFrame(
        [
            {
                "symbol": "EIDO",
                "date": dt.date(2026, 1, 10),
                "idx_avail_date": dt.date(2026, 1, 15),
                "nav": 20.0,
                "shares": 1e6,
                "assets": 2e7,
                "flow": 1e5,
                "source": "ishares",
                "flow_pct_aum": 0.01,
                "flow_pct_5d_sum": 0.02,
                "flow_pct_20d_sum": 0.09,
            },
            {
                "symbol": "IDX",
                "date": dt.date(2026, 1, 10),
                "idx_avail_date": dt.date(2026, 1, 18),
                "nav": 18.0,
                "shares": 1e6,
                "assets": 1.8e7,
                "flow": 1e5,
                "source": "vaneck",
                "flow_pct_aum": 0.01,
                "flow_pct_5d_sum": 0.01,
                "flow_pct_20d_sum": -0.04,
            },
        ]
    )
    pihps = pl.DataFrame(
        [
            {
                "date": dt.date(2026, 1, 10),
                "price_type": "traditional market",
                "n_items": 10,
                "food_price_index": 100.0,
                "mean_price_idr": 40000.0,
                "avail_date": dt.date(2026, 1, 12),
                "food_mom_21d": 0.025,
                "food_yoy_252d": 0.05,
            }
        ]
    )

    panel = build_multimodal_panel(
        candles, ksei, fund, fx, etf_flows, pihps, start_date=None
    )
    assert "EXCL.JK" not in panel["symbol"].to_list()

    before_ksei = panel.filter(pl.col("date") == dt.date(2026, 1, 19))
    assert before_ksei["foreign_pct_d3m"][0] is None
    on_ksei = panel.filter(pl.col("date") == dt.date(2026, 1, 20))
    assert on_ksei["foreign_pct_d3m"][0] == pytest.approx(0.22)

    before_eido = panel.filter(pl.col("date") == dt.date(2026, 1, 14))
    assert before_eido["eido_flow_pct_20d"][0] is None
    on_eido = panel.filter(pl.col("date") == dt.date(2026, 1, 15))
    assert on_eido["eido_flow_pct_20d"][0] == pytest.approx(0.09)

    before_fund = panel.filter(pl.col("date") == dt.date(2026, 1, 31))
    assert before_fund["roe_ann"][0] is None
    on_fund = panel.filter(pl.col("date") == dt.date(2026, 2, 1))
    assert on_fund["roe_ann"][0] == pytest.approx(0.21)


def test_cross_sectional_scores_top_drivers_and_caps():
    # Zero-variance date -> alpha_z == 0.0; varied date -> finite z-scores and quintiles 1..5
    df = pl.DataFrame(
        {
            "date": [dt.date(2026, 5, 1)] * 3 + [dt.date(2026, 5, 2)] * 10,
            "ticker": [f"A{i}.JK" for i in range(3)] + [f"B{i}.JK" for i in range(10)],
            "p_loss": [0.2, 0.2, 0.2] + [0.1 + 0.05 * i for i in range(10)],
            "p_neutral": [0.5, 0.5, 0.5] + [0.3] * 10,
            "p_profit": [0.3, 0.3, 0.3] + [0.6 - 0.05 * i for i in range(10)],
        }
    )
    scored = compute_cross_sectional_scores(df)
    d1 = scored.filter(pl.col("date") == dt.date(2026, 5, 1))
    assert all(v == 0.0 for v in d1["alpha_z"].to_list())
    assert all(1 <= c <= 5 for c in d1["confidence_1_5"].to_list())

    d2 = scored.filter(pl.col("date") == dt.date(2026, 5, 2))
    az = d2["alpha_z"].to_numpy()
    assert np.all(np.isfinite(az))
    assert float(np.mean(az)) == pytest.approx(0.0, abs=1e-9)
    assert float(np.std(az)) == pytest.approx(1.0, abs=1e-9)
    assert set(d2["confidence_1_5"].to_list()) == {1, 2, 3, 4, 5}

    contrib = np.array([0.02, -0.14, 0.09, -0.01, 0.31])
    names = ["f0", "foreign_pct_d3m", "roe_ann", "f3", "smart_vs_retail_d3m"]
    drv_json = format_top_drivers(contrib, names, top_k=3)
    parsed = json.loads(drv_json)
    assert len(parsed) == 3
    assert parsed[0] == "smart_vs_retail_d3m:+0.31"
    assert parsed[1] == "foreign_pct_d3m:-0.14"
    assert parsed[2] == "roe_ann:+0.09"

    # Cap OOS predictions to top 3 tickers by ADV20 x latest 2 dates
    adv_df = pl.DataFrame(
        {
            "ticker": [f"B{i}.JK" for i in range(10)],
            "adv20": [float(i * 100) for i in range(10)],
        }
    )
    oos_big = pl.DataFrame(
        {
            "date": [dt.date(2026, 5, d) for d in range(1, 6) for _ in range(10)],
            "ticker": [f"B{i}.JK" for _ in range(5) for i in range(10)],
        }
    )
    capped = cap_oos_predictions(oos_big, adv_df, max_tickers=3, max_dates=2)
    assert capped.height == 6
    assert set(capped["ticker"].to_list()) == {"B9.JK", "B8.JK", "B7.JK"}
    assert set(capped["date"].to_list()) == {dt.date(2026, 5, 4), dt.date(2026, 5, 5)}


def test_end_to_end_multimodal_bundle_and_idempotent_registry(tmp_path: pathlib.Path):
    pack_dir = tmp_path / "pack"
    artifacts_dir = tmp_path / "artifacts"
    state_db = tmp_path / "folium_state.db"
    _synthetic_pack(pack_dir, n_tickers=7, n_days=170)

    res = train_multimodal_research_bundle(
        pack_tables_dir=pack_dir,
        artifacts_dir=artifacts_dir,
        state_db=state_db,
        start_date=None,
        n_splits=3,
        max_tickers=4,
        max_dates=10,
    )
    # Re-run to verify idempotent registration (no UNIQUE collision)
    res2 = train_multimodal_research_bundle(
        pack_tables_dir=pack_dir,
        artifacts_dir=artifacts_dir,
        state_db=state_db,
        start_date=None,
        n_splits=3,
        max_tickers=4,
        max_dates=10,
    )

    bdir = pathlib.Path(res2["bundle_dir"])
    manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
    metrics = json.loads((bdir / "metrics.json").read_text(encoding="utf-8"))
    oos = pl.read_parquet(bdir / "oos_predictions.parquet")

    assert manifest["track"] == "research"
    assert manifest["model_id"] == "idx_multimodal_lgbm_v1"
    assert manifest["data_end_date"] <= "2026-12-28"
    assert manifest["features"] == MULTIMODAL_FEATURES
    assert "survivorship" in manifest["survivorship_pit_note"].lower()
    assert len(metrics["folds"]) == 3
    assert oos.height <= 40
    assert oos["ticker"].n_unique() <= 4
    assert oos["date"].n_unique() <= 10
    assert oos["date"].max() <= dt.date(2026, 12, 28)

    prob_sum = (oos["p_loss"] + oos["p_neutral"] + oos["p_profit"]).to_numpy()
    assert np.all(np.isfinite(prob_sum))
    assert np.allclose(prob_sum, 1.0, atol=1e-6)
    assert np.all(np.isfinite(oos["alpha_z"].to_numpy()))
    assert all(1 <= int(c) <= 5 for c in oos["confidence_1_5"].to_list())
    for raw_drv in oos["top_drivers"].to_list():
        drv = json.loads(raw_drv)
        assert isinstance(drv, list) and 1 <= len(drv) <= 3

    with sqlite3.connect(str(state_db)) as conn:
        rows = conn.execute(
            "SELECT version_id, model_type, track, stage FROM model_versions WHERE version_id = ?",
            ("idx_multimodal_lgbm_v1",),
        ).fetchall()
    assert rows == [("idx_multimodal_lgbm_v1", "lightgbm", "research", "staging")]
    assert res["model_id"] == res2["model_id"]
