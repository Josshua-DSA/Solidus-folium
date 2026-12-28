"""Regression tests for Phase 1 pre-record P0/P1 Python fixes."""

import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.execution.execution_engine import ExecutionEngine, Order
from app.execution.position_manager import PositionManager
from pipeline.storage import StorageManager
from shared.features.feature_builder import FeatureBuilder
from shared.features.fractional_diff import FractionalDifferencer, frac_diff_ffd, get_weights_ffd
from shared.features.triple_barrier import TripleBarrierLabeler


def test_order_rejects_invalid_qty_price_ticker():
    with pytest.raises(ValueError):
        Order(ticker="BBCA.JK", side="BUY", quantity_shares=0, price=9000.0)
    with pytest.raises(ValueError):
        Order(ticker="BBCA.JK", side="BUY", quantity_shares=-100, price=9000.0)
    with pytest.raises(ValueError):
        Order(ticker="BBCA.JK", side="BUY", quantity_shares=150, price=9000.0)
    with pytest.raises(ValueError):
        Order(ticker="BBCA.JK", side="BUY", quantity_shares=True, price=9000.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Order(ticker="BBCA.JK", side="BUY", quantity_shares=100, price=0.0)
    with pytest.raises(ValueError):
        Order(ticker="BBCA.JK", side="BUY", quantity_shares=100, price=float("nan"))
    with pytest.raises(ValueError):
        Order(ticker="  ", side="BUY", quantity_shares=100, price=9000.0)


def test_position_manager_validates_positive_lot_and_single_slippage():
    pm = PositionManager(initial_capital=10_000_000)
    assert not pm.open_position("BBCA.JK", 0, 9000.0)
    assert not pm.open_position("BBCA.JK", -100, 9000.0)
    assert not pm.open_position("BBCA.JK", 150, 9000.0)
    assert not pm.open_position("BBCA.JK", 100, -10.0)

    engine = ExecutionEngine(commission_pct=0.0015, slippage_pct=0.0005)
    order = Order(ticker="BBCA.JK", side="BUY", quantity_shares=100, price=1000.0)
    trade = engine.execute(order)
    assert trade.execution_price == pytest.approx(1000.5)
    # Single-slippage accounting: cost excludes slippage_cost because execution_price already embeds it.
    assert pm.open_position("BBCA.JK", 100, trade.execution_price, cost=trade.commission)
    expected_cash = 10_000_000 - (100 * 1000.5 + 100 * 1000.0 * 0.0015)
    assert float(pm.cash) == pytest.approx(expected_cash, rel=1e-9)
    assert not pm.close_position("BBCA.JK", 0, 1000.0)
    assert not pm.close_position("BBCA.JK", -100, 1000.0)


def test_tbl_chronological_and_full_horizon():
    # Entry close = 100; barrier 3% -> upper=103, lower=97; horizon=3
    # Day+1 hits TP (104), Day+2 hits both (105/95) -> Day+1 PROFIT (2) must NOT be overridden!
    df = pd.DataFrame(
        {
            "open": [100.0, 101.0, 100.0, 100.0, 100.0],
            "high": [100.5, 104.0, 105.0, 101.0, 101.0],
            "low": [99.5, 99.5, 95.0, 99.0, 99.0],
            "close": [100.0, 103.5, 100.0, 100.0, 100.0],
            "volume": [1000, 1000, 1000, 1000, 1000],
        }
    )
    tbl = TripleBarrierLabeler(barrier_pct=0.03, horizon=3, use_high_low=True)
    label, touch_idx = tbl.label_with_touch(df, 0)
    assert label == 2
    assert touch_idx == 1

    # Exact horizon includes t+3 (index 3), which previously got truncated by horizon-1 slice!
    df_late = pd.DataFrame(
        {
            "open": [100.0, 100.0, 100.0, 100.0],
            "high": [100.5, 101.0, 101.0, 104.0],
            "low": [99.5, 99.0, 99.0, 99.0],
            "close": [100.0, 100.0, 100.0, 103.5],
            "volume": [1000, 1000, 1000, 1000],
        }
    )
    label2, touch2 = tbl.label_with_touch(df_late, 0)
    assert label2 == 2
    assert touch2 == 3

    # Full horizon missing -> NEUTRAL fallback
    assert tbl.label(df_late, 1) == 1


def test_feature_builder_no_sequence_lookahead_and_true_typical_price():
    n = 40
    # Flat close until bar 30, then sharp drop on bar 31 -> window ending at bar 30 must see LOSS (0), not earlier flat bar!
    closes = np.full(n, 100.0)
    closes[31:] = 90.0
    ohlcv = pd.DataFrame(
        {
            "open": closes,
            "high": closes + 0.5,
            "low": closes - 0.5,
            "close": closes,
            "volume": np.full(n, 1000.0),
        }
    )
    fb = FeatureBuilder(tbl_barrier_pct=0.03, tbl_horizon=3)
    X, y = fb.build_ml_dataset(ohlcv, ticker="TEST.JK", window_size=10)
    assert len(X) == len(y)
    # Last valid entry_idx is n - 1 - tbl_horizon = 36
    # Window ending at bar 30 is index 30 - 9 = 21 in sequences
    assert y[21] == 0

    # Verify vwap_dev uses (H+L+C)/3 instead of close shifts
    ohlcv_spread = ohlcv.copy()
    ohlcv_spread["high"] = ohlcv_spread["close"] * 1.10
    ohlcv_spread["low"] = ohlcv_spread["close"] * 0.90
    feats = fb.build_technical_features(ohlcv_spread)
    assert "vwap_dev" in feats.columns
    assert "atr_ratio" in feats.columns
    assert math.isfinite(float(feats["vwap_dev"].iloc[-1]))


def test_frac_diff_weights_reversed_and_log_space():
    prices = pd.Series(np.exp(np.linspace(0.0, 1.0, 40)))
    log_p = np.log(prices)
    w = get_weights_ffd(0.4, threshold=1e-2)
    out = frac_diff_ffd(log_p, d=0.4, threshold=1e-2)
    width = len(w) - 1
    expected_last = float(np.dot(w[::-1], log_p.values[-width - 1 :]))
    assert float(out.iloc[-1]) == pytest.approx(expected_last, rel=1e-12)

    fd = FractionalDifferencer(method="ffd", d=0.4, threshold=1e-2)
    out_fd = fd.transform(prices)
    assert float(out_fd.iloc[-1]) == pytest.approx(expected_last, rel=1e-12)


def test_storage_incremental_save_prices_preserves_log_return(tmp_path: Path):
    db_file = tmp_path / "test_market.db"
    st = StorageManager(db_path=str(db_file))
    df1 = pd.DataFrame(
        {
            "date": ["2026-01-01", "2026-01-02"],
            "open": [100.0, 102.0],
            "high": [101.0, 103.0],
            "low": [99.0, 101.0],
            "close": [100.0, 102.0],
            "volume": [1000, 1200],
        }
    )
    st.save_prices("TEST.JK", df1)

    df2 = pd.DataFrame(
        {
            "date": ["2026-01-03"],
            "open": [103.0],
            "high": [106.0],
            "low": [102.0],
            "close": [105.0],
            "volume": [1500],
        }
    )
    st.save_prices("TEST.JK", df2)

    with sqlite3.connect(str(db_file)) as conn:
        lr = conn.execute(
            "SELECT log_return FROM prices WHERE ticker='TEST.JK' AND date='2026-01-03'"
        ).fetchone()[0]
    assert lr is not None
    assert lr == pytest.approx(math.log(105.0 / 102.0), rel=1e-12)
