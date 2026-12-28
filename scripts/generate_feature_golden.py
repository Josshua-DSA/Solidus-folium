#!/usr/bin/env python3
"""Generate canonical spec/feature_spec.json and golden OHLCV/feature Parquets.

Extracts 3 real IDX tickers x 300 bars read-only from data/ihsg_trading.db
so both Rust (`folium-features`) and Python (`ml_lab`) validate exact numeric
parity (<1e-6) and identical NaN masks and feature_schema_hash.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sqlite3

import numpy as np
import pandas as pd
import polars as pl

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC_DIR = REPO_ROOT / "spec"
DB_PATH = REPO_ROOT / "data" / "ihsg_trading.db"

FEATURE_NAMES = [f"lag_{i}" for i in range(1, 21)] + [
    "vol_5",
    "vol_20",
    "rsi_14",
    "mean_10",
    "atr_ratio",
    "bb_pos",
    "vwap_dev",
    "obv_slope",
    "macd",
]


def compute_canonical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Reference implementation matching spec/feature_spec.json v1.0.0 exactly."""
    close = df["close"].astype(np.float64)
    high = df["high"].astype(np.float64)
    low = df["low"].astype(np.float64)
    volume = df["volume"].astype(np.float64)

    out = pd.DataFrame(index=df.index)
    log_ret = np.log(close / close.shift(1))

    for lag in range(1, 21):
        out[f"lag_{lag}"] = log_ret.shift(lag)

    out["vol_5"] = log_ret.rolling(window=5).std(ddof=1)
    out["vol_20"] = log_ret.rolling(window=20).std(ddof=1)

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    out["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))

    out["mean_10"] = log_ret.rolling(window=10).mean()

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=14).mean()
    out["atr_ratio"] = atr / (close + 1e-10)

    sma20 = close.rolling(window=20).mean()
    std20 = close.rolling(window=20).std(ddof=1)
    upper = sma20 + 2.0 * std20
    lower = sma20 - 2.0 * std20
    out["bb_pos"] = (close - lower) / (upper - lower + 1e-10)

    typical = (high + low + close) / 3.0
    vol20 = volume.rolling(window=20).sum()
    vwap = (typical * volume).rolling(window=20).sum() / (vol20 + 1e-10)
    out["vwap_dev"] = (close - vwap) / (vwap + 1e-10)

    direction = np.sign(close.diff())
    obv = (direction * volume).cumsum()
    out["obv_slope"] = obv.diff(20)

    ema_fast = close.ewm(span=12, adjust=False).mean()
    ema_slow = close.ewm(span=26, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    out["macd"] = macd_line - signal_line

    return out[FEATURE_NAMES]


def main() -> None:
    SPEC_DIR.mkdir(parents=True, exist_ok=True)

    spec_body = {
        "schema_version": "1.0.0",
        "feature_names": FEATURE_NAMES,
        "conventions": {
            "log_return": "ln(close_t / close_{t-1})",
            "rolling_std_ddof": 1,
            "epsilon": 1e-10,
            "rsi_method": "sma_rolling_mean",
            "rsi_period": 14,
            "atr_period": 14,
            "atr_ratio": "atr_14 / (close + 1e-10)",
            "bb_window": 20,
            "bb_num_std": 2.0,
            "vwap_window": 20,
            "typical_price": "(high + low + close) / 3.0",
            "obv_slope_window": 20,
            "macd_fast": 12,
            "macd_slow": 26,
            "macd_signal": 9,
            "macd_adjust": False,
            "macd_seed": "close[0]",
            "warmup_policy": "nan",
        },
        "lookback_bars_required": 21,
        "tbl_defaults": {
            "barrier_pct": 0.03,
            "horizon": 5,
            "labels": {"0": "LOSS", "1": "NEUTRAL", "2": "PROFIT"},
        },
    }
    canonical_json = json.dumps(spec_body, sort_keys=True, separators=(",", ":"))
    schema_hash = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    spec_out = {**spec_body, "feature_schema_hash": schema_hash}
    (SPEC_DIR / "feature_spec.json").write_text(
        json.dumps(spec_out, indent=2) + "\n", encoding="utf-8"
    )

    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        candidates = conn.execute(
            """
            SELECT ticker, COUNT(*) AS cnt
            FROM prices
            WHERE open > 0 AND high > 0 AND low > 0 AND close > 0 AND volume >= 0
            GROUP BY ticker
            HAVING cnt >= 300
            ORDER BY ticker
            """
        ).fetchall()
        chosen = [r[0] for r in candidates[:3]]
        assert len(chosen) == 3, f"Expected 3 tickers with >=300 bars, got {chosen}"

        ohlcv_frames = []
        feat_frames = []
        for t in chosen:
            df = pd.read_sql_query(
                """
                SELECT date, ticker, open, high, low, close, volume
                FROM prices
                WHERE ticker = ?
                  AND open > 0 AND high > 0 AND low > 0 AND close > 0 AND volume >= 0
                ORDER BY date ASC
                """,
                conn,
                params=[t],
            )
            df = df.tail(300).reset_index(drop=True)
            feats = compute_canonical_features(df)
            ohlcv_frames.append(df)
            feat_df = pd.concat([df[["date", "ticker"]], feats], axis=1)
            feat_frames.append(feat_df)
    finally:
        conn.close()

    ohlcv_all = pd.concat(ohlcv_frames, ignore_index=True)
    feats_all = pd.concat(feat_frames, ignore_index=True)

    pl.from_pandas(ohlcv_all).write_parquet(
        SPEC_DIR / "golden_ohlcv.parquet", compression="zstd", compression_level=6
    )
    pl.from_pandas(feats_all).write_parquet(
        SPEC_DIR / "golden_features_expected.parquet", compression="zstd", compression_level=6
    )
    print(f"schema_hash={schema_hash}")
    print(f"tickers={chosen} rows={len(ohlcv_all)}")


if __name__ == "__main__":
    main()
