#!/usr/bin/env python3
"""Generate canonical spec/feature_spec.json and golden OHLCV/feature Parquets.

Extracts 3 real IDX tickers x 300 bars read-only from data/ihsg_trading.db
so both Rust (`folium-features`) and Python (`ml_lab`) validate exact numeric
parity (<1e-6) and identical NaN masks and feature_schema_hash.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sqlite3

import numpy as np
import polars as pl

try:
    import pandas as pd
except ImportError:  # v2-only runs in ml_lab/.venv without pandas
    pd = None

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


SEQ_FEATURE_NAMES_V2 = [
    "log_ret_1d",
    "hl_range",
    "co_body",
    "wick_imbalance",
    "vol_log_z20",
    "fracdiff_d04",
    "fracdiff_d06",
    "dist_ema20",
    "dist_ema60",
    "parkinson_vol_10",
    "rel_ret_vs_mkt_1d",
    "mkt_breadth_50d",
]

TAB_CONTINUOUS_NAMES_V2 = [
    "ret_5d",
    "ret_20d",
    "ret_60d",
    "mom_60_5",
    "drawdown_60d",
    "rsi_14_norm",
    "atr_ratio_14",
    "vol_ratio_5_20",
    "cs_rank_ret_20d",
    "cs_rank_vol_20d",
    "ksei_foreign_pct",
    "ksei_local_retail_pct",
    "ksei_foreign_d3m",
    "ksei_smart_vs_retail_d3m",
    "pit_roe_ann",
    "pit_net_margin",
    "pit_debt_to_equity",
    "pit_earnings_yield",
    "mkt_breadth_50d",
    "mkt_mom_20d",
    "usdidr_ret_20d",
    "eido_ret_20d",
    "brent_ret_20d",
    "us_10y_2y_spread",
]

TAB_FEATURE_NAMES_V2 = TAB_CONTINUOUS_NAMES_V2 + [
    f"mask_{name}" for name in TAB_CONTINUOUS_NAMES_V2
]

TAB_CTX_FLOAT_FIELDS_V2 = [
    "cs_rank_ret_20d",
    "cs_rank_vol_20d",
    "ksei_foreign_pct",
    "ksei_local_retail_pct",
    "ksei_foreign_d3m",
    "ksei_smart_vs_retail_d3m",
    "pit_roe_ann",
    "pit_net_margin",
    "pit_debt_to_equity",
    "pit_earnings_yield",
    "mkt_breadth_50d",
    "mkt_mom_20d",
    "usdidr_ret_20d",
    "eido_ret_20d",
    "brent_ret_20d",
    "us_10y_2y_spread",
]


def _weights_ffd_fixed_ref(d: float, width: int = 40) -> np.ndarray:
    w = np.empty(width, dtype=np.float64)
    if width == 0:
        return w
    w[0] = 1.0
    for k in range(1, width):
        w[k] = -w[k - 1] * (d - k + 1.0) / float(k)
    return w


def _fracdiff_ffd_fixed_ref(close: np.ndarray, d: float, width: int = 40) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if width == 0 or n < width:
        return out
    w_rev = _weights_ffd_fixed_ref(d, width)[::-1]
    for i in range(width - 1, n):
        seg = close[i + 1 - width : i + 1]
        if not np.all(np.isfinite(seg)) or np.any(seg <= 0.0):
            continue
        out[i] = float(np.dot(w_rev, np.log(seg)))
    return out


def compute_canonical_v2_reference(
    open_p: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    mkt_ret_1d: np.ndarray,
    mkt_breadth_50d: np.ndarray,
    tab_ctx: dict[str, float | bool | None],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Independent numpy/polars reference for spec/feature_spec_v2.json v2.0.0."""
    eps = 1e-10
    open_p = np.asarray(open_p, dtype=np.float64)
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    close = np.asarray(close, dtype=np.float64)
    volume = np.asarray(volume, dtype=np.float64)
    n = len(close)

    log_ret_arr = np.full(n, np.nan, dtype=np.float64)
    for i in range(1, n):
        if math.isfinite(close[i - 1]) and math.isfinite(close[i]) and close[i - 1] > 0.0 and close[i] > 0.0:
            log_ret_arr[i] = float(np.clip(math.log(close[i] / close[i - 1]), -0.35, 0.35))

    hl_range = (high - low) / (close + eps)
    co_body = (close - open_p) / (open_p + eps)
    wick_imbalance = ((close - low) - (high - close)) / (high - low + eps)

    lv = np.where(np.isfinite(volume), np.log(np.maximum(volume, 0.0) + 1.0), np.nan)
    lv_s = pl.Series("lv", lv)
    lv_mean = lv_s.rolling_mean(window_size=20).to_numpy()
    lv_std = lv_s.rolling_std(window_size=20, ddof=1).to_numpy()
    vol_log_z20 = np.full(n, np.nan, dtype=np.float64)
    for i in range(19, n):
        if lv_mean[i] is not None and lv_std[i] is not None and math.isfinite(lv_mean[i]) and math.isfinite(lv_std[i]):
            if lv_std[i] > 1e-6:
                vol_log_z20[i] = float(np.clip((lv[i] - lv_mean[i]) / (lv_std[i] + 1e-6), -5.0, 5.0))
            else:
                vol_log_z20[i] = 0.0

    fracdiff_d04 = _fracdiff_ffd_fixed_ref(close, 0.4, 40)
    fracdiff_d06 = _fracdiff_ffd_fixed_ref(close, 0.6, 40)

    c_s = pl.Series("c", close)
    ema20 = c_s.ewm_mean(span=20, adjust=False, ignore_nulls=False).to_numpy()
    ema60 = c_s.ewm_mean(span=60, adjust=False, ignore_nulls=False).to_numpy()
    dist_ema20 = close / ema20 - 1.0
    dist_ema60 = close / ema60 - 1.0

    pk_term = (np.log(np.maximum(high, eps) / np.maximum(low, eps)) ** 2) / (4.0 * math.log(2.0))
    pk_mean = pl.Series("pk", pk_term).rolling_mean(window_size=10).to_numpy()
    parkinson_vol_10 = np.full(n, np.nan, dtype=np.float64)
    for i in range(9, n):
        if pk_mean[i] is not None and math.isfinite(pk_mean[i]) and pk_mean[i] >= 0.0:
            parkinson_vol_10[i] = math.sqrt(float(pk_mean[i]))

    rel_ret_vs_mkt_1d = np.full(n, np.nan, dtype=np.float64)
    mkt_breadth_ch = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if math.isfinite(log_ret_arr[i]):
            if math.isfinite(mkt_ret_1d[i]):
                rel_ret_vs_mkt_1d[i] = log_ret_arr[i] - mkt_ret_1d[i]
            else:
                rel_ret_vs_mkt_1d[i] = 0.0
        if math.isfinite(mkt_breadth_50d[i]):
            mkt_breadth_ch[i] = mkt_breadth_50d[i] - 0.5

    seq_cols: dict[str, np.ndarray] = {
        "log_ret_1d": log_ret_arr,
        "hl_range": hl_range,
        "co_body": co_body,
        "wick_imbalance": wick_imbalance,
        "vol_log_z20": vol_log_z20,
        "fracdiff_d04": fracdiff_d04,
        "fracdiff_d06": fracdiff_d06,
        "dist_ema20": dist_ema20,
        "dist_ema60": dist_ema60,
        "parkinson_vol_10": parkinson_vol_10,
        "rel_ret_vs_mkt_1d": rel_ret_vs_mkt_1d,
        "mkt_breadth_50d": mkt_breadth_ch,
    }

    tab = np.zeros(48, dtype=np.float64)

    def _set_tab(idx: int, val: float | None, lo: float | None = None, hi: float | None = None) -> None:
        if val is not None and math.isfinite(val):
            v = float(val)
            if lo is not None and hi is not None:
                v = float(np.clip(v, lo, hi))
            tab[idx] = v
            tab[24 + idx] = 1.0

    last = n - 1
    _set_tab(0, close[last] / close[last - 5] - 1.0, -1.0, 2.0)
    _set_tab(1, close[last] / close[last - 20] - 1.0, -1.0, 3.0)
    _set_tab(2, close[last] / close[last - 60] - 1.0, -1.0, 5.0)
    _set_tab(3, close[last - 5] / close[last - 60] - 1.0, -1.0, 5.0)
    _set_tab(4, close[last] / float(np.max(close[last - 59 : last + 1])) - 1.0, -1.0, 0.0)

    delta = np.full(n, np.nan, dtype=np.float64)
    if n > 1:
        delta[1:] = close[1:] - close[:-1]
    gain = np.where(np.isnan(delta), np.nan, np.maximum(delta, 0.0))
    loss = np.where(np.isnan(delta), np.nan, np.maximum(-delta, 0.0))
    avg_gain = float(np.mean(gain[last - 13 : last + 1]))
    avg_loss = float(np.mean(loss[last - 13 : last + 1]))
    if math.isfinite(avg_gain) and math.isfinite(avg_loss):
        rsi = 100.0 - (100.0 / (1.0 + avg_gain / (avg_loss + eps)))
        _set_tab(5, (rsi - 50.0) / 50.0)

    tr = np.full(n, np.nan, dtype=np.float64)
    if n > 0:
        tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
    atr14 = float(np.mean(tr[last - 13 : last + 1]))
    if math.isfinite(atr14):
        _set_tab(6, atr14 / (close[last] + eps))

    vol5 = float(np.std(log_ret_arr[last - 4 : last + 1], ddof=1))
    vol20 = float(np.std(log_ret_arr[last - 19 : last + 1], ddof=1))
    if math.isfinite(vol5) and math.isfinite(vol20):
        _set_tab(7, vol5 / (vol20 + eps) - 1.0, -1.0, 4.0)

    def _ctx_f(name: str) -> float | None:
        v = tab_ctx.get(name)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    _set_tab(8, _ctx_f("cs_rank_ret_20d"))
    _set_tab(9, _ctx_f("cs_rank_vol_20d"))
    _set_tab(10, _ctx_f("ksei_foreign_pct"))
    _set_tab(11, _ctx_f("ksei_local_retail_pct"))
    _set_tab(12, _ctx_f("ksei_foreign_d3m"))
    _set_tab(13, _ctx_f("ksei_smart_vs_retail_d3m"))
    _set_tab(14, _ctx_f("pit_roe_ann"), -2.0, 2.0)
    _set_tab(15, _ctx_f("pit_net_margin"), -2.0, 2.0)
    _set_tab(16, _ctx_f("pit_debt_to_equity"), 0.0, 10.0)
    ey = _ctx_f("pit_earnings_yield")
    quarantined = bool(tab_ctx.get("pit_earnings_yield_quarantined", False))
    if not quarantined and ey is not None and math.isfinite(ey) and abs(ey) <= 2.0:
        _set_tab(17, ey)
    mb = _ctx_f("mkt_breadth_50d")
    if mb is not None and math.isfinite(mb):
        _set_tab(18, mb - 0.5)
    _set_tab(19, _ctx_f("mkt_mom_20d"))
    _set_tab(20, _ctx_f("usdidr_ret_20d"))
    _set_tab(21, _ctx_f("eido_ret_20d"))
    _set_tab(22, _ctx_f("brent_ret_20d"))
    _set_tab(23, _ctx_f("us_10y_2y_spread"))

    return seq_cols, tab


def generate_v2_spec_and_golden() -> None:
    """Write spec/feature_spec_v2.json and spec/golden_features_v2_expected.parquet."""
    SPEC_DIR.mkdir(parents=True, exist_ok=True)
    canonical_payload = {
        "schema_version": "2.0.0",
        "seq_len": 120,
        "seq_channels": 12,
        "seq_feature_names": SEQ_FEATURE_NAMES_V2,
        "tab_feature_names": TAB_FEATURE_NAMES_V2,
        "conventions": {
            "log_ret_clip": [-0.35, 0.35],
            "vol_z_window": 20,
            "vol_z_clip": [-5.0, 5.0],
            "vol_z_min_std": 1e-6,
            "rolling_std_ddof": 1,
            "epsilon": 1e-10,
            "ffd_width": 40,
            "ffd_d_values": [0.4, 0.6],
            "ema_spans": [20, 60],
            "ema_adjust": False,
            "ema_seed": "close[0]",
            "parkinson_window": 10,
            "rsi_method": "sma_rolling_mean",
            "rsi_period": 14,
            "atr_period": 14,
            "breadth_shift": -0.5,
            "lookback_bars_v2": 180,
            "non_finite_policy": "zero_after_warmup",
            "tab_continuous_count": 24,
            "tab_mask_count": 24,
        },
        "target_profile_a": {
            "horizon": 10,
            "tp_atr_mult": 1.5,
            "sl_atr_mult": 3.0,
            "atr_window": 14,
            "min_adv20_idr": 1000000000.0,
            "min_close_idr": 200.0,
            "min_breadth_50d": 0.45,
        },
    }
    canonical_json = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":"))
    schema_hash_v2 = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    spec_out = {
        **canonical_payload,
        "tab_dim": 48,
        "lookback_bars_required": 180,
        "feature_schema_hash": schema_hash_v2,
    }
    (SPEC_DIR / "feature_spec_v2.json").write_text(
        json.dumps(spec_out, indent=2) + "\n", encoding="utf-8"
    )

    ohlcv = pl.read_parquet(SPEC_DIR / "golden_ohlcv.parquet").sort(["ticker", "date"])
    tickers = ohlcv["ticker"].unique(maintain_order=True).to_list()
    assert len(tickers) == 3, f"Expected 3 tickers in golden_ohlcv.parquet, got {tickers}"

    # Deterministic per-ticker tabular contexts covering valid, missing, >2.0, and quarantined EY.
    tab_contexts: dict[str, dict[str, float | bool | None]] = {
        tickers[0]: {
            "cs_rank_ret_20d": 0.42,
            "cs_rank_vol_20d": -0.18,
            "ksei_foreign_pct": 0.31,
            "ksei_local_retail_pct": 0.24,
            "ksei_foreign_d3m": 0.025,
            "ksei_smart_vs_retail_d3m": 0.041,
            "pit_roe_ann": 0.19,
            "pit_net_margin": 0.14,
            "pit_debt_to_equity": 1.35,
            "pit_earnings_yield": 0.085,
            "pit_earnings_yield_quarantined": False,
            "mkt_breadth_50d": 0.58,
            "mkt_mom_20d": 0.032,
            "usdidr_ret_20d": 0.011,
            "eido_ret_20d": 0.027,
            "brent_ret_20d": -0.045,
            "us_10y_2y_spread": 0.35,
        },
        tickers[1]: {
            "cs_rank_ret_20d": -0.65,
            "cs_rank_vol_20d": 0.77,
            "ksei_foreign_pct": None,
            "ksei_local_retail_pct": None,
            "ksei_foreign_d3m": None,
            "ksei_smart_vs_retail_d3m": None,
            "pit_roe_ann": 2.75,  # clamped to 2.0
            "pit_net_margin": -2.4,  # clamped to -2.0
            "pit_debt_to_equity": 12.5,  # clamped to 10.0
            "pit_earnings_yield": 2.5,  # |ey| > 2.0 -> 0.0, mask 0.0
            "pit_earnings_yield_quarantined": False,
            "mkt_breadth_50d": 0.41,
            "mkt_mom_20d": -0.021,
            "usdidr_ret_20d": None,
            "eido_ret_20d": -0.015,
            "brent_ret_20d": 0.062,
            "us_10y_2y_spread": -0.12,
        },
        tickers[2]: {
            "cs_rank_ret_20d": 0.05,
            "cs_rank_vol_20d": -0.52,
            "ksei_foreign_pct": 0.55,
            "ksei_local_retail_pct": 0.12,
            "ksei_foreign_d3m": -0.012,
            "ksei_smart_vs_retail_d3m": 0.008,
            "pit_roe_ann": -0.05,
            "pit_net_margin": 0.03,
            "pit_debt_to_equity": -0.4,  # clamped to 0.0
            "pit_earnings_yield": 0.12,
            "pit_earnings_yield_quarantined": True,  # quarantined -> 0.0, mask 0.0
            "mkt_breadth_50d": 0.62,
            "mkt_mom_20d": 0.044,
            "usdidr_ret_20d": -0.007,
            "eido_ret_20d": 0.019,
            "brent_ret_20d": None,
            "us_10y_2y_spread": 0.18,
        },
    }

    frames: list[pl.DataFrame] = []
    for t_idx, ticker in enumerate(tickers):
        part = ohlcv.filter(pl.col("ticker") == ticker).sort("date")
        n = part.height
        assert n >= 180, f"{ticker} has only {n} bars (< 180)"
        idx = np.arange(n, dtype=np.float64)
        mkt_ret = 0.008 * np.sin((idx + t_idx * 11.0) * 0.17)
        mkt_breadth = 0.5 + 0.25 * np.cos((idx + t_idx * 7.0) * 0.09)
        # Inject gaps so fallback to 0.0 is tested in golden fixtures.
        mkt_ret[0] = np.nan
        mkt_ret[180 + t_idx * 3] = np.nan
        mkt_breadth[5] = np.nan
        mkt_breadth[185 + t_idx * 4] = np.nan
        ctx = tab_contexts[ticker]
        mkt_breadth[-1] = float(ctx["mkt_breadth_50d"])  # align final bar with tab context

        seq_cols, tab_vec = compute_canonical_v2_reference(
            part["open"].to_numpy(),
            part["high"].to_numpy(),
            part["low"].to_numpy(),
            part["close"].to_numpy(),
            part["volume"].to_numpy(),
            mkt_ret,
            mkt_breadth,
            ctx,
        )

        data: dict[str, object] = {
            "date": part["date"],
            "ticker": part["ticker"],
            "mkt_ret_1d": mkt_ret,
            "mkt_breadth_50d": mkt_breadth,
        }
        for name in SEQ_FEATURE_NAMES_V2:
            data[f"seq_{name}"] = seq_cols[name]

        for fname in TAB_CTX_FLOAT_FIELDS_V2:
            col = np.full(n, np.nan, dtype=np.float64)
            v = ctx[fname]
            if v is not None:
                col[-1] = float(v)
            data[f"tab_ctx_{fname}"] = col
        q_col = np.zeros(n, dtype=np.bool_)
        q_col[-1] = bool(ctx["pit_earnings_yield_quarantined"])
        data["tab_ctx_pit_earnings_yield_quarantined"] = q_col

        for j, tname in enumerate(TAB_FEATURE_NAMES_V2):
            col = np.full(n, np.nan, dtype=np.float32)
            col[-1] = np.float32(tab_vec[j])
            data[f"tab_{tname}"] = col

        frames.append(pl.DataFrame(data))

    out_df = pl.concat(frames, how="vertical")
    out_df.write_parquet(
        SPEC_DIR / "golden_features_v2_expected.parquet",
        compression="zstd",
        compression_level=6,
    )
    print(f"schema_hash_v2={schema_hash_v2}")
    print(f"v2_tickers={tickers} rows={len(out_df)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate canonical feature specs and goldens.")
    parser.add_argument(
        "--v2-only",
        action="store_true",
        help="Generate only v2.0.0 spec and golden parquet without modifying v1.0.0 files.",
    )
    parser.add_argument(
        "--with-v2",
        action="store_true",
        help="Generate both v1.0.0 and v2.0.0 specs and golden parquets.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.v2_only:
        generate_v2_spec_and_golden()
    else:
        main()
        if args.with_v2:
            generate_v2_spec_and_golden()
