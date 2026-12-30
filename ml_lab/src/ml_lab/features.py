"""Canonical 29-feature computation matching spec/feature_spec.json v1.0.0."""
from __future__ import annotations

import json
import math
import pathlib
from typing import Any

import numpy as np
import polars as pl

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
FEATURE_SPEC_PATH = REPO_ROOT / "spec" / "feature_spec.json"


def load_feature_spec(path: pathlib.Path | None = None) -> dict[str, Any]:
    spec_file = path or FEATURE_SPEC_PATH
    return json.loads(spec_file.read_text(encoding="utf-8"))


_SPEC = load_feature_spec()
FEATURE_NAMES: list[str] = list(_SPEC["feature_names"])
FEATURE_SCHEMA_HASH: str = str(_SPEC["feature_schema_hash"])
FEATURE_SPEC_VERSION: str = str(_SPEC["schema_version"])
LOOKBACK_BARS_REQUIRED: int = int(_SPEC["lookback_bars_required"])


def _rolling_mean(arr: np.ndarray, window: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(window - 1, n):
        seg = arr[i - window + 1 : i + 1]
        if np.isnan(seg).any():
            continue
        out[i] = float(np.mean(seg))
    return out


def _rolling_std_ddof1(arr: np.ndarray, window: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(window - 1, n):
        seg = arr[i - window + 1 : i + 1]
        if np.isnan(seg).any():
            continue
        out[i] = float(np.std(seg, ddof=1))
    return out


def _rolling_sum(arr: np.ndarray, window: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(window - 1, n):
        seg = arr[i - window + 1 : i + 1]
        if np.isnan(seg).any():
            continue
        out[i] = float(np.sum(seg))
    return out


def _ewm_adjust_false(arr: np.ndarray, span: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out
    alpha = 2.0 / (span + 1.0)
    out[0] = arr[0]
    for i in range(1, n):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def compute_features_single(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
) -> np.ndarray:
    """Compute [N, 29] float64 canonical technical feature matrix for one ticker."""
    eps = 1e-10
    n = len(close)
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    close = np.asarray(close, dtype=np.float64)
    volume = np.asarray(volume, dtype=np.float64)

    out = np.full((n, len(FEATURE_NAMES)), np.nan, dtype=np.float64)
    if n == 0:
        return out

    log_ret = np.full(n, np.nan, dtype=np.float64)
    for i in range(1, n):
        if close[i - 1] > 0.0 and close[i] > 0.0:
            log_ret[i] = math.log(close[i] / close[i - 1])

    for lag in range(1, 21):
        if lag < n:
            out[lag:, lag - 1] = log_ret[: n - lag]

    out[:, 20] = _rolling_std_ddof1(log_ret, 5)
    out[:, 21] = _rolling_std_ddof1(log_ret, 20)

    delta = np.full(n, np.nan, dtype=np.float64)
    if n > 1:
        delta[1:] = close[1:] - close[:-1]
    gain = np.where(np.isnan(delta), np.nan, np.maximum(delta, 0.0))
    loss = np.where(np.isnan(delta), np.nan, np.maximum(-delta, 0.0))
    avg_gain = _rolling_mean(gain, 14)
    avg_loss = _rolling_mean(loss, 14)
    rs = avg_gain / (avg_loss + eps)
    out[:, 22] = 100.0 - (100.0 / (1.0 + rs))

    out[:, 23] = _rolling_mean(log_ret, 10)

    tr = np.full(n, np.nan, dtype=np.float64)
    if n > 0:
        tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr1 = high[i] - low[i]
        tr2 = abs(high[i] - close[i - 1])
        tr3 = abs(low[i] - close[i - 1])
        tr[i] = max(tr1, tr2, tr3)
    atr = _rolling_mean(tr, 14)
    out[:, 24] = atr / (close + eps)

    sma20 = _rolling_mean(close, 20)
    std20 = _rolling_std_ddof1(close, 20)
    upper = sma20 + 2.0 * std20
    lower = sma20 - 2.0 * std20
    out[:, 25] = (close - lower) / (upper - lower + eps)

    typical = (high + low + close) / 3.0
    vol20 = _rolling_sum(volume, 20)
    vwap = _rolling_sum(typical * volume, 20) / (vol20 + eps)
    out[:, 26] = (close - vwap) / (vwap + eps)

    obv = np.full(n, np.nan, dtype=np.float64)
    if n > 1:
        signed_vol = np.sign(delta[1:]) * volume[1:]
        obv[1:] = np.cumsum(signed_vol)
    if n > 20:
        out[20:, 27] = obv[20:] - obv[: n - 20]

    ema_fast = _ewm_adjust_false(close, 12)
    ema_slow = _ewm_adjust_false(close, 26)
    macd_line = ema_fast - ema_slow
    signal_line = _ewm_adjust_false(macd_line, 9)
    out[:, 28] = macd_line - signal_line

    return out


def compute_features_df(ohlcv: pl.DataFrame) -> pl.DataFrame:
    """Compute canonical features grouped by ticker sorted chronologically."""
    df = ohlcv.sort(["ticker", "date"])
    parts: list[pl.DataFrame] = []
    for part in df.partition_by("ticker", maintain_order=True):
        mat = compute_features_single(
            part["high"].to_numpy(),
            part["low"].to_numpy(),
            part["close"].to_numpy(),
            part["volume"].to_numpy(),
        )
        feat_cols = {name: mat[:, idx] for idx, name in enumerate(FEATURE_NAMES)}
        parts.append(
            pl.concat(
                [part.select(["date", "ticker"]), pl.DataFrame(feat_cols)],
                how="horizontal",
            )
        )
    return pl.concat(parts, how="vertical") if parts else pl.DataFrame()
