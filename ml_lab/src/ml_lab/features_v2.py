"""Canonical v2.0.0 feature contract matching spec/feature_spec_v2.json."""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
from typing import Any, Mapping

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
FEATURE_SPEC_V2_PATH = REPO_ROOT / "spec" / "feature_spec_v2.json"

EPS: float = 1e-10
FFD_WIDTH: int = 40
TAB_CONTINUOUS_COUNT: int = 24
TAB_DIM: int = 48


def load_feature_spec_v2(path: pathlib.Path | None = None) -> dict[str, Any]:
    spec_file = path or FEATURE_SPEC_V2_PATH
    spec = json.loads(spec_file.read_text(encoding="utf-8"))
    canonical_payload = {
        "schema_version": spec["schema_version"],
        "seq_len": spec["seq_len"],
        "seq_channels": spec["seq_channels"],
        "seq_feature_names": spec["seq_feature_names"],
        "tab_feature_names": spec["tab_feature_names"],
        "conventions": spec["conventions"],
        "target_profile_a": spec["target_profile_a"],
    }
    expected_hash = hashlib.sha256(
        json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if spec.get("feature_schema_hash") != expected_hash:
        raise ValueError(
            f"feature_spec_v2 hash mismatch: file={spec.get('feature_schema_hash')} computed={expected_hash}"
        )
    return spec


_SPEC_V2 = load_feature_spec_v2()
SCHEMA_VERSION_V2: str = str(_SPEC_V2["schema_version"])
FEATURE_SCHEMA_HASH_V2: str = str(_SPEC_V2["feature_schema_hash"])
SEQ_LEN: int = int(_SPEC_V2["seq_len"])
SEQ_CHANNELS: int = int(_SPEC_V2["seq_channels"])
LOOKBACK_BARS_V2: int = int(_SPEC_V2["lookback_bars_required"])
SEQ_FEATURE_NAMES_V2: list[str] = list(_SPEC_V2["seq_feature_names"])
TAB_FEATURE_NAMES_V2: list[str] = list(_SPEC_V2["tab_feature_names"])
TAB_CONTINUOUS_NAMES_V2: list[str] = TAB_FEATURE_NAMES_V2[:TAB_CONTINUOUS_COUNT]


def get_weights_ffd_fixed(d: float, width: int = FFD_WIDTH) -> np.ndarray:
    """Compute fixed-width fractional differentiation weights (length == width)."""
    w = np.empty(width, dtype=np.float64)
    if width == 0:
        return w
    w[0] = 1.0
    for k in range(1, width):
        w[k] = -w[k - 1] * (d - k + 1.0) / float(k)
    return w


def frac_diff_ffd_fixed(close_prices: np.ndarray, d: float, width: int = FFD_WIDTH) -> np.ndarray:
    """Apply fixed-width FFD to ln(close_prices), independent of total array length."""
    close = np.asarray(close_prices, dtype=np.float64)
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if width == 0 or n < width:
        return out
    w_rev = get_weights_ffd_fixed(d, width)[::-1]
    for i in range(width - 1, n):
        seg = close[i + 1 - width : i + 1]
        if not np.all(np.isfinite(seg)) or np.any(seg <= 0.0):
            continue
        out[i] = float(np.dot(w_rev, np.log(seg)))
    return out


def _rolling_mean_finite(arr: np.ndarray, window: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if window == 0 or n < window:
        return out
    for i in range(window - 1, n):
        seg = arr[i + 1 - window : i + 1]
        if not np.all(np.isfinite(seg)):
            continue
        out[i] = float(np.mean(seg))
    return out


def _rolling_std_ddof1_finite(arr: np.ndarray, window: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if window < 2 or n < window:
        return out
    for i in range(window - 1, n):
        seg = arr[i + 1 - window : i + 1]
        if not np.all(np.isfinite(seg)):
            continue
        out[i] = float(np.std(seg, ddof=1))
    return out


def _ewm_adjust_false(arr: np.ndarray, span: int) -> np.ndarray:
    # shortcut: matches v1 seeding at close[0] without NaN-skipping.
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out
    alpha = 2.0 / (span + 1.0)
    out[0] = arr[0]
    for i in range(1, n):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def _compute_log_ret_1d(close: np.ndarray) -> np.ndarray:
    n = len(close)
    log_ret = np.full(n, np.nan, dtype=np.float64)
    for i in range(1, n):
        if (
            math.isfinite(close[i - 1])
            and math.isfinite(close[i])
            and close[i - 1] > 0.0
            and close[i] > 0.0
        ):
            v = math.log(close[i] / close[i - 1])
            log_ret[i] = -0.35 if v < -0.35 else (0.35 if v > 0.35 else v)
    return log_ret


def compute_v2_sequence_matrix(
    open_p: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    mkt_ret_1d: np.ndarray | None = None,
    mkt_breadth_50d: np.ndarray | None = None,
) -> np.ndarray:
    """Compute full [N, 12] float64 v2 sequence matrix with NaN during warmup."""
    open_a = np.asarray(open_p, dtype=np.float64)
    high_a = np.asarray(high, dtype=np.float64)
    low_a = np.asarray(low, dtype=np.float64)
    close_a = np.asarray(close, dtype=np.float64)
    vol_a = np.asarray(volume, dtype=np.float64)
    n = len(close_a)
    if not (len(open_a) == len(high_a) == len(low_a) == len(vol_a) == n):
        raise ValueError("OHLCV arrays must have identical length")

    mkt_ret = None if mkt_ret_1d is None else np.asarray(mkt_ret_1d, dtype=np.float64)
    mkt_br = None if mkt_breadth_50d is None else np.asarray(mkt_breadth_50d, dtype=np.float64)
    if mkt_ret is not None and len(mkt_ret) != n:
        raise ValueError("mkt_ret_1d length mismatch")
    if mkt_br is not None and len(mkt_br) != n:
        raise ValueError("mkt_breadth_50d length mismatch")

    out = np.full((n, SEQ_CHANNELS), np.nan, dtype=np.float64)
    if n == 0:
        return out

    log_ret = _compute_log_ret_1d(close_a)
    out[:, 0] = log_ret

    for i in range(n):
        o, h, l, c = open_a[i], high_a[i], low_a[i], close_a[i]
        if math.isfinite(h) and math.isfinite(l) and math.isfinite(c):
            out[i, 1] = (h - l) / (c + EPS)
            out[i, 3] = ((c - l) - (h - c)) / (h - l + EPS)
        if math.isfinite(c) and math.isfinite(o):
            out[i, 2] = (c - o) / (o + EPS)

    lv = np.where(np.isfinite(vol_a), np.log(np.maximum(vol_a, 0.0) + 1.0), np.nan)
    lv_mean = _rolling_mean_finite(lv, 20)
    lv_std = _rolling_std_ddof1_finite(lv, 20)
    for i in range(19, n):
        if math.isfinite(lv_mean[i]) and math.isfinite(lv_std[i]):
            if lv_std[i] > 1e-6:
                z = (lv[i] - lv_mean[i]) / (lv_std[i] + 1e-6)
                out[i, 4] = -5.0 if z < -5.0 else (5.0 if z > 5.0 else z)
            else:
                out[i, 4] = 0.0

    out[:, 5] = frac_diff_ffd_fixed(close_a, 0.4, FFD_WIDTH)
    out[:, 6] = frac_diff_ffd_fixed(close_a, 0.6, FFD_WIDTH)

    ema20 = _ewm_adjust_false(close_a, 20)
    ema60 = _ewm_adjust_false(close_a, 60)
    for i in range(n):
        if math.isfinite(close_a[i]) and math.isfinite(ema20[i]) and abs(ema20[i]) > 0.0:
            out[i, 7] = close_a[i] / ema20[i] - 1.0
        if math.isfinite(close_a[i]) and math.isfinite(ema60[i]) and abs(ema60[i]) > 0.0:
            out[i, 8] = close_a[i] / ema60[i] - 1.0

    pk_denom = 4.0 * math.log(2.0)
    pk_term = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        if math.isfinite(high_a[i]) and math.isfinite(low_a[i]):
            ratio = max(high_a[i], EPS) / max(low_a[i], EPS)
            r = math.log(ratio)
            pk_term[i] = (r * r) / pk_denom
    pk_mean = _rolling_mean_finite(pk_term, 10)
    for i in range(9, n):
        if math.isfinite(pk_mean[i]) and pk_mean[i] >= 0.0:
            out[i, 9] = math.sqrt(pk_mean[i])

    for i in range(n):
        if math.isfinite(log_ret[i]):
            if mkt_ret is not None and math.isfinite(mkt_ret[i]):
                out[i, 10] = log_ret[i] - mkt_ret[i]
            else:
                out[i, 10] = 0.0
        if mkt_br is not None and math.isfinite(mkt_br[i]):
            out[i, 11] = mkt_br[i] - 0.5
        else:
            out[i, 11] = 0.0

    return out


def compute_v2_features_single(
    open_p: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    mkt_ret_1d: np.ndarray | None = None,
    mkt_breadth_50d: np.ndarray | None = None,
    tab_ctx: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute (seq_flat[1440], tab[48]) float32 tensors for inference/golden parity."""
    open_a = np.asarray(open_p, dtype=np.float64)
    high_a = np.asarray(high, dtype=np.float64)
    low_a = np.asarray(low, dtype=np.float64)
    close_a = np.asarray(close, dtype=np.float64)
    vol_a = np.asarray(volume, dtype=np.float64)
    n = len(close_a)
    if not (len(open_a) == len(high_a) == len(low_a) == len(vol_a) == n):
        raise ValueError("OHLCV arrays must have identical length")
    if n < LOOKBACK_BARS_V2:
        return None
    last = n - 1
    if not (
        math.isfinite(open_a[last])
        and math.isfinite(high_a[last])
        and math.isfinite(low_a[last])
        and math.isfinite(close_a[last])
        and math.isfinite(vol_a[last])
    ):
        return None

    seq_mat = compute_v2_sequence_matrix(
        open_a, high_a, low_a, close_a, vol_a, mkt_ret_1d, mkt_breadth_50d
    )
    tail = seq_mat[n - SEQ_LEN :, :]
    tail = np.where(np.isfinite(tail), tail, 0.0)
    seq_flat = tail.reshape(-1).astype(np.float32)

    tab = np.zeros(TAB_DIM, dtype=np.float32)

    def _set_tab(idx: int, val: float | None, lo: float | None = None, hi: float | None = None) -> None:
        if val is not None and math.isfinite(val):
            v = float(val)
            if lo is not None and hi is not None:
                v = lo if v < lo else (hi if v > hi else v)
            tab[idx] = np.float32(v)
            tab[TAB_CONTINUOUS_COUNT + idx] = np.float32(1.0)

    def _ret(lookback: int, base_off: int = 0) -> float | None:
        num = close_a[last - base_off]
        den = close_a[last - lookback]
        if math.isfinite(num) and math.isfinite(den) and num > 0.0 and den > 0.0:
            return num / den - 1.0
        return None

    _set_tab(0, _ret(5), -1.0, 2.0)
    _set_tab(1, _ret(20), -1.0, 3.0)
    _set_tab(2, _ret(60), -1.0, 5.0)
    _set_tab(3, _ret(60, 5), -1.0, 5.0)

    win60 = close_a[last - 59 : last + 1]
    if np.all(np.isfinite(win60)) and close_a[last] > 0.0:
        max60 = float(np.max(win60))
        if max60 > 0.0:
            _set_tab(4, close_a[last] / max60 - 1.0, -1.0, 0.0)

    gains = np.empty(14, dtype=np.float64)
    losses = np.empty(14, dtype=np.float64)
    rsi_ok = True
    for j in range(14):
        idx = last - 13 + j
        if not (math.isfinite(close_a[idx]) and math.isfinite(close_a[idx - 1])):
            rsi_ok = False
            break
        d = close_a[idx] - close_a[idx - 1]
        gains[j] = d if d > 0.0 else 0.0
        losses[j] = -d if d < 0.0 else 0.0
    if rsi_ok:
        avg_gain = float(np.mean(gains))
        avg_loss = float(np.mean(losses))
        rsi = 100.0 - (100.0 / (1.0 + avg_gain / (avg_loss + EPS)))
        _set_tab(5, (rsi - 50.0) / 50.0)

    tr = np.empty(14, dtype=np.float64)
    tr_ok = True
    for j in range(14):
        idx = last - 13 + j
        if not (
            math.isfinite(high_a[idx])
            and math.isfinite(low_a[idx])
            and math.isfinite(close_a[idx - 1])
        ):
            tr_ok = False
            break
        tr[j] = max(
            high_a[idx] - low_a[idx],
            abs(high_a[idx] - close_a[idx - 1]),
            abs(low_a[idx] - close_a[idx - 1]),
        )
    if tr_ok:
        atr14 = float(np.mean(tr))
        _set_tab(6, atr14 / (close_a[last] + EPS))

    log_ret = seq_mat[:, 0]
    seg5 = log_ret[last - 4 : last + 1]
    seg20 = log_ret[last - 19 : last + 1]
    if np.all(np.isfinite(seg5)) and np.all(np.isfinite(seg20)):
        vol5 = float(np.std(seg5, ddof=1))
        vol20 = float(np.std(seg20, ddof=1))
        _set_tab(7, vol5 / (vol20 + EPS) - 1.0, -1.0, 4.0)

    ctx = tab_ctx or {}

    def _ctx_f(name: str) -> float | None:
        v = ctx.get(name)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
        return None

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
    if not bool(ctx.get("pit_earnings_yield_quarantined", False)) and ey is not None and math.isfinite(ey) and abs(ey) <= 2.0:
        _set_tab(17, ey)
    mb = _ctx_f("mkt_breadth_50d")
    if mb is not None and math.isfinite(mb):
        _set_tab(18, mb - 0.5)
    _set_tab(19, _ctx_f("mkt_mom_20d"))
    _set_tab(20, _ctx_f("usdidr_ret_20d"))
    _set_tab(21, _ctx_f("eido_ret_20d"))
    _set_tab(22, _ctx_f("brent_ret_20d"))
    _set_tab(23, _ctx_f("us_10y_2y_spread"))

    return seq_flat, tab
