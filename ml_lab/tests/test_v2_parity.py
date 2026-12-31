"""Verify ml_lab v2.0.0 feature contract parity against spec/golden_features_v2_expected.parquet."""
from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np
import polars as pl

from ml_lab.features_v2 import (
    FEATURE_SCHEMA_HASH_V2,
    FFD_WIDTH,
    LOOKBACK_BARS_V2,
    SCHEMA_VERSION_V2,
    SEQ_CHANNELS,
    SEQ_FEATURE_NAMES_V2,
    SEQ_LEN,
    TAB_CONTINUOUS_NAMES_V2,
    TAB_DIM,
    TAB_FEATURE_NAMES_V2,
    compute_v2_features_single,
    compute_v2_sequence_matrix,
    frac_diff_ffd_fixed,
    get_weights_ffd_fixed,
    load_feature_spec_v2,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SPEC_DIR = REPO_ROOT / "spec"


def _row_tab_ctx(row: dict[str, object]) -> dict[str, float | bool | None]:
    ctx: dict[str, float | bool | None] = {}
    for key, val in row.items():
        if not key.startswith("tab_ctx_"):
            continue
        name = key[len("tab_ctx_") :]
        if name == "pit_earnings_yield_quarantined":
            ctx[name] = bool(val)
        elif val is None or (isinstance(val, float) and np.isnan(val)):
            ctx[name] = None
        else:
            ctx[name] = float(val)
    return ctx


def test_v2_schema_hash_and_constants():
    spec = load_feature_spec_v2()
    assert SCHEMA_VERSION_V2 == "2.0.0"
    assert SEQ_LEN == 120
    assert SEQ_CHANNELS == 12
    assert TAB_DIM == 48
    assert FFD_WIDTH == 40
    assert LOOKBACK_BARS_V2 == 180
    assert len(SEQ_FEATURE_NAMES_V2) == 12
    assert len(TAB_CONTINUOUS_NAMES_V2) == 24
    assert len(TAB_FEATURE_NAMES_V2) == 48

    canonical_payload = {
        "schema_version": spec["schema_version"],
        "seq_len": spec["seq_len"],
        "seq_channels": spec["seq_channels"],
        "seq_feature_names": spec["seq_feature_names"],
        "tab_feature_names": spec["tab_feature_names"],
        "conventions": spec["conventions"],
        "target_profile_a": spec["target_profile_a"],
    }
    digest = hashlib.sha256(
        json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert digest == FEATURE_SCHEMA_HASH_V2
    assert spec["feature_schema_hash"] == FEATURE_SCHEMA_HASH_V2
    assert len(FEATURE_SCHEMA_HASH_V2) == 64


def test_v2_golden_parity_under_1e6():
    ohlcv = pl.read_parquet(SPEC_DIR / "golden_ohlcv.parquet").sort(["ticker", "date"])
    expected = pl.read_parquet(SPEC_DIR / "golden_features_v2_expected.parquet").sort(
        ["ticker", "date"]
    )
    tickers = expected["ticker"].unique(maintain_order=True).to_list()
    assert len(tickers) == 3

    max_seq_diff = 0.0
    max_flat_diff = 0.0
    max_tab_diff = 0.0

    for ticker in tickers:
        o_part = ohlcv.filter(pl.col("ticker") == ticker).sort("date")
        e_part = expected.filter(pl.col("ticker") == ticker).sort("date")
        assert o_part.height == e_part.height
        assert o_part["date"].to_list() == e_part["date"].to_list()

        open_p = o_part["open"].to_numpy()
        high = o_part["high"].to_numpy()
        low = o_part["low"].to_numpy()
        close = o_part["close"].to_numpy()
        volume = o_part["volume"].to_numpy()
        mkt_ret = e_part["mkt_ret_1d"].to_numpy()
        mkt_breadth = e_part["mkt_breadth_50d"].to_numpy()

        seq_mat = compute_v2_sequence_matrix(
            open_p, high, low, close, volume, mkt_ret, mkt_breadth
        )
        assert seq_mat.shape == (o_part.height, SEQ_CHANNELS)
        for ci, name in enumerate(SEQ_FEATURE_NAMES_V2):
            a = seq_mat[:, ci]
            e = e_part[f"seq_{name}"].to_numpy().astype(np.float64)
            assert np.array_equal(np.isnan(a), np.isnan(e)), f"NaN mismatch {ticker} {name}"
            finite = ~np.isnan(e)
            if finite.any():
                diff = float(np.max(np.abs(a[finite] - e[finite])))
                max_seq_diff = max(max_seq_diff, diff)
                assert diff < 1e-6, f"seq parity fail {ticker} {name}: diff={diff}"

        last_row = e_part.tail(1).to_dicts()[0]
        tab_ctx = _row_tab_ctx(last_row)
        res = compute_v2_features_single(
            open_p, high, low, close, volume, mkt_ret, mkt_breadth, tab_ctx
        )
        assert res is not None
        seq_flat, tab = res
        assert seq_flat.shape == (SEQ_LEN * SEQ_CHANNELS,)
        assert seq_flat.dtype == np.float32
        assert tab.shape == (TAB_DIM,)
        assert tab.dtype == np.float32
        assert np.all(np.isfinite(seq_flat))
        assert np.all(np.isfinite(tab))

        tail = e_part.tail(SEQ_LEN)
        exp_flat = np.zeros((SEQ_LEN, SEQ_CHANNELS), dtype=np.float32)
        for ci, name in enumerate(SEQ_FEATURE_NAMES_V2):
            col = tail[f"seq_{name}"].to_numpy().astype(np.float64)
            col = np.where(np.isfinite(col), col, 0.0)
            exp_flat[:, ci] = col.astype(np.float32)
        flat_diff = float(np.max(np.abs(seq_flat - exp_flat.reshape(-1))))
        max_flat_diff = max(max_flat_diff, flat_diff)
        assert flat_diff < 1e-6, f"seq_flat parity fail {ticker}: diff={flat_diff}"

        exp_tab = np.array(
            [float(last_row[f"tab_{tname}"]) for tname in TAB_FEATURE_NAMES_V2],
            dtype=np.float32,
        )
        tab_diff = float(np.max(np.abs(tab - exp_tab)))
        max_tab_diff = max(max_tab_diff, tab_diff)
        assert tab_diff < 1e-6, f"tab parity fail {ticker}: diff={tab_diff}"

        if ticker in ("ADRO.JK", "AKRA.JK"):
            assert tab[17] == 0.0
            assert tab[24 + 17] == 0.0

    assert max_seq_diff < 1e-6
    assert max_flat_diff < 1e-6
    assert max_tab_diff < 1e-6


def test_ffd_fixed_width_invariance():
    rng = np.random.default_rng(42)
    rets = rng.normal(0.0005, 0.02, size=500)
    close_500 = 1000.0 * np.exp(np.cumsum(rets))
    close_200 = close_500[:200]

    for d in (0.4, 0.6):
        w = get_weights_ffd_fixed(d, FFD_WIDTH)
        assert w.shape == (40,)
        assert w[0] == 1.0
        f200 = frac_diff_ffd_fixed(close_200, d, FFD_WIDTH)
        f500 = frac_diff_ffd_fixed(close_500, d, FFD_WIDTH)
        assert np.all(np.isnan(f200[:39]))
        assert np.all(np.isfinite(f200[39:]))
        assert np.array_equal(f200, f500[:200], equal_nan=True)


def test_v2_perturbation_causality():
    rng = np.random.default_rng(7)
    n = 220
    close = 500.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=n)))
    open_p = close * (1.0 + rng.normal(0.0, 0.005, size=n))
    high = np.maximum(open_p, close) * (1.0 + rng.uniform(0.0, 0.02, size=n))
    low = np.minimum(open_p, close) * (1.0 - rng.uniform(0.0, 0.02, size=n))
    volume = rng.integers(1000, 100000, size=n).astype(np.float64)
    mkt_ret = rng.normal(0.0, 0.01, size=n)
    mkt_breadth = rng.uniform(0.2, 0.8, size=n)

    base = compute_v2_sequence_matrix(open_p, high, low, close, volume, mkt_ret, mkt_breadth)

    t_future = 190
    open_p2 = open_p.copy()
    high2 = high.copy()
    low2 = low.copy()
    close2 = close.copy()
    volume2 = volume.copy()
    mkt_ret2 = mkt_ret.copy()
    mkt_breadth2 = mkt_breadth.copy()
    open_p2[t_future:] *= 1.8
    high2[t_future:] *= 2.1
    low2[t_future:] *= 0.6
    close2[t_future:] *= 1.9
    volume2[t_future:] *= 50.0
    mkt_ret2[t_future:] += 0.15
    mkt_breadth2[t_future:] = 0.99

    pert = compute_v2_sequence_matrix(
        open_p2, high2, low2, close2, volume2, mkt_ret2, mkt_breadth2
    )
    assert np.array_equal(base[:t_future], pert[:t_future], equal_nan=True)
    assert not np.array_equal(base[t_future:], pert[t_future:], equal_nan=True)


def test_v2_fail_closed_and_no_vwap_explosion():
    assert "vwap_dev" not in SEQ_FEATURE_NAMES_V2
    assert "vwap_dev" not in TAB_FEATURE_NAMES_V2

    n = 200
    close = np.full(n, 1000.0, dtype=np.float64)
    open_p = close.copy()
    high = close * 1.01
    low = close * 0.99
    volume = np.zeros(n, dtype=np.float64)  # zero volume -> std=0 -> vol_log_z20=0.0

    # Short input fails closed.
    assert compute_v2_features_single(
        open_p[:179], high[:179], low[:179], close[:179], volume[:179]
    ) is None

    # NaN in last bar fails closed.
    bad_close = close.copy()
    bad_close[-1] = np.nan
    assert compute_v2_features_single(open_p, high, low, bad_close, volume) is None

    # Zero volume + missing market/tab context stays finite with zero fallback.
    res = compute_v2_features_single(open_p, high, low, close, volume)
    assert res is not None
    seq_flat, tab = res
    assert np.all(np.isfinite(seq_flat))
    assert np.all(np.isfinite(tab))
    seq_2d = seq_flat.reshape(SEQ_LEN, SEQ_CHANNELS)
    assert np.all(seq_2d[:, 4] == 0.0)  # vol_log_z20
    assert np.all(seq_2d[:, 10] == 0.0)  # rel_ret_vs_mkt_1d without mkt_ret
    assert np.all(seq_2d[:, 11] == 0.0)  # mkt_breadth_50d without breadth
    # Context slots 8..23 masked to 0.0 when no tab_ctx is passed.
    assert np.all(tab[24 + 8 :] == 0.0)
    assert np.all(tab[24 : 24 + 8] == 1.0)
