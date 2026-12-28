"""Verify ml_lab canonical 29-feature computation matches spec/golden_features_expected.parquet."""
from __future__ import annotations

import pathlib

import numpy as np
import polars as pl

from ml_lab.features import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_HASH,
    compute_features_df,
    load_feature_spec,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SPEC_DIR = REPO_ROOT / "spec"


def test_feature_schema_hash_matches_spec():
    spec = load_feature_spec()
    assert len(FEATURE_NAMES) == 29
    assert spec["feature_schema_hash"] == FEATURE_SCHEMA_HASH
    assert len(FEATURE_SCHEMA_HASH) == 64


def test_golden_features_parity():
    ohlcv = pl.read_parquet(SPEC_DIR / "golden_ohlcv.parquet")
    expected = pl.read_parquet(SPEC_DIR / "golden_features_expected.parquet").sort(
        ["ticker", "date"]
    )
    actual = compute_features_df(ohlcv).sort(["ticker", "date"])

    assert actual.height == expected.height
    assert actual["ticker"].to_list() == expected["ticker"].to_list()
    assert actual["date"].to_list() == expected["date"].to_list()

    max_diff = 0.0
    for col in FEATURE_NAMES:
        a = actual[col].to_numpy().astype(np.float64)
        e = expected[col].to_numpy().astype(np.float64)
        nan_a = np.isnan(a)
        nan_e = np.isnan(e)
        assert np.array_equal(nan_a, nan_e), f"NaN mask mismatch on {col}"
        finite = ~nan_e
        if finite.any():
            diff = float(np.max(np.abs(a[finite] - e[finite])))
            max_diff = max(max_diff, diff)
            assert diff < 1e-6, f"Feature {col} max_diff={diff} >= 1e-6"
    assert max_diff < 1e-6
