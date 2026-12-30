"""Unit tests for TBL labeling, purged CV, ONNX export & research-track lock."""
from __future__ import annotations

import json
import pathlib
import sqlite3

import numpy as np
import pytest

from ml_lab.export import train_and_export_bundle
from ml_lab.labeling import label_triple_barrier
from ml_lab.registry import register_bundle
from ml_lab.validation import PurgedWalkForwardCV


def test_tbl_day1_hit_and_touch_idx():
    hi = np.array([100.5, 104.0, 105.0, 101.0, 101.0])
    lo = np.array([99.5, 99.5, 95.0, 99.0, 99.0])
    cl = np.array([100.0, 103.5, 100.0, 100.0, 100.0])
    lbl, touch = label_triple_barrier(hi, lo, cl, barrier_pct=0.03, horizon=3)
    assert lbl[0] == 2
    assert touch[0] == 1
    assert lbl[2] == -1  # insufficient full horizon


def test_purged_cv_drops_overlapping_labels():
    dates = np.array([f"2026-01-{d:02d}" for d in range(1, 31)] + [f"2026-02-{d:02d}" for d in range(1, 29)] + [f"2026-03-{d:02d}" for d in range(1, 31)])
    entry = np.tile(dates, 2)
    end = np.tile(np.roll(dates, -5), 2)
    end[np.arange(len(dates) - 5, len(dates))] = dates[-1]
    end[np.arange(len(entry) - 5, len(entry))] = dates[-1]
    cv = PurgedWalkForwardCV(n_splits=3, horizon_bars=5)
    folds = list(cv.split(entry, end))
    assert len(folds) >= 2
    for _, tr, te in folds:
        te_min = str(min(entry[te]))
        te_max = str(max(entry[te]))
        # Any training sample before test must finish strictly before test start
        before = tr[entry[tr] < te_min]
        assert np.all(end[before] < te_min)
        # No training sample inside test window
        assert not np.any((entry[tr] >= te_min) & (entry[tr] <= te_max))


def test_research_track_cannot_be_promoted(tmp_path: pathlib.Path):
    state_db = tmp_path / "folium_state.db"
    with pytest.raises(PermissionError, match="Research track"):
        register_bundle(
            state_db,
            model_type="xgboost",
            version_id="xgboost_v999",
            version_num=999,
            bundle_rel_dir="models/xgboost_v999",
            manifest_sha256="a" * 64,
            artifact_sha256="b" * 64,
            feature_schema_hash="c" * 64,
            opset_version=17,
            metrics={},
            config={},
            track="research",
            promote=True,
        )


def test_train_and_export_xgboost_onnx_bundle(tmp_path: pathlib.Path):
    repo_db = pathlib.Path(__file__).resolve().parents[2] / "data" / "ihsg_trading.db"
    artifacts = tmp_path / "artifacts"
    state_db = tmp_path / "folium_state.db"

    res = train_and_export_bundle(
        model_type="xgboost",
        db_path=repo_db,
        artifacts_dir=artifacts,
        state_db=state_db,
        promote=True,
        n_splits=3,
    )
    bdir = pathlib.Path(res["bundle_dir"])
    assert (bdir / "model.onnx").is_file()
    assert (bdir / "manifest.json").is_file()
    assert (bdir / "golden_vectors.json").is_file()
    assert (bdir / "oos_predictions.parquet").is_file()

    manifest = json.loads((bdir / "manifest.json").read_text())
    assert manifest["track"] == "production"
    assert manifest["runtime"]["opset_version"] == 15
    assert res["metrics"]["py_vs_onnx_max_abs_diff"] <= 1e-4

    with sqlite3.connect(str(state_db)) as conn:
        row = conn.execute(
            "SELECT track, stage FROM model_versions WHERE version_id = ?",
            (res["version_id"],),
        ).fetchone()
    assert row == ("production", "production")
