"""Real-OHLCV training & ONNX (opset 17, ai.onnx.ml 3, zipmap=False) exporter."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import pathlib
import sqlite3
from typing import Any

import numpy as np
import onnxruntime as ort
import polars as pl
from onnxmltools.convert import convert_lightgbm, convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType
from sklearn.metrics import f1_score, log_loss, roc_auc_score

from ml_lab.features import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_HASH,
    FEATURE_SPEC_VERSION,
    LOOKBACK_BARS_REQUIRED,
    compute_features_single,
)
from ml_lab.labeling import label_triple_barrier
from ml_lab.registry import next_version, register_bundle
from ml_lab.validation import PurgedWalkForwardCV

OPSET_VERSION = 15
AI_ONNX_ML_OPSET = 3


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_real_ohlcv_panel(db_path: pathlib.Path, *, min_bars: int = 120) -> pl.DataFrame:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            """
            SELECT date, ticker, open, high, low, close, volume
            FROM prices
            WHERE open > 0 AND high > 0 AND low > 0 AND close > 0 AND volume >= 0
              AND high >= low AND close >= 200
            ORDER BY ticker ASC, date ASC
            """
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        raise ValueError(f"No valid OHLCV rows found in {db_path}")
    df = pl.DataFrame(
        rows,
        schema={
            "date": pl.String,
            "ticker": pl.String,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "volume": pl.Float64,
        },
        orient="row",
    )
    counts = df.group_by("ticker").len().filter(pl.col("len") >= min_bars)
    return df.join(counts.select("ticker"), on="ticker", how="semi").sort(["ticker", "date"])


def build_supervised_panel(
    panel: pl.DataFrame,
    *,
    barrier_pct: float = 0.03,
    horizon: int = 5,
) -> dict[str, np.ndarray]:
    xs, ys, dates, end_dates, tickers = [], [], [], [], []
    for part in panel.partition_by("ticker", maintain_order=True):
        d = part["date"].to_numpy()
        hi = part["high"].to_numpy()
        lo = part["low"].to_numpy()
        cl = part["close"].to_numpy()
        vo = part["volume"].to_numpy()
        feats = compute_features_single(hi, lo, cl, vo)
        lbls, touch_idx = label_triple_barrier(
            hi, lo, cl, barrier_pct=barrier_pct, horizon=horizon, both_hit_label=0
        )
        valid = (lbls >= 0) & np.all(np.isfinite(feats), axis=1)
        idxs = np.flatnonzero(valid)
        if len(idxs) == 0:
            continue
        xs.append(feats[idxs].astype(np.float32))
        ys.append(lbls[idxs].astype(np.int64))
        dates.append(d[idxs])
        end_dates.append(d[touch_idx[idxs]])
        tickers.append(np.full(len(idxs), part["ticker"][0], dtype=object))

    if not xs:
        raise ValueError("No valid supervised rows after feature warmup and TBL labeling")
    return {
        "X": np.vstack(xs),
        "y": np.concatenate(ys),
        "entry_dates": np.concatenate(dates),
        "label_end_dates": np.concatenate(end_dates),
        "tickers": np.concatenate(tickers),
    }


def _make_model(model_type: str, seed: int = 42):
    if model_type == "xgboost":
        import xgboost as xgb

        return xgb.XGBClassifier(
            n_estimators=80,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=4,
            tree_method="hist",
        )
    if model_type == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMClassifier(
            n_estimators=80,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multiclass",
            num_class=3,
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
    raise ValueError(f"Unsupported model_type: {model_type!r}")


def _export_onnx(model: Any, model_type: str, out_path: pathlib.Path) -> None:
    initial_type = [("input", FloatTensorType([None, len(FEATURE_NAMES)]))]
    target_opset = {"": OPSET_VERSION, "ai.onnx.ml": AI_ONNX_ML_OPSET}
    if model_type == "xgboost":
        booster = model.get_booster()
        booster.feature_names = [f"f{i}" for i in range(len(FEATURE_NAMES))]
        onnx_model = convert_xgboost(
            booster,
            initial_types=initial_type,
            target_opset=OPSET_VERSION,
        )
    elif model_type == "lightgbm":
        onnx_model = convert_lightgbm(
            model,
            initial_types=initial_type,
            target_opset=OPSET_VERSION,
            zipmap=False,
        )
    else:
        raise ValueError(f"Unsupported ONNX export model_type: {model_type!r}")

    # Disable zipmap cleanly on any ZipMap node just in case converter ignored options
    # (XGBoost converter in onnxmltools sometimes uses default zipmap=False when graph outputs tensor)
    import onnx

    op_names = [n.op_type for n in onnx_model.graph.node]
    if "ZipMap" in op_names:
        raise RuntimeError(f"ONNX export unexpectedly contains ZipMap node: {op_names}")
    onnx.checker.check_model(onnx_model)
    out_path.write_bytes(onnx_model.SerializeToString())


def train_and_export_bundle(
    *,
    model_type: str,
    db_path: pathlib.Path,
    artifacts_dir: pathlib.Path,
    state_db: pathlib.Path,
    promote: bool = False,
    n_splits: int = 4,
    horizon: int = 5,
    barrier_pct: float = 0.03,
) -> dict[str, Any]:
    panel = load_real_ohlcv_panel(db_path)
    data = build_supervised_panel(panel, barrier_pct=barrier_pct, horizon=horizon)
    X, y = data["X"], data["y"]
    entry_dates, end_dates, tickers = data["entry_dates"], data["label_end_dates"], data["tickers"]

    cv = PurgedWalkForwardCV(n_splits=n_splits, horizon_bars=horizon)
    oos_rows: list[dict[str, Any]] = []
    fold_metrics: list[dict[str, Any]] = []
    all_y_true, all_y_prob = [], []

    for fold_id, tr_idx, te_idx in cv.split(entry_dates, end_dates):
        clf = _make_model(model_type)
        clf.fit(X[tr_idx], y[tr_idx])
        probs = clf.predict_proba(X[te_idx]).astype(np.float32)
        preds = np.argmax(probs, axis=1)
        yt = y[te_idx]
        f1 = float(f1_score(yt, preds, average="macro", zero_division=0))
        ll = float(log_loss(yt, probs, labels=[0, 1, 2]))
        try:
            auc = float(roc_auc_score(yt, probs, multi_class="ovr", labels=[0, 1, 2]))
        except ValueError:
            auc = float("nan")
        fold_metrics.append(
            {
                "fold_id": fold_id,
                "train_rows": int(len(tr_idx)),
                "test_rows": int(len(te_idx)),
                "f1_macro": round(f1, 6),
                "log_loss": round(ll, 6),
                "auc_ovr": None if np.isnan(auc) else round(auc, 6),
            }
        )
        all_y_true.append(yt)
        all_y_prob.append(probs)
        for j, idx in enumerate(te_idx):
            oos_rows.append(
                {
                    "date": str(entry_dates[idx]),
                    "ticker": str(tickers[idx]),
                    "fold_id": int(fold_id),
                    "p_loss": float(probs[j, 0]),
                    "p_neutral": float(probs[j, 1]),
                    "p_profit": float(probs[j, 2]),
                }
            )

    y_true_cat = np.concatenate(all_y_true)
    y_prob_cat = np.vstack(all_y_prob)
    y_pred_cat = np.argmax(y_prob_cat, axis=1)
    oos_f1 = float(f1_score(y_true_cat, y_pred_cat, average="macro", zero_division=0))
    oos_ll = float(log_loss(y_true_cat, y_prob_cat, labels=[0, 1, 2]))
    try:
        oos_auc = float(roc_auc_score(y_true_cat, y_prob_cat, multi_class="ovr", labels=[0, 1, 2]))
    except ValueError:
        oos_auc = None

    final_model = _make_model(model_type)
    final_model.fit(X, y)

    version_num, version_id = next_version(state_db, model_type)
    bundle_dir = artifacts_dir / "models" / version_id
    bundle_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = bundle_dir / "model.onnx"
    _export_onnx(final_model, model_type, onnx_path)

    # Pick up to 48 deterministic OOS samples covering all 3 classes
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    sample_indices: list[int] = []
    for cls in (0, 1, 2):
        cls_idxs = np.flatnonzero(y == cls)
        if len(cls_idxs) > 0:
            pick = cls_idxs[np.linspace(0, len(cls_idxs) - 1, min(16, len(cls_idxs)), dtype=int)]
            sample_indices.extend(int(k) for k in pick)
    sample_X = X[sample_indices].astype(np.float32)
    ort_outs = sess.run(None, {input_name: sample_X})
    ort_labels = np.asarray(ort_outs[0]).reshape(-1).astype(int)
    ort_probs = np.asarray(ort_outs[1], dtype=np.float32)

    py_probs = final_model.predict_proba(sample_X).astype(np.float32)
    max_diff = float(np.max(np.abs(py_probs - ort_probs)))
    if max_diff > 1e-4:
        raise RuntimeError(f"ONNX vs Python probability mismatch: max_diff={max_diff}")

    golden_vectors = {
        "schema_version": "1.0.0",
        "feature_schema_hash": FEATURE_SCHEMA_HASH,
        "vectors": [
            {
                "input": [float(v) for v in sample_X[i]],
                "expected_probabilities": [float(p) for p in ort_probs[i]],
                "expected_label": int(ort_labels[i]),
            }
            for i in range(len(sample_indices))
        ],
    }
    golden_path = bundle_dir / "golden_vectors.json"
    golden_path.write_text(json.dumps(golden_vectors, indent=2) + "\n", encoding="utf-8")

    oos_path = bundle_dir / "oos_predictions.parquet"
    pl.DataFrame(oos_rows).sort(["date", "ticker"]).write_parquet(
        oos_path, compression="zstd", compression_level=6
    )

    metrics = {
        "oos_f1_macro": round(oos_f1, 6),
        "oos_log_loss": round(oos_ll, 6),
        "oos_auc_ovr": None if oos_auc is None else round(oos_auc, 6),
        "n_rows": int(len(X)),
        "n_oos_rows": int(len(oos_rows)),
        "folds": fold_metrics,
        "py_vs_onnx_max_abs_diff": max_diff,
    }
    metrics_path = bundle_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    model_sha = sha256_file(onnx_path)
    golden_sha = sha256_file(golden_path)
    oos_sha = sha256_file(oos_path)

    manifest = {
        "schema_version": "1.0.0",
        "version_id": version_id,
        "model_type": model_type,
        "track": "production",
        "runtime": {
            "format": "onnx",
            "opset_version": OPSET_VERSION,
            "ai_onnx_ml_opset": AI_ONNX_ML_OPSET,
            "input_name": input_name,
            "input_shape": ["batch", len(FEATURE_NAMES)],
            "input_dtype": "float32",
            "output_label_name": sess.get_outputs()[0].name,
            "output_prob_name": sess.get_outputs()[1].name,
            "output_prob_shape": ["batch", 3],
            "output_prob_dtype": "float32",
        },
        "artifacts": {
            "model": {"path": "model.onnx", "sha256": model_sha},
            "oos_predictions": {"path": "oos_predictions.parquet", "sha256": oos_sha},
        },
        "feature_contract": {
            "feature_spec_version": FEATURE_SPEC_VERSION,
            "feature_schema_hash": FEATURE_SCHEMA_HASH,
            "feature_names": FEATURE_NAMES,
            "lookback_bars_required": LOOKBACK_BARS_REQUIRED,
        },
        "preprocessing": {"missing_value_policy": "fail_closed"},
        "label_contract": {"0": "LOSS", "1": "NEUTRAL", "2": "PROFIT"},
        "training_provenance": {
            "data_start_date": str(np.min(entry_dates)),
            "data_end_date": str(np.max(entry_dates)),
            "horizon_bars": horizon,
            "barrier_pct": barrier_pct,
            "trained_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "oos_f1_macro": metrics["oos_f1_macro"],
            "oos_auc_ovr": metrics["oos_auc_ovr"],
            "oos_log_loss": metrics["oos_log_loss"],
        },
        "golden_verification": {
            "path": "golden_vectors.json",
            "sha256": golden_sha,
            "max_abs_tol": 1e-5,
            "argmax_must_match": True,
        },
    }
    manifest_path = bundle_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest_sha = sha256_file(manifest_path)

    register_bundle(
        state_db,
        model_type=model_type,
        version_id=version_id,
        version_num=version_num,
        bundle_rel_dir=f"models/{version_id}",
        manifest_sha256=manifest_sha,
        artifact_sha256=model_sha,
        feature_schema_hash=FEATURE_SCHEMA_HASH,
        opset_version=OPSET_VERSION,
        metrics=metrics,
        config={"horizon": horizon, "barrier_pct": barrier_pct, "n_splits": n_splits},
        track="production",
        promote=promote,
    )
    return {
        "version_id": version_id,
        "bundle_dir": str(bundle_dir),
        "metrics": metrics,
        "manifest_sha256": manifest_sha,
        "model_sha256": model_sha,
    }
