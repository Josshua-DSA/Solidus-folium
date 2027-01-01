"""Tests for fail-closed Kaggle artifact importer, legacy DB migration, and notebook integrity."""
from __future__ import annotations

import ast
import datetime as dt
import hashlib
import importlib.util
import json
import pathlib
import sqlite3
import zipfile

import numpy as np
import onnx
import onnxruntime as ort
import polars as pl
import pytest
from onnx import TensorProto, helper

from ml_lab.features import FEATURE_NAMES, FEATURE_SCHEMA_HASH
from ml_lab.features_v2 import FEATURE_SCHEMA_HASH_V2, SEQ_CHANNELS, SEQ_LEN, TAB_DIM
from ml_lab.kaggle_import import import_kaggle_bundle

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_minimal_onnx_bundle(
    bundle_dir: pathlib.Path,
    *,
    version_id: str = "neural_v001",
    model_type: str = "neural",
    schema_hash: str = FEATURE_SCHEMA_HASH,
    pred_date: str = "2026-12-15",
    prob_tuple: tuple[float, float, float] = (0.2, 0.3, 0.5),
    corrupt_golden: bool = False,
) -> pathlib.Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    w = rng.normal(0.0, 0.1, size=(29, 3)).astype(np.float32)
    b = np.array([0.0, 0.1, 0.2], dtype=np.float32)

    w_init = helper.make_tensor("W", TensorProto.FLOAT, [29, 3], w.flatten().tolist())
    b_init = helper.make_tensor("B", TensorProto.FLOAT, [3], b.tolist())
    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, 29])
    out_lbl = helper.make_tensor_value_info("label", TensorProto.INT64, [None])
    out_prob = helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [None, 3])

    nodes = [
        helper.make_node("MatMul", ["input", "W"], ["mm"]),
        helper.make_node("Add", ["mm", "B"], ["logits"]),
        helper.make_node("Softmax", ["logits"], ["probabilities"], axis=1),
        helper.make_node("ArgMax", ["probabilities"], ["label"], axis=1, keepdims=0),
    ]
    graph = helper.make_graph(nodes, "folium_test_neural", [inp], [out_lbl, out_prob], [w_init, b_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 15)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx_path = bundle_dir / "model.onnx"
    onnx_path.write_bytes(model.SerializeToString())

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    sample_x = rng.normal(0.0, 1.0, size=(6, 29)).astype(np.float32)
    lbls, probs = sess.run(None, {"input": sample_x})
    if corrupt_golden:
        probs = probs.copy()
        probs[0, 0] += 0.25

    golden_path = bundle_dir / "golden_vectors.json"
    golden_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "feature_schema_hash": schema_hash,
                "vectors": [
                    {
                        "input": [float(v) for v in sample_x[i]],
                        "expected_probabilities": [float(p) for p in probs[i]],
                        "expected_label": int(lbls[i]),
                    }
                    for i in range(len(sample_x))
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    oos_path = bundle_dir / "oos_predictions.parquet"
    pl.DataFrame(
        {
            "date": [pred_date, pred_date],
            "ticker": ["BBCA.JK", "BBRI.JK"],
            "fold_id": [0, 0],
            "p_loss": [prob_tuple[0], prob_tuple[0]],
            "p_neutral": [prob_tuple[1], prob_tuple[1]],
            "p_profit": [prob_tuple[2], prob_tuple[2]],
        }
    ).write_parquet(oos_path)

    metrics = {"oos_f1_macro": 0.48, "oos_log_loss": 0.91, "oos_auc_ovr": 0.68}
    (bundle_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    manifest = {
        "schema_version": "1.0.0",
        "version_id": version_id,
        "model_type": model_type,
        "track": "production",
        "runtime": {
            "format": "onnx",
            "opset_version": 15,
            "input_name": "input",
            "input_shape": ["batch", 29],
            "input_dtype": "float32",
            "output_label_name": "label",
            "output_prob_name": "probabilities",
            "output_prob_shape": ["batch", 3],
            "output_prob_dtype": "float32",
        },
        "artifacts": {
            "model": {"path": "model.onnx", "sha256": _sha256(onnx_path)},
            "oos_predictions": {"path": "oos_predictions.parquet", "sha256": _sha256(oos_path)},
        },
        "feature_contract": {
            "feature_spec_version": "1.0.0",
            "feature_schema_hash": schema_hash,
            "feature_names": FEATURE_NAMES,
            "lookback_bars_required": 21,
        },
        "golden_verification": {
            "path": "golden_vectors.json",
            "sha256": _sha256(golden_path),
            "max_abs_tol": 1e-5,
            "argmax_must_match": True,
        },
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return bundle_dir


def _zip_dir(src: pathlib.Path, zip_path: pathlib.Path) -> pathlib.Path:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(src.iterdir()):
            zf.write(p, arcname=p.name)
    return zip_path


def _seed_legacy_state_db(db_path: pathlib.Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE model_version_seq (model_type TEXT PRIMARY KEY, next_num INTEGER NOT NULL DEFAULT 1);
        CREATE TABLE model_versions (
            version_id TEXT PRIMARY KEY,
            model_type TEXT NOT NULL CHECK (model_type IN ('xgboost', 'lightgbm', 'ensemble', 'autoencoder')),
            version_num INTEGER NOT NULL,
            track TEXT NOT NULL DEFAULT 'production' CHECK (track IN ('production', 'research')),
            stage TEXT NOT NULL DEFAULT 'staging' CHECK (stage IN ('staging', 'production', 'archived', 'rejected')),
            runtime_format TEXT NOT NULL DEFAULT 'onnx' CHECK (runtime_format IN ('onnx', 'pkl_legacy')),
            opset_version INTEGER NOT NULL,
            bundle_dir TEXT NOT NULL,
            manifest_sha256 TEXT NOT NULL,
            artifact_sha256 TEXT NOT NULL,
            feature_schema_hash TEXT NOT NULL,
            created_at TEXT NOT NULL,
            promoted_at TEXT,
            oos_f1_macro REAL,
            oos_auc_ovr REAL,
            oos_log_loss REAL,
            description TEXT NOT NULL DEFAULT '',
            metrics_json TEXT NOT NULL DEFAULT '{}',
            config_json TEXT NOT NULL DEFAULT '{}',
            tags_json TEXT NOT NULL DEFAULT '[]',
            UNIQUE (model_type, version_num)
        );
        CREATE TABLE promotion_audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            version_id TEXT NOT NULL REFERENCES model_versions(version_id),
            from_stage TEXT, to_stage TEXT NOT NULL, actor TEXT NOT NULL,
            reason TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL
        );
        INSERT INTO model_versions VALUES (
            'xgboost_v001','xgboost',1,'production','production','onnx',15,
            'models/xgboost_v001','a','b','c','2026-01-01T00:00:00Z','2026-01-01T01:00:00Z',
            0.42,0.64,0.98,'legacy','{}','{}','[]'
        );
        INSERT INTO promotion_audit_log (version_id, from_stage, to_stage, actor, reason, created_at)
        VALUES ('xgboost_v001','staging','production','seed','init','2026-01-01T01:00:00Z');
        """
    )
    conn.close()


def test_import_production_neural_zip_and_idempotency(tmp_path: pathlib.Path) -> None:
    bundle = _build_minimal_onnx_bundle(tmp_path / "src_neural")
    zpath = _zip_dir(bundle, tmp_path / "neural_v001_bundle.zip")
    artifacts = tmp_path / "artifacts"
    state_db = tmp_path / "state.db"
    _seed_legacy_state_db(state_db)

    res = import_kaggle_bundle(zpath, artifacts_dir=artifacts, state_db=state_db, promote=False)
    assert res["status"] == "imported"
    assert res["version_id"] == "neural_v001"
    assert (artifacts / "models" / "neural_v001" / "model.onnx").is_file()

    res2 = import_kaggle_bundle(zpath, artifacts_dir=artifacts, state_db=state_db, promote=False)
    assert res2["status"] == "already_imported"

    conn = sqlite3.connect(str(state_db))
    rows = conn.execute(
        "SELECT version_id, model_type, stage, track FROM model_versions ORDER BY version_id"
    ).fetchall()
    conn.close()
    assert ("neural_v001", "neural", "staging", "production") in rows
    assert ("xgboost_v001", "xgboost", "production", "production") in rows


def test_promote_neural_archives_prior_production_xgboost_and_audits(tmp_path: pathlib.Path) -> None:
    bundle = _build_minimal_onnx_bundle(tmp_path / "src_neural_promote")
    zpath = _zip_dir(bundle, tmp_path / "neural_v001_promote.zip")
    artifacts = tmp_path / "artifacts"
    state_db = tmp_path / "state.db"
    _seed_legacy_state_db(state_db)

    res = import_kaggle_bundle(zpath, artifacts_dir=artifacts, state_db=state_db, promote=True)
    assert res["status"] == "imported"
    assert res["promoted"] is True

    conn = sqlite3.connect(str(state_db))
    stages = dict(conn.execute("SELECT version_id, stage FROM model_versions").fetchall())
    audit = conn.execute(
        "SELECT version_id, from_stage, to_stage, reason FROM promotion_audit_log ORDER BY id ASC"
    ).fetchall()
    conn.close()

    assert stages == {"xgboost_v001": "archived", "neural_v001": "production"}
    assert ("xgboost_v001", "production", "archived", "Superseded by neural_v001") in audit
    assert any(r[0] == "neural_v001" and r[1] == "staging" and r[2] == "production" for r in audit)


@pytest.mark.parametrize(
    "case",
    ["tamper_onnx", "bad_schema", "bad_golden", "future_date", "bad_prob_sum", "zip_slip"],
)
def test_import_rejects_invalid_bundles_cleanly(tmp_path: pathlib.Path, case: str) -> None:
    artifacts = tmp_path / "artifacts"
    state_db = tmp_path / "state.db"

    if case == "bad_schema":
        src = _build_minimal_onnx_bundle(tmp_path / case, schema_hash="0" * 64)
    elif case == "bad_golden":
        src = _build_minimal_onnx_bundle(tmp_path / case, corrupt_golden=True)
    elif case == "future_date":
        src = _build_minimal_onnx_bundle(tmp_path / case, pred_date="2027-01-05")
    elif case == "bad_prob_sum":
        src = _build_minimal_onnx_bundle(tmp_path / case, prob_tuple=(0.5, 0.5, 0.5))
    elif case == "tamper_onnx":
        src = _build_minimal_onnx_bundle(tmp_path / case)
        (src / "model.onnx").write_bytes((src / "model.onnx").read_bytes() + b"\x00")
    else:
        src = tmp_path / "evil.zip"
        with zipfile.ZipFile(src, "w") as zf:
            zf.writestr("../escape.txt", "boom")

    with pytest.raises(ValueError):
        import_kaggle_bundle(src, artifacts_dir=artifacts, state_db=state_db)

    assert not (artifacts / "models" / "neural_v001").exists()
    assert not state_db.exists()


def test_import_research_bundle_blocks_promote_and_passes_snapshot_gate(tmp_path: pathlib.Path) -> None:
    bdir = tmp_path / "res_bundle"
    bdir.mkdir()
    oos = bdir / "oos_predictions.parquet"
    pl.DataFrame(
        {
            "date": [dt.date(2026, 12, 10), dt.date(2026, 12, 11)],
            "ticker": ["BBCA.JK", "BBCA.JK"],
            "fold_id": [0, 0],
            "p_loss": [0.2, 0.15],
            "p_neutral": [0.3, 0.25],
            "p_profit": [0.5, 0.6],
            "alpha_z": [0.8, 1.2],
            "confidence_1_5": [4, 5],
            "top_drivers": ['["smart_vs_retail_d1m:+0.05"]', '["roe_ann:+0.04"]'],
        }
    ).write_parquet(oos)
    metrics = {"oos_auc_ovr": 0.74, "oos_f1_macro": 0.52, "oos_log_loss": 0.85}
    mp = bdir / "metrics.json"
    mp.write_text(json.dumps(metrics), encoding="utf-8")
    manifest = {
        "schema_version": "1.0.0",
        "track": "research",
        "model_id": "idx_multimodal_dl_v1",
        "model_type": "neural",
        "data_start_date": "2018-01-01",
        "data_end_date": "2026-12-11",
        "artifacts": {
            "oos_predictions": {"path": "oos_predictions.parquet", "sha256": _sha256(oos)},
            "metrics": {"path": "metrics.json", "sha256": _sha256(mp)},
        },
        "metrics_summary": metrics,
    }
    (bdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    zpath = _zip_dir(bdir, tmp_path / "idx_multimodal_dl_v1_bundle.zip")

    artifacts = tmp_path / "artifacts"
    state_db = tmp_path / "state.db"

    with pytest.raises(PermissionError):
        import_kaggle_bundle(zpath, artifacts_dir=artifacts, state_db=state_db, promote=True)

    res = import_kaggle_bundle(zpath, artifacts_dir=artifacts, state_db=state_db, promote=False)
    assert res["status"] == "imported"
    assert res["track"] == "research"

    snap_script = REPO_ROOT / "scripts" / "build_folium_snapshot.py"
    spec = importlib.util.spec_from_file_location("build_folium_snapshot", snap_script)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    rows, active_id = mod._load_and_validate_research_bundles(
        [artifacts / "research" / "idx_multimodal_dl_v1"], "2026-12-28"
    )
    assert active_id == "idx_multimodal_dl_v1"
    assert len(rows) == 2


def test_kaggle_notebooks_valid_ast_and_embed_canonical_hash() -> None:
    nb1 = REPO_ROOT / "ml_lab" / "kaggle" / "01_idx_production_dl_onnx.ipynb"
    nb2 = REPO_ROOT / "ml_lab" / "kaggle" / "02_idx_multimodal_sequence_research.ipynb"
    for nb_path in (nb1, nb2):
        assert nb_path.is_file()
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) >= 4
        for cell in code_cells:
            src = "".join(cell["source"])
            ast.parse(src)

    nb1_text = nb1.read_text(encoding="utf-8")
    assert FEATURE_SCHEMA_HASH in nb1_text
    assert "PurgedWalkForwardCV" in nb1_text
    assert "set_robust_norm" in nb1_text


def _build_minimal_v2_onnx_bundle(
    bundle_dir: pathlib.Path,
    *,
    version_id: str = "neural_v003",
    seq_len_override: int | None = None,
    corrupt_golden: bool = False,
) -> pathlib.Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    model_seq_len = SEQ_LEN if seq_len_override is None else seq_len_override
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.05, size=(SEQ_CHANNELS + TAB_DIM, 3)).astype(np.float32)
    b = np.array([0.0, 0.05, 0.1], dtype=np.float32)

    w_init = helper.make_tensor("W", TensorProto.FLOAT, [SEQ_CHANNELS + TAB_DIM, 3], w.flatten().tolist())
    b_init = helper.make_tensor("B", TensorProto.FLOAT, [3], b.tolist())
    seq_inp = helper.make_tensor_value_info("seq_in", TensorProto.FLOAT, [None, model_seq_len, SEQ_CHANNELS])
    tab_inp = helper.make_tensor_value_info("tab_in", TensorProto.FLOAT, [None, TAB_DIM])
    out_lbl = helper.make_tensor_value_info("label", TensorProto.INT64, [None])
    out_prob = helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [None, 3])

    nodes = [
        helper.make_node("ReduceMean", ["seq_in"], ["seq_mean"], axes=[1], keepdims=0),
        helper.make_node("Concat", ["seq_mean", "tab_in"], ["feat"], axis=1),
        helper.make_node("MatMul", ["feat", "W"], ["mm"]),
        helper.make_node("Add", ["mm", "B"], ["logits"]),
        helper.make_node("Softmax", ["logits"], ["probabilities"], axis=1),
        helper.make_node("ArgMax", ["probabilities"], ["label"], axis=1, keepdims=0),
    ]
    graph = helper.make_graph(
        nodes,
        "folium_test_v2_dual_input",
        [seq_inp, tab_inp],
        [out_lbl, out_prob],
        [w_init, b_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 15)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx_path = bundle_dir / "model.onnx"
    onnx_path.write_bytes(model.SerializeToString())

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    sample_seq = rng.normal(0.0, 0.5, size=(3, model_seq_len, SEQ_CHANNELS)).astype(np.float32)
    sample_tab = rng.normal(0.0, 0.5, size=(3, TAB_DIM)).astype(np.float32)
    lbls, probs = sess.run(None, {"seq_in": sample_seq, "tab_in": sample_tab})
    if corrupt_golden:
        probs = probs.copy()
        probs[0, 0] += 0.25

    golden_path = bundle_dir / "golden_vectors.json"
    golden_path.write_text(
        json.dumps(
            {
                "schema_version": "2.0.0",
                "feature_schema_hash": FEATURE_SCHEMA_HASH_V2,
                "vectors": [
                    {
                        "seq_in": sample_seq[i].tolist(),
                        "tab_in": sample_tab[i].tolist(),
                        "expected_probabilities": [float(p) for p in probs[i]],
                        "expected_label": int(lbls[i]),
                    }
                    for i in range(len(sample_seq))
                ],
            }
        ),
        encoding="utf-8",
    )

    oos_path = bundle_dir / "oos_predictions.parquet"
    pl.DataFrame(
        {
            "date": ["2026-12-15", "2026-12-15"],
            "ticker": ["BBCA.JK", "BBRI.JK"],
            "fold_id": [0, 0],
            "p_loss": [0.2, 0.2],
            "p_neutral": [0.3, 0.3],
            "p_profit": [0.5, 0.5],
        }
    ).write_parquet(oos_path)

    metrics = {"oos_f1_macro": 0.51, "oos_log_loss": 0.89, "oos_auc_ovr": 0.71}
    (bundle_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    manifest = {
        "schema_version": "2.0.0",
        "version_id": version_id,
        "model_type": "neural",
        "track": "production",
        "runtime": {
            "format": "onnx",
            "opset_version": 15,
            "seq_input_name": "seq_in",
            "tab_input_name": "tab_in",
            "output_label_name": "label",
            "output_prob_name": "probabilities",
            "output_prob_shape": ["batch", 3],
            "output_prob_dtype": "float32",
        },
        "artifacts": {
            "model": {"path": "model.onnx", "sha256": _sha256(onnx_path)},
            "oos_predictions": {"path": "oos_predictions.parquet", "sha256": _sha256(oos_path)},
        },
        "feature_contract": {
            "feature_spec_version": "2.0.0",
            "feature_schema_hash": FEATURE_SCHEMA_HASH_V2,
            "lookback_bars_required": 180,
        },
        "golden_verification": {
            "path": "golden_vectors.json",
            "sha256": _sha256(golden_path),
            "max_abs_tol": 1e-5,
            "argmax_must_match": True,
        },
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return bundle_dir


def test_import_production_v2_dual_input_zip_registers_v2_hash(tmp_path: pathlib.Path) -> None:
    bundle = _build_minimal_v2_onnx_bundle(tmp_path / "src_v2")
    zpath = _zip_dir(bundle, tmp_path / "neural_v003_bundle.zip")
    artifacts = tmp_path / "artifacts"
    state_db = tmp_path / "state.db"
    _seed_legacy_state_db(state_db)

    res = import_kaggle_bundle(zpath, artifacts_dir=artifacts, state_db=state_db, promote=False)
    assert res["status"] == "imported"
    assert res["version_id"] == "neural_v003"
    assert (artifacts / "models" / "neural_v003" / "model.onnx").is_file()

    conn = sqlite3.connect(str(state_db))
    row = conn.execute(
        "SELECT feature_schema_hash, stage FROM model_versions WHERE version_id = ?",
        ("neural_v003",),
    ).fetchone()
    conn.close()
    assert row == (FEATURE_SCHEMA_HASH_V2, "staging")


@pytest.mark.parametrize("case", ["bad_golden", "bad_seq_shape"])
def test_import_v2_rejects_bad_golden_and_wrong_seq_shape(tmp_path: pathlib.Path, case: str) -> None:
    artifacts = tmp_path / "artifacts"
    state_db = tmp_path / "state.db"
    if case == "bad_golden":
        src = _build_minimal_v2_onnx_bundle(tmp_path / case, corrupt_golden=True)
    else:
        src = _build_minimal_v2_onnx_bundle(tmp_path / case, seq_len_override=60)
    zpath = _zip_dir(src, tmp_path / f"{case}.zip")

    with pytest.raises(ValueError):
        import_kaggle_bundle(zpath, artifacts_dir=artifacts, state_db=state_db)

    assert not (artifacts / "models" / "neural_v003").exists()
    assert not state_db.exists()


def test_import_version_id_override_preserves_source_and_matches_manifest_sha(
    tmp_path: pathlib.Path,
) -> None:
    src_dir = _build_minimal_onnx_bundle(tmp_path / "src_dir_override", version_id="neural_v001")
    src_manifest_path = src_dir / "manifest.json"
    src_manifest_bytes = src_manifest_path.read_bytes()
    src_manifest_sha = hashlib.sha256(src_manifest_bytes).hexdigest()

    artifacts = tmp_path / "artifacts"
    state_db = tmp_path / "state.db"
    _seed_legacy_state_db(state_db)

    res = import_kaggle_bundle(
        src_dir,
        artifacts_dir=artifacts,
        state_db=state_db,
        promote=False,
        version_id_override="neural_v009",
    )
    assert res["status"] == "imported"
    assert res["version_id"] == "neural_v009"

    # Source directory manifest must remain untouched.
    assert src_manifest_path.read_bytes() == src_manifest_bytes
    assert json.loads(src_manifest_path.read_text(encoding="utf-8"))["version_id"] == "neural_v001"

    dst_manifest_path = artifacts / "models" / "neural_v009" / "manifest.json"
    assert dst_manifest_path.is_file()
    dst_manifest = json.loads(dst_manifest_path.read_text(encoding="utf-8"))
    dst_sha = _sha256(dst_manifest_path)
    assert dst_manifest["version_id"] == "neural_v009"
    assert dst_sha != src_manifest_sha
    assert res["manifest_sha256"] == dst_sha

    conn = sqlite3.connect(str(state_db))
    row = conn.execute(
        "SELECT version_id, version_num, manifest_sha256, bundle_dir, stage "
        "FROM model_versions WHERE version_id = ?",
        ("neural_v009",),
    ).fetchone()
    conn.close()
    assert row == ("neural_v009", 9, dst_sha, "models/neural_v009", "staging")

    # Re-importing with same override is idempotent.
    res2 = import_kaggle_bundle(
        src_dir,
        artifacts_dir=artifacts,
        state_db=state_db,
        promote=False,
        version_id_override="neural_v009",
    )
    assert res2["status"] == "already_imported"
    assert res2["version_id"] == "neural_v009"
    assert res2["manifest_sha256"] == dst_sha


@pytest.mark.parametrize("bad_vid", ["", "   ", "../evil", "neural/v002", ".hidden", "a..b"])
def test_import_rejects_unsafe_version_id_override(tmp_path: pathlib.Path, bad_vid: str) -> None:
    src_dir = _build_minimal_onnx_bundle(tmp_path / "src_bad_vid")
    artifacts = tmp_path / "artifacts"
    state_db = tmp_path / "state.db"

    with pytest.raises(ValueError):
        import_kaggle_bundle(
            src_dir,
            artifacts_dir=artifacts,
            state_db=state_db,
            version_id_override=bad_vid,
        )

    assert not artifacts.exists()
    assert not state_db.exists()


def test_import_promote_existing_staged_bundle(tmp_path: pathlib.Path) -> None:
    bundle = _build_minimal_onnx_bundle(tmp_path / "src_promote_existing")
    zpath = _zip_dir(bundle, tmp_path / "neural_v001_existing.zip")
    artifacts = tmp_path / "artifacts"
    state_db = tmp_path / "state.db"
    _seed_legacy_state_db(state_db)

    first = import_kaggle_bundle(zpath, artifacts_dir=artifacts, state_db=state_db, promote=False)
    assert first["status"] == "imported"

    second = import_kaggle_bundle(zpath, artifacts_dir=artifacts, state_db=state_db, promote=True)
    assert second == {
        "status": "promoted_existing",
        "track": "production",
        "version_id": "neural_v001",
        "promoted": True,
        "stage": "production",
        "manifest_sha256": first["manifest_sha256"],
        "golden_max_abs_diff": first["golden_max_abs_diff"],
        "oos_stats": first["oos_stats"],
    }

    conn = sqlite3.connect(str(state_db))
    stages = dict(conn.execute("SELECT version_id, stage FROM model_versions").fetchall())
    audit = conn.execute(
        "SELECT version_id, from_stage, to_stage, actor FROM promotion_audit_log ORDER BY id ASC"
    ).fetchall()
    conn.close()
    assert stages == {"xgboost_v001": "archived", "neural_v001": "production"}
    assert ("xgboost_v001", "production", "archived", "kaggle_import") in audit
    assert ("neural_v001", "staging", "production", "kaggle_import") in audit

    third = import_kaggle_bundle(zpath, artifacts_dir=artifacts, state_db=state_db, promote=True)
    assert third["status"] == "already_imported"
    assert third["stage"] == "production"


def test_import_cleans_up_orphan_dir_on_db_error(tmp_path: pathlib.Path) -> None:
    from ml_lab.registry import _connect

    bundle = _build_minimal_onnx_bundle(tmp_path / "src_db_err", version_id="neural_v001")
    artifacts = tmp_path / "artifacts"
    state_db = tmp_path / "state.db"
    _seed_legacy_state_db(state_db)

    # Migrate schema so 'neural' is allowed, then occupy (model_type='neural', version_num=1)
    # under a different version_id to trigger a real UNIQUE IntegrityError inside register_bundle.
    conn = _connect(state_db)
    conn.execute(
        """
        INSERT INTO model_versions VALUES (
            'neural_conflict', 'neural', 1, 'production', 'staging', 'onnx', 15,
            'models/neural_conflict', 'x', 'y', 'z', '2026-01-01T00:00:00Z', NULL,
            0.4, 0.6, 0.9, 'conflict', '{}', '{}', '[]'
        )
        """
    )
    conn.close()

    with pytest.raises(sqlite3.IntegrityError):
        import_kaggle_bundle(bundle, artifacts_dir=artifacts, state_db=state_db, promote=False)

    assert not (artifacts / "models" / "neural_v001").exists()


def test_cli_import_kaggle_passes_version_id(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    from ml_lab import cli

    captured: dict[str, object] = {}

    def fake_import(source: pathlib.Path, **kwargs: object) -> dict[str, object]:
        captured["source"] = source
        captured.update(kwargs)
        return {"status": "imported"}

    src = tmp_path / "bundle.zip"
    monkeypatch.setattr(cli, "import_kaggle_bundle", fake_import)
    monkeypatch.setattr(
        "sys.argv",
        ["folium-ml", "import-kaggle", str(src), "--version-id", "neural_v007", "--promote"],
    )
    cli.main()
    assert captured["source"] == src
    assert captured["version_id_override"] == "neural_v007"
    assert captured["promote"] is True
