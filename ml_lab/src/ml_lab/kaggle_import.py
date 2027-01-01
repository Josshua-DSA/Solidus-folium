"""Fail-closed Kaggle artifact bundle validator & importer for Folium Terminal."""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import shutil
import stat
import tempfile
import zipfile
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import polars as pl

from ml_lab.features import FEATURE_NAMES, FEATURE_SCHEMA_HASH
from ml_lab.features_v2 import FEATURE_SCHEMA_HASH_V2, SEQ_CHANNELS, SEQ_LEN, TAB_DIM
from ml_lab.registry import (
    _connect,
    next_version,
    promote_version,
    register_bundle,
    upsert_research_bundle,
)

ALLOWED_MODEL_TYPES = ("xgboost", "lightgbm", "ensemble", "autoencoder", "neural")
ALLOWED_TRACKS = ("production", "research")
REQUIRED_OOS_COLS = {"date", "ticker", "fold_id", "p_loss", "p_neutral", "p_profit"}
REQUIRED_RESEARCH_COLS = REQUIRED_OOS_COLS | {"alpha_z", "confidence_1_5", "top_drivers"}
MAX_TOL_CEILING = 1e-4
PROB_SUM_TOL = 1e-3
DEFAULT_MAX_DATE = "2026-12-28"
SAFE_VERSION_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$")


def _validate_version_id(version_id: str) -> str:
    vid = version_id.strip()
    if not vid or ".." in vid or not SAFE_VERSION_ID_RE.match(vid):
        raise ValueError(
            f"Invalid version_id override {version_id!r}; must match "
            f"{SAFE_VERSION_ID_RE.pattern!r} without path traversal"
        )
    return vid


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract_zip(zip_path: pathlib.Path, dest: pathlib.Path) -> None:
    dest_resolved = dest.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            mode = (info.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                raise ValueError(f"Rejected symlink inside zip archive: {info.filename}")
            if pathlib.PurePosixPath(info.filename).is_absolute():
                raise ValueError(f"Rejected absolute path inside zip archive: {info.filename}")
            target = (dest_resolved / info.filename).resolve()
            try:
                target.relative_to(dest_resolved)
            except ValueError as exc:
                raise ValueError(f"Rejected Zip Slip path traversal: {info.filename}") from exc
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, target.open("wb") as out:
                    shutil.copyfileobj(src, out)


def _resolve_bundle_root(root: pathlib.Path) -> pathlib.Path:
    if (root / "manifest.json").is_file():
        return root
    subdirs = [p for p in root.iterdir() if p.is_dir()]
    if len(subdirs) == 1 and (subdirs[0] / "manifest.json").is_file():
        return subdirs[0]
    raise ValueError(f"No manifest.json found at bundle root or single subfolder of {root}")


def _verify_sha256(path: pathlib.Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise ValueError(f"Missing required artifact file '{label}': {path}")
    actual = _sha256_file(path)
    if not isinstance(expected, str) or actual != expected.lower():
        raise ValueError(
            f"SHA-256 mismatch for {label}: expected {expected!r}, got {actual!r}"
        )
    return actual


def _validate_oos_parquet(
    oos_path: pathlib.Path,
    *,
    track: str,
    max_date: str,
) -> dict[str, Any]:
    cutoff_dt = dt.date.fromisoformat(max_date[:10])
    df = pl.read_parquet(oos_path)
    req_cols = REQUIRED_RESEARCH_COLS if track == "research" else REQUIRED_OOS_COLS
    missing = sorted(req_cols - set(df.columns))
    if missing:
        raise ValueError(f"oos_predictions.parquet missing required columns: {missing}")
    if df.height == 0:
        raise ValueError("oos_predictions.parquet is empty")

    try:
        date_col = df["date"]
        if date_col.dtype in (pl.String, pl.Categorical):
            dates_s = date_col.cast(pl.String).str.slice(0, 10).str.to_date("%Y-%m-%d", strict=True)
        elif isinstance(date_col.dtype, pl.Datetime):
            dates_s = date_col.dt.date()
        else:
            dates_s = date_col.cast(pl.Date, strict=True)
    except Exception as exc:
        raise ValueError(f"Invalid date column in oos_predictions.parquet: {exc}") from exc
    if dates_s.null_count() > 0:
        raise ValueError("oos_predictions.parquet contains null dates")
    max_pred = dates_s.max()
    min_pred = dates_s.min()
    if max_pred is not None and max_pred > cutoff_dt:
        raise ValueError(
            f"Leakage gate failed: oos_predictions.parquet contains date {max_pred} > max_date {cutoff_dt}"
        )

    for col in ("p_loss", "p_neutral", "p_profit"):
        s = df[col].cast(pl.Float64)
        if s.null_count() > 0:
            raise ValueError(f"oos_predictions.parquet contains null values in '{col}'")
        arr = s.to_numpy()
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"oos_predictions.parquet contains non-finite values in '{col}'")
        if np.any(arr < -1e-6) or np.any(arr > 1.0 + 1e-6):
            raise ValueError(f"oos_predictions.parquet column '{col}' outside [0, 1]")

    sums = (
        df["p_loss"].cast(pl.Float64).to_numpy()
        + df["p_neutral"].cast(pl.Float64).to_numpy()
        + df["p_profit"].cast(pl.Float64).to_numpy()
    )
    max_sum_err = float(np.max(np.abs(sums - 1.0)))
    if max_sum_err > PROB_SUM_TOL:
        raise ValueError(
            f"Probabilities do not sum to 1.0 (max_abs_err={max_sum_err:.6f} > {PROB_SUM_TOL})"
        )

    return {
        "rows": int(df.height),
        "min_date": str(min_pred),
        "max_date": str(max_pred),
        "max_prob_sum_err": max_sum_err,
    }


def _validate_production_onnx(
    bundle_root: pathlib.Path,
    manifest: dict[str, Any],
) -> tuple[int, float, str]:
    fc = manifest.get("feature_contract")
    schema_hash = fc.get("feature_schema_hash") if isinstance(fc, dict) else None
    schema_versions = {
        FEATURE_SCHEMA_HASH: "v1",
        FEATURE_SCHEMA_HASH_V2: "v2",
    }
    contract_ver = schema_versions.get(schema_hash)
    if contract_ver is None or not isinstance(schema_hash, str):
        raise ValueError(
            f"feature_schema_hash mismatch: expected {FEATURE_SCHEMA_HASH} or {FEATURE_SCHEMA_HASH_V2}, "
            f"got {schema_hash!r}"
        )

    runtime = manifest.get("runtime")
    if not isinstance(runtime, dict):
        raise ValueError("Missing 'runtime' section in production manifest.json")
    if contract_ver == "v1":
        input_name = runtime.get("input_name")
        if not isinstance(input_name, str) or not input_name:
            raise ValueError("Missing 'runtime.input_name' in production manifest.json")
        seq_name = tab_name = ""
    else:
        input_name = ""
        seq_name = runtime.get("seq_input_name", "seq_in")
        tab_name = runtime.get("tab_input_name", "tab_in")
        if not isinstance(seq_name, str) or not seq_name or not isinstance(tab_name, str) or not tab_name:
            raise ValueError("Invalid v2 seq_input_name/tab_input_name in manifest.json")
        if seq_name == tab_name:
            raise ValueError("v2 seq_input_name and tab_input_name must be distinct")

    artifacts = manifest.get("artifacts", {})
    model_entry = artifacts.get("model")
    if not isinstance(model_entry, dict) or not model_entry.get("path"):
        raise ValueError("Production manifest.json must declare artifacts.model.path")
    onnx_path = (bundle_root / str(model_entry["path"])).resolve()
    onnx_path.relative_to(bundle_root.resolve())
    if not onnx_path.is_file():
        raise ValueError(f"Missing model.onnx file: {onnx_path}")

    model_proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(model_proto)
    op_names = [n.op_type for n in model_proto.graph.node]
    if "ZipMap" in op_names:
        raise ValueError("ONNX model contains unsupported ZipMap node; export with zipmap=False")

    golden_meta = manifest.get("golden_verification")
    if not isinstance(golden_meta, dict) or not golden_meta.get("path"):
        raise ValueError("Production manifest.json must declare golden_verification")
    golden_path = (bundle_root / str(golden_meta["path"])).resolve()
    golden_path.relative_to(bundle_root.resolve())
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    if golden.get("feature_schema_hash") != schema_hash:
        raise ValueError(
            f"golden_vectors.json schema hash mismatch: expected {schema_hash}, "
            f"got {golden.get('feature_schema_hash')!r}"
        )
    vectors = golden.get("vectors")
    if not isinstance(vectors, list) or len(vectors) == 0:
        raise ValueError("golden_vectors.json must contain at least 1 vector")

    tol = float(golden_meta.get("max_abs_tol", 1e-5))
    if not (0.0 < tol <= MAX_TOL_CEILING):
        raise ValueError(f"Invalid golden max_abs_tol={tol}; must be in (0, {MAX_TOL_CEILING}]")
    argmax_must_match = bool(golden_meta.get("argmax_must_match", True))

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inputs = sess.get_inputs()
    outputs = sess.get_outputs()
    if len(outputs) < 2:
        raise ValueError("ONNX model must output [label, probabilities] (at least 2 outputs)")
    prob_shape = outputs[1].shape
    if len(prob_shape) != 2 or prob_shape[1] != 3:
        raise ValueError(f"ONNX probabilities output shape must be [batch, 3], got {prob_shape}")

    if contract_ver == "v1":
        if len(inputs) != 1 or inputs[0].name != input_name:
            raise ValueError(
                f"ONNX input mismatch: expected single input named {input_name!r}, got {[i.name for i in inputs]}"
            )
        in_shape = inputs[0].shape
        if len(in_shape) != 2 or in_shape[1] != len(FEATURE_NAMES):
            raise ValueError(
                f"ONNX input shape mismatch: expected [batch, {len(FEATURE_NAMES)}], got {in_shape}"
            )
    else:
        inputs_by_name = {i.name: i for i in inputs}
        if len(inputs) != 2 or seq_name not in inputs_by_name or tab_name not in inputs_by_name:
            raise ValueError(
                f"ONNX v2 input mismatch: expected [{seq_name!r}, {tab_name!r}], got {[i.name for i in inputs]}"
            )
        seq_shape = inputs_by_name[seq_name].shape
        tab_shape = inputs_by_name[tab_name].shape
        if len(seq_shape) != 3 or seq_shape[1] != SEQ_LEN or seq_shape[2] != SEQ_CHANNELS:
            raise ValueError(
                f"ONNX v2 seq input shape mismatch: expected [batch, {SEQ_LEN}, {SEQ_CHANNELS}], got {seq_shape}"
            )
        if len(tab_shape) != 2 or tab_shape[1] != TAB_DIM:
            raise ValueError(
                f"ONNX v2 tab input shape mismatch: expected [batch, {TAB_DIM}], got {tab_shape}"
            )

    max_diff = 0.0
    for idx, vec in enumerate(vectors):
        exp_probs = vec.get("expected_probabilities")
        exp_lbl = int(vec.get("expected_label"))
        if not isinstance(exp_probs, list) or len(exp_probs) != 3:
            raise ValueError(f"Golden vector {idx} has invalid probabilities length")
        ep = np.asarray(exp_probs, dtype=np.float32)
        if not np.all(np.isfinite(ep)):
            raise ValueError(f"Golden vector {idx} contains non-finite probabilities")
        if contract_ver == "v1":
            inp = vec.get("input")
            if not isinstance(inp, list) or len(inp) != len(FEATURE_NAMES):
                raise ValueError(f"Golden vector {idx} has invalid input length")
            x = np.asarray([inp], dtype=np.float32)
            if not np.all(np.isfinite(x)):
                raise ValueError(f"Golden vector {idx} contains non-finite values")
            outs = sess.run(None, {input_name: x})
        else:
            seq_raw = vec.get("seq_in")
            tab_raw = vec.get("tab_in")
            if (
                not isinstance(seq_raw, list)
                or len(seq_raw) != SEQ_LEN
                or any(not isinstance(r, list) or len(r) != SEQ_CHANNELS for r in seq_raw)
            ):
                raise ValueError(f"Golden vector {idx} has invalid seq_in shape")
            if not isinstance(tab_raw, list) or len(tab_raw) != TAB_DIM:
                raise ValueError(f"Golden vector {idx} has invalid tab_in shape")
            seq_x = np.asarray(seq_raw, dtype=np.float32).reshape(1, SEQ_LEN, SEQ_CHANNELS)
            tab_x = np.asarray(tab_raw, dtype=np.float32).reshape(1, TAB_DIM)
            if not (np.all(np.isfinite(seq_x)) and np.all(np.isfinite(tab_x))):
                raise ValueError(f"Golden vector {idx} contains non-finite v2 values")
            outs = sess.run(None, {seq_name: seq_x, tab_name: tab_x})
        got_probs = np.asarray(outs[1], dtype=np.float32).reshape(-1)
        if got_probs.shape != (3,) or not np.all(np.isfinite(got_probs)):
            raise ValueError(f"Golden vector {idx} ONNX output invalid: {got_probs!r}")
        diff = float(np.max(np.abs(got_probs - ep)))
        max_diff = max(max_diff, diff)
        if diff > tol:
            raise ValueError(
                f"Golden vector {idx} parity failed: max_abs_diff={diff:.6e} > tol={tol:.6e}"
            )
        if argmax_must_match and int(np.argmax(got_probs)) != exp_lbl:
            raise ValueError(
                f"Golden vector {idx} argmax mismatch: got {int(np.argmax(got_probs))}, expected {exp_lbl}"
            )

    opset_version = int(runtime.get("opset_version", 15))
    return opset_version, max_diff, schema_hash


def _atomic_copy_dir(src_dir: pathlib.Path, dst_dir: pathlib.Path) -> None:
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = dst_dir.parent / f".{dst_dir.name}.tmp-{os.getpid()}"
    backup_dir = dst_dir.parent / f".{dst_dir.name}.bak-{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    shutil.copytree(src_dir, tmp_dir)
    try:
        if dst_dir.exists():
            os.replace(dst_dir, backup_dir)
        os.replace(tmp_dir, dst_dir)
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        if backup_dir.exists() and not dst_dir.exists():
            os.replace(backup_dir, dst_dir)
        raise


def _parse_version_num(version_id: str, model_type: str, state_db: pathlib.Path) -> int:
    m = re.search(r"_v(\d+)$", version_id)
    if m:
        return int(m.group(1))
    num, _ = next_version(state_db, model_type)
    return num


def _rebuild_snapshot(
    artifacts_dir: pathlib.Path,
    snapshot_out: pathlib.Path,
    clean_dir: pathlib.Path | None,
    active_bundle: pathlib.Path | None = None,
) -> dict[str, Any]:
    repo_root = pathlib.Path(__file__).resolve().parents[3]
    script_path = repo_root / "scripts" / "build_folium_snapshot.py"
    spec = importlib.util.spec_from_file_location("build_folium_snapshot", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load snapshot builder at {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    research_root = artifacts_dir / "research"
    bundles: list[pathlib.Path] = []
    if research_root.is_dir():
        for child in sorted(research_root.iterdir()):
            if (
                child.is_dir()
                and (child / "manifest.json").is_file()
                and (child / "oos_predictions.parquet").is_file()
            ):
                bundles.append(child)
    try:
        return mod.build_snapshot(snapshot_out, research_bundles=bundles, clean_dir=clean_dir)
    except ValueError as exc:
        if active_bundle is not None and "exceeds limit" in str(exc) and len(bundles) > 1:
            return mod.build_snapshot(
                snapshot_out, research_bundles=[active_bundle], clean_dir=clean_dir
            )
        raise


def import_kaggle_bundle(
    source: pathlib.Path,
    *,
    artifacts_dir: pathlib.Path,
    state_db: pathlib.Path,
    promote: bool = False,
    rebuild_snapshot: bool = False,
    snapshot_out: pathlib.Path | None = None,
    clean_dir: pathlib.Path | None = None,
    max_date: str = DEFAULT_MAX_DATE,
    version_id_override: str | None = None,
) -> dict[str, Any]:
    """Validate and atomically import a Kaggle model bundle (.zip or directory)."""
    src = pathlib.Path(source)
    if not src.exists():
        raise FileNotFoundError(f"Source bundle not found: {src}")

    with tempfile.TemporaryDirectory(prefix="folium_kaggle_import_") as tmp_name:
        if src.is_file():
            if src.suffix.lower() != ".zip":
                raise ValueError(f"Expected a directory or .zip archive, got: {src}")
            extract_dir = pathlib.Path(tmp_name) / "extracted"
            extract_dir.mkdir(parents=True, exist_ok=True)
            _safe_extract_zip(src, extract_dir)
            bundle_root = _resolve_bundle_root(extract_dir)
            is_staged = True
        else:
            bundle_root = _resolve_bundle_root(src)
            is_staged = False

        manifest_path = bundle_root / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("manifest.json must be a JSON object")

        track = manifest.get("track")
        if track not in ALLOWED_TRACKS:
            raise ValueError(f"Invalid manifest track={track!r}; expected one of {ALLOWED_TRACKS}")
        model_type = manifest.get("model_type")
        if model_type not in ALLOWED_MODEL_TYPES:
            raise ValueError(
                f"Invalid manifest model_type={model_type!r}; expected one of {ALLOWED_MODEL_TYPES}"
            )
        if promote and track != "production":
            raise PermissionError("Research track models cannot be promoted to production")
        if version_id_override is not None and track != "production":
            raise ValueError("version_id_override is only supported for production track bundles")

        if version_id_override is not None:
            override_vid = _validate_version_id(version_id_override)
            if manifest.get("version_id") != override_vid:
                if not is_staged:
                    staged_dir = pathlib.Path(tmp_name) / "staged"
                    shutil.copytree(bundle_root, staged_dir)
                    bundle_root = staged_dir
                    manifest_path = bundle_root / "manifest.json"
                    is_staged = True
                manifest["version_id"] = override_vid
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        artifacts = manifest.get("artifacts")
        if not isinstance(artifacts, dict) or "oos_predictions" not in artifacts:
            raise ValueError("manifest.json must declare artifacts.oos_predictions")

        verified_shas: dict[str, str] = {}
        for name, entry in artifacts.items():
            if not isinstance(entry, dict) or not entry.get("path") or not entry.get("sha256"):
                raise ValueError(f"Invalid artifacts.{name} entry in manifest.json")
            rel = str(entry["path"])
            target = (bundle_root / rel).resolve()
            target.relative_to(bundle_root.resolve())
            verified_shas[name] = _verify_sha256(target, str(entry["sha256"]), f"artifacts.{name}")

        golden_meta = manifest.get("golden_verification")
        if isinstance(golden_meta, dict) and golden_meta.get("path") and golden_meta.get("sha256"):
            g_target = (bundle_root / str(golden_meta["path"])).resolve()
            g_target.relative_to(bundle_root.resolve())
            verified_shas["golden_verification"] = _verify_sha256(
                g_target, str(golden_meta["sha256"]), "golden_verification"
            )

        oos_path = (bundle_root / str(artifacts["oos_predictions"]["path"])).resolve()
        oos_stats = _validate_oos_parquet(oos_path, track=track, max_date=max_date)

        metrics_path = bundle_root / "metrics.json"
        metrics: dict[str, Any] = {}
        if metrics_path.is_file():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        elif isinstance(manifest.get("metrics_summary"), dict):
            metrics = dict(manifest["metrics_summary"])

        manifest_sha = _sha256_file(manifest_path)

        if track == "production":
            opset_version, max_golden_diff, schema_hash = _validate_production_onnx(
                bundle_root, manifest
            )
            raw_vid = manifest.get("version_id")
            if isinstance(raw_vid, str) and raw_vid.strip():
                version_id = raw_vid.strip()
                version_num = _parse_version_num(version_id, model_type, state_db)
            else:
                version_num, version_id = next_version(state_db, model_type)

            # Check existing row for idempotency vs conflicting overwrite
            conn = _connect(state_db)
            try:
                existing = conn.execute(
                    "SELECT manifest_sha256, stage FROM model_versions WHERE version_id = ?",
                    (version_id,),
                ).fetchone()
            finally:
                conn.close()

            if existing is not None:
                if existing[0] == manifest_sha:
                    if promote and existing[1] != "production":
                        promote_version(
                            state_db,
                            version_id,
                            actor="kaggle_import",
                            reason="Promoted existing bundle via kaggle_import",
                        )
                        return {
                            "status": "promoted_existing",
                            "track": "production",
                            "version_id": version_id,
                            "promoted": True,
                            "stage": "production",
                            "manifest_sha256": manifest_sha,
                            "golden_max_abs_diff": max_golden_diff,
                            "oos_stats": oos_stats,
                        }
                    return {
                        "status": "already_imported",
                        "track": "production",
                        "version_id": version_id,
                        "stage": existing[1],
                        "manifest_sha256": manifest_sha,
                        "golden_max_abs_diff": max_golden_diff,
                        "oos_stats": oos_stats,
                    }
                raise ValueError(
                    f"Model version_id '{version_id}' already exists with different manifest_sha256; "
                    "bump version_id before importing"
                )

            dest_dir = artifacts_dir / "models" / version_id
            _atomic_copy_dir(bundle_root, dest_dir)
            try:
                register_bundle(
                    state_db,
                    model_type=model_type,
                    version_id=version_id,
                    version_num=version_num,
                    bundle_rel_dir=f"models/{version_id}",
                    manifest_sha256=manifest_sha,
                    artifact_sha256=verified_shas["model"],
                    feature_schema_hash=schema_hash,
                    opset_version=opset_version,
                    metrics=metrics,
                    config=manifest.get("training_provenance", {}),
                    track="production",
                    promote=promote,
                    actor="kaggle_import",
                    runtime_format="onnx",
                    description=f"Imported Kaggle {model_type} ONNX bundle (opset {opset_version})",
                    tags=["kaggle", model_type, "onnx"],
                )
            except BaseException:
                shutil.rmtree(dest_dir, ignore_errors=True)
                raise
            return {
                "status": "imported",
                "track": "production",
                "version_id": version_id,
                "promoted": promote,
                "bundle_dir": str(dest_dir),
                "manifest_sha256": manifest_sha,
                "model_sha256": verified_shas["model"],
                "golden_max_abs_diff": max_golden_diff,
                "oos_stats": oos_stats,
            }

        # Research track
        model_id = manifest.get("model_id")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("Research manifest.json must declare non-empty model_id")
        model_id = model_id.strip()

        raw_end = manifest.get("data_end_date")
        if not isinstance(raw_end, str):
            raise ValueError("Research manifest.json must declare data_end_date")
        end_dt = dt.date.fromisoformat(raw_end[:10])
        cutoff_dt = dt.date.fromisoformat(max_date[:10])
        if end_dt > cutoff_dt:
            raise ValueError(
                f"Research bundle '{model_id}' data_end_date {end_dt} > max_date {cutoff_dt}"
            )

        has_onnx = (bundle_root / "model.onnx").is_file()
        runtime_format = "onnx" if has_onnx else "pkl_legacy"
        opset_version = int(manifest.get("runtime", {}).get("opset_version", 15)) if has_onnx else 0
        art_sha = verified_shas.get("model") or verified_shas["oos_predictions"]
        feat_hash = str(
            manifest.get("feature_schema_hash")
            or manifest.get("feature_contract", {}).get("feature_schema_hash")
            or hashlib.sha256(model_id.encode("utf-8")).hexdigest()
        )

        dest_dir = artifacts_dir / "research" / model_id
        _atomic_copy_dir(bundle_root, dest_dir)
        upsert_research_bundle(
            state_db,
            model_id=model_id,
            model_type=model_type,
            bundle_rel_dir=f"research/{model_id}",
            manifest_sha256=manifest_sha,
            artifact_sha256=art_sha,
            feature_schema_hash=feat_hash,
            opset_version=opset_version,
            runtime_format=runtime_format,
            metrics=metrics,
            config={
                "horizon_bars": manifest.get("horizon_bars"),
                "barrier_pct": manifest.get("barrier_pct"),
                "data_end_date": raw_end[:10],
                "replay_caps": manifest.get("replay_caps"),
            },
            description=f"Imported Kaggle research model ({model_type}, replay-only)",
            tags=["kaggle", "research", model_type],
        )

        result: dict[str, Any] = {
            "status": "imported",
            "track": "research",
            "model_id": model_id,
            "runtime_format": runtime_format,
            "bundle_dir": str(dest_dir),
            "manifest_sha256": manifest_sha,
            "artifact_sha256": art_sha,
            "oos_stats": oos_stats,
        }
        if rebuild_snapshot:
            repo_root = pathlib.Path(__file__).resolve().parents[3]
            out_snap = snapshot_out or (repo_root / "data" / "folium_snapshot.db")
            result["snapshot"] = _rebuild_snapshot(
                artifacts_dir, out_snap, clean_dir, active_bundle=dest_dir
            )
        return result
