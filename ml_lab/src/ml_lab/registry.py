"""Atomic SQLite model registry writer matching data/folium_state.db schema."""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import sqlite3
from typing import Any

REGISTRY_DDL = """
CREATE TABLE IF NOT EXISTS model_version_seq (
    model_type TEXT PRIMARY KEY,
    next_num   INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS model_versions (
    version_id          TEXT PRIMARY KEY,
    model_type          TEXT NOT NULL CHECK (model_type IN ('xgboost', 'lightgbm', 'ensemble', 'autoencoder')),
    version_num         INTEGER NOT NULL,
    track               TEXT NOT NULL DEFAULT 'production'
                        CHECK (track IN ('production', 'research')),
    stage               TEXT NOT NULL DEFAULT 'staging'
                        CHECK (stage IN ('staging', 'production', 'archived', 'rejected')),
    runtime_format      TEXT NOT NULL DEFAULT 'onnx' CHECK (runtime_format IN ('onnx', 'pkl_legacy')),
    opset_version       INTEGER NOT NULL,
    bundle_dir          TEXT NOT NULL,
    manifest_sha256     TEXT NOT NULL,
    artifact_sha256     TEXT NOT NULL,
    feature_schema_hash TEXT NOT NULL,
    created_at          TEXT NOT NULL,
    promoted_at         TEXT,
    oos_f1_macro        REAL,
    oos_auc_ovr         REAL,
    oos_log_loss        REAL,
    description         TEXT NOT NULL DEFAULT '',
    metrics_json        TEXT NOT NULL DEFAULT '{}',
    config_json         TEXT NOT NULL DEFAULT '{}',
    tags_json           TEXT NOT NULL DEFAULT '[]',
    UNIQUE (model_type, version_num)
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_production_per_type
    ON model_versions (model_type) WHERE stage = 'production';

CREATE INDEX IF NOT EXISTS idx_model_type_stage
    ON model_versions (model_type, stage, created_at DESC);

CREATE TABLE IF NOT EXISTS promotion_audit_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    version_id TEXT NOT NULL REFERENCES model_versions(version_id),
    from_stage TEXT,
    to_stage   TEXT NOT NULL,
    actor      TEXT NOT NULL,
    reason     TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
"""


def _connect(state_db: pathlib.Path) -> sqlite3.Connection:
    state_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(state_db), timeout=30.0, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=FULL;")
    conn.execute("PRAGMA busy_timeout=30000;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.executescript(REGISTRY_DDL)
    return conn


def next_version(state_db: pathlib.Path, model_type: str) -> tuple[int, str]:
    conn = _connect(state_db)
    try:
        row = conn.execute(
            "SELECT next_num FROM model_version_seq WHERE model_type = ?",
            (model_type,),
        ).fetchone()
        num = int(row[0]) if row else 1
        return num, f"{model_type}_v{num:03d}"
    finally:
        conn.close()


def register_bundle(
    state_db: pathlib.Path,
    *,
    model_type: str,
    version_id: str,
    version_num: int,
    bundle_rel_dir: str,
    manifest_sha256: str,
    artifact_sha256: str,
    feature_schema_hash: str,
    opset_version: int,
    metrics: dict[str, Any],
    config: dict[str, Any],
    track: str = "production",
    promote: bool = False,
    actor: str = "ml_lab",
) -> None:
    if track not in ("production", "research"):
        raise ValueError(f"Invalid track: {track!r}")
    if promote and track != "production":
        raise PermissionError("Research track models cannot be promoted to production")

    now = dt.datetime.now(dt.timezone.utc).isoformat()
    conn = _connect(state_db)
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            INSERT INTO model_version_seq (model_type, next_num)
            VALUES (?, ?)
            ON CONFLICT(model_type) DO UPDATE SET next_num = MAX(next_num, excluded.next_num)
            """,
            (model_type, version_num + 1),
        )
        conn.execute(
            """
            INSERT INTO model_versions (
                version_id, model_type, version_num, track, stage, runtime_format,
                opset_version, bundle_dir, manifest_sha256, artifact_sha256,
                feature_schema_hash, created_at, promoted_at, oos_f1_macro,
                oos_auc_ovr, oos_log_loss, description, metrics_json, config_json, tags_json
            ) VALUES (?, ?, ?, ?, 'staging', 'onnx', ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, '[]')
            """,
            (
                version_id,
                model_type,
                version_num,
                track,
                opset_version,
                bundle_rel_dir,
                manifest_sha256,
                artifact_sha256,
                feature_schema_hash,
                now,
                metrics.get("oos_f1_macro"),
                metrics.get("oos_auc_ovr"),
                metrics.get("oos_log_loss"),
                f"Trained via ml_lab ({model_type}, opset {opset_version})",
                json.dumps(metrics),
                json.dumps(config),
            ),
        )
        if promote:
            prev = conn.execute(
                "SELECT version_id FROM model_versions WHERE model_type = ? AND stage = 'production'",
                (model_type,),
            ).fetchall()
            for (prev_id,) in prev:
                conn.execute(
                    "UPDATE model_versions SET stage = 'archived' WHERE version_id = ?",
                    (prev_id,),
                )
                conn.execute(
                    """
                    INSERT INTO promotion_audit_log (version_id, from_stage, to_stage, actor, reason, created_at)
                    VALUES (?, 'production', 'archived', ?, ?, ?)
                    """,
                    (prev_id, actor, f"Superseded by {version_id}", now),
                )
            conn.execute(
                "UPDATE model_versions SET stage = 'production', promoted_at = ? WHERE version_id = ?",
                (now, version_id),
            )
            conn.execute(
                """
                INSERT INTO promotion_audit_log (version_id, from_stage, to_stage, actor, reason, created_at)
                VALUES (?, 'staging', 'production', ?, 'Initial ml_lab promotion', ?)
                """,
                (version_id, actor, now),
            )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()
