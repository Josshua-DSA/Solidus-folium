"""End-to-end offline verification suite for Wave 1 ML packs and folium_snapshot.db."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sqlite3
import subprocess
import sys

import pytest

from scripts.build_ml_packs import validate_pre_upload_gate

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
AUDIT_PATH = REPO_ROOT / "data" / "eulerpool" / "clean_parquet" / "audit_report.json"
PACKS_ROOT = REPO_ROOT / "data" / "eulerpool" / "ml_packs"
CANONICAL_TARGETS = REPO_ROOT / "ml_lab" / "src" / "ml_lab" / "packs" / "targets.py"
SNAPSHOT_PATH = REPO_ROOT / "data" / "folium_snapshot.db"

PACK_SLUGS = (
    "folium-idx-alpha",
    "folium-us-sp500-survfree",
    "folium-cross-asset-macro-fx",
)

EXPECTED_NO_FUTURE_AVAIL_ASSERTIONS = (
    "idx_fundamentals_pit.parquet:no_future_avail_date",
    "us_sp500_fundamentals_pit.parquet:no_future_avail_date",
    "idx_ksei_pit.parquet:no_future_avail_date",
    "macro_fx_usdidr_clean.parquet:no_future_avail_date",
    "risk_factor_returns_clean.parquet:no_future_avail_date",
    "us_long_history_macro_clean.parquet:no_future_avail_date",
    "commodities_clean.parquet:no_future_avail_date",
    "pihps_food_index_clean.parquet:no_future_avail_date",
    "etf_daily_clean.parquet:no_future_us_avail_date",
    "etf_daily_clean.parquet:no_future_idx_avail_date",
    "etf_flows_clean.parquet:no_future_us_avail_date",
    "etf_flows_clean.parquet:no_future_idx_avail_date",
    "us_sp500_microstructure_pit.parquet:no_future_avail_date",
)

MAX_PACK_BYTES = 5 * 1024 * 1024 * 1024
MAX_TOTAL_PACKS_BYTES = 1024 * 1024 * 1024
MAX_SNAPSHOT_BYTES = 5_242_880


def _sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dir_size_bytes(root: pathlib.Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def test_audit_report_has_43_passing_assertions() -> None:
    assert AUDIT_PATH.exists(), f"Missing audit report: {AUDIT_PATH}"
    report = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))

    assert report["cutoff_date"] == "2026-12-28"
    assert report["valuation_history_banned"] is True
    assert report["all_assertions_passed"] is True

    assertions = report["assertions"]
    assert len(assertions) == 43
    by_name = {a["name"]: a for a in assertions}
    assert len(by_name) == 43
    assert all(a["passed"] is True for a in assertions)

    required = (
        "us_sp500_candles_clean.parquet:usd_only",
        "commodities_clean.parquet:no_cross_cadence_ret",
        "idx_ksei_pit.parquet:idr_only",
        *EXPECTED_NO_FUTURE_AVAIL_ASSERTIONS,
    )
    for name in required:
        assert name in by_name, f"Missing required assertion: {name}"
        assert by_name[name]["passed"] is True

    tables = report["tables"]
    assert tables["us_sp500_candles_clean.parquet"]["symbols"] == 960
    assert tables["idx_ksei_pit.parquet"]["indr_remaining"] == 0
    assert tables["idx_fundamentals_pit.parquet"]["currency_switched_symbols"] == 73


def test_ml_packs_bundle_layout_sizes_and_pre_upload_gate() -> None:
    assert CANONICAL_TARGETS.exists(), f"Missing canonical targets.py: {CANONICAL_TARGETS}"
    canonical_sha = _sha256_file(CANONICAL_TARGETS)

    total_bytes = 0
    for slug in PACK_SLUGS:
        pack_dir = PACKS_ROOT / slug
        assert pack_dir.is_dir(), f"Missing pack directory: {pack_dir}"

        pack_bytes = _dir_size_bytes(pack_dir)
        assert pack_bytes < MAX_PACK_BYTES
        total_bytes += pack_bytes

        val_hist_files = [
            p for p in pack_dir.rglob("*") if "valuation_history" in p.name.lower()
        ]
        assert val_hist_files == [], f"Banned valuation_history files found: {val_hist_files}"

        targets_copy = pack_dir / "targets.py"
        assert targets_copy.exists()
        assert _sha256_file(targets_copy) == canonical_sha

        meta_path = pack_dir / "dataset-metadata.json"
        assert meta_path.exists()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["id"].endswith(f"/{slug}") and meta["id"].split("/")[0].strip() != ""
        assert isinstance(meta.get("title"), str) and meta["title"].strip()
        assert isinstance(meta.get("licenses"), list) and len(meta["licenses"]) >= 1

        card_path = pack_dir / "DATA_CARD.md"
        assert card_path.exists()
        card_text = card_path.read_text(encoding="utf-8")
        assert len(card_text.strip()) > 0
        if slug == "folium-idx-alpha":
            assert "survivorship" in card_text.lower()
            assert "887" in card_text

        qs_path = pack_dir / "quality_summary.json"
        assert qs_path.exists()
        qs = json.loads(qs_path.read_text(encoding="utf-8"))
        assert qs["slug"] == slug
        assert qs["cutoff_date"] == "2026-12-28"
        assert qs["audit_all_assertions_passed"] is True
        assert qs["targets_sha256"] == canonical_sha
        assert isinstance(qs.get("tables"), dict) and len(qs["tables"]) > 0

        gate_res = validate_pre_upload_gate(pack_dir, AUDIT_PATH, CANONICAL_TARGETS)
        assert gate_res["passed"] is True

    assert total_bytes < MAX_TOTAL_PACKS_BYTES


@pytest.mark.parametrize("slug", PACK_SLUGS)
def test_eda_starter_executes_cleanly_with_folium_pack_dir(slug: str) -> None:
    pack_dir = PACKS_ROOT / slug
    starter = pack_dir / "eda_starter.py"
    assert starter.exists()

    starter_src = starter.read_text(encoding="utf-8")
    assert "FOLIUM_PACK_DIR" in starter_src
    assert "/kaggle/input/" in starter_src

    env = {**os.environ, "FOLIUM_PACK_DIR": str(pack_dir)}
    proc = subprocess.run(
        [sys.executable, str(starter)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{slug} eda_starter failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "All PIT assertions passed." in proc.stdout


def test_folium_snapshot_live_integrity_and_contents() -> None:
    assert SNAPSHOT_PATH.exists(), f"Missing snapshot DB: {SNAPSHOT_PATH}"
    size_bytes = SNAPSHOT_PATH.stat().st_size
    assert 0 < size_bytes < MAX_SNAPSHOT_BYTES

    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    expected_switched = audit["tables"]["idx_fundamentals_pit.parquet"]["currency_switched_symbols"]
    expected_audit_sha = _sha256_file(AUDIT_PATH)

    with sqlite3.connect(f"{SNAPSHOT_PATH.resolve().as_uri()}?mode=ro", uri=True) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)

        meta = dict(conn.execute("SELECT key, value FROM snapshot_meta").fetchall())
        assert meta["schema_version"] == "1"
        assert meta["data_as_of"] == "2026-12-28"
        assert "survivorship" in meta["idx_survivorship_note"].lower()
        assert meta["source_audit_sha256"] == expected_audit_sha

        screener_count = conn.execute("SELECT COUNT(*) FROM screener_pit_latest").fetchone()[0]
        assert screener_count == 887

        switched_count = conn.execute(
            "SELECT COUNT(*) FROM screener_pit_latest WHERE currency_switched = 1"
        ).fetchone()[0]
        assert switched_count == expected_switched == 73

        smmt = conn.execute(
            "SELECT ey_quarantined, earnings_yield_pit FROM screener_pit_latest WHERE symbol = 'SMMT.JK'"
        ).fetchone()
        assert smmt is not None
        assert smmt[0] == 1
        assert smmt[1] is None

        macro_count = conn.execute("SELECT COUNT(*) FROM macro_regime_daily").fetchone()[0]
        assert macro_count == 756
        macro_cols = [r[1] for r in conn.execute("PRAGMA table_info(macro_regime_daily)").fetchall()]
        for col in macro_cols:
            nulls = conn.execute(
                f"SELECT COUNT(*) FROM macro_regime_daily WHERE {col} IS NULL"
            ).fetchone()[0]
            assert nulls == 0, f"Unexpected NULLs in macro_regime_daily.{col}: {nulls}"

        ksei_count, ksei_max_avail = conn.execute(
            "SELECT COUNT(*), MAX(avail_date) FROM ksei_flow_deltas"
        ).fetchone()
        assert ksei_count > 0
        assert ksei_max_avail <= "2026-12-28"


@pytest.mark.parametrize("target", [".env", "data/eulerpool", "data/folium_snapshot.db"])
def test_git_check_ignore_excludes_sensitive_and_large_artifacts(target: str) -> None:
    proc = subprocess.run(
        ["git", "check-ignore", "-v", target],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Expected {target} to be gitignored; stderr={proc.stderr!r}"
