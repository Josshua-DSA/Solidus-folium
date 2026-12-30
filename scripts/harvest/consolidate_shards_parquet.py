#!/usr/bin/env python3
"""
Memory-bounded streaming consolidator for sharded Eulerpool raw `.json.gz` directories.

Processes `.json.gz` files in small chunks and flushes bounded row buffers into partitioned
ZSTD Parquet files under ``data/eulerpool/parquet/shards/<tier>__<category>/part_XXXX.parquet``
so 44k+ global equities never exhaust host RAM.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import pathlib
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.harvest_eulerpool import (  # noqa: E402
    OUT_ROOT,
    PARQUET_ROOT,
    RAW_ROOT,
    _write_parquet_records,
    now_utc_iso,
)

SHARD_TIERS = (
    "idx_rest",
    "sp500_exited",
    "shard_macro_etf_fx",
    "shard_news_msci_energy",
    "global_g1",
    "global_g2",
    "global_g3",
    "global_extra_s5",
)

EXTRACT_KEYS: dict[str, tuple[str, ...]] = {
    "valuation_history": ("valuationData",),
    "metrics": ("historical",),
    "kpi": ("kpi",),
    "risk_exposure": ("exposures",),
    "fred_obs": ("observations",),
    "imf_obs": ("observations",),
    "ecb_obs": ("observations",),
    "eurostat_obs": ("observations",),
    "worldbank_obs": ("observations",),
    "etf_flows_monthly": ("flows",),
    "msci_levels": ("levels", "data", "results"),
    "news_headlines": ("articles", "headlines", "results", "data"),
    "google_trends": ("interest_over_time", "data", "results"),
}


def _extract_rows_from_file(
    fp: pathlib.Path,
    category: str,
) -> list[dict[str, Any]]:
    sym = fp.name[:-8]
    try:
        payload = json.loads(gzip.decompress(fp.read_bytes()).decode("utf-8"))
    except Exception:
        return []

    rows: Any = payload
    if isinstance(payload, dict):
        keys = EXTRACT_KEYS.get(category) or ("results", "data", "items", "history", "observations")
        for ek in keys:
            if ek in payload and isinstance(payload[ek], list):
                rows = payload[ek]
                break

    out: list[dict[str, Any]] = []
    if isinstance(rows, list):
        for r in rows:
            if isinstance(r, dict):
                item = dict(r)
                item.setdefault("symbol", sym)
                if "ticker" not in item:
                    item["ticker"] = sym
                out.append(item)
    elif isinstance(rows, dict) and rows:
        item = dict(rows)
        item.setdefault("symbol", sym)
        if "ticker" not in item:
            item["ticker"] = sym
        out.append(item)
    return out


def stream_category_to_parquet(
    tier: str,
    category: str,
    src_dir: pathlib.Path,
    dst_dir: pathlib.Path,
    *,
    file_chunk: int = 400,
    max_rows_per_part: int = 200_000,
) -> dict[str, Any]:
    files = sorted(src_dir.glob("*.json.gz"))
    if not files:
        return {"files": 0, "rows": 0, "parts": 0}

    # Clear previous partial outputs for idempotent re-runs
    if dst_dir.exists():
        for old in dst_dir.glob("part_*.parquet"):
            old.unlink()

    part_idx = 0
    total_rows = 0
    buf: list[dict[str, Any]] = []

    def _flush() -> None:
        nonlocal part_idx, total_rows, buf
        if not buf:
            return
        part_path = dst_dir / f"part_{part_idx:04d}.parquet"
        n = _write_parquet_records(buf, part_path)
        total_rows += n
        part_idx += 1
        buf.clear()
        gc.collect()

    for i in range(0, len(files), file_chunk):
        for fp in files[i : i + file_chunk]:
            rows = _extract_rows_from_file(fp, category)
            if rows:
                buf.extend(rows)
            if len(buf) >= max_rows_per_part:
                _flush()
        if len(buf) >= max_rows_per_part // 2:
            _flush()
    _flush()

    return {"files": len(files), "rows": total_rows, "parts": part_idx}


def consolidate_all(tiers: tuple[str, ...]) -> dict[str, Any]:
    shard_out_root = PARQUET_ROOT / "shards"
    shard_out_root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"generated_at_utc": now_utc_iso(), "tables": {}}

    for tier in tiers:
        tier_dir = RAW_ROOT / tier
        if not tier_dir.exists():
            continue
        cat_dirs = sorted(p for p in tier_dir.iterdir() if p.is_dir())
        for cat_dir in cat_dirs:
            cat = cat_dir.name
            table_key = f"{tier}__{cat}"
            res = stream_category_to_parquet(
                tier,
                cat,
                cat_dir,
                shard_out_root / table_key,
            )
            if res["rows"] > 0:
                summary["tables"][table_key] = res
                print(
                    f"[shards-pq] {table_key:40s} files={res['files']:6d} rows={res['rows']:9d} parts={res['parts']}",
                    flush=True,
                )

    out_json = OUT_ROOT / "shard_parquet_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[shards-pq] Consolidated {len(summary['tables'])} shard datasets -> {out_json}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Streaming Parquet consolidator for Eulerpool shards")
    parser.add_argument("--tiers", nargs="*", default=list(SHARD_TIERS))
    args = parser.parse_args()
    consolidate_all(tuple(args.tiers))


if __name__ == "__main__":
    main()
