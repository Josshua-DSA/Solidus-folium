#!/usr/bin/env python3
"""Wave 1 Local+Kaggle ML dataset pack builder and Hard Pre-Upload Gate for Folium Terminal."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import shutil
import struct
from datetime import date, datetime, timedelta, timezone
from typing import Any

import polars as pl

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "data" / "eulerpool"
CLEAN_ROOT = DATA_ROOT / "clean_parquet"
PARQUET_ROOT = DATA_ROOT / "parquet"
SHARDS_ROOT = PARQUET_ROOT / "shards"
AUDIT_PATH = CLEAN_ROOT / "audit_report.json"
CANONICAL_TARGETS_PATH = REPO_ROOT / "ml_lab" / "src" / "ml_lab" / "packs" / "targets.py"
DEFAULT_OUT_ROOT = DATA_ROOT / "ml_packs"

AUDIT_CUTOFF_STR = "2026-12-28"
AUDIT_CUTOFF_DATE = date(2026, 12, 28)
ACTIVE_CRYPTO_MIN_DATE = date(2026, 12, 1)
CRYPTO_TOP_N_NON_FX = 48
FX_CRYPTO_SYMBOLS = ("BTCUSD", "ETHUSD")

ZSTD_LEVEL = 6
MAX_PACK_BYTES = 5 * 1024**3

REQUIRED_AUDIT_ASSERTIONS: tuple[str, ...] = (
    "us_sp500_candles_clean.parquet:usd_only",
    "commodities_clean.parquet:no_cross_cadence_ret",
    "idx_ksei_pit.parquet:idr_only",
)

IDX_ETF_SLICE: tuple[str, ...] = (
    "EIDO",
    "IDX",
    "EEM",
    "VWO",
    "SPY",
    "TLT",
    "GLD",
    "COPX",
    "XLE",
    "REMX",
    "EWM",
    "THD",
    "EPHE",
    "VNM",
    "EWJ",
    "FXI",
)

FRED_CORE_LAGS: dict[str, int] = {
    # Daily (+1d)
    "DGS10": 1,
    "DGS2": 1,
    "DGS3MO": 1,
    "T10Y2Y": 1,
    "DFF": 1,
    "DFEDTARU": 1,
    "VIXCLS": 1,
    "BAA10Y": 1,
    "BAMLH0A0HYM2": 1,
    "DTWEXBGS": 1,
    "DFII10": 1,
    "T10YIE": 1,
    "T5YIE": 1,
    "T5YIFR": 1,
    "DCOILBRENTEU": 1,
    "DCOILWTICO": 1,
    "DHHNGSP": 1,
    "DEXCHUS": 1,
    "DEXJPUS": 1,
    "DEXUSEU": 1,
    "RRPONTSYD": 1,
    # Weekly (+7d)
    "NFCI": 7,
    "STLFSI4": 7,
    "WALCL": 7,
    # Monthly (+45d)
    "FEDFUNDS": 45,
    "CPIAUCSL": 45,
    "INDPRO": 45,
    "PCOPPUSDM": 45,
    "PALLFNFINDEXM": 45,
    # Quarterly (+120d)
    "GDPC1": 120,
}

EXCLUDED_FRED_SERIES: frozenset[str] = frozenset({"GDPPOT", "NROU"})

ECB_CORE_LAGS: dict[str, int] = {
    "EXR/D.IDR.EUR.SP00.A": 1,
    "EXR/D.USD.EUR.SP00.A": 1,
    "EXR/D.CNY.EUR.SP00.A": 1,
    "EXR/D.SGD.EUR.SP00.A": 1,
    "EXR/D.JPY.EUR.SP00.A": 1,
    "FM/B.U2.EUR.4F.KR.DFR.LEV": 1,
    "U2_10Y.YLD": 35,
    "10Y.YLD": 35,
}

_DATE_CHECK_COLS: tuple[str, ...] = (
    "date",
    "avail_date",
    "us_avail_date",
    "idx_avail_date",
    "valid_from",
    "valid_to",
    "entry_date",
    "label_end_date",
    "listing_date",
    "announced_date",
    "updated",
    "start_date",
    "end_date",
)

_NUMERIC_SUFFIX_RE = re.compile(r"_\d+$")


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cast_float32(df: pl.DataFrame) -> pl.DataFrame:
    """Cast Float64 columns to Float32 while preserving dates, strings, booleans, and integers."""
    exprs = [
        pl.col(name).cast(pl.Float32)
        for name, dtype in df.schema.items()
        if dtype == pl.Float64
    ]
    return df.with_columns(exprs) if exprs else df


def _normalize_null_cols(df: pl.DataFrame) -> pl.DataFrame:
    exprs = [
        pl.col(name).cast(pl.String)
        for name, dtype in df.schema.items()
        if dtype == pl.Null
    ]
    return df.with_columns(exprs) if exprs else df


def _write_pack_table(df: pl.DataFrame, path: pathlib.Path) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = cast_float32(_normalize_null_cols(df))
    out.write_parquet(path, compression="zstd", compression_level=ZSTD_LEVEL)
    return _table_stats(out, path)


def _table_stats(df: pl.DataFrame, path: pathlib.Path) -> dict[str, Any]:
    n = df.height
    null_pct: dict[str, float] = {}
    if n > 0:
        null_counts = df.null_count().row(0)
        for col, cnt in zip(df.columns, null_counts):
            if cnt:
                null_pct[col] = round(100.0 * cnt / n, 4)

    date_bounds: dict[str, dict[str, str | None]] = {}
    for col in ("date", "period", "avail_date", "us_avail_date", "idx_avail_date", "valid_from", "start_date", "listing_date"):
        if col in df.columns and df.schema[col] in (pl.Date, pl.Datetime, pl.String):
            series = df[col].drop_nulls()
            if series.len() > 0:
                mn = series.min()
                mx = series.max()
                date_bounds[col] = {"min": str(mn)[:10], "max": str(mx)[:10]}

    stats: dict[str, Any] = {
        "rows": n,
        "columns": list(df.columns),
        "dtypes": {k: str(v) for k, v in df.schema.items()},
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "date_bounds": date_bounds,
        "null_pct_nonzero": null_pct,
    }
    if "symbol" in df.columns:
        stats["unique_symbols"] = df["symbol"].n_unique()
    if "series" in df.columns:
        stats["unique_series"] = df["series"].n_unique()
    if "row_freq" in df.columns:
        vc = df["row_freq"].value_counts().sort("row_freq")
        stats["cadence_counts"] = {str(r[0]): int(r[1]) for r in vc.iter_rows()}
    return stats


def _series_fingerprint(prices: list[float]) -> str:
    payload = struct.pack(f"<{len(prices)}d", *prices)
    return hashlib.sha256(payload).hexdigest()


def build_crypto_top50_daily(
    crypto_quotes_dir: pathlib.Path,
    fx_hourly_dir: pathlib.Path,
    cutoff: date = AUDIT_CUTOFF_DATE,
) -> pl.DataFrame:
    """Build deduplicated daily UTC close crypto panel (top 48 active coins + fx_hourly BTCUSD/ETHUSD)."""
    recent_start = cutoff - timedelta(days=365)

    crypto_raw = (
        pl.scan_parquet(str(crypto_quotes_dir / "*.parquet"))
        .select("timestamp", "price", "symbol")
        .filter(
            pl.col("symbol").is_not_null()
            & pl.col("timestamp").is_not_null()
            & pl.col("price").is_not_null()
            & pl.col("price").cast(pl.Float64).is_finite()
            & (pl.col("price").cast(pl.Float64) > 0.0)
        )
        .filter(~pl.col("symbol").str.contains(_NUMERIC_SUFFIX_RE.pattern))
        .filter(~pl.col("symbol").str.to_uppercase().is_in(list(FX_CRYPTO_SYMBOLS)))
        .with_columns(
            pl.from_epoch(pl.col("timestamp").cast(pl.Int64), time_unit="ms")
            .dt.replace_time_zone("UTC")
            .alias("_ts_utc"),
            pl.col("price").cast(pl.Float64).alias("close"),
        )
        .with_columns(pl.col("_ts_utc").dt.date().alias("date"))
        .filter(pl.col("date") <= cutoff)
        .with_columns((pl.col("date") + pl.duration(days=1)).alias("avail_date"))
        .filter(pl.col("avail_date") <= cutoff)
        .group_by(["symbol", "date"])
        .agg(
            pl.col("close").sort_by("_ts_utc").last().alias("close"),
            pl.col("avail_date").sort_by("_ts_utc").last().alias("avail_date"),
        )
        .collect()
    )

    if crypto_raw.is_empty():
        crypto_top = pl.DataFrame(
            schema={"symbol": pl.String, "date": pl.Date, "avail_date": pl.Date, "close": pl.Float64, "source": pl.String}
        )
    else:
        sym_stats = (
            crypto_raw.group_by("symbol")
            .agg(
                pl.col("date").max().alias("max_date"),
                pl.col("date").n_unique().alias("unique_days"),
                pl.col("date").filter(pl.col("date") >= recent_start).n_unique().alias("recent_365d_days"),
            )
            .filter(pl.col("max_date") >= ACTIVE_CRYPTO_MIN_DATE)
        )
        active_syms = sym_stats["symbol"].to_list()
        active_df = crypto_raw.filter(pl.col("symbol").is_in(active_syms)).sort(["symbol", "date"])

        # Deduplicate identical price series deterministically (canonical = shortest, uppercase, alpha).
        fp_map: dict[str, str] = {}
        for grp in active_df.partition_by("symbol", maintain_order=True):
            sym = str(grp["symbol"][0])
            fp_map[sym] = _series_fingerprint(grp["close"].to_list())

        stats_rows = sorted(
            sym_stats.iter_rows(named=True),
            key=lambda r: (len(r["symbol"]), r["symbol"] != r["symbol"].upper(), r["symbol"]),
        )
        seen_fps: set[str] = set()
        unique_rows: list[dict[str, Any]] = []
        for row in stats_rows:
            fp = fp_map[row["symbol"]]
            if fp in seen_fps:
                continue
            seen_fps.add(fp)
            unique_rows.append(row)

        unique_rows.sort(
            key=lambda r: (-int(r["unique_days"]), -int(r["recent_365d_days"]), len(r["symbol"]), r["symbol"])
        )
        selected_syms = [r["symbol"] for r in unique_rows[:CRYPTO_TOP_N_NON_FX]]
        crypto_top = (
            active_df.filter(pl.col("symbol").is_in(selected_syms))
            .with_columns(pl.lit("crypto_quotes").alias("source"))
            .select("symbol", "date", "avail_date", "close", "source")
        )

    fx_schema = pl.scan_parquet(str(fx_hourly_dir / "*.parquet")).collect_schema()
    ts_expr = (
        pl.col("ts").str.to_datetime(time_zone="UTC", strict=False)
        if fx_schema["ts"] == pl.String
        else pl.col("ts").dt.convert_time_zone("UTC")
    )
    fx_btc_eth = (
        pl.scan_parquet(str(fx_hourly_dir / "*.parquet"))
        .select("ts", "symbol", "close")
        .filter(
            pl.col("symbol").is_in(list(FX_CRYPTO_SYMBOLS))
            & pl.col("close").is_not_null()
            & pl.col("close").cast(pl.Float64).is_finite()
        )
        .with_columns(ts_expr.alias("_ts_utc"), pl.col("close").cast(pl.Float64).alias("close"))
        .filter(pl.col("_ts_utc").is_not_null())
        .with_columns(pl.col("_ts_utc").dt.date().alias("date"))
        .filter(pl.col("date") <= cutoff)
        .with_columns((pl.col("date") + pl.duration(days=1)).alias("avail_date"))
        .filter(pl.col("avail_date") <= cutoff)
        .group_by(["symbol", "date"])
        .agg(
            pl.col("close").sort_by("_ts_utc").last().alias("close"),
            pl.col("avail_date").sort_by("_ts_utc").last().alias("avail_date"),
        )
        .with_columns(pl.lit("fx_hourly").alias("source"))
        .select("symbol", "date", "avail_date", "close", "source")
        .collect()
    )

    return pl.concat([crypto_top, fx_btc_eth], how="vertical").sort(["symbol", "date"])


def build_macro_obs_core(
    obs_dir: pathlib.Path,
    series_lag_map: dict[str, int],
    cutoff: date = AUDIT_CUTOFF_DATE,
) -> pl.DataFrame:
    """Filter curated macro observations, attach PIT lag_days & avail_date, and strip future rows."""
    exact_map: dict[str, int] = {}
    substr_rules: list[tuple[str, int]] = []
    for key, lag in series_lag_map.items():
        if key in EXCLUDED_FRED_SERIES:
            continue
        norm_key = key.replace("/", "_")
        exact_map[key] = lag
        exact_map[norm_key] = lag
        if key in ("U2_10Y.YLD", "10Y.YLD"):
            substr_rules.append((key, lag))

    raw = (
        pl.scan_parquet(str(obs_dir / "*.parquet"))
        .select("date", "value", "symbol")
        .filter(pl.col("symbol").is_not_null() & pl.col("date").is_not_null() & pl.col("value").is_not_null())
        .filter(~pl.col("symbol").is_in(list(EXCLUDED_FRED_SERIES)))
        .collect()
    )
    if raw.is_empty():
        return pl.DataFrame(
            schema={"symbol": pl.String, "date": pl.Date, "avail_date": pl.Date, "lag_days": pl.Int32, "value": pl.Float64}
        )

    sym_to_lag: dict[str, int] = {}
    for sym in raw["symbol"].unique().to_list():
        if sym in exact_map:
            sym_to_lag[sym] = exact_map[sym]
            continue
        norm_sym = sym.replace("/", "_")
        if norm_sym in exact_map:
            sym_to_lag[sym] = exact_map[norm_sym]
            continue
        for pat, lag in substr_rules:
            if pat in sym or pat in norm_sym:
                sym_to_lag[sym] = lag
                break

    if not sym_to_lag:
        return pl.DataFrame(
            schema={"symbol": pl.String, "date": pl.Date, "avail_date": pl.Date, "lag_days": pl.Int32, "value": pl.Float64}
        )

    lag_df = pl.DataFrame(
        {"symbol": list(sym_to_lag.keys()), "lag_days": [int(v) for v in sym_to_lag.values()]},
        schema={"symbol": pl.String, "lag_days": pl.Int32},
    )
    date_expr = (
        pl.col("date").str.slice(0, 10).str.to_date(strict=False)
        if raw.schema["date"] == pl.String
        else pl.col("date").cast(pl.Date)
    )
    return (
        raw.filter(pl.col("symbol").is_in(list(sym_to_lag.keys())))
        .with_columns(date_expr.alias("date"), pl.col("value").cast(pl.Float64).alias("value"))
        .filter(pl.col("date").is_not_null() & pl.col("value").is_finite())
        .join(lag_df, on="symbol", how="inner")
        .with_columns((pl.col("date") + pl.duration(days=pl.col("lag_days"))).alias("avail_date"))
        .filter((pl.col("date") <= cutoff) & (pl.col("avail_date") <= cutoff))
        .sort(["symbol", "date", "value"])
        .unique(subset=["symbol", "date"], keep="last", maintain_order=True)
        .select("symbol", "date", "avail_date", "lag_days", "value")
        .sort(["symbol", "date"])
    )


def _check_date_col_no_future(df: pl.DataFrame, col: str, table_name: str, cutoff: date) -> None:
    dtype = df.schema[col]
    if dtype == pl.Date:
        bad = df.filter(pl.col(col) > cutoff).height
    elif isinstance(dtype, pl.Datetime):
        bad = df.filter(pl.col(col).dt.date() > cutoff).height
    elif dtype == pl.String:
        bad = df.filter(pl.col(col).str.slice(0, 10).str.to_date(strict=False) > cutoff).height
    else:
        return
    if bad > 0:
        raise ValueError(f"{table_name}:{col} contains {bad} rows after cutoff {cutoff.isoformat()}")


def validate_pre_upload_gate(
    pack_dir: pathlib.Path,
    audit_path: pathlib.Path,
    canonical_targets_path: pathlib.Path,
    max_bytes: int = MAX_PACK_BYTES,
) -> dict[str, Any]:
    """Fail-closed Hard Pre-Upload Gate enforcing audit, zero-leakage, banlist, size, and SHA-256."""
    if not audit_path.exists():
        raise ValueError(f"Missing audit report: {audit_path}")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("all_assertions_passed") is not True:
        raise ValueError(f"Audit report failed: all_assertions_passed={audit.get('all_assertions_passed')}")

    assertion_map = {a.get("name"): a.get("passed") for a in audit.get("assertions", [])}
    missing_or_failed = [name for name in REQUIRED_AUDIT_ASSERTIONS if assertion_map.get(name) is not True]
    if missing_or_failed:
        raise ValueError(f"Missing or failed required audit assertions: {missing_or_failed}")

    pack_targets = pack_dir / "targets.py"
    if not pack_targets.exists():
        raise ValueError(f"Missing targets.py in pack: {pack_targets}")
    canonical_sha = sha256_file(canonical_targets_path)
    pack_sha = sha256_file(pack_targets)
    if pack_sha != canonical_sha:
        raise ValueError(f"targets.py SHA-256 mismatch: pack={pack_sha} canonical={canonical_sha}")

    # Ban valuation_history anywhere in the pack.
    banned = [p.name for p in pack_dir.rglob("*") if "valuation_history" in p.name.lower()]
    if banned:
        raise ValueError(f"Banned valuation_history file(s) detected: {banned}")

    tables_dir = pack_dir / "tables"
    tables = sorted(tables_dir.glob("*.parquet")) if tables_dir.exists() else []
    if not tables:
        raise ValueError(f"No parquet tables found under {tables_dir}")

    total_bytes = sum(p.stat().st_size for p in pack_dir.rglob("*") if p.is_file())
    if total_bytes >= max_bytes:
        raise ValueError(f"Pack size {total_bytes} bytes exceeds limit {max_bytes} bytes")

    for table_path in tables:
        schema = dict(pl.scan_parquet(table_path).collect_schema())
        check_cols = [c for c in schema if c in _DATE_CHECK_COLS or c == "period"]
        if not check_cols:
            continue
        df = pl.read_parquet(table_path, columns=check_cols)
        if "period" in df.columns:
            if df.schema["period"] == pl.String:
                bad_est = df.filter(
                    pl.col("period").is_not_null() & (pl.col("period").str.ends_with("e") | pl.col("period").str.ends_with("E"))
                ).height
                if bad_est > 0:
                    raise ValueError(f"{table_path.name}:period contains {bad_est} estimated ('e'/'E') rows")
            _check_date_col_no_future(df, "period", table_path.name, AUDIT_CUTOFF_DATE)

        for col in check_cols:
            if col == "period":
                continue
            _check_date_col_no_future(df, col, table_path.name, AUDIT_CUTOFF_DATE)

    return {
        "passed": True,
        "pack_dir": str(pack_dir),
        "total_bytes": total_bytes,
        "table_count": len(tables),
        "targets_sha256": pack_sha,
        "assertions_checked": list(REQUIRED_AUDIT_ASSERTIONS),
    }


def _render_eda_starter(slug: str, primary_table: str, mode: str) -> str:
    if mode == "idx":
        smoke_block = """# %% Smoke-test canonical targets.py (IDX top-5 idx500 symbols)
candles = pl.read_parquet(TABLES_DIR / "idx_candles.parquet")
top_syms = (
    candles.filter(pl.col("in_idx500"))
    .group_by("symbol")
    .len()
    .sort("len", descending=True)
    .head(5)["symbol"]
    .to_list()
)
sample = (
    candles.filter(pl.col("symbol").is_in(top_syms))
    .sort(["symbol", "date"])
    .group_by("symbol", maintain_order=True)
    .tail(250)
)
bench = (
    candles.filter(pl.col("in_idx500"))
    .group_by("date")
    .agg(pl.col("log_return").mean().alias("bench_ret"))
    .sort("date")
)
tbl = targets.make_tbl_targets(sample, horizon=21, pt_mult=1.5, sl_mult=1.5, atr_window=20, benchmark_df=bench)
ranks = targets.make_excess_rank_targets(sample, bench, horizon=21, n_quantiles=5)
mask = targets.purge_train_mask(tbl["entry_date"].to_list(), tbl["label_end_date"].to_list(), date(2024, 1, 1), date(2026, 12, 28), embargo_steps=21)
print(f"Smoke targets: tbl={tbl.height} rows, ranks={ranks.height} rows, purged_train_kept={sum(mask)}/{len(mask)}")
"""
    elif mode == "us":
        smoke_block = """# %% Smoke-test canonical targets.py (US top-5 active S&P 500 symbols)
candles = pl.read_parquet(TABLES_DIR / "us_candles.parquet")
top_syms = (
    candles.filter(pl.col("is_sp500_active"))
    .group_by("symbol")
    .len()
    .sort("len", descending=True)
    .head(5)["symbol"]
    .to_list()
)
sample = (
    candles.filter(pl.col("symbol").is_in(top_syms))
    .sort(["symbol", "date"])
    .group_by("symbol", maintain_order=True)
    .tail(250)
)
bench = (
    candles.filter(pl.col("is_sp500_active"))
    .group_by("date")
    .agg(pl.col("log_return").mean().alias("bench_ret"))
    .sort("date")
)
tbl = targets.make_tbl_targets(sample, horizon=21, pt_mult=1.5, sl_mult=1.5, atr_window=20, benchmark_df=bench)
ranks = targets.make_excess_rank_targets(sample, bench, horizon=21, n_quantiles=5)
mask = targets.purge_train_mask(tbl["entry_date"].to_list(), tbl["label_end_date"].to_list(), date(2023, 1, 1), date(2026, 12, 28), embargo_steps=21)
print(f"Smoke targets: tbl={tbl.height} rows, ranks={ranks.height} rows, purged_train_kept={sum(mask)}/{len(mask)}")
"""
    else:
        smoke_block = """# %% Smoke-test canonical targets.py (FX hourly EURUSD/USDJPY with 24h embargo)
fx = (
    pl.read_parquet(TABLES_DIR / "fx_hourly.parquet")
    .filter(pl.col("symbol").is_in(["EURUSD", "USDJPY"]))
    .sort(["symbol", "ts"])
    .group_by("symbol", maintain_order=True)
    .tail(500)
    .select(
        pl.col("symbol"),
        pl.col("ts").alias("date"),
        pl.col("high").alias("high_adj"),
        pl.col("low").alias("low_adj"),
        pl.col("close").alias("close_adj"),
    )
)
tbl = targets.make_tbl_targets(fx, horizon=24, pt_mult=1.5, sl_mult=1.5, atr_window=20)
mask = targets.purge_train_mask(
    tbl["entry_date"].to_list(),
    tbl["label_end_date"].to_list(),
    tbl["entry_date"].max(),
    tbl["label_end_date"].max(),
    embargo_steps=24,
)
print(f"Smoke targets: fx_hourly_tbl={tbl.height} rows, purged_train_kept={sum(mask)}/{len(mask)}")
"""

    return f"""# %% [markdown]
# # EDA Starter — `{slug}`
# Zero-edit Local / Kaggle exploratory starter (uses only `polars` + stdlib).

# %% Path resolver (Local <-> Kaggle)
import importlib.util
import os
from datetime import date
from pathlib import Path

import polars as pl

CUTOFF = date(2026, 12, 28)
SLUG = "{slug}"
DATA_DIR = Path(
    os.getenv("FOLIUM_PACK_DIR")
    or (f"/kaggle/input/{{SLUG}}" if Path(f"/kaggle/input/{{SLUG}}").exists() else f"data/eulerpool/ml_packs/{{SLUG}}")
)
TABLES_DIR = DATA_DIR / "tables"
print(f"Resolved DATA_DIR = {{DATA_DIR}} (primary={primary_table})")

# %% Load sibling targets.py
targets_path = DATA_DIR / "targets.py"
spec = importlib.util.spec_from_file_location("folium_targets", targets_path)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Unable to load {{targets_path}}")
targets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(targets)

# %% Schema, null rates, date bounds & PIT assertions
for pq in sorted(TABLES_DIR.glob("*.parquet")):
    df = pl.read_parquet(pq)
    nulls = df.null_count().row(0)
    top_nulls = sorted(
        [(c, round(100.0 * n / max(df.height, 1), 2)) for c, n in zip(df.columns, nulls) if n > 0],
        key=lambda x: -x[1],
    )[:5]
    bounds = {{}}
    for col in ("date", "period", "avail_date", "idx_avail_date", "us_avail_date", "valid_from"):
        if col in df.columns and df.height > 0:
            s = df[col].drop_nulls()
            if s.len() > 0:
                bounds[col] = (str(s.min())[:10], str(s.max())[:10])
    print(f"\\n[{{pq.name}}] rows={{df.height:,}} cols={{len(df.columns)}} bounds={{bounds}}")
    print(f"  dtypes: {{dict(list(df.schema.items())[:8])}}{{' ...' if len(df.columns) > 8 else ''}}")
    print(f"  top_null_%: {{top_nulls}}")

    # PIT assertions
    for col in ("date", "avail_date", "idx_avail_date", "us_avail_date", "valid_from", "valid_to", "start_date", "end_date", "listing_date", "announced_date", "updated"):
        if col in df.columns:
            dtype = df.schema[col]
            if dtype == pl.Date:
                assert df.filter(pl.col(col) > CUTOFF).is_empty(), f"Future {{col}} in {{pq.name}}"
            elif isinstance(dtype, pl.Datetime):
                assert df.filter(pl.col(col).dt.date() > CUTOFF).is_empty(), f"Future {{col}} in {{pq.name}}"
    if "period" in df.columns and df.schema["period"] == pl.String:
        assert df.filter(pl.col("period").str.ends_with("e") | pl.col("period").str.ends_with("E")).is_empty(), f"Estimated period in {{pq.name}}"
    if "date" in df.columns and "avail_date" in df.columns:
        assert df.filter(pl.col("avail_date") < pl.col("date")).is_empty(), f"avail_date < date in {{pq.name}}"

print("\\nAll PIT assertions passed.")

{smoke_block}"""


def _render_data_card(
    slug: str,
    title: str,
    overview: str,
    pit_lags: list[tuple[str, str]],
    disclosures: list[str],
    split_note: str,
    table_stats: dict[str, dict[str, Any]],
) -> str:
    lines = [
        f"# {title} (`{slug}`)",
        "",
        f"**As-Of Cutoff:** `{AUDIT_CUTOFF_STR}` (zero future dates, zero `'e'`/`'E'` estimated periods, `valuation_history` excluded)",
        "",
        overview,
        "",
        "## Zero-Edit Local / Kaggle Path Resolver",
        "",
        "```python",
        "from pathlib import Path",
        "import os",
        "",
        f'SLUG = "{slug}"',
        "DATA_DIR = Path(",
        '    os.getenv("FOLIUM_PACK_DIR")',
        '    or (f"/kaggle/input/{SLUG}" if Path(f"/kaggle/input/{SLUG}").exists() else f"data/eulerpool/ml_packs/{SLUG}")',
        ")",
        "```",
        "",
        "## Disclosures & Known Caveats",
        "",
    ]
    for item in disclosures:
        lines.append(f"- {item}")
    lines.extend(
        [
            "",
            "## Default Purged Split",
            "",
            f"- {split_note}",
            "",
            "## Tables (`tables/*.parquet`, ZSTD-6, `float32`)",
            "",
            "| Table | Rows | Cols | Size (MB) | Key Date Bounds |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
    )
    for name, st in sorted(table_stats.items()):
        bounds_str = ", ".join(f"{k}: {v['min']}..{v['max']}" for k, v in st["date_bounds"].items())
        lines.append(
            f"| `{name}` | {st['rows']:,} | {len(st['columns'])} | {st['size_bytes'] / (1024**2):.2f} | {bounds_str} |"
        )
    lines.extend(
        [
            "",
            "## PIT Lag Table",
            "",
            "| Table / Series | Availability Lag Rule |",
            "| --- | --- |",
        ]
    )
    for tbl, rule in pit_lags:
        lines.append(f"| `{tbl}` | {rule} |")
    lines.append("")
    return "\n".join(lines)


def _write_bundle_metadata(
    pack_dir: pathlib.Path,
    *,
    slug: str,
    title: str,
    subtitle: str,
    keywords: list[str],
    overview: str,
    pit_lags: list[tuple[str, str]],
    disclosures: list[str],
    split_note: str,
    primary_table: str,
    eda_mode: str,
    table_stats: dict[str, dict[str, Any]],
    audit_path: pathlib.Path,
    canonical_targets_path: pathlib.Path,
) -> None:
    shutil.copyfile(canonical_targets_path, pack_dir / "targets.py")

    metadata = {
        "title": title,
        "id": f"<username>/{slug}",
        "subtitle": subtitle,
        "licenses": [{"name": "other"}],
        "keywords": keywords,
    }
    (pack_dir / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    relevant_assertions = [
        a for a in audit.get("assertions", [])
        if a.get("name") in REQUIRED_AUDIT_ASSERTIONS
        or any(a.get("name", "").startswith(prefix) for prefix in (
            "idx_", "us_sp500_", "etf_", "macro_fx_", "pihps_", "commodities_", "risk_factor_", "us_long_history_"
        ))
    ]
    quality_summary = {
        "slug": slug,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cutoff_date": AUDIT_CUTOFF_STR,
        "targets_sha256": sha256_file(pack_dir / "targets.py"),
        "audit_all_assertions_passed": audit.get("all_assertions_passed"),
        "assertions": relevant_assertions,
        "tables": table_stats,
    }
    (pack_dir / "quality_summary.json").write_text(json.dumps(quality_summary, indent=2) + "\n", encoding="utf-8")

    data_card = _render_data_card(slug, title, overview, pit_lags, disclosures, split_note, table_stats)
    (pack_dir / "DATA_CARD.md").write_text(data_card, encoding="utf-8")

    eda_code = _render_eda_starter(slug, primary_table, eda_mode)
    (pack_dir / "eda_starter.py").write_text(eda_code, encoding="utf-8")


def _build_pack_atomic(
    out_root: pathlib.Path,
    slug: str,
    builder_fn: Any,
    audit_path: pathlib.Path,
    canonical_targets_path: pathlib.Path,
) -> dict[str, Any]:
    out_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_root / f".tmp_{slug}_{os.getpid()}"
    final_dir = out_root / slug
    backup_dir = out_root / f".old_{slug}_{os.getpid()}"

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    if backup_dir.exists():
        shutil.rmtree(backup_dir)

    try:
        (tmp_dir / "tables").mkdir(parents=True, exist_ok=True)
        builder_fn(tmp_dir)
        gate = validate_pre_upload_gate(tmp_dir, audit_path, canonical_targets_path, max_bytes=MAX_PACK_BYTES)

        if final_dir.exists():
            os.replace(final_dir, backup_dir)
        os.replace(tmp_dir, final_dir)
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        gate["pack_dir"] = str(final_dir)
        return gate
    except Exception:
        if backup_dir.exists() and not final_dir.exists():
            os.replace(backup_dir, final_dir)
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        raise


def _populate_idx_alpha(pack_dir: pathlib.Path, audit_path: pathlib.Path, canonical_targets_path: pathlib.Path) -> None:
    tdir = pack_dir / "tables"
    stats: dict[str, dict[str, Any]] = {}

    for src_name, dst_name in (
        ("idx_candles_clean.parquet", "idx_candles.parquet"),
        ("idx_fundamentals_pit.parquet", "idx_fundamentals_pit.parquet"),
        ("idx_ksei_pit.parquet", "idx_ksei_pit.parquet"),
        ("macro_fx_usdidr_clean.parquet", "macro_fx_usdidr.parquet"),
        ("pihps_food_index_clean.parquet", "pihps_food_index.parquet"),
    ):
        stats[dst_name] = _write_pack_table(pl.read_parquet(CLEAN_ROOT / src_name), tdir / dst_name)

    for src_name, dst_name in (
        ("etf_daily_clean.parquet", "etf_daily_idx.parquet"),
        ("etf_flows_clean.parquet", "etf_flows_idx.parquet"),
    ):
        etf_df = pl.read_parquet(CLEAN_ROOT / src_name).filter(pl.col("symbol").is_in(list(IDX_ETF_SLICE)))
        if "us_avail_date" in etf_df.columns:
            etf_df = etf_df.drop("us_avail_date")
        stats[dst_name] = _write_pack_table(etf_df, tdir / dst_name)

    _write_bundle_metadata(
        pack_dir,
        slug="folium-idx-alpha",
        title="Folium IDX Alpha (PIT Multi-Factor)",
        subtitle="Point-in-time Indonesian equities, KSEI ownership flows, USD/IDR, PIHPS food inflation, and IDX-lagged ETFs",
        keywords=["finance", "indonesia", "idx", "quantitative-finance", "point-in-time"],
        overview=(
            "IDX equity research pack covering 887 currently listed Indonesian issuers (455 `in_idx500`), "
            "PIT fundamentals, KSEI monthly foreign/institutional/retail ownership, BI/ECB USD/IDR, PIHPS food index, "
            "and 16 cross-market ETFs lagged strictly by `idx_avail_date`."
        ),
        pit_lags=[
            ("idx_candles.parquet", "Daily OHLCV adjusted close; trading date close"),
            ("idx_fundamentals_pit.parquet", "Strict `avail_date > period` via earnings calendar or statutory lag"),
            ("idx_ksei_pit.parquet", "Monthly KSEI snapshot + 7d (`avail_date = date + 7d`, IDR only)"),
            ("macro_fx_usdidr.parquet", "BI/ECB/FX daily USD/IDR with strict PIT `avail_date`"),
            ("pihps_food_index.parquet", "PIHPS daily food price index with strict PIT `avail_date`"),
            ("etf_daily_idx.parquet / etf_flows_idx.parquet", "Strict `idx_avail_date` only (`us_avail_date` dropped); 16-ETF slice"),
        ],
        disclosures=[
            "**IDX survivorship-bias disclosure:** `idx_candles.parquet` covers **887 currently active IDX issuers** (no delisted/bankrupt IDX cohort; only 1 symbol ends before 2026-01-01). Backtest results carry upward survivorship bias.",
            "73 historical IDR/USD currency-switched issuers are flagged via `currency_switched_flag = true` in `idx_fundamentals_pit.parquet`; 269 negative-revenue rows are quarantined (`revenue_quarantined = true`).",
            "`idx_ksei_pit.parquet` enforces `currency == 'IDR'` across all rows (0 non-IDR codes).",
            "`etf_flows_idx.parquet` covers 13 of 16 sliced ETFs (`VWO`, `TLT`, `COPX` have price data in `etf_daily_idx.parquet` only).",
            "`valuation_history` is strictly excluded (known forward look-ahead and snapshot FX bias).",
        ],
        split_note="Train `<= 2021`, Val `2022–2023`, Test `2024–2026` (`embargo = 21` trading days via `targets.purge_train_mask`).",
        primary_table="idx_candles.parquet",
        eda_mode="idx",
        table_stats=stats,
        audit_path=audit_path,
        canonical_targets_path=canonical_targets_path,
    )


def _populate_us_sp500_survfree(pack_dir: pathlib.Path, audit_path: pathlib.Path, canonical_targets_path: pathlib.Path) -> None:
    tdir = pack_dir / "tables"
    stats: dict[str, dict[str, Any]] = {}

    for src_name, dst_name in (
        ("us_sp500_candles_clean.parquet", "us_candles.parquet"),
        ("us_sp500_fundamentals_pit.parquet", "us_fundamentals_pit.parquet"),
        ("us_sp500_microstructure_pit.parquet", "us_microstructure_pit.parquet"),
        ("etf_daily_clean.parquet", "etf_daily.parquet"),
        ("etf_flows_clean.parquet", "etf_flows.parquet"),
    ):
        stats[dst_name] = _write_pack_table(pl.read_parquet(CLEAN_ROOT / src_name), tdir / dst_name)

    insider = (
        pl.read_parquet(PARQUET_ROOT / "us_sp500_insider_sentiment.parquet")
        .with_columns(
            pl.date(pl.col("year").cast(pl.Int32), pl.col("month").cast(pl.Int32), 1)
            .dt.month_end()
            .alias("date")
        )
        .with_columns((pl.col("date") + pl.duration(days=35)).alias("avail_date"))
        .filter((pl.col("date") <= AUDIT_CUTOFF_DATE) & (pl.col("avail_date") <= AUDIT_CUTOFF_DATE))
        .select("symbol", "year", "month", "date", "avail_date", "change", "mspr")
        .sort(["symbol", "date"])
    )
    stats["us_insider_sentiment.parquet"] = _write_pack_table(insider, tdir / "us_insider_sentiment.parquet")

    membership = (
        pl.read_parquet(PARQUET_ROOT / "sp500_membership_history.parquet")
        .with_columns(
            pl.col("start_date").str.slice(0, 10).str.to_date(strict=False),
            pl.col("end_date").str.slice(0, 10).str.to_date(strict=False),
        )
        .filter(
            (pl.col("start_date").is_null() | (pl.col("start_date") <= AUDIT_CUTOFF_DATE))
            & (pl.col("end_date").is_null() | (pl.col("end_date") <= AUDIT_CUTOFF_DATE))
        )
        .sort(["ticker", "start_date"])
    )
    stats["sp500_membership_history.parquet"] = _write_pack_table(membership, tdir / "sp500_membership_history.parquet")

    ipo = pl.read_parquet(PARQUET_ROOT / "us_ipo_listings.parquet")
    for col in ("listing_date", "announced_date", "updated"):
        if col in ipo.columns and ipo.schema[col] == pl.String:
            ipo = ipo.with_columns(pl.col(col).str.slice(0, 10).str.to_date(strict=False))
    for col in ("listing_date", "announced_date", "updated"):
        if col in ipo.columns:
            ipo = ipo.filter(pl.col(col).is_null() | (pl.col(col) <= AUDIT_CUTOFF_DATE))
    stats["us_ipo_listings.parquet"] = _write_pack_table(ipo, tdir / "us_ipo_listings.parquet")

    _write_bundle_metadata(
        pack_dir,
        slug="folium-us-sp500-survfree",
        title="Folium US S&P 500 Survivorship-Free (PIT)",
        subtitle="960 clean USD US equities (active, Top 100 IPO, 374 exited S&P 500), PIT fundamentals, membership intervals, insider sentiment, and ETFs",
        keywords=["finance", "sp500", "survivorship-free", "point-in-time", "quantitative-finance"],
        overview=(
            "Survivorship-free US equity research pack covering 960 USD-only symbols (503 active S&P 500, 100 Top IPO, "
            "374 exited S&P 500; overlaps flagged), PIT fundamentals with EPS surprises (1985+), S&P 500 membership "
            "intervals (1996+), monthly insider sentiment MSPR, IPO listings (2018–2026), and US ETFs/flows."
        ),
        pit_lags=[
            ("us_candles.parquet", "Daily OHLCV adjusted close (USD-only; 86 foreign collisions removed)"),
            ("us_fundamentals_pit.parquet", "Strict `avail_date > period` via earnings calendar or statutory lag"),
            ("us_microstructure_pit.parquet", "Strict PIT `avail_date` (short interest / FINRA / insider)"),
            ("us_insider_sentiment.parquet", "`avail_date = month_end + 35d`; rows past `2026-12-28` (e.g., `2026-11`) dropped"),
            ("sp500_membership_history.parquet", "Exact PIT interval `[start_date, end_date]` starting `1996-01-02`"),
            ("etf_daily.parquet / etf_flows.parquet", "Full 55/46 ETF set with both `us_avail_date` and `idx_avail_date`"),
        ],
        disclosures=[
            "**Microstructure coverage caveat:** `us_microstructure_pit.parquet` covers 592 active/IPO symbols and only **6 of 374 exited S&P 500 names**. Do not treat missing microstructure rows on exited tickers as zero short interest.",
            "S&P 500 studies should mask cross-sectional universes using `sp500_membership_history.parquet` intervals (`start_date <= t <= end_date`).",
            "`us_candles.parquet` enforces strict `currency == 'USD'` (86 foreign ticker collisions and 5 null-currency symbols dropped).",
            "`valuation_history` is strictly excluded.",
        ],
        split_note="Train `<= 2019`, Val `2020–2022`, Test `2023–2026` (`embargo = 21` trading days via `targets.purge_train_mask`).",
        primary_table="us_candles.parquet",
        eda_mode="us",
        table_stats=stats,
        audit_path=audit_path,
        canonical_targets_path=canonical_targets_path,
    )


def _populate_cross_asset_macro_fx(pack_dir: pathlib.Path, audit_path: pathlib.Path, canonical_targets_path: pathlib.Path) -> None:
    tdir = pack_dir / "tables"
    stats: dict[str, dict[str, Any]] = {}

    fx_hourly = (
        pl.scan_parquet(str(SHARDS_ROOT / "shard_macro_etf_fx__fx_hourly" / "*.parquet"))
        .with_columns(pl.col("ts").str.to_datetime(time_zone="UTC", strict=False).alias("ts"))
        .filter(pl.col("ts").is_not_null())
        .with_columns(pl.col("ts").dt.date().alias("date"))
        .filter(pl.col("date") <= AUDIT_CUTOFF_DATE)
        .select("symbol", "ts", "date", "open", "high", "low", "close", "close_ask", "avg_spread", "quotes")
        .sort(["symbol", "ts"])
        .unique(subset=["symbol", "ts"], keep="last")
        .collect()
    )
    stats["fx_hourly.parquet"] = _write_pack_table(fx_hourly, tdir / "fx_hourly.parquet")

    crypto = build_crypto_top50_daily(
        SHARDS_ROOT / "shard_news_msci_energy__crypto_quotes",
        SHARDS_ROOT / "shard_macro_etf_fx__fx_hourly",
        cutoff=AUDIT_CUTOFF_DATE,
    )
    stats["crypto_top50_daily.parquet"] = _write_pack_table(crypto, tdir / "crypto_top50_daily.parquet")

    for src_name, dst_name in (
        ("risk_factor_returns_clean.parquet", "risk_factor_returns.parquet"),
        ("us_long_history_macro_clean.parquet", "us_long_history_macro.parquet"),
        ("commodities_clean.parquet", "commodities_clean.parquet"),
    ):
        stats[dst_name] = _write_pack_table(pl.read_parquet(CLEAN_ROOT / src_name), tdir / dst_name)

    jkp = (
        pl.read_parquet(str(SHARDS_ROOT / "shard_news_msci_energy__jkp_factor_returns" / "*.parquet"))
        .filter(pl.col("region").is_in(["idn", "usa"]))
        .with_columns(pl.col("date").str.slice(0, 10).str.to_date(strict=False))
        .filter(pl.col("date").is_not_null())
        .with_columns((pl.col("date") + pl.duration(days=45)).alias("avail_date"))
        .filter((pl.col("date") <= AUDIT_CUTOFF_DATE) & (pl.col("avail_date") <= AUDIT_CUTOFF_DATE))
        .select("region", "factor", "symbol", "date", "avail_date", "return", "direction", "n_stocks")
        .sort(["region", "factor", "date"])
    )
    stats["jkp_factor_returns.parquet"] = _write_pack_table(jkp, tdir / "jkp_factor_returns.parquet")

    vintages = (
        pl.read_parquet(str(SHARDS_ROOT / "shard_news_msci_energy__macro_vintages" / "*.parquet"))
        .with_columns(
            pl.col("date").str.slice(0, 10).str.to_date(strict=False),
            pl.col("valid_from").str.slice(0, 10).str.to_date(strict=False),
            pl.col("valid_to").str.slice(0, 10).str.to_date(strict=False),
        )
        .filter(
            (pl.col("date").is_not_null() & (pl.col("date") <= AUDIT_CUTOFF_DATE))
            & (pl.col("valid_from").is_null() | (pl.col("valid_from") <= AUDIT_CUTOFF_DATE))
            & (pl.col("valid_to").is_null() | (pl.col("valid_to") <= AUDIT_CUTOFF_DATE))
        )
        .select("series", "symbol", "date", "value", "valid_from", "valid_to")
        .sort(["series", "date", "valid_from"])
    )
    stats["macro_vintages.parquet"] = _write_pack_table(vintages, tdir / "macro_vintages.parquet")

    fred_core = build_macro_obs_core(
        SHARDS_ROOT / "shard_macro_etf_fx__fred_obs",
        FRED_CORE_LAGS,
        AUDIT_CUTOFF_DATE,
    )
    stats["fred_obs_core.parquet"] = _write_pack_table(fred_core, tdir / "fred_obs_core.parquet")

    ecb_core = build_macro_obs_core(
        SHARDS_ROOT / "shard_macro_etf_fx__ecb_obs",
        ECB_CORE_LAGS,
        AUDIT_CUTOFF_DATE,
    )
    stats["ecb_obs_core.parquet"] = _write_pack_table(ecb_core, tdir / "ecb_obs_core.parquet")

    _write_bundle_metadata(
        pack_dir,
        slug="folium-cross-asset-macro-fx",
        title="Folium Cross-Asset, Macro & FX (PIT)",
        subtitle="Spread-aware hourly FX, deduplicated daily crypto, global/JKP risk factors, ALFRED macro vintages, commodities, and curated FRED/ECB series",
        keywords=["finance", "macroeconomics", "forex", "crypto", "commodities", "factors"],
        overview=(
            "Cross-asset macro/FX research pack combining 14 hourly FX instruments (with `close_ask`, `avg_spread`, `quotes`), "
            "deduplicated daily UTC top-50 crypto panel, 128 Fama-French/risk factors, 153 JKP (`idn`+`usa`) factors, "
            "US long-history macro, 10 ALFRED-style revision-aware macro vintages, cadence-fixed commodities (114 series), "
            "and curated FRED/ECB core macro observations."
        ),
        pit_lags=[
            ("fx_hourly.parquet", "UTC hourly bar close (`ts <= 2026-12-28`)"),
            ("crypto_top50_daily.parquet", "Daily UTC close collapsed to last observation, `avail_date = date + 1d`"),
            ("risk_factor_returns.parquet", "Strict PIT `avail_date` from clean dataset builder"),
            ("jkp_factor_returns.parquet", "Month-end + 45d (`avail_date = date + 45d`, all `<= 2025-02-14`)"),
            ("macro_vintages.parquet", "True revision validity window `[valid_from, valid_to]`"),
            ("commodities_clean.parquet", "Per-row cadence-aware lag (`+1d` daily, `+35d` low_freq; `log_ret_1p` daily-only)"),
            ("fred_obs_core.parquet", "Curated daily `+1d`, weekly `+7d`, monthly `+45d`, quarterly `+120d`; `GDPPOT`/`NROU` excluded"),
            ("ecb_obs_core.parquet", "Daily FX/DFR `+1d`; monthly Euro 10Y yield `+35d`"),
        ],
        disclosures=[
            "**Crypto close-only disclosure:** `crypto_top50_daily.parquet` is **close-only** (no OHLC/volume). It selects the top 48 active (`max_date >= 2026-12-01`) deduplicated coins from `crypto_quotes` (numeric `_<digits>` aliases stripped and identical series fingerprints removed) plus daily UTC-collapsed `BTCUSD` and `ETHUSD` from `fx_hourly` (`source = 'fx_hourly'`).",
            "**Crypto shard alphabetical skew:** The 48 `crypto_quotes` coins skew alphabetically (`4`/`A`/`B..BNT`) because the underlying harvested shard only covers alphabetically up through `BNT`, and are **not** a market-cap-ranked top 48 (whereas `BTCUSD` and `ETHUSD` come from `fx_hourly`).",
            "**FRED projection exclusions:** `GDPPOT` and `NROU` (projections through `2036`) are excluded entirely from `fred_obs_core.parquet`. Note: `DGS3MO` is listed in `FRED_CORE_LAGS` but absent from the source FRED shard (0 rows).",
            "Revised macro backtests should prefer `macro_vintages.parquet` (true `valid_from`/`valid_to`) over latest-vintage `fred_obs_core.parquet`.",
            "`commodities_clean.parquet` enforces `no_cross_cadence_ret` (0 `log_ret_1p` values across `gap_days > 4`).",
            "`valuation_history` is strictly excluded.",
        ],
        split_note=(
            "Hourly FX: Train `<= 2023`, Val `2024`, Test `2025–2026` (`embargo = 24` hourly bars). "
            "Daily macro: Train `<= 2021`, Val `2022–2023`, Test `2024–2026` (`embargo = 21` trading days)."
        ),
        primary_table="fx_hourly.parquet",
        eda_mode="macro",
        table_stats=stats,
        audit_path=audit_path,
        canonical_targets_path=canonical_targets_path,
    )


def build_all_packs(
    out_root: pathlib.Path = DEFAULT_OUT_ROOT,
    audit_path: pathlib.Path = AUDIT_PATH,
    canonical_targets_path: pathlib.Path = CANONICAL_TARGETS_PATH,
) -> dict[str, Any]:
    """Build Wave 1 Packs 1–3 atomically with Hard Pre-Upload Gate verification."""
    specs = [
        ("folium-idx-alpha", lambda d: _populate_idx_alpha(d, audit_path, canonical_targets_path)),
        ("folium-us-sp500-survfree", lambda d: _populate_us_sp500_survfree(d, audit_path, canonical_targets_path)),
        ("folium-cross-asset-macro-fx", lambda d: _populate_cross_asset_macro_fx(d, audit_path, canonical_targets_path)),
    ]
    results: dict[str, Any] = {}
    for slug, fn in specs:
        res = _build_pack_atomic(out_root, slug, fn, audit_path, canonical_targets_path)
        results[slug] = res
        mb = res["total_bytes"] / (1024**2)
        print(f"[PASS] {slug}: {res['table_count']} tables, {mb:.2f} MB, targets_sha256={res['targets_sha256'][:12]}...")
    return results


if __name__ == "__main__":
    summary = build_all_packs()
    total_mb = sum(v["total_bytes"] for v in summary.values()) / (1024**2)
    print(f"All {len(summary)} Wave 1 packs passed Hard Pre-Upload Gate ({total_mb:.2f} MB total).")
