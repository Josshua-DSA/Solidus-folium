#!/usr/bin/env python3
"""Build atomic read-only <5 MB SQLite snapshot (data/folium_snapshot.db).

Reads audited Parquet tables from data/eulerpool/clean_parquet/ plus optional
research-track model bundles, validates zero-leakage and size constraints,
checks PRAGMA integrity_check, fsyncs, and swaps via os.replace.

Never modifies data/ihsg_trading.db or data/folium_state.db.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import pathlib
import sqlite3
from typing import Any

import polars as pl

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_CLEAN_DIR = REPO_ROOT / "data" / "eulerpool" / "clean_parquet"
DEFAULT_OUT_PATH = REPO_ROOT / "data" / "folium_snapshot.db"

AUDIT_CUTOFF_DATE = "2026-12-28"
AUDIT_CUTOFF_DT = dt.date.fromisoformat(AUDIT_CUTOFF_DATE)
SCHEMA_VERSION = "1"
MAX_SNAPSHOT_BYTES = 5_242_880  # 5 MiB strict ceiling
KSEI_MONTHS_CAP = 12
MACRO_DAYS_CAP = 756
RESEARCH_MODELS_CAP = 3
RESEARCH_DATES_CAP = 252
EY_QUARANTINE_ABS_LIMIT = 2.0
MIN_FACTOR_PILLARS = 3

IDX_SURVIVORSHIP_NOTE = (
    "Upward survivorship bias: idx_candles_clean covers 887 currently listed IDX "
    "issuers (only 1 symbol ends before 2026-01-01); delisted/bankrupt IDX firms "
    "are absent. Static research snapshot AS-OF 2026-12-28."
)

FACTOR_RANK_FORMULA = (
    "Equal-weight mean of cross-sectional average-tie percentile ranks (0..100) "
    "over [roe_ann, rev_yoy, ocf_to_net_income, earnings_yield_pit, smart_vs_retail_d3m] "
    "computed inside in_idx500==True; requires >=3 non-null finite pillars else NULL."
)

REGIME_TAG_THRESHOLDS = (
    "Priority: 1) FX_STRESS if usdidr_ret_20d>=0.025 or (eido_ret_20d<=-0.05 and usdidr_ret_20d>=0.01); "
    "2) INFLATION_PRESSURE if brent_ret_20d>=0.08 or pihps_trad_mom_21d>=0.03; "
    "3) RISK_ON if eido_ret_20d>=0.02 and (usdidr_ret_20d is null or usdidr_ret_20d<=0.005) "
    "and (eido_flow_pct_20d is null or eido_flow_pct_20d>=0.0); 4) NEUTRAL otherwise."
)

SNAPSHOT_DDL = """
CREATE TABLE snapshot_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE ksei_flow_deltas (
    symbol TEXT NOT NULL,
    code TEXT NOT NULL,
    date TEXT NOT NULL,
    avail_date TEXT NOT NULL,
    sector TEXT,
    foreign_pct REAL NOT NULL,
    foreign_inst_pct REAL NOT NULL,
    local_inst_pct REAL NOT NULL,
    local_retail_pct REAL NOT NULL,
    foreign_d1m REAL,
    foreign_d3m REAL,
    foreign_inst_d1m REAL,
    local_retail_d1m REAL,
    smart_vs_retail_d3m REAL,
    PRIMARY KEY (symbol, date)
);
CREATE INDEX idx_ksei_symbol_avail ON ksei_flow_deltas (symbol, avail_date DESC);

CREATE TABLE screener_pit_latest (
    symbol TEXT PRIMARY KEY,
    market TEXT NOT NULL DEFAULT 'IDX',
    in_idx500 INTEGER NOT NULL,
    sector TEXT,
    price_date TEXT NOT NULL,
    close_idr REAL NOT NULL,
    adv20_idr REAL,
    ret_20d REAL,
    ret_60d REAL,
    period TEXT,
    avail_date TEXT,
    avail_source TEXT,
    roe_ann REAL,
    net_margin REAL,
    debt_to_equity REAL,
    rev_yoy REAL,
    earn_yoy REAL,
    ocf_to_net_income REAL,
    earnings_yield_pit REAL,
    ey_quarantined INTEGER NOT NULL DEFAULT 0,
    foreign_d3m REAL,
    smart_vs_retail_d3m REAL,
    factor_rank_pct REAL,
    currency_switched INTEGER NOT NULL DEFAULT 0,
    detected_currency TEXT,
    revenue_quarantined INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX idx_screener_rank ON screener_pit_latest (in_idx500, factor_rank_pct DESC);

CREATE TABLE macro_regime_daily (
    date TEXT PRIMARY KEY,
    avail_date TEXT NOT NULL,
    usdidr_mid REAL,
    usdidr_ret_20d REAL,
    eido_ret_20d REAL,
    eido_flow_pct_20d REAL,
    idx_etf_flow_pct_20d REAL,
    brent_ret_20d REAL,
    gld_ret_20d REAL,
    pihps_trad_mom_21d REAL,
    us_10y_2y_spread REAL,
    regime_tag TEXT
);

CREATE TABLE research_oos_replay (
    model_id TEXT NOT NULL,
    date TEXT NOT NULL,
    ticker TEXT NOT NULL,
    fold_id INTEGER NOT NULL,
    p_loss REAL NOT NULL,
    p_neutral REAL NOT NULL,
    p_profit REAL NOT NULL,
    alpha_z REAL,
    confidence_1_5 INTEGER,
    top_drivers TEXT,
    PRIMARY KEY (model_id, date, ticker)
);
CREATE INDEX idx_research_ticker_date ON research_oos_replay (model_id, ticker, date DESC);
"""

FACTOR_PILLARS = (
    "roe_ann",
    "rev_yoy",
    "ocf_to_net_income",
    "earnings_yield_pit",
    "smart_vs_retail_d3m",
)
REQUIRED_RESEARCH_COLS = {
    "date",
    "ticker",
    "fold_id",
    "p_loss",
    "p_neutral",
    "p_profit",
}


def _finite_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _require_finite_prob(val: Any, model_id: str, field: str) -> float:
    if val is None or isinstance(val, bool):
        raise ValueError(
            f"Research bundle {model_id!r} has invalid {field}={val!r}"
        )
    try:
        f = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Research bundle {model_id!r} has invalid {field}={val!r}"
        ) from exc
    if not math.isfinite(f):
        raise ValueError(
            f"Research bundle {model_id!r} has non-finite {field}={val!r}"
        )
    return f


def _parse_confidence_1_5(conf_val: Any, model_id: str) -> int | None:
    if conf_val is None:
        return None
    if isinstance(conf_val, bool):
        raise ValueError(
            f"Research bundle {model_id!r} has invalid confidence_1_5={conf_val!r}"
        )
    try:
        f = float(conf_val)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Research bundle {model_id!r} has invalid confidence_1_5={conf_val!r}"
        ) from exc
    if math.isnan(f):
        return None
    if not math.isfinite(f):
        raise ValueError(
            f"Research bundle {model_id!r} has non-finite confidence_1_5={conf_val!r}"
        )
    return int(round(f))


def _iso_date(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, dt.datetime):
        return val.date().isoformat()
    if isinstance(val, dt.date):
        return val.isoformat()
    return str(val)[:10]


def _serialize_top_drivers(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, str):
        text = val.strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            items = [text]
        else:
            items = parsed if isinstance(parsed, list) else [parsed]
    elif isinstance(val, (list, tuple)):
        items = list(val)
    else:
        items = [val]
    return json.dumps(items[:3], separators=(",", ":"))


def _classify_regime(
    usdidr_ret_20d: float | None,
    eido_ret_20d: float | None,
    eido_flow_pct_20d: float | None,
    brent_ret_20d: float | None,
    pihps_trad_mom_21d: float | None,
) -> str:
    if (usdidr_ret_20d is not None and usdidr_ret_20d >= 0.025) or (
        eido_ret_20d is not None
        and eido_ret_20d <= -0.05
        and usdidr_ret_20d is not None
        and usdidr_ret_20d >= 0.01
    ):
        return "FX_STRESS"
    if (brent_ret_20d is not None and brent_ret_20d >= 0.08) or (
        pihps_trad_mom_21d is not None and pihps_trad_mom_21d >= 0.03
    ):
        return "INFLATION_PRESSURE"
    if (
        eido_ret_20d is not None
        and eido_ret_20d >= 0.02
        and (usdidr_ret_20d is None or usdidr_ret_20d <= 0.005)
        and (eido_flow_pct_20d is None or eido_flow_pct_20d >= 0.0)
    ):
        return "RISK_ON"
    return "NEUTRAL"


def _load_audit_metadata(clean_dir: pathlib.Path) -> tuple[str, str]:
    audit_path = clean_dir / "audit_report.json"
    if not audit_path.is_file():
        raise FileNotFoundError(f"Missing audit report: {audit_path}")
    audit_bytes = audit_path.read_bytes()
    audit = json.loads(audit_bytes.decode("utf-8"))
    if audit.get("all_assertions_passed") is not True:
        raise ValueError("audit_report.json does not have all_assertions_passed == true")
    cutoff = str(audit.get("cutoff_date") or AUDIT_CUTOFF_DATE)
    if cutoff > AUDIT_CUTOFF_DATE:
        raise ValueError(f"audit_report.json cutoff_date {cutoff} exceeds {AUDIT_CUTOFF_DATE}")
    return cutoff, hashlib.sha256(audit_bytes).hexdigest()


def _load_and_validate_research_bundles(
    research_bundles: list[pathlib.Path] | None,
    cutoff_date: str,
) -> tuple[list[tuple[Any, ...]], str]:
    if not research_bundles:
        return [], ""

    cutoff_dt = dt.date.fromisoformat(cutoff_date)
    by_model: dict[str, tuple[tuple[str, str, str, int], list[tuple[Any, ...]]]] = {}

    for idx, bundle_dir in enumerate(research_bundles):
        bundle_path = pathlib.Path(bundle_dir)
        manifest_path = bundle_path / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError(f"Missing manifest.json in research bundle: {bundle_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError(f"Invalid manifest.json object in {bundle_path}")

        track = manifest.get("track")
        if track != "research":
            raise ValueError(
                f"Rejected non-research bundle track={track!r} in {bundle_path}; "
                "only track=='research' is permitted in folium_snapshot.db"
            )

        model_id = manifest.get("model_id")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError(f"Missing or invalid model_id in {manifest_path}")
        model_id = model_id.strip()

        raw_end = manifest.get("data_end_date")
        if not isinstance(raw_end, str):
            raise ValueError(f"Missing data_end_date in {manifest_path}")
        end_dt = dt.date.fromisoformat(raw_end[:10])
        if end_dt > cutoff_dt:
            raise ValueError(
                f"Research bundle {model_id!r} data_end_date {end_dt} exceeds {cutoff_dt}"
            )

        preds_path = bundle_path / "oos_predictions.parquet"
        if not preds_path.is_file():
            raise ValueError(f"Missing oos_predictions.parquet in {bundle_path}")
        df = pl.read_parquet(preds_path)
        missing_cols = REQUIRED_RESEARCH_COLS - set(df.columns)
        if missing_cols:
            raise ValueError(
                f"Research bundle {model_id!r} missing required columns: {sorted(missing_cols)}"
            )

        date_dtype = df.schema["date"]
        if date_dtype in (pl.String, pl.Categorical):
            df = df.with_columns(
                pl.col("date").cast(pl.String).str.slice(0, 10).str.to_date("%Y-%m-%d", strict=True)
            )
        elif isinstance(date_dtype, pl.Datetime):
            df = df.with_columns(pl.col("date").dt.date())
        else:
            df = df.with_columns(pl.col("date").cast(pl.Date))
        if df.height > 0:
            max_date = df["date"].max()
            if max_date is not None and max_date > cutoff_dt:
                raise ValueError(
                    f"Research bundle {model_id!r} contains prediction date {max_date} > {cutoff_dt}"
                )
            keep_dates = (
                df.select("date")
                .drop_nulls()
                .unique()
                .sort("date", descending=True)
                .head(RESEARCH_DATES_CAP)
            )
            df = df.join(keep_dates, on="date", how="semi").sort(
                ["date", "ticker", "fold_id"], maintain_order=True
            )
            max_pred_iso = max_date.isoformat() if max_date is not None else ""
        else:
            max_pred_iso = ""

        # Deduplicate on (date, ticker), keeping last row deterministically.
        if df.height > 0:
            df = df.unique(subset=["date", "ticker"], keep="last", maintain_order=True)

        created_ts = str(manifest.get("trained_at") or manifest.get("created_at") or "")
        sort_key = (end_dt.isoformat(), created_ts, max_pred_iso, f"{idx:06d}")

        has_alpha = "alpha_z" in df.columns
        has_conf = "confidence_1_5" in df.columns
        has_drivers = "top_drivers" in df.columns

        rows: list[tuple[Any, ...]] = []
        for rec in df.iter_rows(named=True):
            d_iso = _iso_date(rec["date"])
            if d_iso is None:
                continue
            conf_val = rec["confidence_1_5"] if has_conf else None
            rows.append(
                (
                    model_id,
                    d_iso,
                    str(rec["ticker"]),
                    int(rec["fold_id"]),
                    _require_finite_prob(rec["p_loss"], model_id, "p_loss"),
                    _require_finite_prob(rec["p_neutral"], model_id, "p_neutral"),
                    _require_finite_prob(rec["p_profit"], model_id, "p_profit"),
                    _finite_float(rec["alpha_z"]) if has_alpha else None,
                    _parse_confidence_1_5(conf_val, model_id),
                    _serialize_top_drivers(rec["top_drivers"]) if has_drivers else None,
                )
            )

        prev = by_model.get(model_id)
        if prev is None or sort_key >= prev[0]:
            by_model[model_id] = (sort_key, rows)

    ordered = sorted(by_model.items(), key=lambda kv: kv[1][0], reverse=True)[
        :RESEARCH_MODELS_CAP
    ]
    active_model_id = ordered[0][0] if ordered else ""
    all_rows: list[tuple[Any, ...]] = []
    for _, (_, rows) in ordered:
        all_rows.extend(rows)
    return all_rows, active_model_id


def _build_ksei_full(clean_dir: pathlib.Path, cutoff_dt: dt.date) -> pl.DataFrame:
    df = (
        pl.read_parquet(clean_dir / "idx_ksei_pit.parquet")
        .filter((pl.col("date") <= cutoff_dt) & (pl.col("avail_date") <= cutoff_dt))
        .sort(["symbol", "date"])
    )
    return df.with_columns(
        [
            (pl.col("foreign_inst_pct") - pl.col("foreign_inst_pct").shift(3).over("symbol")).alias(
                "_foreign_inst_d3m"
            ),
            (pl.col("local_inst_pct") - pl.col("local_inst_pct").shift(3).over("symbol")).alias(
                "_local_inst_d3m"
            ),
            (pl.col("local_retail_pct") - pl.col("local_retail_pct").shift(3).over("symbol")).alias(
                "_local_retail_d3m"
            ),
        ]
    ).with_columns(
        (
            pl.col("_foreign_inst_d3m")
            + pl.col("_local_inst_d3m")
            - pl.col("_local_retail_d3m")
        ).alias("smart_vs_retail_d3m")
    )


def _extract_ksei_rows(ksei_full: pl.DataFrame) -> list[tuple[Any, ...]]:
    trimmed = ksei_full.sort(["symbol", "date"]).group_by("symbol", maintain_order=True).tail(
        KSEI_MONTHS_CAP
    )
    rows: list[tuple[Any, ...]] = []
    for rec in trimmed.iter_rows(named=True):
        rows.append(
            (
                str(rec["symbol"]),
                str(rec["code"]),
                _iso_date(rec["date"]),
                _iso_date(rec["avail_date"]),
                str(rec["sector"]) if rec["sector"] is not None else None,
                float(rec["foreign_pct_calc"]),
                float(rec["foreign_inst_pct"]),
                float(rec["local_inst_pct"]),
                float(rec["local_retail_pct"]),
                _finite_float(rec["foreign_pct_d1m"]),
                _finite_float(rec["foreign_pct_d3m"]),
                _finite_float(rec["foreign_inst_pct_d1m"]),
                _finite_float(rec["local_retail_pct_d1m"]),
                _finite_float(rec["smart_vs_retail_d3m"]),
            )
        )
    return rows


def _compute_factor_ranks(records: list[dict[str, Any]]) -> None:
    idx500_indices = [i for i, r in enumerate(records) if r["in_idx500"] == 1]
    pillar_pcts: dict[int, list[float]] = {i: [] for i in idx500_indices}

    for col in FACTOR_PILLARS:
        vals = [
            (i, records[i][col])
            for i in idx500_indices
            if records[i][col] is not None and math.isfinite(records[i][col])
        ]
        n = len(vals)
        if n == 0:
            continue
        series = pl.Series(col, [v for _, v in vals], dtype=pl.Float64)
        ranks = series.rank(method="average").to_list()
        for (rec_idx, _), rk in zip(vals, ranks):
            pillar_pcts[rec_idx].append((rk / n) * 100.0)

    for rec in records:
        rec["factor_rank_pct"] = None
    for i in idx500_indices:
        pcts = pillar_pcts[i]
        if len(pcts) >= MIN_FACTOR_PILLARS:
            records[i]["factor_rank_pct"] = sum(pcts) / len(pcts)


def _extract_screener_rows(
    clean_dir: pathlib.Path,
    ksei_full: pl.DataFrame,
    cutoff_dt: dt.date,
) -> list[tuple[Any, ...]]:
    candles = (
        pl.read_parquet(clean_dir / "idx_candles_clean.parquet")
        .filter(pl.col("date") <= cutoff_dt)
        .sort(["symbol", "date"])
        .with_columns(
            [
                pl.col("dollar_volume")
                .rolling_mean(window_size=20, min_samples=1)
                .over("symbol")
                .alias("adv20_idr"),
                (pl.col("close_adj") / pl.col("close_adj").shift(20).over("symbol") - 1.0).alias(
                    "ret_20d"
                ),
                (pl.col("close_adj") / pl.col("close_adj").shift(60).over("symbol") - 1.0).alias(
                    "ret_60d"
                ),
            ]
        )
    )
    latest_candles = (
        candles.group_by("symbol", maintain_order=True)
        .last()
        .select(
            [
                "symbol",
                "in_idx500",
                pl.col("date").alias("price_date"),
                pl.col("close").alias("close_idr"),
                "adv20_idr",
                "ret_20d",
                "ret_60d",
            ]
        )
    )

    sym_dates = latest_candles.select(["symbol", "price_date"])

    fund_cols = [
        "symbol",
        "period",
        "avail_date",
        "avail_source",
        "detected_currency",
        "currency_switched_flag",
        "revenue_quarantined",
        "roe_ann",
        "net_margin",
        "debt_to_equity",
        "rev_yoy",
        "earn_yoy",
        "ocf_to_net_income",
        "diluted_eps_norm",
    ]
    fund_latest = (
        pl.read_parquet(clean_dir / "idx_fundamentals_pit.parquet")
        .select(fund_cols)
        .filter(pl.col("avail_date") <= cutoff_dt)
        .join(sym_dates, on="symbol", how="inner")
        .filter(pl.col("avail_date") <= pl.col("price_date"))
        .sort(["symbol", "avail_date", "period"])
        .group_by("symbol", maintain_order=True)
        .last()
        .drop("price_date")
    )

    ksei_latest = (
        ksei_full.select(
            [
                "symbol",
                "avail_date",
                "date",
                "sector",
                pl.col("foreign_pct_d3m").alias("foreign_d3m"),
                "smart_vs_retail_d3m",
            ]
        )
        .join(sym_dates, on="symbol", how="inner")
        .filter(pl.col("avail_date") <= pl.col("price_date"))
        .sort(["symbol", "avail_date", "date"])
        .group_by("symbol", maintain_order=True)
        .last()
        .select(["symbol", "sector", "foreign_d3m", "smart_vs_retail_d3m"])
    )

    merged = (
        latest_candles.join(fund_latest, on="symbol", how="left")
        .join(ksei_latest, on="symbol", how="left")
        .sort("symbol")
    )

    records: list[dict[str, Any]] = []
    for rec in merged.iter_rows(named=True):
        close_idr = _finite_float(rec["close_idr"])
        eps_norm = _finite_float(rec["diluted_eps_norm"])
        ey_quarantined = 0
        ey_pit: float | None = None
        if close_idr is not None and close_idr > 0.0 and eps_norm is not None:
            raw_ey = _finite_float((eps_norm * 4.0) / close_idr)
            if raw_ey is not None:
                if abs(raw_ey) > EY_QUARANTINE_ABS_LIMIT:
                    ey_quarantined = 1
                else:
                    ey_pit = raw_ey

        records.append(
            {
                "symbol": str(rec["symbol"]),
                "market": "IDX",
                "in_idx500": 1 if bool(rec["in_idx500"]) else 0,
                "sector": str(rec["sector"]) if rec["sector"] is not None else None,
                "price_date": _iso_date(rec["price_date"]),
                "close_idr": close_idr if close_idr is not None else 0.0,
                "adv20_idr": _finite_float(rec["adv20_idr"]),
                "ret_20d": _finite_float(rec["ret_20d"]),
                "ret_60d": _finite_float(rec["ret_60d"]),
                "period": _iso_date(rec["period"]),
                "avail_date": _iso_date(rec["avail_date"]),
                "avail_source": str(rec["avail_source"]) if rec["avail_source"] is not None else None,
                "roe_ann": _finite_float(rec["roe_ann"]),
                "net_margin": _finite_float(rec["net_margin"]),
                "debt_to_equity": _finite_float(rec["debt_to_equity"]),
                "rev_yoy": _finite_float(rec["rev_yoy"]),
                "earn_yoy": _finite_float(rec["earn_yoy"]),
                "ocf_to_net_income": _finite_float(rec["ocf_to_net_income"]),
                "earnings_yield_pit": ey_pit,
                "ey_quarantined": ey_quarantined,
                "foreign_d3m": _finite_float(rec["foreign_d3m"]),
                "smart_vs_retail_d3m": _finite_float(rec["smart_vs_retail_d3m"]),
                "factor_rank_pct": None,
                "currency_switched": 1 if bool(rec["currency_switched_flag"]) else 0,
                "detected_currency": (
                    str(rec["detected_currency"]) if rec["detected_currency"] is not None else None
                ),
                "revenue_quarantined": 1 if bool(rec["revenue_quarantined"]) else 0,
            }
        )

    _compute_factor_ranks(records)

    cols = (
        "symbol",
        "market",
        "in_idx500",
        "sector",
        "price_date",
        "close_idr",
        "adv20_idr",
        "ret_20d",
        "ret_60d",
        "period",
        "avail_date",
        "avail_source",
        "roe_ann",
        "net_margin",
        "debt_to_equity",
        "rev_yoy",
        "earn_yoy",
        "ocf_to_net_income",
        "earnings_yield_pit",
        "ey_quarantined",
        "foreign_d3m",
        "smart_vs_retail_d3m",
        "factor_rank_pct",
        "currency_switched",
        "detected_currency",
        "revenue_quarantined",
    )
    return [tuple(r[c] for c in cols) for r in records]


def _extract_macro_rows(clean_dir: pathlib.Path, cutoff_dt: dt.date) -> list[tuple[Any, ...]]:
    fx = (
        pl.read_parquet(clean_dir / "macro_fx_usdidr_clean.parquet")
        .filter((pl.col("date") <= cutoff_dt) & (pl.col("avail_date") <= cutoff_dt))
        .sort("date")
        .with_columns((pl.col("usdidr_mid") / pl.col("usdidr_mid").shift(20) - 1.0).alias("usdidr_ret_20d"))
        .select(["date", "avail_date", "usdidr_mid", "usdidr_ret_20d"])
        .sort("avail_date")
    )

    etf_daily = pl.read_parquet(clean_dir / "etf_daily_clean.parquet").filter(
        (pl.col("date") <= cutoff_dt) & (pl.col("idx_avail_date") <= cutoff_dt)
    )
    eido_daily = (
        etf_daily.filter(pl.col("symbol") == "EIDO")
        .sort("date")
        .with_columns((pl.col("close_adj") / pl.col("close_adj").shift(20) - 1.0).alias("eido_ret_20d"))
        .select(["date", pl.col("idx_avail_date").alias("_eido_avail"), "eido_ret_20d"])
        .sort(["_eido_avail", "date"])
        .unique(subset=["_eido_avail"], keep="last", maintain_order=True)
        .drop("date")
    )
    gld_daily = (
        etf_daily.filter(pl.col("symbol") == "GLD")
        .sort("date")
        .with_columns((pl.col("close_adj") / pl.col("close_adj").shift(20) - 1.0).alias("gld_ret_20d"))
        .select(["date", pl.col("idx_avail_date").alias("_gld_avail"), "gld_ret_20d"])
        .sort(["_gld_avail", "date"])
        .unique(subset=["_gld_avail"], keep="last", maintain_order=True)
        .drop("date")
    )

    etf_flows = pl.read_parquet(clean_dir / "etf_flows_clean.parquet").filter(
        (pl.col("date") <= cutoff_dt) & (pl.col("idx_avail_date") <= cutoff_dt)
    )
    eido_flows = (
        etf_flows.filter(pl.col("symbol") == "EIDO")
        .select(
            [
                "date",
                pl.col("idx_avail_date").alias("_eido_flow_avail"),
                pl.col("flow_pct_20d_sum").alias("eido_flow_pct_20d"),
            ]
        )
        .sort(["_eido_flow_avail", "date"])
        .unique(subset=["_eido_flow_avail"], keep="last", maintain_order=True)
        .drop("date")
    )
    idx_flows = (
        etf_flows.filter(pl.col("symbol") == "IDX")
        .select(
            [
                "date",
                pl.col("idx_avail_date").alias("_idx_flow_avail"),
                pl.col("flow_pct_20d_sum").alias("idx_etf_flow_pct_20d"),
            ]
        )
        .sort(["_idx_flow_avail", "date"])
        .unique(subset=["_idx_flow_avail"], keep="last", maintain_order=True)
        .drop("date")
    )

    brent = (
        pl.read_parquet(clean_dir / "commodities_clean.parquet")
        .filter(
            (pl.col("symbol") == "BRENT_CRUDE")
            & (pl.col("date") <= cutoff_dt)
            & (pl.col("avail_date") <= cutoff_dt)
        )
        .sort("date")
        .with_columns((pl.col("price") / pl.col("price").shift(20) - 1.0).alias("brent_ret_20d"))
        .select(["date", pl.col("avail_date").alias("_brent_avail"), "brent_ret_20d"])
        .sort(["_brent_avail", "date"])
        .unique(subset=["_brent_avail"], keep="last", maintain_order=True)
        .drop("date")
    )

    pihps = (
        pl.read_parquet(clean_dir / "pihps_food_index_clean.parquet")
        .filter(
            (pl.col("price_type") == "traditional market")
            & (pl.col("date") <= cutoff_dt)
            & (pl.col("avail_date") <= cutoff_dt)
        )
        .select(
            [
                "date",
                pl.col("avail_date").alias("_pihps_avail"),
                pl.col("food_mom_21d").alias("pihps_trad_mom_21d"),
            ]
        )
        .sort(["_pihps_avail", "date"])
        .unique(subset=["_pihps_avail"], keep="last", maintain_order=True)
        .drop("date")
    )

    usm = pl.read_parquet(clean_dir / "us_long_history_macro_clean.parquet").filter(
        (pl.col("date") <= cutoff_dt) & (pl.col("avail_date") <= cutoff_dt)
    )
    y10 = usm.filter(pl.col("series") == "yield_10_year").select(
        ["date", pl.col("avail_date").alias("_a10"), pl.col("value").alias("_y10")]
    )
    y2 = usm.filter(pl.col("series") == "yield_2_year").select(
        ["date", pl.col("avail_date").alias("_a2"), pl.col("value").alias("_y2")]
    )
    spread = (
        y10.join(y2, on="date", how="inner")
        .with_columns(
            [
                pl.max_horizontal("_a10", "_a2").alias("_spread_avail"),
                (pl.col("_y10") - pl.col("_y2")).alias("us_10y_2y_spread"),
            ]
        )
        .select(["date", "_spread_avail", "us_10y_2y_spread"])
        .sort(["_spread_avail", "date"])
        .unique(subset=["_spread_avail"], keep="last", maintain_order=True)
        .drop("date")
    )

    joined = (
        fx.join_asof(eido_daily, left_on="avail_date", right_on="_eido_avail", strategy="backward")
        .join_asof(eido_flows, left_on="avail_date", right_on="_eido_flow_avail", strategy="backward")
        .join_asof(idx_flows, left_on="avail_date", right_on="_idx_flow_avail", strategy="backward")
        .join_asof(brent, left_on="avail_date", right_on="_brent_avail", strategy="backward")
        .join_asof(gld_daily, left_on="avail_date", right_on="_gld_avail", strategy="backward")
        .join_asof(pihps, left_on="avail_date", right_on="_pihps_avail", strategy="backward")
        .join_asof(spread, left_on="avail_date", right_on="_spread_avail", strategy="backward")
        .sort("date")
        .tail(MACRO_DAYS_CAP)
    )

    rows: list[tuple[Any, ...]] = []
    for rec in joined.iter_rows(named=True):
        fx_ret = _finite_float(rec["usdidr_ret_20d"])
        eido_ret = _finite_float(rec["eido_ret_20d"])
        eido_flow = _finite_float(rec["eido_flow_pct_20d"])
        idx_flow = _finite_float(rec["idx_etf_flow_pct_20d"])
        brent_ret = _finite_float(rec["brent_ret_20d"])
        gld_ret = _finite_float(rec["gld_ret_20d"])
        pihps_mom = _finite_float(rec["pihps_trad_mom_21d"])
        us_spread = _finite_float(rec["us_10y_2y_spread"])
        rows.append(
            (
                _iso_date(rec["date"]),
                _iso_date(rec["avail_date"]),
                _finite_float(rec["usdidr_mid"]),
                fx_ret,
                eido_ret,
                eido_flow,
                idx_flow,
                brent_ret,
                gld_ret,
                pihps_mom,
                us_spread,
                _classify_regime(fx_ret, eido_ret, eido_flow, brent_ret, pihps_mom),
            )
        )
    return rows


def _load_existing_research_state(
    existing_db: pathlib.Path,
) -> tuple[list[tuple[Any, ...]], str]:
    if not existing_db.is_file():
        return [], ""
    conn = sqlite3.connect(f"{existing_db.resolve().as_uri()}?mode=ro", uri=True)
    try:
        tbl = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='research_oos_replay'"
        ).fetchone()
        if tbl is None:
            return [], ""
        rows = conn.execute(
            """
            SELECT model_id, date, ticker, fold_id, p_loss, p_neutral, p_profit,
                   alpha_z, confidence_1_5, top_drivers
            FROM research_oos_replay
            """
        ).fetchall()
        if not rows:
            return [], ""
        active_model_id = ""
        meta_tbl = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='snapshot_meta'"
        ).fetchone()
        if meta_tbl is not None:
            row = conn.execute(
                "SELECT value FROM snapshot_meta WHERE key = 'active_research_model_id'"
            ).fetchone()
            if row is not None and row[0]:
                active_model_id = str(row[0])
        return rows, active_model_id
    except sqlite3.Error:
        return [], ""
    finally:
        conn.close()


def build_snapshot(
    out_path: pathlib.Path,
    research_bundles: list[pathlib.Path] | None = None,
    *,
    clean_dir: pathlib.Path | None = None,
    clear_research: bool = False,
) -> dict[str, Any]:
    out_path = pathlib.Path(out_path)
    src_dir = pathlib.Path(clean_dir) if clean_dir is not None else DEFAULT_CLEAN_DIR
    tmp_path = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")

    # Validate audit gate and research bundles before touching disk.
    cutoff_date, audit_sha = _load_audit_metadata(src_dir)
    cutoff_dt = dt.date.fromisoformat(cutoff_date)
    if research_bundles:
        research_rows, active_model_id = _load_and_validate_research_bundles(
            research_bundles, cutoff_date
        )
    elif clear_research:
        research_rows, active_model_id = [], ""
    else:
        research_rows, active_model_id = _load_existing_research_state(out_path)

    ksei_full = _build_ksei_full(src_dir, cutoff_dt)
    ksei_rows = _extract_ksei_rows(ksei_full)
    screener_rows = _extract_screener_rows(src_dir, ksei_full, cutoff_dt)
    macro_rows = _extract_macro_rows(src_dir, cutoff_dt)

    built_at_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    meta_rows = [
        ("schema_version", SCHEMA_VERSION),
        ("data_as_of", cutoff_date),
        ("built_at_utc", built_at_utc),
        ("idx_survivorship_note", IDX_SURVIVORSHIP_NOTE),
        ("active_research_model_id", active_model_id),
        ("source_audit_sha256", audit_sha),
        ("factor_rank_formula", FACTOR_RANK_FORMULA),
        ("regime_tag_thresholds", REGIME_TAG_THRESHOLDS),
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if tmp_path.exists():
        tmp_path.unlink()

    try:
        conn = sqlite3.connect(str(tmp_path))
        try:
            conn.executescript(SNAPSHOT_DDL)
            conn.executemany(
                "INSERT INTO snapshot_meta (key, value) VALUES (?, ?)", meta_rows
            )
            conn.executemany(
                """
                INSERT INTO ksei_flow_deltas (
                    symbol, code, date, avail_date, sector,
                    foreign_pct, foreign_inst_pct, local_inst_pct, local_retail_pct,
                    foreign_d1m, foreign_d3m, foreign_inst_d1m, local_retail_d1m,
                    smart_vs_retail_d3m
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ksei_rows,
            )
            conn.executemany(
                """
                INSERT INTO screener_pit_latest (
                    symbol, market, in_idx500, sector, price_date, close_idr,
                    adv20_idr, ret_20d, ret_60d, period, avail_date, avail_source,
                    roe_ann, net_margin, debt_to_equity, rev_yoy, earn_yoy,
                    ocf_to_net_income, earnings_yield_pit, ey_quarantined,
                    foreign_d3m, smart_vs_retail_d3m, factor_rank_pct,
                    currency_switched, detected_currency, revenue_quarantined
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                screener_rows,
            )
            conn.executemany(
                """
                INSERT INTO macro_regime_daily (
                    date, avail_date, usdidr_mid, usdidr_ret_20d,
                    eido_ret_20d, eido_flow_pct_20d, idx_etf_flow_pct_20d,
                    brent_ret_20d, gld_ret_20d, pihps_trad_mom_21d,
                    us_10y_2y_spread, regime_tag
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                macro_rows,
            )
            conn.executemany(
                """
                INSERT INTO research_oos_replay (
                    model_id, date, ticker, fold_id, p_loss, p_neutral, p_profit,
                    alpha_z, confidence_1_5, top_drivers
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                research_rows,
            )
            conn.commit()
            check = conn.execute("PRAGMA integrity_check").fetchone()
            if check != ("ok",):
                raise RuntimeError(f"SQLite integrity_check failed: {check!r}")
        finally:
            conn.close()

        size_bytes = tmp_path.stat().st_size
        if size_bytes >= MAX_SNAPSHOT_BYTES:
            raise ValueError(
                f"Snapshot size {size_bytes} bytes exceeds limit {MAX_SNAPSHOT_BYTES}"
            )

        fd = os.open(tmp_path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return {
        "out_path": str(out_path),
        "size_bytes": size_bytes,
        "data_as_of": cutoff_date,
        "active_research_model_id": active_model_id,
        "row_counts": {
            "snapshot_meta": len(meta_rows),
            "ksei_flow_deltas": len(ksei_rows),
            "screener_pit_latest": len(screener_rows),
            "macro_regime_daily": len(macro_rows),
            "research_oos_replay": len(research_rows),
        },
        "ey_quarantined_count": sum(1 for r in screener_rows if r[19] == 1),
        "currency_switched_count": sum(1 for r in screener_rows if r[23] == 1),
        "revenue_quarantined_count": sum(1 for r in screener_rows if r[25] == 1),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build atomic <5 MB Folium SQLite snapshot.")
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=DEFAULT_OUT_PATH,
        help="Output SQLite snapshot path (default: data/folium_snapshot.db)",
    )
    parser.add_argument(
        "--clean-dir",
        type=pathlib.Path,
        default=DEFAULT_CLEAN_DIR,
        help="Directory containing clean_parquet tables and audit_report.json",
    )
    parser.add_argument(
        "--research-bundle",
        type=pathlib.Path,
        action="append",
        dest="research_bundles",
        default=None,
        help="Optional research-track bundle dir (manifest.json + oos_predictions.parquet)",
    )
    parser.add_argument(
        "--clear-research",
        action="store_true",
        default=False,
        help="Clear existing research_oos_replay rows when no --research-bundle is supplied",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = build_snapshot(
        args.out,
        research_bundles=args.research_bundles,
        clean_dir=args.clean_dir,
        clear_research=args.clear_research,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
