"""Multimodal IDX research pipeline (OHLCV + KSEI + PIT fundamentals + macro).

Builds a Point-In-Time (PIT) supervised dataset from the audited Eulerpool
parquet pack (`data/eulerpool/ml_packs/folium-idx-alpha/tables/`), evaluates a
multiclass LightGBM classifier with PurgedWalkForwardCV, extracts per-row
TreeSHAP top-3 signed drivers (`pred_contrib=True`), exports a research-track
bundle to `artifacts/research/idx_multimodal_lgbm_v1/`, and idempotently
registers it in `data/folium_state.db` (`track='research'`, `stage='staging'`).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import pathlib
import sqlite3
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import f1_score, log_loss, roc_auc_score

from ml_lab.labeling import label_triple_barrier
from ml_lab.registry import REGISTRY_DDL
from ml_lab.validation import PurgedWalkForwardCV

DEFAULT_CUTOFF_DATE = "2026-12-28"
DEFAULT_MODEL_ID = "idx_multimodal_lgbm_v1"
MAX_REPLAY_TICKERS = 100
MAX_REPLAY_DATES = 60
MIN_WARMUP_BARS = 60
EY_QUARANTINE_ABS_LIMIT = 2.0

SURVIVORSHIP_PIT_NOTE = (
    "Upward survivorship bias: idx_candles in_idx500==True reflects currently listed "
    "IDX500 constituents (delisted/bankrupt issuers absent). All exogenous tables "
    "(KSEI ownership, PIT fundamentals, USD/IDR FX, ETF flows, PIHPS food index) "
    "are joined via strict backward join_asof (avail_date <= date; idx_avail_date <= date) "
    "and capped at data_end_date <= 2026-12-28."
)

MULTIMODAL_FEATURES: list[str] = [
    # Price / Momentum / Volatility
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "ret_60d",
    "vol_5d",
    "vol_20d",
    "hl_range_20d",
    "adv20_log",
    "vol_ratio_5_20",
    "rsi_14",
    "dist_sma20",
    # KSEI Ownership & Smart-vs-Retail Flows
    "foreign_pct_calc",
    "foreign_inst_pct",
    "local_retail_pct",
    "foreign_pct_d1m",
    "foreign_pct_d3m",
    "foreign_inst_pct_d1m",
    "local_retail_pct_d1m",
    "smart_vs_retail_d3m",
    # PIT Fundamentals
    "roe_ann",
    "net_margin",
    "debt_to_equity",
    "rev_yoy",
    "earn_yoy",
    "ocf_to_net_income",
    "fcf_margin",
    "earnings_yield_pit",
    # Macro & Cross-Asset
    "usdidr_ret_20d",
    "usdidr_vol_20d",
    "eido_flow_pct_20d",
    "idx_etf_flow_pct_20d",
    "pihps_trad_mom_21d",
]


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_cutoff(cutoff_date: str | dt.date) -> dt.date:
    if isinstance(cutoff_date, dt.date):
        return cutoff_date
    return dt.date.fromisoformat(str(cutoff_date)[:10])


def compute_price_features(candles: pl.DataFrame) -> pl.DataFrame:
    """Compute technical price/momentum/volatility features per symbol."""
    eps = 1e-9
    df = (
        candles.sort(["symbol", "date"])
        .with_columns(
            [
                pl.col("close_adj").cast(pl.Float64).alias("_c"),
                pl.col("high_adj").cast(pl.Float64).alias("_h"),
                pl.col("low_adj").cast(pl.Float64).alias("_l"),
                pl.col("dollar_volume").cast(pl.Float64).fill_null(0.0).alias("_dv"),
            ]
        )
        .with_columns(
            [
                (pl.col("_c") / pl.col("_c").shift(1).over("symbol")).log().alias("_log_ret"),
                (pl.col("_c") / pl.col("_c").shift(1).over("symbol") - 1.0).alias("ret_1d"),
                (pl.col("_c") / pl.col("_c").shift(5).over("symbol") - 1.0).alias("ret_5d"),
                (pl.col("_c") / pl.col("_c").shift(20).over("symbol") - 1.0).alias("ret_20d"),
                (pl.col("_c") / pl.col("_c").shift(60).over("symbol") - 1.0).alias("ret_60d"),
                ((pl.col("_h") - pl.col("_l")) / (pl.col("_c") + eps)).alias("_hl_pct"),
                (pl.col("_c") - pl.col("_c").shift(1).over("symbol")).alias("_delta"),
                pl.col("_c").rolling_mean(window_size=20, min_samples=20).over("symbol").alias("_sma20"),
                pl.col("_dv").rolling_mean(window_size=5, min_samples=5).over("symbol").alias("_adv5"),
                pl.col("_dv").rolling_mean(window_size=20, min_samples=20).over("symbol").alias("_adv20"),
            ]
        )
        .with_columns(
            [
                pl.col("_log_ret").rolling_std(window_size=5, min_samples=5, ddof=1).over("symbol").alias("vol_5d"),
                pl.col("_log_ret").rolling_std(window_size=20, min_samples=20, ddof=1).over("symbol").alias("vol_20d"),
                pl.col("_hl_pct").rolling_mean(window_size=20, min_samples=20).over("symbol").alias("hl_range_20d"),
                (pl.col("_adv20").clip(lower_bound=0.0) + 1.0).log().alias("adv20_log"),
                (pl.col("_adv5") / (pl.col("_adv20") + 1.0)).alias("vol_ratio_5_20"),
                ((pl.col("_c") - pl.col("_sma20")) / (pl.col("_sma20") + eps)).alias("dist_sma20"),
                pl.when(pl.col("_delta") > 0.0).then(pl.col("_delta")).otherwise(0.0).alias("_gain"),
                pl.when(pl.col("_delta") < 0.0).then(-pl.col("_delta")).otherwise(0.0).alias("_loss"),
            ]
        )
        .with_columns(
            [
                pl.col("_gain").rolling_mean(window_size=14, min_samples=14).over("symbol").alias("_ag"),
                pl.col("_loss").rolling_mean(window_size=14, min_samples=14).over("symbol").alias("_al"),
            ]
        )
        .with_columns(
            (100.0 - (100.0 / (1.0 + pl.col("_ag") / (pl.col("_al") + eps)))).alias("rsi_14")
        )
        .drop(
            [
                "_c",
                "_h",
                "_l",
                "_dv",
                "_log_ret",
                "_hl_pct",
                "_delta",
                "_sma20",
                "_adv5",
                "_gain",
                "_loss",
                "_ag",
                "_al",
            ]
        )
    )
    return df


def prepare_ksei_pit(ksei: pl.DataFrame, cutoff_dt: dt.date) -> pl.DataFrame:
    """Filter KSEI ownership table and compute 3m smart-vs-retail delta before PIT join."""
    df = (
        ksei.filter(
            (pl.col("in_idx500") == True)  # noqa: E712
            & (pl.col("date") <= cutoff_dt)
            & (pl.col("avail_date") <= cutoff_dt)
        )
        .sort(["symbol", "date"])
        .with_columns(
            [
                (
                    pl.col("foreign_inst_pct").cast(pl.Float64)
                    - pl.col("foreign_inst_pct").cast(pl.Float64).shift(3).over("symbol")
                ).alias("_fi_d3m"),
                (
                    pl.col("local_inst_pct").cast(pl.Float64)
                    - pl.col("local_inst_pct").cast(pl.Float64).shift(3).over("symbol")
                ).alias("_li_d3m"),
                (
                    pl.col("local_retail_pct").cast(pl.Float64)
                    - pl.col("local_retail_pct").cast(pl.Float64).shift(3).over("symbol")
                ).alias("_lr_d3m"),
            ]
        )
        .with_columns(
            (pl.col("_fi_d3m") + pl.col("_li_d3m") - pl.col("_lr_d3m")).alias("smart_vs_retail_d3m")
        )
        .select(
            [
                "symbol",
                "date",
                "avail_date",
                pl.col("foreign_pct_calc").cast(pl.Float64),
                pl.col("foreign_inst_pct").cast(pl.Float64),
                pl.col("local_retail_pct").cast(pl.Float64),
                pl.col("foreign_pct_d1m").cast(pl.Float64),
                pl.col("foreign_pct_d3m").cast(pl.Float64),
                pl.col("foreign_inst_pct_d1m").cast(pl.Float64),
                pl.col("local_retail_pct_d1m").cast(pl.Float64),
                "smart_vs_retail_d3m",
            ]
        )
        .sort(["symbol", "avail_date", "date"])
        .unique(subset=["symbol", "avail_date"], keep="last", maintain_order=True)
        .drop("date")
        .sort("avail_date")
    )
    return df


def prepare_fundamentals_pit(fund: pl.DataFrame, cutoff_dt: dt.date) -> pl.DataFrame:
    """Deduplicate PIT fundamentals by (symbol, avail_date)."""
    return (
        fund.filter((pl.col("in_idx500") == True) & (pl.col("avail_date") <= cutoff_dt))  # noqa: E712
        .select(
            [
                "symbol",
                "period",
                "avail_date",
                pl.col("roe_ann").cast(pl.Float64),
                pl.col("net_margin").cast(pl.Float64),
                pl.col("debt_to_equity").cast(pl.Float64),
                pl.col("rev_yoy").cast(pl.Float64),
                pl.col("earn_yoy").cast(pl.Float64),
                pl.col("ocf_to_net_income").cast(pl.Float64),
                pl.col("fcf_margin").cast(pl.Float64),
                pl.col("diluted_eps_norm").cast(pl.Float64),
            ]
        )
        .sort(["symbol", "avail_date", "period"])
        .unique(subset=["symbol", "avail_date"], keep="last", maintain_order=True)
        .drop("period")
        .sort("avail_date")
    )


def prepare_macro_tables(
    fx: pl.DataFrame,
    etf_flows: pl.DataFrame,
    pihps: pl.DataFrame,
    cutoff_dt: dt.date,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Prepare deduplicated, avail_date-sorted macro tables for backward join_asof."""
    fx_clean = (
        fx.filter((pl.col("date") <= cutoff_dt) & (pl.col("avail_date") <= cutoff_dt))
        .sort("date")
        .with_columns(
            [
                (
                    pl.col("usdidr_mid").cast(pl.Float64)
                    / pl.col("usdidr_mid").cast(pl.Float64).shift(20)
                    - 1.0
                ).alias("usdidr_ret_20d"),
                pl.col("log_ret_1d")
                .cast(pl.Float64)
                .rolling_std(window_size=20, min_samples=20, ddof=1)
                .alias("usdidr_vol_20d"),
            ]
        )
        .select(["date", "avail_date", "usdidr_ret_20d", "usdidr_vol_20d"])
        .sort(["avail_date", "date"])
        .unique(subset=["avail_date"], keep="last", maintain_order=True)
        .drop("date")
        .sort("avail_date")
    )

    flows_filt = etf_flows.filter(
        (pl.col("date") <= cutoff_dt) & (pl.col("idx_avail_date") <= cutoff_dt)
    )
    eido_clean = (
        flows_filt.filter(pl.col("symbol") == "EIDO")
        .select(
            [
                "date",
                pl.col("idx_avail_date").alias("eido_avail_date"),
                pl.col("flow_pct_20d_sum").cast(pl.Float64).alias("eido_flow_pct_20d"),
            ]
        )
        .sort(["eido_avail_date", "date"])
        .unique(subset=["eido_avail_date"], keep="last", maintain_order=True)
        .drop("date")
        .sort("eido_avail_date")
    )
    idx_etf_clean = (
        flows_filt.filter(pl.col("symbol") == "IDX")
        .select(
            [
                "date",
                pl.col("idx_avail_date").alias("idx_etf_avail_date"),
                pl.col("flow_pct_20d_sum").cast(pl.Float64).alias("idx_etf_flow_pct_20d"),
            ]
        )
        .sort(["idx_etf_avail_date", "date"])
        .unique(subset=["idx_etf_avail_date"], keep="last", maintain_order=True)
        .drop("date")
        .sort("idx_etf_avail_date")
    )

    pihps_clean = (
        pihps.filter(
            (pl.col("price_type") == "traditional market")
            & (pl.col("date") <= cutoff_dt)
            & (pl.col("avail_date") <= cutoff_dt)
        )
        .select(
            [
                "date",
                pl.col("avail_date").alias("pihps_avail_date"),
                pl.col("food_mom_21d").cast(pl.Float64).alias("pihps_trad_mom_21d"),
            ]
        )
        .sort(["pihps_avail_date", "date"])
        .unique(subset=["pihps_avail_date"], keep="last", maintain_order=True)
        .drop("date")
        .sort("pihps_avail_date")
    )
    return fx_clean, eido_clean, idx_etf_clean, pihps_clean


def build_multimodal_panel(
    candles: pl.DataFrame,
    ksei: pl.DataFrame,
    fund: pl.DataFrame,
    fx: pl.DataFrame,
    etf_flows: pl.DataFrame,
    pihps: pl.DataFrame,
    *,
    cutoff_date: str | dt.date = DEFAULT_CUTOFF_DATE,
    start_date: str | dt.date | None = "2018-01-01",
) -> pl.DataFrame:
    """Assemble strict PIT-joined multimodal panel sorted by ['symbol', 'date']."""
    cutoff_dt = _parse_cutoff(cutoff_date)
    start_dt = _parse_cutoff(start_date) if start_date is not None else None

    c_filt = candles.filter(
        (pl.col("in_idx500") == True)  # noqa: E712
        & (pl.col("date") <= cutoff_dt)
        & (pl.col("close_adj") > 0)
        & (pl.col("high_adj") > 0)
        & (pl.col("low_adj") > 0)
        & (pl.col("high_adj") >= pl.col("low_adj"))
    )
    base = compute_price_features(c_filt)
    if start_dt is not None:
        base = base.filter(pl.col("date") >= start_dt)

    ksei_clean = prepare_ksei_pit(ksei, cutoff_dt)
    fund_clean = prepare_fundamentals_pit(fund, cutoff_dt)
    fx_clean, eido_clean, idx_etf_clean, pihps_clean = prepare_macro_tables(
        fx, etf_flows, pihps, cutoff_dt
    )

    # Polars join_asof requires left sorted by left_on ("date")
    joined = (
        base.sort("date")
        .join_asof(
            ksei_clean,
            left_on="date",
            right_on="avail_date",
            by="symbol",
            strategy="backward",
            check_sortedness=False,
        )
        .drop("avail_date")
        .join_asof(
            fund_clean,
            left_on="date",
            right_on="avail_date",
            by="symbol",
            strategy="backward",
            check_sortedness=False,
        )
        .drop("avail_date")
        .join_asof(fx_clean, left_on="date", right_on="avail_date", strategy="backward")
        .drop("avail_date")
        .join_asof(eido_clean, left_on="date", right_on="eido_avail_date", strategy="backward")
        .drop("eido_avail_date")
        .join_asof(idx_etf_clean, left_on="date", right_on="idx_etf_avail_date", strategy="backward")
        .drop("idx_etf_avail_date")
        .join_asof(pihps_clean, left_on="date", right_on="pihps_avail_date", strategy="backward")
        .drop("pihps_avail_date")
        .with_columns(
            pl.when(
                pl.col("close").cast(pl.Float64).gt(0.0)
                & pl.col("diluted_eps_norm").is_not_null()
                & (
                    ((pl.col("diluted_eps_norm") * 4.0) / pl.col("close").cast(pl.Float64)).abs()
                    <= EY_QUARANTINE_ABS_LIMIT
                )
            )
            .then((pl.col("diluted_eps_norm") * 4.0) / pl.col("close").cast(pl.Float64))
            .otherwise(None)
            .alias("earnings_yield_pit")
        )
        .sort(["symbol", "date"])
    )
    return joined


def load_multimodal_panel_from_pack(
    pack_tables_dir: pathlib.Path,
    *,
    cutoff_date: str = DEFAULT_CUTOFF_DATE,
    start_date: str | None = "2018-01-01",
) -> pl.DataFrame:
    """Load audited parquet pack tables and build the strict PIT multimodal panel."""
    return build_multimodal_panel(
        candles=pl.read_parquet(pack_tables_dir / "idx_candles.parquet"),
        ksei=pl.read_parquet(pack_tables_dir / "idx_ksei_pit.parquet"),
        fund=pl.read_parquet(pack_tables_dir / "idx_fundamentals_pit.parquet"),
        fx=pl.read_parquet(pack_tables_dir / "macro_fx_usdidr.parquet"),
        etf_flows=pl.read_parquet(pack_tables_dir / "etf_flows_idx.parquet"),
        pihps=pl.read_parquet(pack_tables_dir / "pihps_food_index.parquet"),
        cutoff_date=cutoff_date,
        start_date=start_date,
    )


def build_supervised_arrays(
    panel: pl.DataFrame,
    feature_names: list[str] = MULTIMODAL_FEATURES,
    *,
    horizon: int = 5,
    barrier_pct: float = 0.03,
) -> dict[str, Any]:
    """Label panel with Triple Barrier (h=5, b=0.03) and extract clean feature arrays."""
    xs, ys, dates, end_dates, tickers, adv20s = [], [], [], [], [], []
    ordered = panel.sort(["symbol", "date"])

    for part in ordered.partition_by("symbol", maintain_order=True):
        if part.height <= horizon + MIN_WARMUP_BARS:
            continue
        hi = part["high_adj"].to_numpy().astype(np.float64)
        lo = part["low_adj"].to_numpy().astype(np.float64)
        cl = part["close_adj"].to_numpy().astype(np.float64)
        lbls, touch_idx = label_triple_barrier(
            hi, lo, cl, barrier_pct=barrier_pct, horizon=horizon, both_hit_label=0
        )

        feat_mat = part.select(feature_names).to_numpy().astype(np.float32)
        feat_mat = np.where(np.isfinite(feat_mat), feat_mat, np.nan)

        # Require finite price core (first 11 features) + valid TBL label
        price_ok = np.all(np.isfinite(feat_mat[:, :11]), axis=1)
        valid = (lbls >= 0) & price_ok
        idxs = np.flatnonzero(valid)
        if len(idxs) == 0:
            continue

        d = np.array([v.isoformat() if isinstance(v, dt.date) else str(v)[:10] for v in part["date"].to_list()])
        xs.append(feat_mat[idxs])
        ys.append(lbls[idxs].astype(np.int64))
        dates.append(d[idxs])
        end_dates.append(d[touch_idx[idxs]])
        tickers.append(np.full(len(idxs), str(part["symbol"][0]), dtype=object))
        adv_col = part["_adv20"].to_numpy().astype(np.float64) if "_adv20" in part.columns else np.zeros(part.height)
        adv20s.append(np.where(np.isfinite(adv_col[idxs]), adv_col[idxs], 0.0))

    if not xs:
        raise ValueError("No valid supervised rows produced from multimodal panel")

    return {
        "X": np.vstack(xs),
        "y": np.concatenate(ys),
        "entry_dates": np.concatenate(dates),
        "label_end_dates": np.concatenate(end_dates),
        "tickers": np.concatenate(tickers),
        "adv20": np.concatenate(adv20s),
        "feature_names": list(feature_names),
    }


def _align_multiclass_probs(classes: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Align model predict_proba columns to canonical [0:LOSS, 1:NEUTRAL, 2:PROFIT]."""
    out = np.zeros((probs.shape[0], 3), dtype=np.float64)
    for col_idx, cls in enumerate(classes):
        cls_int = int(cls)
        if 0 <= cls_int <= 2:
            out[:, cls_int] = probs[:, col_idx]
    row_sums = out.sum(axis=1, keepdims=True)
    safe_sums = np.where(row_sums > 0.0, row_sums, 1.0)
    out = out / safe_sums
    out = np.where(row_sums > 0.0, out, 1.0 / 3.0)
    return out


def format_top_drivers(
    contrib_row: np.ndarray,
    feature_names: list[str],
    top_k: int = 3,
) -> str:
    """Format top-k signed feature contributions as compact JSON array string."""
    order = np.argsort(-np.abs(contrib_row), kind="mergesort")[:top_k]
    items: list[str] = []
    for idx in order:
        val = float(contrib_row[idx])
        if not math.isfinite(val):
            val = 0.0
        items.append(f"{feature_names[idx]}:{val:+.2f}")
    return json.dumps(items, separators=(",", ":"))


def extract_top_drivers_batch(
    model: lgb.LGBMClassifier,
    X_batch: np.ndarray,
    feature_names: list[str],
    top_k: int = 3,
) -> list[str]:
    """Compute directional (PROFIT - LOSS) TreeSHAP top-k driver strings via pred_contrib=True."""
    n_rows, n_feats = X_batch.shape
    raw_contrib = np.asarray(model.predict(X_batch, pred_contrib=True), dtype=np.float64)
    classes = np.asarray(model.classes_, dtype=np.int64)
    n_classes = len(classes)
    contrib = raw_contrib.reshape(n_rows, n_classes, n_feats + 1)

    profit_pos = np.flatnonzero(classes == 2)
    loss_pos = np.flatnonzero(classes == 0)
    if len(profit_pos) > 0 and len(loss_pos) > 0:
        net = contrib[:, int(profit_pos[0]), :n_feats] - contrib[:, int(loss_pos[0]), :n_feats]
    elif len(profit_pos) > 0:
        net = contrib[:, int(profit_pos[0]), :n_feats]
    else:
        net = contrib[:, -1, :n_feats]

    return [format_top_drivers(net[i], feature_names, top_k=top_k) for i in range(n_rows)]


def _average_ranks_0_based(values: np.ndarray) -> np.ndarray:
    """Compute 0-based average ranks without external dependencies."""
    n = len(values)
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def compute_cross_sectional_scores(df: pl.DataFrame) -> pl.DataFrame:
    """Compute per-date cross-sectional alpha_z and quintile confidence_1_5 (1..5)."""
    if df.height == 0:
        return df.with_columns(
            [
                pl.lit(None, dtype=pl.Float64).alias("alpha_z"),
                pl.lit(None, dtype=pl.Int64).alias("confidence_1_5"),
            ]
        )

    parts: list[pl.DataFrame] = []
    for part in df.partition_by("date", maintain_order=True):
        p_profit = part["p_profit"].to_numpy().astype(np.float64)
        p_loss = part["p_loss"].to_numpy().astype(np.float64)
        raw = p_profit - p_loss
        mean = float(np.mean(raw))
        std = float(np.std(raw, ddof=0))
        if not math.isfinite(std) or std <= 1e-12:
            alpha_z = np.zeros(len(raw), dtype=np.float64)
        else:
            alpha_z = (raw - mean) / std
            alpha_z = np.where(np.isfinite(alpha_z), alpha_z, 0.0)

        n = len(alpha_z)
        ranks = _average_ranks_0_based(np.abs(alpha_z))
        conf = np.clip(np.floor((ranks / max(n, 1)) * 5.0).astype(np.int64) + 1, 1, 5)
        parts.append(
            part.with_columns(
                [
                    pl.Series("alpha_z", alpha_z, dtype=pl.Float64),
                    pl.Series("confidence_1_5", conf, dtype=pl.Int64),
                ]
            )
        )
    return pl.concat(parts, how="vertical").sort(["date", "ticker"])


def cap_oos_predictions(
    oos_df: pl.DataFrame,
    latest_adv20: pl.DataFrame,
    *,
    max_tickers: int = MAX_REPLAY_TICKERS,
    max_dates: int = MAX_REPLAY_DATES,
) -> pl.DataFrame:
    """Cap OOS predictions to top liquid tickers (by latest ADV20) x latest OOS dates."""
    if oos_df.height == 0:
        return oos_df

    oos_tickers = oos_df.select("ticker").unique()
    top_tickers = (
        latest_adv20.join(oos_tickers, on="ticker", how="inner")
        .sort(["adv20", "ticker"], descending=[True, False])
        .head(max_tickers)
        .select("ticker")
    )
    filtered = oos_df.join(top_tickers, on="ticker", how="semi")
    top_dates = (
        filtered.select("date")
        .unique()
        .sort("date", descending=True)
        .head(max_dates)
    )
    return (
        filtered.join(top_dates, on="date", how="semi")
        .unique(subset=["date", "ticker"], keep="last", maintain_order=True)
        .sort(["date", "ticker"])
    )


def register_research_bundle(
    state_db: pathlib.Path,
    *,
    model_id: str,
    bundle_rel_dir: str,
    manifest_sha256: str,
    artifact_sha256: str,
    feature_schema_hash: str,
    metrics: dict[str, Any],
    config: dict[str, Any],
) -> None:
    """Idempotently register research-track model in folium_state.db (never promoted)."""
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    state_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(state_db), timeout=30.0, isolation_level=None)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=FULL;")
        conn.execute("PRAGMA busy_timeout=30000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.executescript(REGISTRY_DDL)
        conn.execute("BEGIN IMMEDIATE")

        existing = conn.execute(
            "SELECT version_num FROM model_versions WHERE version_id = ?",
            (model_id,),
        ).fetchone()
        if existing is not None:
            version_num = int(existing[0])
        else:
            row = conn.execute(
                "SELECT COALESCE(MAX(version_num), 1000) FROM model_versions WHERE model_type = 'lightgbm'"
            ).fetchone()
            version_num = max(1000, int(row[0])) + 1

        conn.execute(
            """
            INSERT INTO model_versions (
                version_id, model_type, version_num, track, stage, runtime_format,
                opset_version, bundle_dir, manifest_sha256, artifact_sha256,
                feature_schema_hash, created_at, promoted_at, oos_f1_macro,
                oos_auc_ovr, oos_log_loss, description, metrics_json, config_json, tags_json
            ) VALUES (?, 'lightgbm', ?, 'research', 'staging', 'pkl_legacy', 0, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(version_id) DO UPDATE SET
                track = 'research',
                stage = 'staging',
                bundle_dir = excluded.bundle_dir,
                manifest_sha256 = excluded.manifest_sha256,
                artifact_sha256 = excluded.artifact_sha256,
                feature_schema_hash = excluded.feature_schema_hash,
                created_at = excluded.created_at,
                promoted_at = NULL,
                oos_f1_macro = excluded.oos_f1_macro,
                oos_auc_ovr = excluded.oos_auc_ovr,
                oos_log_loss = excluded.oos_log_loss,
                description = excluded.description,
                metrics_json = excluded.metrics_json,
                config_json = excluded.config_json,
                tags_json = excluded.tags_json
            """,
            (
                model_id,
                version_num,
                bundle_rel_dir,
                manifest_sha256,
                artifact_sha256,
                feature_schema_hash,
                now,
                metrics.get("oos_f1_macro"),
                metrics.get("oos_auc_ovr"),
                metrics.get("oos_log_loss"),
                "IDX multimodal LightGBM research model (OHLCV + KSEI + PIT fundamentals + macro)",
                json.dumps(metrics),
                json.dumps(config),
                json.dumps(["research", "multimodal", "ksei", "idx500"]),
            ),
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def _make_lgbm_classifier(seed: int = 42) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=120,
        max_depth=4,
        num_leaves=15,
        learning_rate=0.05,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        min_child_samples=50,
        objective="multiclass",
        num_class=3,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )


def train_multimodal_research_bundle(
    *,
    pack_tables_dir: pathlib.Path,
    artifacts_dir: pathlib.Path,
    state_db: pathlib.Path,
    model_id: str = DEFAULT_MODEL_ID,
    cutoff_date: str = DEFAULT_CUTOFF_DATE,
    start_date: str | None = "2018-01-01",
    n_splits: int = 4,
    horizon: int = 5,
    barrier_pct: float = 0.03,
    max_tickers: int = MAX_REPLAY_TICKERS,
    max_dates: int = MAX_REPLAY_DATES,
) -> dict[str, Any]:
    """Train, evaluate with PurgedWalkForwardCV, export, and register multimodal research bundle."""
    panel = load_multimodal_panel_from_pack(
        pack_tables_dir, cutoff_date=cutoff_date, start_date=start_date
    )
    latest_adv20 = (
        panel.sort(["symbol", "date"])
        .group_by("symbol", maintain_order=True)
        .last()
        .select(
            [
                pl.col("symbol").alias("ticker"),
                pl.col("_adv20").fill_null(0.0).cast(pl.Float64).alias("adv20"),
            ]
        )
    )

    sup = build_supervised_arrays(panel, horizon=horizon, barrier_pct=barrier_pct)
    X: np.ndarray = sup["X"]
    y: np.ndarray = sup["y"]
    entry_dates: np.ndarray = sup["entry_dates"]
    end_dates: np.ndarray = sup["label_end_dates"]
    tickers: np.ndarray = sup["tickers"]
    feature_names: list[str] = sup["feature_names"]

    cv = PurgedWalkForwardCV(n_splits=n_splits, horizon_bars=horizon)
    fold_metrics: list[dict[str, Any]] = []
    all_y_true: list[np.ndarray] = []
    all_y_prob: list[np.ndarray] = []
    oos_chunks: list[pl.DataFrame] = []
    fold_models: dict[int, lgb.LGBMClassifier] = {}

    for fold_id, tr_idx, te_idx in cv.split(entry_dates, end_dates):
        clf = _make_lgbm_classifier(seed=42 + fold_id)
        clf.fit(X[tr_idx], y[tr_idx])
        fold_models[int(fold_id)] = clf
        raw_probs = np.asarray(clf.predict_proba(X[te_idx]), dtype=np.float64)
        probs = _align_multiclass_probs(np.asarray(clf.classes_), raw_probs)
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
                "fold_id": int(fold_id),
                "train_rows": int(len(tr_idx)),
                "test_rows": int(len(te_idx)),
                "f1_macro": round(f1, 6),
                "log_loss": round(ll, 6),
                "auc_ovr": None if math.isnan(auc) else round(auc, 6),
            }
        )
        all_y_true.append(yt)
        all_y_prob.append(probs)

        oos_chunks.append(
            pl.DataFrame(
                {
                    "date": [str(entry_dates[i]) for i in te_idx],
                    "ticker": [str(tickers[i]) for i in te_idx],
                    "fold_id": [int(fold_id)] * len(te_idx),
                    "_row_idx": [int(i) for i in te_idx],
                    "p_loss": probs[:, 0],
                    "p_neutral": probs[:, 1],
                    "p_profit": probs[:, 2],
                }
            ).with_columns(pl.col("date").str.to_date("%Y-%m-%d"))
        )

    if not oos_chunks:
        raise ValueError("PurgedWalkForwardCV produced zero OOS folds")

    y_true_cat = np.concatenate(all_y_true)
    y_prob_cat = np.vstack(all_y_prob)
    y_pred_cat = np.argmax(y_prob_cat, axis=1)
    oos_f1 = float(f1_score(y_true_cat, y_pred_cat, average="macro", zero_division=0))
    oos_ll = float(log_loss(y_true_cat, y_prob_cat, labels=[0, 1, 2]))
    try:
        oos_auc: float | None = float(
            roc_auc_score(y_true_cat, y_prob_cat, multi_class="ovr", labels=[0, 1, 2])
        )
    except ValueError:
        oos_auc = None

    oos_all = pl.concat(oos_chunks, how="vertical")
    oos_capped = cap_oos_predictions(
        oos_all, latest_adv20, max_tickers=max_tickers, max_dates=max_dates
    )

    # Compute TreeSHAP top_drivers only on the capped replay rows
    driver_parts: list[pl.DataFrame] = []
    for part in oos_capped.partition_by("fold_id", maintain_order=True):
        fid = int(part["fold_id"][0])
        row_idxs = part["_row_idx"].to_numpy()
        drivers = extract_top_drivers_batch(
            fold_models[fid], X[row_idxs], feature_names, top_k=3
        )
        driver_parts.append(part.with_columns(pl.Series("top_drivers", drivers)))
    oos_with_drivers = pl.concat(driver_parts, how="vertical").drop("_row_idx")

    oos_final = compute_cross_sectional_scores(oos_with_drivers).select(
        [
            "date",
            "ticker",
            "fold_id",
            "p_loss",
            "p_neutral",
            "p_profit",
            "alpha_z",
            "confidence_1_5",
            "top_drivers",
        ]
    )

    bundle_dir = artifacts_dir / "research" / model_id
    bundle_dir.mkdir(parents=True, exist_ok=True)
    oos_path = bundle_dir / "oos_predictions.parquet"
    oos_final.write_parquet(oos_path, compression="zstd", compression_level=6)

    unique_dates = np.unique(entry_dates)
    data_end_date = str(unique_dates[-1])
    data_start_date = str(unique_dates[0])
    n_tickers = int(len(np.unique(tickers)))
    n_replay_tickers = int(oos_final["ticker"].n_unique())
    n_replay_dates = int(oos_final["date"].n_unique())

    metrics = {
        "model_id": model_id,
        "oos_auc_ovr": None if oos_auc is None else round(oos_auc, 6),
        "oos_f1_macro": round(oos_f1, 6),
        "oos_log_loss": round(oos_ll, 6),
        "n_rows": int(len(X)),
        "n_oos_rows": int(len(y_true_cat)),
        "n_replay_rows": int(oos_final.height),
        "n_tickers": n_tickers,
        "n_replay_tickers": n_replay_tickers,
        "n_replay_dates": n_replay_dates,
        "folds": fold_metrics,
    }
    metrics_path = bundle_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    oos_sha = _sha256_file(oos_path)
    metrics_sha = _sha256_file(metrics_path)
    feature_schema_hash = hashlib.sha256(
        json.dumps(feature_names, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    trained_at = dt.datetime.now(dt.timezone.utc).isoformat()

    manifest = {
        "schema_version": "1.0.0",
        "track": "research",
        "model_id": model_id,
        "model_type": "lightgbm",
        "data_start_date": data_start_date,
        "data_end_date": data_end_date,
        "trained_at": trained_at,
        "features": feature_names,
        "n_features": len(feature_names),
        "feature_schema_hash": feature_schema_hash,
        "horizon_bars": horizon,
        "barrier_pct": barrier_pct,
        "label_contract": {"0": "LOSS", "1": "NEUTRAL", "2": "PROFIT"},
        "cv": {
            "method": "PurgedWalkForwardCV",
            "n_splits": n_splits,
            "purge_bars": horizon,
            "embargo_bars": max(horizon, math.ceil(0.01 * len(np.unique(entry_dates)))),
        },
        "replay_caps": {
            "max_tickers": max_tickers,
            "max_dates": max_dates,
            "actual_rows": int(oos_final.height),
            "actual_tickers": n_replay_tickers,
            "actual_dates": n_replay_dates,
        },
        "survivorship_pit_note": SURVIVORSHIP_PIT_NOTE,
        "artifacts": {
            "oos_predictions": {"path": "oos_predictions.parquet", "sha256": oos_sha},
            "metrics": {"path": "metrics.json", "sha256": metrics_sha},
        },
        "metrics_summary": {
            "oos_auc_ovr": metrics["oos_auc_ovr"],
            "oos_f1_macro": metrics["oos_f1_macro"],
            "oos_log_loss": metrics["oos_log_loss"],
        },
    }
    manifest_path = bundle_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest_sha = _sha256_file(manifest_path)

    register_research_bundle(
        state_db,
        model_id=model_id,
        bundle_rel_dir=f"research/{model_id}",
        manifest_sha256=manifest_sha,
        artifact_sha256=oos_sha,
        feature_schema_hash=feature_schema_hash,
        metrics=metrics,
        config={
            "horizon": horizon,
            "barrier_pct": barrier_pct,
            "n_splits": n_splits,
            "cutoff_date": cutoff_date,
            "start_date": start_date,
            "max_tickers": max_tickers,
            "max_dates": max_dates,
        },
    )

    return {
        "model_id": model_id,
        "bundle_dir": str(bundle_dir),
        "metrics": metrics,
        "manifest_sha256": manifest_sha,
        "oos_sha256": oos_sha,
    }
