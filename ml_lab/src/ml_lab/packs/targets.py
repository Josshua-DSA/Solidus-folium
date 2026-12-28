"""Canonical zero-leakage target builders and purged embargo helper for Folium ML packs."""

from __future__ import annotations

import math
from bisect import bisect_right
from typing import Any, Sequence

import polars as pl


def _build_bench_index(benchmark_df: pl.DataFrame) -> tuple[list[Any], list[float]]:
    if benchmark_df.is_empty():
        return [], []
    sorted_bench = (
        benchmark_df.select("date", pl.col("bench_ret").cast(pl.Float64).fill_null(0.0))
        .sort("date")
        .unique(subset=["date"], keep="last")
        .sort("date")
        .with_columns((1.0 + pl.col("bench_ret")).cum_prod().alias("cum_idx"))
    )
    return sorted_bench["date"].to_list(), sorted_bench["cum_idx"].to_list()


def _lookup_bench_cum(dates: list[Any], cum_idx: list[float], target_date: Any) -> float:
    if not dates:
        return 1.0
    pos = bisect_right(dates, target_date) - 1
    return cum_idx[pos] if pos >= 0 else 1.0


def make_tbl_targets(
    candles_df: pl.DataFrame,
    horizon: int = 21,
    pt_mult: float = 1.5,
    sl_mult: float = 1.5,
    atr_window: int = 20,
    benchmark_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Build volatility-scaled Triple Barrier targets without look-ahead leakage.

    Labels: ``0 = LOSS`` (SL hit or conservative same-bar TP+SL both-hit),
    ``1 = NEUTRAL`` (vertical horizon reached), ``2 = PROFIT`` (TP hit first).
    Rows lacking full ``atr_window`` warmup or full ``horizon`` forward bars are dropped.
    """
    if horizon < 1 or atr_window < 1:
        raise ValueError("horizon and atr_window must be >= 1")
    if pt_mult <= 0 or sl_mult <= 0:
        raise ValueError("pt_mult and sl_mult must be > 0")

    date_dtype = candles_df.schema["date"]
    empty_schema: dict[str, pl.DataType | type[pl.DataType]] = {
        "entry_date": date_dtype,
        "symbol": pl.String,
        "label": pl.Int8,
        "ret_at_touch": pl.Float32,
        "label_end_date": date_dtype,
    }
    if candles_df.is_empty():
        return pl.DataFrame(schema=empty_schema)

    prev_close = pl.col("close_adj").shift(1).over("symbol")
    tr_expr = (
        pl.when(prev_close.is_not_null())
        .then(
            pl.max_horizontal(
                pl.col("high_adj") - pl.col("low_adj"),
                (pl.col("high_adj") - prev_close).abs(),
                (pl.col("low_adj") - prev_close).abs(),
            )
        )
        .otherwise(None)
    )
    prepared = (
        candles_df.select(
            pl.col("symbol").cast(pl.String),
            pl.col("date"),
            pl.col("high_adj").cast(pl.Float64),
            pl.col("low_adj").cast(pl.Float64),
            pl.col("close_adj").cast(pl.Float64),
        )
        .sort(["symbol", "date"])
        .with_columns(tr_expr.rolling_mean(window_size=atr_window).over("symbol").alias("_atr"))
    )

    bench_dates, bench_cum_idx = _build_bench_index(benchmark_df) if benchmark_df is not None else ([], [])
    has_bench = benchmark_df is not None

    rows: list[tuple[Any, str, int, float, Any]] = []
    for sym_df in prepared.partition_by("symbol", maintain_order=True):
        n = sym_df.height
        if n <= atr_window + horizon:
            continue
        sym = str(sym_df["symbol"][0])
        dates = sym_df["date"].to_list()
        highs = sym_df["high_adj"].to_list()
        lows = sym_df["low_adj"].to_list()
        closes = sym_df["close_adj"].to_list()
        atrs = sym_df["_atr"].to_list()
        bench_vals = [_lookup_bench_cum(bench_dates, bench_cum_idx, d) for d in dates] if has_bench else None

        for t in range(atr_window, n - horizon):
            entry_close = closes[t]
            atr_t = atrs[t]
            if (
                entry_close is None
                or atr_t is None
                or not (math.isfinite(entry_close) and math.isfinite(atr_t))
                or entry_close <= 0.0
                or atr_t <= 0.0
            ):
                continue

            vol_t = atr_t / entry_close
            tp_barrier = pt_mult * vol_t
            sl_barrier = -sl_mult * vol_t
            entry_bench = bench_vals[t] if bench_vals is not None else 1.0

            hit_label = 1
            hit_ret: float | None = None
            hit_date = dates[t + horizon]

            for k in range(t + 1, t + horizon + 1):
                hk, lk = highs[k], lows[k]
                if hk is None or lk is None or not (math.isfinite(hk) and math.isfinite(lk)):
                    continue
                bench_cum_ret = (bench_vals[k] / entry_bench - 1.0) if bench_vals is not None else 0.0
                high_ret = (hk / entry_close - 1.0) - bench_cum_ret
                low_ret = (lk / entry_close - 1.0) - bench_cum_ret
                tp_hit = high_ret >= tp_barrier
                sl_hit = low_ret <= sl_barrier
                if tp_hit and sl_hit:
                    hit_label, hit_ret, hit_date = 0, sl_barrier, dates[k]
                    break
                if tp_hit:
                    hit_label, hit_ret, hit_date = 2, tp_barrier, dates[k]
                    break
                if sl_hit:
                    hit_label, hit_ret, hit_date = 0, sl_barrier, dates[k]
                    break

            if hit_ret is None:
                end_close = closes[t + horizon]
                if end_close is None or not math.isfinite(end_close):
                    continue
                bench_cum_ret = (bench_vals[t + horizon] / entry_bench - 1.0) if bench_vals is not None else 0.0
                hit_ret = (end_close / entry_close - 1.0) - bench_cum_ret

            rows.append((dates[t], sym, hit_label, hit_ret, hit_date))

    if not rows:
        return pl.DataFrame(schema=empty_schema)

    return pl.DataFrame(rows, schema=empty_schema, orient="row")


def make_excess_rank_targets(
    candles_df: pl.DataFrame,
    benchmark_df: pl.DataFrame,
    horizon: int = 21,
    n_quantiles: int = 5,
) -> pl.DataFrame:
    """Build cross-sectional forward excess-return ranks and 0-indexed quantiles (``0..n_quantiles-1``)."""
    if horizon < 1 or n_quantiles < 1:
        raise ValueError("horizon and n_quantiles must be >= 1")

    date_dtype = candles_df.schema["date"]
    empty_schema: dict[str, pl.DataType | type[pl.DataType]] = {
        "entry_date": date_dtype,
        "symbol": pl.String,
        "excess_ret": pl.Float32,
        "rank_pct": pl.Float32,
        "quantile": pl.Int32,
        "label_end_date": date_dtype,
    }
    if candles_df.is_empty():
        return pl.DataFrame(schema=empty_schema)

    base = (
        candles_df.select(
            pl.col("symbol").cast(pl.String),
            pl.col("date").alias("entry_date"),
            pl.col("close_adj").cast(pl.Float64),
        )
        .sort(["symbol", "entry_date"])
        .with_columns(
            pl.col("close_adj").shift(-horizon).over("symbol").alias("_fwd_close"),
            pl.col("entry_date").shift(-horizon).over("symbol").alias("label_end_date"),
        )
        .filter(
            pl.col("label_end_date").is_not_null()
            & pl.col("_fwd_close").is_not_null()
            & (pl.col("close_adj") > 0.0)
        )
    )
    if base.is_empty():
        return pl.DataFrame(schema=empty_schema)

    if benchmark_df.is_empty():
        with_bench = base.with_columns(pl.lit(1.0).alias("_entry_bench"), pl.lit(1.0).alias("_end_bench"))
    else:
        bench_idx = (
            benchmark_df.select(
                pl.col("date").cast(date_dtype).alias("_bdate"),
                pl.col("bench_ret").cast(pl.Float64).fill_null(0.0),
            )
            .sort("_bdate")
            .unique(subset=["_bdate"], keep="last")
            .sort("_bdate")
            .with_columns((1.0 + pl.col("bench_ret")).cum_prod().alias("_cum_idx"))
            .select("_bdate", "_cum_idx")
        )
        with_bench = (
            base.sort("entry_date")
            .join_asof(
                bench_idx.rename({"_cum_idx": "_entry_bench"}),
                left_on="entry_date",
                right_on="_bdate",
                strategy="backward",
            )
            .drop("_bdate")
            .sort("label_end_date")
            .join_asof(
                bench_idx.rename({"_cum_idx": "_end_bench"}),
                left_on="label_end_date",
                right_on="_bdate",
                strategy="backward",
            )
            .drop("_bdate")
            .with_columns(
                pl.col("_entry_bench").fill_null(1.0),
                pl.col("_end_bench").fill_null(1.0),
            )
        )

    cnt = pl.len().over("entry_date")
    rnk = pl.col("excess_ret").rank(method="average").over("entry_date")
    return (
        with_bench.with_columns(
            ((pl.col("_fwd_close") / pl.col("close_adj") - 1.0) - (pl.col("_end_bench") / pl.col("_entry_bench") - 1.0))
            .cast(pl.Float32)
            .alias("excess_ret")
        )
        .filter(pl.col("excess_ret").is_finite())
        .with_columns(
            pl.when(cnt > 1).then((rnk - 1.0) / (cnt - 1.0)).otherwise(0.5).cast(pl.Float32).alias("rank_pct")
        )
        .with_columns(
            (pl.col("rank_pct") * float(n_quantiles)).floor().clip(0, n_quantiles - 1).cast(pl.Int32).alias("quantile")
        )
        .select("entry_date", "symbol", "excess_ret", "rank_pct", "quantile", "label_end_date")
        .sort(["entry_date", "symbol"])
    )


def purge_train_mask(
    entry_dates: Sequence[Any],
    label_end_dates: Sequence[Any],
    test_start_date: Any,
    test_end_date: Any,
    embargo_steps: int = 21,
    unique_index: Sequence[Any] | None = None,
) -> list[bool]:
    """Return boolean mask keeping only non-overlapping pre-test or post-embargo training rows."""
    entries = list(entry_dates)
    ends = list(label_end_dates)
    if len(entries) != len(ends):
        raise ValueError("entry_dates and label_end_dates must have the same length")
    if embargo_steps < 0:
        raise ValueError("embargo_steps must be >= 0")
    if not entries:
        return []

    sorted_index = sorted(set(unique_index)) if unique_index is not None else sorted(set(entries) | set(ends))
    test_end_pos = bisect_right(sorted_index, test_end_date)

    if embargo_steps == 0:
        has_post_cutoff = True
        embargo_cutoff = test_end_date
    else:
        cutoff_pos = test_end_pos + embargo_steps - 1
        has_post_cutoff = cutoff_pos < len(sorted_index)
        embargo_cutoff = sorted_index[cutoff_pos] if has_post_cutoff else None

    return [
        (end_dt < test_start_date) or (has_post_cutoff and entry_dt > embargo_cutoff)
        for entry_dt, end_dt in zip(entries, ends)
    ]
