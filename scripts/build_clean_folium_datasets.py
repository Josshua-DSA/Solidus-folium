#!/usr/bin/env python3
"""
Point-in-Time (PIT), currency-normalized, zero-lookahead ML dataset builder for Folium Terminal.

Reads raw Eulerpool dumps from ``data/eulerpool/raw/`` (0 API credits consumed) and emits
clean ZSTD Parquet tables + ``audit_report.json`` into ``data/eulerpool/clean_parquet/``.
"""
from __future__ import annotations

import gc
import gzip
import json
import math
import pathlib
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterable, Optional

import polars as pl

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "data" / "eulerpool"
RAW_ROOT = DATA_ROOT / "raw"
UNIVERSE_ROOT = DATA_ROOT / "universes"
CLEAN_ROOT = DATA_ROOT / "clean_parquet"
AUDIT_CUTOFF_STR = "2026-12-28"
AUDIT_CUTOFF_DATE = date(2026, 12, 28)

NUMERIC_STR_CAST = pl.Float64


def _load_gz_json(path: pathlib.Path) -> Any:
    with gzip.open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, str):
        s = val.strip().replace(",", "")
        if not s:
            return None
        try:
            f = float(s)
            return f if math.isfinite(f) else None
        except ValueError:
            return None
    return None


def _parse_iso_date(val: Any) -> Optional[date]:
    if not isinstance(val, str):
        return None
    s = val.strip()
    if len(s) < 10 or s.endswith(("e", "E")):
        return None
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def _write_parquet(df: pl.DataFrame, path: pathlib.Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path, compression="zstd", compression_level=6)
    return df.height


def _iter_chunks(items: list[pathlib.Path], chunk_size: int) -> Iterable[list[pathlib.Path]]:
    for i in range(0, len(items), chunk_size):
        yield items[i : i + chunk_size]


def _clean_candles_df(
    df: pl.DataFrame,
    *,
    dedupe_keys: list[str] | None = None,
) -> pl.DataFrame:
    """
    Standardize OHLCV candles without leading/mid adjusted_close cliff artifacts.

    Leading/interior null adjusted_close ratios are back-propagated using ``backward_fill``
    first and ``forward_fill`` second per symbol, falling back to 1.0 only if every row
    for a symbol lacks adjusted_close.
    """
    if df.is_empty():
        return df

    keys = dedupe_keys or ["symbol", "date"]
    cleaned = (
        df.filter(
            (pl.col("final").fill_null(True) == True)  # noqa: E712
            & pl.col("date").is_not_null()
            & (pl.col("date") <= AUDIT_CUTOFF_DATE)
            & pl.col("close").is_not_null()
            & (pl.col("close") > 0.0)
        )
        .sort(keys)
        .unique(subset=keys, keep="first")
        .sort(keys)
        .with_columns(
            pl.when(
                pl.col("adjusted_close").is_not_null()
                & (pl.col("adjusted_close") > 0.0)
            )
            .then(pl.col("adjusted_close") / pl.col("close"))
            .otherwise(None)
            .alias("_raw_ratio")
        )
        .with_columns(
            pl.col("_raw_ratio")
            .backward_fill()
            .forward_fill()
            .fill_null(1.0)
            .over("symbol")
            .alias("adj_factor")
        )
        .with_columns(
            pl.when(
                pl.col("adjusted_close").is_not_null()
                & (pl.col("adjusted_close") > 0.0)
            )
            .then(pl.col("adjusted_close"))
            .otherwise(pl.col("close") * pl.col("adj_factor"))
            .alias("adjusted_close")
        )
        .with_columns([
            (pl.col("open") * pl.col("adj_factor")).alias("open_adj"),
            (pl.col("high") * pl.col("adj_factor")).alias("high_adj"),
            (pl.col("low") * pl.col("adj_factor")).alias("low_adj"),
            pl.col("adjusted_close").alias("close_adj"),
            (pl.col("close") * pl.col("volume").cast(pl.Float64).fill_null(0.0)).alias("dollar_volume"),
            (pl.col("volume").is_null() | (pl.col("volume") <= 0.0)).alias("is_zero_volume"),
        ])
        .with_columns(
            (pl.col("close_adj") / pl.col("close_adj").shift(1).over("symbol"))
            .log()
            .alias("log_return")
        )
        .drop(["_raw_ratio", "final"])
    )
    return cleaned


def _read_candle_tier(
    candle_dir: pathlib.Path,
    *,
    tag_map: dict[str, dict[str, Any]] | None = None,
    skip_symbols: set[str] | None = None,
    extra_static: dict[str, Any] | None = None,
    chunk_size: int = 120,
) -> list[pl.DataFrame]:
    if not candle_dir.exists():
        return []
    files = sorted(candle_dir.glob("*.json.gz"))
    frames: list[pl.DataFrame] = []
    schema = {
        "symbol": pl.String,
        "date": pl.Date,
        "open": pl.Float64,
        "high": pl.Float64,
        "low": pl.Float64,
        "close": pl.Float64,
        "adjusted_close": pl.Float64,
        "volume": pl.Float64,
        "currency": pl.String,
        "final": pl.Boolean,
    }

    for chunk in _iter_chunks(files, chunk_size):
        rows: list[dict[str, Any]] = []
        for fp in chunk:
            sym = fp.name[:-8]
            if skip_symbols and sym in skip_symbols:
                continue
            try:
                raw = _load_gz_json(fp)
            except Exception:
                continue
            if not isinstance(raw, list) or not raw:
                continue
            for r in raw:
                if not isinstance(r, dict):
                    continue
                dt = _parse_iso_date(r.get("date"))
                c = _safe_float(r.get("close"))
                if dt is None or c is None or c <= 0.0:
                    continue
                o = _safe_float(r.get("open"))
                h = _safe_float(r.get("high"))
                l_ = _safe_float(r.get("low"))
                ac = _safe_float(r.get("adjusted_close"))
                vol = _safe_float(r.get("volume"))
                fin = r.get("final")
                rows.append({
                    "symbol": sym,
                    "date": dt,
                    "open": o if o is not None and o > 0 else c,
                    "high": h if h is not None and h > 0 else c,
                    "low": l_ if l_ is not None and l_ > 0 else c,
                    "close": c,
                    "adjusted_close": ac,
                    "volume": vol if vol is not None and vol >= 0 else 0.0,
                    "currency": str(r.get("currency") or "").strip() or None,
                    "final": True if fin is None else bool(fin),
                })
        if not rows:
            continue
        df = pl.DataFrame(rows, schema=schema)
        if tag_map is not None:
            for col_name, dtype in (
                ("in_idx500", pl.Boolean),
                ("is_sp500_active", pl.Boolean),
                ("is_us_top_ipo", pl.Boolean),
                ("is_sp500_exited", pl.Boolean),
            ):
                if any(col_name in v for v in tag_map.values()):
                    vals = [bool(tag_map.get(s, {}).get(col_name, False)) for s in df["symbol"].to_list()]
                    df = df.with_columns(pl.Series(name=col_name, values=vals, dtype=dtype))
        if extra_static:
            df = df.with_columns([pl.lit(v).alias(k) for k, v in extra_static.items()])
        frames.append(df)
        del rows
        gc.collect()
    return frames


def build_fx_usdidr() -> tuple[pl.DataFrame, dict[str, Any]]:
    """Build canonical daily USD/IDR from Bank Indonesia, ECB EUR cross, and fx_daily."""
    rows_by_priority: dict[date, tuple[int, float, str]] = {}

    def _put(dt: Optional[date], val: Optional[float], prio: int, src: str) -> None:
        if dt is None or val is None or val <= 100.0 or val > 50000.0 or dt > AUDIT_CUTOFF_DATE:
            return
        cur = rows_by_priority.get(dt)
        if cur is None or prio < cur[0]:
            rows_by_priority[dt] = (prio, float(val), src)

    # Priority 1: Official Bank Indonesia daily buying/selling midpoint (2001+)
    bi_p = RAW_ROOT / "shard_news_msci_energy" / "macro_cb_fx_id" / "USD.json.gz"
    if bi_p.exists():
        raw = _load_gz_json(bi_p)
        by_dt: dict[date, dict[str, float]] = {}
        if isinstance(raw, list):
            for r in raw:
                if not isinstance(r, dict):
                    continue
                dt = _parse_iso_date(r.get("date"))
                rate = _safe_float(r.get("rate"))
                kind = str(r.get("kind") or "mid").lower()
                if dt is not None and rate is not None and rate > 100.0:
                    by_dt.setdefault(dt, {})[kind] = rate
        for dt, kv in by_dt.items():
            if "mid" in kv:
                _put(dt, kv["mid"], 1, "bank_indonesia")
            elif "buying" in kv and "selling" in kv:
                _put(dt, 0.5 * (kv["buying"] + kv["selling"]), 1, "bank_indonesia")
            else:
                _put(dt, next(iter(kv.values())), 1, "bank_indonesia")

    # Priority 2: ECB 14:15 CET exact cross (EXR_D.IDR.EUR / EXR_D.USD.EUR)
    ecb_idr_p = RAW_ROOT / "shard_macro_etf_fx" / "ecb_obs" / "EXR_D.IDR.EUR.SP00.A.json.gz"
    ecb_usd_p = RAW_ROOT / "shard_macro_etf_fx" / "ecb_obs" / "EXR_D.USD.EUR.SP00.A.json.gz"
    if ecb_idr_p.exists() and ecb_usd_p.exists():
        idr_raw = _load_gz_json(ecb_idr_p)
        usd_raw = _load_gz_json(ecb_usd_p)
        idr_map = {
            _parse_iso_date(r.get("date")): _safe_float(r.get("value"))
            for r in (idr_raw.get("observations", []) if isinstance(idr_raw, dict) else [])
            if isinstance(r, dict)
        }
        usd_map = {
            _parse_iso_date(r.get("date")): _safe_float(r.get("value"))
            for r in (usd_raw.get("observations", []) if isinstance(usd_raw, dict) else [])
            if isinstance(r, dict)
        }
        for dt, eur_idr in idr_map.items():
            eur_usd = usd_map.get(dt)
            if dt is not None and eur_idr and eur_usd and eur_usd > 0:
                _put(dt, eur_idr / eur_usd, 2, "ecb_cross")

        # Extend ECB cross tail with FRED DEXUSEU if USD/EUR lags a few days
        dex_p = RAW_ROOT / "shard_macro_etf_fx" / "fred_obs" / "DEXUSEU.json.gz"
        if dex_p.exists():
            dex_raw = _load_gz_json(dex_p)
            dex_map = {
                _parse_iso_date(r.get("date")): _safe_float(r.get("value"))
                for r in (dex_raw.get("observations", []) if isinstance(dex_raw, dict) else [])
                if isinstance(r, dict)
            }
            for dt, eur_idr in idr_map.items():
                if dt is not None and dt not in rows_by_priority and eur_idr and dt in dex_map:
                    eur_usd = dex_map[dt]
                    if eur_usd and eur_usd > 0:
                        _put(dt, eur_idr / eur_usd, 3, "ecb_idr_fred_eurusd")

    # Priority 4: macro/fx_daily/USDIDR (filter weekend low-quote noise quotes >= 50)
    fxd_p = RAW_ROOT / "macro" / "fx_daily" / "USDIDR.json.gz"
    if fxd_p.exists():
        raw = _load_gz_json(fxd_p)
        if isinstance(raw, list):
            for r in raw:
                if not isinstance(r, dict):
                    continue
                if (r.get("quotes") or 0) < 50:
                    continue
                _put(_parse_iso_date(r.get("date")), _safe_float(r.get("close")), 4, "fx_daily")

    records = [
        {
            "date": dt,
            "usdidr_mid": val,
            "source": src,
            "avail_date": dt + timedelta(days=1),
        }
        for dt, (_, val, src) in sorted(rows_by_priority.items())
    ]
    df = (
        pl.DataFrame(
            records,
            schema={
                "date": pl.Date,
                "usdidr_mid": pl.Float64,
                "source": pl.String,
                "avail_date": pl.Date,
            },
        )
        .with_columns((pl.col("usdidr_mid") / pl.col("usdidr_mid").shift(1)).log().alias("log_ret_1d"))
        .filter(pl.col("avail_date") <= AUDIT_CUTOFF_DATE)
    )

    out_path = CLEAN_ROOT / "macro_fx_usdidr_clean.parquet"
    n = _write_parquet(df, out_path)
    return df, {
        "rows": n,
        "min_date": str(df["date"].min()) if n else None,
        "max_date": str(df["date"].max()) if n else None,
        "sources": df.group_by("source").len().to_dicts() if n else [],
    }


def build_idx_candles() -> tuple[pl.DataFrame, dict[str, Any]]:
    idx500_u = json.loads((UNIVERSE_ROOT / "indonesia_top500.json").read_text()) if (UNIVERSE_ROOT / "indonesia_top500.json").exists() else []
    idx500_syms = {str(r["ticker"]).strip() for r in idx500_u if r.get("ticker")}

    frames = _read_candle_tier(
        RAW_ROOT / "idx500" / "candles",
        extra_static={"in_idx500": True},
    ) + _read_candle_tier(
        RAW_ROOT / "idx_rest" / "candles",
        skip_symbols=idx500_syms,
        extra_static={"in_idx500": False},
    )
    raw_df = pl.concat(frames, how="vertical_relaxed") if frames else pl.DataFrame()
    clean_df = _clean_candles_df(raw_df)
    n = _write_parquet(clean_df, CLEAN_ROOT / "idx_candles_clean.parquet")
    return clean_df, {
        "rows": n,
        "symbols": clean_df["symbol"].n_unique() if n else 0,
        "idx500_symbols": clean_df.filter(pl.col("in_idx500"))["symbol"].n_unique() if n else 0,
        "min_date": str(clean_df["date"].min()) if n else None,
        "max_date": str(clean_df["date"].max()) if n else None,
        "null_adjusted_close": int(clean_df["adjusted_close"].null_count()) if n else 0,
    }


def build_us_candles() -> tuple[pl.DataFrame, dict[str, Any]]:
    us_u = json.loads((UNIVERSE_ROOT / "us_sp500_and_ipo.json").read_text()) if (UNIVERSE_ROOT / "us_sp500_and_ipo.json").exists() else []
    sp_ex = json.loads((UNIVERSE_ROOT / "sp500_historical_exited.json").read_text()) if (UNIVERSE_ROOT / "sp500_historical_exited.json").exists() else []

    exited_syms = {str(r.get("symbol") or "").strip() for r in sp_ex if r.get("symbol")}
    tag_map: dict[str, dict[str, Any]] = {}
    for r in us_u:
        t = str(r.get("ticker") or "").strip()
        if t:
            tag_map[t] = {
                "is_sp500_active": bool(r.get("is_sp500", False)),
                "is_us_top_ipo": bool(r.get("is_us_top_ipo", False)),
                "is_sp500_exited": t in exited_syms,
            }
    us_top_syms = set(tag_map.keys())
    for sym in exited_syms:
        if sym not in tag_map:
            tag_map[sym] = {
                "is_sp500_active": False,
                "is_us_top_ipo": False,
                "is_sp500_exited": True,
            }

    frames = _read_candle_tier(
        RAW_ROOT / "us_top" / "candles",
        tag_map=tag_map,
    ) + _read_candle_tier(
        RAW_ROOT / "sp500_exited" / "candles",
        tag_map=tag_map,
        skip_symbols=us_top_syms,
    )
    raw_df = pl.concat(frames, how="vertical_relaxed") if frames else pl.DataFrame()
    if not raw_df.is_empty():
        raw_df = raw_df.filter(pl.col("currency") == "USD")
    clean_df = _clean_candles_df(raw_df)
    if not clean_df.is_empty() and clean_df["currency"].null_count() != 0:
        raise ValueError("build_us_candles produced null currency rows after USD filter")
    n = _write_parquet(clean_df, CLEAN_ROOT / "us_sp500_candles_clean.parquet")
    return clean_df, {
        "rows": n,
        "symbols": clean_df["symbol"].n_unique() if n else 0,
        "sp500_active_symbols": clean_df.filter(pl.col("is_sp500_active"))["symbol"].n_unique() if n else 0,
        "us_top_ipo_symbols": clean_df.filter(pl.col("is_us_top_ipo"))["symbol"].n_unique() if n else 0,
        "sp500_exited_symbols": clean_df.filter(pl.col("is_sp500_exited"))["symbol"].n_unique() if n else 0,
        "min_date": str(clean_df["date"].min()) if n else None,
        "max_date": str(clean_df["date"].max()) if n else None,
        "null_adjusted_close": int(clean_df["adjusted_close"].null_count()) if n else 0,
    }


def build_idx_ksei_pit() -> dict[str, Any]:
    rows_inv: list[dict[str, Any]] = []
    seen_codes: set[str] = set()
    for tier, in_500 in (("idx500", True), ("idx_rest", False)):
        inv_dir = RAW_ROOT / tier / "ksei_investor_types"
        if not inv_dir.exists():
            continue
        sec_dir = RAW_ROOT / tier / "ksei_securities"
        for fp in sorted(inv_dir.glob("*.json.gz")):
            sym = fp.name[:-8]
            code = sym.split(".")[0]
            if code in seen_codes:
                continue
            try:
                inv_list = _load_gz_json(fp)
            except Exception:
                continue
            if not isinstance(inv_list, list) or not inv_list:
                continue
            seen_codes.add(code)

            sec_by_date: dict[date, dict[str, Any]] = {}
            sec_fp = sec_dir / fp.name
            if sec_fp.exists():
                try:
                    sec_list = _load_gz_json(sec_fp)
                    if isinstance(sec_list, list):
                        for s in sec_list:
                            if isinstance(s, dict):
                                sdt = _parse_iso_date(s.get("date"))
                                if sdt:
                                    sec_by_date[sdt] = s
                except Exception:
                    pass

            for r in inv_list:
                if not isinstance(r, dict):
                    continue
                dt = _parse_iso_date(r.get("date"))
                sec_cnt = _safe_float(r.get("securities"))
                if dt is None or dt > AUDIT_CUTOFF_DATE or sec_cnt is None or sec_cnt <= 0.0:
                    continue
                sec_meta = sec_by_date.get(dt, {})
                raw_cur = str(sec_meta.get("currency") or "IDR").strip().upper()
                if raw_cur in ("IDR", "INDR", "", "KOPI"):
                    norm_cur = "IDR"
                else:
                    print(f"[clean][ksei] Unexpected currency {raw_cur!r} for {sym} on {dt}", flush=True)
                    raise ValueError(f"Unexpected IDX KSEI currency {raw_cur!r} for {sym} on {dt}")

                loc_inst = sum(
                    _safe_float(r.get(k)) or 0.0
                    for k in (
                        "local_insurance", "local_corporate", "local_pension_fund",
                        "local_bank", "local_mutual_fund", "local_securities_firm", "local_foundation",
                    )
                )
                for_inst = sum(
                    _safe_float(r.get(k)) or 0.0
                    for k in (
                        "foreign_insurance", "foreign_corporate", "foreign_pension_fund",
                        "foreign_bank", "foreign_mutual_fund", "foreign_securities_firm", "foreign_foundation",
                    )
                )
                loc_ret = _safe_float(r.get("local_individual")) or 0.0
                loc_tot = _safe_float(r.get("local_total"))
                for_tot = _safe_float(r.get("foreign_total"))
                if loc_tot is None:
                    loc_tot = loc_inst + loc_ret + (_safe_float(r.get("local_other")) or 0.0)
                if for_tot is None:
                    for_tot = for_inst + (_safe_float(r.get("foreign_individual")) or 0.0) + (_safe_float(r.get("foreign_other")) or 0.0)

                rows_inv.append({
                    "symbol": sym,
                    "code": code,
                    "isin": str(r.get("isin") or sec_meta.get("isin") or "").strip() or None,
                    "sector": str(sec_meta.get("sector") or "").strip() or None,
                    "currency": norm_cur,
                    "in_idx500": in_500,
                    "date": dt,
                    "avail_date": dt + timedelta(days=7),
                    "securities": sec_cnt,
                    "ksei_price": _safe_float(r.get("price")) or _safe_float(sec_meta.get("closing_price")),
                    "foreign_pct_calc": for_tot / sec_cnt,
                    "local_pct_calc": loc_tot / sec_cnt,
                    "foreign_inst_pct": for_inst / sec_cnt,
                    "local_inst_pct": loc_inst / sec_cnt,
                    "local_retail_pct": loc_ret / sec_cnt,
                    "foreign_other_pct": (_safe_float(r.get("foreign_other")) or 0.0) / sec_cnt,
                })

    if not rows_inv:
        return {"rows": 0}

    df = (
        pl.DataFrame(rows_inv, infer_schema_length=None)
        .sort(["code", "date"])
        .unique(subset=["code", "date"], keep="first")
        .sort(["code", "date"])
        .with_columns([
            (pl.col("foreign_pct_calc") - pl.col("foreign_pct_calc").shift(1).over("code")).alias("foreign_pct_d1m"),
            (pl.col("foreign_pct_calc") - pl.col("foreign_pct_calc").shift(3).over("code")).alias("foreign_pct_d3m"),
            (pl.col("foreign_inst_pct") - pl.col("foreign_inst_pct").shift(1).over("code")).alias("foreign_inst_pct_d1m"),
            (pl.col("local_retail_pct") - pl.col("local_retail_pct").shift(1).over("code")).alias("local_retail_pct_d1m"),
        ])
        .filter(pl.col("avail_date") <= AUDIT_CUTOFF_DATE)
    )
    n = _write_parquet(df, CLEAN_ROOT / "idx_ksei_pit.parquet")
    return {
        "rows": n,
        "codes": df["code"].n_unique() if n else 0,
        "min_date": str(df["date"].min()) if n else None,
        "max_date": str(df["date"].max()) if n else None,
        "indr_remaining": int(df.filter(pl.col("currency") == "INDR").height),
    }


def _load_latest_close_map(candles_df: pl.DataFrame) -> dict[str, list[tuple[date, float]]]:
    if candles_df.is_empty():
        return {}
    out: dict[str, list[tuple[date, float]]] = {}
    for sym, dt, cl in zip(
        candles_df["symbol"].to_list(),
        candles_df["date"].to_list(),
        candles_df["close"].to_list(),
    ):
        out.setdefault(sym, []).append((dt, cl))
    return out


def _bisect_latest(series: list[tuple[date, float]], target: date, fallback_first: bool = False) -> Optional[float]:
    if not series:
        return None
    lo, hi = 0, len(series) - 1
    ans = -1
    while lo <= hi:
        mid = (lo + hi) // 2
        if series[mid][0] <= target:
            ans = mid
            lo = mid + 1
        else:
            hi = mid - 1
    if ans >= 0:
        return series[ans][1]
    return series[0][1] if fallback_first else None


def _build_fundamentals_market(
    *,
    market: str,
    tiers: list[tuple[str, dict[str, Any]]],
    candles_df: pl.DataFrame,
    fx_df: pl.DataFrame | None,
    out_filename: str,
) -> dict[str, Any]:
    """
    Merge quarterly fundamentals, income, balance sheet, cashflow, and annual balance fallback
    with strict PIT release dates and unit/currency normalization. Never reads valuation_history.
    """
    close_map = _load_latest_close_map(candles_df)
    fx_series: list[tuple[date, float]] = []
    if fx_df is not None and not fx_df.is_empty():
        fx_series = list(zip(fx_df["date"].to_list(), fx_df["usdidr_mid"].to_list()))

    seen_syms: set[str] = set()
    all_rows: list[dict[str, Any]] = []

    for tier, tag_defaults in tiers:
        fq_dir = RAW_ROOT / tier / "fundamentals_q"
        if not fq_dir.exists():
            continue
        iq_dir = RAW_ROOT / tier / "income_q"
        bq_dir = RAW_ROOT / tier / "balance_q"
        ba_dir = RAW_ROOT / tier / "balance_annual"
        cq_dir = RAW_ROOT / tier / "cashflow_q"
        prof_dir = RAW_ROOT / tier / "profile"
        ecal_dir = RAW_ROOT / tier / "earnings_cal"

        all_syms = sorted(
            {
                fp.name[:-8]
                for d in (fq_dir, iq_dir, bq_dir, cq_dir)
                if d.exists()
                for fp in d.glob("*.json.gz")
            }
        )

        for sym in all_syms:
            if sym in seen_syms:
                continue
            seen_syms.add(sym)

            def _read_sym_list(d: pathlib.Path) -> list[dict[str, Any]]:
                p = d / f"{sym}.json.gz"
                if not p.exists():
                    return []
                try:
                    raw = _load_gz_json(p)
                    return [r for r in raw if isinstance(r, dict)] if isinstance(raw, list) else []
                except Exception:
                    return []

            prof_cur = "USD" if market == "US" else "IDR"
            prof_p = prof_dir / f"{sym}.json.gz"
            if prof_p.exists():
                try:
                    pr = _load_gz_json(prof_p)
                    if isinstance(pr, dict) and pr.get("currency"):
                        c_str = str(pr["currency"]).strip().upper()
                        prof_cur = "IDR" if c_str in ("IDR", "INDR") else c_str
                except Exception:
                    pass

            # Build per-period dictionary merging FQ, IQ, BQ, BA, CQ
            periods: dict[date, dict[str, Any]] = {}

            for r in _read_sym_list(fq_dir):
                dt = _parse_iso_date(r.get("period"))
                if dt is None or dt > AUDIT_CUTOFF_DATE:
                    continue
                d = periods.setdefault(dt, {})
                for k in (
                    "revenue", "grossIncome", "ebit", "earnings", "revenue_ps", "ebit_ps",
                    "earnings_ps", "net_debt", "shares", "diluted_eps", "nii", "fee_income",
                    "loan_loss_provision", "ppop", "cost_income_ratio", "payout_ratio",
                ):
                    v = _safe_float(r.get(k))
                    if v is not None and d.get(k) is None:
                        d[k] = v

            for r in _read_sym_list(iq_dir):
                dt = _parse_iso_date(r.get("period"))
                if dt is None or dt > AUDIT_CUTOFF_DATE:
                    continue
                d = periods.setdefault(dt, {})
                if d.get("revenue") is None:
                    d["revenue"] = _safe_float(r.get("revenue"))
                if d.get("grossIncome") is None:
                    d["grossIncome"] = _safe_float(r.get("grossIncome"))
                if d.get("ebit") is None:
                    d["ebit"] = _safe_float(r.get("ebit"))
                if d.get("earnings") is None:
                    d["earnings"] = _safe_float(r.get("netIncome"))
                if d.get("shares") is None:
                    d["shares"] = _safe_float(r.get("shares"))
                if d.get("diluted_eps") is None:
                    d["diluted_eps"] = _safe_float(r.get("diluted_eps"))
                for k in ("costOfGoodsSold", "sgaExpense", "depreciationAmortization", "pretaxIncome", "provisionforIncomeTaxes"):
                    v = _safe_float(r.get(k))
                    if v is not None:
                        d[k] = v

            for r in _read_sym_list(bq_dir):
                dt = _parse_iso_date(r.get("period"))
                if dt is None or dt > AUDIT_CUTOFF_DATE:
                    continue
                d = periods.setdefault(dt, {})
                for k in (
                    "cash", "cashShortTermInvestments", "currentAssets", "totalAssets",
                    "currentLiabilities", "shortTermDebt", "longTermDebt", "totalLiabilities",
                    "retainedEarnings", "totalEquity", "netDebt", "sharesOutstanding",
                ):
                    v = _safe_float(r.get(k))
                    if v is not None:
                        d[k] = v

            for r in _read_sym_list(ba_dir):
                dt = _parse_iso_date(r.get("period"))
                if dt is None or dt > AUDIT_CUTOFF_DATE:
                    continue
                if dt in periods and periods[dt].get("totalAssets") is None:
                    aa = _safe_float(r.get("allAssets")) or _safe_float(r.get("assets"))
                    if aa is not None:
                        periods[dt]["totalAssets"] = aa

            for r in _read_sym_list(cq_dir):
                dt = _parse_iso_date(r.get("period"))
                if dt is None or dt > AUDIT_CUTOFF_DATE:
                    continue
                d = periods.setdefault(dt, {})
                for k in ("netOperatingCashFlow", "capex", "netInvestingCashFlow", "netCashFinancingActivities", "cashDividendsPaid", "fcf"):
                    v = _safe_float(r.get(k))
                    if v is not None:
                        d[k] = v

            if not periods:
                continue

            # Build PIT earnings calendar lookup + surprise info
            ecal_map: dict[date, dict[str, Any]] = {}
            for r in _read_sym_list(ecal_dir):
                p_end = _parse_iso_date(r.get("periodEnd"))
                rep_dt = _parse_iso_date(r.get("date"))
                if p_end is None or rep_dt is None:
                    continue
                if rep_dt <= p_end or rep_dt > AUDIT_CUTOFF_DATE or (rep_dt - p_end).days > 180:
                    continue
                prev = ecal_map.get(p_end)
                if prev is None or (prev.get("epsActual") is None and r.get("epsActual") is not None):
                    ecal_map[p_end] = {
                        "avail_date": rep_dt,
                        "eps_actual_cal": _safe_float(r.get("epsActual")),
                        "eps_est_cal": _safe_float(r.get("epsEstimate")),
                        "eps_surprise_pct": _safe_float(r.get("surprisePercent")),
                    }

            sorted_dts = sorted(periods.keys())
            sym_candles = close_map.get(sym, [])

            # Pass 1: Determine currency per row for IDX (or constant USD for US)
            row_currencies: list[str] = []
            row_fx: list[float] = []
            for dt in sorted_dts:
                d = periods[dt]
                if market == "US":
                    row_currencies.append("USD")
                    row_fx.append(1.0)
                    continue
                fx_val = _bisect_latest(fx_series, dt, fallback_first=True) or 15500.0
                close_idr = _bisect_latest(sym_candles, dt, fallback_first=False)
                rev = d.get("revenue")
                eps = d.get("diluted_eps") or d.get("earnings_ps")
                shares = d.get("shares") or d.get("sharesOutstanding")

                # Strong cross-row sanity check against IDR market cap & EPS
                detected = prof_cur
                votes_usd = 0
                votes_idr = 0
                if close_idr and close_idr > 0:
                    if eps is not None and abs(eps) > 1e-6:
                        pe_idr = close_idr / abs(eps * 4.0)
                        pe_if_usd = pe_idr / fx_val
                        if pe_idr > 2500.0 and 0.3 <= pe_if_usd <= 500.0:
                            votes_usd += 2
                        elif 0.3 <= pe_idr <= 500.0:
                            votes_idr += 2
                    if rev is not None and rev > 0 and shares is not None and shares > 0:
                        mcap_m_idr = close_idr * shares
                        ps_raw = mcap_m_idr / (rev * 4.0)
                        ps_if_usd = ps_raw / fx_val
                        if ps_raw > 500.0 and 0.01 <= ps_if_usd <= 200.0:
                            votes_usd += 2
                        elif 0.01 <= ps_raw <= 200.0:
                            votes_idr += 2
                if votes_usd > votes_idr:
                    detected = "USD"
                elif votes_idr > votes_usd:
                    detected = "IDR"

                row_currencies.append(detected)
                row_fx.append(fx_val if detected == "USD" else 1.0)

            switched_flag = len(set(row_currencies)) > 1

            # Build normalized rows
            sym_rows: list[dict[str, Any]] = []
            for dt, cur, fx_scale in zip(sorted_dts, row_currencies, row_fx):
                d = periods[dt]
                rev_raw = d.get("revenue")
                rev_quarantined = rev_raw is not None and rev_raw < 0.0
                rev = None if rev_quarantined else rev_raw

                gross = d.get("grossIncome")
                ebit = d.get("ebit")
                earn = d.get("earnings")
                assets = d.get("totalAssets")
                curr_assets = d.get("currentAssets")
                curr_liab = d.get("currentLiabilities")
                tot_liab = d.get("totalLiabilities")
                equity = d.get("totalEquity")
                cash = d.get("cash") if d.get("cash") is not None else d.get("cashShortTermInvestments")
                st_debt = d.get("shortTermDebt")
                lt_debt = d.get("longTermDebt")
                net_debt = d.get("netDebt") if d.get("netDebt") is not None else d.get("net_debt")
                ocf = d.get("netOperatingCashFlow")
                capex = d.get("capex")
                fcf = d.get("fcf")
                if fcf is None and ocf is not None and capex is not None:
                    fcf = ocf - abs(capex)
                shares = d.get("shares") or d.get("sharesOutstanding")
                eps = d.get("diluted_eps")

                tot_debt: Optional[float] = None
                if st_debt is not None or lt_debt is not None:
                    tot_debt = (st_debt or 0.0) + (lt_debt or 0.0)

                ecal_info = ecal_map.get(dt)
                if ecal_info is not None:
                    avail_dt = ecal_info["avail_date"]
                    avail_src = "earnings_cal"
                else:
                    lag_days = 92 if dt.month == 12 else 65
                    avail_dt = dt + timedelta(days=lag_days)
                    avail_src = "statutory_lag"
                if avail_dt > AUDIT_CUTOFF_DATE or avail_dt <= dt:
                    continue

                # Within-row currency-invariant ratios
                pos_rev = rev is not None and rev > 0.0
                gross_margin = (gross / rev) if (pos_rev and gross is not None) else None
                ebit_margin = (ebit / rev) if (pos_rev and ebit is not None) else None
                net_margin = (earn / rev) if (pos_rev and earn is not None) else None
                fcf_margin = (fcf / rev) if (pos_rev and fcf is not None) else None
                pos_eq = equity is not None and equity > 0.0
                roe_ann = ((earn * 4.0) / equity) if (pos_eq and earn is not None) else None
                debt_to_equity = (tot_debt / equity) if (pos_eq and tot_debt is not None) else None
                pos_ast = assets is not None and assets > 0.0
                roa_ann = ((earn * 4.0) / assets) if (pos_ast and earn is not None) else None
                asset_turnover_ann = ((rev * 4.0) / assets) if (pos_ast and pos_rev) else None
                ocf_to_ni = (
                    max(-10.0, min(10.0, ocf / earn))
                    if (ocf is not None and earn is not None and abs(earn) > 1e-6)
                    else None
                )
                cash_to_cl = (cash / curr_liab) if (cash is not None and curr_liab is not None and curr_liab > 0.0) else None
                curr_ratio = (curr_assets / curr_liab) if (curr_assets is not None and curr_liab is not None and curr_liab > 0.0) else None

                rev_norm = (rev * fx_scale) if rev is not None else None
                ebit_norm = (ebit * fx_scale) if ebit is not None else None
                earn_norm = (earn * fx_scale) if earn is not None else None
                assets_norm = (assets * fx_scale) if assets is not None else None
                equity_norm = (equity * fx_scale) if equity is not None else None
                net_debt_norm = (net_debt * fx_scale) if net_debt is not None else None
                ocf_norm = (ocf * fx_scale) if ocf is not None else None
                fcf_norm = (fcf * fx_scale) if fcf is not None else None
                eps_norm = (eps * fx_scale) if eps is not None else None

                row = {
                    "symbol": sym,
                    "period": dt,
                    "avail_date": avail_dt,
                    "avail_source": avail_src,
                    "profile_currency": prof_cur,
                    "detected_currency": cur,
                    "currency_switched_flag": switched_flag,
                    "fx_scale": fx_scale,
                    "revenue_quarantined": rev_quarantined,
                    "revenue_norm": rev_norm,
                    "ebit_norm": ebit_norm,
                    "earnings_norm": earn_norm,
                    "totalAssets_norm": assets_norm,
                    "totalEquity_norm": equity_norm,
                    "netDebt_norm": net_debt_norm,
                    "ocf_norm": ocf_norm,
                    "fcf_norm": fcf_norm,
                    "diluted_eps_norm": eps_norm,
                    "shares_m": shares,
                    "gross_margin": gross_margin,
                    "ebit_margin": ebit_margin,
                    "net_margin": net_margin,
                    "fcf_margin": fcf_margin,
                    "roe_ann": roe_ann,
                    "roa_ann": roa_ann,
                    "debt_to_equity": debt_to_equity,
                    "asset_turnover_ann": asset_turnover_ann,
                    "ocf_to_net_income": ocf_to_ni,
                    "cash_to_curr_liab": cash_to_cl,
                    "current_ratio": curr_ratio,
                    "nii_raw": d.get("nii"),
                    "cost_income_ratio": d.get("cost_income_ratio"),
                    "eps_surprise_pct": ecal_info["eps_surprise_pct"] if ecal_info else None,
                    "rev_yoy": None,
                    "earn_yoy": None,
                    "ocf_yoy": None,
                }
                row.update(tag_defaults)
                sym_rows.append(row)

            # Date-matched YoY growth (require 340..390 days lag so sparse annual/missing Qs don't misalign)
            by_dt_idx = {r["period"]: r for r in sym_rows}
            for r in sym_rows:
                target_prev = r["period"]
                best_prev = None
                best_diff = 999
                for cand_dt, cand_row in by_dt_idx.items():
                    gap = (target_prev - cand_dt).days
                    if 340 <= gap <= 390 and abs(gap - 365) < best_diff:
                        best_diff = abs(gap - 365)
                        best_prev = cand_row
                if best_prev is not None:
                    if r["revenue_norm"] and best_prev["revenue_norm"] and best_prev["revenue_norm"] > 0:
                        r["rev_yoy"] = (r["revenue_norm"] / best_prev["revenue_norm"]) - 1.0
                    if r["earnings_norm"] is not None and best_prev["earnings_norm"] and abs(best_prev["earnings_norm"]) > 1e-6:
                        r["earn_yoy"] = (r["earnings_norm"] - best_prev["earnings_norm"]) / abs(best_prev["earnings_norm"])
                    if r["ocf_norm"] is not None and best_prev["ocf_norm"] and abs(best_prev["ocf_norm"]) > 1e-6:
                        r["ocf_yoy"] = (r["ocf_norm"] - best_prev["ocf_norm"]) / abs(best_prev["ocf_norm"])

            all_rows.extend(sym_rows)

    if not all_rows:
        return {"rows": 0}

    df = (
        pl.DataFrame(
            all_rows,
            infer_schema_length=None,
            schema_overrides={
                "fx_scale": pl.Float64,
                "revenue_norm": pl.Float64,
                "ebit_norm": pl.Float64,
                "earnings_norm": pl.Float64,
                "totalAssets_norm": pl.Float64,
                "totalEquity_norm": pl.Float64,
                "netDebt_norm": pl.Float64,
                "ocf_norm": pl.Float64,
                "fcf_norm": pl.Float64,
                "diluted_eps_norm": pl.Float64,
                "shares_m": pl.Float64,
                "nii_raw": pl.Float64,
                "cost_income_ratio": pl.Float64,
                "eps_surprise_pct": pl.Float64,
                "rev_yoy": pl.Float64,
                "earn_yoy": pl.Float64,
                "ocf_yoy": pl.Float64,
            },
        )
        .sort(["symbol", "period"])
        .unique(subset=["symbol", "period"], keep="first")
        .sort(["symbol", "avail_date", "period"])
    )
    n = _write_parquet(df, CLEAN_ROOT / out_filename)
    return {
        "rows": n,
        "symbols": df["symbol"].n_unique(),
        "min_period": str(df["period"].min()),
        "max_period": str(df["period"].max()),
        "revenue_quarantined_rows": int(df.filter(pl.col("revenue_quarantined")).height),
        "usd_detected_rows": int(df.filter(pl.col("detected_currency") == "USD").height),
        "currency_switched_symbols": int(df.filter(pl.col("currency_switched_flag"))["symbol"].n_unique()),
    }


def build_us_microstructure_pit() -> dict[str, Any]:
    """Clean short_interest, short_volume, and daily-aggregated insider_trades for US S&P500+IPO."""
    by_key: dict[tuple[str, date], dict[str, Any]] = {}

    def _entry(sym: str, dt: date) -> dict[str, Any]:
        return by_key.setdefault(
            (sym, dt),
            {
                "symbol": sym,
                "avail_date": dt,
                "short_shares": None,
                "days_to_cover": None,
                "short_pct_change": None,
                "short_vol_ratio": None,
                "short_exempt_ratio": None,
                "insider_buy_usd": 0.0,
                "insider_sell_usd": 0.0,
                "insider_buy_cnt": 0,
                "insider_sell_cnt": 0,
            },
        )

    si_dir = RAW_ROOT / "us_top" / "short_interest"
    if si_dir.exists():
        for fp in sorted(si_dir.glob("*.json.gz")):
            sym = fp.name[:-8]
            try:
                rows = _load_gz_json(fp)
            except Exception:
                continue
            if isinstance(rows, list):
                for r in rows:
                    if not isinstance(r, dict):
                        continue
                    sdt = _parse_iso_date(r.get("settlementDate"))
                    if sdt is None or sdt > AUDIT_CUTOFF_DATE:
                        continue
                    av = sdt + timedelta(days=10)
                    if av > AUDIT_CUTOFF_DATE:
                        continue
                    e = _entry(sym, av)
                    e["short_shares"] = _safe_float(r.get("shortShares"))
                    e["days_to_cover"] = _safe_float(r.get("daysToCover"))
                    e["short_pct_change"] = _safe_float(r.get("changePct"))

    sv_dir = RAW_ROOT / "us_top" / "short_volume"
    if sv_dir.exists():
        for fp in sorted(sv_dir.glob("*.json.gz")):
            sym = fp.name[:-8]
            try:
                rows = _load_gz_json(fp)
            except Exception:
                continue
            if isinstance(rows, list):
                for r in rows:
                    if not isinstance(r, dict):
                        continue
                    dt = _parse_iso_date(r.get("date"))
                    if dt is None or dt > AUDIT_CUTOFF_DATE:
                        continue
                    av = dt + timedelta(days=1)
                    if av > AUDIT_CUTOFF_DATE:
                        continue
                    e = _entry(sym, av)
                    tot_v = _safe_float(r.get("totalVolume"))
                    ex_v = _safe_float(r.get("shortExemptVolume"))
                    e["short_vol_ratio"] = _safe_float(r.get("shortRatio"))
                    if tot_v and tot_v > 0 and ex_v is not None:
                        e["short_exempt_ratio"] = ex_v / tot_v

    ins_dir = RAW_ROOT / "us_top" / "insider_trades"
    if ins_dir.exists():
        for fp in sorted(ins_dir.glob("*.json.gz")):
            sym = fp.name[:-8]
            try:
                rows = _load_gz_json(fp)
            except Exception:
                continue
            if isinstance(rows, list):
                for r in rows:
                    if not isinstance(r, dict):
                        continue
                    tx_dt = _parse_iso_date(r.get("transactionDate"))
                    ann_dt = _parse_iso_date(r.get("announcementDate"))
                    if tx_dt is not None and tx_dt > AUDIT_CUTOFF_DATE:
                        continue
                    av = ann_dt if ann_dt is not None else (tx_dt + timedelta(days=3) if tx_dt else None)
                    if tx_dt is not None and av is not None and av <= tx_dt:
                        av = tx_dt + timedelta(days=1)
                    if av is None or av > AUDIT_CUTOFF_DATE:
                        continue
                    val_usd = _safe_float(r.get("volume"))
                    if val_usd is None:
                        sh = _safe_float(r.get("shares")) or 0.0
                        px = _safe_float(r.get("price")) or 0.0
                        val_usd = sh * px
                    ad = str(r.get("acquiredDisposed") or "").upper()
                    tx_code = str(r.get("transactionCode") or "").upper()
                    if tx_code not in ("P", "S") and ad not in ("A", "D"):
                        continue
                    e = _entry(sym, av)
                    if tx_code == "P" or (tx_code == "" and ad == "A"):
                        e["insider_buy_usd"] += max(0.0, val_usd or 0.0)
                        e["insider_buy_cnt"] += 1
                    elif tx_code == "S" or (tx_code == "" and ad == "D"):
                        e["insider_sell_usd"] += max(0.0, val_usd or 0.0)
                        e["insider_sell_cnt"] += 1

    if not by_key:
        return {"rows": 0}

    df = (
        pl.DataFrame(
            list(by_key.values()),
            infer_schema_length=None,
            schema_overrides={
                "short_shares": pl.Float64,
                "days_to_cover": pl.Float64,
                "short_pct_change": pl.Float64,
                "short_vol_ratio": pl.Float64,
                "short_exempt_ratio": pl.Float64,
                "insider_buy_usd": pl.Float64,
                "insider_sell_usd": pl.Float64,
                "insider_buy_cnt": pl.Int64,
                "insider_sell_cnt": pl.Int64,
            },
        )
        .with_columns((pl.col("insider_buy_usd") - pl.col("insider_sell_usd")).alias("insider_net_usd"))
        .sort(["symbol", "avail_date"])
    )
    n = _write_parquet(df, CLEAN_ROOT / "us_sp500_microstructure_pit.parquet")
    return {
        "rows": n,
        "symbols": df["symbol"].n_unique(),
        "min_avail_date": str(df["avail_date"].min()),
        "max_avail_date": str(df["avail_date"].max()),
    }


def build_etf_tables() -> dict[str, Any]:
    s1 = RAW_ROOT / "shard_macro_etf_fx"
    summary: dict[str, Any] = {}

    frames = _read_candle_tier(s1 / "etf_candles")
    if frames:
        df = (
            _clean_candles_df(pl.concat(frames, how="vertical_relaxed"))
            .with_columns([
                pl.col("date").alias("us_avail_date"),
                (pl.col("date") + pl.duration(days=1)).alias("idx_avail_date"),
            ])
            .filter(pl.col("idx_avail_date") <= AUDIT_CUTOFF_DATE)
        )
        n = _write_parquet(df, CLEAN_ROOT / "etf_daily_clean.parquet")
        summary["etf_daily_clean.parquet"] = {
            "rows": n,
            "symbols": df["symbol"].n_unique() if n else 0,
            "min_date": str(df["date"].min()) if n else None,
            "max_date": str(df["date"].max()) if n else None,
        }

    flow_rows: list[dict[str, Any]] = []
    fdir = s1 / "etf_flows_daily"
    if fdir.exists():
        for fp in sorted(fdir.glob("*.json.gz")):
            sym = fp.name[:-8]
            try:
                raw = _load_gz_json(fp)
            except Exception:
                continue
            if not isinstance(raw, list) or len(raw) < 10:
                continue
            for r in raw:
                if not isinstance(r, dict):
                    continue
                dt = _parse_iso_date(r.get("date"))
                if dt is None or dt > AUDIT_CUTOFF_DATE:
                    continue
                flow_rows.append({
                    "symbol": sym,
                    "date": dt,
                    "us_avail_date": dt + timedelta(days=1),
                    "idx_avail_date": dt + timedelta(days=2),
                    "nav": _safe_float(r.get("nav")),
                    "shares": _safe_float(r.get("shares")),
                    "assets": _safe_float(r.get("assets")),
                    "flow": _safe_float(r.get("flow")),
                    "source": str(r.get("source") or "").strip() or None,
                })
    if flow_rows:
        fdf = (
            pl.DataFrame(flow_rows, infer_schema_length=None)
            .sort(["symbol", "date"])
            .unique(subset=["symbol", "date"], keep="first")
            .sort(["symbol", "date"])
            .with_columns(
                pl.when(pl.col("assets").is_not_null() & (pl.col("assets") > 0))
                .then(pl.col("flow") / pl.col("assets"))
                .otherwise(None)
                .alias("flow_pct_aum")
            )
            .with_columns([
                pl.col("flow_pct_aum").rolling_sum(window_size=5, min_samples=1).over("symbol").alias("flow_pct_5d_sum"),
                pl.col("flow_pct_aum").rolling_sum(window_size=20, min_samples=1).over("symbol").alias("flow_pct_20d_sum"),
            ])
            .filter(pl.col("idx_avail_date") <= AUDIT_CUTOFF_DATE)
        )
        nf = _write_parquet(fdf, CLEAN_ROOT / "etf_flows_clean.parquet")
        summary["etf_flows_clean.parquet"] = {
            "rows": nf,
            "symbols": fdf["symbol"].n_unique() if nf else 0,
            "min_date": str(fdf["date"].min()) if nf else None,
            "max_date": str(fdf["date"].max()) if nf else None,
        }
    return summary


def build_risk_factors() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    rfr_dir = RAW_ROOT / "macro" / "risk_factor_returns"
    if rfr_dir.exists():
        for fp in sorted(rfr_dir.glob("*.json.gz")):
            try:
                raw = _load_gz_json(fp)
            except Exception:
                continue
            factors = raw.get("factors", []) if isinstance(raw, dict) else []
            for fac in factors:
                if not isinstance(fac, dict):
                    continue
                fid = str(fac.get("id") or "").strip()
                for item in fac.get("returns", []):
                    if not isinstance(item, dict):
                        continue
                    dt = _parse_iso_date(item.get("date"))
                    val = _safe_float(item.get("value"))
                    if dt is None or dt > AUDIT_CUTOFF_DATE or val is None:
                        continue
                    rows.append({
                        "date": dt,
                        "avail_date": dt + timedelta(days=1),
                        "factor_id": fid,
                        "return_value": val,
                        "freq": "daily",
                        "source": "eulerpool_risk_model",
                    })

    ff_dir = RAW_ROOT / "shard_news_msci_energy" / "french_factors"
    if ff_dir.exists():
        for fp in sorted(ff_dir.glob("*.json.gz")):
            try:
                raw = _load_gz_json(fp)
            except Exception:
                continue
            if not isinstance(raw, list):
                continue
            for r in raw:
                if not isinstance(r, dict):
                    continue
                dt = _parse_iso_date(r.get("date"))
                val_pct = _safe_float(r.get("return_pct"))
                if dt is None or dt > AUDIT_CUTOFF_DATE or val_pct is None:
                    continue
                reg = str(r.get("region") or "").strip()
                per = str(r.get("period") or "daily").strip().lower()
                fac = str(r.get("factor") or "").strip()
                lag = 1 if per == "daily" else 45
                rows.append({
                    "date": dt,
                    "avail_date": dt + timedelta(days=lag),
                    "factor_id": f"{reg}__{per}__{fac}",
                    "return_value": val_pct / 100.0,
                    "freq": per,
                    "source": "french_factors",
                })

    if not rows:
        return {"rows": 0}
    df = (
        pl.DataFrame(rows, infer_schema_length=None)
        .sort(["source", "factor_id", "date"])
        .unique(subset=["source", "factor_id", "date"], keep="first")
        .sort(["source", "factor_id", "date"])
        .filter(pl.col("avail_date") <= AUDIT_CUTOFF_DATE)
    )
    n = _write_parquet(df, CLEAN_ROOT / "risk_factor_returns_clean.parquet")
    return {
        "rows": n,
        "factors": df["factor_id"].n_unique() if n else 0,
        "min_date": str(df["date"].min()) if n else None,
        "max_date": str(df["date"].max()) if n else None,
        "sources": df.group_by("source").len().to_dicts() if n else [],
    }


def build_us_long_history_macro() -> dict[str, Any]:
    lh_dir = RAW_ROOT / "shard_news_msci_energy" / "macro_us_long_history"
    if not lh_dir.exists():
        return {"rows": 0}
    rows: list[dict[str, Any]] = []
    for fp in sorted(lh_dir.glob("*.json.gz")):
        try:
            raw = _load_gz_json(fp)
        except Exception:
            continue
        if not isinstance(raw, list) or not raw:
            continue
        ser_rows: list[tuple[date, str, float]] = []
        for r in raw:
            if not isinstance(r, dict):
                continue
            dt = _parse_iso_date(r.get("date"))
            val = _safe_float(r.get("value"))
            ser = str(r.get("series") or fp.name[:-8]).strip()
            if dt is not None and dt <= AUDIT_CUTOFF_DATE and val is not None:
                ser_rows.append((dt, ser, val))
        if not ser_rows:
            continue
        ser_rows.sort(key=lambda x: x[0])
        gaps = [(ser_rows[i][0] - ser_rows[i - 1][0]).days for i in range(1, len(ser_rows))]
        med_gap = sorted(gaps)[len(gaps) // 2] if gaps else 30
        is_daily = med_gap <= 5
        lag_days = 1 if is_daily else 45
        freq = "daily" if is_daily else "monthly"
        for dt, ser, val in ser_rows:
            rows.append({
                "date": dt,
                "avail_date": dt + timedelta(days=lag_days),
                "series": ser,
                "freq": freq,
                "value": val,
            })

    if not rows:
        return {"rows": 0}
    df = (
        pl.DataFrame(rows, infer_schema_length=None)
        .sort(["series", "date"])
        .unique(subset=["series", "date"], keep="first")
        .sort(["series", "date"])
        .filter(pl.col("avail_date") <= AUDIT_CUTOFF_DATE)
    )
    n = _write_parquet(df, CLEAN_ROOT / "us_long_history_macro_clean.parquet")
    return {
        "rows": n,
        "series": df["series"].n_unique() if n else 0,
        "min_date": str(df["date"].min()) if n else None,
        "max_date": str(df["date"].max()) if n else None,
    }


def build_commodities() -> dict[str, Any]:
    cdir = RAW_ROOT / "macro" / "commodity_hist"
    if not cdir.exists():
        return {"rows": 0}
    rows: list[dict[str, Any]] = []
    for fp in sorted(cdir.glob("*.json.gz")):
        sym = fp.name[:-8]
        if sym.endswith("_IND"):
            continue
        try:
            raw = _load_gz_json(fp)
        except Exception:
            continue
        if not isinstance(raw, list):
            continue
        pts: list[tuple[date, float, str, str]] = []
        for r in raw:
            if not isinstance(r, dict):
                continue
            dt = _parse_iso_date(r.get("date"))
            px = _safe_float(r.get("price"))
            if dt is None or dt > AUDIT_CUTOFF_DATE or px is None or px <= 0.0:
                continue
            unit = str(r.get("unit") or "").strip()
            cur = str(r.get("currency") or "").strip()
            if unit.startswith("USd/"):
                px /= 100.0
                unit = "USD/" + unit[4:]
                cur = "USD"
            pts.append((dt, px, unit, cur))
        if not pts:
            continue
        pts.sort(key=lambda x: x[0])
        dedup_pts: list[tuple[date, float, str, str]] = []
        seen_dts: set[date] = set()
        for pt in pts:
            if pt[0] not in seen_dts:
                seen_dts.add(pt[0])
                dedup_pts.append(pt)
        pts = dedup_pts

        prev_row_freq: Optional[str] = None
        for i, (dt, px, unit, cur) in enumerate(pts):
            if i == 0:
                gap_days = (pts[1][0] - pts[0][0]).days if len(pts) > 1 else 30
            else:
                gap_days = (dt - pts[i - 1][0]).days
            row_freq = "daily" if gap_days <= 4 else "low_freq"
            lag_days = 1 if row_freq == "daily" else 35
            log_ret_obs = math.log(px / pts[i - 1][1]) if i > 0 else None
            log_ret_1p = (
                log_ret_obs
                if (i > 0 and row_freq == "daily" and prev_row_freq == "daily" and gap_days <= 4)
                else None
            )
            rows.append({
                "symbol": sym,
                "date": dt,
                "avail_date": dt + timedelta(days=lag_days),
                "price": px,
                "unit": unit or None,
                "currency": cur or None,
                "gap_days": gap_days,
                "row_freq": row_freq,
                "log_ret_obs": log_ret_obs,
                "log_ret_1p": log_ret_1p,
            })
            prev_row_freq = row_freq

    if not rows:
        return {"rows": 0}
    df = (
        pl.DataFrame(
            rows,
            schema={
                "symbol": pl.String,
                "date": pl.Date,
                "avail_date": pl.Date,
                "price": pl.Float64,
                "unit": pl.String,
                "currency": pl.String,
                "gap_days": pl.Int64,
                "row_freq": pl.String,
                "log_ret_obs": pl.Float64,
                "log_ret_1p": pl.Float64,
            },
        )
        .sort(["symbol", "date"])
        .filter(pl.col("avail_date") <= AUDIT_CUTOFF_DATE)
    )
    n = _write_parquet(df, CLEAN_ROOT / "commodities_clean.parquet")
    return {
        "rows": n,
        "symbols": df["symbol"].n_unique() if n else 0,
        "min_date": str(df["date"].min()) if n else None,
        "max_date": str(df["date"].max()) if n else None,
    }


def build_pihps_food_index() -> dict[str, Any]:
    fdir = RAW_ROOT / "macro" / "id_food_prices"
    if not fdir.exists():
        return {"rows": 0}
    rows: list[dict[str, Any]] = []
    for fp in sorted(fdir.glob("*.json.gz")):
        try:
            raw = _load_gz_json(fp)
        except Exception:
            continue
        if not isinstance(raw, list):
            continue
        for r in raw:
            if not isinstance(r, dict):
                continue
            dt = _parse_iso_date(r.get("date"))
            px = _safe_float(r.get("price_idr"))
            if dt is None or dt > AUDIT_CUTOFF_DATE or px is None or px <= 0.0:
                continue
            rows.append({
                "date": dt,
                "price_type": str(r.get("price_type") or "all").strip(),
                "commodity": str(r.get("commodity") or "").strip(),
                "price_idr": px,
            })
    if not rows:
        return {"rows": 0}

    raw_df = pl.DataFrame(rows, infer_schema_length=None).unique(subset=["date", "price_type", "commodity"], keep="first")
    # Normalize each commodity by its earliest price so cross-basket composition differences stay stable
    first_px = (
        raw_df.sort(["price_type", "commodity", "date"])
        .group_by(["price_type", "commodity"])
        .first()
        .select(["price_type", "commodity", pl.col("price_idr").alias("_base_px")])
    )
    idx_df = (
        raw_df.join(first_px, on=["price_type", "commodity"], how="left")
        .with_columns((pl.col("price_idr") / pl.col("_base_px")).log().alias("_log_rel"))
        .group_by(["date", "price_type"])
        .agg([
            pl.len().alias("n_items"),
            (pl.col("_log_rel").mean().exp() * 100.0).alias("food_price_index"),
            pl.col("price_idr").mean().alias("mean_price_idr"),
        ])
        .sort(["price_type", "date"])
        .with_columns([
            (pl.col("date") + pl.duration(days=1)).alias("avail_date"),
            ((pl.col("food_price_index") / pl.col("food_price_index").shift(21).over("price_type")) - 1.0).alias("food_mom_21d"),
            ((pl.col("food_price_index") / pl.col("food_price_index").shift(252).over("price_type")) - 1.0).alias("food_yoy_252d"),
        ])
        .filter(pl.col("avail_date") <= AUDIT_CUTOFF_DATE)
    )
    n = _write_parquet(idx_df, CLEAN_ROOT / "pihps_food_index_clean.parquet")
    return {
        "rows": n,
        "raw_rows_deduped": raw_df.height,
        "min_date": str(idx_df["date"].min()) if n else None,
        "max_date": str(idx_df["date"].max()) if n else None,
    }


def verify_and_audit(stats: dict[str, Any]) -> dict[str, Any]:
    """Run hard integrity & zero-lookahead assertions across all emitted clean Parquets."""
    assertions: list[dict[str, Any]] = []

    def _assert(name: str, ok: bool, detail: Any) -> None:
        assertions.append({"name": name, "passed": bool(ok), "detail": detail})
        if not ok:
            raise AssertionError(f"Audit assertion failed: {name} ({detail})")

    for cname in ("idx_candles_clean.parquet", "us_sp500_candles_clean.parquet", "etf_daily_clean.parquet"):
        p = CLEAN_ROOT / cname
        if p.exists():
            lf = pl.scan_parquet(p)
            res = lf.select([
                pl.col("adjusted_close").null_count().alias("null_adj"),
                (pl.col("date") > AUDIT_CUTOFF_DATE).sum().alias("future_dates"),
                (pl.col("close_adj") <= 0).sum().alias("nonpos_adj"),
            ]).collect()
            null_adj = int(res["null_adj"][0])
            fut = int(res["future_dates"][0])
            nonpos = int(res["nonpos_adj"][0])
            _assert(f"{cname}:no_null_adj", null_adj == 0, null_adj)
            _assert(f"{cname}:no_future_dates", fut == 0, fut)
            _assert(f"{cname}:positive_close_adj", nonpos == 0, nonpos)

    for fname in ("idx_fundamentals_pit.parquet", "us_sp500_fundamentals_pit.parquet"):
        p = CLEAN_ROOT / fname
        if p.exists():
            lf = pl.scan_parquet(p)
            res = lf.select([
                (pl.col("period") > AUDIT_CUTOFF_DATE).sum().alias("future_periods"),
                (pl.col("avail_date") <= pl.col("period")).sum().alias("lookahead_avail"),
                (pl.col("avail_date") > AUDIT_CUTOFF_DATE).sum().alias("future_avail"),
            ]).collect()
            _assert(f"{fname}:no_future_periods", int(res["future_periods"][0]) == 0, int(res["future_periods"][0]))
            _assert(f"{fname}:strict_avail_gt_period", int(res["lookahead_avail"][0]) == 0, int(res["lookahead_avail"][0]))
            _assert(f"{fname}:no_future_avail_date", int(res["future_avail"][0]) == 0, int(res["future_avail"][0]))

    for pname, dt_col, av_col in (
        ("idx_ksei_pit.parquet", "date", "avail_date"),
        ("macro_fx_usdidr_clean.parquet", "date", "avail_date"),
        ("risk_factor_returns_clean.parquet", "date", "avail_date"),
        ("us_long_history_macro_clean.parquet", "date", "avail_date"),
        ("commodities_clean.parquet", "date", "avail_date"),
        ("pihps_food_index_clean.parquet", "date", "avail_date"),
        ("etf_flows_clean.parquet", "date", "idx_avail_date"),
    ):
        p = CLEAN_ROOT / pname
        if p.exists():
            lf = pl.scan_parquet(p)
            res = lf.select([
                (pl.col(av_col) <= pl.col(dt_col)).sum().alias("bad_lag"),
                (pl.col(dt_col) > AUDIT_CUTOFF_DATE).sum().alias("future_dt"),
                (pl.col(av_col) > AUDIT_CUTOFF_DATE).sum().alias("future_av"),
            ]).collect()
            _assert(f"{pname}:strict_pit_lag", int(res["bad_lag"][0]) == 0, int(res["bad_lag"][0]))
            _assert(f"{pname}:no_future_dates", int(res["future_dt"][0]) == 0, int(res["future_dt"][0]))
            if pname != "etf_flows_clean.parquet":
                _assert(f"{pname}:no_future_avail_date", int(res["future_av"][0]) == 0, int(res["future_av"][0]))

    for etf_name in ("etf_daily_clean.parquet", "etf_flows_clean.parquet"):
        etf_p = CLEAN_ROOT / etf_name
        if etf_p.exists():
            res = pl.scan_parquet(etf_p).select([
                (pl.col("us_avail_date") > AUDIT_CUTOFF_DATE).sum().alias("future_us_av"),
                (pl.col("idx_avail_date") > AUDIT_CUTOFF_DATE).sum().alias("future_idx_av"),
            ]).collect()
            _assert(f"{etf_name}:no_future_us_avail_date", int(res["future_us_av"][0]) == 0, int(res["future_us_av"][0]))
            _assert(f"{etf_name}:no_future_idx_avail_date", int(res["future_idx_av"][0]) == 0, int(res["future_idx_av"][0]))

    micro_p = CLEAN_ROOT / "us_sp500_microstructure_pit.parquet"
    if micro_p.exists():
        res = pl.scan_parquet(micro_p).select((pl.col("avail_date") > AUDIT_CUTOFF_DATE).sum().alias("future_av")).collect()
        _assert("us_sp500_microstructure_pit.parquet:no_future_avail_date", int(res["future_av"][0]) == 0, int(res["future_av"][0]))

    us_p = CLEAN_ROOT / "us_sp500_candles_clean.parquet"
    if us_p.exists():
        bad_usd = int(
            pl.scan_parquet(us_p)
            .select((pl.col("currency").fill_null("") != "USD").sum().alias("bad"))
            .collect()["bad"][0]
        )
        _assert("us_sp500_candles_clean.parquet:usd_only", bad_usd == 0, bad_usd)

    com_p = CLEAN_ROOT / "commodities_clean.parquet"
    if com_p.exists():
        bad_ret = int(
            pl.scan_parquet(com_p)
            .select((pl.col("log_ret_1p").is_not_null() & (pl.col("gap_days") > 4)).sum().alias("bad"))
            .collect()["bad"][0]
        )
        _assert("commodities_clean.parquet:no_cross_cadence_ret", bad_ret == 0, bad_ret)

    ksei_p = CLEAN_ROOT / "idx_ksei_pit.parquet"
    if ksei_p.exists():
        bad_idr = int(
            pl.scan_parquet(ksei_p)
            .select((pl.col("currency").fill_null("") != "IDR").sum().alias("bad"))
            .collect()["bad"][0]
        )
        _assert("idx_ksei_pit.parquet:idr_only", bad_idr == 0, bad_idr)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cutoff_date": AUDIT_CUTOFF_STR,
        "valuation_history_banned": True,
        "all_assertions_passed": all(a["passed"] for a in assertions),
        "assertions": assertions,
        "tables": stats,
    }
    CLEAN_ROOT.mkdir(parents=True, exist_ok=True)
    (CLEAN_ROOT / "audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    CLEAN_ROOT.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = {}

    print("[clean] 1/9 Building macro USD/IDR FX...", flush=True)
    fx_df, stats["macro_fx_usdidr_clean.parquet"] = build_fx_usdidr()

    print("[clean] 2/9 Building IDX candles (887 equities)...", flush=True)
    idx_candles_df, stats["idx_candles_clean.parquet"] = build_idx_candles()

    print("[clean] 3/9 Building US S&P 500 + Top IPO + Exited candles...", flush=True)
    us_candles_df, stats["us_sp500_candles_clean.parquet"] = build_us_candles()

    print("[clean] 4/9 Building IDX KSEI PIT ownership...", flush=True)
    stats["idx_ksei_pit.parquet"] = build_idx_ksei_pit()

    print("[clean] 5/9 Building IDX PIT fundamentals...", flush=True)
    stats["idx_fundamentals_pit.parquet"] = _build_fundamentals_market(
        market="IDX",
        tiers=[("idx500", {"in_idx500": True}), ("idx_rest", {"in_idx500": False})],
        candles_df=idx_candles_df,
        fx_df=fx_df,
        out_filename="idx_fundamentals_pit.parquet",
    )
    del idx_candles_df
    gc.collect()

    print("[clean] 6/9 Building US PIT fundamentals...", flush=True)
    us_u = json.loads((UNIVERSE_ROOT / "us_sp500_and_ipo.json").read_text()) if (UNIVERSE_ROOT / "us_sp500_and_ipo.json").exists() else []
    stats["us_sp500_fundamentals_pit.parquet"] = _build_fundamentals_market(
        market="US",
        tiers=[("us_top", {"is_sp500_exited": False}), ("sp500_exited", {"is_sp500_exited": True})],
        candles_df=us_candles_df,
        fx_df=None,
        out_filename="us_sp500_fundamentals_pit.parquet",
    )
    del us_candles_df, us_u
    gc.collect()

    print("[clean] 7/9 Building US microstructure PIT...", flush=True)
    stats["us_sp500_microstructure_pit.parquet"] = build_us_microstructure_pit()

    print("[clean] 8/9 Building ETFs, Risk Factors & US Long History...", flush=True)
    stats.update(build_etf_tables())
    stats["risk_factor_returns_clean.parquet"] = build_risk_factors()
    stats["us_long_history_macro_clean.parquet"] = build_us_long_history_macro()

    print("[clean] 9/9 Building Commodities & PIHPS Food Index...", flush=True)
    stats["commodities_clean.parquet"] = build_commodities()
    stats["pihps_food_index_clean.parquet"] = build_pihps_food_index()

    report = verify_and_audit(stats)
    print(
        f"[clean] DONE | assertions={len(report['assertions'])} passed={report['all_assertions_passed']} "
        f"-> {CLEAN_ROOT / 'audit_report.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
