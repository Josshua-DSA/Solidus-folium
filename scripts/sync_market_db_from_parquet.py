#!/usr/bin/env python3
"""Backfill data/ihsg_trading.db prices and missing sectors from clean parquet and snapshot DB."""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl

REQUIRED_PARQUET_COLUMNS = (
    "symbol",
    "date",
    "open_adj",
    "high_adj",
    "low_adj",
    "close_adj",
    "volume",
    "in_idx500",
    "log_return",
)

UPSERT_BATCH_SIZE = 50_000


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upsert IDX500 adjusted daily bars from clean parquet into SQLite market DB."
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        default=Path("data/eulerpool/clean_parquet/idx_candles_clean.parquet"),
        help="Input clean candles parquet path.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("data/ihsg_trading.db"),
        help="Target SQLite market database path.",
    )
    parser.add_argument(
        "--snapshot-db",
        type=Path,
        default=Path("data/folium_snapshot.db"),
        help="Optional snapshot SQLite database path for sector backfill.",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default="2015-01-01",
        help="Inclusive ISO start date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        default=False,
        help="Skip creating <db>.bak before modifying an existing database.",
    )
    return parser.parse_args(argv)


def _date_expr(dtype: pl.DataType) -> pl.Expr:
    """Return a Polars 2.x safe expression producing pl.Date."""
    if dtype == pl.Date:
        return pl.col("date")
    if isinstance(dtype, pl.Datetime):
        return pl.col("date").dt.date()
    if dtype == pl.String or isinstance(dtype, (pl.Categorical, pl.Enum)):
        return pl.col("date").cast(pl.String).str.slice(0, 10).str.to_date("%Y-%m-%d", strict=True)
    raise ValueError(f"Unsupported date column dtype: {dtype}")


def load_filtered_bars(parquet_path: Path, start_date: date) -> pl.DataFrame:
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

    lf = pl.scan_parquet(parquet_path)
    schema = lf.collect_schema()
    missing = [col for col in REQUIRED_PARQUET_COLUMNS if col not in schema]
    if missing:
        raise ValueError(f"Parquet missing required columns: {missing}")

    date_col = _date_expr(schema["date"])
    open_col = pl.col("open_adj").cast(pl.Float64)
    high_col = pl.col("high_adj").cast(pl.Float64)
    low_col = pl.col("low_adj").cast(pl.Float64)
    close_col = pl.col("close_adj").cast(pl.Float64)
    vol_col = pl.col("volume").cast(pl.Float64)
    lr_col = pl.col("log_return").cast(pl.Float64)

    return (
        lf.select(
            pl.col("symbol").cast(pl.String).alias("symbol"),
            date_col.alias("date"),
            open_col.alias("open_adj"),
            high_col.alias("high_adj"),
            low_col.alias("low_adj"),
            close_col.alias("close_adj"),
            vol_col.alias("volume"),
            pl.col("in_idx500").cast(pl.Boolean).alias("in_idx500"),
            lr_col.alias("log_return"),
        )
        .filter(
            pl.col("symbol").is_not_null()
            & (pl.col("symbol") != "")
            & pl.col("date").is_not_null()
            & pl.col("in_idx500").fill_null(False)
            & (pl.col("date") >= pl.lit(start_date, dtype=pl.Date))
            & pl.col("open_adj").is_finite()
            & pl.col("high_adj").is_finite()
            & pl.col("low_adj").is_finite()
            & pl.col("close_adj").is_finite()
            & pl.col("volume").is_finite()
            & (pl.col("open_adj") > 0.0)
            & (pl.col("low_adj") > 0.0)
            & (pl.col("high_adj") >= pl.col("low_adj"))
            & (pl.col("close_adj") > 0.0)
            & (pl.col("volume") >= 0.0)
        )
        .sort(["date", "symbol"])
        .select(
            pl.col("date").dt.to_string("%Y-%m-%d").alias("date_iso"),
            pl.col("symbol"),
            pl.col("open_adj"),
            pl.col("high_adj"),
            pl.col("low_adj"),
            pl.col("close_adj"),
            pl.col("volume"),
            pl.when(pl.col("log_return").is_finite())
            .then(pl.col("log_return"))
            .otherwise(None)
            .alias("log_return"),
        )
        .collect()
    )


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS prices (
            date       TEXT    NOT NULL,
            ticker     TEXT    NOT NULL,
            open       REAL,
            high       REAL,
            low        REAL,
            close      REAL,
            volume     INTEGER,
            log_return REAL,
            PRIMARY KEY (date, ticker)
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_prices_ticker_date ON prices (ticker, date)")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS fundamentals (
            ticker         TEXT    PRIMARY KEY,
            pe             REAL,
            pb             REAL,
            dividend_yield REAL,
            roe            REAL,
            der            REAL,
            eps            REAL,
            market_cap     REAL,
            last_updated   TEXT,
            sector         TEXT
        )
        """
    )


def query_price_stats(conn: sqlite3.Connection) -> dict[str, Any]:
    rows, tickers, min_date, max_date = conn.execute(
        "SELECT COUNT(*), COUNT(DISTINCT ticker), MIN(date), MAX(date) FROM prices"
    ).fetchone()
    return {
        "rows": int(rows),
        "tickers": int(tickers),
        "min_date": min_date,
        "max_date": max_date,
    }


def load_snapshot_sectors(snapshot_db_path: Path) -> list[tuple[str, str, str]]:
    if not snapshot_db_path.exists():
        return []

    uri = f"{snapshot_db_path.resolve().as_uri()}?mode=ro"
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with sqlite3.connect(uri, uri=True) as sconn:
        cols = [row[1] for row in sconn.execute("PRAGMA table_info(screener_pit_latest)").fetchall()]
        if "symbol" not in cols or "sector" not in cols:
            return []

        if "price_date" in cols:
            query = """
                SELECT symbol, sector, price_date
                FROM screener_pit_latest
                WHERE symbol IS NOT NULL AND TRIM(symbol) != ''
                  AND sector IS NOT NULL AND TRIM(sector) != ''
            """
            rows = sconn.execute(query).fetchall()
            return [
                (str(symbol).strip(), str(sector).strip(), str(price_date).strip() if price_date else now_iso)
                for symbol, sector, price_date in rows
            ]

        query = """
            SELECT symbol, sector
            FROM screener_pit_latest
            WHERE symbol IS NOT NULL AND TRIM(symbol) != ''
              AND sector IS NOT NULL AND TRIM(sector) != ''
        """
        rows = sconn.execute(query).fetchall()
        return [(str(symbol).strip(), str(sector).strip(), now_iso) for symbol, sector in rows]


def _iter_price_tuples(df: pl.DataFrame):
    for row in df.iter_rows():
        date_iso, symbol, open_adj, high_adj, low_adj, close_adj, volume, log_return = row
        yield (
            date_iso,
            symbol,
            float(open_adj),
            float(high_adj),
            float(low_adj),
            float(close_adj),
            int(round(volume)),
            None if log_return is None else float(log_return),
        )


def sync_market_db(
    parquet_path: Path,
    db_path: Path,
    snapshot_db_path: Path,
    start_date_str: str = "2015-01-01",
    no_backup: bool = False,
) -> dict[str, Any]:
    start_date = date.fromisoformat(start_date_str)
    bars_df = load_filtered_bars(parquet_path, start_date)
    sector_rows = load_snapshot_sectors(snapshot_db_path)

    backup_path: Path | None = None
    if not no_backup and db_path.exists():
        backup_path = Path(f"{db_path}.bak")
        shutil.copy2(db_path, backup_path)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=30000;")

        ensure_schema(conn)
        before = query_price_stats(conn)

        upserted_rows = 0
        sectors_updated = 0
        conn.execute("BEGIN")
        try:
            batch: list[tuple[Any, ...]] = []
            insert_sql = """
                INSERT OR REPLACE INTO prices (date, ticker, open, high, low, close, volume, log_return)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """
            for item in _iter_price_tuples(bars_df):
                batch.append(item)
                if len(batch) >= UPSERT_BATCH_SIZE:
                    conn.executemany(insert_sql, batch)
                    upserted_rows += len(batch)
                    batch.clear()
            if batch:
                conn.executemany(insert_sql, batch)
                upserted_rows += len(batch)
                batch.clear()

            if sector_rows:
                before_sectors = conn.execute("SELECT COUNT(sector) FROM fundamentals").fetchone()[0]
                conn.executemany(
                    """
                    INSERT INTO fundamentals (ticker, sector, last_updated)
                    VALUES (?, ?, ?)
                    ON CONFLICT(ticker) DO UPDATE SET
                        sector = COALESCE(fundamentals.sector, excluded.sector)
                    WHERE fundamentals.sector IS NULL
                    """,
                    sector_rows,
                )
                after_sectors = conn.execute("SELECT COUNT(sector) FROM fundamentals").fetchone()[0]
                sectors_updated = int(after_sectors - before_sectors)

            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

        after = query_price_stats(conn)
        integrity_row = conn.execute("PRAGMA integrity_check").fetchone()
        integrity = integrity_row[0] if integrity_row else "unknown"
        if integrity_row != ("ok",):
            raise RuntimeError(f"SQLite integrity check failed: {integrity_row}")
    finally:
        conn.close()

    return {
        "before": before,
        "after": after,
        "upserted_rows": upserted_rows,
        "sectors_updated": sectors_updated,
        "backup_path": str(backup_path) if backup_path is not None else None,
        "integrity": integrity,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = sync_market_db(
        parquet_path=args.parquet,
        db_path=args.db,
        snapshot_db_path=args.snapshot_db,
        start_date_str=args.start_date,
        no_backup=args.no_backup,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
