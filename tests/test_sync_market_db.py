from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import polars as pl

from scripts.sync_market_db_from_parquet import main, sync_market_db


def _write_sample_parquet(path: Path, dates_as_string: bool = False) -> None:
    rows = {
        "symbol": [
            "BBCA.JK",
            "BBCA.JK",
            "TLKM.JK",
            "BAD1.JK",
            "BAD2.JK",
            "BAD3.JK",
            "BAD4.JK",
            "NON500.JK",
            "OLD.JK",
        ],
        "date": [
            "2024-01-02",
            "2024-01-03",
            "2024-01-02",
            "2024-01-02",
            "2024-01-02",
            "2024-01-02",
            "2024-01-02",
            "2024-01-02",
            "2014-12-30",
        ],
        "open_adj": [9000.0, 9100.0, 3900.0, 100.0, 100.0, float("nan"), 100.0, 500.0, 1000.0],
        "high_adj": [9200.0, 9300.0, 4000.0, 110.0, 90.0, 110.0, 110.0, 520.0, 1050.0],
        "low_adj": [8950.0, 9050.0, 3850.0, 95.0, 100.0, 95.0, 95.0, 490.0, 980.0],
        "close_adj": [9100.0, 9200.0, 3950.0, 0.0, 95.0, 105.0, 105.0, 510.0, 1020.0],
        "volume": [1000000.0, 1200000.6, 500000.0, 1000.0, 1000.0, 1000.0, -5.0, 2000.0, 3000.0],
        "in_idx500": [True, True, True, True, True, True, True, False, True],
        "log_return": [None, 0.010929, float("inf"), 0.0, 0.0, 0.0, 0.0, 0.01, 0.0],
    }
    df = pl.DataFrame(rows)
    if not dates_as_string:
        df = df.with_columns(pl.col("date").str.to_date("%Y-%m-%d", strict=True))
    df.write_parquet(path)


def _write_mock_snapshot(path: Path) -> None:
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            """
            CREATE TABLE screener_pit_latest (
                symbol TEXT PRIMARY KEY,
                sector TEXT,
                price_date TEXT
            )
            """
        )
        conn.executemany(
            "INSERT INTO screener_pit_latest (symbol, sector, price_date) VALUES (?, ?, ?)",
            [
                ("BBCA.JK", "BANK", "2024-01-03"),
                ("TLKM.JK", "TELECOMMUNICATION", "2024-01-03"),
                ("NULLSEC.JK", None, "2024-01-03"),
                ("EMPTYSEC.JK", "   ", "2024-01-03"),
                ("ASII.JK", "AUTOMOTIVE", "2024-01-03"),
            ],
        )
        conn.commit()
    finally:
        conn.close()


def _seed_existing_db(path: Path) -> None:
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            """
            CREATE TABLE prices (
                date TEXT NOT NULL,
                ticker TEXT NOT NULL,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume INTEGER,
                log_return REAL,
                PRIMARY KEY (date, ticker)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE fundamentals (
                ticker TEXT PRIMARY KEY,
                sector TEXT,
                last_updated TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO fundamentals (ticker, sector, last_updated) VALUES (?, ?, ?)",
            ("BBCA.JK", "EXISTING_BANK", "2020-01-01"),
        )
        conn.execute(
            "INSERT INTO fundamentals (ticker, sector, last_updated) VALUES (?, ?, ?)",
            ("TLKM.JK", None, "2020-01-01"),
        )
        conn.commit()
    finally:
        conn.close()


def test_sync_filters_invalid_rows_and_backfills_sectors_with_backup(tmp_path: Path) -> None:
    parquet_path = tmp_path / "candles.parquet"
    db_path = tmp_path / "market.db"
    snapshot_path = tmp_path / "snapshot.db"

    _write_sample_parquet(parquet_path, dates_as_string=True)
    _write_mock_snapshot(snapshot_path)
    _seed_existing_db(db_path)

    summary = sync_market_db(
        parquet_path=parquet_path,
        db_path=db_path,
        snapshot_db_path=snapshot_path,
        start_date_str="2015-01-01",
    )

    backup_path = Path(f"{db_path}.bak")
    assert backup_path.exists()
    assert summary["backup_path"] == str(backup_path)
    assert summary["before"]["rows"] == 0
    assert summary["after"]["rows"] == 3
    assert summary["after"]["tickers"] == 2
    assert summary["after"]["min_date"] == "2024-01-02"
    assert summary["after"]["max_date"] == "2024-01-03"
    assert summary["upserted_rows"] == 3
    assert summary["sectors_updated"] == 2
    assert summary["integrity"] == "ok"

    conn = sqlite3.connect(str(db_path))
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        prices = conn.execute(
            "SELECT date, ticker, volume, log_return FROM prices ORDER BY date, ticker"
        ).fetchall()
        assert prices == [
            ("2024-01-02", "BBCA.JK", 1000000, None),
            ("2024-01-02", "TLKM.JK", 500000, None),
            ("2024-01-03", "BBCA.JK", 1200001, 0.010929),
        ]

        fundamentals = dict(
            conn.execute("SELECT ticker, sector FROM fundamentals ORDER BY ticker").fetchall()
        )
        assert fundamentals == {
            "ASII.JK": "AUTOMOTIVE",
            "BBCA.JK": "EXISTING_BANK",
            "TLKM.JK": "TELECOMMUNICATION",
        }
        bbca_updated = conn.execute(
            "SELECT last_updated FROM fundamentals WHERE ticker = 'BBCA.JK'"
        ).fetchone()[0]
        assert bbca_updated == "2020-01-01"
    finally:
        conn.close()


def test_sync_is_idempotent_and_cli_works(tmp_path: Path, capsys) -> None:
    parquet_path = tmp_path / "candles.parquet"
    db_path = tmp_path / "market.db"
    snapshot_path = tmp_path / "missing_snapshot.db"

    _write_sample_parquet(parquet_path, dates_as_string=False)

    assert (
        main(
            [
                "--parquet",
                str(parquet_path),
                "--db",
                str(db_path),
                "--snapshot-db",
                str(snapshot_path),
                "--start-date",
                "2015-01-01",
                "--no-backup",
            ]
        )
        == 0
    )
    first = json.loads(capsys.readouterr().out)
    assert first["backup_path"] is None
    assert first["after"]["rows"] == 3
    assert first["sectors_updated"] == 0
    assert first["integrity"] == "ok"
    assert not Path(f"{db_path}.bak").exists()

    assert (
        main(
            [
                "--parquet",
                str(parquet_path),
                "--db",
                str(db_path),
                "--snapshot-db",
                str(snapshot_path),
                "--start-date",
                "2015-01-01",
            ]
        )
        == 0
    )
    second = json.loads(capsys.readouterr().out)
    assert second["backup_path"] == str(Path(f"{db_path}.bak"))
    assert Path(f"{db_path}.bak").exists()
    assert second["before"] == second["after"]
    assert second["after"]["rows"] == 3
    assert second["integrity"] == "ok"
