use std::collections::HashMap;
use std::path::{Path, PathBuf};

use chrono::Utc;
use folium_domain::{Fundamentals, IntradayBar, OhlcvBar};
use rusqlite::{params, Connection, OptionalExtension};

use crate::{StorageError, StorageResult};

pub struct MarketRepo {
    path: PathBuf,
}

impl MarketRepo {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn connect(&self) -> StorageResult<Connection> {
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(&self.path)?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=30000; PRAGMA foreign_keys=ON;",
        )?;
        Ok(conn)
    }

    /// Additive, non-destructive schema migration preserving all existing rows.
    pub fn migrate(&self) -> StorageResult<()> {
        let conn = self.connect()?;
        conn.execute_batch(
            r#"
            CREATE TABLE IF NOT EXISTS prices (
                date       TEXT    NOT NULL,
                ticker     TEXT    NOT NULL,
                open       REAL    NOT NULL CHECK (open > 0),
                high       REAL    NOT NULL CHECK (high > 0),
                low        REAL    NOT NULL CHECK (low > 0),
                close      REAL    NOT NULL CHECK (close > 0),
                volume     INTEGER NOT NULL CHECK (volume >= 0),
                log_return REAL,
                PRIMARY KEY (date, ticker)
            );
            CREATE INDEX IF NOT EXISTS idx_prices_ticker_date ON prices (ticker, date);
            CREATE TABLE IF NOT EXISTS fundamentals (
                ticker         TEXT PRIMARY KEY,
                pe             REAL,
                pb             REAL,
                dividend_yield REAL,
                roe            REAL,
                der            REAL,
                eps            REAL,
                market_cap     REAL,
                sector         TEXT,
                last_updated   TEXT
            );
            CREATE TABLE IF NOT EXISTS intraday_ohlcv (
                timestamp  TEXT    NOT NULL,
                ticker     TEXT    NOT NULL,
                open       REAL    NOT NULL,
                high       REAL    NOT NULL,
                low        REAL    NOT NULL,
                close      REAL    NOT NULL,
                volume     INTEGER NOT NULL,
                PRIMARY KEY (timestamp, ticker)
            );
            CREATE INDEX IF NOT EXISTS idx_intraday_ticker ON intraday_ohlcv (ticker, timestamp);
            "#,
        )?;
        // Add sector column if migrating legacy fundamentals table
        let mut stmt = conn.prepare("PRAGMA table_info(fundamentals)")?;
        let has_sector = stmt
            .query_map([], |row| row.get::<_, String>(1))?
            .filter_map(|r| r.ok())
            .any(|name| name == "sector");
        drop(stmt);
        if !has_sector {
            conn.execute("ALTER TABLE fundamentals ADD COLUMN sector TEXT", [])?;
        }
        Ok(())
    }

    pub fn row_count(&self) -> StorageResult<i64> {
        let conn = self.connect()?;
        let cnt: i64 = conn.query_row("SELECT COUNT(*) FROM prices", [], |r| r.get(0))?;
        Ok(cnt)
    }

    pub fn date_range(&self) -> StorageResult<(Option<String>, Option<String>)> {
        let conn = self.connect()?;
        let pair = conn.query_row("SELECT MIN(date), MAX(date) FROM prices", [], |r| {
            Ok((r.get::<_, Option<String>>(0)?, r.get::<_, Option<String>>(1)?))
        })?;
        Ok(pair)
    }

    pub fn get_available_tickers(&self) -> StorageResult<Vec<String>> {
        let conn = self.connect()?;
        let mut stmt = conn.prepare("SELECT DISTINCT ticker FROM prices ORDER BY ticker")?;
        let rows = stmt
            .query_map([], |r| r.get::<_, String>(0))?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn get_latest_prices(&self) -> StorageResult<HashMap<String, OhlcvBar>> {
        let conn = self.connect()?;
        let mut stmt = conn.prepare(
            r#"
            SELECT p.date, p.ticker, p.open, p.high, p.low, p.close, p.volume, p.log_return
            FROM prices p
            INNER JOIN (
                SELECT ticker, MAX(date) AS max_date
                FROM prices
                WHERE close > 0 AND open > 0 AND high > 0 AND low > 0
                GROUP BY ticker
            ) latest ON p.ticker = latest.ticker AND p.date = latest.max_date
            ORDER BY p.ticker ASC
            "#,
        )?;
        let mut map = HashMap::new();
        let iter = stmt.query_map([], |r| {
            Ok(OhlcvBar {
                date: r.get(0)?,
                ticker: r.get(1)?,
                open: r.get(2)?,
                high: r.get(3)?,
                low: r.get(4)?,
                close: r.get(5)?,
                volume: r.get(6)?,
                log_return: r.get(7)?,
            })
        })?;
        for bar in iter {
            let b = bar?;
            map.insert(b.ticker.clone(), b);
        }
        Ok(map)
    }

    pub fn load_ohlcv(&self, ticker: &str, limit: Option<usize>) -> StorageResult<Vec<OhlcvBar>> {
        let conn = self.connect()?;
        let sql = match limit {
            Some(_) => {
                "SELECT date, ticker, open, high, low, close, volume, log_return
                 FROM (
                   SELECT date, ticker, open, high, low, close, volume, log_return
                   FROM prices
                   WHERE ticker = ?1 AND open > 0 AND high > 0 AND low > 0 AND close > 0 AND high >= low
                   ORDER BY date DESC
                   LIMIT ?2
                 ) sub ORDER BY date ASC"
            }
            None => {
                "SELECT date, ticker, open, high, low, close, volume, log_return
                 FROM prices
                 WHERE ticker = ?1 AND open > 0 AND high > 0 AND low > 0 AND close > 0 AND high >= low
                 ORDER BY date ASC"
            }
        };
        let mut stmt = conn.prepare(sql)?;
        let mapper = |r: &rusqlite::Row<'_>| {
            Ok(OhlcvBar {
                date: r.get(0)?,
                ticker: r.get(1)?,
                open: r.get(2)?,
                high: r.get(3)?,
                low: r.get(4)?,
                close: r.get(5)?,
                volume: r.get(6)?,
                log_return: r.get(7)?,
            })
        };
        let rows = match limit {
            Some(n) => stmt
                .query_map(params![ticker, n.clamp(1, 20_000) as i64], mapper)?
                .collect::<Result<Vec<_>, _>>()?,
            None => stmt
                .query_map(params![ticker], mapper)?
                .collect::<Result<Vec<_>, _>>()?,
        };
        Ok(rows)
    }

    pub fn get_latest_prices_for(
        &self,
        tickers: &[String],
    ) -> StorageResult<HashMap<String, OhlcvBar>> {
        let mut map = HashMap::new();
        if tickers.is_empty() {
            return Ok(map);
        }
        let conn = self.connect()?;
        let mut stmt = conn.prepare(
            "SELECT date, ticker, open, high, low, close, volume, log_return
             FROM prices
             WHERE ticker = ?1 AND close > 0 AND open > 0 AND high > 0 AND low > 0
             ORDER BY date DESC
             LIMIT 1",
        )?;
        for tk in tickers {
            let opt = stmt
                .query_row(params![tk], |r| {
                    Ok(OhlcvBar {
                        date: r.get(0)?,
                        ticker: r.get(1)?,
                        open: r.get(2)?,
                        high: r.get(3)?,
                        low: r.get(4)?,
                        close: r.get(5)?,
                        volume: r.get(6)?,
                        log_return: r.get(7)?,
                    })
                })
                .optional()?;
            if let Some(b) = opt {
                map.insert(b.ticker.clone(), b);
            }
        }
        Ok(map)
    }

    pub fn load_recent_ohlcv_all(
        &self,
        limit_per_ticker: usize,
    ) -> StorageResult<HashMap<String, Vec<OhlcvBar>>> {
        let lim = limit_per_ticker.clamp(1, 5_000) as i64;
        let conn = self.connect()?;
        let tickers: Vec<String> = {
            let mut tstmt = conn.prepare("SELECT DISTINCT ticker FROM prices ORDER BY ticker")?;
            let rows = tstmt
                .query_map([], |r| r.get::<_, String>(0))?
                .collect::<Result<Vec<_>, _>>()?;
            rows
        };
        let mut stmt = conn.prepare(
            "SELECT date, ticker, open, high, low, close, volume, log_return
             FROM prices
             WHERE ticker = ?1 AND open > 0 AND high > 0 AND low > 0 AND close > 0 AND high >= low
             ORDER BY date DESC
             LIMIT ?2",
        )?;
        let mut map: HashMap<String, Vec<OhlcvBar>> = HashMap::with_capacity(tickers.len());
        for tk in tickers {
            let mut bars = stmt
                .query_map(params![&tk, lim], |r| {
                    Ok(OhlcvBar {
                        date: r.get(0)?,
                        ticker: r.get(1)?,
                        open: r.get(2)?,
                        high: r.get(3)?,
                        low: r.get(4)?,
                        close: r.get(5)?,
                        volume: r.get(6)?,
                        log_return: r.get(7)?,
                    })
                })?
                .collect::<Result<Vec<_>, _>>()?;
            if !bars.is_empty() {
                bars.reverse();
                map.insert(tk, bars);
            }
        }
        Ok(map)
    }

    pub fn load_all_ohlcv(&self) -> StorageResult<HashMap<String, Vec<OhlcvBar>>> {
        let conn = self.connect()?;
        let mut stmt = conn.prepare(
            "SELECT date, ticker, open, high, low, close, volume, log_return
             FROM prices
             WHERE open > 0 AND high > 0 AND low > 0 AND close > 0 AND high >= low
             ORDER BY ticker ASC, date ASC",
        )?;
        let mut map: HashMap<String, Vec<OhlcvBar>> = HashMap::new();
        let iter = stmt.query_map([], |r| {
            Ok(OhlcvBar {
                date: r.get(0)?,
                ticker: r.get(1)?,
                open: r.get(2)?,
                high: r.get(3)?,
                low: r.get(4)?,
                close: r.get(5)?,
                volume: r.get(6)?,
                log_return: r.get(7)?,
            })
        })?;
        for bar in iter {
            let b = bar?;
            map.entry(b.ticker.clone()).or_default().push(b);
        }
        Ok(map)
    }

    pub fn load_fundamentals(&self, ticker: &str) -> StorageResult<Option<Fundamentals>> {
        let conn = self.connect()?;
        conn.query_row(
            "SELECT ticker, pe, pb, dividend_yield, roe, der, eps, market_cap, sector, last_updated
             FROM fundamentals WHERE ticker = ?1",
            params![ticker],
            |r| {
                Ok(Fundamentals {
                    ticker: r.get(0)?,
                    pe: r.get(1)?,
                    pb: r.get(2)?,
                    dividend_yield: r.get(3)?,
                    roe: r.get(4)?,
                    der: r.get(5)?,
                    eps: r.get(6)?,
                    market_cap: r.get(7)?,
                    sector: r.get(8)?,
                    last_updated: r.get(9)?,
                })
            },
        )
        .optional()
        .map_err(StorageError::from)
    }

    pub fn load_all_sectors(&self) -> StorageResult<HashMap<String, String>> {
        let conn = self.connect()?;
        let mut stmt = conn.prepare("SELECT ticker, sector FROM fundamentals WHERE sector IS NOT NULL")?;
        let mut map = HashMap::new();
        for row in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
            let (t, s) = row?;
            if !s.trim().is_empty() {
                map.insert(t, s);
            }
        }
        Ok(map)
    }

    pub fn load_intraday(&self, ticker: &str, limit: usize) -> StorageResult<Vec<IntradayBar>> {
        let conn = self.connect()?;
        let mut stmt = conn.prepare(
            "SELECT timestamp, ticker, open, high, low, close, volume
             FROM (
               SELECT timestamp, ticker, open, high, low, close, volume
               FROM intraday_ohlcv WHERE ticker = ?1 ORDER BY timestamp DESC LIMIT ?2
             ) sub ORDER BY timestamp ASC",
        )?;
        let rows = stmt
            .query_map(params![ticker, limit.clamp(1, 5_000) as i64], |r| {
                Ok(IntradayBar {
                    timestamp: r.get(0)?,
                    ticker: r.get(1)?,
                    open: r.get(2)?,
                    high: r.get(3)?,
                    low: r.get(4)?,
                    close: r.get(5)?,
                    volume: r.get(6)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn save_prices(&self, ticker: &str, bars: &[OhlcvBar]) -> StorageResult<usize> {
        if bars.is_empty() {
            return Ok(0);
        }
        let mut sorted = bars.to_vec();
        sorted.sort_by(|a, b| a.date.cmp(&b.date));
        let mut conn = self.connect()?;
        let tx = conn.transaction()?;

        let first_date = &sorted[0].date;
        let mut prev_close: Option<f64> = tx
            .query_row(
                "SELECT close FROM prices WHERE ticker = ?1 AND date < ?2 ORDER BY date DESC LIMIT 1",
                params![ticker, first_date],
                |r| r.get(0),
            )
            .optional()?;

        let mut inserted = 0usize;
        {
            let mut stmt = tx.prepare(
                "INSERT OR REPLACE INTO prices (date, ticker, open, high, low, close, volume, log_return)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            )?;
            for b in &sorted {
                if !(b.open.is_finite()
                    && b.high.is_finite()
                    && b.low.is_finite()
                    && b.close.is_finite()
                    && b.open > 0.0
                    && b.high > 0.0
                    && b.low > 0.0
                    && b.close > 0.0
                    && b.high >= b.low
                    && b.volume >= 0)
                {
                    continue;
                }
                let lr = prev_close.and_then(|pc| {
                    if pc > 0.0 {
                        Some((b.close / pc).ln())
                    } else {
                        None
                    }
                });
                stmt.execute(params![b.date, ticker, b.open, b.high, b.low, b.close, b.volume, lr])?;
                prev_close = Some(b.close);
                inserted += 1;
            }
        }
        tx.commit()?;
        Ok(inserted)
    }

    pub fn seed_sector(&self, ticker: &str, sector: &str) -> StorageResult<()> {
        let conn = self.connect()?;
        conn.execute(
            "INSERT INTO fundamentals (ticker, sector, last_updated) VALUES (?1, ?2, ?3)
             ON CONFLICT(ticker) DO UPDATE SET sector = excluded.sector",
            params![ticker, sector, Utc::now().to_rfc3339()],
        )?;
        Ok(())
    }
}
