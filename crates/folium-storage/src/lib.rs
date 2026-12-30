use std::collections::HashMap;
use std::path::{Path, PathBuf};

use chrono::Utc;
use folium_domain::{
    Account, FillRecord, Fundamentals, IntradayBar, KseiFlowDelta, LedgerEntry, MacroRegimeRow,
    ModelTrack, ModelVersion, OhlcvBar, ScreenerPitRow, Side, SnapshotMeta,
};
use rusqlite::{params, Connection, OpenFlags, OptionalExtension};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use uuid::Uuid;

#[derive(Debug, Error)]
pub enum StorageError {
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("domain error: {0}")]
    Domain(#[from] folium_domain::DomainError),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("conflict: {0}")]
    Conflict(String),
}

pub type StorageResult<T> = Result<T, StorageError>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResearchSignalRow {
    pub model_id: String,
    pub date: String,
    pub ticker: String,
    pub fold_id: i64,
    pub p_loss: f64,
    pub p_neutral: f64,
    pub p_profit: f64,
    pub alpha_z: Option<f64>,
    pub confidence_1_5: Option<i64>,
    pub top_drivers: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiskAuditEvent {
    pub id: i64,
    pub account_id: String,
    pub event_type: String,
    pub severity: String,
    pub ticker: Option<String>,
    pub metric_value: Option<f64>,
    pub threshold: Option<f64>,
    pub details_json: String,
    pub created_at: String,
}

const STATE_SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS schema_migrations (
    version    INTEGER PRIMARY KEY,
    name       TEXT NOT NULL,
    checksum   TEXT NOT NULL,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_version_seq (
    model_type TEXT PRIMARY KEY,
    next_num   INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS model_versions (
    version_id          TEXT PRIMARY KEY,
    model_type          TEXT NOT NULL CHECK (model_type IN ('xgboost', 'lightgbm', 'ensemble', 'autoencoder', 'neural')),
    version_num         INTEGER NOT NULL,
    track               TEXT NOT NULL DEFAULT 'production'
                        CHECK (track IN ('production', 'research')),
    stage               TEXT NOT NULL DEFAULT 'staging'
                        CHECK (stage IN ('staging', 'production', 'archived', 'rejected')),
    runtime_format      TEXT NOT NULL DEFAULT 'onnx' CHECK (runtime_format IN ('onnx', 'pkl_legacy')),
    opset_version       INTEGER NOT NULL,
    bundle_dir          TEXT NOT NULL,
    manifest_sha256     TEXT NOT NULL,
    artifact_sha256     TEXT NOT NULL,
    feature_schema_hash TEXT NOT NULL,
    created_at          TEXT NOT NULL,
    promoted_at         TEXT,
    oos_f1_macro        REAL,
    oos_auc_ovr         REAL,
    oos_log_loss        REAL,
    description         TEXT NOT NULL DEFAULT '',
    metrics_json        TEXT NOT NULL DEFAULT '{}',
    config_json         TEXT NOT NULL DEFAULT '{}',
    tags_json           TEXT NOT NULL DEFAULT '[]',
    UNIQUE (model_type, version_num)
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_production_per_type
    ON model_versions (model_type) WHERE stage = 'production';
CREATE INDEX IF NOT EXISTS idx_model_type_stage
    ON model_versions (model_type, stage, created_at DESC);

CREATE TABLE IF NOT EXISTS promotion_audit_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    version_id TEXT NOT NULL REFERENCES model_versions(version_id),
    from_stage TEXT,
    to_stage   TEXT NOT NULL,
    actor      TEXT NOT NULL,
    reason     TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS accounts (
    account_id       TEXT PRIMARY KEY,
    name             TEXT NOT NULL,
    mode             TEXT NOT NULL CHECK (mode IN ('PAPER', 'LIVE')),
    currency         TEXT NOT NULL DEFAULT 'IDR',
    initial_cash_sen INTEGER NOT NULL CHECK (initial_cash_sen >= 0),
    created_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    order_id            TEXT PRIMARY KEY,
    idempotency_key     TEXT NOT NULL UNIQUE,
    account_id          TEXT NOT NULL REFERENCES accounts(account_id),
    ticker              TEXT NOT NULL CHECK (length(trim(ticker)) > 0),
    side                TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
    order_type          TEXT NOT NULL DEFAULT 'MARKET' CHECK (order_type IN ('MARKET', 'LIMIT')),
    quantity_shares     INTEGER NOT NULL CHECK (quantity_shares > 0 AND quantity_shares % 100 = 0),
    requested_price_sen INTEGER NOT NULL CHECK (requested_price_sen > 0),
    price_source        TEXT NOT NULL,
    price_timestamp     TEXT NOT NULL,
    status              TEXT NOT NULL CHECK (status IN ('PENDING', 'FILLED', 'REJECTED', 'CANCELLED')),
    reject_reason       TEXT,
    strategy_id         TEXT,
    model_version_id    TEXT REFERENCES model_versions(version_id),
    created_at          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_orders_account_time ON orders (account_id, created_at DESC);

CREATE TABLE IF NOT EXISTS fills (
    fill_id             TEXT PRIMARY KEY,
    order_id            TEXT NOT NULL UNIQUE REFERENCES orders(order_id),
    account_id          TEXT NOT NULL REFERENCES accounts(account_id),
    ticker              TEXT NOT NULL,
    side                TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
    quantity_shares     INTEGER NOT NULL CHECK (quantity_shares > 0 AND quantity_shares % 100 = 0),
    execution_price_sen INTEGER NOT NULL CHECK (execution_price_sen > 0),
    commission_sen      INTEGER NOT NULL CHECK (commission_sen >= 0),
    tax_sen             INTEGER NOT NULL DEFAULT 0 CHECK (tax_sen >= 0),
    levy_sen            INTEGER NOT NULL DEFAULT 0 CHECK (levy_sen >= 0),
    slippage_sen        INTEGER NOT NULL DEFAULT 0 CHECK (slippage_sen >= 0),
    executed_at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_fills_account_time ON fills (account_id, executed_at DESC);

CREATE TABLE IF NOT EXISTS ledger_entries (
    seq            INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_id       TEXT NOT NULL UNIQUE,
    account_id     TEXT NOT NULL REFERENCES accounts(account_id),
    fill_id        TEXT REFERENCES fills(fill_id),
    entry_type     TEXT NOT NULL CHECK (entry_type IN (
                       'DEPOSIT', 'WITHDRAWAL', 'POSITION_SEED',
                       'BUY_NOTIONAL', 'SELL_PROCEEDS',
                       'COMMISSION', 'TAX', 'LEVY', 'ADJUSTMENT'
                   )),
    ticker         TEXT,
    shares_delta   INTEGER NOT NULL DEFAULT 0,
    cash_delta_sen INTEGER NOT NULL DEFAULT 0,
    unit_price_sen INTEGER,
    notes          TEXT NOT NULL DEFAULT '',
    created_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ledger_account_seq ON ledger_entries (account_id, seq);

CREATE TABLE IF NOT EXISTS nav_snapshots (
    account_id          TEXT NOT NULL REFERENCES accounts(account_id),
    date                TEXT NOT NULL,
    cash_sen            INTEGER NOT NULL,
    market_value_sen    INTEGER NOT NULL,
    nav_sen             INTEGER NOT NULL,
    high_water_mark_sen INTEGER NOT NULL,
    PRIMARY KEY (account_id, date)
);

CREATE TRIGGER IF NOT EXISTS trg_ledger_no_update BEFORE UPDATE ON ledger_entries
BEGIN SELECT RAISE(ABORT, 'ledger_entries is append-only'); END;
CREATE TRIGGER IF NOT EXISTS trg_ledger_no_delete BEFORE DELETE ON ledger_entries
BEGIN SELECT RAISE(ABORT, 'ledger_entries is append-only'); END;
CREATE TRIGGER IF NOT EXISTS trg_fills_no_update BEFORE UPDATE ON fills
BEGIN SELECT RAISE(ABORT, 'fills is append-only'); END;
CREATE TRIGGER IF NOT EXISTS trg_fills_no_delete BEFORE DELETE ON fills
BEGIN SELECT RAISE(ABORT, 'fills is append-only'); END;

CREATE TABLE IF NOT EXISTS risk_audit_log (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id   TEXT NOT NULL REFERENCES accounts(account_id),
    event_type   TEXT NOT NULL,
    severity     TEXT NOT NULL CHECK (severity IN ('INFO', 'WARNING', 'CRITICAL')),
    ticker       TEXT,
    metric_value REAL,
    threshold    REAL,
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at   TEXT NOT NULL
);
"#;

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
                .query_map(params![ticker, n as i64], mapper)?
                .collect::<Result<Vec<_>, _>>()?,
            None => stmt
                .query_map(params![ticker], mapper)?
                .collect::<Result<Vec<_>, _>>()?,
        };
        Ok(rows)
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
            .query_map(params![ticker, limit as i64], |r| {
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

    pub fn recent_risk_events(
        &self,
        account_id: &str,
        limit: usize,
    ) -> StorageResult<Vec<RiskAuditEvent>> {
        let conn = self.connect()?;
        let mut stmt = conn.prepare(
            "SELECT id, account_id, event_type, severity, ticker, metric_value, threshold, details_json, created_at
             FROM risk_audit_log
             WHERE account_id = ?1
             ORDER BY id DESC
             LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![account_id, limit.clamp(1, 500) as i64], |r| {
                Ok(RiskAuditEvent {
                    id: r.get(0)?,
                    account_id: r.get(1)?,
                    event_type: r.get(2)?,
                    severity: r.get(3)?,
                    ticker: r.get(4)?,
                    metric_value: r.get(5)?,
                    threshold: r.get(6)?,
                    details_json: r.get(7)?,
                    created_at: r.get(8)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }
}

pub struct StateRepo {
    path: PathBuf,
}

impl StateRepo {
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
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA busy_timeout=30000; PRAGMA foreign_keys=ON;",
        )?;
        Ok(conn)
    }

    pub fn migrate(&self) -> StorageResult<()> {
        let mut conn = self.connect()?;
        conn.execute_batch(STATE_SCHEMA_SQL)?;
        // Ensure track column exists if DB was created before Wave 1 integration
        let mut stmt = conn.prepare("PRAGMA table_info(model_versions)")?;
        let has_track = stmt
            .query_map([], |row| row.get::<_, String>(1))?
            .filter_map(|r| r.ok())
            .any(|name| name == "track");
        drop(stmt);
        if !has_track {
            conn.execute(
                "ALTER TABLE model_versions ADD COLUMN track TEXT NOT NULL DEFAULT 'production' CHECK (track IN ('production', 'research'))",
                [],
            )?;
        }
        // Rebuild model_versions idempotently if CHECK constraint predates 'neural'.
        let ddl: Option<String> = conn
            .query_row(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='model_versions'",
                [],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(sql) = ddl {
            if !sql.contains("'neural'") {
                conn.execute_batch("PRAGMA foreign_keys = OFF;")?;
                let rebuild_res = (|| -> StorageResult<()> {
                    let tx = conn
                        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
                    tx.execute_batch(
                        "CREATE TABLE model_versions_new (
                            version_id          TEXT PRIMARY KEY,
                            model_type          TEXT NOT NULL CHECK (model_type IN ('xgboost', 'lightgbm', 'ensemble', 'autoencoder', 'neural')),
                            version_num         INTEGER NOT NULL,
                            track               TEXT NOT NULL DEFAULT 'production'
                                                CHECK (track IN ('production', 'research')),
                            stage               TEXT NOT NULL DEFAULT 'staging'
                                                CHECK (stage IN ('staging', 'production', 'archived', 'rejected')),
                            runtime_format      TEXT NOT NULL DEFAULT 'onnx' CHECK (runtime_format IN ('onnx', 'pkl_legacy')),
                            opset_version       INTEGER NOT NULL,
                            bundle_dir          TEXT NOT NULL,
                            manifest_sha256     TEXT NOT NULL,
                            artifact_sha256     TEXT NOT NULL,
                            feature_schema_hash TEXT NOT NULL,
                            created_at          TEXT NOT NULL,
                            promoted_at         TEXT,
                            oos_f1_macro        REAL,
                            oos_auc_ovr         REAL,
                            oos_log_loss        REAL,
                            description         TEXT NOT NULL DEFAULT '',
                            metrics_json        TEXT NOT NULL DEFAULT '{}',
                            config_json         TEXT NOT NULL DEFAULT '{}',
                            tags_json           TEXT NOT NULL DEFAULT '[]',
                            UNIQUE (model_type, version_num)
                        );
                        INSERT INTO model_versions_new (
                            version_id, model_type, version_num, track, stage, runtime_format,
                            opset_version, bundle_dir, manifest_sha256, artifact_sha256,
                            feature_schema_hash, created_at, promoted_at, oos_f1_macro,
                            oos_auc_ovr, oos_log_loss, description, metrics_json, config_json, tags_json
                        )
                        SELECT
                            version_id, model_type, version_num, track, stage, runtime_format,
                            opset_version, bundle_dir, manifest_sha256, artifact_sha256,
                            feature_schema_hash, created_at, promoted_at, oos_f1_macro,
                            oos_auc_ovr, oos_log_loss, description, metrics_json, config_json, tags_json
                        FROM model_versions;
                        DROP TABLE model_versions;
                        ALTER TABLE model_versions_new RENAME TO model_versions;
                        CREATE UNIQUE INDEX IF NOT EXISTS uq_production_per_type
                            ON model_versions (model_type) WHERE stage = 'production';
                        CREATE INDEX IF NOT EXISTS idx_model_type_stage
                            ON model_versions (model_type, stage, created_at DESC);",
                    )?;
                    tx.commit()?;
                    Ok(())
                })();
                let _ = conn.execute_batch("PRAGMA foreign_keys = ON;");
                rebuild_res?;
                let fk_violation: Option<String> = conn
                    .query_row("PRAGMA foreign_key_check", [], |r| r.get(0))
                    .optional()?;
                if let Some(tbl) = fk_violation {
                    return Err(StorageError::Conflict(format!(
                        "foreign key violation after model_versions migration in table {tbl}"
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn ensure_default_account(&self, initial_cash_sen: i64) -> StorageResult<Account> {
        let mut conn = self.connect()?;
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let now = Utc::now().to_rfc3339();
        let inserted = tx.execute(
            "INSERT OR IGNORE INTO accounts (account_id, name, mode, currency, initial_cash_sen, created_at)
             VALUES ('paper_default', 'Folium Paper Account', 'PAPER', 'IDR', ?1, ?2)",
            params![initial_cash_sen, now],
        )?;
        if inserted > 0 {
            tx.execute(
                "INSERT INTO ledger_entries (entry_id, account_id, entry_type, shares_delta, cash_delta_sen, notes, created_at)
                 VALUES (?1, 'paper_default', 'DEPOSIT', 0, ?2, 'Initial paper RDN deposit', ?3)",
                params![Uuid::now_v7().to_string(), initial_cash_sen, now],
            )?;
        }
        let acc = tx.query_row(
            "SELECT account_id, name, mode, currency, initial_cash_sen, created_at FROM accounts WHERE account_id = 'paper_default'",
            [],
            |r| {
                Ok(Account {
                    account_id: r.get(0)?,
                    name: r.get(1)?,
                    mode: r.get(2)?,
                    currency: r.get(3)?,
                    initial_cash_sen: r.get(4)?,
                    created_at: r.get(5)?,
                })
            },
        )?;
        tx.commit()?;
        Ok(acc)
    }

    pub fn load_ledger_entries(&self, account_id: &str) -> StorageResult<Vec<LedgerEntry>> {
        let conn = self.connect()?;
        let mut stmt = conn.prepare(
            "SELECT seq, entry_id, account_id, fill_id, entry_type, ticker, shares_delta, cash_delta_sen, unit_price_sen, notes, created_at
             FROM ledger_entries WHERE account_id = ?1 ORDER BY seq ASC",
        )?;
        let rows = stmt
            .query_map(params![account_id], |r| {
                Ok(LedgerEntry {
                    seq: r.get(0)?,
                    entry_id: r.get(1)?,
                    account_id: r.get(2)?,
                    fill_id: r.get(3)?,
                    entry_type: r.get(4)?,
                    ticker: r.get(5)?,
                    shares_delta: r.get(6)?,
                    cash_delta_sen: r.get(7)?,
                    unit_price_sen: r.get(8)?,
                    notes: r.get(9)?,
                    created_at: r.get(10)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn list_fills(&self, account_id: &str, limit: usize) -> StorageResult<Vec<FillRecord>> {
        let conn = self.connect()?;
        let mut stmt = conn.prepare(
            "SELECT fill_id, order_id, account_id, ticker, side, quantity_shares, execution_price_sen, commission_sen, tax_sen, levy_sen, slippage_sen, executed_at
             FROM fills WHERE account_id = ?1 ORDER BY executed_at DESC LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![account_id, limit as i64], |r| {
                let side_s: String = r.get(4)?;
                Ok(FillRecord {
                    fill_id: r.get(0)?,
                    order_id: r.get(1)?,
                    account_id: r.get(2)?,
                    ticker: r.get(3)?,
                    side: Side::parse(&side_s).unwrap_or(Side::Buy),
                    quantity_shares: r.get(5)?,
                    execution_price_sen: r.get(6)?,
                    commission_sen: r.get(7)?,
                    tax_sen: r.get(8)?,
                    levy_sen: r.get(9)?,
                    slippage_sen: r.get(10)?,
                    executed_at: r.get(11)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn commit_filled_order(
        &self,
        idempotency_key: &str,
        account_id: &str,
        ticker: &str,
        side: Side,
        order_type: &str,
        quantity_shares: i64,
        requested_price_sen: i64,
        price_source: &str,
        price_timestamp: &str,
        strategy_id: Option<&str>,
        model_version_id: Option<&str>,
        execution_price_sen: i64,
        commission_sen: i64,
        tax_sen: i64,
        levy_sen: i64,
        slippage_sen: i64,
    ) -> StorageResult<FillRecord> {
        let mut conn = self.connect()?;
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;

        // Idempotency guard
        let dup: Option<String> = tx
            .query_row(
                "SELECT order_id FROM orders WHERE idempotency_key = ?1",
                params![idempotency_key],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(oid) = dup {
            return Err(StorageError::Conflict(format!("duplicate idempotency_key for order {oid}")));
        }

        // Fail-closed check if order specifies a model_version_id
        if let Some(mid) = model_version_id {
            let track_opt: Option<String> = tx
                .query_row(
                    "SELECT track FROM model_versions WHERE version_id = ?1",
                    params![mid],
                    |r| r.get(0),
                )
                .optional()?;
            if let Some(t) = track_opt {
                if t != "production" {
                    return Err(StorageError::Domain(
                        folium_domain::DomainError::ResearchTrackBlocked(mid.to_string()),
                    ));
                }
            }
        }

        let now = Utc::now().to_rfc3339();
        let order_id = Uuid::now_v7().to_string();
        let fill_id = Uuid::now_v7().to_string();

        tx.execute(
            "INSERT INTO orders (
                order_id, idempotency_key, account_id, ticker, side, order_type,
                quantity_shares, requested_price_sen, price_source, price_timestamp,
                status, strategy_id, model_version_id, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, 'FILLED', ?11, ?12, ?13)",
            params![
                order_id,
                idempotency_key,
                account_id,
                ticker,
                side.as_str(),
                order_type,
                quantity_shares,
                requested_price_sen,
                price_source,
                price_timestamp,
                strategy_id,
                model_version_id,
                now
            ],
        )?;

        tx.execute(
            "INSERT INTO fills (
                fill_id, order_id, account_id, ticker, side, quantity_shares,
                execution_price_sen, commission_sen, tax_sen, levy_sen, slippage_sen, executed_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            params![
                fill_id,
                order_id,
                account_id,
                ticker,
                side.as_str(),
                quantity_shares,
                execution_price_sen,
                commission_sen,
                tax_sen,
                levy_sen,
                slippage_sen,
                now
            ],
        )?;

        let notional_sen = execution_price_sen * quantity_shares;
        match side {
            Side::Buy => {
                tx.execute(
                    "INSERT INTO ledger_entries (entry_id, account_id, fill_id, entry_type, ticker, shares_delta, cash_delta_sen, unit_price_sen, notes, created_at)
                     VALUES (?1, ?2, ?3, 'BUY_NOTIONAL', ?4, ?5, ?6, ?7, 'BUY fill', ?8)",
                    params![Uuid::now_v7().to_string(), account_id, fill_id, ticker, quantity_shares, -notional_sen, execution_price_sen, now],
                )?;
            }
            Side::Sell => {
                tx.execute(
                    "INSERT INTO ledger_entries (entry_id, account_id, fill_id, entry_type, ticker, shares_delta, cash_delta_sen, unit_price_sen, notes, created_at)
                     VALUES (?1, ?2, ?3, 'SELL_PROCEEDS', ?4, ?5, ?6, ?7, 'SELL fill', ?8)",
                    params![Uuid::now_v7().to_string(), account_id, fill_id, ticker, -quantity_shares, notional_sen, execution_price_sen, now],
                )?;
            }
        }
        if commission_sen > 0 {
            tx.execute(
                "INSERT INTO ledger_entries (entry_id, account_id, fill_id, entry_type, ticker, shares_delta, cash_delta_sen, unit_price_sen, notes, created_at)
                 VALUES (?1, ?2, ?3, 'COMMISSION', ?4, 0, ?5, NULL, 'Broker commission', ?6)",
                params![Uuid::now_v7().to_string(), account_id, fill_id, ticker, -commission_sen, now],
            )?;
        }
        if tax_sen > 0 {
            tx.execute(
                "INSERT INTO ledger_entries (entry_id, account_id, fill_id, entry_type, ticker, shares_delta, cash_delta_sen, unit_price_sen, notes, created_at)
                 VALUES (?1, ?2, ?3, 'TAX', ?4, 0, ?5, NULL, 'IDX PPh final sell tax', ?6)",
                params![Uuid::now_v7().to_string(), account_id, fill_id, ticker, -tax_sen, now],
            )?;
        }
        if levy_sen > 0 {
            tx.execute(
                "INSERT INTO ledger_entries (entry_id, account_id, fill_id, entry_type, ticker, shares_delta, cash_delta_sen, unit_price_sen, notes, created_at)
                 VALUES (?1, ?2, ?3, 'LEVY', ?4, 0, ?5, NULL, 'BEI/KPEI levy', ?6)",
                params![Uuid::now_v7().to_string(), account_id, fill_id, ticker, -levy_sen, now],
            )?;
        }

        tx.commit()?;
        Ok(FillRecord {
            fill_id,
            order_id,
            account_id: account_id.to_string(),
            ticker: ticker.to_string(),
            side,
            quantity_shares,
            execution_price_sen,
            commission_sen,
            tax_sen,
            levy_sen,
            slippage_sen,
            executed_at: now,
        })
    }

    pub fn list_models(&self) -> StorageResult<Vec<ModelVersion>> {
        let conn = self.connect()?;
        let mut stmt = conn.prepare(
            "SELECT version_id, model_type, version_num, track, stage, runtime_format, opset_version, bundle_dir, manifest_sha256, artifact_sha256, feature_schema_hash, created_at, promoted_at, oos_f1_macro, oos_auc_ovr, oos_log_loss, description
             FROM model_versions ORDER BY created_at DESC",
        )?;
        let rows = stmt
            .query_map([], map_model_version)?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn get_model(&self, version_id: &str) -> StorageResult<Option<ModelVersion>> {
        let conn = self.connect()?;
        conn.query_row(
            "SELECT version_id, model_type, version_num, track, stage, runtime_format, opset_version, bundle_dir, manifest_sha256, artifact_sha256, feature_schema_hash, created_at, promoted_at, oos_f1_macro, oos_auc_ovr, oos_log_loss, description
             FROM model_versions WHERE version_id = ?1",
            params![version_id],
            map_model_version,
        )
        .optional()
        .map_err(StorageError::from)
    }

    pub fn get_production_model(&self, model_type: &str) -> StorageResult<Option<ModelVersion>> {
        let conn = self.connect()?;
        conn.query_row(
            "SELECT version_id, model_type, version_num, track, stage, runtime_format, opset_version, bundle_dir, manifest_sha256, artifact_sha256, feature_schema_hash, created_at, promoted_at, oos_f1_macro, oos_auc_ovr, oos_log_loss, description
             FROM model_versions WHERE model_type = ?1 AND stage = 'production' LIMIT 1",
            params![model_type],
            map_model_version,
        )
        .optional()
        .map_err(StorageError::from)
    }

    pub fn get_active_production_model(&self) -> StorageResult<Option<ModelVersion>> {
        let conn = self.connect()?;
        conn.query_row(
            "SELECT version_id, model_type, version_num, track, stage, runtime_format, opset_version, bundle_dir, manifest_sha256, artifact_sha256, feature_schema_hash, created_at, promoted_at, oos_f1_macro, oos_auc_ovr, oos_log_loss, description
             FROM model_versions
             WHERE track = 'production' AND stage = 'production'
             ORDER BY COALESCE(promoted_at, created_at) DESC, created_at DESC
             LIMIT 1",
            [],
            map_model_version,
        )
        .optional()
        .map_err(StorageError::from)
    }

    pub fn promote_model(&self, version_id: &str, actor: &str, reason: &str) -> StorageResult<ModelVersion> {
        let mut conn = self.connect()?;
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let m: ModelVersion = tx
            .query_row(
                "SELECT version_id, model_type, version_num, track, stage, runtime_format, opset_version, bundle_dir, manifest_sha256, artifact_sha256, feature_schema_hash, created_at, promoted_at, oos_f1_macro, oos_auc_ovr, oos_log_loss, description
                 FROM model_versions WHERE version_id = ?1",
                params![version_id],
                map_model_version,
            )
            .optional()?
            .ok_or_else(|| StorageError::NotFound(format!("model {version_id}")))?;

        if m.track != ModelTrack::Production {
            return Err(StorageError::Domain(
                folium_domain::DomainError::ResearchTrackBlocked(version_id.to_string()),
            ));
        }
        let now = Utc::now().to_rfc3339();
        let prev_prod: Vec<String> = {
            let mut stmt = tx.prepare(
                "SELECT version_id FROM model_versions WHERE model_type = ?1 AND stage = 'production' AND version_id != ?2",
            )?;
            let out = stmt
                .query_map(params![m.model_type, version_id], |r| r.get(0))?
                .collect::<Result<Vec<_>, _>>()?;
            out
        };
        for pid in prev_prod {
            tx.execute(
                "UPDATE model_versions SET stage = 'archived' WHERE version_id = ?1",
                params![pid],
            )?;
            tx.execute(
                "INSERT INTO promotion_audit_log (version_id, from_stage, to_stage, actor, reason, created_at)
                 VALUES (?1, 'production', 'archived', ?2, ?3, ?4)",
                params![pid, actor, format!("Superseded by {version_id}"), now],
            )?;
        }
        tx.execute(
            "UPDATE model_versions SET stage = 'production', promoted_at = ?1 WHERE version_id = ?2",
            params![now, version_id],
        )?;
        tx.execute(
            "INSERT INTO promotion_audit_log (version_id, from_stage, to_stage, actor, reason, created_at)
             VALUES (?1, ?2, 'production', ?3, ?4, ?5)",
            params![version_id, m.stage, actor, reason, now],
        )?;
        tx.commit()?;
        Ok(self.get_model(version_id)?.expect("promoted model exists"))
    }

    pub fn archive_model(&self, version_id: &str, actor: &str, reason: &str) -> StorageResult<ModelVersion> {
        let mut conn = self.connect()?;
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let m: ModelVersion = tx
            .query_row(
                "SELECT version_id, model_type, version_num, track, stage, runtime_format, opset_version, bundle_dir, manifest_sha256, artifact_sha256, feature_schema_hash, created_at, promoted_at, oos_f1_macro, oos_auc_ovr, oos_log_loss, description
                 FROM model_versions WHERE version_id = ?1",
                params![version_id],
                map_model_version,
            )
            .optional()?
            .ok_or_else(|| StorageError::NotFound(format!("model {version_id}")))?;

        let now = Utc::now().to_rfc3339();
        tx.execute(
            "UPDATE model_versions SET stage = 'archived' WHERE version_id = ?1",
            params![version_id],
        )?;
        tx.execute(
            "INSERT INTO promotion_audit_log (version_id, from_stage, to_stage, actor, reason, created_at)
             VALUES (?1, ?2, 'archived', ?3, ?4, ?5)",
            params![version_id, m.stage, actor, reason, now],
        )?;
        tx.commit()?;
        Ok(self.get_model(version_id)?.expect("archived model exists"))
    }

    pub fn insert_model_for_test(&self, m: &ModelVersion) -> StorageResult<()> {
        let conn = self.connect()?;
        conn.execute(
            "INSERT INTO model_versions (
                version_id, model_type, version_num, track, stage, runtime_format,
                opset_version, bundle_dir, manifest_sha256, artifact_sha256,
                feature_schema_hash, created_at, promoted_at, oos_f1_macro,
                oos_auc_ovr, oos_log_loss, description
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)",
            params![
                m.version_id,
                m.model_type,
                m.version_num,
                m.track.as_str(),
                m.stage,
                m.runtime_format,
                m.opset_version,
                m.bundle_dir,
                m.manifest_sha256,
                m.artifact_sha256,
                m.feature_schema_hash,
                m.created_at,
                m.promoted_at,
                m.oos_f1_macro,
                m.oos_auc_ovr,
                m.oos_log_loss,
                m.description
            ],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn log_risk_event(
        &self,
        account_id: &str,
        event_type: &str,
        severity: &str,
        ticker: Option<&str>,
        metric_value: Option<f64>,
        threshold: Option<f64>,
        details_json: &str,
    ) -> StorageResult<()> {
        let conn = self.connect()?;
        conn.execute(
            "INSERT INTO risk_audit_log (account_id, event_type, severity, ticker, metric_value, threshold, details_json, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                account_id,
                event_type,
                severity,
                ticker,
                metric_value,
                threshold,
                details_json,
                Utc::now().to_rfc3339()
            ],
        )?;
        Ok(())
    }

    pub fn recent_risk_events(
        &self,
        account_id: &str,
        limit: usize,
    ) -> StorageResult<Vec<RiskAuditEvent>> {
        let conn = self.connect()?;
        let mut stmt = conn.prepare(
            "SELECT id, account_id, event_type, severity, ticker, metric_value, threshold, details_json, created_at
             FROM risk_audit_log
             WHERE account_id = ?1
             ORDER BY id DESC
             LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![account_id, limit.clamp(1, 500) as i64], |r| {
                Ok(RiskAuditEvent {
                    id: r.get(0)?,
                    account_id: r.get(1)?,
                    event_type: r.get(2)?,
                    severity: r.get(3)?,
                    ticker: r.get(4)?,
                    metric_value: r.get(5)?,
                    threshold: r.get(6)?,
                    details_json: r.get(7)?,
                    created_at: r.get(8)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }
}

fn map_model_version(r: &rusqlite::Row<'_>) -> rusqlite::Result<ModelVersion> {
    let track_s: String = r.get(3)?;
    Ok(ModelVersion {
        version_id: r.get(0)?,
        model_type: r.get(1)?,
        version_num: r.get(2)?,
        track: ModelTrack::parse(&track_s).unwrap_or(ModelTrack::Research),
        stage: r.get(4)?,
        runtime_format: r.get(5)?,
        opset_version: r.get(6)?,
        bundle_dir: r.get(7)?,
        manifest_sha256: r.get(8)?,
        artifact_sha256: r.get(9)?,
        feature_schema_hash: r.get(10)?,
        created_at: r.get(11)?,
        promoted_at: r.get(12)?,
        oos_f1_macro: r.get(13)?,
        oos_auc_ovr: r.get(14)?,
        oos_log_loss: r.get(15)?,
        description: r.get(16)?,
    })
}

pub struct SnapshotRepo {
    path: PathBuf,
}

impl SnapshotRepo {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn is_available(&self) -> bool {
        self.path.is_file()
    }

    fn connect_ro(&self) -> StorageResult<Option<Connection>> {
        if !self.path.is_file() {
            return Ok(None);
        }
        let conn = Connection::open_with_flags(&self.path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        conn.execute_batch("PRAGMA busy_timeout=5000;")?;
        Ok(Some(conn))
    }

    pub fn meta(&self) -> StorageResult<SnapshotMeta> {
        let Some(conn) = self.connect_ro()? else {
            return Ok(SnapshotMeta {
                available: false,
                data_as_of: None,
                built_at_utc: None,
                idx_survivorship_note: None,
                active_research_model_id: None,
            });
        };
        let mut stmt = conn.prepare("SELECT key, value FROM snapshot_meta")?;
        let mut kv = HashMap::new();
        for row in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
            let (k, v) = row?;
            kv.insert(k, v);
        }
        Ok(SnapshotMeta {
            available: true,
            data_as_of: kv.remove("data_as_of"),
            built_at_utc: kv.remove("built_at_utc"),
            idx_survivorship_note: kv.remove("idx_survivorship_note"),
            active_research_model_id: kv
                .remove("active_research_model_id")
                .filter(|s| !s.is_empty()),
        })
    }

    pub fn ksei(&self, symbol: &str, months: usize) -> StorageResult<Vec<KseiFlowDelta>> {
        let Some(conn) = self.connect_ro()? else {
            return Ok(Vec::new());
        };
        let sym = normalize_idx_symbol(symbol);
        let mut stmt = conn.prepare(
            "SELECT symbol, code, date, avail_date, sector, foreign_pct, foreign_inst_pct,
                    local_inst_pct, local_retail_pct, foreign_d1m, foreign_d3m,
                    foreign_inst_d1m, local_retail_d1m, smart_vs_retail_d3m
             FROM (
               SELECT * FROM ksei_flow_deltas WHERE symbol = ?1 ORDER BY date DESC LIMIT ?2
             ) sub ORDER BY date ASC",
        )?;
        let rows = stmt
            .query_map(params![sym, months.clamp(1, 24) as i64], |r| {
                Ok(KseiFlowDelta {
                    symbol: r.get(0)?,
                    code: r.get(1)?,
                    date: r.get(2)?,
                    avail_date: r.get(3)?,
                    sector: r.get(4)?,
                    foreign_pct: r.get(5)?,
                    foreign_inst_pct: r.get(6)?,
                    local_inst_pct: r.get(7)?,
                    local_retail_pct: r.get(8)?,
                    foreign_d1m: r.get(9)?,
                    foreign_d3m: r.get(10)?,
                    foreign_inst_d1m: r.get(11)?,
                    local_retail_d1m: r.get(12)?,
                    smart_vs_retail_d3m: r.get(13)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn screener(
        &self,
        in_idx500: bool,
        min_adv20: f64,
        limit: usize,
    ) -> StorageResult<Vec<ScreenerPitRow>> {
        let Some(conn) = self.connect_ro()? else {
            return Ok(Vec::new());
        };
        let active_model: Option<String> = conn
            .query_row(
                "SELECT value FROM snapshot_meta WHERE key = 'active_research_model_id'",
                [],
                |r| r.get(0),
            )
            .optional()?
            .filter(|s: &String| !s.is_empty());

        let filter_idx = if in_idx500 { 1 } else { 0 };
        let mut stmt = conn.prepare(
            "SELECT s.symbol, s.market, s.in_idx500, s.sector, s.price_date, s.close_idr,
                    s.adv20_idr, s.ret_20d, s.ret_60d, s.period, s.avail_date, s.avail_source,
                    s.roe_ann, s.net_margin, s.debt_to_equity, s.rev_yoy, s.earn_yoy,
                    s.ocf_to_net_income, s.earnings_yield_pit, s.ey_quarantined,
                    s.foreign_d3m, s.smart_vs_retail_d3m, s.factor_rank_pct,
                    s.currency_switched, s.detected_currency, s.revenue_quarantined,
                    r.model_id, r.date, r.alpha_z, r.confidence_1_5, r.top_drivers
             FROM screener_pit_latest s
             LEFT JOIN research_oos_replay r
               ON r.model_id = ?1 AND r.ticker = s.symbol
              AND r.date = (
                  SELECT MAX(date) FROM research_oos_replay
                  WHERE model_id = ?1 AND ticker = s.symbol AND date <= s.price_date
              )
             WHERE (?2 = 0 OR s.in_idx500 = 1)
               AND COALESCE(s.adv20_idr, 0.0) >= ?3
             ORDER BY s.factor_rank_pct IS NULL ASC, s.factor_rank_pct DESC, s.symbol ASC
             LIMIT ?4",
        )?;
        let rows = stmt
            .query_map(
                params![active_model, filter_idx, min_adv20, limit.clamp(1, 1000) as i64],
                |r| {
                    Ok(ScreenerPitRow {
                        symbol: r.get(0)?,
                        market: r.get(1)?,
                        in_idx500: r.get::<_, i64>(2)? != 0,
                        sector: r.get(3)?,
                        price_date: r.get(4)?,
                        close_idr: r.get(5)?,
                        adv20_idr: r.get(6)?,
                        ret_20d: r.get(7)?,
                        ret_60d: r.get(8)?,
                        period: r.get(9)?,
                        avail_date: r.get(10)?,
                        avail_source: r.get(11)?,
                        roe_ann: r.get(12)?,
                        net_margin: r.get(13)?,
                        debt_to_equity: r.get(14)?,
                        rev_yoy: r.get(15)?,
                        earn_yoy: r.get(16)?,
                        ocf_to_net_income: r.get(17)?,
                        earnings_yield_pit: r.get(18)?,
                        ey_quarantined: r.get::<_, i64>(19)? != 0,
                        foreign_d3m: r.get(20)?,
                        smart_vs_retail_d3m: r.get(21)?,
                        factor_rank_pct: r.get(22)?,
                        currency_switched: r.get::<_, i64>(23)? != 0,
                        detected_currency: r.get(24)?,
                        revenue_quarantined: r.get::<_, i64>(25)? != 0,
                        research_model_id: r.get(26)?,
                        research_date: r.get(27)?,
                        alpha_z: r.get(28)?,
                        confidence_1_5: r.get(29)?,
                        top_drivers: r.get(30)?,
                    })
                },
            )?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn macro_recent(&self, days: usize) -> StorageResult<Vec<MacroRegimeRow>> {
        let Some(conn) = self.connect_ro()? else {
            return Ok(Vec::new());
        };
        let mut stmt = conn.prepare(
            "SELECT date, avail_date, usdidr_mid, usdidr_ret_20d, eido_ret_20d,
                    eido_flow_pct_20d, idx_etf_flow_pct_20d, brent_ret_20d, gld_ret_20d,
                    pihps_trad_mom_21d, us_10y_2y_spread, regime_tag
             FROM (
               SELECT * FROM macro_regime_daily ORDER BY date DESC LIMIT ?1
             ) sub ORDER BY date ASC",
        )?;
        let rows = stmt
            .query_map(params![days.clamp(1, 756) as i64], |r| {
                Ok(MacroRegimeRow {
                    date: r.get(0)?,
                    avail_date: r.get(1)?,
                    usdidr_mid: r.get(2)?,
                    usdidr_ret_20d: r.get(3)?,
                    eido_ret_20d: r.get(4)?,
                    eido_flow_pct_20d: r.get(5)?,
                    idx_etf_flow_pct_20d: r.get(6)?,
                    brent_ret_20d: r.get(7)?,
                    gld_ret_20d: r.get(8)?,
                    pihps_trad_mom_21d: r.get(9)?,
                    us_10y_2y_spread: r.get(10)?,
                    regime_tag: r.get(11)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    fn resolve_research_model_id(&self, conn: &Connection, explicit: Option<&str>) -> StorageResult<Option<String>> {
        if let Some(id) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
            return Ok(Some(id.to_string()));
        }
        let has_meta: bool = conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='snapshot_meta')",
                [],
                |r| r.get(0),
            )
            .unwrap_or(false);
        if has_meta {
            let active: Option<String> = conn
                .query_row(
                    "SELECT value FROM snapshot_meta WHERE key = 'active_research_model_id'",
                    [],
                    |r| r.get(0),
                )
                .optional()?
                .filter(|s: &String| !s.trim().is_empty());
            if active.is_some() {
                return Ok(active);
            }
        }
        let has_replay: bool = conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='research_oos_replay')",
                [],
                |r| r.get(0),
            )
            .unwrap_or(false);
        if !has_replay {
            return Ok(None);
        }
        let latest: Option<String> = conn
            .query_row(
                "SELECT model_id FROM research_oos_replay ORDER BY date DESC LIMIT 1",
                [],
                |r| r.get(0),
            )
            .optional()?;
        Ok(latest)
    }

    pub fn research_for_ticker(&self, symbol: &str, limit: usize) -> StorageResult<Vec<ResearchSignalRow>> {
        let Some(conn) = self.connect_ro()? else {
            return Ok(Vec::new());
        };
        let has_table: bool = conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='research_oos_replay')",
                [],
                |r| r.get(0),
            )
            .unwrap_or(false);
        if !has_table {
            return Ok(Vec::new());
        }
        let Some(model_id) = self.resolve_research_model_id(&conn, None)? else {
            return Ok(Vec::new());
        };
        let sym = normalize_idx_symbol(symbol);
        let mut stmt = conn.prepare(
            "SELECT model_id, date, ticker, fold_id, p_loss, p_neutral, p_profit, alpha_z, confidence_1_5, top_drivers
             FROM (
               SELECT model_id, date, ticker, fold_id, p_loss, p_neutral, p_profit, alpha_z, confidence_1_5, top_drivers
               FROM research_oos_replay
               WHERE model_id = ?1 AND ticker = ?2
               ORDER BY date DESC
               LIMIT ?3
             ) sub
             ORDER BY date ASC",
        )?;
        let rows = stmt
            .query_map(params![model_id, sym, limit.clamp(1, 2000) as i64], |r| {
                Ok(ResearchSignalRow {
                    model_id: r.get(0)?,
                    date: r.get(1)?,
                    ticker: r.get(2)?,
                    fold_id: r.get(3)?,
                    p_loss: r.get(4)?,
                    p_neutral: r.get(5)?,
                    p_profit: r.get(6)?,
                    alpha_z: r.get(7)?,
                    confidence_1_5: r.get(8)?,
                    top_drivers: r.get(9)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn research_oos_rows(&self, model_id: Option<&str>) -> StorageResult<Vec<ResearchSignalRow>> {
        let Some(conn) = self.connect_ro()? else {
            return Ok(Vec::new());
        };
        let has_table: bool = conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='research_oos_replay')",
                [],
                |r| r.get(0),
            )
            .unwrap_or(false);
        if !has_table {
            return Ok(Vec::new());
        }
        let Some(resolved) = self.resolve_research_model_id(&conn, model_id)? else {
            return Ok(Vec::new());
        };
        let mut stmt = conn.prepare(
            "SELECT model_id, date, ticker, fold_id, p_loss, p_neutral, p_profit, alpha_z, confidence_1_5, top_drivers
             FROM research_oos_replay
             WHERE model_id = ?1
             ORDER BY date ASC, ticker ASC",
        )?;
        let rows = stmt
            .query_map(params![resolved], |r| {
                Ok(ResearchSignalRow {
                    model_id: r.get(0)?,
                    date: r.get(1)?,
                    ticker: r.get(2)?,
                    fold_id: r.get(3)?,
                    p_loss: r.get(4)?,
                    p_neutral: r.get(5)?,
                    p_profit: r.get(6)?,
                    alpha_z: r.get(7)?,
                    confidence_1_5: r.get(8)?,
                    top_drivers: r.get(9)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }
}

pub fn normalize_idx_symbol(symbol: &str) -> String {
    let s = symbol.trim().to_uppercase();
    if s.ends_with(".JK") || s.starts_with('^') {
        s
    } else {
        format!("{s}.JK")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn ledger_append_only_and_research_track_blocked() {
        let dir = tempdir().unwrap();
        let repo = StateRepo::new(dir.path().join("state.db"));
        repo.migrate().unwrap();
        repo.ensure_default_account(100_000_000 * 100).unwrap();

        let fill = repo
            .commit_filled_order(
                "idem-1",
                "paper_default",
                "BBCA.JK",
                Side::Buy,
                "LIMIT",
                100,
                9000 * 100,
                "test",
                "2026-12-28T00:00:00Z",
                None,
                None,
                9000 * 100,
                1350 * 100,
                0,
                0,
                0,
            )
            .unwrap();
        assert_eq!(fill.ticker, "BBCA.JK");

        // Duplicate idempotency key fails cleanly
        assert!(repo
            .commit_filled_order(
                "idem-1",
                "paper_default",
                "BBCA.JK",
                Side::Buy,
                "LIMIT",
                100,
                9000 * 100,
                "test",
                "2026-12-28T00:00:00Z",
                None,
                None,
                9000 * 100,
                1350 * 100,
                0,
                0,
                0,
            )
            .is_err());

        // Research track model blocked from promote and order execution
        let rm = ModelVersion {
            version_id: "res_v001".into(),
            model_type: "xgboost".into(),
            version_num: 1,
            track: ModelTrack::Research,
            stage: "staging".into(),
            runtime_format: "onnx".into(),
            opset_version: 17,
            bundle_dir: "models/res_v001".into(),
            manifest_sha256: "a".repeat(64),
            artifact_sha256: "b".repeat(64),
            feature_schema_hash: "c".repeat(64),
            created_at: "2026-12-28T00:00:00Z".into(),
            promoted_at: None,
            oos_f1_macro: None,
            oos_auc_ovr: None,
            oos_log_loss: None,
            description: "research".into(),
        };
        repo.insert_model_for_test(&rm).unwrap();
        assert!(matches!(
            repo.promote_model("res_v001", "test", "should fail"),
            Err(StorageError::Domain(folium_domain::DomainError::ResearchTrackBlocked(_)))
        ));
        assert!(matches!(
            repo.commit_filled_order(
                "idem-2",
                "paper_default",
                "BBCA.JK",
                Side::Buy,
                "LIMIT",
                100,
                9000 * 100,
                "test",
                "2026-12-28T00:00:00Z",
                None,
                Some("res_v001"),
                9000 * 100,
                1350 * 100,
                0,
                0,
                0,
            ),
            Err(StorageError::Domain(folium_domain::DomainError::ResearchTrackBlocked(_)))
        ));

        // Append-only trigger prevents UPDATE/DELETE on ledger_entries
        let conn = Connection::open(repo.path()).unwrap();
        assert!(conn.execute("DELETE FROM ledger_entries", []).is_err());

        // Archive model + audit log + missing model NotFound
        let archived = repo.archive_model("res_v001", "qa", "superseded").unwrap();
        assert_eq!(archived.stage, "archived");
        assert!(matches!(
            repo.archive_model("missing_model", "qa", "nope"),
            Err(StorageError::NotFound(_))
        ));

        // Risk events log & retrieval
        repo.log_risk_event(
            "paper_default",
            "KILL_SWITCH_ENGAGED",
            "CRITICAL",
            None,
            Some(1.0),
            None,
            "{}",
        )
        .unwrap();
        let events = repo.recent_risk_events("paper_default", 10).unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event_type, "KILL_SWITCH_ENGAGED");
    }

    #[test]
    fn snapshot_repo_handles_missing_file_gracefully() {
        let dir = tempdir().unwrap();
        let snap = SnapshotRepo::new(dir.path().join("missing.db"));
        let meta = snap.meta().unwrap();
        assert!(!meta.available);
        assert!(snap.ksei("BBCA.JK", 12).unwrap().is_empty());
        assert!(snap.screener(true, 0.0, 50).unwrap().is_empty());
        assert!(snap.macro_recent(20).unwrap().is_empty());
        assert!(snap.research_for_ticker("BBCA", 10).unwrap().is_empty());
        assert!(snap.research_oos_rows(None).unwrap().is_empty());
    }

    #[test]
    fn snapshot_repo_reads_research_rows_when_present() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("snap.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE snapshot_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
             INSERT INTO snapshot_meta VALUES ('active_research_model_id', 'idx_mm_v1');
             CREATE TABLE research_oos_replay (
               model_id TEXT NOT NULL, date TEXT NOT NULL, ticker TEXT NOT NULL,
               fold_id INTEGER NOT NULL, p_loss REAL NOT NULL, p_neutral REAL NOT NULL,
               p_profit REAL NOT NULL, alpha_z REAL, confidence_1_5 INTEGER, top_drivers TEXT,
               PRIMARY KEY (model_id, date, ticker)
             );
             INSERT INTO research_oos_replay VALUES ('idx_mm_v1','2026-01-03','BBCA.JK',0,0.1,0.2,0.7,1.4,5,'[]');
             INSERT INTO research_oos_replay VALUES ('idx_mm_v1','2026-01-02','BBCA.JK',0,0.2,0.3,0.5,0.8,4,'[]');",
        )
        .unwrap();
        drop(conn);

        let snap = SnapshotRepo::new(db_path);
        let ticker_rows = snap.research_for_ticker("bbca", 10).unwrap();
        assert_eq!(ticker_rows.len(), 2);
        assert_eq!(ticker_rows[0].date, "2026-01-02");
        assert_eq!(ticker_rows[1].date, "2026-01-03");

        let all_rows = snap.research_oos_rows(None).unwrap();
        assert_eq!(all_rows.len(), 2);
    }

    #[test]
    fn migrates_legacy_model_versions_to_allow_neural_and_picks_latest_active() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("legacy_state.db");
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "PRAGMA foreign_keys = ON;
             CREATE TABLE model_version_seq (model_type TEXT PRIMARY KEY, next_num INTEGER NOT NULL DEFAULT 1);
             CREATE TABLE model_versions (
               version_id TEXT PRIMARY KEY,
               model_type TEXT NOT NULL CHECK (model_type IN ('xgboost', 'lightgbm', 'ensemble', 'autoencoder')),
               version_num INTEGER NOT NULL,
               track TEXT NOT NULL DEFAULT 'production' CHECK (track IN ('production', 'research')),
               stage TEXT NOT NULL DEFAULT 'staging' CHECK (stage IN ('staging', 'production', 'archived', 'rejected')),
               runtime_format TEXT NOT NULL DEFAULT 'onnx' CHECK (runtime_format IN ('onnx', 'pkl_legacy')),
               opset_version INTEGER NOT NULL,
               bundle_dir TEXT NOT NULL,
               manifest_sha256 TEXT NOT NULL,
               artifact_sha256 TEXT NOT NULL,
               feature_schema_hash TEXT NOT NULL,
               created_at TEXT NOT NULL,
               promoted_at TEXT,
               oos_f1_macro REAL,
               oos_auc_ovr REAL,
               oos_log_loss REAL,
               description TEXT NOT NULL DEFAULT '',
               metrics_json TEXT NOT NULL DEFAULT '{}',
               config_json TEXT NOT NULL DEFAULT '{}',
               tags_json TEXT NOT NULL DEFAULT '[]',
               UNIQUE (model_type, version_num)
             );
             CREATE TABLE promotion_audit_log (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               version_id TEXT NOT NULL REFERENCES model_versions(version_id),
               from_stage TEXT, to_stage TEXT NOT NULL, actor TEXT NOT NULL,
               reason TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL
             );
             INSERT INTO model_versions VALUES (
               'xgboost_v001','xgboost',1,'production','production','onnx',15,
               'models/xgboost_v001','a','b','c','2026-01-01T00:00:00Z','2026-01-01T01:00:00Z',
               0.42,0.64,0.98,'legacy xgb','{}','{}','[]'
             );
             INSERT INTO promotion_audit_log (version_id, from_stage, to_stage, actor, reason, created_at)
             VALUES ('xgboost_v001', 'staging', 'production', 'init', 'seed', '2026-01-01T01:00:00Z');",
        )
        .unwrap();
        drop(conn);

        let repo = StateRepo::new(db_path);
        repo.migrate().unwrap();
        // Calling migrate twice must stay idempotent
        repo.migrate().unwrap();

        assert!(repo.get_model("xgboost_v001").unwrap().is_some());
        assert_eq!(
            repo.get_active_production_model().unwrap().unwrap().version_id,
            "xgboost_v001"
        );

        let neural = ModelVersion {
            version_id: "neural_v001".into(),
            model_type: "neural".into(),
            version_num: 1,
            track: ModelTrack::Production,
            stage: "staging".into(),
            runtime_format: "onnx".into(),
            opset_version: 15,
            bundle_dir: "models/neural_v001".into(),
            manifest_sha256: "d".repeat(64),
            artifact_sha256: "e".repeat(64),
            feature_schema_hash: "f".repeat(64),
            created_at: "2026-01-02T00:00:00Z".into(),
            promoted_at: None,
            oos_f1_macro: Some(0.46),
            oos_auc_ovr: Some(0.67),
            oos_log_loss: Some(0.92),
            description: "kaggle hybrid net".into(),
        };
        repo.insert_model_for_test(&neural).unwrap();
        repo.promote_model("neural_v001", "qa", "beats xgb").unwrap();
        assert_eq!(
            repo.get_active_production_model().unwrap().unwrap().version_id,
            "neural_v001"
        );
    }
}
