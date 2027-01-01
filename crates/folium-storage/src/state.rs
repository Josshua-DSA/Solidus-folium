use std::path::{Path, PathBuf};

use chrono::Utc;
use folium_domain::{Account, FillRecord, LedgerEntry, ModelTrack, ModelVersion, Side};
use rusqlite::{params, Connection, OptionalExtension};
use uuid::Uuid;

use crate::{RiskAuditEvent, StorageError, StorageResult};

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
            .query_map(params![account_id, limit.clamp(1, 5_000) as i64], |r| {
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

        if commission_sen < 0 || tax_sen < 0 || levy_sen < 0 || slippage_sen < 0 {
            return Err(StorageError::Conflict(
                "negative execution fee component".into(),
            ));
        }
        let notional_sen = execution_price_sen
            .checked_mul(quantity_shares)
            .ok_or_else(|| StorageError::Conflict("order notional overflow".into()))?;

        match side {
            Side::Buy => {
                let cash_sen: i64 = tx.query_row(
                    "SELECT COALESCE(SUM(cash_delta_sen), 0) FROM ledger_entries WHERE account_id = ?1",
                    params![account_id],
                    |r| r.get(0),
                )?;
                let required = notional_sen
                    .checked_add(commission_sen)
                    .ok_or_else(|| {
                        StorageError::Conflict("order cash requirement overflow".into())
                    })?;
                if cash_sen < required {
                    return Err(StorageError::Conflict(
                        "insufficient cash balance at commit".into(),
                    ));
                }
            }
            Side::Sell => {
                let held_shares: i64 = tx.query_row(
                    "SELECT COALESCE(SUM(shares_delta), 0) FROM ledger_entries WHERE account_id = ?1 AND ticker = ?2",
                    params![account_id, ticker],
                    |r| r.get(0),
                )?;
                if held_shares < quantity_shares {
                    return Err(StorageError::Conflict(
                        "insufficient share balance at commit".into(),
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
                "SELECT version_id FROM model_versions WHERE track = 'production' AND stage = 'production' AND version_id != ?1",
            )?;
            let out = stmt
                .query_map(params![version_id], |r| r.get(0))?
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
        self.get_model(version_id)?
            .ok_or_else(|| StorageError::NotFound(format!("model {version_id}")))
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
        self.get_model(version_id)?
            .ok_or_else(|| StorageError::NotFound(format!("model {version_id}")))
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
