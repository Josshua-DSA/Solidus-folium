mod market;
mod snapshot;
mod state;

pub use market::MarketRepo;
pub use snapshot::{normalize_idx_symbol, SnapshotRepo};
pub use state::StateRepo;

use serde::{Deserialize, Serialize};
use thiserror::Error;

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

#[cfg(test)]
mod tests {
    use super::*;
    use folium_domain::{ModelTrack, ModelVersion, Side};
    use rusqlite::Connection;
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

    #[test]
    fn promote_model_archives_prior_production_across_model_types() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("state.db");
        let repo = StateRepo::new(&db_path);
        repo.migrate().unwrap();

        let xgb = ModelVersion {
            version_id: "xgboost_v001".into(),
            model_type: "xgboost".into(),
            version_num: 1,
            track: ModelTrack::Production,
            stage: "production".into(),
            runtime_format: "onnx".into(),
            opset_version: 15,
            bundle_dir: "models/xgboost_v001".into(),
            manifest_sha256: "a".repeat(64),
            artifact_sha256: "b".repeat(64),
            feature_schema_hash: "c".repeat(64),
            created_at: "2026-01-01T00:00:00Z".into(),
            promoted_at: Some("2026-01-01T01:00:00Z".into()),
            oos_f1_macro: Some(0.42),
            oos_auc_ovr: Some(0.64),
            oos_log_loss: Some(0.98),
            description: "prior prod xgb".into(),
        };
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
            oos_f1_macro: Some(0.48),
            oos_auc_ovr: Some(0.69),
            oos_log_loss: Some(0.90),
            description: "new prod neural".into(),
        };
        repo.insert_model_for_test(&xgb).unwrap();
        repo.insert_model_for_test(&neural).unwrap();

        repo.promote_model("neural_v001", "qa", "beats xgb").unwrap();

        assert_eq!(repo.get_model("xgboost_v001").unwrap().unwrap().stage, "archived");
        assert_eq!(repo.get_model("neural_v001").unwrap().unwrap().stage, "production");
        assert_eq!(
            repo.get_active_production_model().unwrap().unwrap().version_id,
            "neural_v001"
        );

        let conn = Connection::open(&db_path).unwrap();
        let mut stmt = conn
            .prepare("SELECT version_id, from_stage, to_stage, actor, reason FROM promotion_audit_log ORDER BY id ASC")
            .unwrap();
        let logs: Vec<(String, Option<String>, String, String, String)> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)))
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(logs.len(), 2);
        assert_eq!(
            logs[0],
            (
                "xgboost_v001".into(),
                Some("production".into()),
                "archived".into(),
                "qa".into(),
                "Superseded by neural_v001".into(),
            )
        );
        assert_eq!(
            logs[1],
            (
                "neural_v001".into(),
                Some("staging".into()),
                "production".into(),
                "qa".into(),
                "beats xgb".into(),
            )
        );
    }

    #[test]
    fn commit_filled_order_rejects_overspend_and_naked_short_atomically() {
        let dir = tempdir().unwrap();
        let repo = StateRepo::new(dir.path().join("state.db"));
        repo.migrate().unwrap();
        repo.ensure_default_account(1_000_000 * 100).unwrap();

        // Buy exceeding cash (notional 900k + comm 150k > 1M) rejected atomically
        let err_buy = repo
            .commit_filled_order(
                "over-buy",
                "paper_default",
                "BBCA.JK",
                Side::Buy,
                "LIMIT",
                100,
                9_000 * 100,
                "test",
                "2026-12-28T00:00:00Z",
                None,
                None,
                9_000 * 100,
                150_000 * 100,
                0,
                0,
                0,
            )
            .unwrap_err();
        assert!(matches!(err_buy, StorageError::Conflict(_)));
        assert_eq!(repo.load_ledger_entries("paper_default").unwrap().len(), 1);
        assert!(repo.list_fills("paper_default", 10).unwrap().is_empty());

        // Negative fee rejected atomically
        assert!(matches!(
            repo.commit_filled_order(
                "neg-fee",
                "paper_default",
                "BBCA.JK",
                Side::Buy,
                "LIMIT",
                100,
                1_000 * 100,
                "test",
                "2026-12-28T00:00:00Z",
                None,
                None,
                1_000 * 100,
                -1,
                0,
                0,
                0,
            ),
            Err(StorageError::Conflict(_))
        ));

        // Valid buy of 100 shares succeeds
        repo.commit_filled_order(
            "ok-buy",
            "paper_default",
            "BBCA.JK",
            Side::Buy,
            "LIMIT",
            100,
            5_000 * 100,
            "test",
            "2026-12-28T00:00:00Z",
            None,
            None,
            5_000 * 100,
            1_000 * 100,
            0,
            0,
            0,
        )
        .unwrap();

        // Sell exceeding held 100 shares rejected atomically
        let err_sell = repo
            .commit_filled_order(
                "naked-sell",
                "paper_default",
                "BBCA.JK",
                Side::Sell,
                "LIMIT",
                200,
                5_000 * 100,
                "test",
                "2026-12-28T00:00:00Z",
                None,
                None,
                5_000 * 100,
                0,
                0,
                0,
                0,
            )
            .unwrap_err();
        assert!(matches!(err_sell, StorageError::Conflict(_)));
        assert_eq!(repo.list_fills("paper_default", 10).unwrap().len(), 1);
    }

    #[test]
    fn load_recent_ohlcv_all_orders_ascending_per_ticker() {
        let dir = tempdir().unwrap();
        let repo = MarketRepo::new(dir.path().join("market.db"));
        repo.migrate().unwrap();
        let mk = |tk: &str, d: &str, px: f64| folium_domain::OhlcvBar {
            date: d.into(),
            ticker: tk.into(),
            open: px,
            high: px + 10.0,
            low: px - 10.0,
            close: px,
            volume: 1_000_000,
            log_return: None,
        };
        repo.save_prices(
            "BBCA.JK",
            &[
                mk("BBCA.JK", "2026-01-01", 9000.0),
                mk("BBCA.JK", "2026-01-02", 9100.0),
                mk("BBCA.JK", "2026-01-03", 9200.0),
            ],
        )
        .unwrap();
        repo.save_prices(
            "ASII.JK",
            &[
                mk("ASII.JK", "2026-01-02", 5000.0),
                mk("ASII.JK", "2026-01-03", 5100.0),
            ],
        )
        .unwrap();

        let all = repo.load_recent_ohlcv_all(2).unwrap();
        assert_eq!(all["BBCA.JK"].len(), 2);
        assert_eq!(all["BBCA.JK"][0].date, "2026-01-02");
        assert_eq!(all["BBCA.JK"][1].date, "2026-01-03");
        assert_eq!(all["ASII.JK"].len(), 2);
        assert_eq!(all["ASII.JK"][0].date, "2026-01-02");
        assert_eq!(all["ASII.JK"][1].date, "2026-01-03");

        let full = repo.load_all_ohlcv().unwrap();
        assert_eq!(full["BBCA.JK"].len(), 3);
        assert_eq!(full["BBCA.JK"][0].date, "2026-01-01");
        assert_eq!(full["BBCA.JK"][2].date, "2026-01-03");
        assert_eq!(full["ASII.JK"].len(), 2);

        assert!(repo.get_latest_prices_for(&[]).unwrap().is_empty());
        let latest = repo
            .get_latest_prices_for(&["BBCA.JK".into(), "MISSING.JK".into()])
            .unwrap();
        assert_eq!(latest.len(), 1);
        assert_eq!(latest["BBCA.JK"].date, "2026-01-03");
        assert_eq!(latest["BBCA.JK"].close, 9200.0);
    }
}
