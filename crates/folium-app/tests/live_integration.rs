use std::path::PathBuf;

use folium_app::{AppError, FoliumApp, OrderPreviewRequest};
use folium_domain::{FoliumConfig, ModelTrack, ModelVersion, Side};
use folium_features::{compute_features_single, FEATURE_SCHEMA_HASH};
use folium_ml::{sha256_file, Manifest, ProductionModel};
use folium_storage::{MarketRepo, SnapshotRepo};
use tempfile::tempdir;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

#[test]
fn live_onnx_model_loads_and_predicts_bbca() {
    let root = repo_root();
    let artifacts_dir = root.join("artifacts");
    let manifest_path = artifacts_dir.join("models/xgboost_v001/manifest.json");

    let manifest_sha256 = sha256_file(&manifest_path).expect("sha256 manifest.json");
    let manifest_text = std::fs::read_to_string(&manifest_path).expect("read manifest.json");
    let manifest: Manifest = serde_json::from_str(&manifest_text).expect("parse manifest.json");

    let model = ModelVersion {
        version_id: manifest.version_id.clone(),
        model_type: manifest.model_type.clone(),
        version_num: 1,
        track: ModelTrack::Production,
        stage: "production".to_string(),
        runtime_format: "onnx".to_string(),
        opset_version: manifest.runtime.opset_version,
        bundle_dir: "models/xgboost_v001".to_string(),
        manifest_sha256,
        artifact_sha256: manifest.artifacts.model.sha256.clone(),
        feature_schema_hash: FEATURE_SCHEMA_HASH.to_string(),
        created_at: "2026-12-28T00:00:00Z".to_string(),
        promoted_at: None,
        oos_f1_macro: None,
        oos_auc_ovr: None,
        oos_log_loss: None,
        description: "live integration verification".to_string(),
    };

    let prod = ProductionModel::load_verified(&model, &artifacts_dir, false)
        .expect("ProductionModel::load_verified should pass SHA-256, schema hash, and 48 golden vectors");

    let market = MarketRepo::new(root.join("data/ihsg_trading.db"));
    let bars = market
        .load_ohlcv("BBCA.JK", Some(80))
        .expect("load BBCA.JK OHLCV");
    assert!(
        bars.len() >= 22,
        "expected >= 22 bars for BBCA.JK, got {}",
        bars.len()
    );

    let feats = compute_features_single(&bars);
    let last = feats.last().expect("computed feature rows non-empty");
    let probs = prod.predict_single(last).expect("predict_single BBCA.JK");

    assert!(probs.iter().all(|p| p.is_finite()), "non-finite probs: {probs:?}");
    let sum: f32 = probs.iter().sum();
    assert!(
        (sum - 1.0).abs() < 1e-3,
        "expected probabilities summing to ~1.0, got {sum} ({probs:?})"
    );
}

#[test]
fn live_snapshot_db_reads_ksei_screener_and_macro() {
    let root = repo_root();
    let snap = SnapshotRepo::new(root.join("data/folium_snapshot.db"));

    let meta = snap.meta().expect("snapshot meta");
    assert!(meta.available, "expected snapshot_db available == true");
    assert_eq!(meta.data_as_of.as_deref(), Some("2026-12-28"));

    let ksei = snap.ksei("BBCA.JK", 12).expect("snapshot ksei BBCA.JK");
    assert_eq!(ksei.len(), 12, "expected 12 monthly KSEI rows for BBCA.JK");

    let rows = snap
        .screener(false, 0.0, 1000)
        .expect("snapshot screener");
    let smmt = rows
        .iter()
        .find(|r| r.symbol == "SMMT.JK")
        .expect("expected SMMT.JK in screener");
    assert!(smmt.ey_quarantined, "expected SMMT.JK ey_quarantined == true");
    assert!(
        smmt.earnings_yield_pit.is_none(),
        "expected SMMT.JK earnings_yield_pit to be None"
    );

    let macro_rows = snap.macro_recent(30).expect("snapshot macro_recent");
    assert!(
        !macro_rows.is_empty(),
        "expected non-empty macro_recent(30)"
    );
}

#[test]
fn app_preview_rejects_invalid_lot_and_blocks_research_track() {
    let root = repo_root();
    let tmp = tempdir().expect("create tempdir");

    let mut cfg = FoliumConfig::load_from_home(&root);
    cfg.market_db_path = root.join("data/ihsg_trading.db");
    cfg.snapshot_db_path = root.join("data/folium_snapshot.db");
    cfg.state_db_path = tmp.path().join("state.db");
    cfg.token_path = tmp.path().join(".folium_daemon.token");

    let app = FoliumApp::new(cfg).expect("initialize FoliumApp with temp state DB");

    let zero_lot_resp = app
        .preview_order(&OrderPreviewRequest {
            ticker: "BBCA.JK".to_string(),
            side: Side::Buy,
            lots: 0,
            price_idr: 9_000.0,
            model_version_id: None,
        })
        .expect("preview_order with lots=0 returns Ok(REJECTED)");
    assert_eq!(zero_lot_resp.verdict, "REJECTED");

    let research_model = ModelVersion {
        version_id: "res_test_v1".to_string(),
        model_type: "xgboost".to_string(),
        version_num: 99,
        track: ModelTrack::Research,
        stage: "staging".to_string(),
        runtime_format: "onnx".to_string(),
        opset_version: 17,
        bundle_dir: "models/res_test_v1".to_string(),
        manifest_sha256: "a".repeat(64),
        artifact_sha256: "b".repeat(64),
        feature_schema_hash: FEATURE_SCHEMA_HASH.to_string(),
        created_at: "2026-12-28T00:00:00Z".to_string(),
        promoted_at: None,
        oos_f1_macro: None,
        oos_auc_ovr: None,
        oos_log_loss: None,
        description: "research track test model".to_string(),
    };
    app.state
        .insert_model_for_test(&research_model)
        .expect("insert research model into temp state DB");

    let preview_err = app
        .preview_order(&OrderPreviewRequest {
            ticker: "BBCA.JK".to_string(),
            side: Side::Buy,
            lots: 1,
            price_idr: 9_000.0,
            model_version_id: Some("res_test_v1".to_string()),
        })
        .expect_err("preview_order with research model must fail");
    assert!(
        matches!(preview_err, AppError::Forbidden(_)),
        "expected AppError::Forbidden, got {preview_err:?}"
    );

    let promote_err = app
        .promote_model("res_test_v1", "t", "r")
        .expect_err("promote_model on research track must fail");
    assert!(
        matches!(promote_err, AppError::Forbidden(_)),
        "expected AppError::Forbidden, got {promote_err:?}"
    );
}
