use std::collections::HashMap;
use std::path::PathBuf;

use folium_app::{ExecuteOrderRequest, FoliumApp, OrderPreviewRequest};
use folium_backtest::{
    load_oos_parquet, render_html_report, replay_oos_predictions, BacktestConfig, OosPredRow,
};
use folium_domain::{FoliumConfig, OhlcvBar, Side};
use tempfile::tempdir;

fn make_bars(ticker: &str, count: usize) -> Vec<OhlcvBar> {
    (0..count)
        .map(|i| {
            let px = 9000.0 + ((i % 7) as f64) * 25.0 + (i as f64) * 10.0;
            OhlcvBar {
                date: format!("2026-{:02}-{:02}", 1 + (i / 28), (i % 28) + 1),
                ticker: ticker.to_string(),
                open: px,
                high: px + 50.0,
                low: px - 50.0,
                close: px,
                volume: 1_500_000,
                log_return: None,
            }
        })
        .collect()
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

#[test]
fn kill_switch_blocks_preview_and_execute_and_logs_audit_event() {
    let dir = tempdir().unwrap();
    let cfg = FoliumConfig::load_from_home(dir.path());
    let app = FoliumApp::new(cfg).unwrap();
    app.market.migrate().unwrap();
    app.market
        .save_prices("BBCA.JK", &make_bars("BBCA.JK", 35))
        .unwrap();

    // Baseline preview before kill-switch is engaged -> APPROVED with token
    let req = OrderPreviewRequest {
        ticker: "BBCA.JK".into(),
        side: Side::Buy,
        lots: 1,
        price_idr: 9_000.0,
        model_version_id: None,
    };
    let pre = app.preview_order(&req).unwrap();
    assert_eq!(pre.verdict, "APPROVED", "reasons: {:?}", pre.reasons);
    let token = pre.preview_token.expect("preview token issued");

    // Engage kill-switch
    let st = app.set_kill_switch(true, "qa-test", "drawdown drill");
    assert!(st.kill_switch_active);
    assert!(st
        .recent_events
        .iter()
        .any(|e| e.event_type == "KILL_SWITCH_ENGAGED"));

    // Preview while active -> REJECTED, no token
    let blocked_pre = app.preview_order(&req).unwrap();
    assert_eq!(blocked_pre.verdict, "REJECTED");
    assert!(blocked_pre.preview_token.is_none());
    assert!(blocked_pre
        .reasons
        .iter()
        .any(|r| r.to_lowercase().contains("kill-switch")));

    // Execute even with previously valid token -> fail-closed rejection
    let exec_res = app.execute_order(&ExecuteOrderRequest {
        ticker: "BBCA.JK".into(),
        side: Side::Buy,
        lots: 1,
        price_idr: 9_000.0,
        preview_token: token,
        idempotency_key: "ks-test-1".into(),
        model_version_id: None,
    });
    assert!(exec_res.is_err());

    // Disengage kill-switch -> preview succeeds again
    let st_off = app.set_kill_switch(false, "qa-test", "drill complete");
    assert!(!st_off.kill_switch_active);
    assert!(st_off
        .recent_events
        .iter()
        .any(|e| e.event_type == "KILL_SWITCH_CLEARED"));
    let resumed = app.preview_order(&req).unwrap();
    assert_eq!(resumed.verdict, "APPROVED", "reasons: {:?}", resumed.reasons);
}

#[test]
fn technical_snapshot_computes_finite_indicators_on_live_bbca() {
    let root = repo_root();
    let market_db = root.join("data").join("ihsg_trading.db");
    if !market_db.is_file() {
        return;
    }
    let cfg = FoliumConfig::load_from_home(&root);
    let app = FoliumApp::new(cfg).unwrap();
    let data = app.inspect_ticker("BBCA.JK", 120).unwrap();
    if data.ohlcv.len() < 30 {
        return;
    }
    assert_eq!(data.sma_5_series.len(), data.ohlcv.len());
    assert_eq!(data.sma_20_series.len(), data.ohlcv.len());

    let t = &data.technicals;
    for opt in [
        t.rsi_14,
        t.macd,
        t.macd_signal,
        t.macd_hist,
        t.sma_5,
        t.sma_20,
        t.atr_14,
        t.bb_upper,
        t.bb_lower,
        t.vol_20d_ann,
    ] {
        let v = opt.expect("indicator should be Some on >=30 bars");
        assert!(v.is_finite(), "indicator must be finite, got {v}");
    }
    assert!(t.bb_upper.unwrap() >= t.bb_lower.unwrap());
}

#[test]
fn replay_oos_csv_and_html_report_contracts() {
    let dir = tempdir().unwrap();
    let cfg = FoliumConfig::load_from_home(dir.path());
    let app = FoliumApp::new(cfg).unwrap();
    app.market.migrate().unwrap();
    app.market
        .save_prices("BBCA.JK", &make_bars("BBCA.JK", 35))
        .unwrap();

    // Execute one paper fill so ledger CSV includes both DEPOSIT and fill rows
    let pre = app
        .preview_order(&OrderPreviewRequest {
            ticker: "BBCA.JK".into(),
            side: Side::Buy,
            lots: 1,
            price_idr: 9_000.0,
            model_version_id: None,
        })
        .unwrap();
    assert_eq!(pre.verdict, "APPROVED");
    app.execute_order(&ExecuteOrderRequest {
        ticker: "BBCA.JK".into(),
        side: Side::Buy,
        lots: 1,
        price_idr: 9_000.0,
        preview_token: pre.preview_token.unwrap(),
        idempotency_key: "csv-test-1".into(),
        model_version_id: None,
    })
    .unwrap();

    let csv = app.export_ledger_csv().unwrap();
    assert!(csv.starts_with("seq,entry_id,account_id,fill_id,entry_type,ticker,"));
    assert!(csv.contains("DEPOSIT"));
    assert!(csv.contains("BUY_NOTIONAL"));
    assert!(csv.contains("BBCA.JK"));

    // Replay OOS predictions
    let mut bars_map = HashMap::new();
    bars_map.insert("BBCA.JK".to_string(), make_bars("BBCA.JK", 24));
    let oos: Vec<OosPredRow> = (0..24)
        .map(|i| OosPredRow {
            date: format!("2026-01-{:02}", i + 1),
            ticker: "BBCA.JK".into(),
            fold_id: (i / 12) as i64,
            p_loss: if i >= 18 { 0.70 } else { 0.10 },
            p_neutral: 0.20,
            p_profit: if i >= 18 { 0.10 } else { 0.70 },
            alpha_z: Some(if i >= 18 { -1.5 } else { 1.8 }),
            meta_confidence: None,
            uncertainty: None,
        })
        .collect();
    let mut rep = replay_oos_predictions(&bars_map, &oos, &BacktestConfig::default(), 0.45);
    assert!(!rep.folds.is_empty());
    assert_eq!(rep.benchmark_curve.len(), rep.equity_curve.len());
    assert!(!rep.benchmark_curve.is_empty());

    rep.strategy = "oos<script>bad()</script>".into();
    let arena = app.run_arena().unwrap();
    let html = render_html_report(&rep, &arena);
    assert!(html.contains("#121212"));
    assert!(html.contains("#1DB954"));
    assert!(!html.contains("<script>bad()</script>"));
    assert!(html.contains("&lt;script&gt;bad()&lt;/script&gt;"));
}

#[test]
fn load_real_xgboost_oos_parquet_if_present() {
    let p = repo_root()
        .join("artifacts")
        .join("models")
        .join("xgboost_v001")
        .join("oos_predictions.parquet");
    if !p.is_file() {
        return;
    }
    let rows = load_oos_parquet(&p).unwrap();
    assert!(!rows.is_empty());
    assert!(rows[0].p_profit.is_finite());
}

#[test]
fn arena_and_health_pick_up_promoted_neural_model() {
    let real_oos = repo_root()
        .join("artifacts")
        .join("models")
        .join("xgboost_v001")
        .join("oos_predictions.parquet");
    if !real_oos.is_file() {
        return;
    }

    let dir = tempdir().unwrap();
    let cfg = FoliumConfig::load_from_home(dir.path());
    let app = FoliumApp::new(cfg).unwrap();
    app.market.migrate().unwrap();
    app.market
        .save_prices("BBCA.JK", &make_bars("BBCA.JK", 35))
        .unwrap();

    let neural_dir = dir.path().join("artifacts").join("models").join("neural_v001");
    std::fs::create_dir_all(&neural_dir).unwrap();
    std::fs::copy(&real_oos, neural_dir.join("oos_predictions.parquet")).unwrap();

    app.state
        .insert_model_for_test(&folium_domain::ModelVersion {
            version_id: "neural_v001".into(),
            model_type: "neural".into(),
            version_num: 1,
            track: folium_domain::ModelTrack::Production,
            stage: "staging".into(),
            runtime_format: "onnx".into(),
            opset_version: 15,
            bundle_dir: "models/neural_v001".into(),
            manifest_sha256: "a".repeat(64),
            artifact_sha256: "b".repeat(64),
            feature_schema_hash: "c".repeat(64),
            created_at: "2026-12-30T00:00:00Z".into(),
            promoted_at: None,
            oos_f1_macro: Some(0.46),
            oos_auc_ovr: Some(0.67),
            oos_log_loss: Some(0.92),
            description: "Kaggle hybrid seq-tab neural model".into(),
        })
        .unwrap();
    app.promote_model("neural_v001", "qa", "test neural promotion")
        .unwrap();

    let health = app.health();
    assert_eq!(health.prod_model.as_deref(), Some("neural_v001"));

    let arena = app.run_arena().unwrap();
    let entry = arena
        .iter()
        .find(|e| e.strategy_id == "neural_v001")
        .expect("neural_v001 should appear dynamically in Arena");
    assert!(entry.available);
    assert_eq!(entry.track, "production");
    assert_eq!(entry.label, "Neural v001 (Prod)");
}

#[test]
fn scan_signals_downgrades_illiquid_buy_to_hold() {
    let dir = tempdir().unwrap();
    let cfg = FoliumConfig::load_from_home(dir.path());
    let app = FoliumApp::new(cfg).unwrap();
    app.market.migrate().unwrap();

    let build_uptrend = |ticker: &str, volume: i64| -> Vec<OhlcvBar> {
        (0..35)
            .map(|i| {
                let px = 1000.0 + (i as f64) * 20.0;
                OhlcvBar {
                    date: format!("2026-{:02}-{:02}", 1 + (i / 28), (i % 28) + 1),
                    ticker: ticker.to_string(),
                    open: px,
                    high: px + 10.0,
                    low: px - 10.0,
                    close: px,
                    volume,
                    log_return: None,
                }
            })
            .collect()
    };

    app.market
        .save_prices("ILLIQ.JK", &build_uptrend("ILLIQ.JK", 100))
        .unwrap();
    app.market
        .save_prices("LIQ.JK", &build_uptrend("LIQ.JK", 2_000_000))
        .unwrap();

    let signals = app.scan_signals(10).unwrap();
    let illiq = signals
        .iter()
        .find(|s| s.ticker == "ILLIQ.JK")
        .expect("ILLIQ.JK signal present");
    assert_eq!(illiq.signal, "HOLD");
    assert_eq!(illiq.track, "momentum");
    assert!(illiq.score_pct > 50.0);

    let liq = signals
        .iter()
        .find(|s| s.ticker == "LIQ.JK")
        .expect("LIQ.JK signal present");
    assert_eq!(liq.signal, "BUY");
    assert_eq!(liq.track, "momentum");
}
