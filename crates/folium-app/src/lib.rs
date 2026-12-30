use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chrono::Utc;
use folium_backtest::{
    load_oos_parquet, replay_oos_predictions, run_momentum_backtest, ArenaEntry, BacktestConfig,
    BacktestReport, OosPredRow,
};
use folium_domain::{
    idr_to_sen, sen_to_idr, validate_ticker, DomainError, FillRecord, FoliumConfig,
    Fundamentals, IntradayBar, KseiFlowDelta, MacroRegimeRow, ModelTrack, ModelVersion, OhlcvBar,
    ScreenerPitRow, Side, SnapshotMeta, SEN_PER_IDR,
};
use folium_execution::{replay_ledger, CostBreakdown, TransactionCostModel};
use folium_features::{compute_features_single, export_dataset_parquet, sma, LOOKBACK_BARS_REQUIRED};
use folium_market_feed::{jats_session_status, MarketFeedClient};
use folium_ml::ProductionModel;
use folium_risk::{check_drift, DriftAlert, PreTradeContext, PreTradeRiskGateway, RiskVerdict};
use folium_storage::{
    MarketRepo, ResearchSignalRow, RiskAuditEvent, SnapshotRepo, StateRepo, StorageError,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use uuid::Uuid;

#[derive(Debug, Error)]
pub enum AppError {
    #[error("domain error: {0}")]
    Domain(#[from] DomainError),
    #[error("storage error: {0}")]
    Storage(#[from] StorageError),
    #[error("execution error: {0}")]
    Execution(#[from] folium_execution::ExecutionError),
    #[error("feature error: {0}")]
    Feature(#[from] folium_features::FeatureError),
    #[error("ml error: {0}")]
    Ml(#[from] folium_ml::MlError),
    #[error("feed error: {0}")]
    Feed(#[from] folium_market_feed::FeedError),
    #[error("research track blocked: {0}")]
    Forbidden(String),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("rejected: {0}")]
    Rejected(String),
}

pub type AppResult<T> = Result<T, AppError>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthStatus {
    pub status: String,
    pub service: String,
    pub api_version: String,
    pub mode: String,
    pub db_ok: bool,
    pub price_rows: i64,
    pub ticker_count: usize,
    pub prod_model: Option<String>,
    pub snapshot_available: bool,
    pub jats_label: String,
    pub jats_open: bool,
    pub clock_wib: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PositionView {
    pub ticker: String,
    pub shares: i64,
    pub lots: i64,
    pub avg_price_idr: f64,
    pub last_price_idr: f64,
    pub market_value_idr: f64,
    pub cost_basis_idr: f64,
    pub unrealized_pnl_idr: f64,
    pub unrealized_pnl_pct: f64,
    pub weight_pct: f64,
    pub sector: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PortfolioSummary {
    pub account_id: String,
    pub mode: String,
    pub cash_idr: f64,
    pub market_value_idr: f64,
    pub nav_idr: f64,
    pub initial_cash_idr: f64,
    pub realized_pnl_idr: f64,
    pub unrealized_pnl_idr: f64,
    pub total_return_pct: f64,
    pub drawdown_pct: f64,
    pub positions: Vec<PositionView>,
    pub drift_alerts: Vec<DriftAlert>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrderPreviewRequest {
    pub ticker: String,
    pub side: Side,
    pub lots: i64,
    pub price_idr: f64,
    pub model_version_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrderPreviewResponse {
    pub verdict: String,
    pub reasons: Vec<String>,
    pub ticker: String,
    pub side: Side,
    pub quantity_shares: i64,
    pub requested_price_idr: f64,
    pub execution_price_idr: f64,
    pub commission_idr: f64,
    pub tax_idr: f64,
    pub levy_idr: f64,
    pub slippage_audit_idr: f64,
    pub cash_impact_idr: f64,
    pub post_trade_position_pct: f64,
    pub post_trade_sector_pct: f64,
    pub portfolio_var_95_pct: Option<f64>,
    pub preview_token: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecuteOrderRequest {
    pub ticker: String,
    pub side: Side,
    pub lots: i64,
    pub price_idr: f64,
    pub preview_token: String,
    pub idempotency_key: String,
    pub model_version_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScannerSignal {
    pub ticker: String,
    pub signal: String,
    pub price_idr: f64,
    pub score_pct: f64,
    pub p_loss: Option<f64>,
    pub p_neutral: Option<f64>,
    pub p_profit: Option<f64>,
    pub stop_loss_idr: f64,
    pub take_profit_idr: f64,
    pub rr_ratio: f64,
    pub track: String,
    pub model_id: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TechnicalSnapshot {
    pub rsi_14: Option<f64>,
    pub macd: Option<f64>,
    pub macd_signal: Option<f64>,
    pub macd_hist: Option<f64>,
    pub sma_5: Option<f64>,
    pub sma_20: Option<f64>,
    pub atr_14: Option<f64>,
    pub bb_upper: Option<f64>,
    pub bb_lower: Option<f64>,
    pub vol_20d_ann: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiskStatus {
    pub kill_switch_active: bool,
    pub drawdown_pct: f64,
    pub max_drawdown_stop: f64,
    pub daily_pnl_pct: f64,
    pub daily_loss_limit: f64,
    pub recent_events: Vec<RiskAuditEvent>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BacktestRequest {
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub threshold: Option<f64>,
    #[serde(flatten, default)]
    pub config: BacktestConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TickerInspectData {
    pub ticker: String,
    pub ohlcv: Vec<OhlcvBar>,
    pub intraday: Vec<IntradayBar>,
    pub fundamentals: Option<Fundamentals>,
    pub ksei_history: Vec<KseiFlowDelta>,
    pub ml_probs: Option<[f32; 3]>,
    pub ml_model_id: Option<String>,
    #[serde(default)]
    pub technicals: TechnicalSnapshot,
    #[serde(default)]
    pub sma_5_series: Vec<Option<f64>>,
    #[serde(default)]
    pub sma_20_series: Vec<Option<f64>>,
    #[serde(default)]
    pub research_signal: Option<ResearchSignalRow>,
}

struct StoredPreview {
    ticker: String,
    side: Side,
    quantity_shares: i64,
    requested_price_sen: i64,
    created_at: Instant,
}

pub struct FoliumApp {
    pub config: FoliumConfig,
    pub market: MarketRepo,
    pub state: StateRepo,
    pub snapshot: SnapshotRepo,
    pub cost_model: TransactionCostModel,
    pub risk_gateway: PreTradeRiskGateway,
    pub kill_switch: Arc<AtomicBool>,
    prod_model: Mutex<Option<Arc<ProductionModel>>>,
    previews: Mutex<HashMap<String, StoredPreview>>,
}

impl FoliumApp {
    pub fn new(config: FoliumConfig) -> AppResult<Self> {
        let market = MarketRepo::new(&config.market_db_path);
        let state = StateRepo::new(&config.state_db_path);
        let snapshot = SnapshotRepo::new(&config.snapshot_db_path);

        if config.market_db_path.is_file() || config.market_db_path.parent().map(|p| p.is_dir()).unwrap_or(false) {
            let _ = market.migrate();
        }
        state.migrate()?;
        let init_sen = (config.initial_capital_idr.max(0.0) * (SEN_PER_IDR as f64)).round() as i64;
        state.ensure_default_account(init_sen)?;

        let cost_model = TransactionCostModel {
            commission_buy_pct: config.commission_buy_pct,
            commission_sell_pct: config.commission_sell_pct,
            sell_tax_pct: config.sell_tax_pct,
            bei_levy_pct: config.bei_levy_pct,
            slippage_pct: config.slippage_pct,
        };
        let risk_gateway = PreTradeRiskGateway::new(config.risk.clone());

        Ok(Self {
            config,
            market,
            state,
            snapshot,
            cost_model,
            risk_gateway,
            kill_switch: Arc::new(AtomicBool::new(false)),
            prod_model: Mutex::new(None),
            previews: Mutex::new(HashMap::new()),
        })
    }

    pub fn is_kill_switch_active(&self) -> bool {
        self.kill_switch.load(Ordering::SeqCst)
    }

    pub fn set_kill_switch(&self, active: bool, actor: &str, reason: &str) -> RiskStatus {
        self.kill_switch.store(active, Ordering::SeqCst);
        let event_type = if active {
            "KILL_SWITCH_ENGAGED"
        } else {
            "KILL_SWITCH_CLEARED"
        };
        let severity = if active { "CRITICAL" } else { "INFO" };
        let details = serde_json::json!({
            "actor": actor,
            "reason": reason,
            "active": active,
        })
        .to_string();
        if let Err(e) = self.state.log_risk_event(
            "paper_default",
            event_type,
            severity,
            None,
            Some(if active { 1.0 } else { 0.0 }),
            None,
            &details,
        ) {
            tracing::warn!("failed to log kill-switch risk event: {e}");
        }
        self.risk_status().unwrap_or_else(|_| RiskStatus {
            kill_switch_active: active,
            drawdown_pct: 0.0,
            max_drawdown_stop: self.config.risk.max_drawdown_stop * 100.0,
            daily_pnl_pct: 0.0,
            daily_loss_limit: self.config.risk.daily_loss_limit * 100.0,
            recent_events: Vec::new(),
        })
    }

    pub fn risk_status(&self) -> AppResult<RiskStatus> {
        let summary = self.portfolio_summary().ok();
        let drawdown_pct = summary.as_ref().map(|s| s.drawdown_pct).unwrap_or(0.0);
        let recent_events = self.state.recent_risk_events("paper_default", 25)?;
        Ok(RiskStatus {
            kill_switch_active: self.is_kill_switch_active(),
            drawdown_pct,
            max_drawdown_stop: self.config.risk.max_drawdown_stop * 100.0,
            daily_pnl_pct: 0.0,
            daily_loss_limit: self.config.risk.daily_loss_limit * 100.0,
            recent_events,
        })
    }

    pub fn try_load_production_model(&self) -> Option<Arc<ProductionModel>> {
        if let Ok(guard) = self.prod_model.lock() {
            if let Some(m) = guard.as_ref() {
                return Some(m.clone());
            }
        }
        let rec = self.state.get_active_production_model().ok().flatten()?;
        match ProductionModel::load_verified(&rec, &self.config.artifacts_dir, false) {
            Ok(loaded) => {
                let arc = Arc::new(loaded);
                if let Ok(mut guard) = self.prod_model.lock() {
                    *guard = Some(arc.clone());
                }
                Some(arc)
            }
            Err(e) => {
                tracing::warn!("production model load gate failed closed: {e}");
                None
            }
        }
    }

    pub fn health(&self) -> HealthStatus {
        let (rows, tickers, db_ok) = match (self.market.row_count(), self.market.get_available_tickers()) {
            (Ok(r), Ok(t)) => (r, t.len(), true),
            _ => (0, 0, false),
        };
        let prod_model = self
            .state
            .get_active_production_model()
            .ok()
            .flatten()
            .map(|m| m.version_id);
        let (label, open, clock) = jats_session_status(Utc::now());
        HealthStatus {
            status: "ok".to_string(),
            service: "folium-server".to_string(),
            api_version: "1".to_string(),
            mode: "PAPER".to_string(),
            db_ok,
            price_rows: rows,
            ticker_count: tickers,
            prod_model,
            snapshot_available: self.snapshot.is_available(),
            jats_label: label.to_string(),
            jats_open: open,
            clock_wib: clock,
        }
    }

    pub fn portfolio_summary(&self) -> AppResult<PortfolioSummary> {
        let account = self
            .state
            .ensure_default_account((self.config.initial_capital_idr * (SEN_PER_IDR as f64)) as i64)?;
        let entries = self.state.load_ledger_entries(&account.account_id)?;
        let replayed = replay_ledger(&entries);
        let latest = self.market.get_latest_prices().unwrap_or_default();
        let sectors = self.market.load_all_sectors().unwrap_or_default();

        let mut mv_sen = 0_i64;
        let mut unreal_sen = 0_i64;
        let mut raw_positions = Vec::new();
        for (tk, pos) in &replayed.positions {
            let last_sen = latest
                .get(tk)
                .map(|b| (b.close * (SEN_PER_IDR as f64)).round() as i64)
                .unwrap_or(pos.avg_price_sen);
            let mv = pos.shares.saturating_mul(last_sen);
            let cost = pos.shares.saturating_mul(pos.avg_price_sen);
            let upnl = mv - cost;
            mv_sen = mv_sen.saturating_add(mv);
            unreal_sen = unreal_sen.saturating_add(upnl);
            raw_positions.push((tk.clone(), pos.shares, pos.avg_price_sen, last_sen, mv, cost, upnl));
        }
        let nav_sen = replayed.cash_sen.saturating_add(mv_sen);
        let total_ret = if account.initial_cash_sen > 0 {
            ((nav_sen - account.initial_cash_sen) as f64) / (account.initial_cash_sen as f64)
        } else {
            0.0
        };
        let dd = total_ret.min(0.0);

        let mut positions: Vec<PositionView> = raw_positions
            .into_iter()
            .map(|(tk, sh, avg_sen, last_sen, mv, cost, upnl)| PositionView {
                sector: sectors
                    .get(&tk)
                    .cloned()
                    .unwrap_or_else(|| "Unclassified".to_string()),
                ticker: tk,
                shares: sh,
                lots: sh / 100,
                avg_price_idr: sen_to_idr(avg_sen),
                last_price_idr: sen_to_idr(last_sen),
                market_value_idr: sen_to_idr(mv),
                cost_basis_idr: sen_to_idr(cost),
                unrealized_pnl_idr: sen_to_idr(upnl),
                unrealized_pnl_pct: if cost > 0 {
                    (upnl as f64 / cost as f64) * 100.0
                } else {
                    0.0
                },
                weight_pct: if nav_sen > 0 {
                    (mv as f64 / nav_sen as f64) * 100.0
                } else {
                    0.0
                },
            })
            .collect();
        positions.sort_by(|a, b| a.ticker.cmp(&b.ticker));

        let drift_alerts = check_drift(dd, 0.0, &self.config.risk);
        Ok(PortfolioSummary {
            account_id: account.account_id,
            mode: account.mode,
            cash_idr: sen_to_idr(replayed.cash_sen),
            market_value_idr: sen_to_idr(mv_sen),
            nav_idr: sen_to_idr(nav_sen),
            initial_cash_idr: sen_to_idr(account.initial_cash_sen),
            realized_pnl_idr: sen_to_idr(replayed.realized_pnl_sen),
            unrealized_pnl_idr: sen_to_idr(unreal_sen),
            total_return_pct: total_ret * 100.0,
            drawdown_pct: dd * 100.0,
            positions,
            drift_alerts,
        })
    }

    pub fn preview_order(&self, req: &OrderPreviewRequest) -> AppResult<OrderPreviewResponse> {
        if let Some(ref mid) = req.model_version_id {
            if let Some(m) = self.state.get_model(mid)? {
                if m.track != ModelTrack::Production {
                    return Err(AppError::Forbidden(format!(
                        "Research track model '{}' cannot execute live orders",
                        mid
                    )));
                }
            } else if mid.to_lowercase().contains("research") {
                return Err(AppError::Forbidden(format!(
                    "Research track model '{}' cannot execute live orders",
                    mid
                )));
            }
        }
        let ticker = validate_ticker(&req.ticker)?;
        let qty = req.lots.saturating_mul(100);
        let req_price_sen = idr_to_sen(req.price_idr)?;
        let cb: CostBreakdown = match self.cost_model.compute(req.side, qty, req_price_sen) {
            Ok(c) => c,
            Err(e) => {
                return Ok(OrderPreviewResponse {
                    verdict: "REJECTED".to_string(),
                    reasons: vec![e.to_string()],
                    ticker,
                    side: req.side,
                    quantity_shares: qty,
                    requested_price_idr: req.price_idr,
                    execution_price_idr: req.price_idr,
                    commission_idr: 0.0,
                    tax_idr: 0.0,
                    levy_idr: 0.0,
                    slippage_audit_idr: 0.0,
                    cash_impact_idr: 0.0,
                    post_trade_position_pct: 0.0,
                    post_trade_sector_pct: 0.0,
                    portfolio_var_95_pct: None,
                    preview_token: None,
                });
            }
        };

        let entries = self.state.load_ledger_entries("paper_default")?;
        let replayed = replay_ledger(&entries);
        let latest = self.market.get_latest_prices().unwrap_or_default();
        let sectors = self.market.load_all_sectors().unwrap_or_default();

        let mut holdings_shares = HashMap::new();
        let mut prices_sen = HashMap::new();
        let mut returns_by_ticker = HashMap::new();
        for (tk, pos) in &replayed.positions {
            holdings_shares.insert(tk.clone(), pos.shares);
            if let Some(b) = latest.get(tk) {
                prices_sen.insert(tk.clone(), (b.close * (SEN_PER_IDR as f64)).round() as i64);
            }
            if let Ok(bars) = self.market.load_ohlcv(tk, Some(252)) {
                let rs: Vec<f64> = bars.iter().filter_map(|b| b.log_return).collect();
                returns_by_ticker.insert(tk.clone(), rs);
            }
        }
        if !returns_by_ticker.contains_key(&ticker) {
            if let Ok(bars) = self.market.load_ohlcv(&ticker, Some(252)) {
                let rs: Vec<f64> = bars.iter().filter_map(|b| b.log_return).collect();
                returns_by_ticker.insert(ticker.clone(), rs);
            }
        }

        let required_cash_sen = match req.side {
            Side::Buy => -cb.cash_impact_sen,
            Side::Sell => 0,
        };
        let ctx = PreTradeContext {
            ticker: ticker.clone(),
            side: req.side,
            quantity_shares: qty,
            requested_price_sen: req_price_sen,
            estimated_total_cash_required_sen: required_cash_sen,
            cash_sen: replayed.cash_sen,
            holdings_shares,
            prices_sen,
            sectors,
            returns_by_ticker,
            current_drawdown_pct: 0.0,
            daily_pnl_pct: 0.0,
            kill_switch_active: self.is_kill_switch_active(),
            quote_age_secs: 0,
        };
        let verdict: RiskVerdict = self.risk_gateway.evaluate(&ctx);

        let token = if verdict.approved {
            let tok = Uuid::now_v7().to_string();
            if let Ok(mut map) = self.previews.lock() {
                map.retain(|_, v| v.created_at.elapsed() < Duration::from_secs(300));
                map.insert(
                    tok.clone(),
                    StoredPreview {
                        ticker: ticker.clone(),
                        side: req.side,
                        quantity_shares: qty,
                        requested_price_sen: req_price_sen,
                        created_at: Instant::now(),
                    },
                );
            }
            Some(tok)
        } else {
            None
        };

        Ok(OrderPreviewResponse {
            verdict: if verdict.approved { "APPROVED" } else { "REJECTED" }.to_string(),
            reasons: verdict.reasons,
            ticker,
            side: req.side,
            quantity_shares: qty,
            requested_price_idr: req.price_idr,
            execution_price_idr: sen_to_idr(cb.execution_price_sen),
            commission_idr: sen_to_idr(cb.commission_sen),
            tax_idr: sen_to_idr(cb.tax_sen),
            levy_idr: sen_to_idr(cb.levy_sen),
            slippage_audit_idr: sen_to_idr(cb.slippage_sen),
            cash_impact_idr: sen_to_idr(cb.cash_impact_sen),
            post_trade_position_pct: verdict.post_trade_position_pct * 100.0,
            post_trade_sector_pct: verdict.post_trade_sector_pct * 100.0,
            portfolio_var_95_pct: verdict.portfolio_var_95.map(|v| v * 100.0),
            preview_token: token,
        })
    }

    pub fn execute_order(&self, req: &ExecuteOrderRequest) -> AppResult<FillRecord> {
        if self.is_kill_switch_active() {
            return Err(AppError::Rejected(
                "kill-switch is ACTIVE — execution locked".to_string(),
            ));
        }
        if let Some(ref mid) = req.model_version_id {
            if let Some(m) = self.state.get_model(mid)? {
                if m.track != ModelTrack::Production {
                    return Err(AppError::Forbidden(format!(
                        "Research track model '{}' cannot execute live orders",
                        mid
                    )));
                }
            } else if mid.to_lowercase().contains("research") {
                return Err(AppError::Forbidden(format!(
                    "Research track model '{}' cannot execute live orders",
                    mid
                )));
            }
        }
        let ticker = validate_ticker(&req.ticker)?;
        let qty = req.lots.saturating_mul(100);
        let req_price_sen = idr_to_sen(req.price_idr)?;

        // Validate unexpired preview token
        let valid_token = if let Ok(mut map) = self.previews.lock() {
            if let Some(prev) = map.remove(&req.preview_token) {
                prev.created_at.elapsed() < Duration::from_secs(300)
                    && prev.ticker == ticker
                    && prev.side == req.side
                    && prev.quantity_shares == qty
                    && prev.requested_price_sen == req_price_sen
            } else {
                false
            }
        } else {
            false
        };
        if !valid_token {
            return Err(AppError::Rejected(
                "Invalid or expired preview_token; preview order again".to_string(),
            ));
        }

        // Re-evaluate risk fail-closed right before commit
        let check = self.preview_order(&OrderPreviewRequest {
            ticker: ticker.clone(),
            side: req.side,
            lots: req.lots,
            price_idr: req.price_idr,
            model_version_id: req.model_version_id.clone(),
        })?;
        if check.verdict != "APPROVED" {
            return Err(AppError::Rejected(check.reasons.join("; ")));
        }

        let cb = self.cost_model.compute(req.side, qty, req_price_sen)?;
        let fill = self.state.commit_filled_order(
            &req.idempotency_key,
            "paper_default",
            &ticker,
            req.side,
            "LIMIT",
            qty,
            req_price_sen,
            "paper_quote",
            &Utc::now().to_rfc3339(),
            Some("manual_ticket"),
            req.model_version_id.as_deref(),
            cb.execution_price_sen,
            cb.commission_sen,
            cb.tax_sen,
            cb.levy_sen,
            cb.slippage_sen,
        )?;
        Ok(fill)
    }

    pub fn scan_signals(&self, limit: usize) -> AppResult<Vec<ScannerSignal>> {
        let tickers = self.market.get_available_tickers()?;
        let model = self.try_load_production_model();
        let mut out = Vec::new();
        for tk in tickers.into_iter().take(limit.clamp(1, 200)) {
            let Ok(bars) = self.market.load_ohlcv(&tk, Some(60)) else {
                continue;
            };
            if bars.len() <= LOOKBACK_BARS_REQUIRED {
                continue;
            }
            let last = &bars[bars.len() - 1];
            let feats = compute_features_single(&bars);
            let f_last = &feats[feats.len() - 1];

            let (signal, score_pct, p_l, p_n, p_p, track, model_id) = if let Some(ref m) = model {
                if let Ok(probs) = m.predict_single(f_last) {
                    let (sig, sc) = if probs[2] >= probs[0] && probs[2] >= probs[1] {
                        ("BUY", probs[2] * 100.0)
                    } else if probs[0] >= probs[1] {
                        ("SELL", probs[0] * 100.0)
                    } else {
                        ("HOLD", probs[1] * 100.0)
                    };
                    (
                        sig.to_string(),
                        sc as f64,
                        Some(probs[0] as f64),
                        Some(probs[1] as f64),
                        Some(probs[2] as f64),
                        "production".to_string(),
                        Some(m.version_id.clone()),
                    )
                } else {
                    Self::momentum_fallback(&bars)
                }
            } else {
                Self::momentum_fallback(&bars)
            };

            let sl = last.close * 0.97;
            let tp = last.close * 1.045;
            out.push(ScannerSignal {
                ticker: tk,
                signal,
                price_idr: last.close,
                score_pct,
                p_loss: p_l,
                p_neutral: p_n,
                p_profit: p_p,
                stop_loss_idr: sl,
                take_profit_idr: tp,
                rr_ratio: 1.5,
                track,
                model_id,
            });
        }
        out.sort_by(|a, b| b.score_pct.total_cmp(&a.score_pct));
        Ok(out)
    }

    #[allow(clippy::type_complexity)]
    fn momentum_fallback(bars: &[OhlcvBar]) -> (String, f64, Option<f64>, Option<f64>, Option<f64>, String, Option<String>) {
        let last = bars[bars.len() - 1].close;
        let prev = bars[bars.len() - 21].close;
        let ret = if prev > 0.0 { (last / prev) - 1.0 } else { 0.0 };
        let sig = if ret > 0.02 { "BUY" } else if ret < -0.02 { "SELL" } else { "HOLD" };
        let score = (50.0 + ret * 300.0).clamp(10.0, 99.0);
        (sig.to_string(), score, None, None, None, "momentum".to_string(), None)
    }

    pub fn inspect_ticker(&self, symbol: &str, limit: usize) -> AppResult<TickerInspectData> {
        let tk = folium_storage::normalize_idx_symbol(symbol);
        let ohlcv = self.market.load_ohlcv(&tk, Some(limit.clamp(30, 1000)))?;
        let intraday = self.market.load_intraday(&tk, 60).unwrap_or_default();
        let fundamentals = self.market.load_fundamentals(&tk).ok().flatten();
        let ksei_history = self.snapshot.ksei(&tk, 12).unwrap_or_default();

        let (ml_probs, ml_model_id) = if ohlcv.len() > LOOKBACK_BARS_REQUIRED {
            if let Some(m) = self.try_load_production_model() {
                let feats = compute_features_single(&ohlcv);
                let f_last = &feats[feats.len() - 1];
                match m.predict_single(f_last) {
                    Ok(p) => (Some(p), Some(m.version_id.clone())),
                    Err(_) => (None, None),
                }
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        let research_signal = self
            .snapshot
            .research_for_ticker(&tk, 1)
            .ok()
            .and_then(|mut rows| rows.pop());
        let (technicals, sma_5_series, sma_20_series) = compute_technicals(&ohlcv);

        Ok(TickerInspectData {
            ticker: tk,
            ohlcv,
            intraday,
            fundamentals,
            ksei_history,
            ml_probs,
            ml_model_id,
            technicals,
            sma_5_series,
            sma_20_series,
            research_signal,
        })
    }

    pub fn run_backtest(&self, cfg: &BacktestConfig) -> AppResult<BacktestReport> {
        let tickers = self.market.get_available_tickers().unwrap_or_default();
        let mut panels = Vec::new();
        for tk in tickers.into_iter().take(25) {
            if let Ok(bars) = self.market.load_ohlcv(&tk, Some(600)) {
                if bars.len() > cfg.momentum_window + 5 {
                    panels.push((tk, bars));
                }
            }
        }
        Ok(run_momentum_backtest(&panels, cfg))
    }

    pub fn run_backtest_mode(&self, req: &BacktestRequest) -> AppResult<BacktestReport> {
        let mode = req
            .mode
            .as_deref()
            .unwrap_or("momentum")
            .trim()
            .to_lowercase();
        if mode.is_empty() || mode == "momentum" {
            return self.run_backtest(&req.config);
        }
        if mode == "oos_replay" || mode == "oos" {
            let threshold = req.threshold.unwrap_or(0.45);
            let snap_rows = self.snapshot.research_oos_rows(req.model_id.as_deref())?;
            let (oos_rows, strategy_name) = if !snap_rows.is_empty() {
                let name = snap_rows[0].model_id.clone();
                let mapped: Vec<OosPredRow> = snap_rows
                    .into_iter()
                    .map(|r| OosPredRow {
                        date: r.date,
                        ticker: r.ticker,
                        fold_id: r.fold_id,
                        p_loss: r.p_loss,
                        p_neutral: r.p_neutral,
                        p_profit: r.p_profit,
                        alpha_z: r.alpha_z,
                    })
                    .collect();
                (mapped, name)
            } else {
                let active_model = self.state.get_active_production_model().ok().flatten();
                let candidate_id = req
                    .model_id
                    .clone()
                    .or_else(|| active_model.as_ref().map(|m| m.version_id.clone()))
                    .unwrap_or_else(|| "xgboost_v001".to_string());
                let parquet_path = self
                    .state
                    .get_model(&candidate_id)
                    .ok()
                    .flatten()
                    .map(|m| {
                        self.config
                            .artifacts_dir
                            .join(&m.bundle_dir)
                            .join("oos_predictions.parquet")
                    })
                    .filter(|p| p.is_file())
                    .unwrap_or_else(|| {
                        self.config
                            .artifacts_dir
                            .join("models")
                            .join(&candidate_id)
                            .join("oos_predictions.parquet")
                    });
                if parquet_path.is_file() {
                    let rows = load_oos_parquet(&parquet_path).map_err(|e| {
                        AppError::Rejected(format!("failed to load OOS parquet: {e}"))
                    })?;
                    (rows, candidate_id)
                } else {
                    (Vec::new(), candidate_id)
                }
            };

            let bars_by_ticker = self.load_bars_for_oos(&oos_rows);
            let mut rep =
                replay_oos_predictions(&bars_by_ticker, &oos_rows, &req.config, threshold);
            rep.strategy = strategy_name;
            return Ok(rep);
        }

        Err(AppError::Rejected(format!("unknown backtest mode: {mode}")))
    }

    fn load_bars_for_oos(&self, oos_rows: &[OosPredRow]) -> HashMap<String, Vec<OhlcvBar>> {
        let tickers: BTreeSet<&str> = oos_rows.iter().map(|r| r.ticker.as_str()).collect();
        let mut bars_by_ticker = HashMap::new();
        for tk in tickers {
            if let Ok(bars) = self.market.load_ohlcv(tk, None) {
                if !bars.is_empty() {
                    bars_by_ticker.insert(tk.to_string(), bars);
                }
            }
        }
        bars_by_ticker
    }

    pub fn run_arena(&self) -> AppResult<Vec<ArenaEntry>> {
        let cfg = BacktestConfig::default();
        let mut entries = Vec::new();

        // 1. Momentum baseline
        let mom = self.run_backtest(&cfg)?;
        entries.push(report_to_arena_entry(
            "momentum_20d",
            "Momentum 20D",
            "baseline",
            true,
            &mom,
            "20-bar causal price momentum over top 25 tickers",
        ));

        // 2. Dynamically discover registered production models, with legacy fallback entries
        let mut prod_candidates: Vec<(String, String, std::path::PathBuf)> = Vec::new();
        let mut seen_ids: Vec<String> = Vec::new();
        let mut reg_prod: Vec<ModelVersion> = self
            .state
            .list_models()
            .unwrap_or_default()
            .into_iter()
            .filter(|m| m.track == ModelTrack::Production)
            .collect();
        reg_prod.sort_by(|a, b| a.version_id.cmp(&b.version_id));
        for m in reg_prod {
            let primary = self
                .config
                .artifacts_dir
                .join(&m.bundle_dir)
                .join("oos_predictions.parquet");
            let p = if primary.is_file() {
                primary
            } else {
                self.config
                    .artifacts_dir
                    .join("models")
                    .join(&m.version_id)
                    .join("oos_predictions.parquet")
            };
            let label = format!("{} (Prod)", Self::humanize_model_label(&m.version_id));
            seen_ids.push(m.version_id.clone());
            prod_candidates.push((m.version_id, label, p));
        }
        for (id, label) in [
            ("xgboost_v001", "XGBoost v001 (Prod)"),
            ("lightgbm_v001", "LightGBM v001 (Prod)"),
        ] {
            if !seen_ids.iter().any(|s| s == id) {
                prod_candidates.push((
                    id.to_string(),
                    label.to_string(),
                    self.config
                        .artifacts_dir
                        .join("models")
                        .join(id)
                        .join("oos_predictions.parquet"),
                ));
            }
        }
        for (id, label, p) in prod_candidates {
            if p.is_file() {
                match load_oos_parquet(&p) {
                    Ok(rows) if !rows.is_empty() => {
                        let bars = self.load_bars_for_oos(&rows);
                        let rep = replay_oos_predictions(&bars, &rows, &cfg, 0.45);
                        entries.push(report_to_arena_entry(
                            &id,
                            &label,
                            "production",
                            true,
                            &rep,
                            &format!("OOS replay ({} predictions)", rows.len()),
                        ));
                    }
                    Ok(_) => entries.push(unavailable_arena_entry(
                        &id,
                        &label,
                        "production",
                        "oos_predictions.parquet has 0 rows",
                    )),
                    Err(e) => entries.push(unavailable_arena_entry(
                        &id,
                        &label,
                        "production",
                        &format!("Failed to read OOS parquet: {e}"),
                    )),
                }
            } else {
                entries.push(unavailable_arena_entry(
                    &id,
                    &label,
                    "production",
                    &format!("Artifact not found: {}", p.display()),
                ));
            }
        }

        // 3. Research model from snapshot
        let meta = self.snapshot_meta()?;
        let res_id = meta
            .active_research_model_id
            .clone()
            .unwrap_or_else(|| "idx_multimodal_lgbm_v1".to_string());
        let res_label = if res_id == "idx_multimodal_lgbm_v1" {
            "IDX Multimodal LGBM (Research)".to_string()
        } else {
            format!("{res_id} (Research)")
        };
        let res_rows = self.snapshot.research_oos_rows(Some(&res_id))?;
        if res_rows.is_empty() {
            entries.push(unavailable_arena_entry(
                &res_id,
                &res_label,
                "research",
                "No research_oos_replay rows in folium_snapshot.db",
            ));
        } else {
            let mapped: Vec<OosPredRow> = res_rows
                .into_iter()
                .map(|r| OosPredRow {
                    date: r.date,
                    ticker: r.ticker,
                    fold_id: r.fold_id,
                    p_loss: r.p_loss,
                    p_neutral: r.p_neutral,
                    p_profit: r.p_profit,
                    alpha_z: r.alpha_z,
                })
                .collect();
            let bars = self.load_bars_for_oos(&mapped);
            let rep = replay_oos_predictions(&bars, &mapped, &cfg, 0.45);
            entries.push(report_to_arena_entry(
                &res_id,
                &res_label,
                "research",
                true,
                &rep,
                &format!("Snapshot research replay ({} rows)", mapped.len()),
            ));
        }

        Ok(entries)
    }

    fn humanize_model_label(version_id: &str) -> String {
    let mut parts = version_id.split('_');
    let Some(first) = parts.next() else {
        return version_id.to_string();
    };
    let head = match first {
        "xgboost" => "XGBoost".to_string(),
        "lightgbm" => "LightGBM".to_string(),
        "neural" => "Neural".to_string(),
        "ensemble" => "Ensemble".to_string(),
        "autoencoder" => "Autoencoder".to_string(),
        other => {
            let mut ch = other.chars();
            match ch.next() {
                Some(c) => c.to_uppercase().collect::<String>() + ch.as_str(),
                None => String::new(),
            }
        }
    };
    let rest: Vec<&str> = parts.collect();
    if rest.is_empty() {
        head
    } else {
        format!("{head} {}", rest.join(" "))
    }
}

    pub fn export_ledger_csv(&self) -> AppResult<String> {
        let entries = self.state.load_ledger_entries("paper_default")?;
        let fills = self.state.list_fills("paper_default", 10_000)?;
        let fill_map: HashMap<String, FillRecord> =
            fills.into_iter().map(|f| (f.fill_id.clone(), f)).collect();

        let mut out = String::from(
            "seq,entry_id,account_id,fill_id,entry_type,ticker,shares_delta,cash_delta_idr,unit_price_idr,order_id,side,fill_shares,execution_price_idr,commission_idr,tax_idr,levy_idr,slippage_idr,executed_at,notes,created_at\n",
        );
        for e in entries {
            let unit_px = e
                .unit_price_sen
                .map(|s| format!("{:.2}", sen_to_idr(s)))
                .unwrap_or_default();
            let (oid, side, f_sh, exec_px, comm, tax, levy, slip, exec_at) = match e
                .fill_id
                .as_deref()
                .and_then(|fid| fill_map.get(fid))
            {
                Some(f) => (
                    f.order_id.as_str(),
                    f.side.as_str(),
                    f.quantity_shares.to_string(),
                    format!("{:.2}", sen_to_idr(f.execution_price_sen)),
                    format!("{:.2}", sen_to_idr(f.commission_sen)),
                    format!("{:.2}", sen_to_idr(f.tax_sen)),
                    format!("{:.2}", sen_to_idr(f.levy_sen)),
                    format!("{:.2}", sen_to_idr(f.slippage_sen)),
                    f.executed_at.as_str(),
                ),
                None => ("", "", String::new(), String::new(), String::new(), String::new(), String::new(), String::new(), ""),
            };
            let row = [
                e.seq.to_string(),
                csv_escape(&e.entry_id),
                csv_escape(&e.account_id),
                csv_escape(e.fill_id.as_deref().unwrap_or("")),
                csv_escape(&e.entry_type),
                csv_escape(e.ticker.as_deref().unwrap_or("")),
                e.shares_delta.to_string(),
                format!("{:.2}", sen_to_idr(e.cash_delta_sen)),
                unit_px,
                csv_escape(oid),
                csv_escape(side),
                f_sh,
                exec_px,
                comm,
                tax,
                levy,
                slip,
                csv_escape(exec_at),
                csv_escape(&e.notes),
                csv_escape(&e.created_at),
            ]
            .join(",");
            out.push_str(&row);
            out.push('\n');
        }
        Ok(out)
    }

    pub fn export_dataset(&self, out_path: &std::path::Path) -> AppResult<usize> {
        let tickers = self.market.get_available_tickers()?;
        let mut panels = Vec::new();
        for tk in tickers {
            if let Ok(bars) = self.market.load_ohlcv(&tk, None) {
                if bars.len() >= LOOKBACK_BARS_REQUIRED {
                    panels.push((tk, bars));
                }
            }
        }
        Ok(export_dataset_parquet(&panels, out_path)?)
    }

    pub fn list_models(&self) -> AppResult<Vec<ModelVersion>> {
        Ok(self.state.list_models()?)
    }

    pub fn promote_model(&self, version_id: &str, actor: &str, reason: &str) -> AppResult<ModelVersion> {
        match self.state.promote_model(version_id, actor, reason) {
            Ok(m) => {
                if let Ok(mut g) = self.prod_model.lock() {
                    *g = None;
                }
                Ok(m)
            }
            Err(StorageError::Domain(DomainError::ResearchTrackBlocked(id))) => {
                Err(AppError::Forbidden(format!(
                    "Research track model '{}' cannot be promoted to production",
                    id
                )))
            }
            Err(StorageError::NotFound(m)) => Err(AppError::NotFound(m)),
            Err(e) => Err(AppError::Storage(e)),
        }
    }

    pub fn archive_model(&self, version_id: &str, actor: &str, reason: &str) -> AppResult<ModelVersion> {
        match self.state.archive_model(version_id, actor, reason) {
            Ok(m) => {
                if let Ok(mut g) = self.prod_model.lock() {
                    *g = None;
                }
                Ok(m)
            }
            Err(StorageError::NotFound(m)) => Err(AppError::NotFound(m)),
            Err(e) => Err(AppError::Storage(e)),
        }
    }

    pub fn snapshot_meta(&self) -> AppResult<SnapshotMeta> {
        Ok(self.snapshot.meta()?)
    }

    pub fn snapshot_ksei(&self, symbol: &str, months: usize) -> AppResult<Vec<KseiFlowDelta>> {
        Ok(self.snapshot.ksei(symbol, months)?)
    }

    pub fn snapshot_screener(
        &self,
        in_idx500: bool,
        min_adv20: f64,
        limit: usize,
    ) -> AppResult<Vec<ScreenerPitRow>> {
        Ok(self.snapshot.screener(in_idx500, min_adv20, limit)?)
    }

    pub fn snapshot_macro(&self, days: usize) -> AppResult<Vec<MacroRegimeRow>> {
        Ok(self.snapshot.macro_recent(days)?)
    }

    pub async fn sync_ticker(&self, ticker: &str) -> AppResult<usize> {
        let client = MarketFeedClient::new()?;
        let bars = client.fetch_yahoo_daily(ticker, "6mo").await?;
        let n = self.market.save_prices(ticker, &bars)?;
        Ok(n)
    }

    pub fn migrate_legacy(&self) -> AppResult<String> {
        self.market.migrate()?;
        self.state.migrate()?;
        let rows = self.market.row_count().unwrap_or(0);
        let init_sen = (self.config.initial_capital_idr * (SEN_PER_IDR as f64)).round() as i64;
        self.state.ensure_default_account(init_sen)?;

        // Seed sector mapping for major LQ45 issuers if empty
        let sectors = [
            ("BBCA.JK", "Financials"), ("BBRI.JK", "Financials"), ("BMRI.JK", "Financials"),
            ("BBNI.JK", "Financials"), ("TLKM.JK", "Telecom"), ("ASII.JK", "Industrials"),
            ("UNVR.JK", "Consumer"), ("ICBP.JK", "Consumer"), ("INDF.JK", "Consumer"),
            ("KLBF.JK", "Healthcare"), ("ADRO.JK", "Energy"), ("PTBA.JK", "Energy"),
            ("MEDC.JK", "Energy"), ("PGAS.JK", "Energy"), ("ANTM.JK", "Materials"),
            ("MDKA.JK", "Materials"), ("SMGR.JK", "Materials"), ("BRPT.JK", "Materials"),
            ("AMRT.JK", "Consumer"), ("CPIN.JK", "Consumer"), ("GGRM.JK", "Consumer"),
            ("HMSP.JK", "Consumer"), ("UNTR.JK", "Industrials"), ("TOWR.JK", "Telecom"),
        ];
        for (tk, sec) in sectors {
            if let Ok(Some(f)) = self.market.load_fundamentals(tk) {
                if f.sector.is_none() {
                    let _ = self.market.seed_sector(tk, sec);
                }
            }
        }
        Ok(format!(
            "Migration complete (idempotent). ihsg_trading.db rows={rows}, folium_state.db ready."
        ))
    }
}

fn ewm_span(vals: &[f64], span: usize) -> Vec<f64> {
    let n = vals.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 {
        return out;
    }
    let alpha = 2.0 / ((span as f64) + 1.0);
    out[0] = vals[0];
    for i in 1..n {
        out[i] = alpha * vals[i] + (1.0 - alpha) * out[i - 1];
    }
    out
}

fn compute_technicals(
    bars: &[OhlcvBar],
) -> (TechnicalSnapshot, Vec<Option<f64>>, Vec<Option<f64>>) {
    if bars.is_empty() {
        return (TechnicalSnapshot::default(), Vec::new(), Vec::new());
    }
    let closes: Vec<f64> = bars.iter().map(|b| b.close).collect();
    let sma_5_series: Vec<Option<f64>> = sma(&closes, 5)
        .into_iter()
        .map(|v| v.filter(|x| x.is_finite()))
        .collect();
    let sma_20_series: Vec<Option<f64>> = sma(&closes, 20)
        .into_iter()
        .map(|v| v.filter(|x| x.is_finite()))
        .collect();

    let sma_5 = sma_5_series.last().copied().flatten();
    let sma_20 = sma_20_series.last().copied().flatten();

    let feats = compute_features_single(bars);
    let last_feat = feats.last();
    let last_close = bars.last().map(|b| b.close).unwrap_or(0.0);

    let rsi_14 = last_feat.map(|f| f[22]).filter(|v| v.is_finite());
    let atr_14 = last_feat
        .map(|f| f[24] * last_close)
        .filter(|v| v.is_finite());
    let vol_20d_ann = last_feat
        .map(|f| f[21] * 252.0_f64.sqrt() * 100.0)
        .filter(|v| v.is_finite());

    let (macd, macd_signal, macd_hist) = if closes.len() >= 26 {
        let ema12 = ewm_span(&closes, 12);
        let ema26 = ewm_span(&closes, 26);
        let macd_line: Vec<f64> = ema12.iter().zip(ema26.iter()).map(|(a, b)| a - b).collect();
        let sig_line = ewm_span(&macd_line, 9);
        let m = macd_line.last().copied().filter(|v| v.is_finite());
        let s = sig_line.last().copied().filter(|v| v.is_finite());
        let h = match (m, s) {
            (Some(mv), Some(sv)) if (mv - sv).is_finite() => Some(mv - sv),
            _ => None,
        };
        (m, s, h)
    } else {
        (None, None, None)
    };

    let (bb_upper, bb_lower) = if let (Some(mean), true) = (sma_20, closes.len() >= 20) {
        let seg = &closes[(closes.len() - 20)..];
        let var = seg.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / 19.0;
        let std = var.sqrt();
        let up = mean + 2.0 * std;
        let lo = mean - 2.0 * std;
        (
            if up.is_finite() { Some(up) } else { None },
            if lo.is_finite() { Some(lo) } else { None },
        )
    } else {
        (None, None)
    };

    let snap = TechnicalSnapshot {
        rsi_14,
        macd,
        macd_signal,
        macd_hist,
        sma_5,
        sma_20,
        atr_14,
        bb_upper,
        bb_lower,
        vol_20d_ann,
    };
    (snap, sma_5_series, sma_20_series)
}

fn csv_escape(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') || s.contains('\r') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn report_to_arena_entry(
    strategy_id: &str,
    label: &str,
    track: &str,
    available: bool,
    rep: &BacktestReport,
    notes: &str,
) -> ArenaEntry {
    ArenaEntry {
        strategy_id: strategy_id.to_string(),
        label: label.to_string(),
        track: track.to_string(),
        available,
        total_return_pct: rep.metrics.total_return_pct,
        cagr_pct: rep.metrics.cagr_pct,
        sharpe: rep.metrics.sharpe_ratio,
        sortino: rep.metrics.sortino_ratio,
        max_drawdown_pct: rep.metrics.max_drawdown_pct,
        win_rate: rep.metrics.win_rate_pct,
        profit_factor: rep.metrics.profit_factor.unwrap_or(0.0),
        n_trades: rep.metrics.n_trades,
        folds: rep.folds.clone(),
        notes: notes.to_string(),
    }
}

fn unavailable_arena_entry(
    strategy_id: &str,
    label: &str,
    track: &str,
    notes: &str,
) -> ArenaEntry {
    ArenaEntry {
        strategy_id: strategy_id.to_string(),
        label: label.to_string(),
        track: track.to_string(),
        available: false,
        total_return_pct: 0.0,
        cagr_pct: 0.0,
        sharpe: 0.0,
        sortino: 0.0,
        max_drawdown_pct: 0.0,
        win_rate: 0.0,
        profit_factor: 0.0,
        n_trades: 0,
        folds: Vec::new(),
        notes: notes.to_string(),
    }
}
