mod arena;
mod execution;
mod market;

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use chrono::Utc;
use folium_backtest::BacktestConfig;
use folium_domain::{
    DomainError, FoliumConfig, Fundamentals, IntradayBar, KseiFlowDelta, MacroRegimeRow,
    ModelVersion, OhlcvBar, ScreenerPitRow, Side, SnapshotMeta, SEN_PER_IDR,
};
use folium_execution::TransactionCostModel;
use folium_market_feed::{jats_session_status, MarketFeedClient};
use folium_ml::ProductionModel;
use folium_risk::{DriftAlert, PreTradeRiskGateway};
use folium_storage::{MarketRepo, ResearchSignalRow, RiskAuditEvent, SnapshotRepo, StateRepo, StorageError};
use serde::{Deserialize, Serialize};
use thiserror::Error;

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
    #[serde(default)]
    pub prod_model_contract: Option<String>,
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
    #[serde(default)]
    pub meta_confidence: Option<f64>,
    #[serde(default)]
    pub uncertainty: Option<f64>,
    #[serde(default)]
    pub model_contract: Option<String>,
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
    pub ml_meta_confidence: Option<f64>,
    #[serde(default)]
    pub ml_uncertainty: Option<f64>,
    #[serde(default)]
    pub ml_contract: Option<String>,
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

type ScanCacheEntry = ((String, String, usize), Vec<ScannerSignal>);
type ArenaCacheEntry = (String, Vec<folium_backtest::ArenaEntry>);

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
    v2_ctx_cache: Mutex<Option<(String, Arc<market::V2MarketContext>)>>,
    scan_cache: Mutex<Option<ScanCacheEntry>>,
    arena_cache: Mutex<Option<ArenaCacheEntry>>,
    arena_lock: Mutex<()>,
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
            v2_ctx_cache: Mutex::new(None),
            scan_cache: Mutex::new(None),
            arena_cache: Mutex::new(None),
            arena_lock: Mutex::new(()),
        })
    }

    pub(crate) fn clear_market_caches(&self) {
        if let Ok(mut g) = self.v2_ctx_cache.lock() {
            *g = None;
        }
        if let Ok(mut g) = self.scan_cache.lock() {
            *g = None;
        }
        if let Ok(mut g) = self.arena_cache.lock() {
            *g = None;
        }
    }

    pub fn try_load_production_model(&self) -> Option<Arc<ProductionModel>> {
        let mut guard = self.prod_model.lock().ok()?;
        let Some(rec) = self.state.get_active_production_model().ok().flatten() else {
            *guard = None;
            return None;
        };
        if let Some(cached) = guard.as_ref() {
            if cached.version_id == rec.version_id {
                return Some(cached.clone());
            }
        }
        match ProductionModel::load_verified(&rec, &self.config.artifacts_dir, false) {
            Ok(loaded) => {
                let arc = Arc::new(loaded);
                *guard = Some(arc.clone());
                Some(arc)
            }
            Err(e) => {
                tracing::warn!("production model load gate failed closed: {e}");
                *guard = None;
                None
            }
        }
    }

    pub fn health(&self) -> HealthStatus {
        let (rows, tickers, db_ok) = match (self.market.row_count(), self.market.get_available_tickers()) {
            (Ok(r), Ok(t)) => (r, t.len(), true),
            _ => (0, 0, false),
        };
        let (prod_model, prod_model_contract) = match self.state.get_active_production_model().ok().flatten() {
            Some(m) => {
                let contract = if m.feature_schema_hash == folium_features::v2::FEATURE_SCHEMA_HASH_V2 {
                    "v2"
                } else {
                    "v1"
                };
                (Some(m.version_id), Some(contract.to_string()))
            }
            None => (None, None),
        };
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
            prod_model_contract,
            snapshot_available: self.snapshot.is_available(),
            jats_label: label.to_string(),
            jats_open: open,
            clock_wib: clock,
        }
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
                if let Ok(mut g) = self.scan_cache.lock() {
                    *g = None;
                }
                if let Ok(mut g) = self.arena_cache.lock() {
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
                if let Ok(mut g) = self.scan_cache.lock() {
                    *g = None;
                }
                if let Ok(mut g) = self.arena_cache.lock() {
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
        self.clear_market_caches();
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
