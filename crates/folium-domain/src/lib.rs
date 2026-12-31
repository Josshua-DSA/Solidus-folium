use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const LOT_SIZE: i64 = 100;
pub const SEN_PER_IDR: i64 = 100;
pub const RESEARCH_AS_OF_TAG: &str = "2026-12-28";

#[derive(Debug, Error)]
pub enum DomainError {
    #[error("invalid ticker: {0}")]
    InvalidTicker(String),
    #[error("invalid lot quantity {0}: must be strictly positive multiple of 100 shares")]
    InvalidQuantity(i64),
    #[error("invalid price {0}: must be finite and > 0")]
    InvalidPrice(String),
    #[error("price Rp {price_idr} does not align with IDX tick size Rp {tick_idr}")]
    InvalidTick { price_idr: i64, tick_idr: i64 },
    #[error("invalid side: {0}")]
    InvalidSide(String),
    #[error("research track model '{0}' cannot execute live orders or be promoted")]
    ResearchTrackBlocked(String),
    #[error("config error: {0}")]
    Config(String),
    #[error("validation error: {0}")]
    Validation(String),
}

pub type DomainResult<T> = Result<T, DomainError>;

#[inline]
pub fn idr_to_sen(idr: f64) -> DomainResult<i64> {
    if !idr.is_finite() || idr <= 0.0 {
        return Err(DomainError::InvalidPrice(format!("{idr}")));
    }
    Ok((idr * (SEN_PER_IDR as f64)).round() as i64)
}

#[inline]
pub fn idr_signed_to_sen(idr: f64) -> i64 {
    (idr * (SEN_PER_IDR as f64)).round() as i64
}

#[inline]
pub fn sen_to_idr(sen: i64) -> f64 {
    (sen as f64) / (SEN_PER_IDR as f64)
}

pub fn round_half_even_i64(val: f64) -> i64 {
    val.round_ties_even() as i64
}

pub fn validate_ticker(ticker: &str) -> DomainResult<String> {
    let t = ticker.trim().to_uppercase();
    if t.is_empty() {
        return Err(DomainError::InvalidTicker(ticker.to_string()));
    }
    Ok(t)
}

pub fn validate_idx_quantity(quantity_shares: i64) -> DomainResult<()> {
    if quantity_shares <= 0 || quantity_shares % LOT_SIZE != 0 {
        return Err(DomainError::InvalidQuantity(quantity_shares));
    }
    Ok(())
}

/// IDX Fraksi Harga brackets (in whole IDR).
pub fn idx_tick_size_idr(price_idr: i64) -> i64 {
    if price_idr < 200 {
        1
    } else if price_idr < 500 {
        2
    } else if price_idr < 2_000 {
        5
    } else if price_idr < 5_000 {
        10
    } else {
        25
    }
}

pub fn validate_idx_tick_sen(price_sen: i64) -> DomainResult<()> {
    if price_sen <= 0 {
        return Err(DomainError::InvalidPrice(format!("{}", sen_to_idr(price_sen))));
    }
    if price_sen % SEN_PER_IDR != 0 {
        return Err(DomainError::InvalidPrice(format!(
            "fractional IDR price {} not aligned to IDX tick",
            sen_to_idr(price_sen)
        )));
    }
    let price_idr = price_sen / SEN_PER_IDR;
    let tick_idr = idx_tick_size_idr(price_idr);
    if price_idr % tick_idr != 0 {
        return Err(DomainError::InvalidTick {
            price_idr,
            tick_idr,
        });
    }
    Ok(())
}

pub fn round_to_idx_tick_sen(price_idr: f64) -> DomainResult<i64> {
    if !price_idr.is_finite() || price_idr <= 0.0 {
        return Err(DomainError::InvalidPrice(format!("{price_idr}")));
    }
    let whole = price_idr.round() as i64;
    let tick = idx_tick_size_idr(whole.max(1));
    let rounded = ((whole + tick / 2) / tick) * tick;
    Ok(rounded.max(1) * SEN_PER_IDR)
}

/// IDX auto-reject (ARA/ARB) daily limit fraction by previous close.
pub fn idx_auto_reject_limit_pct(prev_close_idr: f64) -> f64 {
    if prev_close_idr < 200.0 {
        0.35
    } else if prev_close_idr <= 5_000.0 {
        0.25
    } else {
        0.20
    }
}

pub fn is_idx_ara_locked(bar: &OhlcvBar, prev_close: f64) -> bool {
    if !prev_close.is_finite()
        || prev_close <= 0.0
        || !bar.close.is_finite()
        || bar.close <= 0.0
        || !bar.high.is_finite()
    {
        return false;
    }
    let limit = idx_auto_reject_limit_pct(prev_close);
    let tick = idx_tick_size_idr(bar.close.round().max(1.0) as i64) as f64;
    bar.close >= prev_close * (1.0 + limit - 0.005) && (bar.high - bar.close).abs() <= tick
}

pub fn is_idx_arb_locked(bar: &OhlcvBar, prev_close: f64) -> bool {
    if !prev_close.is_finite()
        || prev_close <= 0.0
        || !bar.close.is_finite()
        || bar.close <= 0.0
        || !bar.low.is_finite()
    {
        return false;
    }
    let limit = idx_auto_reject_limit_pct(prev_close);
    let tick = idx_tick_size_idr(bar.close.round().max(1.0) as i64) as f64;
    bar.close <= prev_close * (1.0 - limit + 0.005) && (bar.close - bar.low).abs() <= tick
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Side {
    Buy,
    Sell,
}

impl Side {
    pub fn as_str(&self) -> &'static str {
        match self {
            Side::Buy => "BUY",
            Side::Sell => "SELL",
        }
    }

    pub fn parse(s: &str) -> DomainResult<Self> {
        match s.trim().to_uppercase().as_str() {
            "BUY" => Ok(Side::Buy),
            "SELL" => Ok(Side::Sell),
            other => Err(DomainError::InvalidSide(other.to_string())),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelTrack {
    Production,
    Research,
}

impl ModelTrack {
    pub fn as_str(&self) -> &'static str {
        match self {
            ModelTrack::Production => "production",
            ModelTrack::Research => "research",
        }
    }

    pub fn parse(s: &str) -> DomainResult<Self> {
        match s.trim().to_lowercase().as_str() {
            "production" => Ok(ModelTrack::Production),
            "research" => Ok(ModelTrack::Research),
            other => Err(DomainError::Validation(format!("unknown model track: {other}"))),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OhlcvBar {
    pub date: String,
    pub ticker: String,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: i64,
    pub log_return: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntradayBar {
    pub timestamp: String,
    pub ticker: String,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fundamentals {
    pub ticker: String,
    pub pe: Option<f64>,
    pub pb: Option<f64>,
    pub dividend_yield: Option<f64>,
    pub roe: Option<f64>,
    pub der: Option<f64>,
    pub eps: Option<f64>,
    pub market_cap: Option<f64>,
    pub sector: Option<String>,
    pub last_updated: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Account {
    pub account_id: String,
    pub name: String,
    pub mode: String,
    pub currency: String,
    pub initial_cash_sen: i64,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrderRequest {
    pub account_id: String,
    pub ticker: String,
    pub side: Side,
    pub order_type: String,
    pub quantity_shares: i64,
    pub requested_price_sen: i64,
    pub price_source: String,
    pub price_timestamp: String,
    pub strategy_id: Option<String>,
    pub model_version_id: Option<String>,
    pub idempotency_key: Option<String>,
    pub preview_token: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FillRecord {
    pub fill_id: String,
    pub order_id: String,
    pub account_id: String,
    pub ticker: String,
    pub side: Side,
    pub quantity_shares: i64,
    pub execution_price_sen: i64,
    pub commission_sen: i64,
    pub tax_sen: i64,
    pub levy_sen: i64,
    /// Audit-only attribution; NEVER deducted separately from cash.
    pub slippage_sen: i64,
    pub executed_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LedgerEntry {
    pub seq: i64,
    pub entry_id: String,
    pub account_id: String,
    pub fill_id: Option<String>,
    pub entry_type: String,
    pub ticker: Option<String>,
    pub shares_delta: i64,
    pub cash_delta_sen: i64,
    pub unit_price_sen: Option<i64>,
    pub notes: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelVersion {
    pub version_id: String,
    pub model_type: String,
    pub version_num: i64,
    pub track: ModelTrack,
    pub stage: String,
    pub runtime_format: String,
    pub opset_version: i64,
    pub bundle_dir: String,
    pub manifest_sha256: String,
    pub artifact_sha256: String,
    pub feature_schema_hash: String,
    pub created_at: String,
    pub promoted_at: Option<String>,
    pub oos_f1_macro: Option<f64>,
    pub oos_auc_ovr: Option<f64>,
    pub oos_log_loss: Option<f64>,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotMeta {
    pub available: bool,
    pub data_as_of: Option<String>,
    pub built_at_utc: Option<String>,
    pub idx_survivorship_note: Option<String>,
    pub active_research_model_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KseiFlowDelta {
    pub symbol: String,
    pub code: String,
    pub date: String,
    pub avail_date: String,
    pub sector: Option<String>,
    pub foreign_pct: f64,
    pub foreign_inst_pct: f64,
    pub local_inst_pct: f64,
    pub local_retail_pct: f64,
    pub foreign_d1m: Option<f64>,
    pub foreign_d3m: Option<f64>,
    pub foreign_inst_d1m: Option<f64>,
    pub local_retail_d1m: Option<f64>,
    pub smart_vs_retail_d3m: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScreenerPitRow {
    pub symbol: String,
    pub market: String,
    pub in_idx500: bool,
    pub sector: Option<String>,
    pub price_date: String,
    pub close_idr: f64,
    pub adv20_idr: Option<f64>,
    pub ret_20d: Option<f64>,
    pub ret_60d: Option<f64>,
    pub period: Option<String>,
    pub avail_date: Option<String>,
    pub avail_source: Option<String>,
    pub roe_ann: Option<f64>,
    pub net_margin: Option<f64>,
    pub debt_to_equity: Option<f64>,
    pub rev_yoy: Option<f64>,
    pub earn_yoy: Option<f64>,
    pub ocf_to_net_income: Option<f64>,
    pub earnings_yield_pit: Option<f64>,
    pub ey_quarantined: bool,
    pub foreign_d3m: Option<f64>,
    pub smart_vs_retail_d3m: Option<f64>,
    pub factor_rank_pct: Option<f64>,
    pub currency_switched: bool,
    pub detected_currency: Option<String>,
    pub revenue_quarantined: bool,
    pub research_model_id: Option<String>,
    pub research_date: Option<String>,
    pub alpha_z: Option<f64>,
    pub confidence_1_5: Option<i64>,
    pub top_drivers: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MacroRegimeRow {
    pub date: String,
    pub avail_date: String,
    pub usdidr_mid: Option<f64>,
    pub usdidr_ret_20d: Option<f64>,
    pub eido_ret_20d: Option<f64>,
    pub eido_flow_pct_20d: Option<f64>,
    pub idx_etf_flow_pct_20d: Option<f64>,
    pub brent_ret_20d: Option<f64>,
    pub gld_ret_20d: Option<f64>,
    pub pihps_trad_mom_21d: Option<f64>,
    pub us_10y_2y_spread: Option<f64>,
    pub regime_tag: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiskPolicy {
    pub max_position_pct: f64,
    pub max_sector_pct: f64,
    pub max_drawdown_stop: f64,
    pub daily_loss_limit: f64,
    pub max_portfolio_var_95: f64,
    pub max_quote_age_secs: i64,
}

impl Default for RiskPolicy {
    fn default() -> Self {
        Self {
            max_position_pct: 0.10,
            max_sector_pct: 0.30,
            max_drawdown_stop: -0.15,
            daily_loss_limit: -0.03,
            max_portfolio_var_95: -0.02,
            max_quote_age_secs: 604_800, // 7d default for local EOD cache
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", content = "payload")]
pub enum DomainEvent {
    PriceTick {
        ticker: String,
        price_idr: f64,
        timestamp: String,
    },
    OrderFilled {
        fill_id: String,
        order_id: String,
        ticker: String,
        side: Side,
        quantity_shares: i64,
        execution_price_idr: f64,
    },
    PortfolioUpdated {
        account_id: String,
        nav_idr: f64,
        cash_idr: f64,
    },
    RiskAlert {
        severity: String,
        message: String,
    },
    SyncProgress {
        ticker: String,
        done: usize,
        total: usize,
    },
    BacktestProgress {
        pct: u8,
        step: String,
    },
    Ping,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FoliumConfig {
    pub market_db_path: PathBuf,
    pub state_db_path: PathBuf,
    pub snapshot_db_path: PathBuf,
    pub artifacts_dir: PathBuf,
    pub token_path: PathBuf,
    pub risk: RiskPolicy,
    pub initial_capital_idr: f64,
    pub commission_buy_pct: f64,
    pub commission_sell_pct: f64,
    pub sell_tax_pct: f64,
    pub bei_levy_pct: f64,
    pub slippage_pct: f64,
}

#[derive(Debug, Deserialize, Default)]
struct RawYamlConfig {
    #[serde(default)]
    risk: Option<RawRisk>,
    #[serde(default)]
    backtest: Option<RawBacktest>,
}

#[derive(Debug, Deserialize, Default)]
struct RawRisk {
    max_position_pct: Option<f64>,
    max_sector_pct: Option<f64>,
    max_drawdown_stop: Option<f64>,
    daily_loss_limit: Option<f64>,
    max_portfolio_var_95: Option<f64>,
}

#[derive(Debug, Deserialize, Default)]
struct RawBacktest {
    initial_capital: Option<f64>,
    commission_pct: Option<f64>,
    slippage_pct: Option<f64>,
}

pub fn resolve_folium_home() -> PathBuf {
    if let Ok(env_home) = std::env::var("FOLIUM_HOME") {
        let p = PathBuf::from(env_home);
        if !p.as_os_str().is_empty() {
            return p;
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        if cwd.join("data").is_dir() && cwd.join("config").join("config.yaml").is_file() {
            return cwd;
        }
    }
    // Check binary grandparent if symlinked from target/release/folium
    if let Ok(exe) = std::env::current_exe() {
        if let Ok(canon) = std::fs::canonicalize(exe) {
            for anc in canon.ancestors().skip(1) {
                if anc.join("data").is_dir() && anc.join("config").join("config.yaml").is_file() {
                    return anc.to_path_buf();
                }
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".folium");
    }
    PathBuf::from(".")
}

impl FoliumConfig {
    pub fn load_from_home(home: &Path) -> Self {
        let mut risk = RiskPolicy::default();
        let mut initial_capital_idr = 100_000_000.0;
        let mut commission_pct = 0.0015;
        let mut slippage_pct = 0.0005;

        let yaml_path = home.join("config").join("config.yaml");
        if let Ok(text) = std::fs::read_to_string(yaml_path) {
            if let Ok(raw) = serde_yaml::from_str::<RawYamlConfig>(&text) {
                if let Some(r) = raw.risk {
                    if let Some(v) = r.max_position_pct {
                        risk.max_position_pct = v;
                    }
                    if let Some(v) = r.max_sector_pct {
                        risk.max_sector_pct = v;
                    }
                    if let Some(v) = r.max_drawdown_stop {
                        risk.max_drawdown_stop = -v.abs();
                    }
                    if let Some(v) = r.daily_loss_limit {
                        risk.daily_loss_limit = -v.abs();
                    }
                    if let Some(v) = r.max_portfolio_var_95 {
                        risk.max_portfolio_var_95 = -v.abs();
                    }
                }
                if let Some(b) = raw.backtest {
                    if let Some(v) = b.initial_capital {
                        initial_capital_idr = v;
                    }
                    if let Some(v) = b.commission_pct {
                        commission_pct = v;
                    }
                    if let Some(v) = b.slippage_pct {
                        slippage_pct = v;
                    }
                }
            }
        }

        let data_dir = home.join("data");
        Self {
            market_db_path: data_dir.join("ihsg_trading.db"),
            state_db_path: data_dir.join("folium_state.db"),
            snapshot_db_path: data_dir.join("folium_snapshot.db"),
            artifacts_dir: home.join("artifacts"),
            token_path: home.join(".folium_daemon.token"),
            risk,
            initial_capital_idr,
            commission_buy_pct: commission_pct,
            commission_sell_pct: commission_pct,
            sell_tax_pct: 0.0010,
            bei_levy_pct: 0.00043,
            slippage_pct,
        }
    }

    pub fn load_default() -> Self {
        let home = resolve_folium_home();
        Self::load_from_home(&home)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idx_lot_validation_rejects_invalid() {
        assert!(validate_idx_quantity(100).is_ok());
        assert!(validate_idx_quantity(1500).is_ok());
        assert!(validate_idx_quantity(0).is_err());
        assert!(validate_idx_quantity(-100).is_err());
        assert!(validate_idx_quantity(150).is_err());
    }

    #[test]
    fn idx_tick_brackets() {
        assert_eq!(idx_tick_size_idr(100), 1);
        assert_eq!(idx_tick_size_idr(350), 2);
        assert_eq!(idx_tick_size_idr(1_200), 5);
        assert_eq!(idx_tick_size_idr(3_500), 10);
        assert_eq!(idx_tick_size_idr(9_850), 25);

        assert!(validate_idx_tick_sen(9_850 * SEN_PER_IDR).is_ok());
        assert!(validate_idx_tick_sen(9_855 * SEN_PER_IDR).is_err());
        assert!(validate_idx_tick_sen(351 * SEN_PER_IDR).is_err());
        assert_eq!(round_to_idx_tick_sen(9_860.0).unwrap(), 9_850 * SEN_PER_IDR);
    }

    #[test]
    fn ticker_and_track_validation() {
        assert_eq!(validate_ticker(" bbca.jk ").unwrap(), "BBCA.JK");
        assert!(validate_ticker("   ").is_err());
        assert_eq!(ModelTrack::parse("research").unwrap(), ModelTrack::Research);
        assert!(ModelTrack::parse("unknown").is_err());
    }

    #[test]
    fn idx_auto_reject_tiers_and_locks() {
        assert!((idx_auto_reject_limit_pct(150.0) - 0.35).abs() < 1e-12);
        assert!((idx_auto_reject_limit_pct(1_000.0) - 0.25).abs() < 1e-12);
        assert!((idx_auto_reject_limit_pct(5_000.0) - 0.25).abs() < 1e-12);
        assert!((idx_auto_reject_limit_pct(9_000.0) - 0.20).abs() < 1e-12);

        let bar = |open, high, low, close| OhlcvBar {
            date: "2026-12-28".into(),
            ticker: "BBCA.JK".into(),
            open,
            high,
            low,
            close,
            volume: 100_000,
            log_return: None,
        };

        let ara_bar = bar(1_100.0, 1_250.0, 1_090.0, 1_250.0);
        let normal_bar = bar(1_000.0, 1_060.0, 995.0, 1_050.0);
        assert!(is_idx_ara_locked(&ara_bar, 1_000.0));
        assert!(!is_idx_ara_locked(&normal_bar, 1_000.0));
        assert!(!is_idx_ara_locked(&ara_bar, 0.0));
        assert!(!is_idx_ara_locked(&ara_bar, -100.0));
        assert!(!is_idx_ara_locked(&ara_bar, f64::NAN));
        assert!(!is_idx_ara_locked(&ara_bar, f64::INFINITY));

        let arb_bar = bar(800.0, 810.0, 750.0, 750.0);
        let bounced_bar = bar(780.0, 790.0, 720.0, 750.0);
        assert!(is_idx_arb_locked(&arb_bar, 1_000.0));
        assert!(!is_idx_arb_locked(&bounced_bar, 1_000.0));
        assert!(!is_idx_arb_locked(&arb_bar, 0.0));
        assert!(!is_idx_arb_locked(&arb_bar, -100.0));
        assert!(!is_idx_arb_locked(&arb_bar, f64::NAN));

        let zero_bar = bar(0.0, 0.0, 0.0, 0.0);
        assert!(!is_idx_ara_locked(&zero_bar, 1_000.0));
        assert!(!is_idx_arb_locked(&zero_bar, 1_000.0));
        let nan_high_bar = bar(1_100.0, f64::NAN, 1_090.0, 1_250.0);
        let nan_low_bar = bar(800.0, 810.0, f64::NAN, 750.0);
        assert!(!is_idx_ara_locked(&nan_high_bar, 1_000.0));
        assert!(!is_idx_arb_locked(&nan_low_bar, 1_000.0));
    }
}
