use std::collections::{HashMap, HashSet};
use std::sync::{mpsc, Arc};

use folium_app::{
    FoliumApp, HealthStatus, OrderPreviewResponse, PortfolioSummary, RiskStatus, ScannerSignal,
    TickerInspectData,
};
use folium_backtest::{ArenaEntry, BacktestConfig, BacktestReport};
use folium_domain::{
    FillRecord, KseiFlowDelta, MacroRegimeRow, ModelVersion, OhlcvBar, ScreenerPitRow, Side,
    SnapshotMeta,
};

use crate::format::{sort_screener_rows, CmdUniverse, SortKey};
use crate::theme::ObsidianTheme;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Screen {
    Cmd,
    Scan,
    Inspect,
    Portfolio,
    Backtest,
    System,
}

impl Screen {
    pub fn from_name(s: &str) -> Self {
        match s.trim().to_lowercase().as_str() {
            "scan" | "scanner" | "2" => Screen::Scan,
            "inspect" | "3" => Screen::Inspect,
            "portfolio" | "4" => Screen::Portfolio,
            "backtest" | "5" => Screen::Backtest,
            "system" | "6" => Screen::System,
            _ => Screen::Cmd,
        }
    }

    pub fn index(self) -> usize {
        match self {
            Screen::Cmd => 1,
            Screen::Scan => 2,
            Screen::Inspect => 3,
            Screen::Portfolio => 4,
            Screen::Backtest => 5,
            Screen::System => 6,
        }
    }

    pub fn next(self) -> Self {
        match self {
            Screen::Cmd => Screen::Scan,
            Screen::Scan => Screen::Inspect,
            Screen::Inspect => Screen::Portfolio,
            Screen::Portfolio => Screen::Backtest,
            Screen::Backtest => Screen::System,
            Screen::System => Screen::Cmd,
        }
    }

    pub fn prev(self) -> Self {
        match self {
            Screen::Cmd => Screen::System,
            Screen::Scan => Screen::Cmd,
            Screen::Inspect => Screen::Scan,
            Screen::Portfolio => Screen::Inspect,
            Screen::Backtest => Screen::Portfolio,
            Screen::System => Screen::Backtest,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TuiBackendMode {
    Daemon,
    Local,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScanMode {
    PitResearch,
    LiveOnnx,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderField {
    Ticker,
    Side,
    Lots,
    Price,
}

impl OrderField {
    pub(crate) fn next(self) -> Self {
        match self {
            OrderField::Ticker => OrderField::Side,
            OrderField::Side => OrderField::Lots,
            OrderField::Lots => OrderField::Price,
            OrderField::Price => OrderField::Ticker,
        }
    }

    pub(crate) fn prev(self) -> Self {
        match self {
            OrderField::Ticker => OrderField::Price,
            OrderField::Side => OrderField::Ticker,
            OrderField::Lots => OrderField::Side,
            OrderField::Price => OrderField::Lots,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TuiLaunchOptions {
    pub daemon_only: bool,
    pub local_only: bool,
    pub daemon_url: String,
    pub snapshot: Option<String>,
}

pub struct OrderModal {
    pub open: bool,
    pub focused_field: OrderField,
    pub ticker: String,
    pub side: Side,
    pub lots_input: String,
    pub price_input: String,
    pub locked_research: bool,
    pub preview: Option<OrderPreviewResponse>,
    pub status_msg: String,
}

#[derive(Debug, Clone)]
pub(crate) struct WatchlistEntry {
    pub(crate) symbol: String,
    pub(crate) sector: Option<String>,
    pub(crate) close_idr: f64,
    pub(crate) adv20_idr: Option<f64>,
    pub(crate) ret_20d: Option<f64>,
    pub(crate) factor_rank_pct: Option<f64>,
    pub(crate) smart_vs_retail_d3m: Option<f64>,
    pub(crate) alpha_z: Option<f64>,
    pub(crate) is_live: bool,
}

pub(crate) enum BgResult {
    Arena(Vec<ArenaEntry>, Option<Box<BacktestReport>>),
    LiveSignals(Vec<ScannerSignal>),
}

pub struct TuiState {
    pub screen: Screen,
    pub mode: TuiBackendMode,
    pub active_ticker: String,
    pub cmd_selected_idx: usize,
    pub cmd_universe: CmdUniverse,
    pub filter_query: String,
    pub portfolio_cand_idx: usize,
    pub portfolio_buy_only: bool,
    pub scan_mode: ScanMode,
    pub sort_key: SortKey,
    pub selected_idx: usize,
    pub show_tape: bool,
    pub status_line: String,
    pub app: Arc<FoliumApp>,
    pub theme: ObsidianTheme,
    pub health_cache: HealthStatus,
    pub market_date_range: (Option<String>, Option<String>),
    pub live_ticker_set: HashSet<String>,
    pub snapshot_meta: SnapshotMeta,
    pub screener_rows: Vec<ScreenerPitRow>,
    pub screener_in_idx500: bool,
    pub live_signals: Vec<ScannerSignal>,
    pub macro_rows: Vec<MacroRegimeRow>,
    pub ksei_rows: Vec<KseiFlowDelta>,
    pub scan_ksei_rows: Vec<KseiFlowDelta>,
    pub scan_live_ohlcv: Vec<OhlcvBar>,
    pub cmd_spotlight: Option<TickerInspectData>,
    pub cmd_spotlight_cache: HashMap<String, TickerInspectData>,
    pub cmd_spotlight_ksei: Vec<KseiFlowDelta>,
    pub inspect_data: Option<TickerInspectData>,
    pub crosshair_idx: Option<usize>,
    pub portfolio: Option<PortfolioSummary>,
    pub recent_fills: Vec<FillRecord>,
    pub arena_entries: Vec<ArenaEntry>,
    pub arena_selected_idx: usize,
    pub backtest_report: Option<BacktestReport>,
    pub models: Vec<ModelVersion>,
    pub system_selected_idx: usize,
    pub risk_status: RiskStatus,
    pub modal: OrderModal,
    pub help_open: bool,
    pub prompt_mode: bool,
    pub prompt_input: String,
    pub should_quit: bool,
    bg_tx: mpsc::Sender<BgResult>,
    bg_rx: mpsc::Receiver<BgResult>,
    pub loading_arena: bool,
    pub loading_signals: bool,
    interactive: bool,
}

impl TuiState {
    pub fn new(app: Arc<FoliumApp>, mode: TuiBackendMode) -> Self {
        let theme = ObsidianTheme::from_env();
        let health_cache = app.health();
        let market_date_range = app.market.date_range().unwrap_or((None, None));
        let snapshot_meta = app.snapshot_meta().unwrap_or(SnapshotMeta {
            available: false,
            data_as_of: None,
            built_at_utc: None,
            idx_survivorship_note: None,
            active_research_model_id: None,
        });
        let sort_key = SortKey::Rank;
        let mut screener_rows = app.snapshot_screener(true, 0.0, 100).unwrap_or_default();
        sort_screener_rows(&mut screener_rows, sort_key);
        let macro_rows = app.snapshot_macro(5).unwrap_or_default();
        let market_tickers = app.market.get_available_tickers().unwrap_or_default();
        let live_ticker_set: HashSet<String> = market_tickers.iter().cloned().collect();

        // Default CMD cursor to the first screener row with live local OHLCV so the spotlight renders immediately.
        let cmd_selected_idx = screener_rows
            .iter()
            .position(|r| live_ticker_set.contains(&r.symbol))
            .unwrap_or(0);
        let active_ticker = screener_rows
            .get(cmd_selected_idx)
            .map(|r| r.symbol.clone())
            .or_else(|| market_tickers.first().cloned())
            .unwrap_or_else(|| "BBCA.JK".to_string());

        let ksei_rows = app.snapshot_ksei(&active_ticker, 12).unwrap_or_default();
        let scan_ksei_rows = screener_rows
            .first()
            .map(|r| app.snapshot_ksei(&r.symbol, 12).unwrap_or_default())
            .unwrap_or_default();
        let inspect_data = app.inspect_ticker(&active_ticker, 120).ok();
        let cmd_spotlight = if live_ticker_set.contains(&active_ticker) {
            inspect_data.clone()
        } else {
            None
        };
        let mut cmd_spotlight_cache = HashMap::new();
        if let Some(ref d) = cmd_spotlight {
            cmd_spotlight_cache.insert(active_ticker.clone(), d.clone());
        }
        let cmd_spotlight_ksei = ksei_rows.clone();
        let models = app.list_models().unwrap_or_default();
        let portfolio = app.portfolio_summary().ok();
        let recent_fills = app.state.list_fills("paper_default", 20).unwrap_or_default();
        let risk_status = app.risk_status().unwrap_or_else(|_| RiskStatus {
            kill_switch_active: app.is_kill_switch_active(),
            drawdown_pct: 0.0,
            max_drawdown_stop: app.config.risk.max_drawdown_stop * 100.0,
            daily_pnl_pct: 0.0,
            daily_loss_limit: app.config.risk.daily_loss_limit * 100.0,
            recent_events: Vec::new(),
        });

        let (bg_tx, bg_rx) = mpsc::channel();
        Self {
            screen: Screen::Cmd,
            mode,
            active_ticker: active_ticker.clone(),
            cmd_selected_idx,
            cmd_universe: CmdUniverse::All,
            filter_query: String::new(),
            portfolio_cand_idx: 0,
            portfolio_buy_only: true,
            scan_mode: ScanMode::PitResearch,
            sort_key,
            selected_idx: 0,
            show_tape: true,
            status_line: "Ready".into(),
            app,
            theme,
            health_cache,
            market_date_range,
            live_ticker_set,
            snapshot_meta,
            screener_rows,
            screener_in_idx500: true,
            live_signals: Vec::new(),
            macro_rows,
            ksei_rows,
            scan_ksei_rows,
            scan_live_ohlcv: Vec::new(),
            cmd_spotlight,
            cmd_spotlight_cache,
            cmd_spotlight_ksei,
            inspect_data,
            crosshair_idx: None,
            portfolio,
            recent_fills,
            arena_entries: Vec::new(),
            arena_selected_idx: 0,
            backtest_report: None,
            models,
            system_selected_idx: 0,
            risk_status,
            modal: OrderModal {
                open: false,
                focused_field: OrderField::Lots,
                ticker: active_ticker,
                side: Side::Buy,
                lots_input: "1".into(),
                price_input: "9000".into(),
                locked_research: false,
                preview: None,
                status_msg: String::new(),
            },
            help_open: false,
            prompt_mode: false,
            prompt_input: String::new(),
            should_quit: false,
            bg_tx,
            bg_rx,
            loading_arena: false,
            loading_signals: false,
            interactive: false,
        }
    }

    pub fn refresh_health(&mut self) {
        let prev_model = self.health_cache.prod_model.clone();
        let prev_contract = self.health_cache.prod_model_contract.clone();
        let prev_rows = self.health_cache.price_rows;
        let prev_range = self.market_date_range.clone();
        self.health_cache = self.app.health();
        self.market_date_range = self.app.market.date_range().unwrap_or((None, None));
        if self.health_cache.prod_model != prev_model
            || self.health_cache.prod_model_contract != prev_contract
            || self.health_cache.price_rows != prev_rows
            || self.market_date_range != prev_range
        {
            self.cmd_spotlight_cache.clear();
        }
    }

    pub fn clear_cmd_spotlight_cache(&mut self) {
        self.cmd_spotlight_cache.clear();
    }

    pub fn refresh_ticker(&mut self, ticker: String) {
        let tk = if ticker.trim().is_empty() {
            return;
        } else {
            let u = ticker.trim().to_uppercase();
            if u.ends_with(".JK") || u.starts_with('^') {
                u
            } else {
                format!("{u}.JK")
            }
        };
        self.active_ticker = tk.clone();
        self.ksei_rows = self.app.snapshot_ksei(&tk, 12).unwrap_or_default();
        self.inspect_data = self.app.inspect_ticker(&tk, 120).ok();
        self.crosshair_idx = None;
        self.status_line = format!("Ticker -> {tk}");
    }

    pub fn refresh_cmd_spotlight(&mut self) {
        let wl = self.cmd_watchlist();
        let Some(entry) = wl.get(self.cmd_selected_idx) else {
            self.cmd_spotlight = None;
            self.cmd_spotlight_ksei.clear();
            return;
        };
        let sym = entry.symbol.clone();
        self.cmd_spotlight_ksei = self.app.snapshot_ksei(&sym, 12).unwrap_or_default();
        self.cmd_spotlight = if self.live_ticker_set.contains(&sym) {
            if let Some(cached) = self.cmd_spotlight_cache.get(&sym) {
                Some(cached.clone())
            } else if let Ok(data) = self.app.inspect_ticker(&sym, 60) {
                self.cmd_spotlight_cache.insert(sym, data.clone());
                Some(data)
            } else {
                None
            }
        } else {
            None
        };
    }

    pub fn refresh_scan_ksei(&mut self) {
        if self.scan_mode == ScanMode::PitResearch {
            let rows = self.filtered_screener_rows();
            self.scan_ksei_rows = rows
                .get(self.selected_idx)
                .map(|r| self.app.snapshot_ksei(&r.symbol, 12).unwrap_or_default())
                .unwrap_or_default();
            self.scan_live_ohlcv.clear();
        } else {
            let sigs = self.filtered_live_signals();
            self.scan_live_ohlcv = sigs
                .get(self.selected_idx)
                .and_then(|s| self.app.market.load_ohlcv(&s.ticker, Some(60)).ok())
                .unwrap_or_default();
        }
    }

    /// Sort live signals BUY-first (IDX long-only) and optionally restrict to BUY rows.
    /// Returns `(candidates, showing_fallback_all)` when `portfolio_buy_only` finds 0 BUY signals.
    pub fn filtered_portfolio_candidates(&self) -> (Vec<&ScannerSignal>, bool) {
        let mut all: Vec<&ScannerSignal> = self.live_signals.iter().collect();
        all.sort_by(|a, b| {
            let rank = |s: &str| match s {
                "BUY" => 0u8,
                "HOLD" => 1u8,
                _ => 2u8,
            };
            rank(&a.signal).cmp(&rank(&b.signal)).then_with(|| {
                b.score_pct
                    .partial_cmp(&a.score_pct)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
        });
        if self.portfolio_buy_only {
            let buys: Vec<&ScannerSignal> = all
                .iter()
                .copied()
                .filter(|s| s.signal == "BUY")
                .collect();
            if !buys.is_empty() {
                return (buys, false);
            }
            return (all, true);
        }
        (all, false)
    }

    pub fn filtered_screener_rows(&self) -> Vec<&ScreenerPitRow> {
        let q = self.filter_query.trim().to_uppercase();
        self.screener_rows
            .iter()
            .filter(|r| {
                if q.is_empty() {
                    true
                } else {
                    r.symbol.to_uppercase().contains(&q)
                        || r.sector
                            .as_deref()
                            .map(|s| s.to_uppercase().contains(&q))
                            .unwrap_or(false)
                }
            })
            .collect()
    }

    pub fn filtered_live_signals(&self) -> Vec<&ScannerSignal> {
        let q = self.filter_query.trim().to_uppercase();
        self.live_signals
            .iter()
            .filter(|s| q.is_empty() || s.ticker.to_uppercase().contains(&q))
            .collect()
    }

    pub fn cycle_cmd_universe(&mut self) {
        self.cmd_universe = self.cmd_universe.next();
        self.cmd_selected_idx = 0;
        self.refresh_cmd_spotlight();
        self.status_line = format!("CMD universe: {}", self.cmd_universe.label());
    }

    pub fn jump_active_list(&mut self, delta: isize) {
        match self.screen {
            Screen::Cmd => {
                let len = self.cmd_watchlist().len();
                if len > 0 {
                    let next = (self.cmd_selected_idx as isize + delta)
                        .clamp(0, (len - 1) as isize) as usize;
                    if next != self.cmd_selected_idx {
                        self.cmd_selected_idx = next;
                        self.refresh_cmd_spotlight();
                    }
                }
            }
            Screen::Scan => {
                let len = self.scan_row_len();
                if len > 0 {
                    let next = (self.selected_idx as isize + delta)
                        .clamp(0, (len - 1) as isize) as usize;
                    if next != self.selected_idx {
                        self.selected_idx = next;
                        self.refresh_scan_ksei();
                    }
                }
            }
            Screen::Portfolio => {
                let len = self.filtered_portfolio_candidates().0.len();
                if len > 0 {
                    self.portfolio_cand_idx = (self.portfolio_cand_idx as isize + delta)
                        .clamp(0, (len - 1) as isize) as usize;
                }
            }
            Screen::Backtest => {
                let len = self.arena_entries.len();
                if len > 0 {
                    self.arena_selected_idx = (self.arena_selected_idx as isize + delta)
                        .clamp(0, (len - 1) as isize) as usize;
                }
            }
            Screen::System => {
                let len = self.models.len();
                if len > 0 {
                    self.system_selected_idx = (self.system_selected_idx as isize + delta)
                        .clamp(0, (len - 1) as isize) as usize;
                }
            }
            Screen::Inspect => {
                let len = self.inspect_data.as_ref().map(|d| d.ohlcv.len()).unwrap_or(0);
                if len > 0 {
                    let cur = self.crosshair_idx.unwrap_or(len - 1) as isize;
                    self.crosshair_idx = Some((cur + delta).clamp(0, (len - 1) as isize) as usize);
                }
            }
        }
    }

    pub fn cycle_sort(&mut self) {
        self.sort_key = self.sort_key.next();
        sort_screener_rows(&mut self.screener_rows, self.sort_key);
        self.selected_idx = 0;
        self.cmd_selected_idx = 0;
        self.refresh_cmd_spotlight();
        self.refresh_scan_ksei();
        self.status_line = format!("Sorted by {}", self.sort_key.label());
    }

    pub fn refresh_screener(&mut self) {
        self.screener_rows = self
            .app
            .snapshot_screener(self.screener_in_idx500, 0.0, 100)
            .unwrap_or_default();
        sort_screener_rows(&mut self.screener_rows, self.sort_key);
        self.selected_idx = 0;
        self.cmd_selected_idx = self
            .cmd_selected_idx
            .min(self.screener_rows.len().saturating_sub(1));
        self.refresh_scan_ksei();
        self.refresh_cmd_spotlight();
    }

    pub fn refresh_live_signals(&mut self) {
        self.live_signals = self.app.scan_signals(100).unwrap_or_default();
        self.selected_idx = 0;
        self.portfolio_cand_idx = 0;
        self.refresh_scan_ksei();
    }

    pub fn refresh_portfolio(&mut self) {
        self.portfolio = self.app.portfolio_summary().ok();
        self.recent_fills = self.app.state.list_fills("paper_default", 30).unwrap_or_default();
        self.refresh_risk();
        self.refresh_health();
    }

    pub fn refresh_risk(&mut self) {
        if let Ok(rs) = self.app.risk_status() {
            self.risk_status = rs;
        }
    }

    pub fn refresh_models(&mut self) {
        self.models = self.app.list_models().unwrap_or_default();
        if !self.models.is_empty() {
            self.system_selected_idx = self.system_selected_idx.min(self.models.len() - 1);
        } else {
            self.system_selected_idx = 0;
        }
    }

    pub fn set_interactive(&mut self, interactive: bool) {
        self.interactive = interactive;
    }

    pub fn poll_background(&mut self) -> bool {
        let mut updated = false;
        while let Ok(msg) = self.bg_rx.try_recv() {
            updated = true;
            match msg {
                BgResult::Arena(entries, rep) => {
                    self.loading_arena = false;
                    if !entries.is_empty() {
                        self.arena_entries = entries;
                        self.arena_selected_idx = self
                            .arena_selected_idx
                            .min(self.arena_entries.len().saturating_sub(1));
                    }
                    if let Some(report) = rep {
                        self.backtest_report = Some(*report);
                    }
                    self.status_line =
                        format!("Arena ready ({} strategies)", self.arena_entries.len());
                }
                BgResult::LiveSignals(sigs) => {
                    self.loading_signals = false;
                    self.live_signals = sigs;
                    self.selected_idx = 0;
                    self.portfolio_cand_idx = 0;
                    self.refresh_scan_ksei();
                    self.status_line =
                        format!("Live ONNX ready ({} tickers)", self.live_signals.len());
                }
            }
        }
        updated
    }

    pub fn spawn_arena_load(&mut self) {
        if self.interactive {
            if self.loading_arena {
                return;
            }
            self.loading_arena = true;
            self.status_line = "Loading Walk-Forward Arena...".into();
            let app = Arc::clone(&self.app);
            let tx = self.bg_tx.clone();
            std::thread::spawn(move || {
                let entries = app.run_arena().unwrap_or_default();
                let rep = app.run_backtest(&BacktestConfig::default()).ok().map(Box::new);
                let _ = tx.send(BgResult::Arena(entries, rep));
            });
        } else {
            if self.arena_entries.is_empty() {
                if let Ok(entries) = self.app.run_arena() {
                    self.arena_entries = entries;
                    self.arena_selected_idx = 0;
                }
            }
            if self.backtest_report.is_none() {
                if let Ok(rep) = self.app.run_backtest(&BacktestConfig::default()) {
                    self.backtest_report = Some(rep);
                }
            }
        }
    }

    pub fn spawn_live_signals_load(&mut self) {
        if self.interactive {
            if self.loading_signals {
                return;
            }
            self.loading_signals = true;
            self.status_line = "Scanning Live ONNX signals...".into();
            let app = Arc::clone(&self.app);
            let tx = self.bg_tx.clone();
            std::thread::spawn(move || {
                let sigs = app.scan_signals(100).unwrap_or_default();
                let _ = tx.send(BgResult::LiveSignals(sigs));
            });
        } else {
            self.refresh_live_signals();
        }
    }

    pub fn ensure_backtest(&mut self) {
        if self.arena_entries.is_empty() || self.backtest_report.is_none() {
            self.spawn_arena_load();
        }
    }

    pub fn ensure_screen_data(&mut self, scr: Screen) {
        match scr {
            Screen::Cmd => self.refresh_portfolio(),
            Screen::Scan => {
                if self.scan_mode == ScanMode::LiveOnnx && self.live_signals.is_empty() {
                    self.spawn_live_signals_load();
                } else {
                    self.refresh_scan_ksei();
                }
            }
            Screen::Inspect => {
                if self.inspect_data.is_none() {
                    self.inspect_data = self.app.inspect_ticker(&self.active_ticker, 120).ok();
                }
            }
            Screen::Portfolio => {
                self.refresh_portfolio();
                if self
                    .portfolio
                    .as_ref()
                    .map(|p| p.positions.is_empty())
                    .unwrap_or(true)
                    && self.live_signals.is_empty()
                {
                    self.spawn_live_signals_load();
                }
            }
            Screen::Backtest => self.ensure_backtest(),
            Screen::System => {
                self.refresh_models();
                self.refresh_risk();
                self.refresh_health();
            }
        }
    }

    pub(crate) fn cmd_watchlist(&self) -> Vec<WatchlistEntry> {
        let q = self.filter_query.trim().to_uppercase();
        if !self.screener_rows.is_empty() {
            return self
                .screener_rows
                .iter()
                .filter(|r| match self.cmd_universe {
                    CmdUniverse::All => true,
                    CmdUniverse::LiveOnly => self.live_ticker_set.contains(&r.symbol),
                    CmdUniverse::Idx500 => r.in_idx500,
                })
                .filter(|r| {
                    q.is_empty()
                        || r.symbol.to_uppercase().contains(&q)
                        || r.sector
                            .as_deref()
                            .map(|s| s.to_uppercase().contains(&q))
                            .unwrap_or(false)
                })
                .map(|r| WatchlistEntry {
                    symbol: r.symbol.clone(),
                    sector: r.sector.clone(),
                    close_idr: r.close_idr,
                    adv20_idr: r.adv20_idr,
                    ret_20d: r.ret_20d,
                    factor_rank_pct: r.factor_rank_pct,
                    smart_vs_retail_d3m: r.smart_vs_retail_d3m,
                    alpha_z: r.alpha_z,
                    is_live: self.live_ticker_set.contains(&r.symbol),
                })
                .collect();
        }
        let latest = self.app.market.get_latest_prices().unwrap_or_default();
        let mut tickers: Vec<String> = self.live_ticker_set.iter().cloned().collect();
        tickers.sort();
        tickers
            .into_iter()
            .filter(|sym| q.is_empty() || sym.to_uppercase().contains(&q))
            .map(|sym| {
                let close_idr = latest.get(&sym).map(|b| b.close).unwrap_or(0.0);
                WatchlistEntry {
                    symbol: sym,
                    sector: None,
                    close_idr,
                    adv20_idr: None,
                    ret_20d: None,
                    factor_rank_pct: None,
                    smart_vs_retail_d3m: None,
                    alpha_z: None,
                    is_live: true,
                }
            })
            .collect()
    }

    pub(crate) fn scan_row_len(&self) -> usize {
        match self.scan_mode {
            ScanMode::PitResearch => self.filtered_screener_rows().len(),
            ScanMode::LiveOnnx => self.filtered_live_signals().len(),
        }
    }

    pub(crate) fn open_order_modal(&mut self, ticker: String, price_idr: f64, locked_research: bool) {
        let kill_active = self.app.is_kill_switch_active();
        let status_msg = if locked_research {
            "RESEARCH ONLY: Snapshot/research signal - live execution blocked".to_string()
        } else if kill_active {
            "KILL-SWITCH ACTIVE: Pre-trade gateway will block execution".to_string()
        } else {
            "Press [p] to run fail-closed risk preview".to_string()
        };
        self.modal = OrderModal {
            open: true,
            focused_field: OrderField::Lots,
            ticker,
            side: Side::Buy,
            lots_input: "1".into(),
            price_input: format!("{:.0}", price_idr.max(1.0)),
            locked_research,
            preview: None,
            status_msg,
        };
    }
}
