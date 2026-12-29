pub mod charts;
pub mod theme;

use std::collections::{BTreeMap, HashSet};
use std::io::{self, IsTerminal};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use folium_app::{
    AppError, BacktestRequest, FoliumApp, HealthStatus, OrderPreviewRequest, OrderPreviewResponse,
    PortfolioSummary, RiskStatus, ScannerSignal, TickerInspectData,
};
use folium_backtest::{render_html_report, ArenaEntry, BacktestConfig, BacktestReport};
use folium_domain::{
    sen_to_idr, FillRecord, KseiFlowDelta, MacroRegimeRow, ModelTrack, ModelVersion,
    ScreenerPitRow, Side, SnapshotMeta,
};
use folium_market_feed::jats_session_status;
use ratatui::backend::{CrosstermBackend, TestBackend};
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Cell, Clear, Paragraph, Row, Table, Wrap};
use ratatui::{Frame, Terminal};
use theme::SpotifyTheme;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortKey {
    Rank,
    AlphaZ,
    Ksei3m,
    Ret20d,
}

impl SortKey {
    pub fn next(self) -> Self {
        match self {
            SortKey::Rank => SortKey::AlphaZ,
            SortKey::AlphaZ => SortKey::Ksei3m,
            SortKey::Ksei3m => SortKey::Ret20d,
            SortKey::Ret20d => SortKey::Rank,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            SortKey::Rank => "Rank",
            SortKey::AlphaZ => "AlphaZ",
            SortKey::Ksei3m => "KSEI 3M",
            SortKey::Ret20d => "20D Ret",
        }
    }
}

pub fn fmt_idr_int(v: f64) -> String {
    if !v.is_finite() {
        return "--".into();
    }
    let neg = v < 0.0;
    let digits = format!("{:.0}", v.abs());
    let mut out = String::with_capacity(digits.len() + digits.len() / 3 + 1);
    if neg {
        out.push('-');
    }
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

pub fn fmt_idr_compact(v: f64) -> String {
    if !v.is_finite() {
        return "Rp --".into();
    }
    let neg = v < 0.0;
    let av = v.abs();
    let body = if av >= 1_000_000_000_000.0 {
        format!("Rp {:.2}T", av / 1_000_000_000_000.0)
    } else if av >= 1_000_000_000.0 {
        format!("Rp {:.2}B", av / 1_000_000_000.0)
    } else if av >= 1_000_000.0 {
        format!("Rp {:.2}M", av / 1_000_000.0)
    } else {
        format!("Rp {}", fmt_idr_int(av))
    };
    if neg {
        format!("-{body}")
    } else {
        body
    }
}

pub fn fmt_adv_compact(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_finite() && x > 0.0 => {
            if x >= 1_000_000_000_000.0 {
                format!("{:.1}T", x / 1_000_000_000_000.0)
            } else if x >= 1_000_000_000.0 {
                format!("{:.1}B", x / 1_000_000_000.0)
            } else if x >= 1_000_000.0 {
                format!("{:.0}M", x / 1_000_000.0)
            } else if x >= 1_000.0 {
                format!("{:.0}K", x / 1_000.0)
            } else {
                format!("{x:.0}")
            }
        }
        _ => "--".into(),
    }
}

fn short_str(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let count = s.chars().count();
    if count <= max_chars {
        s.to_string()
    } else if max_chars <= 2 {
        s.chars().take(max_chars).collect()
    } else {
        let mut out: String = s.chars().take(max_chars - 1).collect();
        out.push('.');
        out
    }
}

fn visible_window(selected: usize, total: usize, viewport_rows: usize) -> (usize, usize) {
    if total == 0 || viewport_rows == 0 {
        return (0, 0);
    }
    if total <= viewport_rows {
        return (0, total);
    }
    let sel = selected.min(total - 1);
    let half = viewport_rows / 2;
    let start = sel.saturating_sub(half).min(total - viewport_rows);
    (start, start + viewport_rows)
}

fn format_audit_details(raw: &str) -> String {
    if let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(raw) {
        let mut parts = Vec::new();
        if let Some(a) = map.get("active").and_then(|v| v.as_bool()) {
            parts.push(if a { "active=true" } else { "active=false" }.to_string());
        }
        if let Some(actor) = map.get("actor").and_then(|v| v.as_str()) {
            parts.push(format!("by {actor}"));
        }
        if let Some(reason) = map.get("reason").and_then(|v| v.as_str()) {
            if !reason.is_empty() {
                parts.push(reason.to_string());
            }
        }
        if !parts.is_empty() {
            return parts.join(" | ");
        }
    }
    raw.to_string()
}

fn sort_screener_rows(rows: &mut [ScreenerPitRow], key: SortKey) {
    rows.sort_by(|a, b| {
        let val = |r: &ScreenerPitRow| -> Option<f64> {
            match key {
                SortKey::Rank => r.factor_rank_pct,
                SortKey::AlphaZ => r.alpha_z,
                SortKey::Ksei3m => r.smart_vs_retail_d3m,
                SortKey::Ret20d => r.ret_20d,
            }
        };
        match (val(a), val(b)) {
            (Some(x), Some(y)) => y
                .partial_cmp(&x)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.symbol.cmp(&b.symbol)),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => a.symbol.cmp(&b.symbol),
        }
    });
}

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
    fn next(self) -> Self {
        match self {
            OrderField::Ticker => OrderField::Side,
            OrderField::Side => OrderField::Lots,
            OrderField::Lots => OrderField::Price,
            OrderField::Price => OrderField::Ticker,
        }
    }

    fn prev(self) -> Self {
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
struct WatchlistEntry {
    symbol: String,
    sector: Option<String>,
    close_idr: f64,
    adv20_idr: Option<f64>,
    ret_20d: Option<f64>,
    factor_rank_pct: Option<f64>,
    smart_vs_retail_d3m: Option<f64>,
    alpha_z: Option<f64>,
    is_live: bool,
}

pub struct TuiState {
    pub screen: Screen,
    pub mode: TuiBackendMode,
    pub active_ticker: String,
    pub cmd_selected_idx: usize,
    pub scan_mode: ScanMode,
    pub sort_key: SortKey,
    pub selected_idx: usize,
    pub show_tape: bool,
    pub status_line: String,
    pub app: Arc<FoliumApp>,
    pub theme: SpotifyTheme,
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
    pub cmd_spotlight: Option<TickerInspectData>,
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
}

impl TuiState {
    pub fn new(app: Arc<FoliumApp>, mode: TuiBackendMode) -> Self {
        let theme = SpotifyTheme::from_env();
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

        Self {
            screen: Screen::Cmd,
            mode,
            active_ticker: active_ticker.clone(),
            cmd_selected_idx,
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
            cmd_spotlight,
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
        }
    }

    pub fn refresh_health(&mut self) {
        self.health_cache = self.app.health();
        self.market_date_range = self.app.market.date_range().unwrap_or((None, None));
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
            self.app.inspect_ticker(&sym, 60).ok()
        } else {
            None
        };
    }

    pub fn refresh_scan_ksei(&mut self) {
        if self.scan_mode == ScanMode::PitResearch {
            self.scan_ksei_rows = self
                .screener_rows
                .get(self.selected_idx)
                .map(|r| self.app.snapshot_ksei(&r.symbol, 12).unwrap_or_default())
                .unwrap_or_default();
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

    pub fn ensure_backtest(&mut self) {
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

    pub fn ensure_screen_data(&mut self, scr: Screen) {
        match scr {
            Screen::Cmd => self.refresh_portfolio(),
            Screen::Scan => {
                if self.scan_mode == ScanMode::LiveOnnx && self.live_signals.is_empty() {
                    self.refresh_live_signals();
                } else {
                    self.refresh_scan_ksei();
                }
            }
            Screen::Inspect => {
                if self.inspect_data.is_none() {
                    self.inspect_data = self.app.inspect_ticker(&self.active_ticker, 120).ok();
                }
            }
            Screen::Portfolio => self.refresh_portfolio(),
            Screen::Backtest => self.ensure_backtest(),
            Screen::System => {
                self.refresh_models();
                self.refresh_risk();
                self.refresh_health();
            }
        }
    }

    fn cmd_watchlist(&self) -> Vec<WatchlistEntry> {
        if !self.screener_rows.is_empty() {
            return self
                .screener_rows
                .iter()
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

    fn scan_row_len(&self) -> usize {
        match self.scan_mode {
            ScanMode::PitResearch => self.screener_rows.len(),
            ScanMode::LiveOnnx => self.live_signals.len(),
        }
    }

    fn open_order_modal(&mut self, ticker: String, price_idr: f64, locked_research: bool) {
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

struct TerminalGuard;
impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen);
    }
}

pub async fn probe_daemon(url: &str) -> bool {
    let client = match reqwest::Client::builder()
        .timeout(Duration::from_millis(150))
        .build()
    {
        Ok(c) => c,
        Err(_) => return false,
    };
    let health_url = format!("{}/health", url.trim_end_matches('/'));
    client
        .get(&health_url)
        .send()
        .await
        .map(|r| r.status().is_success())
        .unwrap_or(false)
}

pub fn render_snapshot(
    app: Arc<FoliumApp>,
    view: &str,
    width: u16,
    height: u16,
) -> anyhow::Result<String> {
    let mut state = TuiState::new(app, TuiBackendMode::Local);
    let scr = Screen::from_name(view);
    state.screen = scr;
    state.ensure_screen_data(scr);

    let backend = TestBackend::new(width, height);
    let mut terminal = Terminal::new(backend)?;
    terminal.draw(|f| draw_ui(f, &state))?;
    let buf = terminal.backend().buffer();
    let mut out = String::new();
    for y in 0..buf.area.height {
        for x in 0..buf.area.width {
            out.push_str(buf[(x, y)].symbol());
        }
        out.push('\n');
    }
    Ok(out)
}

pub async fn run_tui(app: Arc<FoliumApp>, opts: TuiLaunchOptions) -> anyhow::Result<()> {
    if let Some(view) = opts.snapshot {
        let text = render_snapshot(app, &view, 120, 36)?;
        print!("{text}");
        return Ok(());
    }

    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        eprintln!(
            "folium tui requires an interactive TTY (use --snapshot <view> for headless capture)"
        );
        std::process::exit(2);
    }

    let daemon_online = if opts.local_only {
        false
    } else {
        probe_daemon(&opts.daemon_url).await
    };
    if opts.daemon_only && !daemon_online {
        anyhow::bail!("daemon unreachable at {} (--daemon specified)", opts.daemon_url);
    }
    let mode = if daemon_online {
        TuiBackendMode::Daemon
    } else {
        TuiBackendMode::Local
    };

    let orig_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen);
        orig_hook(info);
    }));

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let _guard = TerminalGuard;

    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;
    let mut state = TuiState::new(app, mode);

    while !state.should_quit {
        terminal.draw(|f| draw_ui(f, &state))?;
        if event::poll(Duration::from_millis(250))? {
            if let Event::Key(key) = event::read()? {
                if key.kind == KeyEventKind::Press {
                    handle_key(&mut state, key.code, key.modifiers);
                }
            }
        }
    }
    Ok(())
}

fn write_export_file(
    artifacts_dir: &std::path::Path,
    filename: &str,
    content: &str,
) -> anyhow::Result<PathBuf> {
    let primary_dir = artifacts_dir.join("exports");
    if std::fs::create_dir_all(&primary_dir).is_ok() {
        let p = primary_dir.join(filename);
        if std::fs::write(&p, content).is_ok() {
            return Ok(p);
        }
    }
    let fallback = std::env::temp_dir().join(filename);
    std::fs::write(&fallback, content)?;
    Ok(fallback)
}

pub fn handle_key(state: &mut TuiState, code: KeyCode, mods: KeyModifiers) {
    if code == KeyCode::Char('c') && mods.contains(KeyModifiers::CONTROL) {
        state.should_quit = true;
        return;
    }

    if state.help_open {
        match code {
            KeyCode::Esc | KeyCode::Char('?') | KeyCode::Char('q') => {
                state.help_open = false;
            }
            _ => {}
        }
        return;
    }

    if state.prompt_mode {
        match code {
            KeyCode::Esc => {
                state.prompt_mode = false;
                state.prompt_input.clear();
            }
            KeyCode::Enter => {
                let tk = state.prompt_input.clone();
                state.prompt_mode = false;
                state.prompt_input.clear();
                state.refresh_ticker(tk);
                state.screen = Screen::Inspect;
            }
            KeyCode::Backspace => {
                state.prompt_input.pop();
            }
            KeyCode::Char(c) => state.prompt_input.push(c),
            _ => {}
        }
        return;
    }

    if state.modal.open {
        handle_order_modal_key(state, code);
        return;
    }

    match code {
        KeyCode::Char('q') => state.should_quit = true,
        KeyCode::Char('?') => state.help_open = true,
        KeyCode::Char('1') => {
            state.screen = Screen::Cmd;
            state.ensure_screen_data(Screen::Cmd);
        }
        KeyCode::Char('2') => {
            state.screen = Screen::Scan;
            state.ensure_screen_data(Screen::Scan);
        }
        KeyCode::Char('3') => {
            state.screen = Screen::Inspect;
            state.ensure_screen_data(Screen::Inspect);
        }
        KeyCode::Char('4') => {
            state.screen = Screen::Portfolio;
            state.ensure_screen_data(Screen::Portfolio);
        }
        KeyCode::Char('5') => {
            state.screen = Screen::Backtest;
            state.ensure_screen_data(Screen::Backtest);
        }
        KeyCode::Char('6') => {
            state.screen = Screen::System;
            state.ensure_screen_data(Screen::System);
        }
        KeyCode::Char('T') => state.show_tape = !state.show_tape,
        KeyCode::Char('/') => {
            state.prompt_mode = true;
            state.prompt_input.clear();
        }
        KeyCode::Char('o') => open_contextual_order_modal(state),

        // [1] CMD watchlist navigation & sort
        KeyCode::Down | KeyCode::Char('j') if state.screen == Screen::Cmd => {
            let len = state.cmd_watchlist().len();
            if len > 0 {
                let next = (state.cmd_selected_idx + 1).min(len - 1);
                if next != state.cmd_selected_idx {
                    state.cmd_selected_idx = next;
                    state.refresh_cmd_spotlight();
                }
            }
        }
        KeyCode::Up | KeyCode::Char('k') if state.screen == Screen::Cmd => {
            let next = state.cmd_selected_idx.saturating_sub(1);
            if next != state.cmd_selected_idx {
                state.cmd_selected_idx = next;
                state.refresh_cmd_spotlight();
            }
        }
        KeyCode::Char('s') if state.screen == Screen::Cmd => {
            state.cycle_sort();
        }
        KeyCode::Enter if state.screen == Screen::Cmd => {
            let wl = state.cmd_watchlist();
            if let Some(entry) = wl.get(state.cmd_selected_idx) {
                state.refresh_ticker(entry.symbol.clone());
                state.screen = Screen::Inspect;
            }
        }

        // [2] SCAN dual-mode, filter, sort, navigation
        KeyCode::Char('m') if state.screen == Screen::Scan => {
            state.scan_mode = match state.scan_mode {
                ScanMode::PitResearch => {
                    if state.live_signals.is_empty() {
                        state.refresh_live_signals();
                    }
                    ScanMode::LiveOnnx
                }
                ScanMode::LiveOnnx => ScanMode::PitResearch,
            };
            state.selected_idx = 0;
            state.refresh_scan_ksei();
            state.status_line = match state.scan_mode {
                ScanMode::PitResearch => "SCAN mode: PIT + Research Screener (replay only)".into(),
                ScanMode::LiveOnnx => "SCAN mode: Live ONNX / Production Signals".into(),
            };
        }
        KeyCode::Char('s')
            if state.screen == Screen::Scan && state.scan_mode == ScanMode::PitResearch =>
        {
            state.cycle_sort();
        }
        KeyCode::Char('f') if state.screen == Screen::Scan => {
            if state.scan_mode == ScanMode::PitResearch {
                state.screener_in_idx500 = !state.screener_in_idx500;
                state.refresh_screener();
                state.status_line = format!(
                    "Screener filter: {}",
                    if state.screener_in_idx500 {
                        "IDX500 only"
                    } else {
                        "All IDX"
                    }
                );
            }
        }
        KeyCode::Down | KeyCode::Char('j') if state.screen == Screen::Scan => {
            let len = state.scan_row_len();
            if len > 0 {
                let next = (state.selected_idx + 1).min(len - 1);
                if next != state.selected_idx {
                    state.selected_idx = next;
                    state.refresh_scan_ksei();
                }
            }
        }
        KeyCode::Up | KeyCode::Char('k') if state.screen == Screen::Scan => {
            let next = state.selected_idx.saturating_sub(1);
            if next != state.selected_idx {
                state.selected_idx = next;
                state.refresh_scan_ksei();
            }
        }
        KeyCode::Enter if state.screen == Screen::Scan => {
            let sym = match state.scan_mode {
                ScanMode::PitResearch => state
                    .screener_rows
                    .get(state.selected_idx)
                    .map(|r| r.symbol.clone()),
                ScanMode::LiveOnnx => state
                    .live_signals
                    .get(state.selected_idx)
                    .map(|s| s.ticker.clone()),
            };
            if let Some(tk) = sym {
                state.refresh_ticker(tk);
                state.screen = Screen::Inspect;
            }
        }

        // [3] INSPECT candlestick crosshair & refresh
        KeyCode::Left if state.screen == Screen::Inspect => {
            let len = state
                .inspect_data
                .as_ref()
                .map(|d| d.ohlcv.len())
                .unwrap_or(0);
            if len > 0 {
                state.crosshair_idx = Some(match state.crosshair_idx {
                    Some(i) => i.saturating_sub(1),
                    None => len - 1,
                });
            }
        }
        KeyCode::Right if state.screen == Screen::Inspect => {
            let len = state
                .inspect_data
                .as_ref()
                .map(|d| d.ohlcv.len())
                .unwrap_or(0);
            if len > 0 {
                state.crosshair_idx = Some(match state.crosshair_idx {
                    Some(i) => (i + 1).min(len - 1),
                    None => len - 1,
                });
            }
        }
        KeyCode::Char('c') if state.screen == Screen::Inspect => {
            state.crosshair_idx = None;
            state.status_line = "Crosshair cleared".into();
        }
        KeyCode::Char('r') if state.screen == Screen::Inspect => {
            let tk = state.active_ticker.clone();
            state.refresh_ticker(tk);
        }

        // [4] PORTFOLIO CSV export
        KeyCode::Char('e') if state.screen == Screen::Portfolio => {
            match state.app.export_ledger_csv() {
                Ok(csv) => match write_export_file(
                    &state.app.config.artifacts_dir,
                    "folium_ledger.csv",
                    &csv,
                ) {
                    Ok(path) => {
                        state.status_line = format!("Exported ledger CSV -> {}", path.display());
                    }
                    Err(e) => {
                        state.status_line = format!("Export failed: {e}");
                    }
                },
                Err(e) => {
                    state.status_line = format!("Export ledger error: {e}");
                }
            }
        }

        // [5] BACKTEST Arena navigation, run, HTML export
        KeyCode::Down | KeyCode::Char('j') if state.screen == Screen::Backtest => {
            if !state.arena_entries.is_empty() {
                state.arena_selected_idx =
                    (state.arena_selected_idx + 1).min(state.arena_entries.len() - 1);
            }
        }
        KeyCode::Up | KeyCode::Char('k') if state.screen == Screen::Backtest => {
            state.arena_selected_idx = state.arena_selected_idx.saturating_sub(1);
        }
        KeyCode::Char('r') if state.screen == Screen::Backtest => {
            state.ensure_backtest();
            let req = if let Some(entry) = state.arena_entries.get(state.arena_selected_idx) {
                if entry.strategy_id == "momentum_20d" {
                    BacktestRequest {
                        mode: Some("momentum".into()),
                        ..BacktestRequest::default()
                    }
                } else {
                    BacktestRequest {
                        mode: Some("oos_replay".into()),
                        model_id: Some(entry.strategy_id.clone()),
                        ..BacktestRequest::default()
                    }
                }
            } else {
                BacktestRequest::default()
            };
            match state.app.run_backtest_mode(&req) {
                Ok(rep) => {
                    state.status_line = format!(
                        "Backtest [{}] complete: Ret {:+.2}% | Sharpe {:.2} | {} folds",
                        rep.strategy,
                        rep.metrics.total_return_pct,
                        rep.metrics.sharpe_ratio,
                        rep.folds.len()
                    );
                    state.backtest_report = Some(rep);
                }
                Err(e) => {
                    state.status_line = format!("Backtest error: {e}");
                }
            }
        }
        KeyCode::Char('e') if state.screen == Screen::Backtest => {
            state.ensure_backtest();
            if let Some(ref rep) = state.backtest_report {
                let html = render_html_report(rep, &state.arena_entries);
                match write_export_file(
                    &state.app.config.artifacts_dir,
                    "folium_backtest_report.html",
                    &html,
                ) {
                    Ok(path) => {
                        state.status_line =
                            format!("Exported HTML report -> {}", path.display());
                    }
                    Err(e) => {
                        state.status_line = format!("HTML export failed: {e}");
                    }
                }
            } else {
                state.status_line = "No backtest report loaded to export".into();
            }
        }

        // [6] SYSTEM model registry & kill-switch
        KeyCode::Down | KeyCode::Char('j') if state.screen == Screen::System => {
            if !state.models.is_empty() {
                state.system_selected_idx =
                    (state.system_selected_idx + 1).min(state.models.len() - 1);
            }
        }
        KeyCode::Up | KeyCode::Char('k') if state.screen == Screen::System => {
            state.system_selected_idx = state.system_selected_idx.saturating_sub(1);
        }
        KeyCode::Char('p') if state.screen == Screen::System => {
            if let Some(m) = state.models.get(state.system_selected_idx).cloned() {
                match state.app.promote_model(
                    &m.version_id,
                    "tui_operator",
                    "Promoted from Folium TUI [6] SYSTEM",
                ) {
                    Ok(updated) => {
                        state.refresh_models();
                        state.status_line =
                            format!("Promoted {} -> stage={}", updated.version_id, updated.stage);
                    }
                    Err(AppError::Forbidden(msg)) => {
                        state.status_line = format!("403 / ResearchTrackBlocked: {msg}");
                    }
                    Err(e) => {
                        state.status_line = format!("Promote failed: {e}");
                    }
                }
            }
        }
        KeyCode::Char('a') if state.screen == Screen::System => {
            if let Some(m) = state.models.get(state.system_selected_idx).cloned() {
                match state.app.archive_model(
                    &m.version_id,
                    "tui_operator",
                    "Archived from Folium TUI [6] SYSTEM",
                ) {
                    Ok(updated) => {
                        state.refresh_models();
                        state.status_line =
                            format!("Archived {} -> stage={}", updated.version_id, updated.stage);
                    }
                    Err(e) => {
                        state.status_line = format!("Archive failed: {e}");
                    }
                }
            }
        }
        KeyCode::Char('K') => {
            let next = !state.app.is_kill_switch_active();
            let status = state.app.set_kill_switch(
                next,
                "tui_operator",
                if next {
                    "Manual emergency Kill-Switch engaged via TUI [K]"
                } else {
                    "Manual Kill-Switch cleared via TUI [K]"
                },
            );
            state.risk_status = status;
            state.status_line = if next {
                "CRITICAL: KILL-SWITCH ENGAGED: all new order execution locked".into()
            } else {
                "Kill-Switch cleared: pre-trade risk gateway restored".into()
            };
        }
        _ => {}
    }
}

fn open_contextual_order_modal(state: &mut TuiState) {
    match state.screen {
        Screen::Scan => match state.scan_mode {
            ScanMode::PitResearch => {
                if let Some(row) = state.screener_rows.get(state.selected_idx).cloned() {
                    state.open_order_modal(row.symbol, row.close_idr, true);
                } else {
                    let px = latest_price_or(&state.app, &state.active_ticker);
                    state.open_order_modal(state.active_ticker.clone(), px, true);
                }
            }
            ScanMode::LiveOnnx => {
                if let Some(sig) = state.live_signals.get(state.selected_idx).cloned() {
                    let locked = sig.track.eq_ignore_ascii_case("research");
                    state.open_order_modal(sig.ticker, sig.price_idr, locked);
                } else {
                    let px = latest_price_or(&state.app, &state.active_ticker);
                    state.open_order_modal(state.active_ticker.clone(), px, false);
                }
            }
        },
        Screen::Cmd => {
            let wl = state.cmd_watchlist();
            if let Some(w) = wl.get(state.cmd_selected_idx) {
                let px = if w.close_idr > 0.0 {
                    w.close_idr
                } else {
                    latest_price_or(&state.app, &w.symbol)
                };
                state.open_order_modal(w.symbol.clone(), px, false);
            } else {
                let px = latest_price_or(&state.app, &state.active_ticker);
                state.open_order_modal(state.active_ticker.clone(), px, false);
            }
        }
        _ => {
            let px = latest_price_or(&state.app, &state.active_ticker);
            state.open_order_modal(state.active_ticker.clone(), px, false);
        }
    }
}

fn latest_price_or(app: &FoliumApp, ticker: &str) -> f64 {
    app.market
        .get_latest_prices()
        .ok()
        .and_then(|m| m.get(ticker).map(|b| b.close))
        .unwrap_or(9000.0)
}

fn toggle_modal_side(modal: &mut OrderModal) {
    modal.side = match modal.side {
        Side::Buy => Side::Sell,
        Side::Sell => Side::Buy,
    };
    modal.preview = None;
}

fn handle_order_modal_key(state: &mut TuiState, code: KeyCode) {
    match code {
        KeyCode::Esc => state.modal.open = false,
        KeyCode::Tab => {
            state.modal.focused_field = state.modal.focused_field.next();
        }
        KeyCode::BackTab => {
            state.modal.focused_field = state.modal.focused_field.prev();
        }
        KeyCode::Char('s') if state.modal.focused_field != OrderField::Ticker => {
            toggle_modal_side(&mut state.modal);
        }
        KeyCode::Char(' ') | KeyCode::Left | KeyCode::Right
            if state.modal.focused_field == OrderField::Side =>
        {
            toggle_modal_side(&mut state.modal);
        }
        KeyCode::Char('+') | KeyCode::Up => {
            if state.modal.focused_field == OrderField::Side {
                toggle_modal_side(&mut state.modal);
            } else {
                let n = state.modal.lots_input.parse::<i64>().unwrap_or(0) + 1;
                state.modal.lots_input = n.max(1).to_string();
                state.modal.preview = None;
            }
        }
        KeyCode::Char('-') | KeyCode::Down => {
            if state.modal.focused_field == OrderField::Side {
                toggle_modal_side(&mut state.modal);
            } else {
                let n = (state.modal.lots_input.parse::<i64>().unwrap_or(1) - 1).max(1);
                state.modal.lots_input = n.to_string();
                state.modal.preview = None;
            }
        }
        KeyCode::Backspace => {
            match state.modal.focused_field {
                OrderField::Ticker => {
                    state.modal.ticker.pop();
                    state.modal.preview = None;
                }
                OrderField::Lots => {
                    state.modal.lots_input.pop();
                    state.modal.preview = None;
                }
                OrderField::Price => {
                    state.modal.price_input.pop();
                    state.modal.preview = None;
                }
                OrderField::Side => {}
            }
        }
        KeyCode::Char('p') => {
            if state.modal.locked_research {
                state.modal.status_msg = "RESEARCH ONLY: Live execution blocked".into();
                return;
            }
            let lots = state.modal.lots_input.parse::<i64>().unwrap_or(0);
            let px = state.modal.price_input.parse::<f64>().unwrap_or(0.0);
            match state.app.preview_order(&OrderPreviewRequest {
                ticker: state.modal.ticker.clone(),
                side: state.modal.side,
                lots,
                price_idr: px,
                model_version_id: None,
            }) {
                Ok(resp) => {
                    state.modal.status_msg = if resp.verdict == "APPROVED" {
                        "APPROVED: press Enter to submit".into()
                    } else {
                        format!("REJECTED: {}", resp.reasons.join("; "))
                    };
                    state.modal.preview = Some(resp);
                }
                Err(e) => {
                    state.modal.preview = None;
                    state.modal.status_msg = format!("Preview error: {e}");
                }
            }
        }
        KeyCode::Enter => {
            if state.modal.locked_research {
                state.modal.status_msg = "RESEARCH ONLY: Live execution blocked".into();
                return;
            }
            if state.app.is_kill_switch_active() {
                state.modal.status_msg = "BLOCKED: Kill-Switch is ACTIVE".into();
                return;
            }
            if let Some(prev) = state.modal.preview.clone() {
                if prev.verdict == "APPROVED" {
                    if let Some(tok) = prev.preview_token {
                        let req = folium_app::ExecuteOrderRequest {
                            ticker: state.modal.ticker.clone(),
                            side: state.modal.side,
                            lots: state.modal.lots_input.parse::<i64>().unwrap_or(0),
                            price_idr: state.modal.price_input.parse::<f64>().unwrap_or(0.0),
                            preview_token: tok,
                            idempotency_key: uuid::Uuid::now_v7().to_string(),
                            model_version_id: None,
                        };
                        match state.app.execute_order(&req) {
                            Ok(fill) => {
                                state.status_line = format!(
                                    "FILLED {} {} {} sh @ Rp {:.0}",
                                    fill.side.as_str(),
                                    fill.ticker,
                                    fill.quantity_shares,
                                    sen_to_idr(fill.execution_price_sen)
                                );
                                state.modal.open = false;
                                state.refresh_portfolio();
                            }
                            Err(e) => state.modal.status_msg = format!("Exec rejected: {e}"),
                        }
                    }
                } else {
                    state.modal.status_msg =
                        format!("REJECTED: {}", prev.reasons.join("; "));
                }
            } else {
                state.modal.status_msg = "Run [p] preview first (fail-closed)".into();
            }
        }
        KeyCode::Char(c) => match state.modal.focused_field {
            OrderField::Ticker => {
                if c.is_ascii_alphanumeric() || c == '.' || c == '^' || c == '-' {
                    state.modal.ticker.push(c.to_ascii_uppercase());
                    state.modal.preview = None;
                }
            }
            OrderField::Lots => {
                if c.is_ascii_digit() {
                    state.modal.lots_input.push(c);
                    state.modal.preview = None;
                }
            }
            OrderField::Price => {
                if c.is_ascii_digit() || (c == '.' && !state.modal.price_input.contains('.')) {
                    state.modal.price_input.push(c);
                    state.modal.preview = None;
                }
            }
            OrderField::Side => {}
        },
        _ => {}
    }
}

pub fn draw_ui(f: &mut Frame<'_>, state: &TuiState) {
    let t = &state.theme;
    let root_area = f.area();
    if root_area.width == 0 || root_area.height == 0 {
        return;
    }
    f.render_widget(Block::default().style(t.base()), root_area);

    let constraints = if state.show_tape && root_area.height >= 6 {
        vec![
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(4),
            Constraint::Length(1),
        ]
    } else {
        vec![
            Constraint::Length(1),
            Constraint::Length(0),
            Constraint::Min(4),
            Constraint::Length(1),
        ]
    };
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints(constraints)
        .split(root_area);

    draw_topbar(f, chunks[0], state);
    if state.show_tape && chunks[1].height > 0 {
        draw_tape(f, chunks[1], state);
    }

    match state.screen {
        Screen::Cmd => draw_cmd(f, chunks[2], state),
        Screen::Scan => draw_scan(f, chunks[2], state),
        Screen::Inspect => draw_inspect(f, chunks[2], state),
        Screen::Portfolio => draw_portfolio(f, chunks[2], state),
        Screen::Backtest => draw_backtest(f, chunks[2], state),
        Screen::System => draw_system(f, chunks[2], state),
    }

    draw_footer(f, chunks[3], state);

    if state.modal.open {
        draw_order_modal(f, root_area, state);
    }
    if state.help_open {
        draw_help_modal(f, root_area, state);
    }
}

fn draw_topbar(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let (jats_label, jats_open, clock) = jats_session_status(Utc::now());
    let mode_lbl = match state.mode {
        TuiBackendMode::Daemon => " DAEMON ",
        TuiBackendMode::Local => " LOCAL ",
    };

    let mut left_spans = vec![
        Span::styled(" FOLIUM ", t.brand_pill()),
        Span::raw(" "),
        Span::styled(
            mode_lbl,
            if state.mode == TuiBackendMode::Daemon {
                t.badge_positive()
            } else {
                t.badge_muted()
            },
        ),
        Span::styled("  ", t.muted()),
    ];
    let mut left_w: usize = 8 + 1 + mode_lbl.len() + 2;

    let tabs = [
        (Screen::Cmd, "1 CMD"),
        (Screen::Scan, "2 SCAN"),
        (Screen::Inspect, "3 INSPECT"),
        (Screen::Portfolio, "4 PORT"),
        (Screen::Backtest, "5 BT"),
        (Screen::System, "6 SYS"),
    ];
    for (scr, lbl) in tabs {
        let seg = format!(" {lbl} ");
        let seg_w = seg.len() + 1;
        if state.screen == scr {
            left_spans.push(Span::styled(seg, t.tab_active()));
        } else {
            left_spans.push(Span::styled(seg, t.tab_inactive()));
        }
        left_spans.push(Span::raw(" "));
        left_w += seg_w;
    }

    let mut right_spans = Vec::new();
    let mut right_w: usize = 0;
    if state.app.is_kill_switch_active() {
        let ks = " KILL-SWITCH ";
        right_spans.push(Span::styled(ks, t.badge_negative()));
        right_spans.push(Span::raw(" "));
        right_w += ks.len() + 1;
    }
    let jats_seg = jats_label.to_string();
    right_spans.push(Span::styled(
        jats_seg.clone(),
        if jats_open { t.positive() } else { t.label() },
    ));
    right_w += jats_seg.len();
    let clock_short = clock.split_whitespace().rev().take(2).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join(" ");
    let clock_seg = format!("  {clock_short}  [?] ");
    right_spans.push(Span::styled(clock_seg.clone(), t.header()));
    right_w += clock_seg.len();

    let total_w = area.width as usize;
    if total_w > left_w + right_w {
        let pad = total_w - left_w - right_w;
        left_spans.push(Span::raw(" ".repeat(pad)));
        left_spans.extend(right_spans);
    } else if total_w > left_w + 10 {
        let gap = 1;
        left_spans.push(Span::raw(" ".repeat(gap)));
        let remain = total_w.saturating_sub(left_w + gap);
        let compact = short_str(&format!("{jats_label} {clock_short}"), remain);
        left_spans.push(Span::styled(compact, t.label()));
    }

    f.render_widget(
        Paragraph::new(Line::from(left_spans)).style(Style::default().bg(t.panel)),
        area,
    );
}

fn draw_tape(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let max_w = area.width as usize;
    let mut spans = vec![Span::styled(" TAPE ", t.muted())];
    let mut used = 6usize;

    if let Some(m) = state.macro_rows.last() {
        if let Some(tag) = &m.regime_tag {
            let txt = format!(" {tag} ");
            let w = txt.len();
            if used + w + 2 <= max_w {
                spans.push(Span::styled(txt, t.provenance_research()));
                spans.push(Span::raw(" "));
                used += w + 1;
            }
        }
    }

    let mut push_item = |parts: Vec<Span<'static>>, item_w: usize| -> bool {
        let sep_w = 3usize;
        if used + sep_w + item_w > max_w {
            return false;
        }
        spans.push(Span::styled(" | ", t.track_style()));
        spans.extend(parts);
        used += sep_w + item_w;
        true
    };

    if let Some(m) = state.macro_rows.last() {
        if let Some(fx) = m.usdidr_mid {
            let ret = m.usdidr_ret_20d.unwrap_or(0.0) * 100.0;
            let st = if ret > 0.0 { t.negative() } else { t.positive() };
            let arrow = if ret > 0.0 { "▲" } else { "▼" };
            let p1 = format!("USD/IDR {} ", fmt_idr_int(fx));
            let p2 = format!("{arrow}{ret:+.2}%");
            let item_w = p1.chars().count() + p2.chars().count();
            push_item(vec![Span::styled(p1, t.label()), Span::styled(p2, st)], item_w);
        }
        if let Some(er) = m.eido_ret_20d {
            let pct = er * 100.0;
            let st = if pct >= 0.0 { t.positive() } else { t.negative() };
            let p1 = "EIDO ";
            let p2 = format!("{pct:+.1}%");
            push_item(vec![Span::styled(p1, t.label()), Span::styled(p2.clone(), st)], p1.len() + p2.len());
        }
        if let Some(br) = m.brent_ret_20d {
            let pct = br * 100.0;
            let st = if pct >= 0.0 { t.positive() } else { t.negative() };
            let p1 = "BRENT ";
            let p2 = format!("{pct:+.1}%");
            push_item(vec![Span::styled(p1, t.label()), Span::styled(p2.clone(), st)], p1.len() + p2.len());
        }
        if let Some(gd) = m.gld_ret_20d {
            let pct = gd * 100.0;
            let st = if pct >= 0.0 { t.positive() } else { t.negative() };
            let p1 = "GOLD ";
            let p2 = format!("{pct:+.1}%");
            push_item(vec![Span::styled(p1, t.label()), Span::styled(p2.clone(), st)], p1.len() + p2.len());
        }
    }

    for row in &state.screener_rows {
        let r20 = row.ret_20d.unwrap_or(0.0) * 100.0;
        let st = if r20 >= 0.0 { t.positive() } else { t.negative() };
        let sym = row.symbol.strip_suffix(".JK").unwrap_or(&row.symbol);
        let p1 = format!("{sym} {} ", fmt_idr_int(row.close_idr));
        let p2 = format!("{r20:+.1}%");
        let item_w = p1.len() + p2.len();
        if !push_item(vec![Span::styled(p1, t.header()), Span::styled(p2, st)], item_w) {
            break;
        }
    }

    f.render_widget(
        Paragraph::new(Line::from(spans)).style(Style::default().bg(t.bg)),
        area,
    );
}

fn draw_cmd(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(58), Constraint::Percentage(42)])
        .split(area);

    // Left: Full-height scrolling Watchlist Table
    let watchlist = state.cmd_watchlist();
    let wl_title = format!(
        "1:CMD WATCHLIST [{}/{}]  Sort: {}",
        if watchlist.is_empty() { 0 } else { state.cmd_selected_idx + 1 },
        watchlist.len(),
        state.sort_key.label()
    );
    let wl_block = t.panel_block_widget(&wl_title, true);
    let wl_inner = wl_block.inner(cols[0]);
    let vp_rows = wl_inner.height.saturating_sub(1) as usize;
    let (win_start, win_end) = visible_window(state.cmd_selected_idx, watchlist.len(), vp_rows);

    let header = Row::new([
        Cell::from("Ticker"),
        Cell::from("Sector"),
        Cell::from("Close"),
        Cell::from("20D%"),
        Cell::from("ADV20"),
        Cell::from("Rank"),
        Cell::from("KSEI 3M"),
        Cell::from("AlphaZ"),
        Cell::from("Src"),
    ])
    .style(t.table_header());

    let rows: Vec<Row<'_>> = watchlist[win_start..win_end]
        .iter()
        .enumerate()
        .map(|(off, w)| {
            let idx = win_start + off;
            let selected = idx == state.cmd_selected_idx;
            let prefix = if selected { "▎" } else { " " };
            let row_style = if selected {
                t.row_selected()
            } else if idx % 2 == 0 {
                t.row_even()
            } else {
                t.row_odd()
            };
            let ret_cell = match w.ret_20d {
                Some(r) => {
                    let pct = r * 100.0;
                    let st = if pct >= 0.0 { t.positive() } else { t.negative() };
                    Cell::from(format!("{pct:+6.1}%")).style(st)
                }
                None => Cell::from("   --").style(t.muted()),
            };
            let ksei_cell = match w.smart_vs_retail_d3m {
                Some(v) => {
                    let pct = v * 100.0;
                    let st = if pct >= 0.0 { t.positive() } else { t.negative() };
                    Cell::from(format!("{pct:+6.2}%")).style(st)
                }
                None => Cell::from("   --").style(t.muted()),
            };
            let az_cell = match w.alpha_z {
                Some(v) => {
                    let st = if v > 0.0 {
                        t.positive()
                    } else if v < 0.0 {
                        t.negative()
                    } else {
                        t.label()
                    };
                    Cell::from(format!("{v:+5.2}")).style(st)
                }
                None => Cell::from("  --").style(t.muted()),
            };
            let src_cell = if w.is_live {
                Cell::from("LIVE").style(t.positive())
            } else {
                Cell::from("PIT").style(t.muted())
            };
            let sec_txt = short_str(w.sector.as_deref().unwrap_or("--"), 14);
            Row::new([
                Cell::from(format!("{prefix}{}", w.symbol)).style(t.header()),
                Cell::from(sec_txt).style(t.muted()),
                Cell::from(if w.close_idr > 0.0 {
                    format!("{:>7}", fmt_idr_int(w.close_idr))
                } else {
                    "   --".into()
                })
                .style(t.label()),
                ret_cell,
                Cell::from(format!("{:>6}", fmt_adv_compact(w.adv20_idr))).style(t.label()),
                Cell::from(
                    w.factor_rank_pct
                        .map(|v| format!("{v:5.1}"))
                        .unwrap_or_else(|| "  --".into()),
                )
                .style(t.positive()),
                ksei_cell,
                az_cell,
                src_cell,
            ])
            .style(row_style)
        })
        .collect();

    let wl_table = Table::new(
        rows,
        [
            Constraint::Length(10),
            Constraint::Min(6),
            Constraint::Length(7),
            Constraint::Length(7),
            Constraint::Length(6),
            Constraint::Length(5),
            Constraint::Length(7),
            Constraint::Length(6),
            Constraint::Length(4),
        ],
    )
    .column_spacing(1)
    .header(header)
    .block(wl_block);
    f.render_widget(wl_table, cols[0]);

    // Right: Tight 4-panel vertical stack (skip Leaders panel on compact height < 26)
    let right_constraints = if area.height >= 26 {
        vec![
            Constraint::Min(10),
            Constraint::Length(7),
            Constraint::Length(7),
            Constraint::Length(6),
        ]
    } else {
        vec![
            Constraint::Min(9),
            Constraint::Length(7),
            Constraint::Length(6),
        ]
    };
    let right_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints(right_constraints)
        .split(cols[1]);

    // 1. Selected Ticker Spotlight
    let sel_wl = watchlist.get(state.cmd_selected_idx);
    let sel_scr = sel_wl.and_then(|w| state.screener_rows.iter().find(|r| r.symbol == w.symbol));
    let spot_title = match sel_wl {
        Some(w) => format!(
            "SPOTLIGHT: {} ({})",
            w.symbol,
            if w.is_live { "LIVE" } else { "PIT" }
        ),
        None => "SPOTLIGHT".into(),
    };
    let spot_block = t.panel_block_widget(&spot_title, false);
    let spot_inner = spot_block.inner(right_chunks[0]);
    f.render_widget(spot_block, right_chunks[0]);

    if spot_inner.height >= 4 && spot_inner.width >= 10 {
        let spark_h = if spot_inner.height >= 12 {
            6
        } else if spot_inner.height >= 10 {
            5
        } else if spot_inner.height >= 8 {
            4
        } else {
            2
        };
        let sp_chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(1),
                Constraint::Length(spark_h),
                Constraint::Min(3),
            ])
            .split(spot_inner);

        if let Some(w) = sel_wl {
            let ret_s = w
                .ret_20d
                .map(|r| format!("{:+.1}%", r * 100.0))
                .unwrap_or_else(|| "--".into());
            let ret_st = if w.ret_20d.unwrap_or(0.0) >= 0.0 {
                t.positive()
            } else {
                t.negative()
            };
            let hdr_line = Line::from(vec![
                Span::styled(
                    format!(" {} ", short_str(w.sector.as_deref().unwrap_or("IDX"), 16)),
                    t.badge_muted(),
                ),
                Span::styled(format!("  Rp {} ", fmt_idr_int(w.close_idr)), t.header()),
                Span::styled(format!("20D {ret_s}"), ret_st),
            ]);
            f.render_widget(Paragraph::new(hdr_line), sp_chunks[0]);
        }

        if let Some(ref spot) = state.cmd_spotlight {
            charts::render_mini_price_sparkline(f, sp_chunks[1], &spot.ohlcv, t);
        } else if !state.cmd_spotlight_ksei.is_empty() {
            // Render compact 12M KSEI flow summary bars when local OHLCV is unavailable
            let mut k_spans = vec![Span::styled(" KSEI 12M: ", t.muted())];
            for r in state
                .cmd_spotlight_ksei
                .iter()
                .rev()
                .take(12)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
            {
                let v = r.smart_vs_retail_d3m.or(r.foreign_d3m).unwrap_or(0.0);
                let ch = if v.abs() < 0.002 {
                    '▁'
                } else if v.abs() < 0.01 {
                    '▃'
                } else if v.abs() < 0.03 {
                    '▅'
                } else {
                    '█'
                };
                k_spans.push(Span::styled(
                    ch.to_string(),
                    if v >= 0.0 { t.positive() } else { t.negative() },
                ));
            }
            let last_k = state
                .cmd_spotlight_ksei
                .last()
                .and_then(|r| r.smart_vs_retail_d3m)
                .map(|v| format!("  3M {:+.2}%", v * 100.0))
                .unwrap_or_default();
            k_spans.push(Span::styled(last_k, t.label()));
            let hint = vec![
                Line::from(k_spans),
                Line::from(Span::styled(
                    " PIT snapshot only (press / to check live symbols)",
                    t.muted(),
                )),
            ];
            f.render_widget(Paragraph::new(hint), sp_chunks[1]);
        } else {
            f.render_widget(
                Paragraph::new(" No local OHLCV or KSEI bars cached").style(t.muted()),
                sp_chunks[1],
            );
        }

        let mut info_lines = Vec::new();
        if let Some(ref spot) = state.cmd_spotlight {
            if let Some(p) = spot.ml_probs {
                let pl = (p[0] as f64) * 100.0;
                let pn = (p[1] as f64) * 100.0;
                let pp = (p[2] as f64) * 100.0;
                info_lines.push(Line::from(vec![
                    Span::styled(" ONNX ", t.muted()),
                    Span::styled(format!("P:{pp:4.1}% "), t.positive()),
                    Span::styled(format!("N:{pn:4.1}% "), t.label()),
                    Span::styled(format!("L:{pl:4.1}%"), t.negative()),
                ]));
            } else {
                info_lines.push(Line::from(Span::styled(
                    " ONNX : unavailable for symbol",
                    t.muted(),
                )));
            }
        } else {
            info_lines.push(Line::from(Span::styled(
                " ONNX : PIT-only (no local OHLCV)",
                t.muted(),
            )));
        }

        if let Some(r) = sel_scr {
            let az = r
                .alpha_z
                .map(|v| format!("{v:+.2}"))
                .unwrap_or_else(|| "--".into());
            let cf = r
                .confidence_1_5
                .map(|c| format!("{c}/5"))
                .unwrap_or_else(|| "--".into());
            let drv = parse_top_drivers(r.top_drivers.as_deref())
                .into_iter()
                .next()
                .unwrap_or_else(|| "no drivers".into());
            info_lines.push(Line::from(vec![
                Span::styled(" RES  ", t.warning()),
                Span::styled(format!("aZ {az} C{cf} "), t.label()),
                Span::styled(
                    short_str(&drv, sp_chunks[2].width.saturating_sub(20) as usize),
                    t.muted(),
                ),
            ]));
            info_lines.push(Line::from(Span::styled(
                format!(
                    " PIT  ROE {} | Mgn {} | EY {} | DE {}",
                    r.roe_ann
                        .map(|v| format!("{:.1}%", v * 100.0))
                        .unwrap_or_else(|| "--".into()),
                    r.net_margin
                        .map(|v| format!("{:.1}%", v * 100.0))
                        .unwrap_or_else(|| "--".into()),
                    r.earnings_yield_pit
                        .map(|v| format!("{:.1}%", v * 100.0))
                        .unwrap_or_else(|| "--".into()),
                    r.debt_to_equity
                        .map(|v| format!("{v:.2}"))
                        .unwrap_or_else(|| "--".into()),
                ),
                t.label(),
            )));
        }
        f.render_widget(Paragraph::new(info_lines), sp_chunks[2]);
    }

    // 2. Portfolio & Risk Guardrails (2-col compact + two-span gauge bars)
    let rs = &state.risk_status;
    let ks_active = rs.kill_switch_active;
    let prod_m = state
        .health_cache
        .prod_model
        .as_deref()
        .unwrap_or("momentum");
    let mut risk_lines = vec![Line::from(vec![
        Span::styled(" KS ", t.muted()),
        if ks_active {
            Span::styled(" LOCKED ", t.badge_negative())
        } else {
            Span::styled(" ARMED ", t.badge_positive())
        },
        Span::styled("  Model ", t.muted()),
        Span::styled(short_str(prod_m, 16), t.header()),
    ])];

    if let Some(ref s) = state.portfolio {
        let pnl_st = if s.total_return_pct >= 0.0 {
            t.positive()
        } else {
            t.negative()
        };
        risk_lines.push(Line::from(vec![
            Span::styled(" NAV  ", t.muted()),
            Span::styled(format!("{:<11}", fmt_idr_compact(s.nav_idr)), t.header()),
            Span::styled("Cash ", t.muted()),
            Span::styled(fmt_idr_compact(s.cash_idr), t.label()),
        ]));
        risk_lines.push(Line::from(vec![
            Span::styled(" Ret  ", t.muted()),
            Span::styled(format!("{:<11}", format!("{:+.2}%", s.total_return_pct)), pnl_st),
            Span::styled("Pos  ", t.muted()),
            Span::styled(format!("{}", s.positions.len()), t.header()),
        ]));
    } else {
        risk_lines.push(Line::from(Span::styled(" Portfolio unavailable", t.muted())));
    }

    let dd_abs = rs.drawdown_pct.abs();
    let dd_lim = rs.max_drawdown_stop.abs().max(0.01);
    let dd_util = (dd_abs / dd_lim) * 100.0;
    let dd_st = if dd_util >= 80.0 {
        t.negative()
    } else if dd_util >= 50.0 {
        t.warning()
    } else {
        t.positive()
    };
    let mut dd_line = vec![
        Span::styled(" DD   ", t.muted()),
        Span::styled(format!("{:+5.2}%/-{:>4.1}% ", rs.drawdown_pct, dd_lim), dd_st),
    ];
    dd_line.extend(charts::gauge_bar_spans(dd_util, 12, dd_st, t.track_style()));
    risk_lines.push(Line::from(dd_line));

    let dl_abs = rs.daily_pnl_pct.min(0.0).abs();
    let dl_lim = rs.daily_loss_limit.abs().max(0.01);
    let dl_util = (dl_abs / dl_lim) * 100.0;
    let dl_st = if dl_util >= 80.0 {
        t.negative()
    } else if dl_util >= 50.0 {
        t.warning()
    } else {
        t.positive()
    };
    let mut dl_line = vec![
        Span::styled(" Day  ", t.muted()),
        Span::styled(format!("{:+5.2}%/-{:>4.1}% ", rs.daily_pnl_pct, dl_lim), dl_st),
    ];
    dl_line.extend(charts::gauge_bar_spans(dl_util, 12, dl_st, t.track_style()));
    risk_lines.push(Line::from(dl_line));

    f.render_widget(
        Paragraph::new(risk_lines).block(t.panel_block_widget("PORTFOLIO & RISK GUARDRAILS", false)),
        right_chunks[1],
    );

    // 3. 6-Factor Macro Regime (2-column compact)
    let mut macro_lines = Vec::new();
    if let Some(m) = state.macro_rows.last() {
        let tag = m.regime_tag.clone().unwrap_or_else(|| "NEUTRAL".into());
        let fmt_opt_pct = |v: Option<f64>| -> String {
            v.map(|x| {
                let p = if x.abs() < 0.00005 { 0.0 } else { x * 100.0 };
                format!("{p:+.2}%")
            })
            .unwrap_or_else(|| "--".into())
        };
        let style_pct = |v: Option<f64>, invert: bool| -> Style {
            match v {
                Some(x) => {
                    let good = if invert { x < 0.0 } else { x >= 0.0 };
                    if good { t.positive() } else { t.negative() }
                }
                None => t.muted(),
            }
        };
        macro_lines.push(Line::from(vec![
            Span::styled(format!(" As-of {}  ", m.date), t.muted()),
            Span::styled(format!(" {tag} "), t.provenance_research()),
        ]));
        macro_lines.push(Line::from(vec![
            Span::styled(" USD/IDR ", t.muted()),
            Span::styled(
                format!("{} ", m.usdidr_mid.map(fmt_idr_int).unwrap_or_else(|| "--".into())),
                t.header(),
            ),
            Span::styled(format!("{:<8}", fmt_opt_pct(m.usdidr_ret_20d)), style_pct(m.usdidr_ret_20d, true)),
            Span::styled("EIDO ", t.muted()),
            Span::styled(fmt_opt_pct(m.eido_ret_20d), style_pct(m.eido_ret_20d, false)),
        ]));
        macro_lines.push(Line::from(vec![
            Span::styled(" IDX ETF ", t.muted()),
            Span::styled(format!("{:<15}", fmt_opt_pct(m.idx_etf_flow_pct_20d)), style_pct(m.idx_etf_flow_pct_20d, false)),
            Span::styled("Brent ", t.muted()),
            Span::styled(fmt_opt_pct(m.brent_ret_20d), style_pct(m.brent_ret_20d, false)),
        ]));
        macro_lines.push(Line::from(vec![
            Span::styled(" Gold    ", t.muted()),
            Span::styled(format!("{:<15}", fmt_opt_pct(m.gld_ret_20d)), style_pct(m.gld_ret_20d, false)),
            Span::styled("PIHPS ", t.muted()),
            Span::styled(fmt_opt_pct(m.pihps_trad_mom_21d), t.warning()),
        ]));
        macro_lines.push(Line::from(vec![
            Span::styled(" 10Y-2Y  ", t.muted()),
            Span::styled(
                format!("{:<15}", m.us_10y_2y_spread.map(|v| format!("{v:+.2}")).unwrap_or_else(|| "--".into())),
                t.label(),
            ),
            Span::styled("EIDO Fl ", t.muted()),
            Span::styled(fmt_opt_pct(m.eido_flow_pct_20d), style_pct(m.eido_flow_pct_20d, false)),
        ]));
    } else {
        macro_lines.push(Line::from(Span::styled(" No 6-factor macro snapshot loaded", t.muted())));
    }
    f.render_widget(
        Paragraph::new(macro_lines).block(t.panel_block_widget("6-FACTOR MACRO REGIME", false)),
        right_chunks[2],
    );

    // 4. Smart Money & Alpha Leaders (2-col mini-table when height >= 26)
    if right_chunks.len() > 3 {
        let mut by_ksei: Vec<&ScreenerPitRow> = state
            .screener_rows
            .iter()
            .filter(|r| r.smart_vs_retail_d3m.is_some())
            .collect();
        by_ksei.sort_by(|a, b| {
            b.smart_vs_retail_d3m
                .unwrap_or(f64::NEG_INFINITY)
                .partial_cmp(&a.smart_vs_retail_d3m.unwrap_or(f64::NEG_INFINITY))
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut by_alpha: Vec<&ScreenerPitRow> = state
            .screener_rows
            .iter()
            .filter(|r| r.alpha_z.is_some())
            .collect();
        by_alpha.sort_by(|a, b| {
            b.alpha_z
                .unwrap_or(f64::NEG_INFINITY)
                .partial_cmp(&a.alpha_z.unwrap_or(f64::NEG_INFINITY))
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut ldr_lines = vec![Line::from(vec![
            Span::styled(" KSEI 3M INFLOW      ", t.table_header()),
            Span::styled(" │ ", t.track_style()),
            Span::styled("RESEARCH ALPHA Z    ", t.table_header()),
        ])];
        for i in 0..3 {
            let k_part = match by_ksei.get(i) {
                Some(r) => {
                    let sym = r.symbol.strip_suffix(".JK").unwrap_or(&r.symbol);
                    format!(" {:<6} {:+7.2}%     ", sym, r.smart_vs_retail_d3m.unwrap_or(0.0) * 100.0)
                }
                None => " --                  ".into(),
            };
            let a_part = match by_alpha.get(i) {
                Some(r) => {
                    let sym = r.symbol.strip_suffix(".JK").unwrap_or(&r.symbol);
                    format!(" {:<6} {:+5.2} C{}/5  ", sym, r.alpha_z.unwrap_or(0.0), r.confidence_1_5.unwrap_or(0))
                }
                None => " --".into(),
            };
            ldr_lines.push(Line::from(vec![
                Span::styled(k_part, if by_ksei.get(i).is_some() { t.positive() } else { t.muted() }),
                Span::styled(" │ ", t.track_style()),
                Span::styled(a_part, if by_alpha.get(i).is_some() { t.warning() } else { t.muted() }),
            ]));
        }

        f.render_widget(
            Paragraph::new(ldr_lines).block(t.panel_block_widget("SMART MONEY & ALPHA LEADERS", false)),
            right_chunks[3],
        );
    }
}

fn parse_top_drivers(raw: Option<&str>) -> Vec<String> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Vec::new();
    };
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(s) {
        match val {
            serde_json::Value::Array(arr) => {
                return arr
                    .into_iter()
                    .map(|v| match v {
                        serde_json::Value::String(txt) => txt,
                        serde_json::Value::Object(map) => {
                            let name = map
                                .get("feature")
                                .or_else(|| map.get("name"))
                                .and_then(|x| x.as_str())
                                .unwrap_or("driver");
                            let val_s = map
                                .get("value")
                                .or_else(|| map.get("shap"))
                                .or_else(|| map.get("impact"))
                                .map(|x| x.to_string())
                                .unwrap_or_default();
                            if val_s.is_empty() {
                                name.to_string()
                            } else {
                                format!("{name}: {val_s}")
                            }
                        }
                        other => other.to_string(),
                    })
                    .take(6)
                    .collect();
            }
            serde_json::Value::Object(map) => {
                return map
                    .into_iter()
                    .take(6)
                    .map(|(k, v)| format!("{k}: {v}"))
                    .collect();
            }
            _ => {}
        }
    }
    s.split([',', ';', '|'])
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .take(6)
        .map(|p| p.to_string())
        .collect()
}

fn draw_scan(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let as_of = state.snapshot_meta.data_as_of.as_deref().unwrap_or("2026-12-28");

    let body = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(62), Constraint::Percentage(38)])
        .split(area);

    match state.scan_mode {
        ScanMode::PitResearch => {
            let universe = if state.screener_in_idx500 {
                "IDX500"
            } else {
                "ALL IDX"
            };
            let title = format!(
                "2:SCAN PIT+RESEARCH ({universe}) [{}/{}] Sort:{} AS-OF {as_of}",
                if state.screener_rows.is_empty() {
                    0
                } else {
                    state.selected_idx + 1
                },
                state.screener_rows.len(),
                state.sort_key.label()
            );
            let tbl_block = t.panel_block_widget(&title, true);
            let tbl_inner = tbl_block.inner(body[0]);
            let vp_rows = tbl_inner.height.saturating_sub(1) as usize;
            let (win_start, win_end) =
                visible_window(state.selected_idx, state.screener_rows.len(), vp_rows);

            let header = Row::new([
                "Ticker", "Close", "20D%", "ADV", "Rank", "AlphaZ", "Conf", "KSEI 3M", "Flags",
                "Src",
            ])
            .style(t.table_header());

            let rows: Vec<Row<'_>> = state.screener_rows[win_start..win_end]
                .iter()
                .enumerate()
                .map(|(off, r)| {
                    let idx = win_start + off;
                    let selected = idx == state.selected_idx;
                    let mut flags = Vec::new();
                    if r.ey_quarantined {
                        flags.push("EY!");
                    }
                    if r.revenue_quarantined {
                        flags.push("REV!");
                    }
                    if r.currency_switched {
                        flags.push("FX");
                    }
                    if r.avail_source.as_deref() == Some("statutory_lag") {
                        flags.push("ST");
                    }
                    let flag_str = if flags.is_empty() {
                        "--".into()
                    } else {
                        flags.join(" ")
                    };
                    let r20 = r.ret_20d.map(|v| v * 100.0);
                    let r20_cell = match r20 {
                        Some(pct) => {
                            Cell::from(format!("{pct:+6.1}%")).style(if pct >= 0.0 {
                                t.positive()
                            } else {
                                t.negative()
                            })
                        }
                        None => Cell::from("   --").style(t.muted()),
                    };
                    let ksei_cell = match r.smart_vs_retail_d3m {
                        Some(v) => {
                            let pct = v * 100.0;
                            Cell::from(format!("{pct:+7.2}%")).style(if pct >= 0.0 {
                                t.positive()
                            } else {
                                t.negative()
                            })
                        }
                        None => Cell::from("    --").style(t.muted()),
                    };
                    let az_cell = match r.alpha_z {
                        Some(v) => Cell::from(format!("{v:+5.2}")).style(if v > 0.0 {
                            t.positive()
                        } else if v < 0.0 {
                            t.negative()
                        } else {
                            t.label()
                        }),
                        None => Cell::from("  --").style(t.muted()),
                    };
                    let conf = r
                        .confidence_1_5
                        .map(|c| format!("{c}/5"))
                        .unwrap_or_else(|| " --".into());
                    let is_live = state.live_ticker_set.contains(&r.symbol);
                    let prefix = if selected { "▎" } else { " " };
                    let row_style = if selected {
                        t.row_selected()
                    } else if idx % 2 == 0 {
                        t.row_even()
                    } else {
                        t.row_odd()
                    };

                    Row::new([
                        Cell::from(format!("{prefix}{}", r.symbol)).style(t.header()),
                        Cell::from(format!("{:>7}", fmt_idr_int(r.close_idr))).style(t.label()),
                        r20_cell,
                        Cell::from(format!("{:>6}", fmt_adv_compact(r.adv20_idr))).style(t.label()),
                        Cell::from(
                            r.factor_rank_pct
                                .map(|v| format!("{v:5.1}"))
                                .unwrap_or_else(|| "  --".into()),
                        )
                        .style(t.positive()),
                        az_cell,
                        Cell::from(conf).style(t.warning()),
                        ksei_cell,
                        Cell::from(flag_str).style(if r.revenue_quarantined || r.ey_quarantined {
                            t.negative()
                        } else if r.currency_switched {
                            t.warning()
                        } else {
                            t.muted()
                        }),
                        Cell::from(if is_live { "LIVE" } else { "PIT" }).style(if is_live {
                            t.positive()
                        } else {
                            t.muted()
                        }),
                    ])
                    .style(row_style)
                })
                .collect();

            let table = Table::new(
                rows,
                [
                    Constraint::Length(10),
                    Constraint::Length(7),
                    Constraint::Length(7),
                    Constraint::Length(6),
                    Constraint::Length(5),
                    Constraint::Length(6),
                    Constraint::Length(4),
                    Constraint::Length(8),
                    Constraint::Min(5),
                    Constraint::Length(4),
                ],
            )
            .column_spacing(1)
            .header(header)
            .block(tbl_block);
            f.render_widget(table, body[0]);

            // Right column: Top Attribution & Fundamentals + Bottom KSEI 12M Flow Chart
            let right_chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Percentage(54), Constraint::Percentage(46)])
                .split(body[1]);

            let mut attr_lines = Vec::new();
            if let Some(sel) = state.screener_rows.get(state.selected_idx) {
                attr_lines.push(Line::from(vec![
                    Span::styled(format!(" {} ", sel.symbol), t.header()),
                    Span::styled(" RESEARCH ONLY ", t.provenance_research()),
                ]));
                attr_lines.push(Line::from(vec![
                    Span::styled(" Sector    : ", t.muted()),
                    Span::styled(
                        short_str(sel.sector.as_deref().unwrap_or("Unclassified"), 28),
                        t.label(),
                    ),
                ]));
                attr_lines.push(Line::from(vec![
                    Span::styled(" Close/ADV : ", t.muted()),
                    Span::styled(
                        format!(
                            "Rp {} | {}",
                            fmt_idr_int(sel.close_idr),
                            fmt_adv_compact(sel.adv20_idr)
                        ),
                        t.header(),
                    ),
                ]));
                attr_lines.push(Line::from(vec![
                    Span::styled(" Alpha Z   : ", t.muted()),
                    Span::styled(
                        sel.alpha_z
                            .map(|v| format!("{v:+.3}"))
                            .unwrap_or_else(|| "--".into()),
                        if sel.alpha_z.unwrap_or(0.0) >= 0.0 {
                            t.positive()
                        } else {
                            t.negative()
                        },
                    ),
                    Span::styled("   Conf: ", t.muted()),
                    Span::styled(
                        sel.confidence_1_5
                            .map(|c| format!("{c}/5"))
                            .unwrap_or_else(|| "--".into()),
                        t.warning(),
                    ),
                ]));
                attr_lines.push(Line::from(vec![
                    Span::styled(" Smart-Ret : ", t.muted()),
                    Span::styled(
                        sel.smart_vs_retail_d3m
                            .map(|v| format!("{:+.2}% (3M)", v * 100.0))
                            .unwrap_or_else(|| "--".into()),
                        if sel.smart_vs_retail_d3m.unwrap_or(0.0) >= 0.0 {
                            t.positive()
                        } else {
                            t.negative()
                        },
                    ),
                ]));
                attr_lines.push(Line::from(vec![
                    Span::styled(" Foreign   : ", t.muted()),
                    Span::styled(
                        sel.foreign_d3m
                            .map(|v| format!("{:+.2}% (3M)", v * 100.0))
                            .unwrap_or_else(|| "--".into()),
                        if sel.foreign_d3m.unwrap_or(0.0) >= 0.0 {
                            t.positive()
                        } else {
                            t.negative()
                        },
                    ),
                ]));
                attr_lines.push(Line::from(vec![
                    Span::styled(" ROE / Mgn : ", t.muted()),
                    Span::styled(
                        format!(
                            "{} / {}",
                            sel.roe_ann
                                .map(|v| format!("{:.1}%", v * 100.0))
                                .unwrap_or_else(|| "--".into()),
                            sel.net_margin
                                .map(|v| format!("{:.1}%", v * 100.0))
                                .unwrap_or_else(|| "--".into()),
                        ),
                        t.label(),
                    ),
                ]));
                attr_lines.push(Line::from(vec![
                    Span::styled(" EY / D/E  : ", t.muted()),
                    Span::styled(
                        format!(
                            "{} / {}",
                            sel.earnings_yield_pit
                                .map(|v| format!("{:.1}%", v * 100.0))
                                .unwrap_or_else(|| "--".into()),
                            sel.debt_to_equity
                                .map(|v| format!("{v:.2}"))
                                .unwrap_or_else(|| "--".into()),
                        ),
                        t.label(),
                    ),
                ]));
                attr_lines.push(Line::from(vec![
                    Span::styled(" Rev/Earn  : ", t.muted()),
                    Span::styled(
                        format!(
                            "{} / {}",
                            sel.rev_yoy
                                .map(|v| format!("{:+.1}%", v * 100.0))
                                .unwrap_or_else(|| "--".into()),
                            sel.earn_yoy
                                .map(|v| format!("{:+.1}%", v * 100.0))
                                .unwrap_or_else(|| "--".into()),
                        ),
                        t.label(),
                    ),
                ]));
                attr_lines.push(Line::from(Span::styled(" TOP DRIVERS", t.table_header())));
                let drivers = parse_top_drivers(sel.top_drivers.as_deref());
                if drivers.is_empty() {
                    attr_lines.push(Line::from(Span::styled(
                        "  No driver attribution recorded",
                        t.muted(),
                    )));
                } else {
                    for d in drivers.into_iter().take(3) {
                        attr_lines.push(Line::from(Span::styled(format!("  * {d}"), t.label())));
                    }
                }
                attr_lines.push(Line::from(Span::styled(
                    " [o] Locked: replay-only research signal",
                    t.warning(),
                )));
            } else {
                attr_lines.push(Line::from(Span::styled(
                    " Select a screener row for attribution",
                    t.muted(),
                )));
            }

            f.render_widget(
                Paragraph::new(attr_lines)
                    .block(t.panel_block_widget("ATTRIBUTION & FUNDAMENTALS", false))
                    .wrap(Wrap { trim: false }),
                right_chunks[0],
            );

            charts::render_ksei_bar_chart(
                f,
                right_chunks[1],
                "KSEI 12M FLOW DELTA",
                &state.scan_ksei_rows,
                t,
                false,
            );
        }
        ScanMode::LiveOnnx => {
            let title = format!(
                "2:SCAN LIVE ONNX SIGNALS [{}/{}]",
                if state.live_signals.is_empty() {
                    0
                } else {
                    state.selected_idx + 1
                },
                state.live_signals.len()
            );
            let tbl_block = t.panel_block_widget(&title, true);
            let tbl_inner = tbl_block.inner(body[0]);
            let vp_rows = tbl_inner.height.saturating_sub(1) as usize;
            let (win_start, win_end) =
                visible_window(state.selected_idx, state.live_signals.len(), vp_rows);

            let header =
                Row::new(["Ticker", "Sig", "Price", "Score", "P(W)", "SL", "TP", "R:R", "Track"])
                    .style(t.table_header());
            let rows: Vec<Row<'_>> = state.live_signals[win_start..win_end]
                .iter()
                .enumerate()
                .map(|(off, s)| {
                    let idx = win_start + off;
                    let selected = idx == state.selected_idx;
                    let prefix = if selected { "▎" } else { " " };
                    let row_style = if selected {
                        t.row_selected()
                    } else if idx % 2 == 0 {
                        t.row_even()
                    } else {
                        t.row_odd()
                    };
                    let sig_style = match s.signal.as_str() {
                        "BUY" => t.positive(),
                        "SELL" => t.negative(),
                        _ => t.warning(),
                    };
                    Row::new([
                        Cell::from(format!("{prefix}{}", s.ticker)).style(t.header()),
                        Cell::from(s.signal.clone()).style(sig_style),
                        Cell::from(format!("{:>8}", fmt_idr_int(s.price_idr))).style(t.label()),
                        Cell::from(format!("{:5.1}%", s.score_pct)).style(t.positive()),
                        Cell::from(
                            s.p_profit
                                .map(|v| format!("{:4.1}%", v * 100.0))
                                .unwrap_or_else(|| " --".into()),
                        )
                        .style(t.label()),
                        Cell::from(format!("{:>7}", fmt_idr_int(s.stop_loss_idr))).style(t.negative()),
                        Cell::from(format!("{:>7}", fmt_idr_int(s.take_profit_idr))).style(t.positive()),
                        Cell::from(format!("{:.2}", s.rr_ratio)).style(t.label()),
                        Cell::from(short_str(&s.track, 8)).style(t.muted()),
                    ])
                    .style(row_style)
                })
                .collect();

            let table = Table::new(
                rows,
                [
                    Constraint::Length(11),
                    Constraint::Length(5),
                    Constraint::Length(8),
                    Constraint::Length(6),
                    Constraint::Length(6),
                    Constraint::Length(7),
                    Constraint::Length(7),
                    Constraint::Length(5),
                    Constraint::Min(6),
                ],
            )
            .column_spacing(1)
            .header(header)
            .block(tbl_block);
            f.render_widget(table, body[0]);

            let right_chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Percentage(54), Constraint::Percentage(46)])
                .split(body[1]);

            let mut attr_lines = Vec::new();
            let mut prob_lines = Vec::new();
            if let Some(sig) = state.live_signals.get(state.selected_idx) {
                attr_lines.push(Line::from(vec![
                    Span::styled(format!(" {} ", sig.ticker), t.header()),
                    Span::styled(
                        format!(" {} ", sig.signal),
                        if sig.signal == "BUY" {
                            t.badge_positive()
                        } else if sig.signal == "SELL" {
                            t.badge_negative()
                        } else {
                            t.provenance_research()
                        },
                    ),
                ]));
                attr_lines.push(Line::from(vec![
                    Span::styled(" Model   : ", t.muted()),
                    Span::styled(
                        sig.model_id.as_deref().unwrap_or("momentum_fallback"),
                        t.header(),
                    ),
                ]));
                attr_lines.push(Line::from(vec![
                    Span::styled(" Track   : ", t.muted()),
                    Span::styled(sig.track.clone(), t.label()),
                ]));
                attr_lines.push(Line::from(vec![
                    Span::styled(" Price   : ", t.muted()),
                    Span::styled(format!("Rp {}", fmt_idr_int(sig.price_idr)), t.header()),
                ]));
                attr_lines.push(Line::from(vec![
                    Span::styled(" Stop    : ", t.muted()),
                    Span::styled(format!("Rp {}", fmt_idr_int(sig.stop_loss_idr)), t.negative()),
                ]));
                attr_lines.push(Line::from(vec![
                    Span::styled(" Target  : ", t.muted()),
                    Span::styled(format!("Rp {}", fmt_idr_int(sig.take_profit_idr)), t.positive()),
                ]));
                attr_lines.push(Line::from(vec![
                    Span::styled(" R:R     : ", t.muted()),
                    Span::styled(format!("{:.2}x", sig.rr_ratio), t.warning()),
                ]));
                attr_lines.push(Line::from(Span::styled(
                    " [o] Open fail-closed order ticket",
                    t.positive(),
                )));

                if let (Some(pl), Some(pn), Some(pp)) = (sig.p_loss, sig.p_neutral, sig.p_profit) {
                    let mut lp = vec![
                        Span::styled(" PROFIT  ", t.positive()),
                        Span::styled(format!("{:5.1}% ", pp * 100.0), t.positive()),
                    ];
                    lp.extend(charts::gauge_bar_spans(pp * 100.0, 18, t.positive(), t.track_style()));
                    let mut ln = vec![
                        Span::styled(" NEUTRAL ", t.label()),
                        Span::styled(format!("{:5.1}% ", pn * 100.0), t.muted()),
                    ];
                    ln.extend(charts::gauge_bar_spans(pn * 100.0, 18, t.label(), t.track_style()));
                    let mut ll = vec![
                        Span::styled(" LOSS    ", t.negative()),
                        Span::styled(format!("{:5.1}% ", pl * 100.0), t.negative()),
                    ];
                    ll.extend(charts::gauge_bar_spans(pl * 100.0, 18, t.negative(), t.track_style()));
                    prob_lines.push(Line::from(lp));
                    prob_lines.push(Line::from(ln));
                    prob_lines.push(Line::from(ll));
                } else {
                    prob_lines.push(Line::from(Span::styled(
                        " Momentum fallback (no ONNX probs)",
                        t.muted(),
                    )));
                }
            } else {
                attr_lines.push(Line::from(Span::styled(
                    " No live signals available (check ihsg_trading.db)",
                    t.muted(),
                )));
                prob_lines.push(Line::from(Span::styled(
                    " Press [m] to switch back to PIT+Research",
                    t.muted(),
                )));
            }

            f.render_widget(
                Paragraph::new(attr_lines)
                    .block(t.panel_block_widget("LIVE SIGNAL DETAILS", false))
                    .wrap(Wrap { trim: false }),
                right_chunks[0],
            );
            f.render_widget(
                Paragraph::new(prob_lines)
                    .block(t.panel_block_widget("ONNX PROBABILITIES", false)),
                right_chunks[1],
            );
        }
    }
}

fn draw_inspect(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(62), Constraint::Percentage(38)])
        .split(area);

    let left_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(62), Constraint::Percentage(38)])
        .split(cols[0]);

    let (bars, sma20): (&[folium_domain::OhlcvBar], &[Option<f64>]) = match state.inspect_data {
        Some(ref d) => (&d.ohlcv, &d.sma_20_series),
        None => (&[], &[]),
    };

    let candle_title = format!(
        "3:INSPECT {} (OHLC+VOL+SMA20) [←/→] Crosshair",
        state.active_ticker
    );
    charts::render_candlestick_chart(
        f,
        left_chunks[0],
        &candle_title,
        bars,
        sma20,
        state.crosshair_idx,
        t,
        true,
    );

    charts::render_ksei_bar_chart(
        f,
        left_chunks[1],
        "KSEI 12M FLOW DELTA (SMART-RETAIL / FOREIGN)",
        &state.ksei_rows,
        t,
        false,
    );

    // Right side: Technicals + ONNX probs + Research Drivers & PIT Valuation
    let right_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(8),
            Constraint::Length(6),
            Constraint::Min(8),
        ])
        .split(cols[1]);

    let fmt_opt = |v: Option<f64>, dec: usize| -> String {
        v.map(|x| format!("{x:.dec$}"))
            .unwrap_or_else(|| "--".into())
    };

    let tech_lines = if let Some(ref d) = state.inspect_data {
        let tc = &d.technicals;
        let rsi_st = match tc.rsi_14 {
            Some(r) if r >= 70.0 => t.negative(),
            Some(r) if r <= 30.0 => t.positive(),
            _ => t.label(),
        };
        vec![
            Line::from(vec![
                Span::styled(" RSI(14)  : ", t.muted()),
                Span::styled(format!("{:<8}", fmt_opt(tc.rsi_14, 1)), rsi_st),
                Span::styled("Vol20d: ", t.muted()),
                Span::styled(
                    tc.vol_20d_ann
                        .map(|v| format!("{v:.1}%"))
                        .unwrap_or_else(|| "--".into()),
                    t.label(),
                ),
            ]),
            Line::from(vec![
                Span::styled(" MACD     : ", t.muted()),
                Span::styled(fmt_opt(tc.macd, 2), t.label()),
                Span::styled(" | S ", t.muted()),
                Span::styled(fmt_opt(tc.macd_signal, 2), t.label()),
                Span::styled(" | H ", t.muted()),
                Span::styled(
                    fmt_opt(tc.macd_hist, 2),
                    if tc.macd_hist.unwrap_or(0.0) >= 0.0 {
                        t.positive()
                    } else {
                        t.negative()
                    },
                ),
            ]),
            Line::from(vec![
                Span::styled(" SMA 5/20 : ", t.muted()),
                Span::styled(
                    format!("{} / {}", fmt_opt(tc.sma_5, 0), fmt_opt(tc.sma_20, 0)),
                    t.warning(),
                ),
            ]),
            Line::from(vec![
                Span::styled(" ATR(14)  : ", t.muted()),
                Span::styled(fmt_opt(tc.atr_14, 1), t.label()),
            ]),
            Line::from(vec![
                Span::styled(" BB Band  : ", t.muted()),
                Span::styled(
                    format!("{} .. {}", fmt_opt(tc.bb_lower, 0), fmt_opt(tc.bb_upper, 0)),
                    t.label(),
                ),
            ]),
        ]
    } else {
        vec![Line::from(Span::styled(" No local technicals available", t.muted()))]
    };

    f.render_widget(
        Paragraph::new(tech_lines)
            .block(t.panel_block_widget("TECHNICALS", false))
            .wrap(Wrap { trim: false }),
        right_chunks[0],
    );

    // ONNX Probability Bars using high-contrast two-span gauge_bar_spans
    let onnx_lines = if let Some(ref d) = state.inspect_data {
        if let Some(p) = d.ml_probs {
            let pl = (p[0] as f64) * 100.0;
            let pn = (p[1] as f64) * 100.0;
            let pp = (p[2] as f64) * 100.0;
            let bar_w = right_chunks[1].width.saturating_sub(20).clamp(8, 22) as usize;
            let mut l_loss = vec![
                Span::styled(" LOSS    ", t.negative()),
                Span::styled(format!("{pl:5.1}% "), t.negative()),
            ];
            l_loss.extend(charts::gauge_bar_spans(pl, bar_w, t.negative(), t.track_style()));
            let mut l_neut = vec![
                Span::styled(" NEUTRAL ", t.label()),
                Span::styled(format!("{pn:5.1}% "), t.muted()),
            ];
            l_neut.extend(charts::gauge_bar_spans(pn, bar_w, t.label(), t.track_style()));
            let mut l_prof = vec![
                Span::styled(" PROFIT  ", t.positive()),
                Span::styled(format!("{pp:5.1}% "), t.positive()),
            ];
            l_prof.extend(charts::gauge_bar_spans(pp, bar_w, t.positive(), t.track_style()));
            vec![
                Line::from(Span::styled(
                    format!(
                        " Model: {}",
                        d.ml_model_id.as_deref().unwrap_or("production")
                    ),
                    t.muted(),
                )),
                Line::from(l_loss),
                Line::from(l_neut),
                Line::from(l_prof),
            ]
        } else {
            vec![Line::from(Span::styled(
                " No verified ONNX production model loaded",
                t.muted(),
            ))]
        }
    } else {
        vec![Line::from(Span::styled(" No ONNX data", t.muted()))]
    };

    f.render_widget(
        Paragraph::new(onnx_lines).block(t.panel_block_widget("ONNX PROBABILITIES", false)),
        right_chunks[1],
    );

    // Research Drivers & PIT Valuation (falls back to screener_rows when d.fundamentals is None)
    let pit_row = state
        .screener_rows
        .iter()
        .find(|r| r.symbol == state.active_ticker);
    let mut ev_lines = Vec::new();
    if let Some(ref d) = state.inspect_data {
        if let Some(ref rs) = d.research_signal {
            ev_lines.push(Line::from(vec![
                Span::styled(" ", t.label()),
                Span::styled(format!(" {} ", rs.model_id), t.provenance_research()),
            ]));
            ev_lines.push(Line::from(vec![
                Span::styled(" aZ ", t.muted()),
                Span::styled(
                    rs.alpha_z
                        .map(|v| format!("{v:+.3}"))
                        .unwrap_or_else(|| "--".into()),
                    if rs.alpha_z.unwrap_or(0.0) >= 0.0 {
                        t.positive()
                    } else {
                        t.negative()
                    },
                ),
                Span::styled(" | Conf ", t.muted()),
                Span::styled(format!("{}/5", rs.confidence_1_5.unwrap_or(0)), t.warning()),
                Span::styled(" | ", t.track_style()),
                Span::styled(rs.date.clone(), t.label()),
            ]));
            for drv in parse_top_drivers(rs.top_drivers.as_deref())
                .into_iter()
                .take(4)
            {
                ev_lines.push(Line::from(Span::styled(format!("  * {drv}"), t.label())));
            }
        } else {
            ev_lines.push(Line::from(Span::styled(
                " Research: no snapshot signal for ticker",
                t.muted(),
            )));
        }
        ev_lines.push(Line::from(Span::styled(" PIT VALUATION", t.table_header())));
        if let Some(ref fd) = d.fundamentals {
            ev_lines.push(Line::from(vec![
                Span::styled(" Sector : ", t.muted()),
                Span::styled(fd.sector.as_deref().unwrap_or("Unclassified"), t.label()),
            ]));
            ev_lines.push(Line::from(vec![
                Span::styled(" P/E    : ", t.muted()),
                Span::styled(
                    fd.pe.map(|v| format!("{v:.1}x")).unwrap_or_else(|| "--".into()),
                    t.label(),
                ),
                Span::styled("   P/B : ", t.muted()),
                Span::styled(
                    fd.pb.map(|v| format!("{v:.1}x")).unwrap_or_else(|| "--".into()),
                    t.label(),
                ),
            ]));
            ev_lines.push(Line::from(vec![
                Span::styled(" ROE    : ", t.muted()),
                Span::styled(
                    fd.roe
                        .map(|v| format!("{:.1}%", v * 100.0))
                        .unwrap_or_else(|| "--".into()),
                    t.label(),
                ),
                Span::styled("   DER : ", t.muted()),
                Span::styled(
                    fd.der.map(|v| format!("{v:.2}")).unwrap_or_else(|| "--".into()),
                    t.label(),
                ),
            ]));
        } else if let Some(r) = pit_row {
            let mut flags = Vec::new();
            if r.ey_quarantined {
                flags.push("EY!");
            }
            if r.revenue_quarantined {
                flags.push("REV!");
            }
            if r.currency_switched {
                flags.push("FX");
            }
            if r.avail_source.as_deref() == Some("statutory_lag") {
                flags.push("ST");
            }
            ev_lines.push(Line::from(vec![
                Span::styled(" Sector : ", t.muted()),
                Span::styled(
                    short_str(r.sector.as_deref().unwrap_or("Unclassified"), 28),
                    t.label(),
                ),
            ]));
            ev_lines.push(Line::from(vec![
                Span::styled(" ADV20  : ", t.muted()),
                Span::styled(fmt_adv_compact(r.adv20_idr), t.header()),
                Span::styled("   Rank: ", t.muted()),
                Span::styled(
                    r.factor_rank_pct
                        .map(|v| format!("{v:.1}"))
                        .unwrap_or_else(|| "--".into()),
                    t.positive(),
                ),
            ]));
            ev_lines.push(Line::from(vec![
                Span::styled(" ROE    : ", t.muted()),
                Span::styled(
                    r.roe_ann
                        .map(|v| format!("{:.1}%", v * 100.0))
                        .unwrap_or_else(|| "--".into()),
                    t.label(),
                ),
                Span::styled("   Margin: ", t.muted()),
                Span::styled(
                    r.net_margin
                        .map(|v| format!("{:.1}%", v * 100.0))
                        .unwrap_or_else(|| "--".into()),
                    t.label(),
                ),
            ]));
            ev_lines.push(Line::from(vec![
                Span::styled(" EY     : ", t.muted()),
                Span::styled(
                    r.earnings_yield_pit
                        .map(|v| format!("{:.1}%", v * 100.0))
                        .unwrap_or_else(|| "--".into()),
                    t.label(),
                ),
                Span::styled("   D/E   : ", t.muted()),
                Span::styled(
                    r.debt_to_equity
                        .map(|v| format!("{v:.2}"))
                        .unwrap_or_else(|| "--".into()),
                    t.label(),
                ),
            ]));
            ev_lines.push(Line::from(vec![
                Span::styled(" Flags  : ", t.muted()),
                Span::styled(
                    if flags.is_empty() {
                        "clean".into()
                    } else {
                        flags.join(" ")
                    },
                    if r.ey_quarantined || r.revenue_quarantined {
                        t.negative()
                    } else if r.currency_switched {
                        t.warning()
                    } else {
                        t.positive()
                    },
                ),
            ]));
        } else {
            ev_lines.push(Line::from(Span::styled(
                " No local or PIT fundamentals stored",
                t.muted(),
            )));
        }
    } else if let Some(r) = pit_row {
        ev_lines.push(Line::from(Span::styled(
            format!(" PIT-only snapshot: {} (no local OHLCV)", r.symbol),
            t.muted(),
        )));
    }

    f.render_widget(
        Paragraph::new(ev_lines)
            .block(t.panel_block_widget("RESEARCH DRIVERS & PIT VALUATION", false))
            .wrap(Wrap { trim: false }),
        right_chunks[2],
    );
}

fn draw_portfolio(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let Some(ref sum) = state.portfolio else {
        f.render_widget(
            Paragraph::new(" Portfolio summary unavailable.")
                .style(t.negative())
                .block(t.panel_block_widget("4:PORTFOLIO", true)),
            area,
        );
        return;
    };

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(4),
            Constraint::Min(9),
            Constraint::Length(9),
        ])
        .split(area);

    let kpi = Paragraph::new(vec![
        Line::from(vec![
            Span::styled(" NAV ", t.muted()),
            Span::styled(format!("{:<12}", fmt_idr_compact(sum.nav_idr)), t.header()),
            Span::styled("  Cash ", t.muted()),
            Span::styled(format!("{:<12}", fmt_idr_compact(sum.cash_idr)), t.label()),
            Span::styled("  Mkt Val ", t.muted()),
            Span::styled(format!("{:<12}", fmt_idr_compact(sum.market_value_idr)), t.label()),
            Span::styled("  Ret ", t.muted()),
            Span::styled(
                format!("{:+.2}%", sum.total_return_pct),
                if sum.total_return_pct >= 0.0 {
                    t.positive()
                } else {
                    t.negative()
                },
            ),
            Span::styled("  DD ", t.muted()),
            Span::styled(format!("{:.2}%", sum.drawdown_pct), t.negative()),
        ]),
        Line::from(vec![
            Span::styled(" Realized ", t.muted()),
            Span::styled(format!("{:<12}", fmt_idr_compact(sum.realized_pnl_idr)), t.label()),
            Span::styled("  Unrealized ", t.muted()),
            Span::styled(format!("{:<12}", fmt_idr_compact(sum.unrealized_pnl_idr)), t.label()),
            Span::styled("  Open Pos ", t.muted()),
            Span::styled(format!("{:<4}", sum.positions.len()), t.header()),
            Span::styled("  [e] Export Ledger CSV", t.positive()),
        ]),
    ])
    .block(t.panel_block_widget("4:PORTFOLIO (APPEND-ONLY LEDGER)", true));
    f.render_widget(kpi, chunks[0]);

    let mid = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(62), Constraint::Percentage(38)])
        .split(chunks[1]);

    if sum.positions.is_empty() {
        let empty = vec![
            Line::from(""),
            Line::from(Span::styled(
                " No open positions (100% RDN Cash).",
                t.header(),
            )),
            Line::from(Span::styled(
                " Press [o] to preview an IDX paper order or [2] SCAN to inspect signals.",
                t.muted(),
            )),
        ];
        f.render_widget(
            Paragraph::new(empty)
                .block(t.panel_block_widget("HOLDINGS [0]", false))
                .wrap(Wrap { trim: false }),
            mid[0],
        );
    } else {
        let header = Row::new([
            "Ticker",
            "Lots",
            "Avg Cost",
            "Last",
            "Mkt Val",
            "Unreal%",
            "Wt%",
            "Sector",
        ])
        .style(t.table_header());
        let rows: Vec<Row<'_>> = sum
            .positions
            .iter()
            .enumerate()
            .map(|(idx, p)| {
                let st = if p.unrealized_pnl_idr >= 0.0 {
                    t.positive()
                } else {
                    t.negative()
                };
                Row::new([
                    Cell::from(p.ticker.clone()).style(t.header()),
                    Cell::from(format!("{}", p.lots)).style(t.label()),
                    Cell::from(fmt_idr_int(p.avg_price_idr)).style(t.label()),
                    Cell::from(fmt_idr_int(p.last_price_idr)).style(t.label()),
                    Cell::from(fmt_idr_compact(p.market_value_idr)).style(t.label()),
                    Cell::from(format!("{:+.1}%", p.unrealized_pnl_pct)).style(st),
                    Cell::from(format!("{:.1}%", p.weight_pct)).style(t.label()),
                    Cell::from(short_str(&p.sector, 14)).style(t.muted()),
                ])
                .style(if idx % 2 == 0 {
                    t.row_even()
                } else {
                    t.row_odd()
                })
            })
            .collect();
        let hold_title = format!("HOLDINGS [{}]", sum.positions.len());
        let tbl = Table::new(
            rows,
            [
                Constraint::Length(10),
                Constraint::Length(5),
                Constraint::Length(9),
                Constraint::Length(9),
                Constraint::Length(12),
                Constraint::Length(8),
                Constraint::Length(6),
                Constraint::Min(8),
            ],
        )
        .column_spacing(1)
        .header(header)
        .block(t.panel_block_widget(&hold_title, false));
        f.render_widget(tbl, mid[0]);
    }

    // Risk & Sector Exposure panel
    let max_sec_pct = (state.app.config.risk.max_sector_pct * 100.0).max(1.0);
    let mut by_sector: BTreeMap<String, f64> = BTreeMap::new();
    for p in &sum.positions {
        *by_sector.entry(p.sector.clone()).or_insert(0.0) += p.weight_pct;
    }
    let rs = &state.risk_status;
    let mut sec_lines = vec![Line::from(vec![
        Span::styled(" Kill-Switch : ", t.muted()),
        if rs.kill_switch_active {
            Span::styled(" LOCKED ", t.badge_negative())
        } else {
            Span::styled(" ARMED ", t.badge_positive())
        },
        Span::styled("  ([K] toggle)", t.muted()),
    ])];

    let dd_lim = rs.max_drawdown_stop.abs().max(0.01);
    let dd_util = (rs.drawdown_pct.abs() / dd_lim) * 100.0;
    let dd_st = if dd_util >= 80.0 {
        t.negative()
    } else if dd_util >= 50.0 {
        t.warning()
    } else {
        t.positive()
    };
    let mut dd_line = vec![
        Span::styled(" Drawdown    : ", t.muted()),
        Span::styled(format!("{:+5.1}%/-{:.0}% ", rs.drawdown_pct, dd_lim), dd_st),
    ];
    dd_line.extend(charts::gauge_bar_spans(dd_util, 10, dd_st, t.track_style()));
    sec_lines.push(Line::from(dd_line));

    let dl_lim = rs.daily_loss_limit.abs().max(0.01);
    let dl_util = (rs.daily_pnl_pct.min(0.0).abs() / dl_lim) * 100.0;
    let dl_st = if dl_util >= 80.0 {
        t.negative()
    } else if dl_util >= 50.0 {
        t.warning()
    } else {
        t.positive()
    };
    let mut dl_line = vec![
        Span::styled(" Daily PnL   : ", t.muted()),
        Span::styled(format!("{:+5.1}%/-{:.0}% ", rs.daily_pnl_pct, dl_lim), dl_st),
    ];
    dl_line.extend(charts::gauge_bar_spans(dl_util, 10, dl_st, t.track_style()));
    sec_lines.push(Line::from(dl_line));

    sec_lines.push(Line::from(Span::styled(
        format!(" SECTOR EXPOSURE (CAP {:.0}%)", max_sec_pct),
        t.table_header(),
    )));
    if by_sector.is_empty() {
        sec_lines.push(Line::from(Span::styled(
            " 100% RDN Cash | 0% sector risk",
            t.muted(),
        )));
    } else {
        for (sec, wt) in by_sector.into_iter().take(4) {
            let util = (wt / max_sec_pct) * 100.0;
            let bar_st = if util >= 100.0 {
                t.negative()
            } else if util >= 80.0 {
                t.warning()
            } else {
                t.positive()
            };
            let mut line = vec![
                Span::styled(format!(" {:<11} ", short_str(&sec, 11)), t.label()),
                Span::styled(format!("{wt:>4.1}% "), bar_st),
            ];
            line.extend(charts::gauge_bar_spans(util, 12, bar_st, t.track_style()));
            sec_lines.push(Line::from(line));
        }
    }
    sec_lines.push(Line::from(Span::styled(
        " Fees: Buy 0.15% | Sell 0.25% | BEI 0.043%",
        t.muted(),
    )));

    f.render_widget(
        Paragraph::new(sec_lines).block(t.panel_block_widget("RISK & SECTOR EXPOSURE", false)),
        mid[1],
    );

    // Recent fills
    if state.recent_fills.is_empty() {
        let empty_fills = vec![
            Line::from(""),
            Line::from(Span::styled(
                " No executed fills yet.",
                t.header(),
            )),
            Line::from(Span::styled(
                " Orders require [p] pre-trade risk preview before execution.",
                t.muted(),
            )),
        ];
        f.render_widget(
            Paragraph::new(empty_fills).block(t.panel_block_widget("RECENT FILLS [0]", false)),
            chunks[2],
        );
    } else {
        let fill_header =
            Row::new(["Time", "Ticker", "Side", "Shares", "Exec Price", "Comm+Tax+Levy"])
                .style(t.table_header());
        let fill_title = format!("RECENT FILLS [{}]", state.recent_fills.len());
        let fill_block = t.panel_block_widget(&fill_title, false);
        let fill_inner = fill_block.inner(chunks[2]);
        let max_fills = fill_inner.height.saturating_sub(1) as usize;
        let fill_rows: Vec<Row<'_>> = state
            .recent_fills
            .iter()
            .take(max_fills)
            .enumerate()
            .map(|(idx, fl)| {
                let side_st = if fl.side == Side::Buy {
                    t.positive()
                } else {
                    t.negative()
                };
                let fees = sen_to_idr(fl.commission_sen + fl.tax_sen + fl.levy_sen);
                Row::new([
                    Cell::from(fl.executed_at.chars().take(19).collect::<String>()).style(t.muted()),
                    Cell::from(fl.ticker.clone()).style(t.header()),
                    Cell::from(fl.side.as_str()).style(side_st),
                    Cell::from(fmt_idr_int(fl.quantity_shares as f64)).style(t.label()),
                    Cell::from(format!("Rp {}", fmt_idr_int(sen_to_idr(fl.execution_price_sen))))
                        .style(t.label()),
                    Cell::from(format!("Rp {}", fmt_idr_int(fees))).style(t.muted()),
                ])
                .style(if idx % 2 == 0 {
                    t.row_even()
                } else {
                    t.row_odd()
                })
            })
            .collect();
        let fill_tbl = Table::new(
            fill_rows,
            [
                Constraint::Length(20),
                Constraint::Length(10),
                Constraint::Length(6),
                Constraint::Length(10),
                Constraint::Length(14),
                Constraint::Min(14),
            ],
        )
        .column_spacing(1)
        .header(fill_header)
        .block(fill_block);
        f.render_widget(fill_tbl, chunks[2]);
    }
}

fn draw_backtest(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(7),
            Constraint::Length(1),
            Constraint::Min(9),
            Constraint::Length(7),
        ])
        .split(area);

    // 1. Walk-Forward Model Arena Comparison Table
    let arena_hdr = Row::new([
        "Strategy",
        "Track",
        "Status",
        "Return",
        "CAGR",
        "Sharpe",
        "MaxDD",
        "Win%",
        "Trades",
    ])
    .style(t.table_header());

    let arena_rows: Vec<Row<'_>> = state
        .arena_entries
        .iter()
        .enumerate()
        .map(|(idx, a)| {
            let selected = idx == state.arena_selected_idx;
            let prefix = if selected { "▎" } else { " " };
            let row_style = if selected {
                t.row_selected()
            } else if idx % 2 == 0 {
                t.row_even()
            } else {
                t.row_odd()
            };
            let track_st = if a.track == "research" {
                t.warning()
            } else if a.track == "production" {
                t.positive()
            } else {
                t.label()
            };
            let ret_st = if a.total_return_pct >= 0.0 {
                t.positive()
            } else {
                t.negative()
            };
            Row::new([
                Cell::from(format!("{prefix}{}", short_str(&a.label, 31))).style(t.header()),
                Cell::from(a.track.to_uppercase()).style(track_st),
                Cell::from(if a.available { "READY" } else { "N/A" })
                    .style(if a.available { t.positive() } else { t.muted() }),
                Cell::from(format!("{:+.2}%", a.total_return_pct)).style(ret_st),
                Cell::from(format!("{:+.2}%", a.cagr_pct)).style(t.label()),
                Cell::from(format!("{:.2}", a.sharpe)).style(t.label()),
                Cell::from(format!("{:.2}%", a.max_drawdown_pct)).style(t.negative()),
                Cell::from(format!("{:.1}%", a.win_rate)).style(t.label()),
                Cell::from(fmt_idr_int(a.n_trades as f64)).style(t.muted()),
            ])
            .style(row_style)
        })
        .collect();

    let arena_tbl = Table::new(
        arena_rows,
        [
            Constraint::Length(33),
            Constraint::Length(10),
            Constraint::Length(6),
            Constraint::Length(8),
            Constraint::Length(8),
            Constraint::Length(6),
            Constraint::Length(8),
            Constraint::Length(6),
            Constraint::Min(7),
        ],
    )
    .column_spacing(1)
    .header(arena_hdr)
    .block(t.panel_block_widget("5:BACKTEST WALK-FORWARD ARENA", true));
    f.render_widget(arena_tbl, chunks[0]);

    // Selected strategy detail strip (Sortino, Profit Factor, notes)
    let note_line = if let Some(sel) = state.arena_entries.get(state.arena_selected_idx) {
        let note_txt = if sel.notes.is_empty() {
            if sel.n_trades == 0 {
                "No overlapping price bars or signals triggered.".to_string()
            } else {
                "Press [r] to replay selected strategy or [e] to export HTML report.".to_string()
            }
        } else {
            sel.notes.replace('—', "-")
        };
        Line::from(vec![
            Span::styled(" SELECTED: ", t.muted()),
            Span::styled(format!("{} ", sel.label), t.header()),
            Span::styled(
                format!("| Sortino {:.2} | PF {:.2} | ", sel.sortino, sel.profit_factor),
                t.label(),
            ),
            Span::styled(
                short_str(&note_txt, chunks[1].width.saturating_sub(56) as usize),
                t.warning(),
            ),
        ])
    } else {
        Line::from(Span::styled(" Press [r] to populate Walk-Forward Arena.", t.muted()))
    };
    f.render_widget(Paragraph::new(note_line).style(Style::default().bg(t.bg)), chunks[1]);

    // 2. Equity vs Benchmark & Drawdown Chart
    if let Some(ref rep) = state.backtest_report {
        let m = &rep.metrics;
        let chart_title = format!(
            "EQUITY vs BENCHMARK ({}) | Ret {:+.2}% | Sharpe {:.2} | MaxDD {:.2}% | Trades {}",
            rep.strategy.to_uppercase(),
            m.total_return_pct,
            m.sharpe_ratio,
            m.max_drawdown_pct,
            fmt_idr_int(m.n_trades as f64)
        );
        charts::render_equity_drawdown_chart(
            f,
            chunks[2],
            &chart_title,
            &rep.equity_curve,
            &rep.benchmark_curve,
            t,
            false,
        );

        // 3. Per-fold metrics table
        let fold_hdr =
            Row::new(["Fold", "Start", "End", "Bars", "Return", "MaxDD", "Sharpe", "Trades", "Win%"])
                .style(t.table_header());
        let fold_rows: Vec<Row<'_>> = rep
            .folds
            .iter()
            .enumerate()
            .map(|(idx, fl)| {
                let r_st = if fl.total_return_pct >= 0.0 {
                    t.positive()
                } else {
                    t.negative()
                };
                Row::new([
                    Cell::from(format!("Fold {}", fl.fold_id)).style(t.header()),
                    Cell::from(fl.start_date.clone()).style(t.label()),
                    Cell::from(fl.end_date.clone()).style(t.label()),
                    Cell::from(format!("{}", fl.n_bars)).style(t.muted()),
                    Cell::from(format!("{:+.2}%", fl.total_return_pct)).style(r_st),
                    Cell::from(format!("{:.2}%", fl.max_drawdown_pct)).style(t.negative()),
                    Cell::from(format!("{:.2}", fl.sharpe)).style(t.label()),
                    Cell::from(format!("{}", fl.n_trades)).style(t.label()),
                    Cell::from(format!("{:.1}%", fl.win_rate)).style(t.label()),
                ])
                .style(if idx % 2 == 0 {
                    t.row_even()
                } else {
                    t.row_odd()
                })
            })
            .collect();
        let fold_tbl = Table::new(
            fold_rows,
            [
                Constraint::Length(8),
                Constraint::Length(12),
                Constraint::Length(12),
                Constraint::Length(6),
                Constraint::Length(9),
                Constraint::Length(8),
                Constraint::Length(8),
                Constraint::Length(8),
                Constraint::Min(7),
            ],
        )
        .column_spacing(1)
        .header(fold_hdr)
        .block(t.panel_block_widget("WALK-FORWARD FOLDS", false));
        f.render_widget(fold_tbl, chunks[3]);
    } else {
        f.render_widget(
            Paragraph::new(" Press [r] to run backtest on selected strategy.")
                .block(t.panel_block_widget("EQUITY & FOLDS", false)),
            chunks[2],
        );
        f.render_widget(
            Paragraph::new(" No walk-forward folds yet.").block(t.panel_block_widget("FOLDS", false)),
            chunks[3],
        );
    }
}

fn draw_system(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(58), Constraint::Percentage(42)])
        .split(area);

    let left_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(8), Constraint::Min(8)])
        .split(cols[0]);

    let right_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(10), Constraint::Length(9)])
        .split(cols[1]);

    // Left Top: Model Registry Table
    let reg_title = format!(
        "6:SYSTEM MODEL REGISTRY [{}/{}]",
        if state.models.is_empty() {
            0
        } else {
            state.system_selected_idx + 1
        },
        state.models.len()
    );
    let reg_block = t.panel_block_widget(&reg_title, true);
    let reg_inner = reg_block.inner(left_chunks[0]);
    let vp_models = reg_inner.height.saturating_sub(1) as usize;
    let (m_start, m_end) =
        visible_window(state.system_selected_idx, state.models.len(), vp_models);

    let header = Row::new(["Version ID", "Type", "Track", "Stage", "Op", "AUC", "F1"])
        .style(t.table_header());
    let rows: Vec<Row<'_>> = state.models[m_start..m_end]
        .iter()
        .enumerate()
        .map(|(off, m)| {
            let idx = m_start + off;
            let selected = idx == state.system_selected_idx;
            let prefix = if selected { "▎" } else { " " };
            let row_style = if selected {
                t.row_selected()
            } else if idx % 2 == 0 {
                t.row_even()
            } else {
                t.row_odd()
            };
            let track_st = if m.track == ModelTrack::Production {
                t.positive()
            } else {
                t.warning()
            };
            let stage_st = match m.stage.as_str() {
                "production" => t.positive(),
                "archived" | "rejected" => t.muted(),
                _ => t.warning(),
            };
            Row::new([
                Cell::from(format!("{prefix}{}", short_str(&m.version_id, 22))).style(t.header()),
                Cell::from(short_str(&m.model_type, 8)).style(t.label()),
                Cell::from(if m.track == ModelTrack::Production {
                    "PROD"
                } else {
                    "RES"
                })
                .style(track_st),
                Cell::from(short_str(&m.stage, 10)).style(stage_st),
                Cell::from(format!("{}", m.opset_version)).style(t.muted()),
                Cell::from(
                    m.oos_auc_ovr
                        .map(|v| format!("{v:.3}"))
                        .unwrap_or_else(|| "--".into()),
                )
                .style(t.label()),
                Cell::from(
                    m.oos_f1_macro
                        .map(|v| format!("{v:.3}"))
                        .unwrap_or_else(|| "--".into()),
                )
                .style(t.label()),
            ])
            .style(row_style)
        })
        .collect();
    let tbl = Table::new(
        rows,
        [
            Constraint::Min(20),
            Constraint::Length(8),
            Constraint::Length(5),
            Constraint::Length(10),
            Constraint::Length(3),
            Constraint::Length(6),
            Constraint::Length(6),
        ],
    )
    .column_spacing(1)
    .header(header)
    .block(reg_block);
    f.render_widget(tbl, left_chunks[0]);

    // Left Bottom: Cleanly formatted Risk Audit Log
    let rs = &state.risk_status;
    if rs.recent_events.is_empty() {
        f.render_widget(
            Paragraph::new(" No risk audit events logged yet. Press [K] to test Kill-Switch.")
                .style(t.muted())
                .block(t.panel_block_widget("RISK AUDIT LOG [0]", false)),
            left_chunks[1],
        );
    } else {
        let ev_title = format!("RISK AUDIT LOG [{}]", rs.recent_events.len());
        let ev_block = t.panel_block_widget(&ev_title, false);
        let ev_inner = ev_block.inner(left_chunks[1]);
        let max_ev = ev_inner.height.saturating_sub(1) as usize;
        let ev_hdr = Row::new(["Time", "Sev", "Event", "Summary"]).style(t.table_header());
        let ev_rows: Vec<Row<'_>> = rs
            .recent_events
            .iter()
            .take(max_ev)
            .enumerate()
            .map(|(idx, ev)| {
                let sev_st = match ev.severity.as_str() {
                    "CRITICAL" => t.negative(),
                    "WARNING" => t.warning(),
                    _ => t.positive(),
                };
                let ts = ev
                    .created_at
                    .get(5..19)
                    .map(|s| s.replace('T', " "))
                    .unwrap_or_else(|| ev.created_at.chars().take(14).collect());
                let ev_short = ev.event_type.replace("KILL_SWITCH_", "KS_");
                Row::new([
                    Cell::from(ts).style(t.muted()),
                    Cell::from(short_str(&ev.severity, 8)).style(sev_st),
                    Cell::from(short_str(&ev_short, 14)).style(t.header()),
                    Cell::from(format_audit_details(&ev.details_json)).style(t.label()),
                ])
                .style(if idx % 2 == 0 {
                    t.row_even()
                } else {
                    t.row_odd()
                })
            })
            .collect();
        let ev_tbl = Table::new(
            ev_rows,
            [
                Constraint::Length(14),
                Constraint::Length(8),
                Constraint::Length(14),
                Constraint::Min(18),
            ],
        )
        .column_spacing(1)
        .header(ev_hdr)
        .block(ev_block);
        f.render_widget(ev_tbl, left_chunks[1]);
    }

    // Right Top: Selected Model Details
    let mut det_lines = Vec::new();
    if let Some(m) = state.models.get(state.system_selected_idx) {
        det_lines.push(Line::from(vec![
            Span::styled(format!(" {} ", m.version_id), t.header()),
        ]));
        det_lines.push(Line::from(vec![
            Span::styled(" Track/Stage : ", t.muted()),
            if m.track == ModelTrack::Production {
                Span::styled(" PRODUCTION ", t.badge_positive())
            } else {
                Span::styled(" RESEARCH ", t.provenance_research())
            },
            Span::raw(" "),
            Span::styled(format!(" {} ", m.stage.to_uppercase()), t.badge_muted()),
        ]));
        det_lines.push(Line::from(vec![
            Span::styled(" Format/Op   : ", t.muted()),
            Span::styled(format!("{} | opset {}", m.runtime_format, m.opset_version), t.label()),
        ]));
        det_lines.push(Line::from(vec![
            Span::styled(" OOS AUC     : ", t.muted()),
            Span::styled(
                m.oos_auc_ovr
                    .map(|v| format!("{v:.4}"))
                    .unwrap_or_else(|| "--".into()),
                t.header(),
            ),
            Span::styled("  F1: ", t.muted()),
            Span::styled(
                m.oos_f1_macro
                    .map(|v| format!("{v:.4}"))
                    .unwrap_or_else(|| "--".into()),
                t.label(),
            ),
        ]));
        det_lines.push(Line::from(vec![
            Span::styled(" OOS LogLoss : ", t.muted()),
            Span::styled(
                m.oos_log_loss
                    .map(|v| format!("{v:.4}"))
                    .unwrap_or_else(|| "--".into()),
                t.label(),
            ),
        ]));
        det_lines.push(Line::from(vec![
            Span::styled(" Schema Hash : ", t.muted()),
            Span::styled(
                m.feature_schema_hash
                    .chars()
                    .take(16)
                    .collect::<String>(),
                t.label(),
            ),
        ]));
        det_lines.push(Line::from(vec![
            Span::styled(" Bundle Dir  : ", t.muted()),
            Span::styled(short_str(&m.bundle_dir, 32), t.muted()),
        ]));
        if !m.description.is_empty() {
            det_lines.push(Line::from(vec![
                Span::styled(" Notes       : ", t.muted()),
                Span::styled(m.description.clone(), t.label()),
            ]));
        }
        det_lines.push(Line::from(""));
        if m.track == ModelTrack::Research {
            det_lines.push(Line::from(vec![
                Span::styled(" ", t.label()),
                Span::styled(" 403 RESEARCH LOCKED ", t.provenance_research()),
                Span::styled("  [p] Blocked  [a] Archive", t.muted()),
            ]));
        } else {
            det_lines.push(Line::from(vec![
                Span::styled(" Actions     : ", t.muted()),
                Span::styled("[p] Promote", t.positive()),
                Span::styled("  |  ", t.track_style()),
                Span::styled("[a] Archive", t.warning()),
            ]));
        }
    } else {
        det_lines.push(Line::from(Span::styled(
            " No models registered in folium_state.db",
            t.muted(),
        )));
    }
    f.render_widget(
        Paragraph::new(det_lines)
            .block(t.panel_block_widget("SELECTED MODEL DETAILS", false))
            .wrap(Wrap { trim: false }),
        right_chunks[0],
    );

    // Right Bottom: Governance & Data Health
    let dd_lim = rs.max_drawdown_stop.abs().max(0.01);
    let dd_util = (rs.drawdown_pct.abs() / dd_lim) * 100.0;
    let dd_st = if dd_util >= 80.0 {
        t.negative()
    } else if dd_util >= 50.0 {
        t.warning()
    } else {
        t.positive()
    };
    let dl_lim = rs.daily_loss_limit.abs().max(0.01);
    let dl_util = (rs.daily_pnl_pct.min(0.0).abs() / dl_lim) * 100.0;
    let dl_st = if dl_util >= 80.0 {
        t.negative()
    } else if dl_util >= 50.0 {
        t.warning()
    } else {
        t.positive()
    };

    let mut dd_line = vec![
        Span::styled(" Drawdown : ", t.muted()),
        Span::styled(format!("{:+5.2}%/-{:.0}% ", rs.drawdown_pct, dd_lim), dd_st),
    ];
    dd_line.extend(charts::gauge_bar_spans(dd_util, 10, dd_st, t.track_style()));
    let mut dl_line = vec![
        Span::styled(" Daily    : ", t.muted()),
        Span::styled(format!("{:+5.2}%/-{:.0}% ", rs.daily_pnl_pct, dl_lim), dl_st),
    ];
    dl_line.extend(charts::gauge_bar_spans(dl_util, 10, dl_st, t.track_style()));

    let min_d = state.market_date_range.0.as_deref().unwrap_or("--");
    let max_d = state.market_date_range.1.as_deref().unwrap_or("--");
    let snap_as_of = state.snapshot_meta.data_as_of.as_deref().unwrap_or("--");
    let res_id = state
        .snapshot_meta
        .active_research_model_id
        .as_deref()
        .unwrap_or("none");

    let gov_lines = vec![
        Line::from(vec![
            Span::styled(" Kill-Sw  : ", t.muted()),
            if rs.kill_switch_active {
                Span::styled(" LOCKED ", t.badge_negative())
            } else {
                Span::styled(" ARMED ", t.badge_positive())
            },
            Span::styled("  [K] Toggle", t.label()),
        ]),
        Line::from(dd_line),
        Line::from(dl_line),
        Line::from(vec![
            Span::styled(" Market   : ", t.muted()),
            Span::styled(
                format!(
                    "{} rows / {} live",
                    fmt_idr_int(state.health_cache.price_rows as f64),
                    state.health_cache.ticker_count
                ),
                t.label(),
            ),
        ]),
        Line::from(vec![
            Span::styled(" Span     : ", t.muted()),
            Span::styled(format!("{min_d} .. {max_d}"), t.label()),
        ]),
        Line::from(vec![
            Span::styled(" Snapshot : ", t.muted()),
            Span::styled(
                format!("as-of {snap_as_of} | {}", short_str(res_id, 18)),
                if state.snapshot_meta.available {
                    t.positive()
                } else {
                    t.warning()
                },
            ),
        ]),
    ];

    f.render_widget(
        Paragraph::new(gov_lines).block(t.panel_block_widget("GOVERNANCE & DATA HEALTH", false)),
        right_chunks[1],
    );
}

fn draw_footer(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    if state.prompt_mode {
        f.render_widget(
            Paragraph::new(format!(" /{}█", state.prompt_input))
                .style(Style::default().bg(t.panel).fg(t.accent_hover)),
            area,
        );
        return;
    }

    let status_fg = if state.status_line.contains("403")
        || state.status_line.contains("CRITICAL")
        || state.status_line.contains("failed")
        || state.status_line.contains("error")
        || state.status_line.contains("REJECTED")
    {
        t.negative
    } else if state.status_line.contains("FILLED")
        || state.status_line.contains("Exported")
        || state.status_line.contains("Promoted")
        || state.status_line.contains("APPROVED")
    {
        t.accent
    } else {
        t.text_secondary
    };

    let keys = match state.screen {
        Screen::Cmd => "[j/k] Nav [Enter] Inspect [s] Sort [o] Order [K] Kill [?] Help",
        Screen::Scan => "[j/k] Nav [m] Mode [s] Sort [f] IDX500 [Enter] Inspect [o] Order",
        Screen::Inspect => "[←/→] Crosshair [c] Clear [r] Refresh [/] Ticker [o] Order",
        Screen::Portfolio => "[e] Export CSV [o] Order [K] Kill [?] Help",
        Screen::Backtest => "[j/k] Arena [r] Run [e] Export HTML [?] Help",
        Screen::System => "[j/k] Model [p] Promote [a] Archive [K] Kill [?] Help",
    };
    let rows_k = (state.health_cache.price_rows as f64) / 1000.0;
    let right_txt = format!(
        "{rows_k:.1}K/{} live | {keys} ",
        state.health_cache.ticker_count
    );

    let total_w = area.width as usize;
    let right_w = right_txt.chars().count();
    let max_left = total_w.saturating_sub(right_w + 3).max(8);
    let left_txt = format!(" {}", short_str(&state.status_line, max_left));
    let left_w = left_txt.chars().count();

    let mut spans = vec![Span::styled(left_txt, Style::default().fg(status_fg))];
    if total_w > left_w + right_w + 1 {
        spans.push(Span::raw(" ".repeat(total_w - left_w - right_w)));
        spans.push(Span::styled(right_txt, t.muted()));
    } else if total_w > left_w + 14 {
        let short_k = short_str(keys, total_w.saturating_sub(left_w + 2));
        spans.push(Span::raw("  "));
        spans.push(Span::styled(short_k, t.muted()));
    }

    f.render_widget(
        Paragraph::new(Line::from(spans)).style(Style::default().bg(t.panel)),
        area,
    );
}

fn draw_order_modal(f: &mut Frame<'_>, root: Rect, state: &TuiState) {
    let t = &state.theme;
    let w = root.width.min(72);
    let h = root.height.min(18);
    let rect = Rect::new(
        root.x + (root.width.saturating_sub(w)) / 2,
        root.y + (root.height.saturating_sub(h)) / 2,
        w,
        h,
    );
    f.render_widget(Clear, rect);

    let f_tk = state.modal.focused_field == OrderField::Ticker;
    let f_sd = state.modal.focused_field == OrderField::Side;
    let f_lt = state.modal.focused_field == OrderField::Lots;
    let f_px = state.modal.focused_field == OrderField::Price;

    let mut lines = Vec::new();
    if state.modal.locked_research {
        lines.push(Line::from(vec![
            Span::styled(" ", t.label()),
            Span::styled(
                " RESEARCH ONLY: REPLAY ONLY (EXECUTION LOCKED) ",
                t.provenance_research(),
            ),
        ]));
    } else if state.app.is_kill_switch_active() {
        lines.push(Line::from(vec![
            Span::styled(" ", t.label()),
            Span::styled(" KILL-SWITCH ACTIVE: ORDERS BLOCKED ", t.badge_negative()),
        ]));
    }

    lines.push(Line::from(vec![
        Span::styled(if f_tk { " ▸ Ticker : " } else { "   Ticker : " }, t.muted()),
        Span::styled(
            format!(" {}{} ", state.modal.ticker, if f_tk { "█" } else { "" }),
            t.focus_field(f_tk),
        ),
    ]));
    lines.push(Line::from(vec![
        Span::styled(if f_sd { " ▸ Side   : " } else { "   Side   : " }, t.muted()),
        Span::styled(
            format!(" {} ", state.modal.side.as_str()),
            if f_sd {
                t.focus_field(true)
            } else if state.modal.side == Side::Buy {
                t.positive()
            } else {
                t.negative()
            },
        ),
        Span::styled("  ([s] toggle)", t.muted()),
    ]));
    lines.push(Line::from(vec![
        Span::styled(if f_lt { " ▸ Lots   : " } else { "   Lots   : " }, t.muted()),
        Span::styled(
            format!(" {}{} ", state.modal.lots_input, if f_lt { "█" } else { "" }),
            t.focus_field(f_lt),
        ),
        Span::styled("  (1 lot = 100 sh, +/-)", t.muted()),
    ]));
    lines.push(Line::from(vec![
        Span::styled(if f_px { " ▸ Price  : " } else { "   Price  : " }, t.muted()),
        Span::styled(
            format!(" Rp {}{} ", state.modal.price_input, if f_px { "█" } else { "" }),
            t.focus_field(f_px),
        ),
    ]));

    if let Some(ref prev) = state.modal.preview {
        lines.push(Line::from(Span::styled(
            format!(
                "   Verdict: {} ({} sh @ Rp {})",
                prev.verdict,
                fmt_idr_int(prev.quantity_shares as f64),
                fmt_idr_int(prev.execution_price_idr)
            ),
            if prev.verdict == "APPROVED" {
                t.positive()
            } else {
                t.negative()
            },
        )));
        lines.push(Line::from(Span::styled(
            format!(
                "   Fees   : Comm Rp {} | Tax Rp {} | Levy Rp {} | Slip Rp {}",
                fmt_idr_int(prev.commission_idr),
                fmt_idr_int(prev.tax_idr),
                fmt_idr_int(prev.levy_idr),
                fmt_idr_int(prev.slippage_audit_idr)
            ),
            t.label(),
        )));
        lines.push(Line::from(Span::styled(
            format!(
                "   Risk   : Pos {:.1}% | Sec {:.1}% | VaR95 {} | Cash {}",
                prev.post_trade_position_pct,
                prev.post_trade_sector_pct,
                prev.portfolio_var_95_pct
                    .map(|v| format!("{v:.2}%"))
                    .unwrap_or_else(|| "--".into()),
                fmt_idr_compact(prev.cash_impact_idr)
            ),
            t.label(),
        )));
    } else {
        lines.push(Line::from(""));
    }

    lines.push(Line::from(Span::styled(
        format!("   {}", state.modal.status_msg),
        if state.modal.status_msg.contains("APPROVED") {
            t.positive()
        } else if state.modal.status_msg.contains("REJECTED")
            || state.modal.status_msg.contains("BLOCKED")
            || state.modal.status_msg.contains("RESEARCH ONLY")
        {
            t.negative()
        } else {
            t.warning()
        },
    )));
    lines.push(Line::from(Span::styled(
        "   [Tab] Field  [s] Side  [p] Preview  [Enter] Submit  [Esc] Cancel",
        t.muted(),
    )));

    f.render_widget(
        Paragraph::new(lines)
            .block(t.panel_block_widget("FAIL-CLOSED IDX ORDER TICKET", true))
            .wrap(Wrap { trim: false }),
        rect,
    );
}

fn draw_help_modal(f: &mut Frame<'_>, root: Rect, state: &TuiState) {
    let t = &state.theme;
    let w = root.width.min(72);
    let h = root.height.min(20);
    let rect = Rect::new(
        root.x + (root.width.saturating_sub(w)) / 2,
        root.y + (root.height.saturating_sub(h)) / 2,
        w,
        h,
    );
    f.render_widget(Clear, rect);

    let lines = vec![
        Line::from(Span::styled("  GLOBAL KEYBINDINGS", t.header())),
        Line::from(Span::styled("  [1..6] Switch Workspace (CMD/SCAN/INSPECT/PORT/BT/SYS)", t.label())),
        Line::from(Span::styled("  [/]    Jump to Ticker       [T] Toggle Ticker Tape", t.label())),
        Line::from(Span::styled("  [o]    Open Order Ticket    [K] Toggle Kill-Switch", t.label())),
        Line::from(Span::styled("  [?]    Toggle Help Modal    [q] Quit / Ctrl+C", t.label())),
        Line::from(""),
        Line::from(Span::styled("  WORKSPACE ACTIONS", t.header())),
        Line::from(Span::styled("  [1] CMD       : [j/k] Watchlist  [s] Sort  [Enter] Inspect", t.label())),
        Line::from(Span::styled("  [2] SCAN      : [m] Mode  [s] Sort  [f] IDX500/All  [o] Order", t.label())),
        Line::from(Span::styled("  [3] INSPECT   : [←/→] OHLC Crosshair  [c] Clear  [r] Refresh", t.label())),
        Line::from(Span::styled("  [4] PORTFOLIO : [e] Export Ledger CSV", t.label())),
        Line::from(Span::styled("  [5] BACKTEST  : [j/k] Arena  [r] Run  [e] Export HTML Report", t.label())),
        Line::from(Span::styled("  [6] SYSTEM    : [j/k] Models  [p] Promote  [a] Archive  [K] Kill", t.label())),
        Line::from(""),
        Line::from(Span::styled("  ORDER MODAL", t.header())),
        Line::from(Span::styled("  [Tab] Field  [s] Side  [+/-] Lots  [p] Preview  [Enter] Execute", t.label())),
        Line::from(""),
        Line::from(Span::styled("  Press [Esc] or [?] to close", t.positive())),
    ];

    f.render_widget(
        Paragraph::new(lines)
            .block(t.panel_block_widget("FOLIUM TERMINAL: KEYBINDING CHEAT-SHEET", true))
            .wrap(Wrap { trim: false }),
        rect,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use folium_domain::{FoliumConfig, OhlcvBar};
    use tempfile::tempdir;

    fn make_test_app(dir: &std::path::Path) -> Arc<FoliumApp> {
        let cfg = FoliumConfig::load_from_home(dir);
        let app = Arc::new(FoliumApp::new(cfg).unwrap());
        app.market.migrate().unwrap();
        let bars: Vec<OhlcvBar> = (0..40)
            .map(|i| {
                let px = 9000.0 + (i as f64) * 20.0;
                OhlcvBar {
                    date: format!("2026-{:02}-{:02}", 1 + (i / 28), (i % 28) + 1),
                    ticker: "BBCA.JK".into(),
                    open: px,
                    high: px + 50.0,
                    low: px - 40.0,
                    close: px + 25.0,
                    volume: 1_500_000,
                    log_return: Some(0.002),
                }
            })
            .collect();
        app.market.save_prices("BBCA.JK", &bars).unwrap();
        app
    }

    #[test]
    fn snapshot_renders_spotify_views_cleanly() {
        let dir = tempdir().unwrap();
        let app = make_test_app(dir.path());
        for view in ["cmd", "scan", "inspect", "portfolio", "backtest", "system"] {
            let txt = render_snapshot(app.clone(), view, 120, 36).unwrap();
            assert!(txt.contains("FOLIUM"), "missing header on {view}");
            assert!(
                !txt.contains('—'),
                "em dash found in {view} snapshot output"
            );
        }
        // Verify compact and ultrawide viewports do not panic
        for (w, h) in [(40, 14), (80, 24), (160, 45)] {
            for view in ["cmd", "scan", "inspect", "portfolio", "backtest", "system"] {
                let txt = render_snapshot(app.clone(), view, w, h).unwrap();
                assert!(!txt.is_empty(), "empty render on {view} at {w}x{h}");
            }
        }
    }

    #[test]
    fn formatters_and_sort_cycling_work() {
        assert_eq!(fmt_idr_int(9850.0), "9,850");
        assert_eq!(fmt_idr_int(100_000_000.0), "100,000,000");
        assert_eq!(fmt_idr_int(-5200.0), "-5,200");
        assert_eq!(fmt_idr_compact(100_000_000.0), "Rp 100.00M");
        assert_eq!(fmt_idr_compact(1_420_000_000.0), "Rp 1.42B");
        assert_eq!(fmt_idr_compact(9850.0), "Rp 9,850");
        assert_eq!(fmt_adv_compact(Some(14_200_000_000.0)), "14.2B");
        assert_eq!(fmt_adv_compact(None), "--");
        assert_eq!(visible_window(0, 100, 20), (0, 20));
        assert_eq!(visible_window(99, 100, 20), (80, 100));

        let dir = tempdir().unwrap();
        let app = make_test_app(dir.path());
        let mut state = TuiState::new(app, TuiBackendMode::Local);
        assert_eq!(state.sort_key, SortKey::Rank);
        handle_key(&mut state, KeyCode::Char('s'), KeyModifiers::NONE);
        assert_eq!(state.sort_key, SortKey::AlphaZ);
        assert!(state.status_line.contains("AlphaZ"));

        state.screen = Screen::Scan;
        state.scan_mode = ScanMode::PitResearch;
        handle_key(&mut state, KeyCode::Char('s'), KeyModifiers::NONE);
        assert_eq!(state.sort_key, SortKey::Ksei3m);
        handle_key(&mut state, KeyCode::Char('s'), KeyModifiers::NONE);
        assert_eq!(state.sort_key, SortKey::Ret20d);
        handle_key(&mut state, KeyCode::Char('s'), KeyModifiers::NONE);
        assert_eq!(state.sort_key, SortKey::Rank);
    }

    #[test]
    fn help_modal_opens_and_closes() {
        let dir = tempdir().unwrap();
        let app = make_test_app(dir.path());
        let mut state = TuiState::new(app, TuiBackendMode::Local);
        assert!(!state.help_open);

        handle_key(&mut state, KeyCode::Char('?'), KeyModifiers::NONE);
        assert!(state.help_open);

        let backend = TestBackend::new(120, 36);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| draw_ui(f, &state)).unwrap();
        let buf = term.backend().buffer();
        let rendered: String = buf.content().iter().map(|c| c.symbol()).collect();
        assert!(rendered.contains("KEYBINDING CHEAT-SHEET"));

        handle_key(&mut state, KeyCode::Esc, KeyModifiers::NONE);
        assert!(!state.help_open);
    }

    #[test]
    fn order_modal_cycles_fields_toggles_side_and_accepts_typing() {
        let dir = tempdir().unwrap();
        let app = make_test_app(dir.path());
        let mut state = TuiState::new(app, TuiBackendMode::Local);

        handle_key(&mut state, KeyCode::Char('o'), KeyModifiers::NONE);
        assert!(state.modal.open);
        assert_eq!(state.modal.focused_field, OrderField::Lots);
        assert_eq!(state.modal.side, Side::Buy);

        // Toggle side via 's' when on Lots
        handle_key(&mut state, KeyCode::Char('s'), KeyModifiers::NONE);
        assert_eq!(state.modal.side, Side::Sell);

        // Type into Lots
        handle_key(&mut state, KeyCode::Char('5'), KeyModifiers::NONE);
        assert_eq!(state.modal.lots_input, "15");

        // Tab -> Price -> Ticker
        handle_key(&mut state, KeyCode::Tab, KeyModifiers::NONE);
        assert_eq!(state.modal.focused_field, OrderField::Price);
        handle_key(&mut state, KeyCode::Backspace, KeyModifiers::NONE);
        handle_key(&mut state, KeyCode::Char('5'), KeyModifiers::NONE);
        assert!(state.modal.price_input.ends_with('5'));

        handle_key(&mut state, KeyCode::Tab, KeyModifiers::NONE);
        assert_eq!(state.modal.focused_field, OrderField::Ticker);
        // Backspace & type 'S' should edit Ticker when Ticker is focused
        state.modal.ticker = "A".into();
        handle_key(&mut state, KeyCode::Char('s'), KeyModifiers::NONE);
        assert_eq!(state.modal.ticker, "AS");

        // Tab -> Side -> toggle via Space
        handle_key(&mut state, KeyCode::Tab, KeyModifiers::NONE);
        assert_eq!(state.modal.focused_field, OrderField::Side);
        handle_key(&mut state, KeyCode::Char(' '), KeyModifiers::NONE);
        assert_eq!(state.modal.side, Side::Buy);

        // Render modal on TestBackend
        let backend = TestBackend::new(120, 36);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| draw_ui(f, &state)).unwrap();

        handle_key(&mut state, KeyCode::Esc, KeyModifiers::NONE);
        assert!(!state.modal.open);
    }

    #[test]
    fn scan_pit_research_locks_order_modal() {
        let dir = tempdir().unwrap();
        let app = make_test_app(dir.path());
        let mut state = TuiState::new(app, TuiBackendMode::Local);
        state.screen = Screen::Scan;
        state.scan_mode = ScanMode::PitResearch;

        handle_key(&mut state, KeyCode::Char('o'), KeyModifiers::NONE);
        assert!(state.modal.open);
        assert!(state.modal.locked_research);
        handle_key(&mut state, KeyCode::Char('p'), KeyModifiers::NONE);
        assert!(state.modal.preview.is_none());
        assert!(state.modal.status_msg.contains("RESEARCH ONLY"));
    }

    #[test]
    fn kill_switch_and_research_promote_block_work() {
        let dir = tempdir().unwrap();
        let app = make_test_app(dir.path());
        app.state
            .insert_model_for_test(&ModelVersion {
                version_id: "res_lgbm_v1".into(),
                model_type: "lightgbm".into(),
                version_num: 1,
                track: ModelTrack::Research,
                stage: "staging".into(),
                runtime_format: "onnx".into(),
                opset_version: 17,
                bundle_dir: "models/res".into(),
                manifest_sha256: "abc".into(),
                artifact_sha256: "def".into(),
                feature_schema_hash: "ghi".into(),
                created_at: "2026-01-01T00:00:00Z".into(),
                promoted_at: None,
                oos_f1_macro: Some(0.55),
                oos_auc_ovr: Some(0.62),
                oos_log_loss: Some(0.95),
                description: "research model".into(),
            })
            .unwrap();

        let mut state = TuiState::new(app.clone(), TuiBackendMode::Local);
        state.screen = Screen::System;
        state.refresh_models();

        // Attempt promote research model -> explicit 403/ResearchTrackBlocked message
        handle_key(&mut state, KeyCode::Char('p'), KeyModifiers::NONE);
        assert!(state.status_line.contains("403") || state.status_line.contains("ResearchTrackBlocked"));

        // Toggle kill-switch via 'K'
        assert!(!app.is_kill_switch_active());
        handle_key(&mut state, KeyCode::Char('K'), KeyModifiers::NONE);
        assert!(app.is_kill_switch_active());
        assert!(!state.risk_status.recent_events.is_empty());
    }

    #[test]
    fn portfolio_csv_backtest_html_and_inspect_crosshair_work() {
        let dir = tempdir().unwrap();
        let app = make_test_app(dir.path());
        let mut state = TuiState::new(app.clone(), TuiBackendMode::Local);

        // Inspect crosshair navigation
        handle_key(&mut state, KeyCode::Char('3'), KeyModifiers::NONE);
        assert_eq!(state.screen, Screen::Inspect);
        handle_key(&mut state, KeyCode::Left, KeyModifiers::NONE);
        assert_eq!(state.crosshair_idx, Some(39));
        handle_key(&mut state, KeyCode::Left, KeyModifiers::NONE);
        assert_eq!(state.crosshair_idx, Some(38));
        handle_key(&mut state, KeyCode::Right, KeyModifiers::NONE);
        assert_eq!(state.crosshair_idx, Some(39));
        handle_key(&mut state, KeyCode::Char('c'), KeyModifiers::NONE);
        assert_eq!(state.crosshair_idx, None);

        // Portfolio CSV export
        handle_key(&mut state, KeyCode::Char('4'), KeyModifiers::NONE);
        assert_eq!(state.screen, Screen::Portfolio);
        handle_key(&mut state, KeyCode::Char('e'), KeyModifiers::NONE);
        assert!(state.status_line.contains("Exported ledger CSV"));
        assert!(dir.path().join("artifacts/exports/folium_ledger.csv").is_file());

        // Backtest Arena run + HTML export
        handle_key(&mut state, KeyCode::Char('5'), KeyModifiers::NONE);
        assert_eq!(state.screen, Screen::Backtest);
        assert!(!state.arena_entries.is_empty());
        handle_key(&mut state, KeyCode::Char('r'), KeyModifiers::NONE);
        assert!(state.backtest_report.is_some());
        handle_key(&mut state, KeyCode::Char('e'), KeyModifiers::NONE);
        assert!(state.status_line.contains("Exported HTML report"));
        assert!(dir
            .path()
            .join("artifacts/exports/folium_backtest_report.html")
            .is_file());
    }
}
