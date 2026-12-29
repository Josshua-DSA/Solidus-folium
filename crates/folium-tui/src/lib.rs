pub mod charts;
pub mod theme;

use std::collections::BTreeMap;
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
    AppError, BacktestRequest, FoliumApp, OrderPreviewRequest, OrderPreviewResponse,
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
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Cell, Clear, Paragraph, Row, Table, Wrap};
use ratatui::{Frame, Terminal};
use theme::SpotifyTheme;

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
    close_idr: f64,
    ret_20d: Option<f64>,
    factor_rank_pct: Option<f64>,
    smart_vs_retail_d3m: Option<f64>,
}

pub struct TuiState {
    pub screen: Screen,
    pub mode: TuiBackendMode,
    pub active_ticker: String,
    pub cmd_selected_idx: usize,
    pub scan_mode: ScanMode,
    pub selected_idx: usize,
    pub show_tape: bool,
    pub status_line: String,
    pub app: Arc<FoliumApp>,
    pub theme: SpotifyTheme,
    pub snapshot_meta: SnapshotMeta,
    pub screener_rows: Vec<ScreenerPitRow>,
    pub screener_in_idx500: bool,
    pub live_signals: Vec<ScannerSignal>,
    pub macro_rows: Vec<MacroRegimeRow>,
    pub ksei_rows: Vec<KseiFlowDelta>,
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
        let snapshot_meta = app.snapshot_meta().unwrap_or(SnapshotMeta {
            available: false,
            data_as_of: None,
            built_at_utc: None,
            idx_survivorship_note: None,
            active_research_model_id: None,
        });
        let screener_rows = app.snapshot_screener(true, 0.0, 50).unwrap_or_default();
        let macro_rows = app.snapshot_macro(5).unwrap_or_default();
        let market_tickers = app.market.get_available_tickers().unwrap_or_default();
        let active_ticker = screener_rows
            .iter()
            .find(|r| market_tickers.contains(&r.symbol))
            .map(|r| r.symbol.clone())
            .or_else(|| market_tickers.first().cloned())
            .or_else(|| screener_rows.first().map(|r| r.symbol.clone()))
            .unwrap_or_else(|| "BBCA.JK".to_string());
        let ksei_rows = app.snapshot_ksei(&active_ticker, 12).unwrap_or_default();
        let inspect_data = app.inspect_ticker(&active_ticker, 120).ok();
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
            cmd_selected_idx: 0,
            scan_mode: ScanMode::PitResearch,
            selected_idx: 0,
            show_tape: true,
            status_line: "Ready. [1-6] view | [/] ticker | [o] order | [?] help | [q] quit".into(),
            app,
            theme,
            snapshot_meta,
            screener_rows,
            screener_in_idx500: true,
            live_signals: Vec::new(),
            macro_rows,
            ksei_rows,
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

    pub fn refresh_screener(&mut self) {
        self.screener_rows = self
            .app
            .snapshot_screener(self.screener_in_idx500, 0.0, 50)
            .unwrap_or_default();
        self.selected_idx = 0;
    }

    pub fn refresh_live_signals(&mut self) {
        self.live_signals = self.app.scan_signals(50).unwrap_or_default();
        self.selected_idx = 0;
    }

    pub fn refresh_portfolio(&mut self) {
        self.portfolio = self.app.portfolio_summary().ok();
        self.recent_fills = self.app.state.list_fills("paper_default", 20).unwrap_or_default();
        self.refresh_risk();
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
            }
        }
    }

    fn cmd_watchlist(&self) -> Vec<WatchlistEntry> {
        if !self.screener_rows.is_empty() {
            return self
                .screener_rows
                .iter()
                .take(20)
                .map(|r| WatchlistEntry {
                    symbol: r.symbol.clone(),
                    close_idr: r.close_idr,
                    ret_20d: r.ret_20d,
                    factor_rank_pct: r.factor_rank_pct,
                    smart_vs_retail_d3m: r.smart_vs_retail_d3m,
                })
                .collect();
        }
        let latest = self.app.market.get_latest_prices().unwrap_or_default();
        let mut tickers = self.app.market.get_available_tickers().unwrap_or_default();
        tickers.truncate(20);
        tickers
            .into_iter()
            .map(|sym| {
                let close_idr = latest.get(&sym).map(|b| b.close).unwrap_or(0.0);
                WatchlistEntry {
                    symbol: sym,
                    close_idr,
                    ret_20d: None,
                    factor_rank_pct: None,
                    smart_vs_retail_d3m: None,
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
            "RESEARCH ONLY: Snapshot/research signal — live execution blocked".to_string()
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

        // [1] CMD watchlist navigation
        KeyCode::Down | KeyCode::Char('j') if state.screen == Screen::Cmd => {
            let len = state.cmd_watchlist().len();
            if len > 0 {
                state.cmd_selected_idx = (state.cmd_selected_idx + 1).min(len - 1);
            }
        }
        KeyCode::Up | KeyCode::Char('k') if state.screen == Screen::Cmd => {
            state.cmd_selected_idx = state.cmd_selected_idx.saturating_sub(1);
        }
        KeyCode::Enter if state.screen == Screen::Cmd => {
            let wl = state.cmd_watchlist();
            if let Some(entry) = wl.get(state.cmd_selected_idx) {
                state.refresh_ticker(entry.symbol.clone());
                state.screen = Screen::Inspect;
            }
        }

        // [2] SCAN dual-mode, filter, navigation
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
            state.status_line = match state.scan_mode {
                ScanMode::PitResearch => "SCAN mode: PIT + Research Screener (replay only)".into(),
                ScanMode::LiveOnnx => "SCAN mode: Live ONNX / Production Signals".into(),
            };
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
                state.selected_idx = (state.selected_idx + 1).min(len - 1);
            }
        }
        KeyCode::Up | KeyCode::Char('k') if state.screen == Screen::Scan => {
            state.selected_idx = state.selected_idx.saturating_sub(1);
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
                "CRITICAL: KILL-SWITCH ENGAGED — all new order execution locked".into()
            } else {
                "Kill-Switch cleared — pre-trade risk gateway restored".into()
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
                        "APPROVED — press Enter to submit".into()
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
        TuiBackendMode::Daemon => "● DAEMON",
        TuiBackendMode::Local => "● LOCAL",
    };

    let mut spans = vec![
        Span::styled(
            " FOLIUM ",
            Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" {mode_lbl} "),
            if jats_open { t.positive() } else { t.label() },
        ),
        Span::styled("│ ", t.muted()),
    ];

    let tabs = [
        (Screen::Cmd, "1:CMD"),
        (Screen::Scan, "2:SCAN"),
        (Screen::Inspect, "3:INSPECT"),
        (Screen::Portfolio, "4:PORTFOLIO"),
        (Screen::Backtest, "5:BACKTEST"),
        (Screen::System, "6:SYSTEM"),
    ];
    for (scr, lbl) in tabs {
        if state.screen == scr {
            spans.push(Span::styled(format!(" {lbl} "), t.tab_active()));
        } else {
            spans.push(Span::styled(format!(" {lbl} "), t.tab_inactive()));
        }
        spans.push(Span::raw(" "));
    }

    if state.app.is_kill_switch_active() {
        spans.push(Span::styled(" KILL-SWITCH ", t.badge_negative()));
        spans.push(Span::raw(" "));
    }
    spans.push(Span::styled(
        format!("│ {jats_label} ● {clock} │ [?] Help"),
        t.muted(),
    ));
    f.render_widget(
        Paragraph::new(Line::from(spans)).style(Style::default().bg(t.panel)),
        area,
    );
}

fn draw_tape(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let mut spans = vec![Span::styled(" TAPE ", t.muted())];
    if let Some(m) = state.macro_rows.last() {
        if let Some(fx) = m.usdidr_mid {
            let ret = m.usdidr_ret_20d.unwrap_or(0.0) * 100.0;
            let st = if ret > 0.0 { t.negative() } else { t.positive() };
            let arrow = if ret > 0.0 { "▲" } else { "▼" };
            spans.push(Span::styled(format!("USD/IDR {fx:.0} "), t.label()));
            spans.push(Span::styled(format!("{arrow} {ret:+.2}%   "), st));
        }
        if let Some(tag) = &m.regime_tag {
            spans.push(Span::styled(format!("REGIME: {tag}   "), t.warning()));
        }
    }
    for row in state.screener_rows.iter().take(4) {
        let r20 = row.ret_20d.unwrap_or(0.0) * 100.0;
        let st = if r20 >= 0.0 { t.positive() } else { t.negative() };
        let arrow = if r20 >= 0.0 { "▲" } else { "▼" };
        spans.push(Span::styled(
            format!("{} {:.0} ", row.symbol, row.close_idr),
            t.header(),
        ));
        spans.push(Span::styled(format!("{arrow}{r20:+.1}%   "), st));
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
        .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
        .split(area);

    // Left: Interactive Watchlist Table
    let watchlist = state.cmd_watchlist();
    let header = Row::new(["Ticker", "Close", "20D Ret", "Rank", "KSEI 3M"]).style(t.header());
    let rows: Vec<Row<'_>> = watchlist
        .iter()
        .enumerate()
        .map(|(idx, w)| {
            let prefix = if idx == state.cmd_selected_idx { "▎" } else { " " };
            let row_bg = if idx == state.cmd_selected_idx {
                t.raised
            } else if idx % 2 == 0 {
                t.panel
            } else {
                t.bg
            };
            let ret_cell = match w.ret_20d {
                Some(r) => {
                    let pct = r * 100.0;
                    let st = if pct >= 0.0 { t.positive() } else { t.negative() };
                    Cell::from(format!("{} {pct:+.1}%", if pct >= 0.0 { "▲" } else { "▼" })).style(st)
                }
                None => Cell::from("—").style(t.muted()),
            };
            let ksei_cell = match w.smart_vs_retail_d3m {
                Some(v) => {
                    let pct = v * 100.0;
                    let st = if pct >= 0.0 { t.positive() } else { t.negative() };
                    Cell::from(format!("{pct:+.2}%")).style(st)
                }
                None => Cell::from("—").style(t.muted()),
            };
            Row::new([
                Cell::from(format!("{prefix}{}", w.symbol)).style(t.header()),
                Cell::from(if w.close_idr > 0.0 {
                    format!("Rp {:>6.0}", w.close_idr)
                } else {
                    "—".into()
                })
                .style(t.label()),
                ret_cell,
                Cell::from(
                    w.factor_rank_pct
                        .map(|v| format!("{v:5.1}"))
                        .unwrap_or_else(|| "—".into()),
                )
                .style(t.positive()),
                ksei_cell,
            ])
            .style(Style::default().bg(row_bg))
        })
        .collect();

    let left_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(6), Constraint::Length(2)])
        .split(cols[0]);

    let wl_table = Table::new(
        rows,
        [
            Constraint::Length(12),
            Constraint::Length(11),
            Constraint::Length(10),
            Constraint::Length(7),
            Constraint::Min(9),
        ],
    )
    .header(header)
    .block(
        Block::default()
            .title(" [1] CMD · INTERACTIVE WATCHLIST ")
            .borders(Borders::ALL)
            .border_style(t.border_style(true))
            .style(t.panel_block()),
    );
    f.render_widget(wl_table, left_chunks[0]);

    let health = state.app.health();
    let node_line = Line::from(vec![
        Span::styled(" Node: ", t.muted()),
        Span::styled(
            format!("{} rows / {} tickers", health.price_rows, health.ticker_count),
            if health.db_ok { t.positive() } else { t.negative() },
        ),
        Span::styled(" │ [j/k] Move  [Enter] Inspect  [o] Order", t.muted()),
    ]);
    f.render_widget(
        Paragraph::new(node_line).style(t.panel_block()),
        left_chunks[1],
    );

    // Right: Portfolio & Risk Summary Bars + 6-Factor Macro Regime Card
    let right_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(cols[1]);

    let sum = state.portfolio.as_ref();
    let rs = &state.risk_status;
    let ks_active = rs.kill_switch_active;

    let mut risk_lines = vec![Line::from(vec![
        Span::styled(" Kill-Switch : ", t.label()),
        if ks_active {
            Span::styled(" ACTIVE / LOCKED ", t.badge_negative())
        } else {
            Span::styled(" ARMED / NORMAL ", t.badge_positive())
        },
        Span::styled("  ([K] toggle)", t.muted()),
    ])];

    if let Some(s) = sum {
        let pnl_style = if s.total_return_pct >= 0.0 {
            t.positive()
        } else {
            t.negative()
        };
        risk_lines.push(Line::from(vec![
            Span::styled(" Cash (RDN)  : ", t.label()),
            Span::styled(format!("Rp {:>12.0}   ", s.cash_idr), t.label()),
            Span::styled("Equity: ", t.label()),
            Span::styled(format!("Rp {:.0}", s.nav_idr), t.header()),
        ]));
        risk_lines.push(Line::from(vec![
            Span::styled(" Total Ret   : ", t.label()),
            Span::styled(format!("{:+.2}%   ", s.total_return_pct), pnl_style),
            Span::styled("Open Pos: ", t.label()),
            Span::styled(format!("{}", s.positions.len()), t.header()),
        ]));
    } else {
        risk_lines.push(Line::from(Span::styled(
            " Portfolio   : unavailable",
            t.muted(),
        )));
    }

    let dd_abs = rs.drawdown_pct.abs();
    let dd_lim = rs.max_drawdown_stop.abs().max(0.01);
    let dd_util = (dd_abs / dd_lim) * 100.0;
    let dd_style = if dd_util >= 80.0 {
        t.negative()
    } else if dd_util >= 50.0 {
        t.warning()
    } else {
        t.positive()
    };
    risk_lines.push(Line::from(vec![
        Span::styled(" Drawdown    : ", t.label()),
        Span::styled(
            format!(
                "{:+.2}% / -{:.1}% [{}]",
                rs.drawdown_pct,
                dd_lim,
                charts::gauge_bar_string(dd_util, 12)
            ),
            dd_style,
        ),
    ]));

    let dl_abs = rs.daily_pnl_pct.min(0.0).abs();
    let dl_lim = rs.daily_loss_limit.abs().max(0.01);
    let dl_util = (dl_abs / dl_lim) * 100.0;
    let dl_style = if dl_util >= 80.0 {
        t.negative()
    } else if dl_util >= 50.0 {
        t.warning()
    } else {
        t.positive()
    };
    risk_lines.push(Line::from(vec![
        Span::styled(" Daily PnL   : ", t.label()),
        Span::styled(
            format!(
                "{:+.2}% / -{:.1}% [{}]",
                rs.daily_pnl_pct,
                dl_lim,
                charts::gauge_bar_string(dl_util, 12)
            ),
            dl_style,
        ),
    ]));
    risk_lines.push(Line::from(vec![
        Span::styled(" Prod Model  : ", t.label()),
        Span::styled(
            health
                .prod_model
                .unwrap_or_else(|| "NONE (momentum fallback)".into()),
            t.label(),
        ),
    ]));

    f.render_widget(
        Paragraph::new(risk_lines)
            .block(
                Block::default()
                    .title(" PORTFOLIO & RISK GUARDRAILS ")
                    .borders(Borders::ALL)
                    .border_style(t.border_style(false))
                    .style(t.panel_block()),
            )
            .wrap(Wrap { trim: false }),
        right_chunks[0],
    );

    // Right Bottom: 6-Factor Macro Regime Card
    let mut macro_lines = Vec::new();
    if let Some(m) = state.macro_rows.last() {
        let tag = m.regime_tag.clone().unwrap_or_else(|| "NEUTRAL".into());
        macro_lines.push(Line::from(vec![
            Span::styled(format!(" As-of {}  │  Regime: ", m.date), t.muted()),
            Span::styled(format!(" {tag} "), t.provenance_research()),
        ]));
        let fmt_opt_pct = |v: Option<f64>| -> String {
            v.map(|x| format!("{:+.2}%", x * 100.0))
                .unwrap_or_else(|| "—".into())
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
            Span::styled(" 1. USD/IDR  : ", t.label()),
            Span::styled(
                m.usdidr_mid
                    .map(|v| format!("Rp {v:.0} "))
                    .unwrap_or_else(|| "— ".into()),
                t.header(),
            ),
            Span::styled(
                fmt_opt_pct(m.usdidr_ret_20d),
                style_pct(m.usdidr_ret_20d, true),
            ),
        ]));
        macro_lines.push(Line::from(vec![
            Span::styled(" 2. EIDO     : ", t.label()),
            Span::styled(
                format!("Ret {} ", fmt_opt_pct(m.eido_ret_20d)),
                style_pct(m.eido_ret_20d, false),
            ),
            Span::styled(
                format!("│ Flow {}", fmt_opt_pct(m.eido_flow_pct_20d)),
                style_pct(m.eido_flow_pct_20d, false),
            ),
        ]));
        macro_lines.push(Line::from(vec![
            Span::styled(" 3. IDX ETF  : ", t.label()),
            Span::styled(
                format!("Flow 20d {}", fmt_opt_pct(m.idx_etf_flow_pct_20d)),
                style_pct(m.idx_etf_flow_pct_20d, false),
            ),
        ]));
        macro_lines.push(Line::from(vec![
            Span::styled(" 4. Brent    : ", t.label()),
            Span::styled(
                format!("{:<10}", fmt_opt_pct(m.brent_ret_20d)),
                style_pct(m.brent_ret_20d, false),
            ),
            Span::styled("5. Gold: ", t.label()),
            Span::styled(
                fmt_opt_pct(m.gld_ret_20d),
                style_pct(m.gld_ret_20d, false),
            ),
        ]));
        macro_lines.push(Line::from(vec![
            Span::styled(" 6. PIHPS    : ", t.label()),
            Span::styled(
                format!("Food Mom {} ", fmt_opt_pct(m.pihps_trad_mom_21d)),
                t.warning(),
            ),
            Span::styled(
                format!(
                    "│ 10Y-2Y: {}",
                    m.us_10y_2y_spread
                        .map(|v| format!("{v:+.2}"))
                        .unwrap_or_else(|| "—".into())
                ),
                t.muted(),
            ),
        ]));
    } else {
        macro_lines.push(Line::from(Span::styled(
            " — No 6-factor macro snapshot loaded",
            t.muted(),
        )));
    }

    f.render_widget(
        Paragraph::new(macro_lines)
            .block(
                Block::default()
                    .title(" 6-FACTOR MACRO REGIME ")
                    .borders(Borders::ALL)
                    .border_style(t.border_style(false))
                    .style(t.panel_block()),
            )
            .wrap(Wrap { trim: false }),
        right_chunks[1],
    );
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

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(8), Constraint::Length(1)])
        .split(area);

    let body = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(62), Constraint::Percentage(38)])
        .split(chunks[0]);

    match state.scan_mode {
        ScanMode::PitResearch => {
            let title = format!(
                " [2] SCAN · PIT+RESEARCH ({})  ⚠ RESEARCH AS-OF {} ",
                if state.screener_in_idx500 {
                    "IDX500"
                } else {
                    "ALL IDX"
                },
                as_of
            );
            let header =
                Row::new(["Ticker", "Close", "Rank", "AlphaZ", "Conf", "KSEI 3M", "Flags"])
                    .style(t.header());

            let mut rows = Vec::new();
            for (idx, r) in state.screener_rows.iter().take(25).enumerate() {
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
                    "—".into()
                } else {
                    flags.join(" ")
                };
                let ksei = r.smart_vs_retail_d3m.unwrap_or(0.0) * 100.0;
                let ksei_style = if ksei > 0.0 {
                    t.positive()
                } else if ksei < 0.0 {
                    t.negative()
                } else {
                    t.muted()
                };
                let az = r
                    .alpha_z
                    .map(|v| format!("{v:+.2}"))
                    .unwrap_or_else(|| "—".into());
                let az_style = match r.alpha_z {
                    Some(v) if v > 0.0 => t.positive(),
                    Some(v) if v < 0.0 => t.negative(),
                    _ => t.muted(),
                };
                let conf = r
                    .confidence_1_5
                    .map(|c| format!("{c}/5"))
                    .unwrap_or_else(|| "—".into());
                let prefix = if idx == state.selected_idx { "▎" } else { " " };
                let row_bg = if idx == state.selected_idx {
                    t.raised
                } else if idx % 2 == 0 {
                    t.panel
                } else {
                    t.bg
                };

                rows.push(
                    Row::new([
                        Cell::from(format!("{prefix}{}", r.symbol)).style(t.header()),
                        Cell::from(format!("{:>7.0}", r.close_idr)).style(t.label()),
                        Cell::from(
                            r.factor_rank_pct
                                .map(|v| format!("{v:5.1}"))
                                .unwrap_or_else(|| "—".into()),
                        )
                        .style(t.positive()),
                        Cell::from(az).style(az_style),
                        Cell::from(conf).style(t.warning()),
                        Cell::from(
                            r.smart_vs_retail_d3m
                                .map(|_| {
                                    format!("{} {ksei:+.2}%", if ksei >= 0.0 { "▲" } else { "▼" })
                                })
                                .unwrap_or_else(|| "—".into()),
                        )
                        .style(ksei_style),
                        Cell::from(flag_str).style(
                            if r.revenue_quarantined || r.ey_quarantined {
                                t.negative()
                            } else if r.currency_switched {
                                t.warning()
                            } else {
                                t.muted()
                            },
                        ),
                    ])
                    .style(Style::default().bg(row_bg)),
                );
            }

            let table = Table::new(
                rows,
                [
                    Constraint::Length(12),
                    Constraint::Length(9),
                    Constraint::Length(7),
                    Constraint::Length(8),
                    Constraint::Length(6),
                    Constraint::Length(11),
                    Constraint::Min(8),
                ],
            )
            .header(header)
            .block(
                Block::default()
                    .title(title)
                    .borders(Borders::ALL)
                    .border_style(t.border_style(true))
                    .style(t.panel_block()),
            );
            f.render_widget(table, body[0]);

            // Right-side attribution pane
            let mut attr_lines = Vec::new();
            if let Some(sel) = state.screener_rows.get(state.selected_idx) {
                attr_lines.push(Line::from(vec![
                    Span::styled(format!(" {}  ", sel.symbol), t.header()),
                    Span::styled(" RESEARCH ONLY ", t.provenance_research()),
                ]));
                attr_lines.push(Line::from(vec![
                    Span::styled(" Sector    : ", t.label()),
                    Span::styled(
                        sel.sector.clone().unwrap_or_else(|| "Unclassified".into()),
                        t.label(),
                    ),
                ]));
                attr_lines.push(Line::from(vec![
                    Span::styled(" Alpha Z   : ", t.label()),
                    Span::styled(
                        sel.alpha_z
                            .map(|v| format!("{v:+.3}"))
                            .unwrap_or_else(|| "—".into()),
                        if sel.alpha_z.unwrap_or(0.0) >= 0.0 {
                            t.positive()
                        } else {
                            t.negative()
                        },
                    ),
                    Span::styled("   Conf: ", t.label()),
                    Span::styled(
                        sel.confidence_1_5
                            .map(|c| format!("{c}/5"))
                            .unwrap_or_else(|| "—".into()),
                        t.warning(),
                    ),
                ]));
                attr_lines.push(Line::from(vec![
                    Span::styled(" KSEI 3M   : ", t.label()),
                    Span::styled(
                        format!(
                            "Smart-Ret {} │ Foreign {}",
                            sel.smart_vs_retail_d3m
                                .map(|v| format!("{:+.2}%", v * 100.0))
                                .unwrap_or_else(|| "—".into()),
                            sel.foreign_d3m
                                .map(|v| format!("{:+.2}%", v * 100.0))
                                .unwrap_or_else(|| "—".into()),
                        ),
                        t.label(),
                    ),
                ]));
                attr_lines.push(Line::from(Span::styled(
                    format!(
                        " Fund PIT  : ROE {} │ Margin {} │ EY {}",
                        sel.roe_ann
                            .map(|v| format!("{:.1}%", v * 100.0))
                            .unwrap_or_else(|| "—".into()),
                        sel.net_margin
                            .map(|v| format!("{:.1}%", v * 100.0))
                            .unwrap_or_else(|| "—".into()),
                        sel.earnings_yield_pit
                            .map(|v| format!("{:.1}%", v * 100.0))
                            .unwrap_or_else(|| "—".into()),
                    ),
                    t.label(),
                )));
                attr_lines.push(Line::from(""));
                attr_lines.push(Line::from(Span::styled(" TOP DRIVERS", t.header())));
                let drivers = parse_top_drivers(sel.top_drivers.as_deref());
                if drivers.is_empty() {
                    attr_lines.push(Line::from(Span::styled(
                        "  — No driver attribution recorded",
                        t.muted(),
                    )));
                } else {
                    for d in drivers {
                        attr_lines.push(Line::from(Span::styled(format!("  • {d}"), t.label())));
                    }
                }
                attr_lines.push(Line::from(""));
                attr_lines.push(Line::from(Span::styled(
                    " [o] Order ticket locked (RESEARCH ONLY)",
                    t.warning(),
                )));
            } else {
                attr_lines.push(Line::from(Span::styled(
                    " — Select a screener row for attribution",
                    t.muted(),
                )));
            }

            f.render_widget(
                Paragraph::new(attr_lines)
                    .block(
                        Block::default()
                            .title(" ATTRIBUTION & DRIVERS ")
                            .borders(Borders::ALL)
                            .border_style(t.border_style(false))
                            .style(t.panel_block()),
                    )
                    .wrap(Wrap { trim: false }),
                body[1],
            );
        }
        ScanMode::LiveOnnx => {
            let header =
                Row::new(["Ticker", "Sig", "Price", "Score", "P(Win)", "SL", "TP", "Track"])
                    .style(t.header());
            let mut rows = Vec::new();
            for (idx, s) in state.live_signals.iter().take(25).enumerate() {
                let prefix = if idx == state.selected_idx { "▎" } else { " " };
                let row_bg = if idx == state.selected_idx {
                    t.raised
                } else if idx % 2 == 0 {
                    t.panel
                } else {
                    t.bg
                };
                let sig_style = match s.signal.as_str() {
                    "BUY" => t.positive(),
                    "SELL" => t.negative(),
                    _ => t.warning(),
                };
                rows.push(
                    Row::new([
                        Cell::from(format!("{prefix}{}", s.ticker)).style(t.header()),
                        Cell::from(s.signal.clone()).style(sig_style),
                        Cell::from(format!("{:>7.0}", s.price_idr)).style(t.label()),
                        Cell::from(format!("{:.1}%", s.score_pct)).style(t.positive()),
                        Cell::from(
                            s.p_profit
                                .map(|v| format!("{:.1}%", v * 100.0))
                                .unwrap_or_else(|| "—".into()),
                        )
                        .style(t.label()),
                        Cell::from(format!("{:.0}", s.stop_loss_idr)).style(t.negative()),
                        Cell::from(format!("{:.0}", s.take_profit_idr)).style(t.positive()),
                        Cell::from(s.track.clone()).style(t.muted()),
                    ])
                    .style(Style::default().bg(row_bg)),
                );
            }

            let table = Table::new(
                rows,
                [
                    Constraint::Length(12),
                    Constraint::Length(6),
                    Constraint::Length(9),
                    Constraint::Length(8),
                    Constraint::Length(8),
                    Constraint::Length(8),
                    Constraint::Length(8),
                    Constraint::Min(10),
                ],
            )
            .header(header)
            .block(
                Block::default()
                    .title(" [2] SCAN · LIVE ONNX / PRODUCTION SIGNALS ")
                    .borders(Borders::ALL)
                    .border_style(t.border_style(true))
                    .style(t.panel_block()),
            );
            f.render_widget(table, body[0]);

            let mut attr_lines = Vec::new();
            if let Some(sig) = state.live_signals.get(state.selected_idx) {
                attr_lines.push(Line::from(vec![
                    Span::styled(format!(" {}  ", sig.ticker), t.header()),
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
                attr_lines.push(Line::from(Span::styled(
                    format!(
                        " Model     : {}",
                        sig.model_id.as_deref().unwrap_or("momentum_fallback")
                    ),
                    t.label(),
                )));
                attr_lines.push(Line::from(Span::styled(
                    format!(" Track     : {}", sig.track),
                    t.label(),
                )));
                attr_lines.push(Line::from(Span::styled(
                    format!(
                        " Stop/TP   : Rp {:.0} / Rp {:.0} (R:R {:.2})",
                        sig.stop_loss_idr, sig.take_profit_idr, sig.rr_ratio
                    ),
                    t.label(),
                )));
                if let (Some(pl), Some(pn), Some(pp)) = (sig.p_loss, sig.p_neutral, sig.p_profit) {
                    attr_lines.push(Line::from(""));
                    attr_lines.push(Line::from(vec![
                        Span::styled(" LOSS    : ", t.negative()),
                        Span::styled(
                            format!("{:5.1}% {}", pl * 100.0, charts::gauge_bar_string(pl * 100.0, 12)),
                            t.negative(),
                        ),
                    ]));
                    attr_lines.push(Line::from(vec![
                        Span::styled(" NEUTRAL : ", t.label()),
                        Span::styled(
                            format!("{:5.1}% {}", pn * 100.0, charts::gauge_bar_string(pn * 100.0, 12)),
                            t.muted(),
                        ),
                    ]));
                    attr_lines.push(Line::from(vec![
                        Span::styled(" PROFIT  : ", t.positive()),
                        Span::styled(
                            format!("{:5.1}% {}", pp * 100.0, charts::gauge_bar_string(pp * 100.0, 12)),
                            t.positive(),
                        ),
                    ]));
                }
            } else {
                attr_lines.push(Line::from(Span::styled(
                    " — No live signals available (check ihsg_trading.db)",
                    t.muted(),
                )));
            }

            f.render_widget(
                Paragraph::new(attr_lines)
                    .block(
                        Block::default()
                            .title(" LIVE SIGNAL DETAILS ")
                            .borders(Borders::ALL)
                            .border_style(t.border_style(false))
                            .style(t.panel_block()),
                    )
                    .wrap(Wrap { trim: false }),
                body[1],
            );
        }
    }

    let note = Paragraph::new(
        "  [m] Mode (PIT+Research / Live ONNX)  [j/k] Select  [Enter] Inspect  [f] IDX500/All  [o] Order  │  Simulasi sudut pandang.",
    )
    .style(t.muted());
    f.render_widget(note, chunks[1]);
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
        " [3] INSPECT · {} (OHLC + VOL + SMA20)  [←/→] Crosshair  [c] Clear ",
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
        " KSEI 12M FLOW DELTA (SMART-RETAIL / FOREIGN) ",
        &state.ksei_rows,
        t,
        false,
    );

    // Right side: Technicals + ONNX probs + Research top_drivers / Fundamentals
    let right_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(8),
            Constraint::Length(6),
            Constraint::Min(6),
        ])
        .split(cols[1]);

    let fmt_opt = |v: Option<f64>, dec: usize| -> String {
        v.map(|x| format!("{x:.dec$}"))
            .unwrap_or_else(|| "—".into())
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
                Span::styled(" RSI(14) : ", t.muted()),
                Span::styled(format!("{:<8}", fmt_opt(tc.rsi_14, 1)), rsi_st),
                Span::styled("Vol20d: ", t.muted()),
                Span::styled(
                    tc.vol_20d_ann
                        .map(|v| format!("{v:.1}%"))
                        .unwrap_or_else(|| "—".into()),
                    t.label(),
                ),
            ]),
            Line::from(vec![
                Span::styled(" MACD    : ", t.muted()),
                Span::styled(fmt_opt(tc.macd, 2), t.label()),
                Span::styled(" / Sig ", t.muted()),
                Span::styled(fmt_opt(tc.macd_signal, 2), t.label()),
                Span::styled(" / H ", t.muted()),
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
                Span::styled(" SMA 5/20: ", t.muted()),
                Span::styled(
                    format!("{} / {}", fmt_opt(tc.sma_5, 0), fmt_opt(tc.sma_20, 0)),
                    t.warning(),
                ),
            ]),
            Line::from(vec![
                Span::styled(" ATR(14) : ", t.muted()),
                Span::styled(fmt_opt(tc.atr_14, 1), t.label()),
            ]),
            Line::from(vec![
                Span::styled(" BB Band : ", t.muted()),
                Span::styled(
                    format!("{} .. {}", fmt_opt(tc.bb_lower, 0), fmt_opt(tc.bb_upper, 0)),
                    t.label(),
                ),
            ]),
        ]
    } else {
        vec![Line::from(Span::styled("  — No technicals available", t.muted()))]
    };

    f.render_widget(
        Paragraph::new(tech_lines)
            .block(
                Block::default()
                    .title(" TECHNICALS ")
                    .borders(Borders::ALL)
                    .border_style(t.border_style(false))
                    .style(t.panel_block()),
            )
            .wrap(Wrap { trim: false }),
        right_chunks[0],
    );

    // ONNX Probability Bars
    let onnx_lines = if let Some(ref d) = state.inspect_data {
        if let Some(p) = d.ml_probs {
            let pl = (p[0] as f64) * 100.0;
            let pn = (p[1] as f64) * 100.0;
            let pp = (p[2] as f64) * 100.0;
            vec![
                Line::from(Span::styled(
                    format!(
                        " Model: {}",
                        d.ml_model_id.as_deref().unwrap_or("production")
                    ),
                    t.muted(),
                )),
                Line::from(vec![
                    Span::styled(" LOSS    ", t.negative()),
                    Span::styled(
                        format!("{:5.1}% {}", pl, charts::gauge_bar_string(pl, 14)),
                        t.negative(),
                    ),
                ]),
                Line::from(vec![
                    Span::styled(" NEUTRAL ", t.label()),
                    Span::styled(
                        format!("{:5.1}% {}", pn, charts::gauge_bar_string(pn, 14)),
                        t.muted(),
                    ),
                ]),
                Line::from(vec![
                    Span::styled(" PROFIT  ", t.positive()),
                    Span::styled(
                        format!("{:5.1}% {}", pp, charts::gauge_bar_string(pp, 14)),
                        t.positive(),
                    ),
                ]),
            ]
        } else {
            vec![Line::from(Span::styled(
                "  — No verified ONNX production model loaded",
                t.muted(),
            ))]
        }
    } else {
        vec![Line::from(Span::styled("  — No ONNX data", t.muted()))]
    };

    f.render_widget(
        Paragraph::new(onnx_lines).block(
            Block::default()
                .title(" ONNX PROBABILITIES ")
                .borders(Borders::ALL)
                .border_style(t.border_style(false))
                .style(t.panel_block()),
        ),
        right_chunks[1],
    );

    // Research top_drivers + Fundamentals
    let mut ev_lines = Vec::new();
    if let Some(ref d) = state.inspect_data {
        if let Some(ref rs) = d.research_signal {
            ev_lines.push(Line::from(vec![
                Span::styled(" Research: ", t.label()),
                Span::styled(format!("{} ", rs.model_id), t.provenance_research()),
                Span::styled(
                    format!(
                        " αZ={} C={}/5",
                        rs.alpha_z
                            .map(|v| format!("{v:+.2}"))
                            .unwrap_or_else(|| "—".into()),
                        rs.confidence_1_5.unwrap_or(0)
                    ),
                    t.warning(),
                ),
            ]));
            for drv in parse_top_drivers(rs.top_drivers.as_deref()).into_iter().take(4) {
                ev_lines.push(Line::from(Span::styled(format!("  • {drv}"), t.label())));
            }
        } else {
            ev_lines.push(Line::from(Span::styled(
                " Research: — No snapshot signal",
                t.muted(),
            )));
        }
        ev_lines.push(Line::from(""));
        if let Some(ref fd) = d.fundamentals {
            ev_lines.push(Line::from(Span::styled(
                format!(
                    " Sector: {} │ P/E: {} │ P/B: {}",
                    fd.sector.as_deref().unwrap_or("Unclassified"),
                    fd.pe.map(|v| format!("{v:.1}x")).unwrap_or_else(|| "—".into()),
                    fd.pb.map(|v| format!("{v:.1}x")).unwrap_or_else(|| "—".into()),
                ),
                t.label(),
            )));
            ev_lines.push(Line::from(Span::styled(
                format!(
                    " ROE: {} │ DER: {}",
                    fd.roe
                        .map(|v| format!("{:.1}%", v * 100.0))
                        .unwrap_or_else(|| "—".into()),
                    fd.der.map(|v| format!("{v:.2}")).unwrap_or_else(|| "—".into()),
                ),
                t.label(),
            )));
        } else {
            ev_lines.push(Line::from(Span::styled(
                " Fundamentals: — None stored locally",
                t.muted(),
            )));
        }
    }

    f.render_widget(
        Paragraph::new(ev_lines)
            .block(
                Block::default()
                    .title(" RESEARCH DRIVERS & FUNDAMENTALS ")
                    .borders(Borders::ALL)
                    .border_style(t.border_style(false))
                    .style(t.panel_block()),
            )
            .wrap(Wrap { trim: false }),
        right_chunks[2],
    );
}

fn draw_portfolio(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let Some(ref sum) = state.portfolio else {
        f.render_widget(
            Paragraph::new("  Portfolio summary unavailable.").style(t.negative()),
            area,
        );
        return;
    };

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(4),
            Constraint::Min(7),
            Constraint::Length(8),
        ])
        .split(area);

    let kpi = Paragraph::new(vec![
        Line::from(vec![
            Span::styled(format!("  NAV: Rp {:.0}   ", sum.nav_idr), t.header()),
            Span::styled(format!("CASH: Rp {:.0}   ", sum.cash_idr), t.label()),
            Span::styled(
                format!("RET: {:+.2}%   ", sum.total_return_pct),
                if sum.total_return_pct >= 0.0 {
                    t.positive()
                } else {
                    t.negative()
                },
            ),
            Span::styled(format!("DD: {:.2}%", sum.drawdown_pct), t.negative()),
        ]),
        Line::from(vec![
            Span::styled(
                format!(
                    "  Realized: Rp {:.0}   Unrealized: Rp {:.0}   ",
                    sum.realized_pnl_idr, sum.unrealized_pnl_idr
                ),
                t.label(),
            ),
            Span::styled("[e] Export Ledger CSV", t.positive()),
        ]),
    ])
    .block(
        Block::default()
            .title(" [4] PORTFOLIO (APPEND-ONLY LEDGER) ")
            .borders(Borders::ALL)
            .border_style(t.border_style(true))
            .style(t.panel_block()),
    );
    f.render_widget(kpi, chunks[0]);

    let mid = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(64), Constraint::Percentage(36)])
        .split(chunks[1]);

    let header = Row::new([
        "Ticker",
        "Lots",
        "Avg Cost",
        "Last",
        "Mkt Val",
        "Unreal P&L",
        "Wt%",
        "Sector",
    ])
    .style(t.header());
    let rows: Vec<Row<'_>> = sum
        .positions
        .iter()
        .map(|p| {
            let st = if p.unrealized_pnl_idr >= 0.0 {
                t.positive()
            } else {
                t.negative()
            };
            Row::new([
                Cell::from(p.ticker.clone()).style(t.header()),
                Cell::from(format!("{}", p.lots)).style(t.label()),
                Cell::from(format!("{:.0}", p.avg_price_idr)).style(t.label()),
                Cell::from(format!("{:.0}", p.last_price_idr)).style(t.label()),
                Cell::from(format!("{:.0}", p.market_value_idr)).style(t.label()),
                Cell::from(format!("{:+.1}%", p.unrealized_pnl_pct)).style(st),
                Cell::from(format!("{:.1}%", p.weight_pct)).style(t.label()),
                Cell::from(p.sector.clone()).style(t.muted()),
            ])
        })
        .collect();
    let tbl = Table::new(
        rows,
        [
            Constraint::Length(10),
            Constraint::Length(6),
            Constraint::Length(10),
            Constraint::Length(10),
            Constraint::Length(13),
            Constraint::Length(10),
            Constraint::Length(7),
            Constraint::Min(10),
        ],
    )
    .header(header)
    .block(
        Block::default()
            .title(" HOLDINGS ")
            .borders(Borders::ALL)
            .border_style(t.border_style(false))
            .style(t.panel_block()),
    );
    f.render_widget(tbl, mid[0]);

    // Sector Concentration horizontal bars vs max_sector_pct
    let max_sec_pct = (state.app.config.risk.max_sector_pct * 100.0).max(1.0);
    let mut by_sector: BTreeMap<String, f64> = BTreeMap::new();
    for p in &sum.positions {
        *by_sector.entry(p.sector.clone()).or_insert(0.0) += p.weight_pct;
    }
    let mut sec_lines = Vec::new();
    if by_sector.is_empty() {
        sec_lines.push(Line::from(Span::styled(
            "  — No open positions (100% RDN Cash)",
            t.muted(),
        )));
    } else {
        for (sec, wt) in by_sector {
            let util = (wt / max_sec_pct) * 100.0;
            let bar_st = if util >= 100.0 {
                t.negative()
            } else if util >= 80.0 {
                t.warning()
            } else {
                t.positive()
            };
            sec_lines.push(Line::from(vec![
                Span::styled(format!(" {:<13}", sec.chars().take(13).collect::<String>()), t.label()),
                Span::styled(
                    format!("{:>4.1}%/{:.0}% ", wt, max_sec_pct),
                    bar_st,
                ),
                Span::styled(charts::gauge_bar_string(util, 10), bar_st),
            ]));
        }
    }
    f.render_widget(
        Paragraph::new(sec_lines).block(
            Block::default()
                .title(format!(" SECTOR CONCENTRATION (MAX {:.0}%) ", max_sec_pct))
                .borders(Borders::ALL)
                .border_style(t.border_style(false))
                .style(t.panel_block()),
        ),
        mid[1],
    );

    // Recent fills
    let fill_header =
        Row::new(["Time", "Ticker", "Side", "Shares", "Exec Price", "Comm+Tax+Levy"])
            .style(t.header());
    let fill_rows: Vec<Row<'_>> = state
        .recent_fills
        .iter()
        .take(10)
        .map(|fl| {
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
                Cell::from(format!("{}", fl.quantity_shares)).style(t.label()),
                Cell::from(format!("Rp {:.0}", sen_to_idr(fl.execution_price_sen)))
                    .style(t.label()),
                Cell::from(format!("Rp {:.0}", fees)).style(t.muted()),
            ])
        })
        .collect();
    let fill_tbl = Table::new(
        fill_rows,
        [
            Constraint::Length(20),
            Constraint::Length(10),
            Constraint::Length(6),
            Constraint::Length(8),
            Constraint::Length(12),
            Constraint::Min(12),
        ],
    )
    .header(fill_header)
    .block(
        Block::default()
            .title(" RECENT FILLS ")
            .borders(Borders::ALL)
            .border_style(t.border_style(false))
            .style(t.panel_block()),
    );
    f.render_widget(fill_tbl, chunks[2]);
}

fn draw_backtest(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(8),
            Constraint::Min(9),
            Constraint::Length(8),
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
    .style(t.header());

    let arena_rows: Vec<Row<'_>> = state
        .arena_entries
        .iter()
        .enumerate()
        .map(|(idx, a)| {
            let prefix = if idx == state.arena_selected_idx {
                "▎"
            } else {
                " "
            };
            let row_bg = if idx == state.arena_selected_idx {
                t.raised
            } else if idx % 2 == 0 {
                t.panel
            } else {
                t.bg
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
                Cell::from(format!("{prefix}{}", a.label)).style(t.header()),
                Cell::from(a.track.to_uppercase()).style(track_st),
                Cell::from(if a.available { "READY" } else { "N/A" })
                    .style(if a.available { t.positive() } else { t.muted() }),
                Cell::from(format!("{:+.2}%", a.total_return_pct)).style(ret_st),
                Cell::from(format!("{:+.2}%", a.cagr_pct)).style(t.label()),
                Cell::from(format!("{:.2}", a.sharpe)).style(t.label()),
                Cell::from(format!("{:.2}%", a.max_drawdown_pct)).style(t.negative()),
                Cell::from(format!("{:.1}%", a.win_rate)).style(t.label()),
                Cell::from(format!("{}", a.n_trades)).style(t.muted()),
            ])
            .style(Style::default().bg(row_bg))
        })
        .collect();

    let arena_tbl = Table::new(
        arena_rows,
        [
            Constraint::Length(30),
            Constraint::Length(11),
            Constraint::Length(7),
            Constraint::Length(9),
            Constraint::Length(9),
            Constraint::Length(7),
            Constraint::Length(8),
            Constraint::Length(7),
            Constraint::Min(7),
        ],
    )
    .header(arena_hdr)
    .block(
        Block::default()
            .title(" [5] BACKTEST · WALK-FORWARD ARENA  [j/k] Select  [r] Run  [e] Export HTML ")
            .borders(Borders::ALL)
            .border_style(t.border_style(true))
            .style(t.panel_block()),
    );
    f.render_widget(arena_tbl, chunks[0]);

    // 2. Equity vs Benchmark & Drawdown Chart
    if let Some(ref rep) = state.backtest_report {
        let m = &rep.metrics;
        let chart_title = format!(
            " EQUITY vs BENCHMARK ({}) │ Ret {:+.2}% │ Sharpe {:.2} │ MaxDD {:.2}% │ Trades {} ",
            rep.strategy.to_uppercase(),
            m.total_return_pct,
            m.sharpe_ratio,
            m.max_drawdown_pct,
            m.n_trades
        );
        charts::render_equity_drawdown_chart(
            f,
            chunks[1],
            &chart_title,
            &rep.equity_curve,
            &rep.benchmark_curve,
            t,
            false,
        );

        // 3. Per-fold metrics table
        let fold_hdr =
            Row::new(["Fold", "Start", "End", "Bars", "Return", "MaxDD", "Sharpe", "Trades", "Win%"])
                .style(t.header());
        let fold_rows: Vec<Row<'_>> = rep
            .folds
            .iter()
            .map(|fl| {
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
        .header(fold_hdr)
        .block(
            Block::default()
                .title(" WALK-FORWARD FOLDS ")
                .borders(Borders::ALL)
                .border_style(t.border_style(false))
                .style(t.panel_block()),
        );
        f.render_widget(fold_tbl, chunks[2]);
    } else {
        f.render_widget(
            Paragraph::new("  Press [r] to run backtest on selected strategy.").block(
                Block::default()
                    .title(" EQUITY & FOLDS ")
                    .borders(Borders::ALL)
                    .border_style(t.border_style(false))
                    .style(t.panel_block()),
            ),
            chunks[1],
        );
        f.render_widget(Block::default().style(t.panel_block()), chunks[2]);
    }
}

fn draw_system(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(6),
            Constraint::Length(8),
        ])
        .split(area);

    let rs = &state.risk_status;
    let ks_banner = Paragraph::new(Line::from(vec![
        Span::styled("  Kill-Switch: ", t.label()),
        if rs.kill_switch_active {
            Span::styled(" ACTIVE / LOCKED ", t.badge_negative())
        } else {
            Span::styled(" ARMED / NORMAL ", t.badge_positive())
        },
        Span::styled(
            format!(
                "   │   Drawdown: {:+.2}% (Stop -{:.1}%)   │   [K] Toggle Kill-Switch   [p] Promote   [a] Archive",
                rs.drawdown_pct,
                rs.max_drawdown_stop.abs()
            ),
            t.label(),
        ),
    ]))
    .block(
        Block::default()
            .title(" [6] SYSTEM & GOVERNANCE ")
            .borders(Borders::ALL)
            .border_style(t.border_style(false))
            .style(t.panel_block()),
    );
    f.render_widget(ks_banner, chunks[0]);

    let header =
        Row::new(["Version ID", "Type", "Track", "Stage", "Opset", "AUC", "F1"]).style(t.header());
    let rows: Vec<Row<'_>> = state
        .models
        .iter()
        .enumerate()
        .map(|(idx, m)| {
            let prefix = if idx == state.system_selected_idx {
                "▎"
            } else {
                " "
            };
            let row_bg = if idx == state.system_selected_idx {
                t.raised
            } else if idx % 2 == 0 {
                t.panel
            } else {
                t.bg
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
                Cell::from(format!("{prefix}{}", m.version_id)).style(t.header()),
                Cell::from(m.model_type.clone()).style(t.label()),
                Cell::from(m.track.as_str().to_uppercase()).style(track_st),
                Cell::from(m.stage.clone()).style(stage_st),
                Cell::from(format!("{}", m.opset_version)).style(t.muted()),
                Cell::from(
                    m.oos_auc_ovr
                        .map(|v| format!("{v:.3}"))
                        .unwrap_or_else(|| "—".into()),
                )
                .style(t.label()),
                Cell::from(
                    m.oos_f1_macro
                        .map(|v| format!("{v:.3}"))
                        .unwrap_or_else(|| "—".into()),
                )
                .style(t.label()),
            ])
            .style(Style::default().bg(row_bg))
        })
        .collect();
    let tbl = Table::new(
        rows,
        [
            Constraint::Length(24),
            Constraint::Length(11),
            Constraint::Length(12),
            Constraint::Length(12),
            Constraint::Length(6),
            Constraint::Length(8),
            Constraint::Min(8),
        ],
    )
    .header(header)
    .block(
        Block::default()
            .title(" MODEL REGISTRY (folium_state.db) ")
            .borders(Borders::ALL)
            .border_style(t.border_style(true))
            .style(t.panel_block()),
    );
    f.render_widget(tbl, chunks[1]);

    // Recent risk_audit_log events
    let ev_hdr = Row::new(["Time", "Severity", "Event Type", "Ticker", "Details"]).style(t.header());
    let ev_rows: Vec<Row<'_>> = rs
        .recent_events
        .iter()
        .take(10)
        .map(|ev| {
            let sev_st = match ev.severity.as_str() {
                "CRITICAL" => t.negative(),
                "WARNING" => t.warning(),
                _ => t.positive(),
            };
            Row::new([
                Cell::from(ev.created_at.chars().take(19).collect::<String>()).style(t.muted()),
                Cell::from(ev.severity.clone()).style(sev_st),
                Cell::from(ev.event_type.clone()).style(t.header()),
                Cell::from(ev.ticker.clone().unwrap_or_else(|| "—".into())).style(t.label()),
                Cell::from(ev.details_json.clone()).style(t.muted()),
            ])
        })
        .collect();
    let ev_tbl = Table::new(
        ev_rows,
        [
            Constraint::Length(20),
            Constraint::Length(10),
            Constraint::Length(22),
            Constraint::Length(10),
            Constraint::Min(15),
        ],
    )
    .header(ev_hdr)
    .block(
        Block::default()
            .title(" RECENT RISK AUDIT LOG ")
            .borders(Borders::ALL)
            .border_style(t.border_style(false))
            .style(t.panel_block()),
    );
    f.render_widget(ev_tbl, chunks[2]);
}

fn draw_footer(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let text = if state.prompt_mode {
        format!(" /{}█", state.prompt_input)
    } else {
        format!(" {} ", state.status_line)
    };
    let style = if state.status_line.contains("403")
        || state.status_line.contains("CRITICAL")
        || state.status_line.contains("failed")
        || state.status_line.contains("error")
    {
        Style::default().bg(t.panel).fg(t.negative)
    } else {
        Style::default().bg(t.panel).fg(t.text_secondary)
    };
    f.render_widget(Paragraph::new(text).style(style), area);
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
                " RESEARCH ONLY — REPLAY ONLY (EXECUTION LOCKED) ",
                t.provenance_research(),
            ),
        ]));
    } else if state.app.is_kill_switch_active() {
        lines.push(Line::from(vec![
            Span::styled(" ", t.label()),
            Span::styled(
                " KILL-SWITCH ACTIVE — ORDERS BLOCKED ",
                t.badge_negative(),
            ),
        ]));
    }

    lines.push(Line::from(vec![
        Span::styled("  Ticker : ", t.label()),
        Span::styled(
            format!(" {}{} ", state.modal.ticker, if f_tk { "█" } else { "" }),
            t.focus_field(f_tk),
        ),
    ]));
    lines.push(Line::from(vec![
        Span::styled("  Side   : ", t.label()),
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
        Span::styled("  Lots   : ", t.label()),
        Span::styled(
            format!(" {}{} ", state.modal.lots_input, if f_lt { "█" } else { "" }),
            t.focus_field(f_lt),
        ),
        Span::styled("  (1 lot = 100 sh, +/-)", t.muted()),
    ]));
    lines.push(Line::from(vec![
        Span::styled("  Price  : ", t.label()),
        Span::styled(
            format!(" Rp {}{} ", state.modal.price_input, if f_px { "█" } else { "" }),
            t.focus_field(f_px),
        ),
    ]));

    if let Some(ref prev) = state.modal.preview {
        lines.push(Line::from(Span::styled(
            format!(
                "  Verdict: {} ({} sh @ Rp {:.0})",
                prev.verdict, prev.quantity_shares, prev.execution_price_idr
            ),
            if prev.verdict == "APPROVED" {
                t.positive()
            } else {
                t.negative()
            },
        )));
        lines.push(Line::from(Span::styled(
            format!(
                "  Fees   : Comm Rp {:.0} │ Tax Rp {:.0} │ Levy Rp {:.0} │ Slip(audit) Rp {:.0}",
                prev.commission_idr, prev.tax_idr, prev.levy_idr, prev.slippage_audit_idr
            ),
            t.label(),
        )));
        lines.push(Line::from(Span::styled(
            format!(
                "  Risk   : Pos {:.1}% │ Sec {:.1}% │ VaR95 {} │ Cash Rp {:.0}",
                prev.post_trade_position_pct,
                prev.post_trade_sector_pct,
                prev.portfolio_var_95_pct
                    .map(|v| format!("{v:.2}%"))
                    .unwrap_or_else(|| "—".into()),
                prev.cash_impact_idr
            ),
            t.label(),
        )));
    } else {
        lines.push(Line::from(""));
    }

    lines.push(Line::from(Span::styled(
        format!("  {}", state.modal.status_msg),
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
        "  [Tab] Field  [s] Side  [p] Preview  [Enter] Submit  [Esc] Cancel",
        t.muted(),
    )));

    f.render_widget(
        Paragraph::new(lines)
            .block(
                Block::default()
                    .title(" FAIL-CLOSED IDX ORDER TICKET ")
                    .borders(Borders::ALL)
                    .border_style(t.border_style(true))
                    .style(t.panel_block()),
            )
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
        Line::from(Span::styled("  [1] CMD       : [j/k] Watchlist  [Enter] Inspect", t.label())),
        Line::from(Span::styled("  [2] SCAN      : [m] PIT+Research / Live ONNX  [f] IDX500", t.label())),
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
            .block(
                Block::default()
                    .title(" FOLIUM TERMINAL · KEYBINDING CHEAT-SHEET ")
                    .borders(Borders::ALL)
                    .border_style(t.border_style(true))
                    .style(t.panel_block()),
            )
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
        }
        // Also verify tiny viewport doesn't panic
        for view in ["cmd", "scan", "inspect", "portfolio", "backtest", "system"] {
            let txt = render_snapshot(app.clone(), view, 40, 14).unwrap();
            assert!(!txt.is_empty());
        }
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
