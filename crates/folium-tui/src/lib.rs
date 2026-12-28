pub mod theme;

use std::io::{self, IsTerminal};
use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use folium_app::{FoliumApp, OrderPreviewRequest, OrderPreviewResponse};
use folium_backtest::{BacktestConfig, BacktestReport};
use folium_domain::{
    KseiFlowDelta, MacroRegimeRow, ModelVersion, ScreenerPitRow, Side, SnapshotMeta,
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

#[derive(Debug, Clone)]
pub struct TuiLaunchOptions {
    pub daemon_only: bool,
    pub local_only: bool,
    pub daemon_url: String,
    pub snapshot: Option<String>,
}

pub struct OrderModal {
    open: bool,
    ticker: String,
    side: Side,
    lots_input: String,
    price_input: String,
    locked_research: bool,
    preview: Option<OrderPreviewResponse>,
    status_msg: String,
}

pub struct TuiState {
    pub screen: Screen,
    pub mode: TuiBackendMode,
    pub active_ticker: String,
    pub selected_idx: usize,
    pub show_tape: bool,
    pub status_line: String,
    pub app: Arc<FoliumApp>,
    pub theme: SpotifyTheme,
    pub snapshot_meta: SnapshotMeta,
    pub screener_rows: Vec<ScreenerPitRow>,
    pub screener_in_idx500: bool,
    pub macro_rows: Vec<MacroRegimeRow>,
    pub ksei_rows: Vec<KseiFlowDelta>,
    pub models: Vec<ModelVersion>,
    pub backtest_report: Option<BacktestReport>,
    pub modal: OrderModal,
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
        let models = app.list_models().unwrap_or_default();

        Self {
            screen: Screen::Cmd,
            mode,
            active_ticker: active_ticker.clone(),
            selected_idx: 0,
            show_tape: true,
            status_line: "Ready. [1-6] switch view | [/] jump ticker | [o] order | [q] quit".into(),
            app,
            theme,
            snapshot_meta,
            screener_rows,
            screener_in_idx500: true,
            macro_rows,
            ksei_rows,
            models,
            backtest_report: None,
            modal: OrderModal {
                open: false,
                ticker: active_ticker,
                side: Side::Buy,
                lots_input: "1".into(),
                price_input: "9000".into(),
                locked_research: false,
                preview: None,
                status_msg: String::new(),
            },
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
            if u.ends_with(".JK") || u.starts_with('^') { u } else { format!("{u}.JK") }
        };
        self.active_ticker = tk.clone();
        self.ksei_rows = self.app.snapshot_ksei(&tk, 12).unwrap_or_default();
        self.status_line = format!("Ticker -> {tk}");
    }

    pub fn refresh_screener(&mut self) {
        self.screener_rows = self
            .app
            .snapshot_screener(self.screener_in_idx500, 0.0, 50)
            .unwrap_or_default();
        self.selected_idx = 0;
    }

    pub fn ensure_backtest(&mut self) {
        if self.backtest_report.is_none() {
            if let Ok(rep) = self.app.run_backtest(&BacktestConfig::default()) {
                self.backtest_report = Some(rep);
            }
        }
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

pub fn render_snapshot(app: Arc<FoliumApp>, view: &str, width: u16, height: u16) -> anyhow::Result<String> {
    let mut state = TuiState::new(app, TuiBackendMode::Local);
    state.screen = Screen::from_name(view);
    if state.screen == Screen::Backtest {
        state.ensure_backtest();
    }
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
        eprintln!("folium tui requires an interactive TTY (use --snapshot <view> for headless capture)");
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

fn handle_key(state: &mut TuiState, code: KeyCode, mods: KeyModifiers) {
    if code == KeyCode::Char('c') && mods.contains(KeyModifiers::CONTROL) {
        state.should_quit = true;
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
        match code {
            KeyCode::Esc => state.modal.open = false,
            KeyCode::Tab => {
                state.modal.side = match state.modal.side {
                    Side::Buy => Side::Sell,
                    Side::Sell => Side::Buy,
                };
                state.modal.preview = None;
            }
            KeyCode::Char('+') | KeyCode::Up => {
                let n = state.modal.lots_input.parse::<i64>().unwrap_or(1) + 1;
                state.modal.lots_input = n.to_string();
                state.modal.preview = None;
            }
            KeyCode::Char('-') | KeyCode::Down => {
                let n = (state.modal.lots_input.parse::<i64>().unwrap_or(1) - 1).max(1);
                state.modal.lots_input = n.to_string();
                state.modal.preview = None;
            }
            KeyCode::Char('p') => {
                if state.modal.locked_research {
                    state.modal.status_msg = "Research track: replay only (blocked)".into();
                    return;
                }
                let lots = state.modal.lots_input.parse::<i64>().unwrap_or(1);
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
                    Err(e) => state.modal.status_msg = format!("Error: {e}"),
                }
            }
            KeyCode::Enter => {
                if state.modal.locked_research {
                    state.modal.status_msg = "Research track: replay only (blocked)".into();
                    return;
                }
                if let Some(prev) = state.modal.preview.clone() {
                    if prev.verdict == "APPROVED" {
                        if let Some(tok) = prev.preview_token {
                            let req = folium_app::ExecuteOrderRequest {
                                ticker: state.modal.ticker.clone(),
                                side: state.modal.side,
                                lots: state.modal.lots_input.parse::<i64>().unwrap_or(1),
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
                                        (fill.execution_price_sen as f64) / 100.0
                                    );
                                    state.modal.open = false;
                                }
                                Err(e) => state.modal.status_msg = format!("Exec rejected: {e}"),
                            }
                        }
                    }
                } else {
                    state.modal.status_msg = "Run [p] preview first (fail-closed)".into();
                }
            }
            _ => {}
        }
        return;
    }

    match code {
        KeyCode::Char('q') => state.should_quit = true,
        KeyCode::Char('1') => state.screen = Screen::Cmd,
        KeyCode::Char('2') => state.screen = Screen::Scan,
        KeyCode::Char('3') => state.screen = Screen::Inspect,
        KeyCode::Char('4') => state.screen = Screen::Portfolio,
        KeyCode::Char('5') => {
            state.screen = Screen::Backtest;
            state.ensure_backtest();
        }
        KeyCode::Char('6') => {
            state.screen = Screen::System;
            state.models = state.app.list_models().unwrap_or_default();
        }
        KeyCode::Char('T') => state.show_tape = !state.show_tape,
        KeyCode::Char('/') => {
            state.prompt_mode = true;
            state.prompt_input.clear();
        }
        KeyCode::Char('f') if state.screen == Screen::Scan => {
            state.screener_in_idx500 = !state.screener_in_idx500;
            state.refresh_screener();
            state.status_line = format!(
                "Screener filter: {}",
                if state.screener_in_idx500 { "IDX500 only" } else { "All IDX" }
            );
        }
        KeyCode::Down | KeyCode::Char('j') if state.screen == Screen::Scan => {
            if !state.screener_rows.is_empty() {
                state.selected_idx = (state.selected_idx + 1).min(state.screener_rows.len() - 1);
            }
        }
        KeyCode::Up | KeyCode::Char('k') if state.screen == Screen::Scan => {
            state.selected_idx = state.selected_idx.saturating_sub(1);
        }
        KeyCode::Enter if state.screen == Screen::Scan => {
            if let Some(row) = state.screener_rows.get(state.selected_idx).cloned() {
                state.refresh_ticker(row.symbol);
                state.screen = Screen::Inspect;
            }
        }
        KeyCode::Char('o') => {
            let px = state
                .app
                .market
                .get_latest_prices()
                .ok()
                .and_then(|m| m.get(&state.active_ticker).map(|b| b.close))
                .unwrap_or(9000.0);
            state.modal = OrderModal {
                open: true,
                ticker: state.active_ticker.clone(),
                side: Side::Buy,
                lots_input: "1".into(),
                price_input: format!("{:.0}", px),
                locked_research: false,
                preview: None,
                status_msg: "Press [p] to run fail-closed risk preview".into(),
            };
        }
        _ => {}
    }
}

pub fn draw_ui(f: &mut Frame<'_>, state: &TuiState) {
    let t = &state.theme;
    let root_area = f.area();
    f.render_widget(Block::default().style(t.base()), root_area);

    let constraints = if state.show_tape {
        vec![
            Constraint::Length(1), // Chrome line 1
            Constraint::Length(1), // Ticker tape
            Constraint::Min(10),   // Main workspace
            Constraint::Length(1), // Footer
        ]
    } else {
        vec![
            Constraint::Length(1),
            Constraint::Length(0),
            Constraint::Min(10),
            Constraint::Length(1),
        ]
    };
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints(constraints)
        .split(root_area);

    draw_topbar(f, chunks[0], state);
    if state.show_tape {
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
}

fn draw_topbar(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let (jats_label, jats_open, clock) = jats_session_status(Utc::now());
    let mode_lbl = match state.mode {
        TuiBackendMode::Daemon => "● DAEMON",
        TuiBackendMode::Local => "● LOCAL",
    };

    let mut spans = vec![
        Span::styled(" FOLIUM ", Style::default().fg(t.accent).add_modifier(Modifier::BOLD)),
        Span::styled(format!(" {mode_lbl} "), if jats_open { t.positive() } else { t.label() }),
        Span::styled(" │ ", t.muted()),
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
    spans.push(Span::styled(
        format!(" │ {jats_label} ●  {clock}"),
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
        spans.push(Span::styled(format!("{} {:.0} ", row.symbol, row.close_idr), t.header()));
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
        .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
        .split(area);

    let health = state.app.health();
    let sum = state.app.portfolio_summary().ok();

    let mut left_lines = vec![
        Line::from(Span::styled("SYSTEM & DATA NODE", t.header())),
        Line::from(vec![
            Span::styled("Market DB   : ", t.label()),
            Span::styled(
                format!("{} rows / {} tickers", health.price_rows, health.ticker_count),
                if health.db_ok { t.positive() } else { t.negative() },
            ),
        ]),
        Line::from(vec![
            Span::styled("Prod Model  : ", t.label()),
            Span::styled(
                health.prod_model.unwrap_or_else(|| "NONE (momentum fallback)".into()),
                t.label(),
            ),
        ]),
        Line::from(vec![
            Span::styled("Snapshot DB : ", t.label()),
            Span::styled(
                if state.snapshot_meta.available {
                    format!("● READY (as-of {})", state.snapshot_meta.data_as_of.as_deref().unwrap_or("—"))
                } else {
                    "● ABSENT".into()
                },
                if state.snapshot_meta.available { t.warning() } else { t.muted() },
            ),
        ]),
        Line::from(""),
        Line::from(Span::styled("TOP PIT FACTORS (IN IDX500)", t.header())),
    ];
    for r in state.screener_rows.iter().take(6) {
        let rk = r.factor_rank_pct.map(|v| format!("{v:5.1}")).unwrap_or_else(|| "  —  ".into());
        let sm = r.smart_vs_retail_d3m.map(|v| format!("{:+.2}%", v * 100.0)).unwrap_or_else(|| "—".into());
        left_lines.push(Line::from(vec![
            Span::styled(format!(" {:<9}", r.symbol), t.header()),
            Span::styled(format!("Rp {:>7.0}  ", r.close_idr), t.label()),
            Span::styled(format!("Rank {rk}  "), t.positive()),
            Span::styled(format!("KSEI {sm}"), t.label()),
        ]));
    }

    let left = Paragraph::new(left_lines)
        .block(
            Block::default()
                .title(" [1] COMMAND CENTER ")
                .borders(Borders::ALL)
                .border_style(t.border_style(true))
                .style(t.panel_block()),
        )
        .wrap(Wrap { trim: false });
    f.render_widget(left, cols[0]);

    let mut right_lines = vec![Line::from(Span::styled("PAPER LEDGER SNAPSHOT", t.header()))];
    if let Some(s) = sum {
        let pnl_style = if s.total_return_pct >= 0.0 { t.positive() } else { t.negative() };
        right_lines.push(Line::from(vec![
            Span::styled("NAV Equity  : ", t.label()),
            Span::styled(format!("Rp {:.0}", s.nav_idr), t.header()),
        ]));
        right_lines.push(Line::from(vec![
            Span::styled("Cash (RDN)  : ", t.label()),
            Span::styled(format!("Rp {:.0}", s.cash_idr), t.label()),
        ]));
        right_lines.push(Line::from(vec![
            Span::styled("Total Ret   : ", t.label()),
            Span::styled(format!("{:+.2}%", s.total_return_pct), pnl_style),
        ]));
        right_lines.push(Line::from(vec![
            Span::styled("Open Pos    : ", t.label()),
            Span::styled(format!("{}", s.positions.len()), t.header()),
        ]));
        right_lines.push(Line::from(""));
        right_lines.push(Line::from(Span::styled("RISK GUARDRAILS", t.header())));
        right_lines.push(Line::from(vec![
            Span::styled("Max Pos/Sec : ", t.label()),
            Span::styled(
                format!(
                    "{:.0}% / {:.0}%",
                    state.app.config.risk.max_position_pct * 100.0,
                    state.app.config.risk.max_sector_pct * 100.0
                ),
                t.label(),
            ),
        ]));
        right_lines.push(Line::from(vec![
            Span::styled("DD/Daily    : ", t.label()),
            Span::styled(
                format!(
                    "{:.0}% / {:.0}%",
                    state.app.config.risk.max_drawdown_stop * 100.0,
                    state.app.config.risk.daily_loss_limit * 100.0
                ),
                t.label(),
            ),
        ]));
    }
    right_lines.push(Line::from(""));
    right_lines.push(Line::from(Span::styled("MACRO REGIME (SNAPSHOT)", t.header())));
    if let Some(m) = state.macro_rows.last() {
        right_lines.push(Line::from(vec![
            Span::styled(format!("{}  ", m.date), t.muted()),
            Span::styled(m.regime_tag.clone().unwrap_or_else(|| "NEUTRAL".into()), t.warning()),
        ]));
        right_lines.push(Line::from(Span::styled(
            format!(
                "Brent 20d: {:+.1}%  GLD 20d: {:+.1}%  10Y-2Y: {:+.2}",
                m.brent_ret_20d.unwrap_or(0.0) * 100.0,
                m.gld_ret_20d.unwrap_or(0.0) * 100.0,
                m.us_10y_2y_spread.unwrap_or(0.0)
            ),
            t.label(),
        )));
    } else {
        right_lines.push(Line::from(Span::styled("— No macro snapshot loaded", t.muted())));
    }

    let right = Paragraph::new(right_lines)
        .block(
            Block::default()
                .title(" RISK & REGIME ")
                .borders(Borders::ALL)
                .border_style(t.border_style(false))
                .style(t.panel_block()),
        )
        .wrap(Wrap { trim: false });
    f.render_widget(right, cols[1]);
}

fn draw_scan(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let as_of = state
        .snapshot_meta
        .data_as_of
        .as_deref()
        .unwrap_or("2026-12-28");
    let title = format!(
        " [2] SCAN · IDX PIT SCREENER ({})  ⚠ RESEARCH AS-OF {} ",
        if state.screener_in_idx500 { "IDX500" } else { "ALL IDX" },
        as_of
    );

    let header = Row::new(["Ticker", "Close", "Rank", "ROE", "RevYoY", "KSEI 3M", "EarnYld", "Flags"])
        .style(t.header());

    let mut rows = Vec::new();
    for (idx, r) in state.screener_rows.iter().take(25).enumerate() {
        let mut flags = Vec::new();
        if r.currency_switched {
            flags.push("FX");
        }
        if r.revenue_quarantined {
            flags.push("Q!");
        }
        if r.ey_quarantined {
            flags.push("EY!");
        }
        if r.avail_source.as_deref() == Some("statutory_lag") {
            flags.push("ST");
        }
        let flag_str = if flags.is_empty() { "—".into() } else { flags.join(" ") };
        let ksei = r.smart_vs_retail_d3m.unwrap_or(0.0) * 100.0;
        let ksei_style = if ksei > 0.0 {
            t.positive()
        } else if ksei < 0.0 {
            t.negative()
        } else {
            t.muted()
        };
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
                Cell::from(r.factor_rank_pct.map(|v| format!("{v:5.1}")).unwrap_or_else(|| "—".into())).style(t.positive()),
                Cell::from(r.roe_ann.map(|v| format!("{:+.1}%", v * 100.0)).unwrap_or_else(|| "—".into())).style(t.label()),
                Cell::from(r.rev_yoy.map(|v| format!("{:+.1}%", v * 100.0)).unwrap_or_else(|| "—".into())).style(t.label()),
                Cell::from(r.smart_vs_retail_d3m.map(|_| format!("{} {ksei:+.2}%", if ksei >= 0.0 { "▲" } else { "▼" })).unwrap_or_else(|| "—".into())).style(ksei_style),
                Cell::from(r.earnings_yield_pit.map(|v| format!("{:.1}%", v * 100.0)).unwrap_or_else(|| "—".into())).style(t.label()),
                Cell::from(flag_str).style(if r.revenue_quarantined || r.ey_quarantined { t.negative() } else if r.currency_switched { t.warning() } else { t.muted() }),
            ])
            .style(Style::default().bg(row_bg)),
        );
    }

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(8), Constraint::Length(2)])
        .split(area);

    let table = Table::new(
        rows,
        [
            Constraint::Length(12),
            Constraint::Length(10),
            Constraint::Length(8),
            Constraint::Length(9),
            Constraint::Length(9),
            Constraint::Length(12),
            Constraint::Length(9),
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
    f.render_widget(table, chunks[0]);

    let note = Paragraph::new(
        "  [j/k] Select  [Enter] Inspect  [f] Toggle IDX500/All  │  Simulasi sudut pandang. Bukan nasihat investasi.",
    )
    .style(t.muted());
    f.render_widget(note, chunks[1]);
}

fn draw_inspect(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(8),    // Sparkline price strip
            Constraint::Length(4), // KSEI Smart-Money vs Retail Ribbon
            Constraint::Length(6), // Fundamentals + ML probs
        ])
        .split(area);

    let bars = state.app.market.load_ohlcv(&state.active_ticker, Some(60)).unwrap_or_default();
    let mut price_lines = Vec::new();
    if let (Some(first), Some(last)) = (bars.first(), bars.last()) {
        let chg = ((last.close / first.close) - 1.0) * 100.0;
        let st = if chg >= 0.0 { t.positive() } else { t.negative() };
        price_lines.push(Line::from(vec![
            Span::styled(format!("{}  ", state.active_ticker), t.header()),
            Span::styled(format!("Rp {:.0}  ", last.close), t.header()),
            Span::styled(format!("{} {chg:+.2}% (60 bars)", if chg >= 0.0 { "▲" } else { "▼" }), st),
        ]));
        price_lines.push(Line::from(Span::styled(format!("  {}", render_ascii_bars(&bars)), t.positive())));
    } else {
        price_lines.push(Line::from(Span::styled("  — No local OHLCV bars in ihsg_trading.db", t.muted())));
    }
    f.render_widget(
        Paragraph::new(price_lines).block(
            Block::default()
                .title(format!(" [3] INSPECT · {} ", state.active_ticker))
                .borders(Borders::ALL)
                .border_style(t.border_style(true))
                .style(t.panel_block()),
        ),
        chunks[0],
    );

    // KSEI 3M Divergence Ribbon
    let ksei_line = if let Some(last_k) = state.ksei_rows.last() {
        let fi = (last_k.foreign_d3m.unwrap_or(0.0)) * 100.0;
        let spread = (last_k.smart_vs_retail_d3m.unwrap_or(0.0)) * 100.0;
        let sp_st = if spread >= 0.0 { t.positive() } else { t.negative() };
        vec![
            Line::from(vec![
                Span::styled(format!("  PIT {}  │  ", last_k.avail_date), t.muted()),
                Span::styled(format!("FOREIGN+INST 3M: {:+.2}%  │  ", fi), t.label()),
                Span::styled(format!("RETAIL: {:.2}%", last_k.local_retail_pct * 100.0), t.label()),
            ]),
            Line::from(vec![
                Span::styled("  SMART-RETAIL SPREAD: ", t.label()),
                Span::styled(format!("{} {spread:+.2}%", if spread >= 0.0 { "▲" } else { "▼" }), sp_st),
                Span::styled("   (12 monthly snapshots loaded)", t.muted()),
            ]),
        ]
    } else {
        vec![Line::from(Span::styled("  — No KSEI snapshot rows for this symbol", t.muted()))]
    };
    f.render_widget(
        Paragraph::new(ksei_line).block(
            Block::default()
                .title(" KSEI 3M DIVERGENCE RIBBON  ⚠ RESEARCH AS-OF 2026-12-28 ")
                .borders(Borders::ALL)
                .border_style(t.border_style(false))
                .style(t.panel_block()),
        ),
        chunks[1],
    );

    let fund = state.app.market.load_fundamentals(&state.active_ticker).ok().flatten();
    let f_lines = if let Some(fd) = fund {
        vec![
            Line::from(Span::styled(
                format!(
                    "  Sector: {}  │  P/E: {}  │  P/B: {}  │  ROE: {}  │  DER: {}",
                    fd.sector.unwrap_or_else(|| "Unclassified".into()),
                    fd.pe.map(|v| format!("{v:.1}x")).unwrap_or_else(|| "—".into()),
                    fd.pb.map(|v| format!("{v:.1}x")).unwrap_or_else(|| "—".into()),
                    fd.roe.map(|v| format!("{:.1}%", v * 100.0)).unwrap_or_else(|| "—".into()),
                    fd.der.map(|v| format!("{v:.2}")).unwrap_or_else(|| "—".into()),
                ),
                t.label(),
            )),
            Line::from(Span::styled("  Simulasi sudut pandang. Bukan nasihat investasi.", t.muted())),
        ]
    } else {
        vec![
            Line::from(Span::styled("  — No fundamentals row stored locally", t.muted())),
            Line::from(Span::styled("  Simulasi sudut pandang. Bukan nasihat investasi.", t.muted())),
        ]
    };
    f.render_widget(
        Paragraph::new(f_lines).block(
            Block::default()
                .title(" FUNDAMENTALS & EVIDENCE ")
                .borders(Borders::ALL)
                .border_style(t.border_style(false))
                .style(t.panel_block()),
        ),
        chunks[2],
    );
}

fn render_ascii_bars(bars: &[folium_domain::OhlcvBar]) -> String {
    let glyphs = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let min = bars.iter().map(|b| b.close).fold(f64::INFINITY, f64::min);
    let max = bars.iter().map(|b| b.close).fold(f64::NEG_INFINITY, f64::max);
    let span = (max - min).max(1e-6);
    bars.iter()
        .map(|b| {
            let idx = (((b.close - min) / span) * 7.0).round() as usize;
            glyphs[idx.min(7)]
        })
        .collect()
}

fn draw_portfolio(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let sum = match state.app.portfolio_summary() {
        Ok(s) => s,
        Err(e) => {
            f.render_widget(Paragraph::new(format!("Error: {e}")).style(t.negative()), area);
            return;
        }
    };
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(4), Constraint::Min(6)])
        .split(area);

    let kpi = Paragraph::new(vec![
        Line::from(vec![
            Span::styled(format!("  NAV: Rp {:.0}   ", sum.nav_idr), t.header()),
            Span::styled(format!("CASH: Rp {:.0}   ", sum.cash_idr), t.label()),
            Span::styled(
                format!("RET: {:+.2}%", sum.total_return_pct),
                if sum.total_return_pct >= 0.0 { t.positive() } else { t.negative() },
            ),
        ]),
        Line::from(Span::styled(
            format!("  Realized P&L: Rp {:.0}   Unrealized P&L: Rp {:.0}", sum.realized_pnl_idr, sum.unrealized_pnl_idr),
            t.label(),
        )),
    ])
    .block(
        Block::default()
            .title(" [4] PORTFOLIO (APPEND-ONLY LEDGER) ")
            .borders(Borders::ALL)
            .border_style(t.border_style(true))
            .style(t.panel_block()),
    );
    f.render_widget(kpi, chunks[0]);

    let header = Row::new(["Ticker", "Lots", "Avg Cost", "Last", "Mkt Val", "Unreal P&L", "Wt%", "Sector"])
        .style(t.header());
    let rows: Vec<Row<'_>> = sum
        .positions
        .iter()
        .map(|p| {
            let st = if p.unrealized_pnl_idr >= 0.0 { t.positive() } else { t.negative() };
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
            Constraint::Length(14),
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
    f.render_widget(tbl, chunks[1]);
}

fn draw_backtest(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let lines = if let Some(ref rep) = state.backtest_report {
        let m = &rep.metrics;
        vec![
            Line::from(Span::styled(format!("  Strategy      : {}", rep.strategy.to_uppercase()), t.header())),
            Line::from(vec![
                Span::styled("  Total Return  : ", t.label()),
                Span::styled(format!("{:+.2}%", m.total_return_pct), if m.total_return_pct >= 0.0 { t.positive() } else { t.negative() }),
            ]),
            Line::from(Span::styled(format!("  CAGR          : {:+.2}%", m.cagr_pct), t.label())),
            Line::from(Span::styled(format!("  Sharpe/Sortino: {:.2} / {:.2}", m.sharpe_ratio, m.sortino_ratio), t.label())),
            Line::from(Span::styled(format!("  Max Drawdown  : {:.2}%", m.max_drawdown_pct), t.negative())),
            Line::from(Span::styled(format!("  Win Rate      : {:.1}% ({} trades)", m.win_rate_pct, m.n_trades), t.label())),
            Line::from(Span::styled(format!("  J-Value       : {:.2}", m.j_value), t.label())),
        ]
    } else {
        vec![Line::from(Span::styled("  Press [5] to compute momentum backtest on ihsg_trading.db", t.muted()))]
    };
    f.render_widget(
        Paragraph::new(lines).block(
            Block::default()
                .title(" [5] BACKTEST LAB ")
                .borders(Borders::ALL)
                .border_style(t.border_style(true))
                .style(t.panel_block()),
        ),
        area,
    );
}

fn draw_system(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let header = Row::new(["Version ID", "Type", "Track", "Stage", "Opset", "AUC", "F1"]).style(t.header());
    let rows: Vec<Row<'_>> = state
        .models
        .iter()
        .map(|m| {
            let track_st = if m.track == folium_domain::ModelTrack::Production {
                t.positive()
            } else {
                t.warning()
            };
            Row::new([
                Cell::from(m.version_id.clone()).style(t.header()),
                Cell::from(m.model_type.clone()).style(t.label()),
                Cell::from(m.track.as_str().to_uppercase()).style(track_st),
                Cell::from(m.stage.clone()).style(t.label()),
                Cell::from(format!("{}", m.opset_version)).style(t.muted()),
                Cell::from(m.oos_auc_ovr.map(|v| format!("{v:.3}")).unwrap_or_else(|| "—".into())).style(t.label()),
                Cell::from(m.oos_f1_macro.map(|v| format!("{v:.3}")).unwrap_or_else(|| "—".into())).style(t.label()),
            ])
        })
        .collect();
    let tbl = Table::new(
        rows,
        [
            Constraint::Length(18),
            Constraint::Length(10),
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
            .title(" [6] SYSTEM & MODEL REGISTRY (folium_state.db) ")
            .borders(Borders::ALL)
            .border_style(t.border_style(true))
            .style(t.panel_block()),
    );
    f.render_widget(tbl, area);
}

fn draw_footer(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let text = if state.prompt_mode {
        format!(" /{}█", state.prompt_input)
    } else {
        format!(" {} ", state.status_line)
    };
    f.render_widget(
        Paragraph::new(text).style(Style::default().bg(t.panel).fg(t.text_secondary)),
        area,
    );
}

fn draw_order_modal(f: &mut Frame<'_>, root: Rect, state: &TuiState) {
    let t = &state.theme;
    let w = root.width.min(64);
    let h = root.height.min(12);
    let rect = Rect::new(
        root.x + (root.width.saturating_sub(w)) / 2,
        root.y + (root.height.saturating_sub(h)) / 2,
        w,
        h,
    );
    f.render_widget(Clear, rect);
    let lines = vec![
        Line::from(vec![
            Span::styled("  Ticker : ", t.label()),
            Span::styled(state.modal.ticker.clone(), t.header()),
        ]),
        Line::from(vec![
            Span::styled("  Side   : ", t.label()),
            Span::styled(
                state.modal.side.as_str(),
                if state.modal.side == Side::Buy { t.positive() } else { t.negative() },
            ),
            Span::styled("   (Tab to toggle)", t.muted()),
        ]),
        Line::from(Span::styled(format!("  Lots   : {} (+/-)", state.modal.lots_input), t.label())),
        Line::from(Span::styled(format!("  Price  : Rp {}", state.modal.price_input), t.label())),
        Line::from(""),
        Line::from(Span::styled(format!("  {}", state.modal.status_msg), t.warning())),
        Line::from(Span::styled("  [p] Preview Risk  [Enter] Submit  [Esc] Cancel", t.muted())),
    ];
    f.render_widget(
        Paragraph::new(lines).block(
            Block::default()
                .title(" FAIL-CLOSED IDX ORDER TICKET ")
                .borders(Borders::ALL)
                .border_style(t.border_style(true))
                .style(t.panel_block()),
        ),
        rect,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use folium_domain::FoliumConfig;
    use tempfile::tempdir;

    #[test]
    fn snapshot_renders_spotify_views_cleanly() {
        let dir = tempdir().unwrap();
        let cfg = FoliumConfig::load_from_home(dir.path());
        let app = Arc::new(FoliumApp::new(cfg).unwrap());
        for view in ["cmd", "scan", "inspect", "portfolio", "backtest", "system"] {
            let txt = render_snapshot(app.clone(), view, 120, 32).unwrap();
            assert!(txt.contains("FOLIUM"), "missing header on {view}");
        }
    }
}
