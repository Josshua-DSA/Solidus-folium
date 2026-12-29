pub mod charts;
pub mod theme;

use std::collections::{BTreeMap, HashSet};
use std::io::{self, IsTerminal};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use crossterm::event::{
    self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEventKind, KeyModifiers,
    MouseEvent, MouseEventKind,
};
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
pub enum CmdUniverse {
    All,
    LiveOnly,
    Idx500,
}

impl CmdUniverse {
    pub fn next(self) -> Self {
        match self {
            CmdUniverse::All => CmdUniverse::LiveOnly,
            CmdUniverse::LiveOnly => CmdUniverse::Idx500,
            CmdUniverse::Idx500 => CmdUniverse::All,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            CmdUniverse::All => "ALL",
            CmdUniverse::LiveOnly => "LIVE",
            CmdUniverse::Idx500 => "IDX500",
        }
    }
}

fn strip_jk(symbol: &str) -> &str {
    symbol.strip_suffix(".JK").unwrap_or(symbol)
}

fn split_ticker_spans(symbol: &str, theme: &SpotifyTheme) -> Vec<Span<'static>> {
    if let Some(base) = symbol.strip_suffix(".JK") {
        vec![
            Span::styled(base.to_string(), theme.header()),
            Span::styled(".JK", theme.muted()),
        ]
    } else {
        vec![Span::styled(symbol.to_string(), theme.header())]
    }
}

/// AA-safe dual-encoded percentage cell (red glyph `▼` + #B3B3B3 text for negative, neutral at 0%).
fn signed_pct_cell(val: Option<f64>, scale: f64, width: usize, theme: &SpotifyTheme) -> Cell<'static> {
    let Some(raw) = val else {
        return Cell::from(Line::from(format!("{:>width$}", "--")).right_aligned()).style(theme.muted());
    };
    if !raw.is_finite() {
        return Cell::from(Line::from(format!("{:>width$}", "--")).right_aligned()).style(theme.muted());
    }
    let pct = raw * scale;
    if pct.abs() < 0.05 {
        return Cell::from(Line::from(format!("{:>width$}", format!("{pct:+.1}%"))).right_aligned())
            .style(theme.label());
    }
    if pct > 0.0 {
        Cell::from(
            Line::from(vec![
                Span::styled("▲", theme.positive()),
                Span::styled(format!("{pct:+.1}%"), theme.positive()),
            ])
            .right_aligned(),
        )
    } else {
        Cell::from(
            Line::from(vec![
                Span::styled("▼", theme.negative_glyph()),
                Span::styled(format!("{pct:+.1}%"), theme.label()),
            ])
            .right_aligned(),
        )
    }
}

/// AA-safe dual-encoded percentage spans (supports `invert` for USD/IDR).
fn signed_pct_spans(
    val: Option<f64>,
    scale: f64,
    decimals: usize,
    invert: bool,
    theme: &SpotifyTheme,
) -> Vec<Span<'static>> {
    let Some(raw) = val else {
        return vec![Span::styled("--", theme.muted())];
    };
    if !raw.is_finite() {
        return vec![Span::styled("--", theme.muted())];
    }
    let pct = if (raw * scale).abs() < 0.005 { 0.0 } else { raw * scale };
    if pct.abs() < 0.005 {
        return vec![Span::styled(format!("{pct:+.decimals$}%"), theme.label())];
    }
    let good = if invert { pct < 0.0 } else { pct > 0.0 };
    if good {
        vec![Span::styled(
            format!("{}{pct:+.decimals$}%", if pct > 0.0 { "▲" } else { "▼" }),
            theme.positive(),
        )]
    } else {
        vec![
            Span::styled(if pct > 0.0 { "▲" } else { "▼" }, theme.negative_glyph()),
            Span::styled(format!("{pct:+.decimals$}%"), theme.label()),
        ]
    }
}

fn parse_driver_pairs(raw: Option<&str>) -> Vec<(String, f64)> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(s) {
        match val {
            serde_json::Value::Array(arr) => {
                for item in arr {
                    match item {
                        serde_json::Value::String(txt) => {
                            if let Some((k, v)) = txt.split_once(':') {
                                if let Ok(num) = v.trim().parse::<f64>() {
                                    if num.is_finite() {
                                        out.push((k.trim().to_string(), num));
                                    }
                                }
                            }
                        }
                        serde_json::Value::Object(map) => {
                            let name = map
                                .get("feature")
                                .or_else(|| map.get("name"))
                                .and_then(|x| x.as_str())
                                .unwrap_or("driver");
                            let num = map
                                .get("value")
                                .or_else(|| map.get("shap"))
                                .or_else(|| map.get("impact"))
                                .and_then(|x| x.as_f64())
                                .unwrap_or(0.0);
                            if num.is_finite() {
                                out.push((name.to_string(), num));
                            }
                        }
                        _ => {}
                    }
                }
                return out;
            }
            serde_json::Value::Object(map) => {
                for (k, v) in map {
                    if let Some(num) = v.as_f64() {
                        if num.is_finite() {
                            out.push((k, num));
                        }
                    }
                }
                return out;
            }
            _ => {}
        }
    }
    for part in s.split([',', ';', '|']) {
        if let Some((k, v)) = part.split_once(':') {
            if let Ok(num) = v.trim().parse::<f64>() {
                if num.is_finite() {
                    out.push((k.trim().to_string(), num));
                }
            }
        }
    }
    out
}

/// Shared tab layout hitboxes used identically by `draw_topbar` and `handle_mouse`.
fn tab_hitboxes(width: u16, has_ks: bool) -> Vec<(Screen, u16, u16)> {
    let mut x: usize = 10; // "◆ FOLIUM  "
    if has_ks {
        x += 14; // " KILL-SWITCH  "
    }
    x += if width < 84 { 4 } else { 9 }; // mode indicator + spacing
    let tabs: &[(Screen, &str)] = if width < 84 {
        &[
            (Screen::Cmd, " 1 "),
            (Screen::Scan, " 2 "),
            (Screen::Inspect, " 3 "),
            (Screen::Portfolio, " 4 "),
            (Screen::Backtest, " 5 "),
            (Screen::System, " 6 "),
        ]
    } else {
        &[
            (Screen::Cmd, " 1 CMD "),
            (Screen::Scan, " 2 SCAN "),
            (Screen::Inspect, " 3 INSPECT "),
            (Screen::Portfolio, " 4 PORT "),
            (Screen::Backtest, " 5 BT "),
            (Screen::System, " 6 SYS "),
        ]
    };
    let mut out = Vec::with_capacity(tabs.len());
    for &(scr, lbl) in tabs {
        let len = lbl.len();
        out.push((scr, x as u16, (x + len) as u16));
        x += len + 1;
    }
    out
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
    pub cmd_universe: CmdUniverse,
    pub filter_query: String,
    pub portfolio_cand_idx: usize,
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
            cmd_universe: CmdUniverse::All,
            filter_query: String::new(),
            portfolio_cand_idx: 0,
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
            let rows = self.filtered_screener_rows();
            self.scan_ksei_rows = rows
                .get(self.selected_idx)
                .map(|r| self.app.snapshot_ksei(&r.symbol, 12).unwrap_or_default())
                .unwrap_or_default();
        }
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
                let len = self.live_signals.len();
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
            Screen::Portfolio => {
                self.refresh_portfolio();
                if self
                    .portfolio
                    .as_ref()
                    .map(|p| p.positions.is_empty())
                    .unwrap_or(true)
                    && self.live_signals.is_empty()
                {
                    self.refresh_live_signals();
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

    fn cmd_watchlist(&self) -> Vec<WatchlistEntry> {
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

    fn scan_row_len(&self) -> usize {
        match self.scan_mode {
            ScanMode::PitResearch => self.filtered_screener_rows().len(),
            ScanMode::LiveOnnx => self.filtered_live_signals().len(),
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
        let _ = execute!(io::stdout(), LeaveAlternateScreen, DisableMouseCapture);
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
        let _ = execute!(io::stdout(), LeaveAlternateScreen, DisableMouseCapture);
        orig_hook(info);
    }));

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen, EnableMouseCapture)?;
    let _guard = TerminalGuard;

    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;
    let mut state = TuiState::new(app, mode);

    while !state.should_quit {
        let size = terminal.size()?;
        terminal.draw(|f| draw_ui(f, &state))?;
        if event::poll(Duration::from_millis(250))? {
            match event::read()? {
                Event::Key(key) if key.kind == KeyEventKind::Press => {
                    handle_key(&mut state, key.code, key.modifiers);
                }
                Event::Mouse(mouse) => {
                    handle_mouse(&mut state, mouse, size.width);
                }
                _ => {}
            }
        }
    }
    Ok(())
}

pub fn handle_mouse(state: &mut TuiState, mouse: MouseEvent, width: u16) {
    if state.help_open || state.modal.open {
        return;
    }
    match mouse.kind {
        MouseEventKind::Down(_) if mouse.row == 0 => {
            let has_ks = state.app.is_kill_switch_active();
            for (scr, x0, x1) in tab_hitboxes(width, has_ks) {
                if mouse.column >= x0 && mouse.column < x1 {
                    state.screen = scr;
                    state.ensure_screen_data(scr);
                    return;
                }
            }
        }
        MouseEventKind::ScrollDown => state.jump_active_list(1),
        MouseEventKind::ScrollUp => state.jump_active_list(-1),
        _ => {}
    }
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
                if matches!(state.screen, Screen::Cmd | Screen::Scan) {
                    state.filter_query.clear();
                    state.cmd_selected_idx = 0;
                    state.selected_idx = 0;
                    state.refresh_cmd_spotlight();
                    state.refresh_scan_ksei();
                }
            }
            KeyCode::Enter => {
                let raw = state.prompt_input.trim().to_string();
                state.prompt_mode = false;
                state.prompt_input.clear();
                if matches!(state.screen, Screen::Cmd | Screen::Scan) {
                    if raw.is_empty() {
                        state.filter_query.clear();
                    } else if state.screen == Screen::Cmd {
                        let wl = state.cmd_watchlist();
                        if let Some(top) = wl.first() {
                            if raw.len() >= 4
                                && top
                                    .symbol
                                    .to_uppercase()
                                    .starts_with(&raw.to_uppercase())
                            {
                                state.refresh_ticker(top.symbol.clone());
                                state.screen = Screen::Inspect;
                            } else {
                                state.status_line =
                                    format!("Filter: '{}' ({} rows)", state.filter_query, wl.len());
                            }
                        } else {
                            state.refresh_ticker(raw);
                            state.screen = Screen::Inspect;
                        }
                    } else {
                        let len = state.scan_row_len();
                        if len == 0 {
                            state.refresh_ticker(raw);
                            state.screen = Screen::Inspect;
                        } else {
                            state.status_line = format!("Filter: '{}' ({len} rows)", state.filter_query);
                        }
                    }
                } else if !raw.is_empty() {
                    state.refresh_ticker(raw);
                    state.screen = Screen::Inspect;
                }
            }
            KeyCode::Backspace => {
                state.prompt_input.pop();
                if matches!(state.screen, Screen::Cmd | Screen::Scan) {
                    state.filter_query = state.prompt_input.clone();
                    state.cmd_selected_idx = 0;
                    state.selected_idx = 0;
                    state.refresh_cmd_spotlight();
                    state.refresh_scan_ksei();
                }
            }
            KeyCode::Char(c) => {
                state.prompt_input.push(c);
                if matches!(state.screen, Screen::Cmd | Screen::Scan) {
                    state.filter_query = state.prompt_input.clone();
                    state.cmd_selected_idx = 0;
                    state.selected_idx = 0;
                    state.refresh_cmd_spotlight();
                    state.refresh_scan_ksei();
                }
            }
            _ => {}
        }
        return;
    }

    if state.modal.open {
        handle_order_modal_key(state, code);
        return;
    }

    // Ctrl+u / Ctrl+d page jumps
    if mods.contains(KeyModifiers::CONTROL) {
        match code {
            KeyCode::Char('u') => {
                state.jump_active_list(-10);
                return;
            }
            KeyCode::Char('d') => {
                state.jump_active_list(10);
                return;
            }
            _ => {}
        }
    }

    match code {
        KeyCode::Char('q') => state.should_quit = true,
        KeyCode::Char('?') => state.help_open = true,
        KeyCode::Esc if !state.filter_query.is_empty() => {
            state.filter_query.clear();
            state.cmd_selected_idx = 0;
            state.selected_idx = 0;
            state.refresh_cmd_spotlight();
            state.refresh_scan_ksei();
            state.status_line = "Filter cleared".into();
        }
        KeyCode::Tab => {
            let next = state.screen.next();
            state.screen = next;
            state.ensure_screen_data(next);
        }
        KeyCode::BackTab => {
            let prev = state.screen.prev();
            state.screen = prev;
            state.ensure_screen_data(prev);
        }
        KeyCode::PageDown => state.jump_active_list(10),
        KeyCode::PageUp => state.jump_active_list(-10),
        KeyCode::Home | KeyCode::Char('g') => state.jump_active_list(-100_000),
        KeyCode::End | KeyCode::Char('G') => state.jump_active_list(100_000),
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
            state.prompt_input = if matches!(state.screen, Screen::Cmd | Screen::Scan) {
                state.filter_query.clone()
            } else {
                String::new()
            };
        }
        KeyCode::Char('o') => open_contextual_order_modal(state),
        KeyCode::Char('f') if state.screen == Screen::Cmd => {
            state.cycle_cmd_universe();
        }
        KeyCode::Down | KeyCode::Char('j') if state.screen == Screen::Portfolio => {
            state.jump_active_list(1);
        }
        KeyCode::Up | KeyCode::Char('k') if state.screen == Screen::Portfolio => {
            state.jump_active_list(-1);
        }
        KeyCode::Enter if state.screen == Screen::Portfolio => {
            if let Some(sig) = state.live_signals.get(state.portfolio_cand_idx) {
                let sym = sig.ticker.clone();
                state.refresh_ticker(sym);
                state.screen = Screen::Inspect;
            }
        }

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
                    .filtered_screener_rows()
                    .get(state.selected_idx)
                    .map(|r| r.symbol.clone()),
                ScanMode::LiveOnnx => state
                    .filtered_live_signals()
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
                let rows = state.filtered_screener_rows();
                if let Some(row) = rows.get(state.selected_idx).copied().cloned() {
                    state.open_order_modal(row.symbol, row.close_idr, true);
                } else {
                    let px = latest_price_or(&state.app, &state.active_ticker);
                    state.open_order_modal(state.active_ticker.clone(), px, true);
                }
            }
            ScanMode::LiveOnnx => {
                let sigs = state.filtered_live_signals();
                if let Some(sig) = sigs.get(state.selected_idx).copied().cloned() {
                    let locked = sig.track.eq_ignore_ascii_case("research");
                    state.open_order_modal(sig.ticker, sig.price_idr, locked);
                } else {
                    let px = latest_price_or(&state.app, &state.active_ticker);
                    state.open_order_modal(state.active_ticker.clone(), px, false);
                }
            }
        },
        Screen::Portfolio => {
            if state
                .portfolio
                .as_ref()
                .map(|p| p.positions.is_empty())
                .unwrap_or(true)
            {
                if let Some(sig) = state.live_signals.get(state.portfolio_cand_idx).cloned() {
                    let locked = sig.track.eq_ignore_ascii_case("research");
                    state.open_order_modal(sig.ticker, sig.price_idr, locked);
                    return;
                }
            }
            let px = latest_price_or(&state.app, &state.active_ticker);
            state.open_order_modal(state.active_ticker.clone(), px, false);
        }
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

    let show_tape = state.show_tape && root_area.height >= 18;
    let constraints = if show_tape {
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
    if show_tape && chunks[1].height > 0 {
        draw_tape(f, chunks[1], state);
    }

    let body_area = if root_area.width >= 130 {
        Rect::new(
            chunks[2].x + 1,
            chunks[2].y,
            chunks[2].width.saturating_sub(2),
            chunks[2].height,
        )
    } else {
        chunks[2]
    };

    match state.screen {
        Screen::Cmd => draw_cmd(f, body_area, state),
        Screen::Scan => draw_scan(f, body_area, state),
        Screen::Inspect => draw_inspect(f, body_area, state),
        Screen::Portfolio => draw_portfolio(f, body_area, state),
        Screen::Backtest => draw_backtest(f, body_area, state),
        Screen::System => draw_system(f, body_area, state),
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
    let compact = area.width < 84;
    let has_ks = state.app.is_kill_switch_active();

    let mut left_spans = vec![
        Span::styled("◆", t.positive()),
        Span::styled(" FOLIUM  ", t.header()),
    ];
    let mut left_w: usize = 10;

    // Safety lock pinned immediately after brand so it NEVER collapses even at 40x14
    if has_ks {
        left_spans.push(Span::styled(" KILL-SWITCH ", t.badge_negative()));
        left_spans.push(Span::raw(" "));
        left_w += 14;
    }

    if compact {
        let dot = if state.mode == TuiBackendMode::Daemon { "●" } else { "○" };
        left_spans.push(Span::styled(
            format!("{dot}  "),
            if state.mode == TuiBackendMode::Daemon { t.positive() } else { t.muted() },
        ));
        left_w += 4;
    } else {
        let (dot, txt, st) = match state.mode {
            TuiBackendMode::Daemon => ("●", "DAEMON", t.positive()),
            TuiBackendMode::Local => ("○", "LOCAL ", t.muted()),
        };
        left_spans.push(Span::styled(dot, st));
        left_spans.push(Span::styled(format!(" {txt} "), t.muted()));
        left_w += 9;
    }

    let tabs: &[(Screen, &str)] = if compact {
        &[
            (Screen::Cmd, " 1 "),
            (Screen::Scan, " 2 "),
            (Screen::Inspect, " 3 "),
            (Screen::Portfolio, " 4 "),
            (Screen::Backtest, " 5 "),
            (Screen::System, " 6 "),
        ]
    } else {
        &[
            (Screen::Cmd, " 1 CMD "),
            (Screen::Scan, " 2 SCAN "),
            (Screen::Inspect, " 3 INSPECT "),
            (Screen::Portfolio, " 4 PORT "),
            (Screen::Backtest, " 5 BT "),
            (Screen::System, " 6 SYS "),
        ]
    };
    for &(scr, lbl) in tabs {
        if state.screen == scr {
            left_spans.push(Span::styled(lbl, t.tab_active()));
        } else {
            left_spans.push(Span::styled(lbl, t.tab_inactive()));
        }
        left_spans.push(Span::raw(" "));
        left_w += lbl.len() + 1;
    }

    let clock_short = clock
        .split_whitespace()
        .rev()
        .take(2)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect::<Vec<_>>()
        .join(" ");
    let jats_dot_st = if jats_open { t.positive() } else { t.muted() };
    let right_spans = vec![
        Span::styled(if jats_open { "● " } else { "○ " }, jats_dot_st),
        Span::styled(jats_label.to_string(), if jats_open { t.header() } else { t.label() }),
        Span::styled(format!("  {clock_short}  "), t.header()),
        Span::styled(" ? ", t.keycap()),
        Span::raw(" "),
    ];
    let right_w: usize = 2 + jats_label.len() + 2 + clock_short.len() + 6;

    let total_w = area.width as usize;
    if total_w > left_w + right_w {
        left_spans.push(Span::raw(" ".repeat(total_w - left_w - right_w)));
        left_spans.extend(right_spans);
    } else if total_w > left_w + 10 {
        left_spans.push(Span::raw(" "));
        let rem = total_w.saturating_sub(left_w + 1);
        left_spans.push(Span::styled(short_str(&clock_short, rem), t.label()));
    }

    f.render_widget(
        Paragraph::new(Line::from(left_spans)).style(Style::default().bg(t.panel)),
        area,
    );
}

fn draw_tape(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let max_w = area.width as usize;
    let mut spans = vec![Span::raw(" ")];
    let mut used = 1usize;

    if let Some(m) = state.macro_rows.last() {
        if let Some(tag) = &m.regime_tag {
            let txt = format!(" {tag} ");
            let w = txt.len();
            if used + w < max_w {
                spans.push(Span::styled(txt, t.provenance_research()));
                used += w;
            }
        }
    }

    let mut push_item = |parts: Vec<Span<'static>>, item_w: usize| -> bool {
        let sep_w = 3usize;
        if used + sep_w + item_w > max_w {
            return false;
        }
        if used > 1 {
            spans.push(Span::styled(" · ", t.track_style()));
            used += sep_w;
        } else {
            spans.push(Span::raw(" "));
            used += 1;
        }
        spans.extend(parts);
        used += item_w;
        true
    };

    if let Some(m) = state.macro_rows.last() {
        if let Some(fx) = m.usdidr_mid {
            let p1 = format!("USD/IDR {} ", fmt_idr_int(fx));
            let s2 = signed_pct_spans(m.usdidr_ret_20d, 100.0, 2, true, t);
            let w2: usize = s2.iter().map(|s| s.content.chars().count()).sum();
            let mut parts = vec![Span::styled(p1.clone(), t.label())];
            parts.extend(s2);
            push_item(parts, p1.chars().count() + w2);
        }
        if m.eido_ret_20d.is_some() {
            let s2 = signed_pct_spans(m.eido_ret_20d, 100.0, 1, false, t);
            let w2: usize = s2.iter().map(|s| s.content.chars().count()).sum();
            let mut parts = vec![Span::styled("EIDO ", t.muted())];
            parts.extend(s2);
            push_item(parts, 5 + w2);
        }
        if m.brent_ret_20d.is_some() {
            let s2 = signed_pct_spans(m.brent_ret_20d, 100.0, 1, false, t);
            let w2: usize = s2.iter().map(|s| s.content.chars().count()).sum();
            let mut parts = vec![Span::styled("BRENT ", t.muted())];
            parts.extend(s2);
            push_item(parts, 6 + w2);
        }
        if m.gld_ret_20d.is_some() {
            let s2 = signed_pct_spans(m.gld_ret_20d, 100.0, 1, false, t);
            let w2: usize = s2.iter().map(|s| s.content.chars().count()).sum();
            let mut parts = vec![Span::styled("GOLD ", t.muted())];
            parts.extend(s2);
            push_item(parts, 5 + w2);
        }
    }

    for row in &state.screener_rows {
        let sym = strip_jk(&row.symbol);
        let p1 = format!("{sym} {} ", fmt_idr_int(row.close_idr));
        let s2 = signed_pct_spans(row.ret_20d, 100.0, 1, false, t);
        let w2: usize = s2.iter().map(|s| s.content.chars().count()).sum();
        let mut parts = vec![Span::styled(p1.clone(), t.header())];
        parts.extend(s2);
        if !push_item(parts, p1.chars().count() + w2) {
            break;
        }
    }

    f.render_widget(
        Paragraph::new(Line::from(spans)).style(Style::default().bg(t.bg)),
        area,
    );
}

fn draw_cmd_risk_card(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let rs = &state.risk_status;
    let ks_active = rs.kill_switch_active;
    let prod_m = state.health_cache.prod_model.as_deref().unwrap_or("momentum");

    let mut risk_lines = Vec::new();
    let mut ks_line = vec![Span::styled("KS ", t.muted())];
    if ks_active {
        ks_line.push(Span::styled(" LOCKED ", t.badge_negative()));
    } else {
        ks_line.extend(t.armed_badge_spans());
    }
    ks_line.push(Span::styled("  ", t.muted()));
    ks_line.push(Span::styled(short_str(prod_m, 14), t.label()));
    risk_lines.push(Line::from(ks_line));

    if let Some(ref s) = state.portfolio {
        risk_lines.push(Line::from(vec![
            Span::styled("NAV  ", t.muted()),
            Span::styled(format!("{:<11}", fmt_idr_compact(s.nav_idr)), t.header()),
            Span::styled("Cash ", t.muted()),
            Span::styled(fmt_idr_compact(s.cash_idr), t.label()),
        ]));
        let mut ret_line = vec![Span::styled("Ret  ", t.muted())];
        ret_line.extend(signed_pct_spans(Some(s.total_return_pct), 1.0, 2, false, t));
        ret_line.push(Span::styled("   Pos ", t.muted()));
        ret_line.push(Span::styled(format!("{}", s.positions.len()), t.header()));
        risk_lines.push(Line::from(ret_line));
    } else {
        risk_lines.push(Line::from(Span::styled("Portfolio unavailable", t.muted())));
    }

    let gauge_w = area.width.saturating_sub(24).clamp(6, 16) as usize;
    let dd_lim = rs.max_drawdown_stop.abs().max(0.01);
    let dd_util = (rs.drawdown_pct.abs() / dd_lim) * 100.0;
    let dd_st = if dd_util >= 80.0 {
        t.negative_glyph()
    } else if dd_util >= 50.0 {
        t.warning()
    } else {
        t.positive()
    };
    let mut dd_line = vec![
        Span::styled("DD   ", t.muted()),
        Span::styled(format!("{:+5.2}%/-{:>4.1}% ", rs.drawdown_pct, dd_lim), t.label()),
    ];
    dd_line.extend(charts::gauge_bar_spans(dd_util, gauge_w, dd_st, t.track_style()));
    risk_lines.push(Line::from(dd_line));

    let dl_lim = rs.daily_loss_limit.abs().max(0.01);
    let dl_util = (rs.daily_pnl_pct.min(0.0).abs() / dl_lim) * 100.0;
    let dl_st = if dl_util >= 80.0 {
        t.negative_glyph()
    } else if dl_util >= 50.0 {
        t.warning()
    } else {
        t.positive()
    };
    let mut dl_line = vec![
        Span::styled("Day  ", t.muted()),
        Span::styled(format!("{:+5.2}%/-{:>4.1}% ", rs.daily_pnl_pct, dl_lim), t.label()),
    ];
    dl_line.extend(charts::gauge_bar_spans(dl_util, gauge_w, dl_st, t.track_style()));
    risk_lines.push(Line::from(dl_line));

    f.render_widget(
        Paragraph::new(risk_lines).block(t.panel_card_widget("RISK GUARDRAILS")),
        area,
    );
}

fn draw_cmd_macro_card(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let mut lines = Vec::new();
    if let Some(m) = state.macro_rows.last() {
        let tag = m.regime_tag.clone().unwrap_or_else(|| "NEUTRAL".into());
        lines.push(Line::from(vec![
            Span::styled(format!("{}  ", m.date), t.muted()),
            Span::styled(format!(" {tag} "), t.provenance_research()),
        ]));
        let mut r1 = vec![
            Span::styled("FX  ", t.muted()),
            Span::styled(
                format!("{} ", m.usdidr_mid.map(fmt_idr_int).unwrap_or_else(|| "--".into())),
                t.header(),
            ),
        ];
        r1.extend(signed_pct_spans(m.usdidr_ret_20d, 100.0, 2, true, t));
        lines.push(Line::from(r1));

        let mut r2 = vec![Span::styled("EIDO ", t.muted())];
        r2.extend(signed_pct_spans(m.eido_ret_20d, 100.0, 2, false, t));
        r2.push(Span::styled("  Fl ", t.muted()));
        r2.extend(signed_pct_spans(m.eido_flow_pct_20d, 100.0, 2, false, t));
        lines.push(Line::from(r2));

        let mut r3 = vec![Span::styled("BRNT ", t.muted())];
        r3.extend(signed_pct_spans(m.brent_ret_20d, 100.0, 2, false, t));
        r3.push(Span::styled("  GLD ", t.muted()));
        r3.extend(signed_pct_spans(m.gld_ret_20d, 100.0, 2, false, t));
        lines.push(Line::from(r3));

        let mut r4 = vec![Span::styled("ETF  ", t.muted())];
        r4.extend(signed_pct_spans(m.idx_etf_flow_pct_20d, 100.0, 2, false, t));
        r4.push(Span::styled("  PIHPS ", t.muted()));
        r4.push(Span::styled(
            m.pihps_trad_mom_21d
                .map(|v| format!("{:+.2}%", v * 100.0))
                .unwrap_or_else(|| "--".into()),
            t.warning(),
        ));
        lines.push(Line::from(r4));

        lines.push(Line::from(vec![
            Span::styled("10Y-2Y ", t.muted()),
            Span::styled(
                m.us_10y_2y_spread
                    .map(|v| format!("{v:+.2}"))
                    .unwrap_or_else(|| "--".into()),
                t.label(),
            ),
        ]));
    } else {
        lines.push(Line::from(Span::styled("No macro snapshot loaded", t.muted())));
    }
    f.render_widget(
        Paragraph::new(lines).block(t.panel_card_widget("6-FACTOR MACRO")),
        area,
    );
}

fn draw_cmd_leaders_card(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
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

    let take_n = if area.height >= 10 { 3 } else { 2 };
    let inner_w = area.width.saturating_sub(2) as usize;
    let mut lines = vec![t.section_divider("KSEI 3M INFLOW", inner_w)];
    for r in by_ksei.iter().take(take_n) {
        let mut l = vec![Span::styled(format!("{:<6} ", strip_jk(&r.symbol)), t.header())];
        l.extend(signed_pct_spans(r.smart_vs_retail_d3m, 100.0, 2, false, t));
        lines.push(Line::from(l));
    }
    lines.push(t.section_divider("RESEARCH ALPHA Z", inner_w));
    for r in by_alpha.iter().take(take_n) {
        let mut l = vec![
            Span::styled(format!("{:<6} ", strip_jk(&r.symbol)), t.header()),
            Span::styled(format!("{:+5.2} ", r.alpha_z.unwrap_or(0.0)), t.label()),
        ];
        l.extend(charts::confidence_pips_spans(
            r.confidence_1_5.unwrap_or(0).clamp(0, 5) as u8,
            5,
            t,
        ));
        lines.push(Line::from(l));
    }
    f.render_widget(
        Paragraph::new(lines).block(t.panel_card_widget("FLOW & ALPHA LEADERS")),
        area,
    );
}

fn draw_cmd_spotlight_card(
    f: &mut Frame<'_>,
    area: Rect,
    state: &TuiState,
    sel_wl: Option<&WatchlistEntry>,
    show_ksei_chart: bool,
) {
    let t = &state.theme;
    let sel_scr = sel_wl.and_then(|w| state.screener_rows.iter().find(|r| r.symbol == w.symbol));
    let spot_title = match sel_wl {
        Some(w) => format!(
            "SPOTLIGHT: {} ({})",
            strip_jk(&w.symbol),
            if w.is_live { "LIVE" } else { "PIT" }
        ),
        None => "SPOTLIGHT".into(),
    };
    let block = t.panel_card_widget(&spot_title);
    let inner = block.inner(area);
    f.render_widget(block, area);
    if inner.height < 4 || inner.width < 10 {
        return;
    }

    let ksei_h: u16 = if show_ksei_chart && inner.height >= 20 {
        8
    } else {
        0
    };
    let body_avail = inner.height.saturating_sub(ksei_h);
    let spark_h = if body_avail >= 16 {
        (body_avail / 3).clamp(4, 10)
    } else if body_avail >= 11 {
        5
    } else {
        3
    };
    let mut c = vec![
        Constraint::Length(1),
        Constraint::Length(spark_h),
        Constraint::Min(4),
    ];
    if ksei_h > 0 {
        c.push(Constraint::Length(ksei_h));
    }
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints(c)
        .split(inner);

    if let Some(w) = sel_wl {
        let mut hdr = split_ticker_spans(&w.symbol, t);
        hdr.push(Span::raw(" "));
        hdr.push(Span::styled(
            format!(" {} ", short_str(w.sector.as_deref().unwrap_or("IDX"), 16)),
            t.badge_muted(),
        ));
        hdr.push(Span::styled(format!("  Rp {} ", fmt_idr_int(w.close_idr)), t.header()));
        hdr.extend(signed_pct_spans(w.ret_20d, 100.0, 1, false, t));
        f.render_widget(Paragraph::new(Line::from(hdr)), chunks[0]);
    }

    if let Some(ref spot) = state.cmd_spotlight {
        charts::render_mini_price_sparkline(f, chunks[1], &spot.ohlcv, t);
    } else if !state.cmd_spotlight_ksei.is_empty() {
        let vals: Vec<f64> = state
            .cmd_spotlight_ksei
            .iter()
            .map(|r| r.smart_vs_retail_d3m.or(r.foreign_d3m).unwrap_or(0.0) * 100.0)
            .collect();
        let spark = charts::micro_spark_string(&vals, chunks[1].width.saturating_sub(14).clamp(6, 24) as usize);
        let last_v = state.cmd_spotlight_ksei.last().and_then(|r| r.smart_vs_retail_d3m);
        let mut l = vec![
            Span::styled("KSEI 12M ", t.muted()),
            Span::styled(spark, t.label()),
            Span::raw("  "),
        ];
        l.extend(signed_pct_spans(last_v, 100.0, 2, false, t));
        let lines = vec![
            Line::from(l),
            Line::from(Span::styled(
                "PIT snapshot only (press [f] for LIVE symbols)",
                t.muted(),
            )),
        ];
        f.render_widget(Paragraph::new(lines), chunks[1]);
    } else {
        f.render_widget(
            Paragraph::new("No cached OHLCV/KSEI (press [/] for live symbol)").style(t.muted()),
            chunks[1],
        );
    }

    let info_w = chunks[2].width as usize;
    let mut info = Vec::new();
    // Single-row stacked ONNX probability bar
    if let Some(p) = state.cmd_spotlight.as_ref().and_then(|s| s.ml_probs) {
        let (pl, pn, pp) = (p[0] as f64, p[1] as f64, p[2] as f64);
        info.push(Line::from(vec![
            Span::styled("ONNX  ", t.muted()),
            Span::styled(format!("P {:4.1}% ", pp * 100.0), t.positive()),
            Span::styled(format!("N {:4.1}% ", pn * 100.0), t.label()),
            Span::styled(format!("L {:4.1}%", pl * 100.0), t.label()),
        ]));
        info.push(Line::from(charts::stacked_prob_bar_spans(
            pp,
            pn,
            pl,
            info_w.clamp(12, 48),
            t,
        )));
    } else {
        info.push(Line::from(Span::styled(
            "ONNX  PIT-only (press [f] for LIVE)",
            t.muted(),
        )));
    }

    if let Some(r) = sel_scr {
        let pairs = parse_driver_pairs(r.top_drivers.as_deref());
        info.push(t.section_divider("RESEARCH ALPHA & DRIVERS", info_w));
        let mut res_hdr = vec![
            Span::styled("aZ ", t.muted()),
            Span::styled(
                r.alpha_z.map(|v| format!("{v:+.2}")).unwrap_or_else(|| "--".into()),
                if r.alpha_z.unwrap_or(0.0) > 0.0 { t.positive() } else { t.label() },
            ),
            Span::styled("  Conf ", t.muted()),
        ];
        res_hdr.extend(charts::confidence_pips_spans(
            r.confidence_1_5.unwrap_or(0).clamp(0, 5) as u8,
            5,
            t,
        ));
        info.push(Line::from(res_hdr));
        if !pairs.is_empty() {
            let max_abs = pairs.iter().map(|(_, v)| v.abs()).fold(0.0_f64, f64::max).max(0.01);
            let lbl_w = info_w.saturating_sub(24).clamp(8, 16);
            let half_w = info_w.saturating_sub(lbl_w + 10).div_ceil(2).clamp(3, 10);
            for (name, val) in pairs.into_iter().take(3) {
                info.push(charts::shap_driver_line(&name, val, max_abs, lbl_w, half_w, t));
            }
        }
        info.push(t.section_divider("PIT FUNDAMENTALS", info_w));
        info.push(Line::from(Span::styled(
            format!(
                "ROE {} · Mgn {} · EY {} · D/E {}",
                r.roe_ann.map(|v| format!("{:.1}%", v * 100.0)).unwrap_or_else(|| "--".into()),
                r.net_margin.map(|v| format!("{:.1}%", v * 100.0)).unwrap_or_else(|| "--".into()),
                r.earnings_yield_pit.map(|v| format!("{:.1}%", v * 100.0)).unwrap_or_else(|| "--".into()),
                r.debt_to_equity.map(|v| format!("{v:.2}")).unwrap_or_else(|| "--".into()),
            ),
            t.label(),
        )));
    }
    f.render_widget(Paragraph::new(info), chunks[2]);

    if ksei_h > 0 {
        charts::render_ksei_bar_chart(
            f,
            chunks[3],
            "KSEI 12M FLOW",
            &state.cmd_spotlight_ksei,
            t,
            false,
        );
    }
}

fn draw_cmd(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let watchlist = state.cmd_watchlist();
    let compact = area.width < 84;
    let wide = area.width >= 145;

    let (wl_rect, mid_rect, right_rect) = if compact {
        (area, None, None)
    } else if wide {
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .spacing(1)
            .constraints([
                Constraint::Percentage(46),
                Constraint::Percentage(30),
                Constraint::Percentage(24),
            ])
            .split(area);
        (cols[0], Some(cols[1]), Some(cols[2]))
    } else {
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .spacing(1)
            .constraints([Constraint::Percentage(56), Constraint::Percentage(44)])
            .split(area);
        (cols[0], None, Some(cols[1]))
    };

    // Primary Watchlist Frame (clean tickers without .JK, right-aligned numeric headers, neutral Rank)
    let filter_tag = if state.filter_query.is_empty() {
        String::new()
    } else {
        format!(" /{}", state.filter_query)
    };
    let wl_title = format!(
        "IDX WATCHLIST [{}/{}] {} · {}{filter_tag}",
        if watchlist.is_empty() { 0 } else { state.cmd_selected_idx + 1 },
        watchlist.len(),
        state.cmd_universe.label(),
        state.sort_key.label()
    );
    let wl_block = t.panel_frame_widget(&wl_title, true);
    let wl_inner = wl_block.inner(wl_rect);
    let vp_rows = wl_inner.height.saturating_sub(1) as usize;
    let (win_start, win_end) = visible_window(state.cmd_selected_idx, watchlist.len(), vp_rows);

    let sec_max = wl_inner.width.saturating_sub(if compact { 28 } else { 52 }).clamp(6, 22) as usize;

    let (header, widths): (Row<'_>, Vec<Constraint>) = if compact {
        (
            Row::new([
                Cell::from("Ticker"),
                Cell::from(Line::from("Close").right_aligned()),
                Cell::from(Line::from("20D%").right_aligned()),
                Cell::from(Line::from("Rank").right_aligned()),
                Cell::from("Src"),
            ])
            .style(t.table_header()),
            vec![
                Constraint::Min(8),
                Constraint::Length(7),
                Constraint::Length(8),
                Constraint::Length(5),
                Constraint::Length(4),
            ],
        )
    } else {
        (
            Row::new([
                Cell::from("Ticker"),
                Cell::from("Sector"),
                Cell::from(Line::from("Close").right_aligned()),
                Cell::from(Line::from("20D%").right_aligned()),
                Cell::from(Line::from("ADV").right_aligned()),
                Cell::from(Line::from("Rank").right_aligned()),
                Cell::from(Line::from("KSEI3M").right_aligned()),
                Cell::from(Line::from("aZ").right_aligned()),
                Cell::from("Src"),
            ])
            .style(t.table_header()),
            vec![
                Constraint::Length(7),
                Constraint::Min(6),
                Constraint::Length(7),
                Constraint::Length(8),
                Constraint::Length(5),
                Constraint::Length(5),
                Constraint::Length(8),
                Constraint::Length(5),
                Constraint::Length(4),
            ],
        )
    };

    let rows: Vec<Row<'_>> = watchlist[win_start..win_end]
        .iter()
        .enumerate()
        .map(|(off, w)| {
            let idx = win_start + off;
            let selected = idx == state.cmd_selected_idx;
            let row_style = if selected {
                t.row_selected()
            } else if idx % 2 == 0 {
                t.row_even()
            } else {
                t.row_odd()
            };
            let tk_line = Line::from(vec![
                if selected {
                    Span::styled("▎", t.positive())
                } else {
                    Span::raw(" ")
                },
                Span::styled(strip_jk(&w.symbol).to_string(), t.header()),
            ]);
            let close_cell = Cell::from(
                Line::from(if w.close_idr > 0.0 {
                    fmt_idr_int(w.close_idr)
                } else {
                    "--".into()
                })
                .right_aligned(),
            )
            .style(t.label());
            let ret_cell = signed_pct_cell(w.ret_20d, 100.0, 7, t);
            let rank_cell = Cell::from(
                Line::from(
                    w.factor_rank_pct
                        .map(|v| format!("{v:4.1}"))
                        .unwrap_or_else(|| "--".into()),
                )
                .right_aligned(),
            )
            .style(t.header());
            let src_cell = if w.is_live {
                Cell::from("LIVE").style(t.badge_muted())
            } else {
                Cell::from("PIT").style(t.muted())
            };

            if compact {
                Row::new([Cell::from(tk_line), close_cell, ret_cell, rank_cell, src_cell])
                    .style(row_style)
            } else {
                let ksei_cell = signed_pct_cell(w.smart_vs_retail_d3m, 100.0, 7, t);
                let az_cell = match w.alpha_z {
                    Some(v) => Cell::from(Line::from(format!("{v:+.2}")).right_aligned()).style(
                        if v > 0.0 { t.positive() } else { t.label() },
                    ),
                    None => Cell::from(Line::from("--").right_aligned()).style(t.muted()),
                };
                Row::new([
                    Cell::from(tk_line),
                    Cell::from(short_str(w.sector.as_deref().unwrap_or("--"), sec_max)).style(t.muted()),
                    close_cell,
                    ret_cell,
                    Cell::from(Line::from(fmt_adv_compact(w.adv20_idr)).right_aligned()).style(t.label()),
                    rank_cell,
                    ksei_cell,
                    az_cell,
                    src_cell,
                ])
                .style(row_style)
            }
        })
        .collect();

    let wl_table = Table::new(rows, widths)
        .column_spacing(1)
        .header(header)
        .block(wl_block);
    f.render_widget(wl_table, wl_rect);

    let sel_wl = watchlist.get(state.cmd_selected_idx);

    if let Some(m_rect) = mid_rect {
        // Widescreen 3-col: center Spotlight gets full height + tall Braille curve + KSEI 12M
        draw_cmd_spotlight_card(f, m_rect, state, sel_wl, true);
        if let Some(r_rect) = right_rect {
            let r_chunks = Layout::default()
                .direction(Direction::Vertical)
                .spacing(1)
                .constraints([
                    Constraint::Length(7),
                    Constraint::Length(8),
                    Constraint::Min(9),
                ])
                .split(r_rect);
            draw_cmd_risk_card(f, r_chunks[0], state);
            draw_cmd_macro_card(f, r_chunks[1], state);
            draw_cmd_leaders_card(f, r_chunks[2], state);
        }
    } else if let Some(r_rect) = right_rect {
        // Standard 2-col (100..144)
        let r_constraints = if r_rect.height >= 30 {
            vec![
                Constraint::Min(10),
                Constraint::Length(6),
                Constraint::Length(7),
                Constraint::Length(8),
            ]
        } else {
            vec![
                Constraint::Min(9),
                Constraint::Length(6),
                Constraint::Length(7),
            ]
        };
        let r_chunks = Layout::default()
            .direction(Direction::Vertical)
            .spacing(1)
            .constraints(r_constraints)
            .split(r_rect);
        draw_cmd_spotlight_card(f, r_chunks[0], state, sel_wl, false);
        draw_cmd_risk_card(f, r_chunks[1], state);
        draw_cmd_macro_card(f, r_chunks[2], state);
        if r_chunks.len() > 3 {
            draw_cmd_leaders_card(f, r_chunks[3], state);
        }
    }
}

fn draw_scan(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let as_of = state.snapshot_meta.data_as_of.as_deref().unwrap_or("N/A");
    let compact = area.width < 84;
    let wide = area.width >= 145;

    let (tbl_rect, right_rect) = if compact {
        (area, None)
    } else {
        let body = Layout::default()
            .direction(Direction::Horizontal)
            .spacing(1)
            .constraints([Constraint::Percentage(60), Constraint::Percentage(40)])
            .split(area);
        (body[0], Some(body[1]))
    };

    match state.scan_mode {
        ScanMode::PitResearch => {
            let filtered = state.filtered_screener_rows();
            let universe = if state.screener_in_idx500 { "IDX500" } else { "ALL IDX" };
            let f_tag = if state.filter_query.is_empty() {
                String::new()
            } else {
                format!(" /{}", state.filter_query)
            };
            let title = format!(
                "SCAN PIT+RES ({universe}) [{}/{}] · {} · AS-OF {as_of}{f_tag}",
                if filtered.is_empty() { 0 } else { state.selected_idx + 1 },
                filtered.len(),
                state.sort_key.label()
            );
            let tbl_block = t.panel_frame_widget(&title, true);
            let tbl_inner = tbl_block.inner(tbl_rect);
            let vp_rows = tbl_inner.height.saturating_sub(1) as usize;
            let (win_start, win_end) = visible_window(state.selected_idx, filtered.len(), vp_rows);

            let (header, widths): (Row<'_>, Vec<Constraint>) = if compact {
                (
                    Row::new([
                        Cell::from("Ticker"),
                        Cell::from(Line::from("Close").right_aligned()),
                        Cell::from(Line::from("20D%").right_aligned()),
                        Cell::from(Line::from("Rank").right_aligned()),
                        Cell::from("Src"),
                    ])
                    .style(t.table_header()),
                    vec![
                        Constraint::Min(8),
                        Constraint::Length(7),
                        Constraint::Length(8),
                        Constraint::Length(5),
                        Constraint::Length(4),
                    ],
                )
            } else if wide {
                (
                    Row::new([
                        Cell::from("Ticker"),
                        Cell::from(Line::from("Close").right_aligned()),
                        Cell::from(Line::from("20D%").right_aligned()),
                        Cell::from(Line::from("60D%").right_aligned()),
                        Cell::from(Line::from("ADV").right_aligned()),
                        Cell::from(Line::from("Rank").right_aligned()),
                        Cell::from(Line::from("ROE").right_aligned()),
                        Cell::from(Line::from("aZ").right_aligned()),
                        Cell::from("Conf"),
                        Cell::from(Line::from("KSEI3M").right_aligned()),
                        Cell::from("Flags"),
                        Cell::from("Src"),
                    ])
                    .style(t.table_header()),
                    vec![
                        Constraint::Length(7),
                        Constraint::Length(7),
                        Constraint::Length(8),
                        Constraint::Length(8),
                        Constraint::Length(5),
                        Constraint::Length(5),
                        Constraint::Length(6),
                        Constraint::Length(5),
                        Constraint::Length(5),
                        Constraint::Length(8),
                        Constraint::Min(6),
                        Constraint::Length(4),
                    ],
                )
            } else {
                (
                    Row::new([
                        Cell::from("Ticker"),
                        Cell::from(Line::from("Close").right_aligned()),
                        Cell::from(Line::from("20D%").right_aligned()),
                        Cell::from(Line::from("ADV").right_aligned()),
                        Cell::from(Line::from("Rank").right_aligned()),
                        Cell::from(Line::from("aZ").right_aligned()),
                        Cell::from("Conf"),
                        Cell::from(Line::from("KSEI3M").right_aligned()),
                        Cell::from("Flags"),
                        Cell::from("Src"),
                    ])
                    .style(t.table_header()),
                    vec![
                        Constraint::Length(7),
                        Constraint::Length(7),
                        Constraint::Length(8),
                        Constraint::Length(5),
                        Constraint::Length(5),
                        Constraint::Length(5),
                        Constraint::Length(5),
                        Constraint::Length(8),
                        Constraint::Min(5),
                        Constraint::Length(4),
                    ],
                )
            };

            let rows: Vec<Row<'_>> = filtered[win_start..win_end]
                .iter()
                .enumerate()
                .map(|(off, r)| {
                    let idx = win_start + off;
                    let selected = idx == state.selected_idx;
                    let row_style = if selected {
                        t.row_selected()
                    } else if idx % 2 == 0 {
                        t.row_even()
                    } else {
                        t.row_odd()
                    };
                    let mut flags = Vec::new();
                    if r.ey_quarantined { flags.push("EY!"); }
                    if r.revenue_quarantined { flags.push("REV!"); }
                    if r.currency_switched { flags.push("FX"); }
                    if r.avail_source.as_deref() == Some("statutory_lag") { flags.push("ST"); }
                    let flag_str = if flags.is_empty() { "--".into() } else { flags.join(" ") };
                    let flag_cell = if r.revenue_quarantined || r.ey_quarantined {
                        Cell::from(flag_str).style(t.badge_negative())
                    } else if r.currency_switched {
                        Cell::from(flag_str).style(t.warning())
                    } else {
                        Cell::from(flag_str).style(t.muted())
                    };
                    let is_live = state.live_ticker_set.contains(&r.symbol);
                    let tk_line = Line::from(vec![
                        if selected { Span::styled("▎", t.positive()) } else { Span::raw(" ") },
                        Span::styled(strip_jk(&r.symbol).to_string(), t.header()),
                    ]);
                    let close_cell = Cell::from(Line::from(fmt_idr_int(r.close_idr)).right_aligned()).style(t.label());
                    let r20_cell = signed_pct_cell(r.ret_20d, 100.0, 7, t);
                    let rank_cell = Cell::from(
                        Line::from(r.factor_rank_pct.map(|v| format!("{v:4.1}")).unwrap_or_else(|| "--".into())).right_aligned(),
                    ).style(t.header());
                    let src_cell = if is_live {
                        Cell::from("LIVE").style(t.badge_muted())
                    } else {
                        Cell::from("PIT").style(t.muted())
                    };

                    if compact {
                        Row::new([Cell::from(tk_line), close_cell, r20_cell, rank_cell, src_cell]).style(row_style)
                    } else {
                        let az_cell = match r.alpha_z {
                            Some(v) => Cell::from(Line::from(format!("{v:+.2}")).right_aligned())
                                .style(if v > 0.0 { t.positive() } else { t.label() }),
                            None => Cell::from(Line::from("--").right_aligned()).style(t.muted()),
                        };
                        let conf_cell = match r.confidence_1_5 {
                            Some(c) => Cell::from(Line::from(charts::confidence_pips_spans(c.clamp(0, 5) as u8, 5, t))),
                            None => Cell::from("--").style(t.muted()),
                        };
                        let ksei_cell = signed_pct_cell(r.smart_vs_retail_d3m, 100.0, 7, t);
                        if wide {
                            let r60_cell = signed_pct_cell(r.ret_60d, 100.0, 7, t);
                            let roe_cell = Cell::from(
                                Line::from(r.roe_ann.map(|v| format!("{:.1}%", v * 100.0)).unwrap_or_else(|| "--".into())).right_aligned(),
                            ).style(t.label());
                            Row::new([
                                Cell::from(tk_line),
                                close_cell,
                                r20_cell,
                                r60_cell,
                                Cell::from(Line::from(fmt_adv_compact(r.adv20_idr)).right_aligned()).style(t.label()),
                                rank_cell,
                                roe_cell,
                                az_cell,
                                conf_cell,
                                ksei_cell,
                                flag_cell,
                                src_cell,
                            ]).style(row_style)
                        } else {
                            Row::new([
                                Cell::from(tk_line),
                                close_cell,
                                r20_cell,
                                Cell::from(Line::from(fmt_adv_compact(r.adv20_idr)).right_aligned()).style(t.label()),
                                rank_cell,
                                az_cell,
                                conf_cell,
                                ksei_cell,
                                flag_cell,
                                src_cell,
                            ]).style(row_style)
                        }
                    }
                })
                .collect();

            let table = Table::new(rows, widths)
                .column_spacing(1)
                .header(header)
                .block(tbl_block);
            f.render_widget(table, tbl_rect);

            if let Some(r_rect) = right_rect {
                let r_chunks = Layout::default()
                    .direction(Direction::Vertical)
                    .spacing(1)
                    .constraints([Constraint::Percentage(56), Constraint::Percentage(44)])
                    .split(r_rect);

                let iw = r_chunks[0].width.saturating_sub(2) as usize;
                let mut attr_lines = Vec::new();
                if let Some(sel) = filtered.get(state.selected_idx).copied() {
                    let mut hdr = split_ticker_spans(&sel.symbol, t);
                    hdr.push(Span::raw("  "));
                    hdr.push(Span::styled(" RESEARCH ONLY ", t.provenance_research()));
                    attr_lines.push(Line::from(hdr));
                    attr_lines.push(Line::from(vec![
                        Span::styled(short_str(sel.sector.as_deref().unwrap_or("Unclassified"), 22), t.label()),
                        Span::styled(format!(" · Rp {} · ADV {}", fmt_idr_int(sel.close_idr), fmt_adv_compact(sel.adv20_idr)), t.muted()),
                    ]));
                    let mut az_line = vec![
                        Span::styled("aZ ", t.muted()),
                        Span::styled(
                            sel.alpha_z.map(|v| format!("{v:+.3}")).unwrap_or_else(|| "--".into()),
                            if sel.alpha_z.unwrap_or(0.0) > 0.0 { t.positive() } else { t.label() },
                        ),
                        Span::styled("  Conf ", t.muted()),
                    ];
                    az_line.extend(charts::confidence_pips_spans(sel.confidence_1_5.unwrap_or(0).clamp(0, 5) as u8, 5, t));
                    attr_lines.push(Line::from(az_line));

                    attr_lines.push(t.section_divider("FUNDAMENTALS PIT", iw));
                    attr_lines.push(Line::from(Span::styled(
                        format!(
                            "ROE {:>6}  Mgn {:>6}  EY {:>6}",
                            sel.roe_ann.map(|v| format!("{:.1}%", v * 100.0)).unwrap_or_else(|| "--".into()),
                            sel.net_margin.map(|v| format!("{:.1}%", v * 100.0)).unwrap_or_else(|| "--".into()),
                            sel.earnings_yield_pit.map(|v| format!("{:.1}%", v * 100.0)).unwrap_or_else(|| "--".into()),
                        ),
                        t.label(),
                    )));
                    attr_lines.push(Line::from(Span::styled(
                        format!(
                            "D/E {:>6}  OCF/NI {}  60D {}",
                            sel.debt_to_equity.map(|v| format!("{v:.2}")).unwrap_or_else(|| "--".into()),
                            sel.ocf_to_net_income.map(|v| format!("{v:.2}x")).unwrap_or_else(|| "--".into()),
                            sel.ret_60d.map(|v| format!("{:+.1}%", v * 100.0)).unwrap_or_else(|| "--".into()),
                        ),
                        t.label(),
                    )));
                    attr_lines.push(Line::from(Span::styled(
                        format!(
                            "Period {} · Avail {}",
                            sel.period.as_deref().unwrap_or("--"),
                            sel.avail_date.as_deref().unwrap_or("--"),
                        ),
                        t.muted(),
                    )));

                    attr_lines.push(t.section_divider("SHAP TOP DRIVERS", iw));
                    let pairs = parse_driver_pairs(sel.top_drivers.as_deref());
                    if pairs.is_empty() {
                        attr_lines.push(Line::from(Span::styled(
                            "No driver attribution (outside top 100 replay cap)",
                            t.muted(),
                        )));
                    } else {
                        let max_abs = pairs.iter().map(|(_, v)| v.abs()).fold(0.0_f64, f64::max).max(0.01);
                        let lbl_w = iw.saturating_sub(24).clamp(8, 18);
                        let half_w = iw.saturating_sub(lbl_w + 10).div_ceil(2).clamp(3, 12);
                        for (name, val) in pairs.into_iter().take(3) {
                            attr_lines.push(charts::shap_driver_line(&name, val, max_abs, lbl_w, half_w, t));
                        }
                    }
                    attr_lines.push(Line::from(Span::styled(
                        "[o] Locked: replay-only research signal ([m] Live ONNX)",
                        t.warning(),
                    )));
                } else {
                    attr_lines.push(Line::from(Span::styled(
                        "No rows match filter. Press [Esc] to clear or [f] to toggle IDX500/All.",
                        t.muted(),
                    )));
                }

                f.render_widget(
                    Paragraph::new(attr_lines)
                        .block(t.panel_card_widget("ATTRIBUTION & FUNDAMENTALS"))
                        .wrap(Wrap { trim: false }),
                    r_chunks[0],
                );
                charts::render_ksei_bar_chart(f, r_chunks[1], "KSEI 12M FLOW DELTA", &state.scan_ksei_rows, t, false);
            }
        }
        ScanMode::LiveOnnx => {
            let filtered = state.filtered_live_signals();
            let title = format!("SCAN LIVE ONNX SIGNALS [{}/{}]", if filtered.is_empty() { 0 } else { state.selected_idx + 1 }, filtered.len());
            let tbl_block = t.panel_frame_widget(&title, true);
            let tbl_inner = tbl_block.inner(tbl_rect);
            let vp_rows = tbl_inner.height.saturating_sub(1) as usize;
            let (win_start, win_end) = visible_window(state.selected_idx, filtered.len(), vp_rows);

            let header = Row::new([
                Cell::from("Ticker"),
                Cell::from("Sig"),
                Cell::from(Line::from("Price").right_aligned()),
                Cell::from(Line::from("Score").right_aligned()),
                Cell::from(Line::from("P(W)").right_aligned()),
                Cell::from(Line::from("SL").right_aligned()),
                Cell::from(Line::from("TP").right_aligned()),
                Cell::from(Line::from("R:R").right_aligned()),
                Cell::from("Track"),
            ])
            .style(t.table_header());

            let rows: Vec<Row<'_>> = filtered[win_start..win_end]
                .iter()
                .enumerate()
                .map(|(off, s)| {
                    let idx = win_start + off;
                    let selected = idx == state.selected_idx;
                    let row_style = if selected {
                        t.row_selected()
                    } else if idx % 2 == 0 {
                        t.row_even()
                    } else {
                        t.row_odd()
                    };
                    let sig_cell = match s.signal.as_str() {
                        "BUY" => Cell::from(" BUY  ").style(t.positive()),
                        "SELL" => Cell::from(" SELL ").style(t.badge_negative()),
                        other => Cell::from(format!(" {other:<4} ")).style(t.warning()),
                    };
                    let tk_line = Line::from(vec![
                        if selected { Span::styled("▎", t.positive()) } else { Span::raw(" ") },
                        Span::styled(strip_jk(&s.ticker).to_string(), t.header()),
                    ]);
                    Row::new([
                        Cell::from(tk_line),
                        sig_cell,
                        Cell::from(Line::from(fmt_idr_int(s.price_idr)).right_aligned()).style(t.label()),
                        Cell::from(Line::from(format!("{:5.1}%", s.score_pct)).right_aligned()).style(t.header()),
                        Cell::from(Line::from(s.p_profit.map(|v| format!("{:4.1}%", v * 100.0)).unwrap_or_else(|| "--".into())).right_aligned()).style(t.label()),
                        Cell::from(Line::from(fmt_idr_int(s.stop_loss_idr)).right_aligned()).style(t.label()),
                        Cell::from(Line::from(fmt_idr_int(s.take_profit_idr)).right_aligned()).style(t.positive()),
                        Cell::from(Line::from(format!("{:.2}", s.rr_ratio)).right_aligned()).style(t.label()),
                        Cell::from(short_str(&s.track, 8)).style(t.muted()),
                    ])
                    .style(row_style)
                })
                .collect();

            let table = Table::new(
                rows,
                [
                    Constraint::Length(8),
                    Constraint::Length(6),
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
            f.render_widget(table, tbl_rect);

            if let Some(r_rect) = right_rect {
                let r_chunks = Layout::default()
                    .direction(Direction::Vertical)
                    .spacing(1)
                    .constraints([Constraint::Percentage(56), Constraint::Percentage(44)])
                    .split(r_rect);

                let mut attr_lines = Vec::new();
                let mut prob_lines = Vec::new();
                if let Some(sig) = filtered.get(state.selected_idx).copied() {
                    let mut hdr = split_ticker_spans(&sig.ticker, t);
                    hdr.push(Span::raw("  "));
                    hdr.push(Span::styled(
                        format!(" {} ", sig.signal),
                        if sig.signal == "BUY" {
                            t.badge_positive()
                        } else if sig.signal == "SELL" {
                            t.badge_negative()
                        } else {
                            t.provenance_research()
                        },
                    ));
                    attr_lines.push(Line::from(hdr));
                    attr_lines.push(Line::from(vec![
                        Span::styled("Model  : ", t.muted()),
                        Span::styled(sig.model_id.as_deref().unwrap_or("momentum_fallback"), t.header()),
                    ]));
                    attr_lines.push(Line::from(vec![
                        Span::styled("Track  : ", t.muted()),
                        Span::styled(sig.track.clone(), t.label()),
                    ]));
                    attr_lines.push(Line::from(vec![
                        Span::styled("Price  : ", t.muted()),
                        Span::styled(format!("Rp {}", fmt_idr_int(sig.price_idr)), t.header()),
                    ]));
                    attr_lines.push(Line::from(vec![
                        Span::styled("Stop   : ", t.muted()),
                        Span::styled("▼", t.negative_glyph()),
                        Span::styled(format!("Rp {}", fmt_idr_int(sig.stop_loss_idr)), t.label()),
                    ]));
                    attr_lines.push(Line::from(vec![
                        Span::styled("Target : ", t.muted()),
                        Span::styled(format!("▲Rp {}", fmt_idr_int(sig.take_profit_idr)), t.positive()),
                    ]));
                    attr_lines.push(Line::from(vec![
                        Span::styled("R:R    : ", t.muted()),
                        Span::styled(format!("{:.2}x", sig.rr_ratio), t.warning()),
                    ]));
                    attr_lines.push(Line::from(Span::styled(
                        "[o] Open fail-closed order ticket",
                        t.label(),
                    )));

                    if let (Some(pl), Some(pn), Some(pp)) = (sig.p_loss, sig.p_neutral, sig.p_profit) {
                        let bar_w = r_chunks[1].width.saturating_sub(4).clamp(12, 48) as usize;
                        prob_lines.push(Line::from(vec![
                            Span::styled(format!("PROFIT {:4.1}%  ", pp * 100.0), t.positive()),
                            Span::styled(format!("NEUTRAL {:4.1}%  ", pn * 100.0), t.label()),
                            Span::styled(format!("LOSS {:4.1}%", pl * 100.0), t.label()),
                        ]));
                        prob_lines.push(Line::from(charts::stacked_prob_bar_spans(pp, pn, pl, bar_w, t)));
                        prob_lines.push(Line::from(vec![
                            Span::styled("━", Style::default().fg(t.accent)),
                            Span::styled(" Win  ", t.muted()),
                            Span::styled("━", t.track_style()),
                            Span::styled(" Neutral  ", t.muted()),
                            Span::styled("━", t.negative_glyph()),
                            Span::styled(" Loss", t.muted()),
                        ]));
                    } else {
                        prob_lines.push(Line::from(Span::styled(
                            "Momentum fallback (no ONNX model probs)",
                            t.muted(),
                        )));
                    }
                } else {
                    attr_lines.push(Line::from(Span::styled(
                        "No live signals available. Check ihsg_trading.db or press [m] for PIT+Research.",
                        t.muted(),
                    )));
                    prob_lines.push(Line::from(Span::styled(
                        "Press [m] to switch back to PIT+Research",
                        t.muted(),
                    )));
                }
                f.render_widget(
                    Paragraph::new(attr_lines).block(t.panel_card_widget("LIVE SIGNAL DETAILS")).wrap(Wrap { trim: false }),
                    r_chunks[0],
                );
                f.render_widget(
                    Paragraph::new(prob_lines).block(t.panel_card_widget("ONNX DISTRIBUTION")),
                    r_chunks[1],
                );
            }
        }
    }
}

fn draw_inspect(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let compact = area.width < 84;
    let (left_rect, right_rect) = if compact {
        (area, None)
    } else {
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .spacing(1)
            .constraints([Constraint::Percentage(62), Constraint::Percentage(38)])
            .split(area);
        (cols[0], Some(cols[1]))
    };

    let left_chunks = Layout::default()
        .direction(Direction::Vertical)
        .spacing(1)
        .constraints([Constraint::Percentage(62), Constraint::Percentage(38)])
        .split(left_rect);

    let (bars, sma20): (&[folium_domain::OhlcvBar], &[Option<f64>]) = match state.inspect_data {
        Some(ref d) => (&d.ohlcv, &d.sma_20_series),
        None => (&[], &[]),
    };

    let candle_title = format!(
        "INSPECT {} (OHLC+VOL+SMA20) [←/→] Crosshair",
        state.active_ticker
    );
    charts::render_candlestick_chart(f, left_chunks[0], &candle_title, bars, sma20, state.crosshair_idx, t, true);
    charts::render_ksei_bar_chart(f, left_chunks[1], "KSEI 12M FLOW DELTA", &state.ksei_rows, t, false);

    let Some(r_rect) = right_rect else {
        return;
    };

    let right_chunks = Layout::default()
        .direction(Direction::Vertical)
        .spacing(1)
        .constraints([
            Constraint::Length(7),
            Constraint::Length(5),
            Constraint::Min(8),
        ])
        .split(r_rect);

    let fmt_opt = |v: Option<f64>, dec: usize| -> String {
        v.map(|x| format!("{x:.dec$}")).unwrap_or_else(|| "--".into())
    };

    let tech_lines = if let Some(ref d) = state.inspect_data {
        let tc = &d.technicals;
        let rsi_st = match tc.rsi_14 {
            Some(r) if r >= 70.0 => t.warning(),
            Some(r) if r <= 30.0 => t.positive(),
            _ => t.label(),
        };
        vec![
            Line::from(vec![
                Span::styled("RSI(14)  ", t.muted()),
                Span::styled(format!("{:<8}", fmt_opt(tc.rsi_14, 1)), rsi_st),
                Span::styled("Vol20d ", t.muted()),
                Span::styled(tc.vol_20d_ann.map(|v| format!("{v:.1}%")).unwrap_or_else(|| "--".into()), t.label()),
            ]),
            Line::from(vec![
                Span::styled("MACD     ", t.muted()),
                Span::styled(fmt_opt(tc.macd, 2), t.label()),
                Span::styled(" · S ", t.muted()),
                Span::styled(fmt_opt(tc.macd_signal, 2), t.label()),
                Span::styled(" · H ", t.muted()),
                Span::styled(
                    fmt_opt(tc.macd_hist, 2),
                    if tc.macd_hist.unwrap_or(0.0) >= 0.0 { t.positive() } else { t.label() },
                ),
            ]),
            Line::from(vec![
                Span::styled("SMA 5/20 ", t.muted()),
                Span::styled(format!("{} / {}", fmt_opt(tc.sma_5, 0), fmt_opt(tc.sma_20, 0)), t.warning()),
            ]),
            Line::from(vec![
                Span::styled("ATR(14)  ", t.muted()),
                Span::styled(fmt_opt(tc.atr_14, 1), t.label()),
                Span::styled("  BB ", t.muted()),
                Span::styled(format!("{}..{}", fmt_opt(tc.bb_lower, 0), fmt_opt(tc.bb_upper, 0)), t.label()),
            ]),
        ]
    } else {
        vec![Line::from(Span::styled(
            "No local OHLCV technicals. Press [/] for a live symbol or [r] to refresh.",
            t.muted(),
        ))]
    };
    f.render_widget(
        Paragraph::new(tech_lines).block(t.panel_card_widget("TECHNICALS")).wrap(Wrap { trim: false }),
        right_chunks[0],
    );

    // Single-row stacked ONNX probability distribution
    let onnx_lines = if let Some(ref d) = state.inspect_data {
        if let Some(p) = d.ml_probs {
            let (pl, pn, pp) = (p[0] as f64, p[1] as f64, p[2] as f64);
            let bar_w = right_chunks[1].width.saturating_sub(4).clamp(12, 48) as usize;
            vec![
                Line::from(vec![
                    Span::styled(format!("PROFIT {:4.1}%  ", pp * 100.0), t.positive()),
                    Span::styled(format!("NEUT {:4.1}%  ", pn * 100.0), t.label()),
                    Span::styled(format!("LOSS {:4.1}%", pl * 100.0), t.label()),
                ]),
                Line::from(charts::stacked_prob_bar_spans(pp, pn, pl, bar_w, t)),
                Line::from(Span::styled(
                    format!("Model: {}", d.ml_model_id.as_deref().unwrap_or("production")),
                    t.muted(),
                )),
            ]
        } else {
            vec![Line::from(Span::styled(
                "No ONNX probabilities (need >=60 local bars). Press [/] for live symbol.",
                t.muted(),
            ))]
        }
    } else {
        vec![Line::from(Span::styled(
            "No ONNX data. Press [r] to refresh or [/] for live symbol.",
            t.muted(),
        ))]
    };
    f.render_widget(
        Paragraph::new(onnx_lines).block(t.panel_card_widget("ONNX DISTRIBUTION")),
        right_chunks[1],
    );

    // Research SHAP Drivers & PIT Valuation
    let pit_row = state.screener_rows.iter().find(|r| r.symbol == state.active_ticker);
    let iw = right_chunks[2].width.saturating_sub(2) as usize;
    let mut ev_lines = Vec::new();
    if let Some(ref d) = state.inspect_data {
        if let Some(ref rs) = d.research_signal {
            ev_lines.push(Line::from(vec![
                Span::styled(format!(" {} ", rs.model_id), t.provenance_research()),
                Span::styled(format!("  {}", rs.date), t.muted()),
            ]));
            let mut az_line = vec![
                Span::styled("aZ ", t.muted()),
                Span::styled(
                    rs.alpha_z.map(|v| format!("{v:+.3}")).unwrap_or_else(|| "--".into()),
                    if rs.alpha_z.unwrap_or(0.0) > 0.0 { t.positive() } else { t.label() },
                ),
                Span::styled("  Conf ", t.muted()),
            ];
            az_line.extend(charts::confidence_pips_spans(rs.confidence_1_5.unwrap_or(0).clamp(0, 5) as u8, 5, t));
            ev_lines.push(Line::from(az_line));

            let pairs = parse_driver_pairs(rs.top_drivers.as_deref());
            if !pairs.is_empty() {
                let max_abs = pairs.iter().map(|(_, v)| v.abs()).fold(0.0_f64, f64::max).max(0.01);
                let lbl_w = iw.saturating_sub(24).clamp(8, 18);
                let half_w = iw.saturating_sub(lbl_w + 10).div_ceil(2).clamp(3, 12);
                for (name, val) in pairs.into_iter().take(3) {
                    ev_lines.push(charts::shap_driver_line(&name, val, max_abs, lbl_w, half_w, t));
                }
            }
        } else {
            ev_lines.push(Line::from(Span::styled(
                "Research: outside snapshot replay cap (press [2] SCAN)",
                t.muted(),
            )));
        }

        ev_lines.push(t.section_divider("PIT VALUATION", iw));
        if let Some(ref fd) = d.fundamentals {
            ev_lines.push(Line::from(Span::styled(
                format!("Sector: {}", fd.sector.as_deref().unwrap_or("Unclassified")),
                t.label(),
            )));
            ev_lines.push(Line::from(Span::styled(
                format!(
                    "P/E {} · P/B {} · ROE {} · DER {}",
                    fd.pe.map(|v| format!("{v:.1}x")).unwrap_or_else(|| "--".into()),
                    fd.pb.map(|v| format!("{v:.1}x")).unwrap_or_else(|| "--".into()),
                    fd.roe.map(|v| format!("{:.1}%", v * 100.0)).unwrap_or_else(|| "--".into()),
                    fd.der.map(|v| format!("{v:.2}")).unwrap_or_else(|| "--".into()),
                ),
                t.label(),
            )));
        } else if let Some(r) = pit_row {
            let mut flags = Vec::new();
            if r.ey_quarantined { flags.push("EY!"); }
            if r.revenue_quarantined { flags.push("REV!"); }
            if r.currency_switched { flags.push("FX"); }
            if r.avail_source.as_deref() == Some("statutory_lag") { flags.push("ST"); }
            ev_lines.push(Line::from(Span::styled(
                format!("Sector {} · ADV {}", short_str(r.sector.as_deref().unwrap_or("Unclassified"), 22), fmt_adv_compact(r.adv20_idr)),
                t.label(),
            )));
            ev_lines.push(Line::from(Span::styled(
                format!(
                    "Rank {} · ROE {} · Mgn {}",
                    r.factor_rank_pct.map(|v| format!("{v:.1}")).unwrap_or_else(|| "--".into()),
                    r.roe_ann.map(|v| format!("{:.1}%", v * 100.0)).unwrap_or_else(|| "--".into()),
                    r.net_margin.map(|v| format!("{:.1}%", v * 100.0)).unwrap_or_else(|| "--".into()),
                ),
                t.label(),
            )));
            ev_lines.push(Line::from(Span::styled(
                format!(
                    "EY {} · D/E {} · Flags: {}",
                    r.earnings_yield_pit.map(|v| format!("{:.1}%", v * 100.0)).unwrap_or_else(|| "--".into()),
                    r.debt_to_equity.map(|v| format!("{v:.2}")).unwrap_or_else(|| "--".into()),
                    if flags.is_empty() { "clean".into() } else { flags.join(" ") },
                ),
                if r.ey_quarantined || r.revenue_quarantined { t.warning() } else { t.label() },
            )));
        } else {
            ev_lines.push(Line::from(Span::styled(
                "No local or PIT fundamentals stored for ticker.",
                t.muted(),
            )));
        }
    } else if let Some(r) = pit_row {
        ev_lines.push(Line::from(Span::styled(
            format!("PIT-only snapshot: {} (press [2] SCAN or [/] for live symbol)", r.symbol),
            t.muted(),
        )));
    } else {
        ev_lines.push(Line::from(Span::styled(
            "Symbol not cached. Press [/] to jump to another ticker.",
            t.muted(),
        )));
    }

    f.render_widget(
        Paragraph::new(ev_lines)
            .block(t.panel_card_widget("RESEARCH DRIVERS & PIT VALUATION"))
            .wrap(Wrap { trim: false }),
        right_chunks[2],
    );
}

fn draw_portfolio(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let Some(ref sum) = state.portfolio else {
        f.render_widget(
            Paragraph::new(" Portfolio summary unavailable. Check folium_state.db.")
                .style(t.header())
                .block(t.panel_frame_widget("PORTFOLIO", true)),
            area,
        );
        return;
    };

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .spacing(1)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(9),
            Constraint::Length(8),
        ])
        .split(area);

    let dd_spans = if sum.drawdown_pct.abs() < 0.005 {
        vec![Span::styled(format!("{:.2}%", sum.drawdown_pct), t.label())]
    } else {
        vec![
            Span::styled("▼", t.negative_glyph()),
            Span::styled(format!("{:.2}%", sum.drawdown_pct), t.label()),
        ]
    };
    let mut kpi_line = vec![
        Span::styled("NAV ", t.muted()),
        Span::styled(format!("{:<11}", fmt_idr_compact(sum.nav_idr)), t.header()),
        Span::styled(" · Cash ", t.muted()),
        Span::styled(format!("{:<11}", fmt_idr_compact(sum.cash_idr)), t.label()),
        Span::styled(" · Mkt ", t.muted()),
        Span::styled(format!("{:<10}", fmt_idr_compact(sum.market_value_idr)), t.label()),
        Span::styled(" · Ret ", t.muted()),
    ];
    kpi_line.extend(signed_pct_spans(Some(sum.total_return_pct), 1.0, 2, false, t));
    kpi_line.push(Span::styled(" · DD ", t.muted()));
    kpi_line.extend(dd_spans);
    kpi_line.push(Span::styled(" · ", t.track_style()));
    kpi_line.push(Span::styled(" e ", t.keycap()));
    kpi_line.push(Span::styled(" Export CSV", t.muted()));

    f.render_widget(
        Paragraph::new(vec![
            Line::from(kpi_line),
            Line::from(vec![
                Span::styled("Realized ", t.muted()),
                Span::styled(fmt_idr_compact(sum.realized_pnl_idr), t.label()),
                Span::styled(" · Unrealized ", t.muted()),
                Span::styled(fmt_idr_compact(sum.unrealized_pnl_idr), t.label()),
                Span::styled(" · Initial ", t.muted()),
                Span::styled(fmt_idr_compact(sum.initial_cash_idr), t.label()),
                Span::styled(" · Mode ", t.muted()),
                Span::styled(sum.mode.clone(), t.header()),
            ]),
        ])
        .block(t.panel_card_widget("PORTFOLIO LEDGER")),
        chunks[0],
    );

    let compact = area.width < 84;
    let (left_rect, right_rect) = if compact {
        (chunks[1], None)
    } else {
        let mid = Layout::default()
            .direction(Direction::Horizontal)
            .spacing(1)
            .constraints([Constraint::Percentage(58), Constraint::Percentage(42)])
            .split(chunks[1]);
        (mid[0], Some(mid[1]))
    };

    if sum.positions.is_empty() {
        if state.live_signals.is_empty() {
            let empty = vec![
                Line::from(""),
                Line::from(Span::styled("No open positions (100% RDN Cash).", t.header())),
                Line::from(Span::styled(
                    "Press [o] to preview an IDX paper order or [2] SCAN to inspect live signals.",
                    t.muted(),
                )),
            ];
            f.render_widget(
                Paragraph::new(empty)
                    .block(t.panel_frame_widget("HOLDINGS [0]", true))
                    .wrap(Wrap { trim: false }),
                left_rect,
            );
        } else {
            let title = format!(
                "100% CASH · LIVE ONNX CANDIDATES [{}/{}]",
                state.portfolio_cand_idx + 1,
                state.live_signals.len()
            );
            let tbl_block = t.panel_frame_widget(&title, true);
            let inner = tbl_block.inner(left_rect);
            let vp = inner.height.saturating_sub(1) as usize;
            let (ws, we) = visible_window(state.portfolio_cand_idx, state.live_signals.len(), vp);

            let hdr = Row::new([
                Cell::from("Ticker"),
                Cell::from("Sig"),
                Cell::from(Line::from("Price").right_aligned()),
                Cell::from(Line::from("Score").right_aligned()),
                Cell::from(Line::from("P(W)").right_aligned()),
                Cell::from(Line::from("R:R").right_aligned()),
                Cell::from("Act"),
            ])
            .style(t.table_header());

            let rows: Vec<Row<'_>> = state.live_signals[ws..we]
                .iter()
                .enumerate()
                .map(|(off, s)| {
                    let idx = ws + off;
                    let selected = idx == state.portfolio_cand_idx;
                    let row_style = if selected {
                        t.row_selected()
                    } else if idx % 2 == 0 {
                        t.row_even()
                    } else {
                        t.row_odd()
                    };
                    let sig_cell = match s.signal.as_str() {
                        "BUY" => Cell::from(" BUY  ").style(t.positive()),
                        "SELL" => Cell::from(" SELL ").style(t.badge_negative()),
                        other => Cell::from(format!(" {other:<4} ")).style(t.warning()),
                    };
                    let tk = Line::from(vec![
                        if selected { Span::styled("▎", t.positive()) } else { Span::raw(" ") },
                        Span::styled(strip_jk(&s.ticker).to_string(), t.header()),
                    ]);
                    Row::new([
                        Cell::from(tk),
                        sig_cell,
                        Cell::from(Line::from(fmt_idr_int(s.price_idr)).right_aligned()).style(t.label()),
                        Cell::from(Line::from(format!("{:5.1}%", s.score_pct)).right_aligned()).style(t.header()),
                        Cell::from(Line::from(s.p_profit.map(|v| format!("{:4.1}%", v * 100.0)).unwrap_or_else(|| "--".into())).right_aligned()).style(t.label()),
                        Cell::from(Line::from(format!("{:.2}", s.rr_ratio)).right_aligned()).style(t.label()),
                        Cell::from(if selected { "[o]" } else { " " }).style(t.muted()),
                    ])
                    .style(row_style)
                })
                .collect();

            let tbl = Table::new(
                rows,
                [
                    Constraint::Length(8),
                    Constraint::Length(6),
                    Constraint::Length(8),
                    Constraint::Length(6),
                    Constraint::Length(6),
                    Constraint::Length(5),
                    Constraint::Min(4),
                ],
            )
            .column_spacing(1)
            .header(hdr)
            .block(tbl_block);
            f.render_widget(tbl, left_rect);
        }
    } else {
        let header = Row::new([
            Cell::from("Ticker"),
            Cell::from(Line::from("Lots").right_aligned()),
            Cell::from(Line::from("Avg").right_aligned()),
            Cell::from(Line::from("Last").right_aligned()),
            Cell::from(Line::from("Mkt Val").right_aligned()),
            Cell::from(Line::from("Unreal%").right_aligned()),
            Cell::from(Line::from("Wt%").right_aligned()),
            Cell::from("Sector"),
        ])
        .style(t.table_header());
        let rows: Vec<Row<'_>> = sum
            .positions
            .iter()
            .enumerate()
            .map(|(idx, p)| {
                Row::new([
                    Cell::from(strip_jk(&p.ticker).to_string()).style(t.header()),
                    Cell::from(Line::from(format!("{}", p.lots)).right_aligned()).style(t.label()),
                    Cell::from(Line::from(fmt_idr_int(p.avg_price_idr)).right_aligned()).style(t.label()),
                    Cell::from(Line::from(fmt_idr_int(p.last_price_idr)).right_aligned()).style(t.label()),
                    Cell::from(Line::from(fmt_idr_compact(p.market_value_idr)).right_aligned()).style(t.label()),
                    signed_pct_cell(Some(p.unrealized_pnl_pct), 1.0, 7, t),
                    Cell::from(Line::from(format!("{:.1}%", p.weight_pct)).right_aligned()).style(t.label()),
                    Cell::from(short_str(&p.sector, 14)).style(t.muted()),
                ])
                .style(if idx % 2 == 0 { t.row_even() } else { t.row_odd() })
            })
            .collect();
        let hold_title = format!("HOLDINGS [{}]", sum.positions.len());
        let tbl = Table::new(
            rows,
            [
                Constraint::Length(7),
                Constraint::Length(5),
                Constraint::Length(8),
                Constraint::Length(8),
                Constraint::Length(11),
                Constraint::Length(8),
                Constraint::Length(6),
                Constraint::Min(8),
            ],
        )
        .column_spacing(1)
        .header(header)
        .block(t.panel_frame_widget(&hold_title, true));
        f.render_widget(tbl, left_rect);
    }

    if let Some(r_rect) = right_rect {
        let max_sec_pct = (state.app.config.risk.max_sector_pct * 100.0).max(1.0);
        let max_pos_pct = state.app.config.risk.max_position_pct * 100.0;
        let mut by_sector: BTreeMap<String, f64> = BTreeMap::new();
        for p in &sum.positions {
            *by_sector.entry(p.sector.clone()).or_insert(0.0) += p.weight_pct;
        }
        let rs = &state.risk_status;
        let iw = r_rect.width.saturating_sub(2) as usize;
        let gauge_w = iw.saturating_sub(22).clamp(6, 16);

        let mut ks_line = vec![Span::styled("Kill-Switch ", t.muted())];
        if rs.kill_switch_active {
            ks_line.push(Span::styled(" LOCKED ", t.badge_negative()));
        } else {
            ks_line.extend(t.armed_badge_spans());
        }
        ks_line.push(Span::styled("  ", t.muted()));
        ks_line.push(Span::styled(" K ", t.keycap()));
        let mut sec_lines = vec![Line::from(ks_line)];

        let dd_lim = rs.max_drawdown_stop.abs().max(0.01);
        let dd_util = (rs.drawdown_pct.abs() / dd_lim) * 100.0;
        let dd_st = if dd_util >= 80.0 {
            t.negative_glyph()
        } else if dd_util >= 50.0 {
            t.warning()
        } else {
            t.positive()
        };
        let mut dd_line = vec![
            Span::styled("Drawdown    ", t.muted()),
            Span::styled(format!("{:+5.1}%/-{:.0}% ", rs.drawdown_pct, dd_lim), t.label()),
        ];
        dd_line.extend(charts::gauge_bar_spans(dd_util, gauge_w, dd_st, t.track_style()));
        sec_lines.push(Line::from(dd_line));

        let dl_lim = rs.daily_loss_limit.abs().max(0.01);
        let dl_util = (rs.daily_pnl_pct.min(0.0).abs() / dl_lim) * 100.0;
        let dl_st = if dl_util >= 80.0 {
            t.negative_glyph()
        } else if dl_util >= 50.0 {
            t.warning()
        } else {
            t.positive()
        };
        let mut dl_line = vec![
            Span::styled("Daily PnL   ", t.muted()),
            Span::styled(format!("{:+5.1}%/-{:.0}% ", rs.daily_pnl_pct, dl_lim), t.label()),
        ];
        dl_line.extend(charts::gauge_bar_spans(dl_util, gauge_w, dl_st, t.track_style()));
        sec_lines.push(Line::from(dl_line));

        sec_lines.push(t.section_divider(&format!("SECTOR EXPOSURE (CAP {:.0}%)", max_sec_pct), iw));
        if by_sector.is_empty() {
            sec_lines.push(Line::from(Span::styled("100% RDN Cash · 0% sector risk", t.muted())));
        } else {
            for (sec, wt) in by_sector.into_iter().take(4) {
                let util = (wt / max_sec_pct) * 100.0;
                let bar_st = if util >= 100.0 {
                    t.negative_glyph()
                } else if util >= 80.0 {
                    t.warning()
                } else {
                    t.positive()
                };
                let mut line = vec![
                    Span::styled(format!("{:<11} ", short_str(&sec, 11)), t.label()),
                    Span::styled(format!("{wt:>4.1}% "), t.header()),
                ];
                line.extend(charts::gauge_bar_spans(util, gauge_w, bar_st, t.track_style()));
                sec_lines.push(Line::from(line));
            }
        }

        sec_lines.push(t.section_divider("ACCOUNT GUARDRAILS & IDX FEES", iw));
        sec_lines.push(Line::from(Span::styled(
            format!("Max Pos {max_pos_pct:.0}% · Max Sec {max_sec_pct:.0}% · DD Stop -{dd_lim:.0}%"),
            t.label(),
        )));
        sec_lines.push(Line::from(Span::styled(
            format!(
                "Buy {:.2}% · Sell {:.2}% · Tax {:.2}% · BEI {:.3}%",
                state.app.config.commission_buy_pct * 100.0,
                state.app.config.commission_sell_pct * 100.0,
                state.app.config.sell_tax_pct * 100.0,
                state.app.config.bei_levy_pct * 100.0
            ),
            t.muted(),
        )));

        f.render_widget(
            Paragraph::new(sec_lines).block(t.panel_card_widget("RISK & ACCOUNT GUARDRAILS")),
            r_rect,
        );
    }

    if state.recent_fills.is_empty() {
        let empty_fills = vec![
            Line::from(""),
            Line::from(Span::styled(
                "No executed fills yet. Select a candidate above and press [o] to preview an order.",
                t.muted(),
            )),
        ];
        f.render_widget(
            Paragraph::new(empty_fills).block(t.panel_card_widget("RECENT FILLS [0]")),
            chunks[2],
        );
    } else {
        let fill_title = format!("RECENT FILLS [{}]", state.recent_fills.len());
        let fill_block = t.panel_card_widget(&fill_title);
        let fill_inner = fill_block.inner(chunks[2]);
        let max_fills = fill_inner.height.saturating_sub(1) as usize;
        let fill_header = Row::new([
            Cell::from("Time"),
            Cell::from("Ticker"),
            Cell::from("Side"),
            Cell::from(Line::from("Shares").right_aligned()),
            Cell::from(Line::from("Exec Price").right_aligned()),
            Cell::from(Line::from("Fees").right_aligned()),
        ])
        .style(t.table_header());
        let fill_rows: Vec<Row<'_>> = state
            .recent_fills
            .iter()
            .take(max_fills)
            .enumerate()
            .map(|(idx, fl)| {
                let side_cell = if fl.side == Side::Buy {
                    Cell::from("BUY").style(t.positive())
                } else {
                    Cell::from(" SELL ").style(t.badge_negative())
                };
                let fees = sen_to_idr(fl.commission_sen + fl.tax_sen + fl.levy_sen);
                Row::new([
                    Cell::from(fl.executed_at.chars().take(19).collect::<String>().replace('T', " ")).style(t.muted()),
                    Cell::from(strip_jk(&fl.ticker).to_string()).style(t.header()),
                    side_cell,
                    Cell::from(Line::from(fmt_idr_int(fl.quantity_shares as f64)).right_aligned()).style(t.label()),
                    Cell::from(Line::from(format!("Rp {}", fmt_idr_int(sen_to_idr(fl.execution_price_sen)))).right_aligned()).style(t.label()),
                    Cell::from(Line::from(format!("Rp {}", fmt_idr_int(fees))).right_aligned()).style(t.muted()),
                ])
                .style(if idx % 2 == 0 { t.row_even() } else { t.row_odd() })
            })
            .collect();
        let fill_tbl = Table::new(
            fill_rows,
            [
                Constraint::Length(19),
                Constraint::Length(8),
                Constraint::Length(6),
                Constraint::Length(10),
                Constraint::Length(13),
                Constraint::Min(12),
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
    let arena_h = if area.height >= 40 { 9 } else { 7 };
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .spacing(1)
        .constraints([
            Constraint::Length(arena_h),
            Constraint::Min(9),
            Constraint::Length(8),
        ])
        .split(area);

    let arena_hdr = Row::new([
        Cell::from("Strategy"),
        Cell::from("Track"),
        Cell::from("Status"),
        Cell::from(Line::from("Return").right_aligned()),
        Cell::from(Line::from("CAGR").right_aligned()),
        Cell::from(Line::from("Sharpe").right_aligned()),
        Cell::from(Line::from("MaxDD").right_aligned()),
        Cell::from(Line::from("Win%").right_aligned()),
        Cell::from(Line::from("Trades").right_aligned()),
    ])
    .style(t.table_header());

    let arena_rows: Vec<Row<'_>> = state
        .arena_entries
        .iter()
        .enumerate()
        .map(|(idx, a)| {
            let selected = idx == state.arena_selected_idx;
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
            let dd_cell = if a.max_drawdown_pct.abs() < 0.005 {
                Cell::from(Line::from(format!("{:.2}%", a.max_drawdown_pct)).right_aligned()).style(t.label())
            } else {
                Cell::from(
                    Line::from(vec![
                        Span::styled("▼", t.negative_glyph()),
                        Span::styled(format!("{:.2}%", a.max_drawdown_pct), t.label()),
                    ])
                    .right_aligned(),
                )
            };
            let lbl_line = Line::from(vec![
                if selected { Span::styled("▎", t.positive()) } else { Span::raw(" ") },
                Span::styled(short_str(&a.label, 31), t.header()),
            ]);
            Row::new([
                Cell::from(lbl_line),
                Cell::from(a.track.to_uppercase()).style(track_st),
                Cell::from(if a.available { "READY" } else { "N/A" }).style(if a.available { t.label() } else { t.muted() }),
                signed_pct_cell(Some(a.total_return_pct), 1.0, 8, t),
                Cell::from(Line::from(format!("{:+.2}%", a.cagr_pct)).right_aligned()).style(t.label()),
                Cell::from(Line::from(format!("{:.2}", a.sharpe)).right_aligned()).style(t.label()),
                dd_cell,
                Cell::from(Line::from(format!("{:.1}%", a.win_rate)).right_aligned()).style(t.label()),
                Cell::from(Line::from(fmt_idr_int(a.n_trades as f64)).right_aligned()).style(t.muted()),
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
            Constraint::Length(9),
            Constraint::Length(8),
            Constraint::Length(6),
            Constraint::Length(9),
            Constraint::Length(6),
            Constraint::Min(7),
        ],
    )
    .column_spacing(1)
    .header(arena_hdr)
    .block(t.panel_frame_widget("WALK-FORWARD ARENA", true));
    f.render_widget(arena_tbl, chunks[0]);

    if let Some(ref rep) = state.backtest_report {
        let m = &rep.metrics;
        let chart_title = format!(
            "EQUITY vs BENCHMARK ({}) · Ret {:+.2}% · Sharpe {:.2} · MaxDD {:.2}% · Trades {}",
            rep.strategy.to_uppercase(),
            m.total_return_pct,
            m.sharpe_ratio,
            m.max_drawdown_pct,
            fmt_idr_int(m.n_trades as f64)
        );
        charts::render_equity_drawdown_chart(f, chunks[1], &chart_title, &rep.equity_curve, &rep.benchmark_curve, t, false);
    } else {
        f.render_widget(
            Paragraph::new(" No backtest curve loaded. Press [r] to run selected strategy.")
                .style(t.muted())
                .block(t.panel_card_widget("EQUITY & DRAWDOWN")),
            chunks[1],
        );
    }

    let wide_bt = area.width >= 135;
    let (folds_rect, info_rect) = if wide_bt {
        let b = Layout::default()
            .direction(Direction::Horizontal)
            .spacing(1)
            .constraints([Constraint::Percentage(60), Constraint::Percentage(40)])
            .split(chunks[2]);
        (b[0], Some(b[1]))
    } else {
        (chunks[2], None)
    };

    if let Some(ref rep) = state.backtest_report {
        let fold_hdr = Row::new([
            Cell::from("Fold"),
            Cell::from("Start"),
            Cell::from("End"),
            Cell::from(Line::from("Bars").right_aligned()),
            Cell::from(Line::from("Return").right_aligned()),
            Cell::from(Line::from("MaxDD").right_aligned()),
            Cell::from(Line::from("Sharpe").right_aligned()),
            Cell::from(Line::from("Trades").right_aligned()),
            Cell::from(Line::from("Win%").right_aligned()),
        ])
        .style(t.table_header());
        let fold_rows: Vec<Row<'_>> = rep
            .folds
            .iter()
            .enumerate()
            .map(|(idx, fl)| {
                let dd_cell = if fl.max_drawdown_pct.abs() < 0.005 {
                    Cell::from(Line::from(format!("{:.2}%", fl.max_drawdown_pct)).right_aligned()).style(t.label())
                } else {
                    Cell::from(
                        Line::from(vec![
                            Span::styled("▼", t.negative_glyph()),
                            Span::styled(format!("{:.2}%", fl.max_drawdown_pct), t.label()),
                        ])
                        .right_aligned(),
                    )
                };
                Row::new([
                    Cell::from(format!("Fold {}", fl.fold_id)).style(t.header()),
                    Cell::from(fl.start_date.clone()).style(t.label()),
                    Cell::from(fl.end_date.clone()).style(t.label()),
                    Cell::from(Line::from(format!("{}", fl.n_bars)).right_aligned()).style(t.muted()),
                    signed_pct_cell(Some(fl.total_return_pct), 1.0, 8, t),
                    dd_cell,
                    Cell::from(Line::from(format!("{:.2}", fl.sharpe)).right_aligned()).style(t.label()),
                    Cell::from(Line::from(format!("{}", fl.n_trades)).right_aligned()).style(t.label()),
                    Cell::from(Line::from(format!("{:.1}%", fl.win_rate)).right_aligned()).style(t.label()),
                ])
                .style(if idx % 2 == 0 { t.row_even() } else { t.row_odd() })
            })
            .collect();
        let fold_tbl = Table::new(
            fold_rows,
            [
                Constraint::Length(7),
                Constraint::Length(11),
                Constraint::Length(11),
                Constraint::Length(5),
                Constraint::Length(9),
                Constraint::Length(9),
                Constraint::Length(7),
                Constraint::Length(7),
                Constraint::Min(6),
            ],
        )
        .column_spacing(1)
        .header(fold_hdr)
        .block(t.panel_card_widget("WALK-FORWARD FOLDS"));
        f.render_widget(fold_tbl, folds_rect);
    } else {
        f.render_widget(
            Paragraph::new(" No walk-forward folds yet. Press [r] to run selected strategy.")
                .style(t.muted())
                .block(t.panel_card_widget("WALK-FORWARD FOLDS")),
            folds_rect,
        );
    }

    if let Some(i_rect) = info_rect {
        let mut lines = Vec::new();
        if let Some(sel) = state.arena_entries.get(state.arena_selected_idx) {
            lines.push(Line::from(vec![
                Span::styled(sel.label.clone(), t.header()),
                Span::raw("  "),
                Span::styled(
                    format!(" {} ", sel.track.to_uppercase()),
                    if sel.track == "research" { t.provenance_research() } else { t.badge_muted() },
                ),
            ]));
            lines.push(Line::from(Span::styled(
                format!(
                    "Sortino {:.2} · Profit Factor {:.2} · Trades {}",
                    sel.sortino,
                    sel.profit_factor,
                    fmt_idr_int(sel.n_trades as f64)
                ),
                t.label(),
            )));
            let note_txt = if sel.notes.is_empty() {
                if sel.n_trades == 0 {
                    "No overlapping price bars or signals triggered.".to_string()
                } else {
                    "Press [r] to replay or [e] to export Spotify Dark HTML report.".to_string()
                }
            } else {
                sel.notes.replace('—', "-")
            };
            lines.push(Line::from(Span::styled(note_txt, t.muted())));
        } else {
            lines.push(Line::from(Span::styled(
                "Press [r] to run arena strategies.",
                t.muted(),
            )));
        }
        f.render_widget(
            Paragraph::new(lines)
                .block(t.panel_card_widget("STRATEGY BREAKDOWN"))
                .wrap(Wrap { trim: false }),
            i_rect,
        );
    }
}

fn draw_system(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let wide = area.width >= 145;
    let left_pct = if wide { 52 } else { 58 };
    let right_pct = 100 - left_pct;

    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .spacing(1)
        .constraints([
            Constraint::Percentage(left_pct),
            Constraint::Percentage(right_pct),
        ])
        .split(area);

    let left_chunks = Layout::default()
        .direction(Direction::Vertical)
        .spacing(1)
        .constraints([Constraint::Length(9), Constraint::Min(8)])
        .split(cols[0]);

    let right_chunks = Layout::default()
        .direction(Direction::Vertical)
        .spacing(1)
        .constraints([Constraint::Min(11), Constraint::Min(10)])
        .split(cols[1]);

    // Left Top: Model Registry
    let reg_title = format!(
        "MODEL REGISTRY [{}/{}]",
        if state.models.is_empty() { 0 } else { state.system_selected_idx + 1 },
        state.models.len()
    );
    let reg_block = t.panel_frame_widget(&reg_title, true);
    let reg_inner = reg_block.inner(left_chunks[0]);
    let vp_models = reg_inner.height.saturating_sub(1) as usize;
    let (m_start, m_end) = visible_window(state.system_selected_idx, state.models.len(), vp_models);

    let header = Row::new([
        Cell::from("Version ID"),
        Cell::from("Type"),
        Cell::from("Track"),
        Cell::from("Stage"),
        Cell::from(Line::from("Op").right_aligned()),
        Cell::from(Line::from("AUC").right_aligned()),
        Cell::from(Line::from("F1").right_aligned()),
    ])
    .style(t.table_header());
    let rows: Vec<Row<'_>> = state.models[m_start..m_end]
        .iter()
        .enumerate()
        .map(|(off, m)| {
            let idx = m_start + off;
            let selected = idx == state.system_selected_idx;
            let row_style = if selected {
                t.row_selected()
            } else if idx % 2 == 0 {
                t.row_even()
            } else {
                t.row_odd()
            };
            let track_st = if m.track == ModelTrack::Production { t.label() } else { t.warning() };
            let stage_st = match m.stage.as_str() {
                "production" => t.positive(),
                "archived" | "rejected" => t.muted(),
                _ => t.warning(),
            };
            let vid = Line::from(vec![
                if selected { Span::styled("▎", t.positive()) } else { Span::raw(" ") },
                Span::styled(short_str(&m.version_id, 24), t.header()),
            ]);
            Row::new([
                Cell::from(vid),
                Cell::from(short_str(&m.model_type, 8)).style(t.label()),
                Cell::from(if m.track == ModelTrack::Production { "PROD" } else { "RES" }).style(track_st),
                Cell::from(short_str(&m.stage, 10)).style(stage_st),
                Cell::from(Line::from(format!("{}", m.opset_version)).right_aligned()).style(t.muted()),
                Cell::from(Line::from(m.oos_auc_ovr.map(|v| format!("{v:.3}")).unwrap_or_else(|| "--".into())).right_aligned()).style(t.label()),
                Cell::from(Line::from(m.oos_f1_macro.map(|v| format!("{v:.3}")).unwrap_or_else(|| "--".into())).right_aligned()).style(t.label()),
            ])
            .style(row_style)
        })
        .collect();
    let tbl = Table::new(
        rows,
        [
            Constraint::Min(23),
            Constraint::Length(8),
            Constraint::Length(4),
            Constraint::Length(10),
            Constraint::Length(2),
            Constraint::Length(5),
            Constraint::Length(5),
        ],
    )
    .column_spacing(1)
    .header(header)
    .block(reg_block);
    f.render_widget(tbl, left_chunks[0]);

    // Left Bottom: Risk Audit Log
    let rs = &state.risk_status;
    if rs.recent_events.is_empty() {
        f.render_widget(
            Paragraph::new(" No risk audit events yet. Press [K] to test Kill-Switch.")
                .style(t.muted())
                .block(t.panel_card_widget("RISK AUDIT LOG [0]")),
            left_chunks[1],
        );
    } else {
        let ev_title = format!("RISK AUDIT LOG [{}]", rs.recent_events.len());
        let ev_block = t.panel_card_widget(&ev_title);
        let ev_inner = ev_block.inner(left_chunks[1]);
        let max_ev = ev_inner.height.saturating_sub(1) as usize;
        let ev_hdr = Row::new(["Time", "Sev", "Event", "Summary"]).style(t.table_header());
        let ev_rows: Vec<Row<'_>> = rs
            .recent_events
            .iter()
            .take(max_ev)
            .enumerate()
            .map(|(idx, ev)| {
                let sev_cell = match ev.severity.as_str() {
                    "CRITICAL" => Cell::from(" CRIT ").style(t.badge_negative()),
                    "WARNING" => Cell::from("WARN").style(t.warning()),
                    other => Cell::from(short_str(other, 6)).style(t.label()),
                };
                let ts = ev
                    .created_at
                    .get(5..19)
                    .map(|s| s.replace('T', " "))
                    .unwrap_or_else(|| ev.created_at.chars().take(14).collect());
                let ev_short = ev.event_type.replace("KILL_SWITCH_", "KS_");
                Row::new([
                    Cell::from(ts).style(t.muted()),
                    sev_cell,
                    Cell::from(short_str(&ev_short, 14)).style(t.header()),
                    Cell::from(format_audit_details(&ev.details_json)).style(t.label()),
                ])
                .style(if idx % 2 == 0 { t.row_even() } else { t.row_odd() })
            })
            .collect();
        let ev_tbl = Table::new(
            ev_rows,
            [
                Constraint::Length(14),
                Constraint::Length(7),
                Constraint::Length(14),
                Constraint::Min(18),
            ],
        )
        .column_spacing(1)
        .header(ev_hdr)
        .block(ev_block);
        f.render_widget(ev_tbl, left_chunks[1]);
    }

    // Right Top: Selected Model Details (full untruncated IDs & SHAs)
    let mut det_lines = Vec::new();
    if let Some(m) = state.models.get(state.system_selected_idx) {
        det_lines.push(Line::from(Span::styled(m.version_id.clone(), t.header())));
        det_lines.push(Line::from(vec![
            if m.track == ModelTrack::Production {
                Span::styled(" PRODUCTION ", t.badge_positive())
            } else {
                Span::styled(" RESEARCH ", t.provenance_research())
            },
            Span::raw(" "),
            Span::styled(format!(" {} ", m.stage.to_uppercase()), t.badge_muted()),
            Span::styled(format!("  {} · opset {}", m.runtime_format, m.opset_version), t.muted()),
        ]));
        det_lines.push(Line::from(vec![
            Span::styled("OOS AUC ", t.muted()),
            Span::styled(m.oos_auc_ovr.map(|v| format!("{v:.4}")).unwrap_or_else(|| "--".into()), t.header()),
            Span::styled(" · F1 ", t.muted()),
            Span::styled(m.oos_f1_macro.map(|v| format!("{v:.4}")).unwrap_or_else(|| "--".into()), t.label()),
            Span::styled(" · LL ", t.muted()),
            Span::styled(m.oos_log_loss.map(|v| format!("{v:.4}")).unwrap_or_else(|| "--".into()), t.label()),
        ]));
        det_lines.push(Line::from(vec![
            Span::styled("Schema  ", t.muted()),
            Span::styled(m.feature_schema_hash.chars().take(16).collect::<String>(), t.label()),
            Span::styled(" · Art ", t.muted()),
            Span::styled(m.artifact_sha256.chars().take(12).collect::<String>(), t.label()),
        ]));
        det_lines.push(Line::from(vec![
            Span::styled("Manif   ", t.muted()),
            Span::styled(m.manifest_sha256.chars().take(12).collect::<String>(), t.label()),
            Span::styled(" · Created ", t.muted()),
            Span::styled(m.created_at.chars().take(10).collect::<String>(), t.muted()),
        ]));
        det_lines.push(Line::from(vec![
            Span::styled("Bundle  ", t.muted()),
            Span::styled(m.bundle_dir.clone(), t.muted()),
        ]));
        if !m.description.is_empty() {
            det_lines.push(Line::from(Span::styled(m.description.clone(), t.label())));
        }
        if m.track == ModelTrack::Research {
            det_lines.push(Line::from(vec![
                Span::styled(" 403 RESEARCH LOCKED ", t.provenance_research()),
                Span::styled("  [p] Blocked  [a] Archive", t.muted()),
            ]));
        } else {
            det_lines.push(Line::from(vec![
                Span::styled(" p ", t.keycap()),
                Span::styled(" Promote   ", t.label()),
                Span::styled(" a ", t.keycap()),
                Span::styled(" Archive", t.label()),
            ]));
        }
    } else {
        det_lines.push(Line::from(Span::styled(
            "No models registered in folium_state.db.",
            t.muted(),
        )));
    }
    f.render_widget(
        Paragraph::new(det_lines)
            .block(t.panel_card_widget("SELECTED MODEL DETAILS"))
            .wrap(Wrap { trim: false }),
        right_chunks[0],
    );

    // Right Bottom: Snapshot & Parity Diagnostics (full untruncated active_research_model_id + survivorship note)
    let gauge_w = right_chunks[1].width.saturating_sub(24).clamp(6, 16) as usize;
    let dd_lim = rs.max_drawdown_stop.abs().max(0.01);
    let dd_util = (rs.drawdown_pct.abs() / dd_lim) * 100.0;
    let dd_st = if dd_util >= 80.0 { t.negative_glyph() } else if dd_util >= 50.0 { t.warning() } else { t.positive() };
    let dl_lim = rs.daily_loss_limit.abs().max(0.01);
    let dl_util = (rs.daily_pnl_pct.min(0.0).abs() / dl_lim) * 100.0;
    let dl_st = if dl_util >= 80.0 { t.negative_glyph() } else if dl_util >= 50.0 { t.warning() } else { t.positive() };

    let mut ks_line = vec![Span::styled("Kill-Switch ", t.muted())];
    if rs.kill_switch_active {
        ks_line.push(Span::styled(" LOCKED ", t.badge_negative()));
    } else {
        ks_line.extend(t.armed_badge_spans());
    }
    ks_line.push(Span::styled("  ", t.muted()));
    ks_line.push(Span::styled(" K ", t.keycap()));
    ks_line.push(Span::styled(" Toggle", t.muted()));

    let mut dd_line = vec![
        Span::styled("Drawdown    ", t.muted()),
        Span::styled(format!("{:+5.2}%/-{:.0}% ", rs.drawdown_pct, dd_lim), t.label()),
    ];
    dd_line.extend(charts::gauge_bar_spans(dd_util, gauge_w, dd_st, t.track_style()));
    let mut dl_line = vec![
        Span::styled("Daily PnL   ", t.muted()),
        Span::styled(format!("{:+5.2}%/-{:.0}% ", rs.daily_pnl_pct, dl_lim), t.label()),
    ];
    dl_line.extend(charts::gauge_bar_spans(dl_util, gauge_w, dl_st, t.track_style()));

    let min_d = state.market_date_range.0.as_deref().unwrap_or("--");
    let max_d = state.market_date_range.1.as_deref().unwrap_or("--");
    let snap_as_of = state.snapshot_meta.data_as_of.as_deref().unwrap_or("N/A");
    let res_id = state.snapshot_meta.active_research_model_id.as_deref().unwrap_or("none");
    let surv = state
        .snapshot_meta
        .idx_survivorship_note
        .as_deref()
        .unwrap_or("No survivorship metadata recorded.");

    let gov_lines = vec![
        Line::from(ks_line),
        Line::from(dd_line),
        Line::from(dl_line),
        Line::from(Span::styled(
            format!(
                "Market {} rows / {} live ({min_d}..{max_d})",
                fmt_idr_int(state.health_cache.price_rows as f64),
                state.health_cache.ticker_count
            ),
            t.label(),
        )),
        Line::from(vec![
            Span::styled("Snapshot as-of ", t.muted()),
            Span::styled(snap_as_of.to_string(), if state.snapshot_meta.available { t.positive() } else { t.warning() }),
            Span::styled(" · Model: ", t.muted()),
            Span::styled(res_id.to_string(), t.header()),
        ]),
        Line::from(Span::styled(surv.replace('—', "-"), t.muted())),
    ];

    f.render_widget(
        Paragraph::new(gov_lines)
            .block(t.panel_card_widget("SNAPSHOT & PARITY DIAGNOSTICS"))
            .wrap(Wrap { trim: false }),
        right_chunks[1],
    );
}

fn draw_footer(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    if state.prompt_mode {
        let lbl = if matches!(state.screen, Screen::Cmd | Screen::Scan) {
            "FILTER"
        } else {
            "TICKER"
        };
        f.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled(format!(" {lbl} "), t.keycap()),
                Span::styled(format!(" /{}█", state.prompt_input), t.header()),
                Span::styled("   [Enter] Jump/Keep  [Esc] Clear", t.muted()),
            ]))
            .style(Style::default().bg(t.panel)),
            area,
        );
        return;
    }

    let is_err = state.status_line.contains("403")
        || state.status_line.contains("CRITICAL")
        || state.status_line.contains("failed")
        || state.status_line.contains("error")
        || state.status_line.contains("REJECTED");
    let is_ok = state.status_line.contains("FILLED")
        || state.status_line.contains("Exported")
        || state.status_line.contains("Promoted")
        || state.status_line.contains("APPROVED");

    let pairs: &[(&str, &str)] = match state.screen {
        Screen::Cmd => &[("j/k", "Nav"), ("f", "Univ"), ("s", "Sort"), ("/", "Filter"), ("o", "Order"), ("Tab", "View")],
        Screen::Scan => &[("j/k", "Nav"), ("m", "Mode"), ("s", "Sort"), ("f", "IDX500"), ("o", "Order")],
        Screen::Inspect => &[("←/→", "Cross"), ("c", "Clear"), ("r", "Refr"), ("/", "Sym"), ("o", "Order")],
        Screen::Portfolio => &[("j/k", "Cand"), ("o", "Order"), ("e", "CSV"), ("K", "Kill")],
        Screen::Backtest => &[("j/k", "Arena"), ("r", "Run"), ("e", "HTML"), ("Tab", "View")],
        Screen::System => &[("j/k", "Model"), ("p", "Prom"), ("a", "Arch"), ("K", "Kill")],
    };

    let mut right_spans = Vec::new();
    let mut right_w: usize = 0;
    let node_txt = format!(" {:.1}K/{} ", (state.health_cache.price_rows as f64) / 1000.0, state.health_cache.ticker_count);
    for &(k, desc) in pairs {
        let kw = k.chars().count() + 2;
        let dw = desc.len() + 2;
        if right_w + kw + dw + node_txt.len() + 20 > area.width as usize {
            break;
        }
        right_spans.push(Span::styled(format!(" {k} "), t.keycap()));
        right_spans.push(Span::styled(format!(" {desc} "), t.muted()));
        right_w += kw + dw;
    }
    right_spans.push(Span::styled(node_txt.clone(), t.muted()));
    right_w += node_txt.len();

    let total_w = area.width as usize;
    let max_left = total_w.saturating_sub(right_w + 2).max(6);
    let left_raw = short_str(&state.status_line, max_left);
    let left_span = if is_err {
        Span::styled(format!(" {left_raw} "), t.badge_negative())
    } else if is_ok {
        Span::styled(format!(" {left_raw}"), t.positive())
    } else {
        Span::styled(format!(" {left_raw}"), t.label())
    };
    let left_w = left_span.content.chars().count();

    let mut spans = vec![left_span];
    if total_w > left_w + right_w {
        spans.push(Span::raw(" ".repeat(total_w - left_w - right_w)));
        spans.extend(right_spans);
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
        lines.push(Line::from(Span::styled(
            " RESEARCH ONLY: REPLAY ONLY (EXECUTION LOCKED) ",
            t.provenance_research(),
        )));
    } else if state.app.is_kill_switch_active() {
        lines.push(Line::from(Span::styled(
            " KILL-SWITCH ACTIVE: ORDERS BLOCKED ",
            t.badge_negative(),
        )));
    }

    lines.push(Line::from(vec![
        Span::styled(if f_tk { "▸ Ticker : " } else { "  Ticker : " }, t.muted()),
        Span::styled(format!(" {}{} ", state.modal.ticker, if f_tk { "█" } else { "" }), t.focus_field(f_tk)),
    ]));
    lines.push(Line::from(vec![
        Span::styled(if f_sd { "▸ Side   : " } else { "  Side   : " }, t.muted()),
        Span::styled(
            format!(" {} ", state.modal.side.as_str()),
            if f_sd {
                t.focus_field(true)
            } else if state.modal.side == Side::Buy {
                t.positive()
            } else {
                t.badge_negative()
            },
        ),
        Span::styled("  ([s] toggle)", t.muted()),
    ]));
    lines.push(Line::from(vec![
        Span::styled(if f_lt { "▸ Lots   : " } else { "  Lots   : " }, t.muted()),
        Span::styled(format!(" {}{} ", state.modal.lots_input, if f_lt { "█" } else { "" }), t.focus_field(f_lt)),
        Span::styled("  (1 lot = 100 sh, +/-)", t.muted()),
    ]));
    lines.push(Line::from(vec![
        Span::styled(if f_px { "▸ Price  : " } else { "  Price  : " }, t.muted()),
        Span::styled(format!(" Rp {}{} ", state.modal.price_input, if f_px { "█" } else { "" }), t.focus_field(f_px)),
    ]));

    if let Some(ref prev) = state.modal.preview {
        lines.push(Line::from(Span::styled(
            format!(
                "  Verdict: {} ({} sh @ Rp {})",
                prev.verdict,
                fmt_idr_int(prev.quantity_shares as f64),
                fmt_idr_int(prev.execution_price_idr)
            ),
            if prev.verdict == "APPROVED" { t.positive() } else { t.badge_negative() },
        )));
        lines.push(Line::from(Span::styled(
            format!(
                "  Fees   : Comm Rp {} · Tax Rp {} · Levy Rp {} · Slip Rp {}",
                fmt_idr_int(prev.commission_idr),
                fmt_idr_int(prev.tax_idr),
                fmt_idr_int(prev.levy_idr),
                fmt_idr_int(prev.slippage_audit_idr)
            ),
            t.label(),
        )));
        lines.push(Line::from(Span::styled(
            format!(
                "  Risk   : Pos {:.1}% · Sec {:.1}% · VaR95 {} · Cash {}",
                prev.post_trade_position_pct,
                prev.post_trade_sector_pct,
                prev.portfolio_var_95_pct.map(|v| format!("{v:.2}%")).unwrap_or_else(|| "--".into()),
                fmt_idr_compact(prev.cash_impact_idr)
            ),
            t.label(),
        )));
    } else {
        lines.push(Line::from(""));
    }

    let msg_st = if state.modal.status_msg.contains("APPROVED") {
        t.positive()
    } else if state.modal.status_msg.contains("REJECTED")
        || state.modal.status_msg.contains("BLOCKED")
        || state.modal.status_msg.contains("RESEARCH ONLY")
    {
        t.badge_negative()
    } else {
        t.warning()
    };
    lines.push(Line::from(Span::styled(format!("  {} ", state.modal.status_msg), msg_st)));
    lines.push(Line::from(Span::styled(
        "  [Tab] Field  [s] Side  [p] Preview  [Enter] Submit  [Esc] Cancel",
        t.muted(),
    )));

    f.render_widget(
        Paragraph::new(lines)
            .block(t.panel_frame_widget("FAIL-CLOSED IDX ORDER TICKET", true))
            .wrap(Wrap { trim: false }),
        rect,
    );
}

fn draw_help_modal(f: &mut Frame<'_>, root: Rect, state: &TuiState) {
    let t = &state.theme;
    let w = root.width.min(76);
    let h = root.height.min(22);
    let rect = Rect::new(
        root.x + (root.width.saturating_sub(w)) / 2,
        root.y + (root.height.saturating_sub(h)) / 2,
        w,
        h,
    );
    f.render_widget(Clear, rect);

    let lines = vec![
        Line::from(Span::styled("GLOBAL NAVIGATION", t.header())),
        Line::from(Span::styled("[1..6] / Tab / Shift+Tab  Switch Workspace (or click topbar tab)", t.label())),
        Line::from(Span::styled("PgUp/PgDn / Ctrl+U/D      Scroll 10 rows · g/G jump top/bottom", t.label())),
        Line::from(Span::styled("Mouse Wheel               Scroll active list or INSPECT crosshair", t.label())),
        Line::from(Span::styled("[/] Filter / Jump Symbol  [T] Toggle Tape  [o] Order  [K] Kill-Switch", t.label())),
        Line::from(Span::styled("[?] Help  [Esc] Clear Filter / Close Modal  [q] Quit / Ctrl+C", t.label())),
        Line::from(""),
        Line::from(Span::styled("WORKSPACE ACTIONS", t.header())),
        Line::from(Span::styled("[1] CMD       [j/k] Watchlist  [f] ALL/LIVE/IDX500  [s] Sort  [Enter] Inspect", t.label())),
        Line::from(Span::styled("[2] SCAN      [m] PIT+RES / Live ONNX  [s] Sort  [f] IDX500/All  [o] Order", t.label())),
        Line::from(Span::styled("[3] INSPECT   [←/→] OHLC Crosshair  [c] Clear  [r] Refresh", t.label())),
        Line::from(Span::styled("[4] PORTFOLIO [j/k] Candidate  [o] Order  [e] Export Ledger CSV", t.label())),
        Line::from(Span::styled("[5] BACKTEST  [j/k] Arena  [r] Run  [e] Export HTML Report", t.label())),
        Line::from(Span::styled("[6] SYSTEM    [j/k] Models  [p] Promote  [a] Archive  [K] Kill-Switch", t.label())),
        Line::from(""),
        Line::from(Span::styled("ORDER MODAL", t.header())),
        Line::from(Span::styled("[Tab] Field  [s] Side  [+/-] Lots  [p] Preview  [Enter] Submit", t.label())),
        Line::from(""),
        Line::from(Span::styled("Press [Esc] or [?] to close", t.positive())),
    ];

    f.render_widget(
        Paragraph::new(lines)
            .block(t.panel_frame_widget("FOLIUM TERMINAL: KEYBINDING CHEAT-SHEET", true))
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
        // Verify compact, standard, and widescreen viewports do not panic
        for (w, h) in [(40, 14), (80, 24), (120, 36), (190, 55)] {
            for view in ["cmd", "scan", "inspect", "portfolio", "backtest", "system"] {
                let txt = render_snapshot(app.clone(), view, w, h).unwrap();
                assert!(!txt.is_empty(), "empty render on {view} at {w}x{h}");
            }
        }
    }

    #[test]
    fn ergonomics_filter_mouse_and_kill_switch_pin_work() {
        let dir = tempdir().unwrap();
        let app = make_test_app(dir.path());
        let mut state = TuiState::new(app.clone(), TuiBackendMode::Local);

        // Tab & BackTab cycle workspaces
        handle_key(&mut state, KeyCode::Tab, KeyModifiers::NONE);
        assert_eq!(state.screen, Screen::Scan);
        handle_key(&mut state, KeyCode::BackTab, KeyModifiers::SHIFT);
        assert_eq!(state.screen, Screen::Cmd);

        // CMD [f] cycles universe
        assert_eq!(state.cmd_universe, CmdUniverse::All);
        handle_key(&mut state, KeyCode::Char('f'), KeyModifiers::NONE);
        assert_eq!(state.cmd_universe, CmdUniverse::LiveOnly);
        handle_key(&mut state, KeyCode::Char('f'), KeyModifiers::NONE);
        assert_eq!(state.cmd_universe, CmdUniverse::Idx500);
        handle_key(&mut state, KeyCode::Char('f'), KeyModifiers::NONE);
        assert_eq!(state.cmd_universe, CmdUniverse::All);

        // Live incremental '/' filter & Esc clear
        handle_key(&mut state, KeyCode::Char('/'), KeyModifiers::NONE);
        handle_key(&mut state, KeyCode::Char('b'), KeyModifiers::NONE);
        handle_key(&mut state, KeyCode::Char('b'), KeyModifiers::NONE);
        assert_eq!(state.filter_query, "bb");
        handle_key(&mut state, KeyCode::Enter, KeyModifiers::NONE);
        assert!(!state.prompt_mode);
        handle_key(&mut state, KeyCode::Esc, KeyModifiers::NONE);
        assert!(state.filter_query.is_empty());

        // Driver pair parsing
        let pairs = parse_driver_pairs(Some(r#"["ret_1d:+0.10","vol:-0.05"]"#));
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs[0].0, "ret_1d");
        assert!((pairs[1].1 + 0.05).abs() < 1e-9);

        // Mouse click on topbar tab hitbox switches screen
        let hitboxes = tab_hitboxes(120, false);
        let (_, bx0, _) = hitboxes.iter().find(|(s, _, _)| *s == Screen::System).unwrap();
        handle_mouse(
            &mut state,
            MouseEvent {
                kind: MouseEventKind::Down(crossterm::event::MouseButton::Left),
                column: *bx0 + 1,
                row: 0,
                modifiers: KeyModifiers::NONE,
            },
            120,
        );
        assert_eq!(state.screen, Screen::System);

        // KILL-SWITCH stays visible even at 40x14!
        app.set_kill_switch(true, "test", "narrow viewport pin");
        let tiny = render_snapshot(app, "cmd", 40, 14).unwrap();
        assert!(tiny.contains("KILL-SWITCH"), "KILL-SWITCH hidden on 40x14: {tiny}");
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
