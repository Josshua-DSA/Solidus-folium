pub mod charts;
mod format;
mod input;
mod screens;
mod state;
pub mod theme;

pub use format::{CmdUniverse, SortKey};
pub use input::handle_key;
pub use state::{
    OrderField, OrderModal, ScanMode, Screen, TuiBackendMode, TuiLaunchOptions, TuiState,
};

use std::io::{self, IsTerminal};
use std::sync::Arc;
use std::time::Duration;

use crossterm::event::{self, DisableMouseCapture, EnableMouseCapture, Event, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use folium_app::FoliumApp;
use ratatui::backend::{CrosstermBackend, TestBackend};
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::widgets::Block;
use ratatui::{Frame, Terminal};

use crate::input::handle_mouse;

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
    state.set_interactive(true);

    while !state.should_quit {
        state.poll_background();
        let size = terminal.size()?;
        terminal.draw(|f| draw_ui(f, &state))?;
        if event::poll(Duration::from_millis(50))? {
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

    screens::draw_topbar(f, chunks[0], state);
    if show_tape && chunks[1].height > 0 {
        screens::draw_tape(f, chunks[1], state);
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
        Screen::Cmd => screens::cmd::draw_cmd(f, body_area, state),
        Screen::Scan => screens::scan::draw_scan(f, body_area, state),
        Screen::Inspect => screens::inspect::draw_inspect(f, body_area, state),
        Screen::Portfolio => screens::portfolio::draw_portfolio(f, body_area, state),
        Screen::Backtest => screens::backtest::draw_backtest(f, body_area, state),
        Screen::System => screens::system::draw_system(f, body_area, state),
    }

    screens::draw_footer(f, chunks[3], state);

    if state.modal.open {
        screens::draw_order_modal(f, root_area, state);
    }
    if state.help_open {
        screens::draw_help_modal(f, root_area, state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{
        compute_benchmark_alpha, compute_idx_sizing, fmt_adv_compact, fmt_idr_compact,
        fmt_idr_int, parse_driver_pairs, tab_hitboxes, visible_window,
    };
    use crate::input::handle_mouse;
    use crossterm::event::{KeyCode, KeyModifiers, MouseEvent, MouseEventKind};
    use folium_app::ScannerSignal;
    use folium_backtest::BacktestReport;
    use folium_domain::{FoliumConfig, ModelTrack, ModelVersion, OhlcvBar, Side};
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
    fn snapshot_renders_obsidian_views_cleanly() {
        let dir = tempdir().unwrap();
        let app = make_test_app(dir.path());
        for view in ["cmd", "scan", "inspect", "portfolio", "backtest", "system"] {
            let txt = render_snapshot(app.clone(), view, 120, 36).unwrap();
            assert!(txt.contains("FOLIUM"), "missing header on {view}");
            assert!(
                !txt.contains('\u{2014}'),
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

    #[test]
    fn retail_sizing_alpha_and_portfolio_buy_only_work() {
        let dir = tempdir().unwrap();
        let app = make_test_app(dir.path());
        let cfg = &app.config;

        // IDX integer lot rounding includes buy commission + BEI levy
        let sz = compute_idx_sizing(
            100_000_000.0,
            100_000_000.0,
            1000.0,
            950.0,
            1120.0,
            Some(0.65),
            Some(0.20),
            Some(0.15),
            cfg,
        );
        let buy_fee = cfg.commission_buy_pct + cfg.bei_levy_pct;
        let cap = 100_000_000.0 * cfg.risk.max_position_pct;
        let expected_lots = (cap / (1000.0 * 100.0 * (1.0 + buy_fee))).floor() as i64;
        assert_eq!(sz.max_lots, expected_lots);
        assert!(sz.max_lots > 0);
        assert!(sz.vol_kelly_lots > 0);
        assert!(sz.vol_kelly_lots <= sz.max_lots);
        assert!(
            (sz.vol_kelly_notional_idr - (sz.vol_kelly_lots as f64) * 100.0 * 1000.0).abs() < 1e-6
        );
        assert!((sz.notional_idr - (sz.max_lots as f64) * 100.0 * 1000.0).abs() < 1e-6);
        assert!((sz.risk_sl_idr - (sz.max_lots as f64) * 100.0 * 50.0).abs() < 1e-6);
        assert!(sz.rt_fee_pct > 0.0);

        // Vol-Kelly strictly shrinks as annualized vol rises from 0.15 to 0.60
        let sz_high_vol = compute_idx_sizing(
            100_000_000.0,
            100_000_000.0,
            1000.0,
            950.0,
            1120.0,
            Some(0.65),
            Some(0.20),
            Some(0.60),
            cfg,
        );
        assert!(sz_high_vol.vol_kelly_lots > 0);
        assert!(sz_high_vol.vol_kelly_lots < sz.vol_kelly_lots);

        // Vol-Kelly shrinks to 0 when edge is negative under B=1.5 (0.25*1.5 - 0.45 < 0)
        let sz_neg_edge = compute_idx_sizing(
            100_000_000.0,
            100_000_000.0,
            1000.0,
            950.0,
            1120.0,
            Some(0.25),
            Some(0.45),
            Some(0.20),
            cfg,
        );
        assert_eq!(sz_neg_edge.vol_kelly_lots, 0);
        assert_eq!(sz_neg_edge.vol_kelly_notional_idr, 0.0);

        // Unaffordable 0-lot guard when cash cannot cover 1 lot + fee
        let sz_zero = compute_idx_sizing(
            100_000_000.0,
            50_000.0,
            1000.0,
            950.0,
            1100.0,
            None,
            None,
            None,
            cfg,
        );
        assert_eq!(sz_zero.max_lots, 0);
        assert_eq!(sz_zero.notional_idr, 0.0);
        assert_eq!(sz_zero.risk_sl_idr, 0.0);
        assert_eq!(sz_zero.vol_kelly_lots, 0);
        assert_eq!(sz_zero.vol_kelly_notional_idr, 0.0);

        // Non-finite NAV fails closed to 0 lots (never falls back to cash via f64::min(NaN, cash))
        let sz_nan = compute_idx_sizing(
            f64::NAN,
            100_000_000.0,
            1000.0,
            950.0,
            1100.0,
            Some(0.65),
            Some(0.20),
            Some(0.20),
            cfg,
        );
        assert_eq!(sz_nan.max_lots, 0);
        assert_eq!(sz_nan.vol_kelly_lots, 0);

        // Benchmark (EW) return & alpha strictly from benchmark_curve
        let make_rep = |bm: Vec<folium_backtest::EquityPoint>, ret: f64| BacktestReport {
            strategy: "test".into(),
            metrics: folium_backtest::BacktestMetrics {
                total_return_pct: ret,
                cagr_pct: 0.0,
                sharpe_ratio: 0.0,
                sortino_ratio: 0.0,
                max_drawdown_pct: 0.0,
                profit_factor: None,
                win_rate_pct: 0.0,
                j_value: 0.0,
                n_trades: 0,
                ulcer_index: 0.0,
                pain_ratio: 0.0,
                deflated_sharpe: 0.0,
                blocked_illiquid: 0,
                blocked_ara_arb: 0,
            },
            equity_curve: Vec::new(),
            trades: Vec::new(),
            folds: Vec::new(),
            benchmark_curve: bm,
        };
        let empty_rep = make_rep(Vec::new(), 5.0);
        assert!(compute_benchmark_alpha(&empty_rep).is_none());
        let one_pt = make_rep(
            vec![folium_backtest::EquityPoint {
                date: "2026-01-01".into(),
                equity_idr: 100_000_000.0,
                drawdown_pct: 0.0,
            }],
            5.0,
        );
        assert!(compute_benchmark_alpha(&one_pt).is_none());
        let two_pt = make_rep(
            vec![
                folium_backtest::EquityPoint {
                    date: "2026-01-01".into(),
                    equity_idr: 100_000_000.0,
                    drawdown_pct: 0.0,
                },
                folium_backtest::EquityPoint {
                    date: "2026-06-01".into(),
                    equity_idr: 108_000_000.0,
                    drawdown_pct: 0.0,
                },
            ],
            12.5,
        );
        let (bm_ret, alpha) = compute_benchmark_alpha(&two_pt).unwrap();
        assert!((bm_ret - 8.0).abs() < 1e-6);
        assert!((alpha - 4.5).abs() < 1e-6);

        // Long-only BUY-first sorting, fallback when 0 BUY exist, and [f] toggle
        let mut state = TuiState::new(app, TuiBackendMode::Local);
        let mk_sig = |tk: &str, sig: &str, sc: f64| ScannerSignal {
            ticker: tk.into(),
            signal: sig.into(),
            score_pct: sc,
            price_idr: 1000.0,
            stop_loss_idr: 950.0,
            take_profit_idr: 1120.0,
            rr_ratio: 2.4,
            p_loss: Some(0.2),
            p_neutral: Some(0.3),
            p_profit: Some(0.5),
            model_id: Some("m1".into()),
            track: "production".into(),
            meta_confidence: None,
            uncertainty: None,
            model_contract: None,
        };
        state.live_signals = vec![
            mk_sig("SELL.JK", "SELL", 95.0),
            mk_sig("HOLD.JK", "HOLD", 70.0),
            mk_sig("BUY2.JK", "BUY", 65.0),
            mk_sig("BUY1.JK", "BUY", 82.0),
        ];
        assert!(state.portfolio_buy_only);
        let (buys, fb) = state.filtered_portfolio_candidates();
        assert!(!fb);
        assert_eq!(buys.len(), 2);
        assert_eq!(buys[0].ticker, "BUY1.JK");
        assert_eq!(buys[1].ticker, "BUY2.JK");

        state.screen = Screen::Portfolio;
        handle_key(&mut state, KeyCode::Char('f'), KeyModifiers::NONE);
        assert!(!state.portfolio_buy_only);
        let (all, fb2) = state.filtered_portfolio_candidates();
        assert!(!fb2);
        assert_eq!(all.len(), 4);
        assert_eq!(all[0].signal, "BUY");
        assert_eq!(all[2].signal, "HOLD");
        assert_eq!(all[3].signal, "SELL");

        // Fallback to all sorted when 0 BUY signals exist
        state.portfolio_buy_only = true;
        state.live_signals = vec![
            mk_sig("SELL.JK", "SELL", 90.0),
            mk_sig("HOLD.JK", "HOLD", 60.0),
        ];
        let (fb_list, fb3) = state.filtered_portfolio_candidates();
        assert!(fb3);
        assert_eq!(fb_list.len(), 2);
        assert_eq!(fb_list[0].signal, "HOLD");
    }

    #[test]
    fn v2_contract_mc_unc_and_spotlight_cache_render_cleanly() {
        let dir = tempdir().unwrap();
        let app = make_test_app(dir.path());
        let mut state = TuiState::new(app, TuiBackendMode::Local);

        // Initial active ticker with live OHLCV is cached in cmd_spotlight_cache.
        assert!(state.cmd_spotlight_cache.contains_key("BBCA.JK"));
        state.clear_cmd_spotlight_cache();
        assert!(state.cmd_spotlight_cache.is_empty());
        state.refresh_cmd_spotlight();
        assert!(state.cmd_spotlight_cache.contains_key("BBCA.JK"));

        // CMD and SYSTEM show semver contract next to prod model.
        state.health_cache.prod_model = Some("neural_v004".into());
        state.health_cache.prod_model_contract = Some("v2".into());
        for (scr, w, h) in [(Screen::Cmd, 120, 36), (Screen::System, 120, 36)] {
            state.screen = scr;
            let backend = TestBackend::new(w, h);
            let mut term = Terminal::new(backend).unwrap();
            term.draw(|f| draw_ui(f, &state)).unwrap();
            let txt: String = term.backend().buffer().content().iter().map(|c| c.symbol()).collect();
            assert!(txt.contains("v2.0.0"), "missing v2.0.0 on {scr:?}");
            assert!(!txt.contains('\u{2014}'), "em dash found on {scr:?}");
        }

        // SCAN LiveOnnx shows MC% and v2 cleanly at 100 and 120 cols.
        state.screen = Screen::Scan;
        state.scan_mode = ScanMode::LiveOnnx;
        state.live_signals = vec![ScannerSignal {
            ticker: "BBCA.JK".into(),
            signal: "BUY".into(),
            price_idr: 9800.0,
            score_pct: 68.5,
            p_loss: Some(0.15),
            p_neutral: Some(0.20),
            p_profit: Some(0.65),
            stop_loss_idr: 9506.0,
            take_profit_idr: 10241.0,
            rr_ratio: 1.5,
            track: "production".into(),
            model_id: Some("neural_v004".into()),
            meta_confidence: Some(0.742),
            uncertainty: Some(0.085),
            model_contract: Some("v2".into()),
        }];
        state.refresh_scan_ksei();
        assert!(!state.scan_live_ohlcv.is_empty());
        for (w, h) in [(100, 32), (120, 36)] {
            let backend = TestBackend::new(w, h);
            let mut term = Terminal::new(backend).unwrap();
            term.draw(|f| draw_ui(f, &state)).unwrap();
            let txt: String = term.backend().buffer().content().iter().map(|c| c.symbol()).collect();
            assert!(txt.contains("MC%"), "missing MC% header at {w}x{h}");
            assert!(txt.contains("74%"), "missing MC% value at {w}x{h}");
            assert!(txt.contains("v2"), "missing v2 contract at {w}x{h}");
            assert!(txt.contains("0.085"), "missing Unc value at {w}x{h}");
            assert!(!txt.contains('\u{2014}'), "em dash found on SCAN at {w}x{h}");
        }

        // INSPECT shows updated bar-count hint when ml_probs is None.
        state.screen = Screen::Inspect;
        if let Some(ref mut d) = state.inspect_data {
            d.ml_probs = None;
        }
        {
            let backend = TestBackend::new(120, 36);
            let mut term = Terminal::new(backend).unwrap();
            term.draw(|f| draw_ui(f, &state)).unwrap();
            let txt: String = term.backend().buffer().content().iter().map(|c| c.symbol()).collect();
            assert!(txt.contains("(need >=200 bars for v2, >=60 for v1)"), "missing updated hint");
        }

        // INSPECT renders MC% and Unc next to P(Up)/P(Flat)/P(Down) when present.
        if let Some(ref mut d) = state.inspect_data {
            d.ml_probs = Some([0.15, 0.20, 0.65]);
            d.ml_model_id = Some("neural_v004".into());
            d.ml_meta_confidence = Some(0.742);
            d.ml_uncertainty = Some(0.085);
            d.ml_contract = Some("v2".into());
        }
        {
            let backend = TestBackend::new(120, 36);
            let mut term = Terminal::new(backend).unwrap();
            term.draw(|f| draw_ui(f, &state)).unwrap();
            let txt: String = term.backend().buffer().content().iter().map(|c| c.symbol()).collect();
            assert!(txt.contains("P(Up)"), "missing P(Up)");
            assert!(txt.contains("P(Flat)"), "missing P(Flat)");
            assert!(txt.contains("P(Down)"), "missing P(Down)");
            assert!(txt.contains("MC% 74.2%"), "missing MC% 74.2%");
            assert!(txt.contains("Unc 0.085"), "missing Unc 0.085");
            assert!(!txt.contains('\u{2014}'), "em dash found on INSPECT");
        }
    }

    #[test]
    fn interactive_tab_switch_is_non_blocking_and_polls_bg() {
        let dir = tempdir().unwrap();
        let app = make_test_app(dir.path());
        let mut state = TuiState::new(app, TuiBackendMode::Local);
        state.set_interactive(true);

        // Switching to Portfolio spawns background live-signal scan without blocking.
        handle_key(&mut state, KeyCode::Char('4'), KeyModifiers::NONE);
        assert_eq!(state.screen, Screen::Portfolio);
        assert!(state.loading_signals);
        assert!(state.live_signals.is_empty());

        let backend = TestBackend::new(120, 36);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| draw_ui(f, &state)).unwrap();
        let pf_txt: String = term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(pf_txt.contains("Scanning Live ONNX signals..."));

        // Scan LiveOnnx renders the loading message while the scan is in flight.
        state.screen = Screen::Scan;
        state.scan_mode = ScanMode::LiveOnnx;
        let backend = TestBackend::new(120, 36);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| draw_ui(f, &state)).unwrap();
        let sc_txt: String = term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(sc_txt.contains("Scanning Live ONNX signals..."));

        // Switching to Backtest spawns background arena/backtest load without blocking.
        handle_key(&mut state, KeyCode::Char('5'), KeyModifiers::NONE);
        assert_eq!(state.screen, Screen::Backtest);
        assert!(state.loading_arena);
        assert!(state.arena_entries.is_empty());

        let backend = TestBackend::new(120, 36);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| draw_ui(f, &state)).unwrap();
        let bt_txt: String = term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(bt_txt.contains("Loading Walk-Forward Arena..."));

        // Polling drains background results and clears loading flags.
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let mut saw_bg = false;
        while (state.loading_arena || state.loading_signals)
            && std::time::Instant::now() < deadline
        {
            if state.poll_background() {
                saw_bg = true;
            } else {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        assert!(saw_bg, "expected background results from poll_background()");
        assert!(!state.loading_arena, "arena load did not finish in time");
        assert!(!state.loading_signals, "live signals load did not finish in time");
        assert!(!state.arena_entries.is_empty());
        assert!(state.backtest_report.is_some());
    }
}
