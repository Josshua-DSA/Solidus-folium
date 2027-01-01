use std::path::PathBuf;

use crossterm::event::{KeyCode, KeyModifiers, MouseEvent, MouseEventKind};
use folium_app::{AppError, BacktestRequest, FoliumApp, OrderPreviewRequest};
use folium_backtest::render_html_report;
use folium_domain::{sen_to_idr, Side};

use crate::format::tab_hitboxes;
use crate::state::{OrderField, OrderModal, ScanMode, Screen, TuiState};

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
        KeyCode::Char('f') if state.screen == Screen::Portfolio => {
            state.portfolio_buy_only = !state.portfolio_buy_only;
            state.portfolio_cand_idx = 0;
            state.status_line = if state.portfolio_buy_only {
                "Portfolio candidates: BUY-ONLY (IDX long-only)".into()
            } else {
                "Portfolio candidates: ALL (BUY-first)".into()
            };
        }
        KeyCode::Down | KeyCode::Char('j') if state.screen == Screen::Portfolio => {
            state.jump_active_list(1);
        }
        KeyCode::Up | KeyCode::Char('k') if state.screen == Screen::Portfolio => {
            state.jump_active_list(-1);
        }
        KeyCode::Enter if state.screen == Screen::Portfolio => {
            let sym = state
                .filtered_portfolio_candidates()
                .0
                .get(state.portfolio_cand_idx)
                .map(|s| s.ticker.clone());
            if let Some(tk) = sym {
                state.refresh_ticker(tk);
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
                ScanMode::PitResearch => ScanMode::LiveOnnx,
                ScanMode::LiveOnnx => ScanMode::PitResearch,
            };
            state.selected_idx = 0;
            if state.scan_mode == ScanMode::LiveOnnx && state.live_signals.is_empty() {
                state.spawn_live_signals_load();
                if !state.loading_signals {
                    state.status_line = "SCAN mode: Live ONNX / Production Signals".into();
                }
            } else {
                state.status_line = match state.scan_mode {
                    ScanMode::PitResearch => {
                        "SCAN mode: PIT + Research Screener (replay only)".into()
                    }
                    ScanMode::LiveOnnx => "SCAN mode: Live ONNX / Production Signals".into(),
                };
            }
            state.refresh_scan_ksei();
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
                        state.clear_cmd_spotlight_cache();
                        state.refresh_models();
                        state.refresh_health();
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
                        state.clear_cmd_spotlight_cache();
                        state.refresh_models();
                        state.refresh_health();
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
                let picked = state
                    .filtered_portfolio_candidates()
                    .0
                    .get(state.portfolio_cand_idx)
                    .copied()
                    .cloned();
                if let Some(sig) = picked {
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
