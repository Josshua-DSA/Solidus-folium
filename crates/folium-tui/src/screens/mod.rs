pub mod backtest;
pub mod cmd;
pub mod inspect;
pub mod portfolio;
pub mod scan;
pub mod system;

use chrono::Utc;
use folium_domain::Side;
use folium_market_feed::jats_session_status;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Paragraph, Wrap};
use ratatui::Frame;

use crate::format::{fmt_idr_compact, fmt_idr_int, short_str, signed_pct_spans, strip_jk};
use crate::state::{OrderField, Screen, TuiBackendMode, TuiState};

pub fn draw_topbar(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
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

pub(crate) fn draw_tape(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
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

pub(crate) fn draw_footer(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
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
        Screen::Portfolio => &[("j/k", "Cand"), ("f", "BuyOnly"), ("o", "Order"), ("e", "CSV"), ("K", "Kill")],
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

pub(crate) fn draw_order_modal(f: &mut Frame<'_>, root: Rect, state: &TuiState) {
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

pub(crate) fn draw_help_modal(f: &mut Frame<'_>, root: Rect, state: &TuiState) {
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
        Line::from(Span::styled("[4] PORTFOLIO [j/k] Candidate  [f] BUY-ONLY/ALL  [o] Order  [e] Export CSV", t.label())),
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
