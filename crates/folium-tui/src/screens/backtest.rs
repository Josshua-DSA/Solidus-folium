use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, Paragraph, Row, Table, Wrap};
use ratatui::Frame;

use crate::charts;
use crate::format::{
    compute_benchmark_alpha, fmt_idr_compact, fmt_idr_int, short_str, signed_pct_cell,
    signed_pct_spans,
};
use crate::state::TuiState;

pub fn draw_backtest(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let show_folds = area.height >= 18;
    let show_verdict = area.width >= 110;
    let arena_h = if area.height >= 36 {
        10
    } else if area.height >= 28 {
        9
    } else if show_folds {
        8
    } else {
        6
    };
    let folds_h = if !show_folds {
        0
    } else if area.height >= 42 {
        10
    } else {
        7
    };

    let mut v_constraints = vec![Constraint::Length(arena_h), Constraint::Min(6)];
    if show_folds {
        v_constraints.push(Constraint::Length(folds_h));
    }
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .spacing(1)
        .constraints(v_constraints)
        .split(area);

    let (arena_rect, verdict_rect) = if show_verdict {
        let top = Layout::default()
            .direction(Direction::Horizontal)
            .spacing(1)
            .constraints([Constraint::Percentage(64), Constraint::Percentage(36)])
            .split(chunks[0]);
        (top[0], Some(top[1]))
    } else {
        (chunks[0], None)
    };

    let arena_wide = arena_rect.width >= 96;
    let arena_compact = arena_rect.width < 64;
    let (arena_hdr, arena_widths): (Row<'_>, Vec<Constraint>) = if arena_compact {
        (
            Row::new([
                Cell::from("Strategy"),
                Cell::from(Line::from("Ret").right_aligned()),
                Cell::from(Line::from("MaxDD").right_aligned()),
                Cell::from(Line::from("Trd").right_aligned()),
            ])
            .style(t.table_header()),
            vec![
                Constraint::Min(12),
                Constraint::Length(8),
                Constraint::Length(8),
                Constraint::Length(5),
            ],
        )
    } else if arena_wide {
        (
            Row::new([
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
            .style(t.table_header()),
            vec![
                Constraint::Length(31),
                Constraint::Length(10),
                Constraint::Length(6),
                Constraint::Length(9),
                Constraint::Length(8),
                Constraint::Length(6),
                Constraint::Length(9),
                Constraint::Length(6),
                Constraint::Min(6),
            ],
        )
    } else {
        (
            Row::new([
                Cell::from("Strategy"),
                Cell::from("Trk"),
                Cell::from(Line::from("Return").right_aligned()),
                Cell::from(Line::from("Shrp").right_aligned()),
                Cell::from(Line::from("MaxDD").right_aligned()),
                Cell::from(Line::from("Win%").right_aligned()),
                Cell::from(Line::from("Trd").right_aligned()),
            ])
            .style(t.table_header()),
            vec![
                Constraint::Min(18),
                Constraint::Length(4),
                Constraint::Length(8),
                Constraint::Length(5),
                Constraint::Length(8),
                Constraint::Length(6),
                Constraint::Length(6),
            ],
        )
    };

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
                Cell::from(Line::from(format!("{:.1}%", a.max_drawdown_pct)).right_aligned())
                    .style(t.label())
            } else {
                Cell::from(
                    Line::from(vec![
                        Span::styled("▼", t.negative_glyph()),
                        Span::styled(format!("{:.1}%", a.max_drawdown_pct), t.label()),
                    ])
                    .right_aligned(),
                )
            };
            let max_lbl = if arena_wide {
                29
            } else if arena_compact {
                14
            } else {
                21
            };
            let lbl_line = Line::from(vec![
                if selected {
                    Span::styled("▎", t.positive())
                } else {
                    Span::raw(" ")
                },
                Span::styled(short_str(&a.label, max_lbl), t.header()),
            ]);
            if arena_compact {
                Row::new([
                    Cell::from(lbl_line),
                    signed_pct_cell(Some(a.total_return_pct), 1.0, 7, t),
                    dd_cell,
                    Cell::from(Line::from(fmt_idr_int(a.n_trades as f64)).right_aligned())
                        .style(t.muted()),
                ])
                .style(row_style)
            } else if arena_wide {
                Row::new([
                    Cell::from(lbl_line),
                    Cell::from(a.track.to_uppercase()).style(track_st),
                    Cell::from(if a.available { "READY" } else { "N/A" })
                        .style(if a.available { t.label() } else { t.muted() }),
                    signed_pct_cell(Some(a.total_return_pct), 1.0, 8, t),
                    Cell::from(Line::from(format!("{:+.1}%", a.cagr_pct)).right_aligned())
                        .style(t.label()),
                    Cell::from(Line::from(format!("{:.2}", a.sharpe)).right_aligned())
                        .style(t.label()),
                    dd_cell,
                    Cell::from(Line::from(format!("{:.1}%", a.win_rate)).right_aligned())
                        .style(t.label()),
                    Cell::from(Line::from(fmt_idr_int(a.n_trades as f64)).right_aligned())
                        .style(t.muted()),
                ])
                .style(row_style)
            } else {
                let trk_short = match a.track.as_str() {
                    "production" => "PROD",
                    "research" => "RES",
                    _ => "BASE",
                };
                Row::new([
                    Cell::from(lbl_line),
                    Cell::from(trk_short).style(track_st),
                    signed_pct_cell(Some(a.total_return_pct), 1.0, 7, t),
                    Cell::from(Line::from(format!("{:.2}", a.sharpe)).right_aligned())
                        .style(t.label()),
                    dd_cell,
                    Cell::from(Line::from(format!("{:.1}%", a.win_rate)).right_aligned())
                        .style(t.label()),
                    Cell::from(Line::from(fmt_idr_int(a.n_trades as f64)).right_aligned())
                        .style(t.muted()),
                ])
                .style(row_style)
            }
        })
        .collect();

    if state.loading_arena && state.arena_entries.is_empty() {
        f.render_widget(
            Paragraph::new(vec![
                Line::from(""),
                Line::from(Span::styled("Loading Walk-Forward Arena...", t.muted())),
            ])
            .block(t.panel_frame_widget("WALK-FORWARD ARENA", true))
            .wrap(Wrap { trim: false }),
            arena_rect,
        );
    } else {
        let arena_tbl = Table::new(arena_rows, arena_widths)
            .column_spacing(1)
            .header(arena_hdr)
            .block(t.panel_frame_widget("WALK-FORWARD ARENA", true));
        f.render_widget(arena_tbl, arena_rect);
    }

    if let Some(v_rect) = verdict_rect {
        let mut lines = Vec::new();
        if let Some(sel) = state.arena_entries.get(state.arena_selected_idx) {
            let (badge_txt, badge_st) = if sel.track == "research" {
                (" RESEARCH ONLY ", t.provenance_research())
            } else if sel.track == "production" {
                (" PRODUCTION ", t.badge_positive())
            } else {
                (" BASELINE ", t.badge_muted())
            };
            lines.push(Line::from(vec![
                Span::styled(badge_txt, badge_st),
                Span::styled(format!("  {}", short_str(&sel.label, 22)), t.header()),
            ]));
            if let Some(ref rep) = state.backtest_report {
                let start_eq = rep
                    .equity_curve
                    .first()
                    .map(|p| p.equity_idr)
                    .unwrap_or(100_000_000.0);
                let end_eq = rep
                    .equity_curve
                    .last()
                    .map(|p| p.equity_idr)
                    .unwrap_or(start_eq);
                let net_pnl = end_eq - start_eq;
                let peak_eq = rep
                    .equity_curve
                    .iter()
                    .map(|p| p.equity_idr)
                    .fold(start_eq, f64::max);
                let worst_dd_rp = peak_eq * (rep.metrics.max_drawdown_pct.abs() / 100.0);
                lines.push(Line::from(vec![
                    Span::styled(
                        format!("{} -> {} ", fmt_idr_compact(start_eq), fmt_idr_compact(end_eq)),
                        t.header(),
                    ),
                    Span::styled(
                        format!("({}{})", if net_pnl >= 0.0 { "+" } else { "" }, fmt_idr_compact(net_pnl)),
                        if net_pnl >= 0.0 { t.positive() } else { t.label() },
                    ),
                ]));

                if let Some((bm_ret, alpha)) = compute_benchmark_alpha(rep) {
                    let mut al_line = vec![Span::styled("Bench (EW) ", t.muted())];
                    al_line.extend(signed_pct_spans(Some(bm_ret), 1.0, 1, false, t));
                    al_line.push(Span::styled(" · Alpha ", t.muted()));
                    al_line.extend(signed_pct_spans(Some(alpha), 1.0, 1, false, t));
                    lines.push(Line::from(al_line));
                } else {
                    lines.push(Line::from(Span::styled(
                        "Bench (EW) -- · Alpha --",
                        t.muted(),
                    )));
                }

                let pos_folds = rep.folds.iter().filter(|fl| fl.total_return_pct > 0.0).count();
                lines.push(Line::from(vec![
                    Span::styled("Worst DD ", t.muted()),
                    Span::styled("▼", t.negative_glyph()),
                    Span::styled(
                        format!(
                            "{:.1}% (~{}) · {}/{} pos",
                            rep.metrics.max_drawdown_pct,
                            fmt_idr_compact(worst_dd_rp),
                            pos_folds,
                            rep.folds.len()
                        ),
                        t.label(),
                    ),
                ]));
                lines.push(Line::from(Span::styled(
                    format!(
                        "Sortino {:.2} · PF {} · J {:.2}",
                        rep.metrics.sortino_ratio,
                        rep.metrics
                            .profit_factor
                            .map(|v| format!("{v:.2}"))
                            .unwrap_or_else(|| "--".into()),
                        rep.metrics.j_value
                    ),
                    t.muted(),
                )));
                lines.push(Line::from(Span::styled(
                    format!(
                        "Ulcer {:.2}% · Pain {:.2} · DSR {:.0}%",
                        rep.metrics.ulcer_index,
                        rep.metrics.pain_ratio,
                        rep.metrics.deflated_sharpe * 100.0
                    ),
                    t.muted(),
                )));
                if rep.metrics.blocked_illiquid > 0 || rep.metrics.blocked_ara_arb > 0 {
                    lines.push(Line::from(Span::styled(
                        format!(
                            "Gated {} illiq · {} ARA/ARB",
                            rep.metrics.blocked_illiquid, rep.metrics.blocked_ara_arb
                        ),
                        t.warning(),
                    )));
                }
            } else {
                lines.push(Line::from(Span::styled(
                    "Press [r] to run curve & compute Rp outcome",
                    t.muted(),
                )));
            }
            if sel.n_trades == 0 {
                let max_d = state.market_date_range.1.as_deref().unwrap_or("--");
                let reason = if !sel.notes.trim().is_empty() {
                    short_str(&sel.notes.replace('\u{2014}', "-"), v_rect.width.saturating_sub(4) as usize)
                } else if sel.track == "research" {
                    format!("0 trades: live DB ends {max_d} before replay")
                } else {
                    "0 trades: no overlapping signals triggered".into()
                };
                lines.push(Line::from(Span::styled(reason, t.warning())));
            }
        } else if state.loading_arena {
            lines.push(Line::from(Span::styled(
                "Loading Walk-Forward Arena...",
                t.muted(),
            )));
        } else {
            lines.push(Line::from(Span::styled(
                "Press [r] to run arena strategies.",
                t.muted(),
            )));
        }
        f.render_widget(
            Paragraph::new(lines)
                .block(t.panel_card_widget("STRATEGY VERDICT"))
                .wrap(Wrap { trim: false }),
            v_rect,
        );
    }

    if let Some(ref rep) = state.backtest_report {
        let m = &rep.metrics;
        let chart_title = format!(
            "EQUITY vs BENCH (EW) ({}) · Ret {:+.2}% · Sharpe {:.2} · MaxDD {:.2}% · Trades {}",
            rep.strategy.to_uppercase(),
            m.total_return_pct,
            m.sharpe_ratio,
            m.max_drawdown_pct,
            fmt_idr_int(m.n_trades as f64)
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
    } else {
        let msg = if state.loading_arena {
            " Loading Walk-Forward Arena..."
        } else {
            " No backtest curve loaded. Press [r] to run selected strategy."
        };
        f.render_widget(
            Paragraph::new(msg)
                .style(t.muted())
                .block(t.panel_card_widget("EQUITY & DRAWDOWN")),
            chunks[1],
        );
    }

    if !show_folds {
        return;
    }

    let split_folds = area.width >= 120;
    let (folds_rect, bars_rect) = if split_folds {
        let b = Layout::default()
            .direction(Direction::Horizontal)
            .spacing(1)
            .constraints([Constraint::Percentage(58), Constraint::Percentage(42)])
            .split(chunks[2]);
        (b[0], Some(b[1]))
    } else {
        (chunks[2], None)
    };

    if let Some(ref rep) = state.backtest_report {
        let (fold_hdr, fold_widths): (Row<'_>, Vec<Constraint>) = if split_folds {
            (
                Row::new([
                    Cell::from("Fold"),
                    Cell::from("Start"),
                    Cell::from("End"),
                    Cell::from(Line::from("Return").right_aligned()),
                    Cell::from(Line::from("MaxDD").right_aligned()),
                    Cell::from(Line::from("Shrp").right_aligned()),
                    Cell::from(Line::from("Trd").right_aligned()),
                ])
                .style(t.table_header()),
                vec![
                    Constraint::Length(6),
                    Constraint::Length(10),
                    Constraint::Length(10),
                    Constraint::Length(8),
                    Constraint::Length(8),
                    Constraint::Length(6),
                    Constraint::Min(4),
                ],
            )
        } else {
            (
                Row::new([
                    Cell::from("Fold"),
                    Cell::from("Start"),
                    Cell::from("End"),
                    Cell::from(Line::from("Bars").right_aligned()),
                    Cell::from(Line::from("Return").right_aligned()),
                    Cell::from(Line::from("MaxDD").right_aligned()),
                    Cell::from(Line::from("Sharpe").right_aligned()),
                    Cell::from(Line::from("Trades").right_aligned()),
                ])
                .style(t.table_header()),
                vec![
                    Constraint::Length(6),
                    Constraint::Length(10),
                    Constraint::Length(10),
                    Constraint::Length(5),
                    Constraint::Length(8),
                    Constraint::Length(8),
                    Constraint::Length(6),
                    Constraint::Min(5),
                ],
            )
        };
        let fold_rows: Vec<Row<'_>> = rep
            .folds
            .iter()
            .enumerate()
            .map(|(idx, fl)| {
                let dd_cell = if fl.max_drawdown_pct.abs() < 0.005 {
                    Cell::from(Line::from(format!("{:.1}%", fl.max_drawdown_pct)).right_aligned())
                        .style(t.label())
                } else {
                    Cell::from(
                        Line::from(vec![
                            Span::styled("▼", t.negative_glyph()),
                            Span::styled(format!("{:.1}%", fl.max_drawdown_pct), t.label()),
                        ])
                        .right_aligned(),
                    )
                };
                let row_st = if idx % 2 == 0 { t.row_even() } else { t.row_odd() };
                if split_folds {
                    Row::new([
                        Cell::from(format!("F{}", fl.fold_id)).style(t.header()),
                        Cell::from(fl.start_date.clone()).style(t.label()),
                        Cell::from(fl.end_date.clone()).style(t.label()),
                        signed_pct_cell(Some(fl.total_return_pct), 1.0, 7, t),
                        dd_cell,
                        Cell::from(Line::from(format!("{:.2}", fl.sharpe)).right_aligned())
                            .style(t.label()),
                        Cell::from(Line::from(format!("{}", fl.n_trades)).right_aligned())
                            .style(t.label()),
                    ])
                    .style(row_st)
                } else {
                    Row::new([
                        Cell::from(format!("F{}", fl.fold_id)).style(t.header()),
                        Cell::from(fl.start_date.clone()).style(t.label()),
                        Cell::from(fl.end_date.clone()).style(t.label()),
                        Cell::from(Line::from(format!("{}", fl.n_bars)).right_aligned())
                            .style(t.muted()),
                        signed_pct_cell(Some(fl.total_return_pct), 1.0, 7, t),
                        dd_cell,
                        Cell::from(Line::from(format!("{:.2}", fl.sharpe)).right_aligned())
                            .style(t.label()),
                        Cell::from(Line::from(format!("{}", fl.n_trades)).right_aligned())
                            .style(t.label()),
                    ])
                    .style(row_st)
                }
            })
            .collect();
        let fold_tbl = Table::new(fold_rows, fold_widths)
            .column_spacing(1)
            .header(fold_hdr)
            .block(t.panel_card_widget("WALK-FORWARD FOLDS"));
        f.render_widget(fold_tbl, folds_rect);

        if let Some(b_rect) = bars_rect {
            let max_abs = rep
                .folds
                .iter()
                .map(|fl| fl.total_return_pct.abs())
                .fold(0.0_f64, f64::max)
                .max(1.0);
            let iw = b_rect.width.saturating_sub(2) as usize;
            let lbl_w = 6;
            let half_w = iw.saturating_sub(lbl_w + 11).div_ceil(2).clamp(3, 14);
            let max_rows = b_rect.height.saturating_sub(1) as usize;
            let bar_lines: Vec<Line<'_>> = if rep.folds.is_empty() {
                vec![Line::from(Span::styled("No walk-forward folds yet.", t.muted()))]
            } else {
                rep.folds
                    .iter()
                    .take(max_rows)
                    .map(|fl| {
                        charts::signed_bar_line(
                            &format!("Fold {}", fl.fold_id),
                            fl.total_return_pct,
                            max_abs,
                            "%",
                            lbl_w,
                            half_w,
                            t,
                        )
                    })
                    .collect()
            };
            f.render_widget(
                Paragraph::new(bar_lines).block(t.panel_card_widget("FOLD RETURN BARS")),
                b_rect,
            );
        }
    } else {
        let msg = if state.loading_arena {
            " Loading Walk-Forward Arena..."
        } else {
            " No walk-forward folds yet. Press [r] to run selected strategy."
        };
        f.render_widget(
            Paragraph::new(msg)
                .style(t.muted())
                .block(t.panel_card_widget("WALK-FORWARD FOLDS")),
            folds_rect,
        );
        if let Some(b_rect) = bars_rect {
            let bar_msg = if state.loading_arena {
                " Loading Walk-Forward Arena..."
            } else {
                " Press [r] to compute fold distribution."
            };
            f.render_widget(
                Paragraph::new(bar_msg)
                    .style(t.muted())
                    .block(t.panel_card_widget("FOLD RETURN BARS")),
                b_rect,
            );
        }
    }
}
