use std::collections::BTreeMap;

use folium_domain::{sen_to_idr, Side, LOT_SIZE};
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, Paragraph, Row, Table, Wrap};
use ratatui::Frame;

use crate::charts;
use crate::format::{
    compute_idx_sizing, fmt_idr_compact, fmt_idr_int, short_str, signed_pct_cell,
    signed_pct_spans, split_ticker_spans, strip_jk, visible_window,
};
use crate::state::TuiState;

pub fn draw_portfolio(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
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

    let compact = area.width < 84;
    let show_fills = area.height >= 18;
    let kpi_h: u16 = if area.height >= 24 { 4 } else { 3 };
    let fills_h: u16 = if !show_fills {
        0
    } else if state.recent_fills.is_empty() {
        3
    } else if area.height >= 42 {
        9
    } else {
        6
    };

    let mut v_constraints = vec![Constraint::Length(kpi_h), Constraint::Min(6)];
    if show_fills {
        v_constraints.push(Constraint::Length(fills_h));
    }
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .spacing(1)
        .constraints(v_constraints)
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
    if !compact {
        kpi_line.push(Span::styled(" · ", t.track_style()));
        kpi_line.push(Span::styled(" e ", t.keycap()));
        kpi_line.push(Span::styled(" CSV", t.muted()));
    }

    let mut kpi_lines = vec![
        Line::from(kpi_line),
        Line::from(vec![
            Span::styled("Realized ", t.muted()),
            Span::styled(fmt_idr_compact(sum.realized_pnl_idr), t.label()),
            Span::styled(" · Unreal ", t.muted()),
            Span::styled(fmt_idr_compact(sum.unrealized_pnl_idr), t.label()),
            Span::styled(" · Init ", t.muted()),
            Span::styled(fmt_idr_compact(sum.initial_cash_idr), t.label()),
            Span::styled(" · ", t.track_style()),
            Span::styled(sum.mode.clone(), t.header()),
        ]),
    ];
    if kpi_h >= 4 {
        let cap_bar_w = chunks[0].width.saturating_sub(42).clamp(12, 36) as usize;
        let deploy_pct = if sum.nav_idr > 0.0 {
            (sum.market_value_idr / sum.nav_idr) * 100.0
        } else {
            0.0
        };
        let cash_pct = if sum.nav_idr > 0.0 {
            (sum.cash_idr / sum.nav_idr) * 100.0
        } else {
            0.0
        };
        let mut cap_line = vec![Span::styled("Capital ", t.muted())];
        cap_line.extend(charts::capital_bar_spans(
            sum.market_value_idr,
            sum.cash_idr,
            0.0,
            cap_bar_w,
            t,
        ));
        cap_line.push(Span::styled(
            format!("  Dep {deploy_pct:.0}% · Free {cash_pct:.0}%"),
            t.label(),
        ));
        kpi_lines.push(Line::from(cap_line));
    }

    f.render_widget(
        Paragraph::new(kpi_lines).block(t.panel_card_widget("PORTFOLIO LEDGER")),
        chunks[0],
    );

    let (left_rect, right_rect) = if compact {
        (chunks[1], None)
    } else {
        let mid = Layout::default()
            .direction(Direction::Horizontal)
            .spacing(1)
            .constraints([Constraint::Percentage(56), Constraint::Percentage(44)])
            .split(chunks[1]);
        (mid[0], Some(mid[1]))
    };

    let (cands, fallback_all) = state.filtered_portfolio_candidates();
    let cand_idx = state.portfolio_cand_idx.min(cands.len().saturating_sub(1));

    if sum.positions.is_empty() {
        if cands.is_empty() {
            let empty = if state.loading_signals && state.live_signals.is_empty() {
                vec![
                    Line::from(""),
                    Line::from(Span::styled("Scanning Live ONNX signals...", t.header())),
                    Line::from(Span::styled(
                        "Tab switching stays responsive while background scoring runs.",
                        t.muted(),
                    )),
                ]
            } else {
                vec![
                    Line::from(""),
                    Line::from(Span::styled("No open positions (100% RDN Cash).", t.header())),
                    Line::from(Span::styled(
                        "Press [o] to preview an IDX paper order or [2] SCAN to inspect live signals.",
                        t.muted(),
                    )),
                ]
            };
            f.render_widget(
                Paragraph::new(empty)
                    .block(t.panel_frame_widget("HOLDINGS [0]", true))
                    .wrap(Wrap { trim: false }),
                left_rect,
            );
        } else {
            let mode_tag = if state.portfolio_buy_only {
                if fallback_all {
                    "0 BUY · ALL"
                } else {
                    "BUY-ONLY · [f] ALL"
                }
            } else {
                "ALL · [f] BUY"
            };
            let title = format!(
                "LONG-ONLY IDX CANDIDATES [{}/{}] · {mode_tag}",
                cand_idx + 1,
                cands.len()
            );
            let tbl_block = t.panel_frame_widget(&title, true);
            let inner = tbl_block.inner(left_rect);
            let vp = inner.height.saturating_sub(1) as usize;
            let (ws, we) = visible_window(cand_idx, cands.len(), vp);

            let (hdr, widths): (Row<'_>, Vec<Constraint>) = if compact {
                (
                    Row::new([
                        Cell::from("Ticker"),
                        Cell::from("Sig"),
                        Cell::from(Line::from("Price").right_aligned()),
                        Cell::from(Line::from("Score").right_aligned()),
                    ])
                    .style(t.table_header()),
                    vec![
                        Constraint::Min(8),
                        Constraint::Length(6),
                        Constraint::Length(8),
                        Constraint::Length(6),
                    ],
                )
            } else {
                (
                    Row::new([
                        Cell::from("Ticker"),
                        Cell::from("Sig"),
                        Cell::from(Line::from("Price").right_aligned()),
                        Cell::from(Line::from("Score").right_aligned()),
                        Cell::from(Line::from("P(W)").right_aligned()),
                        Cell::from(Line::from("R:R").right_aligned()),
                        Cell::from("Act"),
                    ])
                    .style(t.table_header()),
                    vec![
                        Constraint::Length(8),
                        Constraint::Length(6),
                        Constraint::Length(8),
                        Constraint::Length(6),
                        Constraint::Length(6),
                        Constraint::Length(5),
                        Constraint::Min(4),
                    ],
                )
            };

            let rows: Vec<Row<'_>> = cands[ws..we]
                .iter()
                .enumerate()
                .map(|(off, s)| {
                    let idx = ws + off;
                    let selected = idx == cand_idx;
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
                        if selected {
                            Span::styled("▎", t.positive())
                        } else {
                            Span::raw(" ")
                        },
                        Span::styled(strip_jk(&s.ticker).to_string(), t.header()),
                    ]);
                    let px_cell =
                        Cell::from(Line::from(fmt_idr_int(s.price_idr)).right_aligned())
                            .style(t.label());
                    let sc_cell = Cell::from(
                        Line::from(format!("{:5.1}%", s.score_pct)).right_aligned(),
                    )
                    .style(t.header());
                    if compact {
                        Row::new([Cell::from(tk), sig_cell, px_cell, sc_cell]).style(row_style)
                    } else {
                        Row::new([
                            Cell::from(tk),
                            sig_cell,
                            px_cell,
                            sc_cell,
                            Cell::from(
                                Line::from(
                                    s.p_profit
                                        .map(|v| format!("{:4.1}%", v * 100.0))
                                        .unwrap_or_else(|| "--".into()),
                                )
                                .right_aligned(),
                            )
                            .style(t.label()),
                            Cell::from(Line::from(format!("{:.2}", s.rr_ratio)).right_aligned())
                                .style(t.label()),
                            Cell::from(if selected { "[o]" } else { " " }).style(t.muted()),
                        ])
                        .style(row_style)
                    }
                })
                .collect();

            let tbl = Table::new(rows, widths)
                .column_spacing(1)
                .header(hdr)
                .block(tbl_block);
            f.render_widget(tbl, left_rect);
        }
    } else {
        let (header, widths): (Row<'_>, Vec<Constraint>) = if compact {
            (
                Row::new([
                    Cell::from("Ticker"),
                    Cell::from(Line::from("Lots").right_aligned()),
                    Cell::from(Line::from("Last").right_aligned()),
                    Cell::from(Line::from("Wt%").right_aligned()),
                ])
                .style(t.table_header()),
                vec![
                    Constraint::Min(8),
                    Constraint::Length(5),
                    Constraint::Length(8),
                    Constraint::Length(6),
                ],
            )
        } else {
            (
                Row::new([
                    Cell::from("Ticker"),
                    Cell::from(Line::from("Lots").right_aligned()),
                    Cell::from(Line::from("Avg").right_aligned()),
                    Cell::from(Line::from("Last").right_aligned()),
                    Cell::from(Line::from("Mkt Val").right_aligned()),
                    Cell::from(Line::from("Unreal%").right_aligned()),
                    Cell::from(Line::from("Wt%").right_aligned()),
                    Cell::from("Sector"),
                ])
                .style(t.table_header()),
                vec![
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
        };
        let rows: Vec<Row<'_>> = sum
            .positions
            .iter()
            .enumerate()
            .map(|(idx, p)| {
                let row_st = if idx % 2 == 0 { t.row_even() } else { t.row_odd() };
                if compact {
                    Row::new([
                        Cell::from(strip_jk(&p.ticker).to_string()).style(t.header()),
                        Cell::from(Line::from(format!("{}", p.lots)).right_aligned())
                            .style(t.label()),
                        Cell::from(Line::from(fmt_idr_int(p.last_price_idr)).right_aligned())
                            .style(t.label()),
                        Cell::from(Line::from(format!("{:.1}%", p.weight_pct)).right_aligned())
                            .style(t.label()),
                    ])
                    .style(row_st)
                } else {
                    Row::new([
                        Cell::from(strip_jk(&p.ticker).to_string()).style(t.header()),
                        Cell::from(Line::from(format!("{}", p.lots)).right_aligned())
                            .style(t.label()),
                        Cell::from(Line::from(fmt_idr_int(p.avg_price_idr)).right_aligned())
                            .style(t.label()),
                        Cell::from(Line::from(fmt_idr_int(p.last_price_idr)).right_aligned())
                            .style(t.label()),
                        Cell::from(Line::from(fmt_idr_compact(p.market_value_idr)).right_aligned())
                            .style(t.label()),
                        signed_pct_cell(Some(p.unrealized_pnl_pct), 1.0, 7, t),
                        Cell::from(Line::from(format!("{:.1}%", p.weight_pct)).right_aligned())
                            .style(t.label()),
                        Cell::from(short_str(&p.sector, 14)).style(t.muted()),
                    ])
                    .style(row_st)
                }
            })
            .collect();
        let hold_title = format!("HOLDINGS [{}]", sum.positions.len());
        let tbl = Table::new(rows, widths)
            .column_spacing(1)
            .header(header)
            .block(t.panel_frame_widget(&hold_title, true));
        f.render_widget(tbl, left_rect);
    }

    if let Some(r_rect) = right_rect {
        let r_chunks = Layout::default()
            .direction(Direction::Vertical)
            .spacing(1)
            .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
            .split(r_rect);

        let cfg = &state.app.config;
        let max_pos_pct = cfg.risk.max_position_pct * 100.0;
        let rt_fee_pct = (cfg.commission_buy_pct
            + cfg.commission_sell_pct
            + cfg.sell_tax_pct
            + 2.0 * cfg.bei_levy_pct)
            * 100.0;
        let iw = r_chunks[0].width.saturating_sub(2) as usize;
        let meter_w = iw.saturating_sub(8).clamp(8, 28);

        // Right Top: Trade Sizer & Risk Preview
        let mut sz_lines = Vec::new();
        if sum.positions.is_empty() {
            if let Some(sig) = cands.get(cand_idx).copied() {
                // shortcut: ScannerSignal carries no annual vol; pass None to avoid DB queries during draw
                let sz = compute_idx_sizing(
                    sum.nav_idr,
                    sum.cash_idr,
                    sig.price_idr,
                    sig.stop_loss_idr,
                    sig.take_profit_idr,
                    sig.p_profit,
                    sig.p_loss,
                    None,
                    cfg,
                );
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
                hdr.push(Span::styled(
                    format!("  Rp {}", fmt_idr_int(sig.price_idr)),
                    t.header(),
                ));
                sz_lines.push(Line::from(hdr));

                if sz.max_lots == 0 {
                    sz_lines.push(Line::from(Span::styled(
                        "Hard Cap: 0 lots (cap/cash too low for 1 lot + fee)",
                        t.warning(),
                    )));
                } else {
                    sz_lines.push(Line::from(vec![
                        Span::styled("Hard Cap  ", t.muted()),
                        Span::styled(
                            format!("{} lot", sz.max_lots),
                            t.header(),
                        ),
                        Span::styled(
                            format!(" ({} sh · {})", sz.max_lots * LOT_SIZE, fmt_idr_compact(sz.notional_idr)),
                            t.label(),
                        ),
                    ]));
                }
                sz_lines.push(Line::from(vec![
                    Span::styled("Vol-Kelly ", t.muted()),
                    Span::styled(format!("{} lot", sz.vol_kelly_lots), t.header()),
                    Span::styled(
                        format!(" ({})", fmt_idr_compact(sz.vol_kelly_notional_idr)),
                        t.label(),
                    ),
                ]));
                sz_lines.push(Line::from(vec![
                    Span::styled("Risk->SL  ", t.muted()),
                    Span::styled("▼", t.negative_glyph()),
                    Span::styled(
                        format!("{} ({:.2}% NAV)", fmt_idr_compact(sz.risk_sl_idr), sz.risk_nav_pct),
                        t.label(),
                    ),
                ]));
                sz_lines.push(Line::from(vec![
                    Span::styled("Target TP ", t.muted()),
                    Span::styled(
                        format!("▲{} · R:R {:.2}x", fmt_idr_compact(sz.tp_gain_idr), sig.rr_ratio),
                        t.positive(),
                    ),
                ]));
                sz_lines.push(Line::from(Span::styled(
                    format!("BEI Breakeven +{:.2}% (cap {max_pos_pct:.0}% NAV)", sz.rt_fee_pct),
                    t.muted(),
                )));
                sz_lines.push(Line::from(charts::render_range_meter_spans(
                    sig.stop_loss_idr,
                    sig.price_idr,
                    sig.take_profit_idr,
                    meter_w,
                    "SL",
                    "TP",
                    t,
                )));
                sz_lines.push(Line::from(Span::styled(
                    format!(
                        "SL Rp {} · TP Rp {} · [o] Ticket",
                        fmt_idr_int(sig.stop_loss_idr),
                        fmt_idr_int(sig.take_profit_idr)
                    ),
                    t.muted(),
                )));
            } else if state.loading_signals && state.live_signals.is_empty() {
                sz_lines.push(Line::from(Span::styled(
                    "Scanning Live ONNX signals...",
                    t.muted(),
                )));
            } else {
                sz_lines.push(Line::from(Span::styled(
                    "No candidate selected. Press [2] SCAN or [o] for manual ticket.",
                    t.muted(),
                )));
            }
        } else if let Some(top_pos) = sum
            .positions
            .iter()
            .max_by(|a, b| a.market_value_idr.partial_cmp(&b.market_value_idr).unwrap_or(std::cmp::Ordering::Equal))
        {
            let mut hdr = split_ticker_spans(&top_pos.ticker, t);
            hdr.push(Span::styled(
                format!("  {} lots · Top Holding", top_pos.lots),
                t.muted(),
            ));
            sz_lines.push(Line::from(hdr));
            sz_lines.push(Line::from(vec![
                Span::styled("Basis     ", t.muted()),
                Span::styled(fmt_idr_compact(top_pos.cost_basis_idr), t.label()),
                Span::styled(" -> ", t.muted()),
                Span::styled(fmt_idr_compact(top_pos.market_value_idr), t.header()),
            ]));
            let mut upl = vec![Span::styled("Unreal    ", t.muted())];
            let pos_up = top_pos.unrealized_pnl_idr >= 0.0;
            if !pos_up {
                upl.push(Span::styled("▼", t.negative_glyph()));
            }
            upl.push(Span::styled(
                format!("{} ", fmt_idr_compact(top_pos.unrealized_pnl_idr)),
                if pos_up { t.positive() } else { t.label() },
            ));
            upl.extend(signed_pct_spans(Some(top_pos.unrealized_pnl_pct), 1.0, 2, false, t));
            sz_lines.push(Line::from(upl));
            let wt_util = (top_pos.weight_pct / max_pos_pct.max(1.0)) * 100.0;
            let wt_st = if wt_util >= 100.0 {
                t.negative_glyph()
            } else if wt_util >= 80.0 {
                t.warning()
            } else {
                t.positive()
            };
            let mut wt_line = vec![
                Span::styled("Weight    ", t.muted()),
                Span::styled(format!("{:.1}%/{:.0}% ", top_pos.weight_pct, max_pos_pct), t.label()),
            ];
            wt_line.extend(charts::gauge_bar_spans(
                wt_util,
                iw.saturating_sub(24).clamp(6, 16),
                wt_st,
                t.track_style(),
            ));
            sz_lines.push(Line::from(wt_line));
            let est_exit_fee = top_pos.market_value_idr
                * (cfg.commission_sell_pct + cfg.sell_tax_pct + cfg.bei_levy_pct);
            sz_lines.push(Line::from(Span::styled(
                format!(
                    "Est Exit Fee {} · RT Drag +{rt_fee_pct:.2}%",
                    fmt_idr_compact(est_exit_fee)
                ),
                t.muted(),
            )));
        }
        f.render_widget(
            Paragraph::new(sz_lines)
                .block(t.panel_card_widget("TRADE SIZER & RISK PREVIEW"))
                .wrap(Wrap { trim: false }),
            r_chunks[0],
        );

        // Right Bottom: Guardrails, Sector Exposure & Drift Alerts
        let max_sec_pct = (cfg.risk.max_sector_pct * 100.0).max(1.0);
        let mut by_sector: BTreeMap<String, f64> = BTreeMap::new();
        for p in &sum.positions {
            *by_sector.entry(p.sector.clone()).or_insert(0.0) += p.weight_pct;
        }
        let rs = &state.risk_status;
        let iw_b = r_chunks[1].width.saturating_sub(2) as usize;
        let gauge_w = iw_b.saturating_sub(23).clamp(6, 16);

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

        sec_lines.push(t.section_divider(&format!("SECTORS (CAP {:.0}%)", max_sec_pct), iw_b));
        if by_sector.is_empty() {
            sec_lines.push(Line::from(Span::styled(
                "100% RDN Cash · 0% sector risk",
                t.muted(),
            )));
        } else {
            for (sec, wt) in by_sector.into_iter().take(2) {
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

        sec_lines.push(t.section_divider("DRIFT ALERTS", iw_b));
        if sum.drift_alerts.is_empty() {
            sec_lines.push(Line::from(Span::styled(
                "0 drift alerts · within policy",
                t.positive(),
            )));
        } else {
            for al in sum.drift_alerts.iter().take(2) {
                let sev_st = if al.severity.eq_ignore_ascii_case("CRITICAL")
                    || al.severity.eq_ignore_ascii_case("HIGH")
                {
                    t.badge_negative()
                } else {
                    t.warning()
                };
                sec_lines.push(Line::from(vec![
                    Span::styled(format!(" {} ", short_str(&al.severity, 6)), sev_st),
                    Span::styled(
                        format!(" {}: {}", short_str(&al.code, 10), short_str(&al.message.replace('\u{2014}', "-"), iw_b.saturating_sub(20).max(8))),
                        t.label(),
                    ),
                ]));
            }
        }

        f.render_widget(
            Paragraph::new(sec_lines)
                .block(t.panel_card_widget("GUARDRAILS, SECTORS & DRIFT"))
                .wrap(Wrap { trim: false }),
            r_chunks[1],
        );
    }

    if !show_fills {
        return;
    }

    if state.recent_fills.is_empty() {
        f.render_widget(
            Paragraph::new(Line::from(Span::styled(
                "No executed fills yet. Select a candidate above and press [o] to preview an order.",
                t.muted(),
            )))
            .block(t.panel_card_widget("RECENT FILLS [0]")),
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
