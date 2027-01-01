use ratatui::style::Style;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, Paragraph, Row, Table, Wrap};
use ratatui::Frame;

use crate::charts;
use crate::format::{
    compute_idx_sizing, fmt_adv_compact, fmt_idr_int, parse_driver_pairs, short_str,
    signed_pct_cell, split_ticker_spans, strip_jk, visible_window,
};
use crate::state::{ScanMode, TuiState};

pub fn draw_scan(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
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

                    attr_lines.push(t.section_divider("4-PILLAR FACTORS", iw));
                    let f_bar_w = iw.saturating_sub(15).clamp(6, 18);
                    let qual_score = sel.roe_ann.map(|v| (v / 0.30) * 100.0);
                    let qual_txt = sel.roe_ann.map(|v| format!("{:.1}%", v * 100.0)).unwrap_or_else(|| "--".into());
                    let grow_score = sel.rev_yoy.map(|v| ((v + 0.20) / 0.60) * 100.0);
                    let grow_txt = sel.rev_yoy.map(|v| format!("{:+.1}%", v * 100.0)).unwrap_or_else(|| "--".into());
                    let (valu_score, valu_txt) = if sel.ey_quarantined {
                        (None, "EY!".into())
                    } else {
                        (
                            sel.earnings_yield_pit.map(|v| (v / 0.20) * 100.0),
                            sel.earnings_yield_pit.map(|v| format!("{:.1}%", v * 100.0)).unwrap_or_else(|| "--".into()),
                        )
                    };
                    let flow_score = sel.smart_vs_retail_d3m.map(|v| ((v + 0.05) / 0.10) * 100.0);
                    let flow_txt = sel.smart_vs_retail_d3m.map(|v| format!("{:+.2}%", v * 100.0)).unwrap_or_else(|| "--".into());
                    attr_lines.push(charts::factor_pillar_line("QUAL", qual_score, &qual_txt, 4, f_bar_w, t));
                    attr_lines.push(charts::factor_pillar_line("GROW", grow_score, &grow_txt, 4, f_bar_w, t));
                    attr_lines.push(charts::factor_pillar_line("VALU", valu_score, &valu_txt, 4, f_bar_w, t));
                    attr_lines.push(charts::factor_pillar_line("FLOW", flow_score, &flow_txt, 4, f_bar_w, t));

                    let liq_tier = match sel.adv20_idr {
                        Some(v) if v >= 5_000_000_000.0 => "LIQUID",
                        Some(v) if v >= 1_000_000_000.0 => "MODERATE",
                        Some(_) => "ILLIQUID",
                        None => "--",
                    };
                    let fx_note = if sel.currency_switched {
                        format!(" · FX {}", sel.detected_currency.as_deref().unwrap_or("switched"))
                    } else {
                        String::new()
                    };
                    attr_lines.push(Line::from(Span::styled(
                        format!(
                            "Liq {liq_tier} · D/E {} · OCF/NI {}{fx_note}",
                            sel.debt_to_equity.map(|v| format!("{v:.2}")).unwrap_or_else(|| "--".into()),
                            sel.ocf_to_net_income.map(|v| format!("{v:.2}x")).unwrap_or_else(|| "--".into()),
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
                        for (name, val) in pairs.into_iter().take(2) {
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
                if r_chunks[1].height >= 10 {
                    if let Some(k) = state.scan_ksei_rows.last() {
                        let kc = Layout::default()
                            .direction(Direction::Vertical)
                            .constraints([Constraint::Length(1), Constraint::Min(6)])
                            .split(r_chunks[1]);
                        let scale = if k.foreign_inst_pct.max(k.local_inst_pct).max(k.local_retail_pct) > 1.05 {
                            1.0
                        } else {
                            100.0
                        };
                        let ow = kc[0].width.saturating_sub(26).clamp(8, 22) as usize;
                        let mut kl = vec![Span::styled(" OWN ", t.muted())];
                        kl.extend(charts::ksei_ownership_bar_spans(k, ow, t));
                        kl.push(Span::styled(
                            format!(
                                " FI{:.0} LI{:.0} R{:.0}",
                                k.foreign_inst_pct * scale,
                                k.local_inst_pct * scale,
                                k.local_retail_pct * scale
                            ),
                            t.muted(),
                        ));
                        f.render_widget(Paragraph::new(Line::from(kl)), kc[0]);
                        charts::render_ksei_bar_chart(f, kc[1], "KSEI 12M FLOW DELTA", &state.scan_ksei_rows, t, false);
                    } else {
                        charts::render_ksei_bar_chart(f, r_chunks[1], "KSEI 12M FLOW DELTA", &state.scan_ksei_rows, t, false);
                    }
                } else {
                    charts::render_ksei_bar_chart(f, r_chunks[1], "KSEI 12M FLOW DELTA", &state.scan_ksei_rows, t, false);
                }
            }
        }
        ScanMode::LiveOnnx => {
            let filtered = state.filtered_live_signals();
            let title = format!("SCAN LIVE ONNX SIGNALS [{}/{}]", if filtered.is_empty() { 0 } else { state.selected_idx + 1 }, filtered.len());
            let tbl_block = t.panel_frame_widget(&title, true);
            let tbl_inner = tbl_block.inner(tbl_rect);
            let vp_rows = tbl_inner.height.saturating_sub(1) as usize;
            let (win_start, win_end) = visible_window(state.selected_idx, filtered.len(), vp_rows);

            let mid_narrow = !compact && area.width < 110;
            let (header, widths): (Row<'_>, Vec<Constraint>) = if compact {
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
                        Constraint::Length(5),
                        Constraint::Length(7),
                        Constraint::Length(6),
                    ],
                )
            } else if mid_narrow {
                (
                    Row::new([
                        Cell::from("Ticker"),
                        Cell::from("Sig"),
                        Cell::from(Line::from("Price").right_aligned()),
                        Cell::from(Line::from("Score").right_aligned()),
                        Cell::from(Line::from("P(W)").right_aligned()),
                        Cell::from(Line::from("MC%").right_aligned()),
                        Cell::from(Line::from("R:R").right_aligned()),
                        Cell::from("Ver"),
                    ])
                    .style(t.table_header()),
                    vec![
                        Constraint::Length(7),
                        Constraint::Length(5),
                        Constraint::Length(7),
                        Constraint::Length(6),
                        Constraint::Length(6),
                        Constraint::Length(5),
                        Constraint::Length(4),
                        Constraint::Length(3),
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
                        Cell::from(Line::from("MC%").right_aligned()),
                        Cell::from(Line::from("SL").right_aligned()),
                        Cell::from(Line::from("TP").right_aligned()),
                        Cell::from(Line::from("R:R").right_aligned()),
                        Cell::from("Ver"),
                    ])
                    .style(t.table_header()),
                    vec![
                        Constraint::Length(7),
                        Constraint::Length(5),
                        Constraint::Length(7),
                        Constraint::Length(6),
                        Constraint::Length(6),
                        Constraint::Length(5),
                        Constraint::Length(7),
                        Constraint::Length(7),
                        Constraint::Length(4),
                        Constraint::Length(3),
                    ],
                )
            };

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
                        "BUY" => Cell::from("BUY").style(t.positive()),
                        "SELL" => Cell::from("SELL").style(t.badge_negative()),
                        other => Cell::from(short_str(other, 4)).style(t.warning()),
                    };
                    let tk_line = Line::from(vec![
                        if selected { Span::styled("▎", t.positive()) } else { Span::raw(" ") },
                        Span::styled(strip_jk(&s.ticker).to_string(), t.header()),
                    ]);
                    let px_cell = Cell::from(Line::from(fmt_idr_int(s.price_idr)).right_aligned()).style(t.label());
                    let sc_cell = Cell::from(Line::from(format!("{:5.1}%", s.score_pct)).right_aligned()).style(t.header());
                    if compact {
                        Row::new([Cell::from(tk_line), sig_cell, px_cell, sc_cell]).style(row_style)
                    } else {
                        let pw_cell = Cell::from(
                            Line::from(s.p_profit.map(|v| format!("{:4.1}%", v * 100.0)).unwrap_or_else(|| "--".into()))
                                .right_aligned(),
                        )
                        .style(t.label());
                        let mc_cell = Cell::from(
                            Line::from(
                                s.meta_confidence
                                    .map(|v| format!("{:.0}%", v * 100.0))
                                    .unwrap_or_else(|| "--".into()),
                            )
                            .right_aligned(),
                        )
                        .style(match s.meta_confidence {
                            Some(v) if v >= 0.50 => t.positive(),
                            Some(_) => t.warning(),
                            None => t.muted(),
                        });
                        let rr_cell = Cell::from(Line::from(format!("{:.2}", s.rr_ratio)).right_aligned()).style(t.label());
                        let ver_cell = match s.model_contract.as_deref() {
                            Some("v2") => Cell::from("v2").style(t.positive()),
                            Some("v1") => Cell::from("v1").style(t.label()),
                            Some(other) => Cell::from(short_str(other, 3)).style(t.muted()),
                            None => Cell::from("--").style(t.muted()),
                        };
                        if mid_narrow {
                            Row::new([
                                Cell::from(tk_line),
                                sig_cell,
                                px_cell,
                                sc_cell,
                                pw_cell,
                                mc_cell,
                                rr_cell,
                                ver_cell,
                            ])
                            .style(row_style)
                        } else {
                            Row::new([
                                Cell::from(tk_line),
                                sig_cell,
                                px_cell,
                                sc_cell,
                                pw_cell,
                                mc_cell,
                                Cell::from(Line::from(fmt_idr_int(s.stop_loss_idr)).right_aligned()).style(t.label()),
                                Cell::from(Line::from(fmt_idr_int(s.take_profit_idr)).right_aligned()).style(t.positive()),
                                rr_cell,
                                ver_cell,
                            ])
                            .style(row_style)
                        }
                    }
                })
                .collect();

            if state.loading_signals && state.live_signals.is_empty() {
                f.render_widget(
                    Paragraph::new(vec![
                        Line::from(""),
                        Line::from(Span::styled("Scanning Live ONNX signals...", t.header())),
                    ])
                    .block(tbl_block)
                    .wrap(Wrap { trim: false }),
                    tbl_rect,
                );
            } else {
                let table = Table::new(rows, widths)
                    .column_spacing(1)
                    .header(header)
                    .block(tbl_block);
                f.render_widget(table, tbl_rect);
            }

            if let Some(r_rect) = right_rect {
                let r_chunks = Layout::default()
                    .direction(Direction::Vertical)
                    .spacing(1)
                    .constraints([Constraint::Percentage(58), Constraint::Percentage(42)])
                    .split(r_rect);

                let det_block = t.panel_card_widget("LIVE SIGNAL & SIZING");
                let det_inner = det_block.inner(r_chunks[0]);
                f.render_widget(det_block, r_chunks[0]);

                let mut attr_lines = Vec::new();
                let mut prob_lines = Vec::new();
                if let Some(sig) = filtered.get(state.selected_idx).copied() {
                    let (nav_idr, cash_idr) = state
                        .portfolio
                        .as_ref()
                        .map(|p| (p.nav_idr, p.cash_idr))
                        .unwrap_or((100_000_000.0, 100_000_000.0));
                    // shortcut: ScannerSignal carries no annual vol; pass None to avoid DB queries during draw
                    let sz = compute_idx_sizing(
                        nav_idr,
                        cash_idr,
                        sig.price_idr,
                        sig.stop_loss_idr,
                        sig.take_profit_idr,
                        sig.p_profit,
                        sig.p_loss,
                        None,
                        &state.app.config,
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
                    hdr.push(Span::styled(format!("  Rp {}", fmt_idr_int(sig.price_idr)), t.header()));
                    attr_lines.push(Line::from(hdr));
                    attr_lines.push(Line::from(vec![
                        Span::styled("Stop ", t.muted()),
                        Span::styled("▼", t.negative_glyph()),
                        Span::styled(format!("{} ", fmt_idr_int(sig.stop_loss_idr)), t.label()),
                        Span::styled("· Target ", t.muted()),
                        Span::styled(format!("▲{} ", fmt_idr_int(sig.take_profit_idr)), t.positive()),
                        Span::styled(format!("· R:R {:.2}x", sig.rr_ratio), t.warning()),
                    ]));
                    let meter_w = det_inner.width.saturating_sub(8).clamp(8, 28) as usize;
                    attr_lines.push(Line::from(charts::render_range_meter_spans(
                        sig.stop_loss_idr,
                        sig.price_idr,
                        sig.take_profit_idr,
                        meter_w,
                        "SL",
                        "TP",
                        t,
                    )));
                    attr_lines.push(Line::from(Span::styled(
                        format!(
                            "Max {} · VK {} · R {:.2}% · BE +{:.2}%",
                            sz.max_lots, sz.vol_kelly_lots, sz.risk_nav_pct, sz.rt_fee_pct
                        ),
                        t.label(),
                    )));
                    let ver_badge = sig.model_contract.as_deref().unwrap_or("fb");
                    attr_lines.push(Line::from(vec![
                        Span::styled("Model ", t.muted()),
                        Span::styled(
                            short_str(sig.model_id.as_deref().unwrap_or("momentum_fallback"), 18),
                            t.header(),
                        ),
                        Span::styled(
                            format!(" [{ver_badge}]"),
                            if ver_badge == "v2" { t.positive() } else { t.muted() },
                        ),
                        Span::styled(format!(" ({})", sig.track), t.muted()),
                    ]));
                    attr_lines.push(Line::from(Span::styled(
                        "[o] Open fail-closed order ticket",
                        t.muted(),
                    )));

                    if det_inner.height >= 11 && !state.scan_live_ohlcv.is_empty() {
                        let d_split = Layout::default()
                            .direction(Direction::Vertical)
                            .constraints([Constraint::Length(6), Constraint::Min(3)])
                            .split(det_inner);
                        f.render_widget(Paragraph::new(attr_lines).wrap(Wrap { trim: false }), d_split[0]);
                        charts::render_mini_price_sparkline(f, d_split[1], &state.scan_live_ohlcv, t);
                    } else {
                        f.render_widget(Paragraph::new(attr_lines).wrap(Wrap { trim: false }), det_inner);
                    }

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
                        let mut meta_spans = Vec::new();
                        if let Some(mc) = sig.meta_confidence {
                            meta_spans.push(Span::styled("MC ", t.muted()));
                            meta_spans.push(Span::styled(
                                format!("{:4.1}%", mc * 100.0),
                                if mc >= 0.50 { t.positive() } else { t.warning() },
                            ));
                        }
                        if let Some(unc) = sig.uncertainty {
                            if !meta_spans.is_empty() {
                                meta_spans.push(Span::styled(" · ", t.muted()));
                            }
                            meta_spans.push(Span::styled("Unc ", t.muted()));
                            meta_spans.push(Span::styled(format!("{unc:.3}"), t.label()));
                        }
                        if let Some(ref c) = sig.model_contract {
                            if !meta_spans.is_empty() {
                                meta_spans.push(Span::styled(" · ", t.muted()));
                            }
                            meta_spans.push(Span::styled(
                                c.clone(),
                                if c == "v2" { t.positive() } else { t.muted() },
                            ));
                        }
                        if !meta_spans.is_empty() {
                            prob_lines.push(Line::from(meta_spans));
                        }
                    } else {
                        prob_lines.push(Line::from(Span::styled(
                            "Momentum fallback (no ONNX model probs)",
                            t.muted(),
                        )));
                    }
                } else if state.loading_signals && state.live_signals.is_empty() {
                    attr_lines.push(Line::from(Span::styled(
                        "Scanning Live ONNX signals...",
                        t.muted(),
                    )));
                    f.render_widget(Paragraph::new(attr_lines).wrap(Wrap { trim: false }), det_inner);
                    prob_lines.push(Line::from(Span::styled(
                        "Waiting for background signal scan...",
                        t.muted(),
                    )));
                } else {
                    attr_lines.push(Line::from(Span::styled(
                        "No live signals available. Check ihsg_trading.db or press [m] for PIT+Research.",
                        t.muted(),
                    )));
                    f.render_widget(Paragraph::new(attr_lines).wrap(Wrap { trim: false }), det_inner);
                    prob_lines.push(Line::from(Span::styled(
                        "Press [m] to switch back to PIT+Research",
                        t.muted(),
                    )));
                }
                f.render_widget(
                    Paragraph::new(prob_lines).block(t.panel_card_widget("ONNX DISTRIBUTION")),
                    r_chunks[1],
                );
            }
        }
    }
}
