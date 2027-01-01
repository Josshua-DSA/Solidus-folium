use folium_domain::ScreenerPitRow;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, Paragraph, Row, Table};
use ratatui::Frame;

use crate::charts;
use crate::format::{
    fmt_adv_compact, fmt_contract_semver, fmt_idr_compact, fmt_idr_int, parse_driver_pairs,
    short_str, signed_pct_cell, signed_pct_spans, split_ticker_spans, strip_jk, visible_window,
};
use crate::state::{TuiState, WatchlistEntry};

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
    if let Some(cv) = fmt_contract_semver(state.health_cache.prod_model_contract.as_deref()) {
        let cv_st = if cv.starts_with("v2") {
            t.positive()
        } else {
            t.muted()
        };
        ks_line.push(Span::styled(format!(" [{cv}]"), cv_st));
    }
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

        let fx = m.usdidr_ret_20d.unwrap_or(0.0) * 100.0;
        let eido = m.eido_ret_20d.unwrap_or(0.0) * 100.0;
        let fx_txt = if fx > 1.0 {
            "FX weak"
        } else if fx < -1.0 {
            "FX firm"
        } else {
            "FX steady"
        };
        let eido_txt = if eido > 1.0 {
            "EIDO bid"
        } else if eido < -1.0 {
            "EIDO soft"
        } else {
            "EIDO flat"
        };
        lines.push(Line::from(vec![
            Span::styled("10Y-2Y ", t.muted()),
            Span::styled(
                m.us_10y_2y_spread
                    .map(|v| format!("{v:+.2}"))
                    .unwrap_or_else(|| "--".into()),
                t.label(),
            ),
            Span::styled(format!(" · {fx_txt} / {eido_txt}"), t.muted()),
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

    let take_n = ((area.height.saturating_sub(4)) / 2).clamp(2, 6) as usize;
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
    if chunks[2].height >= 10 {
        if let Some(k) = state.cmd_spotlight_ksei.last() {
            let scale = if k.foreign_inst_pct.max(k.local_inst_pct).max(k.local_retail_pct) > 1.05 {
                1.0
            } else {
                100.0
            };
            let own_w = info_w.saturating_sub(24).clamp(8, 22);
            let mut kline = vec![Span::styled("KSEI ", t.muted())];
            kline.extend(charts::ksei_ownership_bar_spans(k, own_w, t));
            kline.push(Span::styled(
                format!(
                    " FI{:.0} LI{:.0} R{:.0}",
                    k.foreign_inst_pct * scale,
                    k.local_inst_pct * scale,
                    k.local_retail_pct * scale
                ),
                t.muted(),
            ));
            info.push(Line::from(kline));
        }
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

pub(crate) fn draw_cmd(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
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
        // Standard 2-col (100..144): keep Spotlight tall (>=16 rows at 120x36) to avoid clipping SHAP bars
        let r_constraints = if r_rect.height >= 38 {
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
