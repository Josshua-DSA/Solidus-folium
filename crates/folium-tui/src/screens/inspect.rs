use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Wrap};
use ratatui::Frame;

use crate::charts;
use crate::format::{fmt_adv_compact, parse_driver_pairs, retail_ksei_tag, short_str};
use crate::state::TuiState;

pub fn draw_inspect(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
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

    let (bars, sma20): (&[folium_domain::OhlcvBar], &[Option<f64>]) = match state.inspect_data {
        Some(ref d) => (&d.ohlcv, &d.sma_20_series),
        None => (&[], &[]),
    };

    let candle_title = format!(
        "INSPECT {} (OHLC+VOL+SMA20) [←/→] Crosshair",
        state.active_ticker
    );
    if area.height < 16 {
        charts::render_candlestick_chart(f, left_rect, &candle_title, bars, sma20, state.crosshair_idx, t, true);
    } else {
        let left_chunks = Layout::default()
            .direction(Direction::Vertical)
            .spacing(1)
            .constraints([Constraint::Percentage(62), Constraint::Percentage(38)])
            .split(left_rect);
        charts::render_candlestick_chart(f, left_chunks[0], &candle_title, bars, sma20, state.crosshair_idx, t, true);
        charts::render_ksei_bar_chart(f, left_chunks[1], "KSEI 12M FLOW DELTA", &state.ksei_rows, t, false);
    }

    let Some(r_rect) = right_rect else {
        return;
    };

    let right_chunks = Layout::default()
        .direction(Direction::Vertical)
        .spacing(1)
        .constraints([
            Constraint::Length(5),
            Constraint::Length(7),
            Constraint::Length(5),
            Constraint::Min(7),
        ])
        .split(r_rect);

    let fmt_opt = |v: Option<f64>, dec: usize| -> String {
        v.map(|x| format!("{x:.dec$}")).unwrap_or_else(|| "--".into())
    };

    // Retail 4-Pillar Verdict Card (strictly rule-coupled from real data)
    let mut verdict_lines = Vec::new();
    let (ksei_lbl, _ksei_v) = retail_ksei_tag(&state.ksei_rows);
    if let Some(ref d) = state.inspect_data {
        let last_close = d.ohlcv.last().map(|b| b.close);
        let trend_line = match (last_close, d.technicals.sma_20) {
            (Some(c), Some(s)) if s > 0.0 => {
                let diff = ((c / s) - 1.0) * 100.0;
                let above = diff >= 0.0;
                Line::from(vec![
                    Span::styled("TREND  ", t.muted()),
                    Span::styled(
                        if above { "ABOVE SMA20 " } else { "BELOW SMA20 " },
                        if above { t.positive() } else { t.warning() },
                    ),
                    Span::styled(format!("({diff:+.1}%)"), t.label()),
                ])
            }
            _ => Line::from(vec![
                Span::styled("TREND  ", t.muted()),
                Span::styled("NO SMA20 DATA", t.muted()),
            ]),
        };
        verdict_lines.push(trend_line);

        let rsi_tag = match d.technicals.rsi_14 {
            Some(r) if r >= 70.0 => ("OVERBOUGHT", t.warning()),
            Some(r) if r <= 30.0 => ("OVERSOLD", t.positive()),
            Some(_) => ("NEUTRAL", t.label()),
            None => ("--", t.muted()),
        };
        let atr_pct = match (d.technicals.atr_14, last_close) {
            (Some(a), Some(c)) if c > 0.0 => format!(" · ATR {:.1}%/d", (a / c) * 100.0),
            _ => String::new(),
        };
        verdict_lines.push(Line::from(vec![
            Span::styled("MOMENT ", t.muted()),
            Span::styled(format!("RSI {} ", fmt_opt(d.technicals.rsi_14, 1)), rsi_tag.1),
            Span::styled(format!("({}){atr_pct}", rsi_tag.0), t.muted()),
        ]));

        let mut ksei_line = vec![
            Span::styled("KSEI   ", t.muted()),
            Span::styled(
                format!("{ksei_lbl:<7} "),
                if ksei_lbl == "ACCUM" {
                    t.positive()
                } else if ksei_lbl == "DISTRIB" {
                    t.warning()
                } else {
                    t.muted()
                },
            ),
        ];
        if let Some(k) = state.ksei_rows.last() {
            let scale = if k.foreign_inst_pct.max(k.local_inst_pct).max(k.local_retail_pct) > 1.05 {
                1.0
            } else {
                100.0
            };
            let ow = right_chunks[0].width.saturating_sub(32).clamp(8, 16) as usize;
            ksei_line.extend(charts::ksei_ownership_bar_spans(k, ow, t));
            ksei_line.push(Span::styled(
                format!(
                    " FI{:.0} R{:.0}",
                    k.foreign_inst_pct * scale,
                    k.local_retail_pct * scale
                ),
                t.muted(),
            ));
        }
        verdict_lines.push(Line::from(ksei_line));

        let p_win = d
            .ml_probs
            .map(|p| format!("{:.1}%", p[2] * 100.0))
            .unwrap_or_else(|| "--".into());
        let az_str = d
            .research_signal
            .as_ref()
            .and_then(|rs| rs.alpha_z)
            .map(|v| format!("{v:+.2}"))
            .unwrap_or_else(|| "--".into());
        verdict_lines.push(Line::from(vec![
            Span::styled("AI     ", t.muted()),
            Span::styled(format!("P(Win) {p_win}"), t.header()),
            Span::styled(format!(" · aZ {az_str}"), t.label()),
        ]));
    } else {
        verdict_lines.push(Line::from(Span::styled(
            "No local OHLCV bars. Press [/] for live symbol.",
            t.muted(),
        )));
    }
    f.render_widget(
        Paragraph::new(verdict_lines).block(t.panel_card_widget("RETAIL 4-PILLAR VERDICT")),
        right_chunks[0],
    );

    let tech_lines = if let Some(ref d) = state.inspect_data {
        let tc = &d.technicals;
        let rsi_st = match tc.rsi_14 {
            Some(r) if r >= 70.0 => t.warning(),
            Some(r) if r <= 30.0 => t.positive(),
            _ => t.label(),
        };
        let mut lines = vec![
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
        ];
        if let (Some(lo), Some(hi), Some(c)) = (tc.bb_lower, tc.bb_upper, d.ohlcv.last().map(|b| b.close)) {
            let meter_w = right_chunks[1].width.saturating_sub(14).clamp(6, 24) as usize;
            lines.push(Line::from(charts::render_range_meter_spans(
                lo,
                c,
                hi,
                meter_w,
                "BBL",
                "BBU",
                t,
            )));
        }
        lines
    } else {
        vec![Line::from(Span::styled(
            "No local OHLCV technicals. Press [/] for a live symbol or [r] to refresh.",
            t.muted(),
        ))]
    };
    f.render_widget(
        Paragraph::new(tech_lines).block(t.panel_card_widget("TECHNICALS")).wrap(Wrap { trim: false }),
        right_chunks[1],
    );

    // Single-row stacked ONNX probability distribution
    let onnx_lines = if let Some(ref d) = state.inspect_data {
        if let Some(p) = d.ml_probs {
            let (pl, pn, pp) = (p[0] as f64, p[1] as f64, p[2] as f64);
            let inner_w = right_chunks[2].width.saturating_sub(2) as usize;
            let bar_w = right_chunks[2].width.saturating_sub(4).clamp(12, 48) as usize;
            let prob_hdr = if inner_w >= 41 {
                Line::from(vec![
                    Span::styled(format!("P(Up) {:4.1}%  ", pp * 100.0), t.positive()),
                    Span::styled(format!("P(Flat) {:4.1}%  ", pn * 100.0), t.label()),
                    Span::styled(format!("P(Down) {:4.1}%", pl * 100.0), t.label()),
                ])
            } else {
                Line::from(vec![
                    Span::styled(format!("P(Up) {:4.1}%  ", pp * 100.0), t.positive()),
                    Span::styled(format!("Flat {:4.1}%  ", pn * 100.0), t.label()),
                    Span::styled(format!("Dn {:4.1}%", pl * 100.0), t.label()),
                ])
            };
            let mut lines = vec![
                prob_hdr,
                Line::from(charts::stacked_prob_bar_spans(pp, pn, pl, bar_w, t)),
            ];
            let mut meta_spans = Vec::new();
            if let Some(mc) = d.ml_meta_confidence {
                meta_spans.push(Span::styled("MC% ", t.muted()));
                meta_spans.push(Span::styled(
                    format!("{:4.1}%", mc * 100.0),
                    if mc >= 0.50 { t.positive() } else { t.warning() },
                ));
            }
            if let Some(unc) = d.ml_uncertainty {
                if !meta_spans.is_empty() {
                    meta_spans.push(Span::styled("  ", t.muted()));
                }
                meta_spans.push(Span::styled("Unc ", t.muted()));
                meta_spans.push(Span::styled(format!("{unc:.3}"), t.label()));
            }
            if !meta_spans.is_empty() {
                lines.push(Line::from(meta_spans));
            }
            let mut model_spans = vec![Span::styled(
                format!("Model: {}", d.ml_model_id.as_deref().unwrap_or("production")),
                t.muted(),
            )];
            if let Some(ref c) = d.ml_contract {
                model_spans.push(Span::styled(
                    format!(" [{c}]"),
                    if c == "v2" { t.positive() } else { t.muted() },
                ));
            }
            lines.push(Line::from(model_spans));
            lines
        } else {
            vec![
                Line::from(Span::styled("No ONNX probabilities", t.muted())),
                Line::from(Span::styled(
                    "(need >=200 bars for v2, >=60 for v1)",
                    t.muted(),
                )),
                Line::from(Span::styled("Press [/] for live symbol.", t.muted())),
            ]
        }
    } else {
        vec![Line::from(Span::styled(
            "No ONNX data. Press [r] to refresh or [/] for live symbol.",
            t.muted(),
        ))]
    };
    f.render_widget(
        Paragraph::new(onnx_lines)
            .block(t.panel_card_widget("ONNX DISTRIBUTION"))
            .wrap(Wrap { trim: false }),
        right_chunks[2],
    );

    // Research SHAP Drivers & PIT Valuation
    let pit_row = state.screener_rows.iter().find(|r| r.symbol == state.active_ticker);
    let iw = right_chunks[3].width.saturating_sub(2) as usize;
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
            if r.rev_yoy.is_some() || r.earn_yoy.is_some() {
                ev_lines.push(Line::from(Span::styled(
                    format!(
                        "Rev YoY {} · Earn YoY {}",
                        r.rev_yoy.map(|v| format!("{:+.1}%", v * 100.0)).unwrap_or_else(|| "--".into()),
                        r.earn_yoy.map(|v| format!("{:+.1}%", v * 100.0)).unwrap_or_else(|| "--".into()),
                    ),
                    t.muted(),
                )));
            }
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
        right_chunks[3],
    );
}
