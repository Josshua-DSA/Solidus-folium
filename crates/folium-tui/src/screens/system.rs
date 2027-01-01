use folium_domain::ModelTrack;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, Paragraph, Row, Table, Wrap};
use ratatui::Frame;

use crate::charts;
use crate::format::{
    fmt_contract_semver, fmt_idr_int, format_audit_details, short_str, visible_window,
};
use crate::state::TuiState;

pub fn draw_system(f: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let t = &state.theme;
    let banner_h: u16 = if area.height >= 18 { 3 } else { 2 };
    let top_chunks = Layout::default()
        .direction(Direction::Vertical)
        .spacing(1)
        .constraints([Constraint::Length(banner_h), Constraint::Min(6)])
        .split(area);

    let rs = &state.risk_status;
    let dd_lim = rs.max_drawdown_stop.abs().max(0.01);
    let dl_lim = rs.daily_loss_limit.abs().max(0.01);
    let dd_rem = (dd_lim - rs.drawdown_pct.abs()).max(0.0);
    let dl_rem = (dl_lim - rs.daily_pnl_pct.min(0.0).abs()).max(0.0);
    let min_d = state.market_date_range.0.as_deref().unwrap_or("--");
    let max_d = state.market_date_range.1.as_deref().unwrap_or("--");
    let snap_as_of = state.snapshot_meta.data_as_of.as_deref().unwrap_or("N/A");
    let prod_id = state
        .models
        .iter()
        .find(|m| m.track == ModelTrack::Production && m.stage == "production")
        .map(|m| m.version_id.as_str())
        .unwrap_or("momentum_fallback");
    let res_id = state
        .snapshot_meta
        .active_research_model_id
        .as_deref()
        .unwrap_or("none");

    let mut ks_hdr = vec![
        Span::styled("Live ", t.muted()),
        Span::styled(
            format!("..{max_d} ({} sym)", state.health_cache.ticker_count),
            t.label(),
        ),
        Span::styled(" · Snap ", t.muted()),
        Span::styled(
            snap_as_of.to_string(),
            if state.snapshot_meta.available {
                t.positive()
            } else {
                t.warning()
            },
        ),
        Span::styled(" · ", t.track_style()),
    ];
    if rs.kill_switch_active {
        ks_hdr.push(Span::styled(" LOCKED ", t.badge_negative()));
    } else {
        ks_hdr.extend(t.armed_badge_spans());
    }
    let mut banner_lines = vec![Line::from(ks_hdr)];
    if banner_h >= 3 {
        let mut prod_line = vec![
            Span::styled("Prod ", t.muted()),
            Span::styled(short_str(prod_id, 22), t.positive()),
        ];
        if let Some(cv) = fmt_contract_semver(state.health_cache.prod_model_contract.as_deref()) {
            let cv_st = if cv.starts_with("v2") {
                t.positive()
            } else {
                t.muted()
            };
            prod_line.push(Span::styled(format!(" [{cv}]"), cv_st));
        }
        prod_line.extend([
            Span::styled(" · Res ", t.muted()),
            Span::styled(short_str(res_id, 24), t.warning()),
            Span::styled(
                format!(" · Headroom DD {dd_rem:.1}% / Day {dl_rem:.1}%"),
                t.label(),
            ),
        ]);
        banner_lines.push(Line::from(prod_line));
    }
    f.render_widget(
        Paragraph::new(banner_lines).block(t.panel_card_widget("RETAIL READINESS")),
        top_chunks[0],
    );

    let body_area = top_chunks[1];
    let compact = area.width < 84;
    if compact {
        let reg_title = format!(
            "MODELS [{}/{}]",
            if state.models.is_empty() {
                0
            } else {
                state.system_selected_idx + 1
            },
            state.models.len()
        );
        let reg_block = t.panel_frame_widget(&reg_title, true);
        let reg_inner = reg_block.inner(body_area);
        let vp_models = reg_inner.height.saturating_sub(1) as usize;
        let (m_start, m_end) =
            visible_window(state.system_selected_idx, state.models.len(), vp_models);
        let hdr = Row::new([
            Cell::from("Version"),
            Cell::from("Trk"),
            Cell::from("Stg"),
            Cell::from(Line::from("AUC").right_aligned()),
        ])
        .style(t.table_header());
        let rows: Vec<Row<'_>> = state.models[m_start..m_end]
            .iter()
            .enumerate()
            .map(|(off, m)| {
                let idx = m_start + off;
                let selected = idx == state.system_selected_idx;
                let row_st = if selected {
                    t.row_selected()
                } else if idx % 2 == 0 {
                    t.row_even()
                } else {
                    t.row_odd()
                };
                let trk = if m.track == ModelTrack::Production {
                    "PRD"
                } else {
                    "RES"
                };
                Row::new([
                    Cell::from(short_str(&m.version_id, 14)).style(t.header()),
                    Cell::from(trk).style(if m.track == ModelTrack::Production {
                        t.label()
                    } else {
                        t.warning()
                    }),
                    Cell::from(short_str(&m.stage, 6)).style(t.muted()),
                    Cell::from(
                        Line::from(
                            m.oos_auc_ovr
                                .map(|v| format!("{v:.3}"))
                                .unwrap_or_else(|| "--".into()),
                        )
                        .right_aligned(),
                    )
                    .style(t.label()),
                ])
                .style(row_st)
            })
            .collect();
        let tbl = Table::new(
            rows,
            [
                Constraint::Min(12),
                Constraint::Length(4),
                Constraint::Length(6),
                Constraint::Length(5),
            ],
        )
        .column_spacing(1)
        .header(hdr)
        .block(reg_block);
        f.render_widget(tbl, body_area);
        return;
    }

    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .spacing(1)
        .constraints([Constraint::Percentage(54), Constraint::Percentage(46)])
        .split(body_area);

    let left_chunks = Layout::default()
        .direction(Direction::Vertical)
        .spacing(1)
        .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
        .split(cols[0]);

    let right_chunks = Layout::default()
        .direction(Direction::Vertical)
        .spacing(1)
        .constraints([Constraint::Percentage(54), Constraint::Percentage(46)])
        .split(cols[1]);

    // Left Top: Model Registry
    let reg_title = format!(
        "MODEL REGISTRY [{}/{}]",
        if state.models.is_empty() {
            0
        } else {
            state.system_selected_idx + 1
        },
        state.models.len()
    );
    let reg_block = t.panel_frame_widget(&reg_title, true);
    let reg_inner = reg_block.inner(left_chunks[0]);
    let vp_models = reg_inner.height.saturating_sub(1) as usize;
    let (m_start, m_end) = visible_window(state.system_selected_idx, state.models.len(), vp_models);

    let header = Row::new([
        Cell::from("Version ID"),
        Cell::from("Type"),
        Cell::from("Trk"),
        Cell::from("Stage"),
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
            let track_st = if m.track == ModelTrack::Production {
                t.label()
            } else {
                t.warning()
            };
            let stage_st = match m.stage.as_str() {
                "production" => t.positive(),
                "archived" | "rejected" => t.muted(),
                _ => t.warning(),
            };
            let vid = Line::from(vec![
                if selected {
                    Span::styled("▎", t.positive())
                } else {
                    Span::raw(" ")
                },
                Span::styled(short_str(&m.version_id, 24), t.header()),
            ]);
            Row::new([
                Cell::from(vid),
                Cell::from(short_str(&m.model_type, 8)).style(t.label()),
                Cell::from(if m.track == ModelTrack::Production {
                    "PROD"
                } else {
                    "RES"
                })
                .style(track_st),
                Cell::from(short_str(&m.stage, 10)).style(stage_st),
                Cell::from(
                    Line::from(
                        m.oos_auc_ovr
                            .map(|v| format!("{v:.3}"))
                            .unwrap_or_else(|| "--".into()),
                    )
                    .right_aligned(),
                )
                .style(t.label()),
                Cell::from(
                    Line::from(
                        m.oos_f1_macro
                            .map(|v| format!("{v:.3}"))
                            .unwrap_or_else(|| "--".into()),
                    )
                    .right_aligned(),
                )
                .style(t.label()),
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
            Constraint::Length(5),
            Constraint::Length(5),
        ],
    )
    .column_spacing(1)
    .header(header)
    .block(reg_block);
    f.render_widget(tbl, left_chunks[0]);

    // Left Bottom: Risk Audit Log
    if rs.recent_events.is_empty() {
        f.render_widget(
            Paragraph::new(vec![
                Line::from(Span::styled("No risk audit events recorded.", t.label())),
                Line::from(Span::styled(
                    "Press [K] to test Kill-Switch lockout & recovery audit.",
                    t.muted(),
                )),
            ])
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
                .style(if idx % 2 == 0 {
                    t.row_even()
                } else {
                    t.row_odd()
                })
            })
            .collect();
        let ev_tbl = Table::new(
            ev_rows,
            [
                Constraint::Length(14),
                Constraint::Length(7),
                Constraint::Length(14),
                Constraint::Min(14),
            ],
        )
        .column_spacing(1)
        .header(ev_hdr)
        .block(ev_block);
        f.render_widget(ev_tbl, left_chunks[1]);
    }

    // Right Top: Selected Model Scorecard with AUC edge diverging bars vs 0.50 random baseline
    let iw_r = right_chunks[0].width.saturating_sub(2) as usize;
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
            Span::styled(
                format!("  {} · op{}", m.runtime_format, m.opset_version),
                t.muted(),
            ),
        ]));
        let edge_txt = m
            .oos_auc_ovr
            .map(|a| format!("{a:.3} ({:+.3} vs rand)", a - 0.5))
            .unwrap_or_else(|| "--".into());
        det_lines.push(Line::from(vec![
            Span::styled("AUC ", t.muted()),
            Span::styled(edge_txt, t.header()),
            Span::styled(" · F1 ", t.muted()),
            Span::styled(
                m.oos_f1_macro
                    .map(|v| format!("{v:.3}"))
                    .unwrap_or_else(|| "--".into()),
                t.label(),
            ),
            Span::styled(" · LL ", t.muted()),
            Span::styled(
                m.oos_log_loss
                    .map(|v| format!("{v:.3}"))
                    .unwrap_or_else(|| "--".into()),
                t.label(),
            ),
        ]));

        det_lines.push(t.section_divider("MODEL AUC EDGE (VS 0.50)", iw_r));
        let max_edge = state
            .models
            .iter()
            .filter_map(|mm| mm.oos_auc_ovr.map(|a| (a - 0.5).abs()))
            .fold(0.0_f64, f64::max)
            .max(0.10);
        let lbl_w = iw_r.saturating_sub(24).clamp(8, 16);
        let half_w = iw_r.saturating_sub(lbl_w + 10).div_ceil(2).clamp(3, 10);
        for mm in state.models.iter().take(4) {
            if let Some(auc) = mm.oos_auc_ovr {
                det_lines.push(charts::signed_bar_line(
                    &mm.version_id,
                    auc - 0.5,
                    max_edge,
                    "",
                    lbl_w,
                    half_w,
                    t,
                ));
            }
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
        det_lines.push(Line::from(Span::styled(
            format!(
                "Schema {} · Art {} · {}",
                m.feature_schema_hash.chars().take(8).collect::<String>(),
                m.artifact_sha256.chars().take(8).collect::<String>(),
                m.created_at.chars().take(10).collect::<String>()
            ),
            t.muted(),
        )));
    } else {
        det_lines.push(Line::from(Span::styled(
            "No models registered in folium_state.db.",
            t.muted(),
        )));
    }
    f.render_widget(
        Paragraph::new(det_lines)
            .block(t.panel_card_widget("SELECTED MODEL SCORECARD"))
            .wrap(Wrap { trim: false }),
        right_chunks[0],
    );

    // Right Bottom: Data Coverage & Survivorship Diagnostics
    let iw_c = right_chunks[1].width.saturating_sub(2) as usize;
    let gauge_w = iw_c.saturating_sub(24).clamp(6, 16);
    let cov_pct = ((state.health_cache.ticker_count as f64) / 500.0 * 100.0).min(100.0);
    let cov_st = if cov_pct >= 60.0 {
        t.positive()
    } else if cov_pct >= 20.0 {
        t.warning()
    } else {
        t.negative_glyph()
    };
    let mut cov_line = vec![
        Span::styled("IDX500 Live ", t.muted()),
        Span::styled(format!("{:>3}/500 ", state.health_cache.ticker_count), t.header()),
    ];
    cov_line.extend(charts::gauge_bar_spans(cov_pct, gauge_w, cov_st, t.track_style()));

    let built_short = state
        .snapshot_meta
        .built_at_utc
        .as_deref()
        .map(|s| s.chars().take(16).collect::<String>().replace('T', " "))
        .unwrap_or_else(|| "--".into());
    let surv = state
        .snapshot_meta
        .idx_survivorship_note
        .as_deref()
        .unwrap_or("No survivorship metadata recorded.");

    let gov_lines = vec![
        Line::from(cov_line),
        Line::from(Span::styled(
            format!(
                "Market {} rows ({min_d}..{max_d})",
                fmt_idr_int(state.health_cache.price_rows as f64)
            ),
            t.label(),
        )),
        Line::from(vec![
            Span::styled("Snapshot ", t.muted()),
            Span::styled(
                snap_as_of.to_string(),
                if state.snapshot_meta.available {
                    t.positive()
                } else {
                    t.warning()
                },
            ),
            Span::styled(format!(" · Built {built_short}"), t.muted()),
        ]),
        Line::from(vec![
            Span::styled("Res Model ", t.muted()),
            Span::styled(res_id.to_string(), t.header()),
        ]),
        Line::from(Span::styled(surv.replace('\u{2014}', "-"), t.muted())),
    ];

    f.render_widget(
        Paragraph::new(gov_lines)
            .block(t.panel_card_widget("DATA COVERAGE & SURVIVORSHIP"))
            .wrap(Wrap { trim: false }),
        right_chunks[1],
    );
}
