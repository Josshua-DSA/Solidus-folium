//! Native Spotify Dark Ratatui chart renderers using Unicode half-blocks (`▀`, `▄`, `█`, `│`).
//! Strictly locked to Spotify Dark palette tokens; safe on all viewport dimensions.

use folium_backtest::EquityPoint;
use folium_domain::{KseiFlowDelta, OhlcvBar};
use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;

use crate::theme::SpotifyTheme;

fn set_cell(buf: &mut Buffer, x: u16, y: u16, ch: char, style: Style) {
    if x < buf.area.x + buf.area.width && y < buf.area.y + buf.area.height {
        let cell = &mut buf[(x, y)];
        let mut s = [0u8; 4];
        cell.set_symbol(ch.encode_utf8(&mut s));
        cell.set_style(style);
    }
}

fn fill_bg(buf: &mut Buffer, rect: Rect, bg: Color) {
    if bg == Color::Reset {
        return;
    }
    for y in rect.y..rect.y.saturating_add(rect.height) {
        for x in rect.x..rect.x.saturating_add(rect.width) {
            if x < buf.area.x + buf.area.width && y < buf.area.y + buf.area.height {
                buf[(x, y)].set_bg(bg);
            }
        }
    }
}

fn fmt_compact_vol(v: i64) -> String {
    let av = v.abs() as f64;
    if av >= 1_000_000_000.0 {
        format!("{:.1}B", av / 1_000_000_000.0)
    } else if av >= 1_000_000.0 {
        format!("{:.1}M", av / 1_000_000.0)
    } else if av >= 1_000.0 {
        format!("{:.1}K", av / 1_000.0)
    } else {
        format!("{v}")
    }
}

fn fmt_compact_idr(v: f64) -> String {
    let av = v.abs();
    if av >= 1_000_000_000.0 {
        format!("{:.1}B", v / 1_000_000_000.0)
    } else if av >= 1_000_000.0 {
        format!("{:.1}M", v / 1_000_000.0)
    } else if av >= 1_000.0 {
        format!("{:.0}", v)
    } else {
        format!("{:.1}", v)
    }
}

/// Render a horizontal progress/utilization gauge bar as spans.
pub fn gauge_bar_string(pct: f64, width: usize) -> String {
    let w = width.clamp(4, 40);
    let filled = (((pct.clamp(0.0, 100.0) / 100.0) * (w as f64)).round() as usize).min(w);
    let empty = w.saturating_sub(filled);
    format!("{}{}", "█".repeat(filled), "░".repeat(empty))
}

/// Render a high-contrast two-span gauge bar (`━` filled, `─` track) with distinct colors.
pub fn gauge_bar_spans(
    pct: f64,
    width: usize,
    filled_style: Style,
    track_style: Style,
) -> Vec<Span<'static>> {
    let w = width.clamp(4, 40);
    let filled = (((pct.clamp(0.0, 100.0) / 100.0) * (w as f64)).round() as usize).min(w);
    let empty = w.saturating_sub(filled);
    let mut spans = Vec::with_capacity(2);
    if filled > 0 {
        spans.push(Span::styled("━".repeat(filled), filled_style));
    }
    if empty > 0 {
        spans.push(Span::styled("─".repeat(empty), track_style));
    }
    spans
}

/// Borderless half-block mini price area curve for the CMD spotlight card.
pub fn render_mini_price_sparkline(
    f: &mut Frame<'_>,
    area: Rect,
    bars: &[OhlcvBar],
    theme: &SpotifyTheme,
) {
    if area.width < 4 || area.height == 0 {
        return;
    }
    if bars.is_empty() {
        f.render_widget(
            Paragraph::new("  No local OHLCV bars for sparkline (PIT snapshot only)")
                .style(theme.muted()),
            area,
        );
        return;
    }

    let axis_w: u16 = if area.width >= 20 { 8 } else { 0 };
    let plot_w = area.width.saturating_sub(axis_w).max(1) as usize;
    let start = bars.len().saturating_sub(plot_w);
    let slice = &bars[start..];

    let mut min_px = f64::INFINITY;
    let mut max_px = f64::NEG_INFINITY;
    for b in slice {
        if b.close.is_finite() {
            min_px = min_px.min(b.close);
            max_px = max_px.max(b.close);
        }
    }
    if !min_px.is_finite() || !max_px.is_finite() {
        return;
    }
    if (max_px - min_px).abs() < 1e-6 {
        min_px = (min_px - 1.0).max(0.0);
        max_px += 1.0;
    }
    let span = (max_px - min_px).max(1e-6);

    let first_c = slice.first().map(|b| b.close).unwrap_or(0.0);
    let last_c = slice.last().map(|b| b.close).unwrap_or(0.0);
    let line_fg = if last_c >= first_c {
        theme.accent
    } else {
        theme.negative
    };
    let line_style = Style::default().fg(line_fg).bg(theme.panel);
    let sub_h = (area.height as usize) * 2;

    let buf = f.buffer_mut();
    fill_bg(buf, area, theme.panel);

    let n = slice.len().max(1);
    let x_offset = plot_w.saturating_sub(n);
    for (i, b) in slice.iter().enumerate() {
        if !b.close.is_finite() {
            continue;
        }
        let norm = ((b.close - min_px) / span).clamp(0.0, 1.0);
        let filled_sub = (norm * (sub_h.saturating_sub(1) as f64)).round() as usize + 1;
        let top_sr = sub_h.saturating_sub(filled_sub.min(sub_h));
        let cx = area.x + (x_offset + i) as u16;
        if cx >= area.x + plot_w as u16 {
            break;
        }
        for ry in 0..(area.height as usize) {
            let sr_t = ry * 2;
            let sr_b = sr_t + 1;
            let t_on = sr_t >= top_sr;
            let b_on = sr_b >= top_sr;
            let cy = area.y + ry as u16;
            if t_on && b_on {
                set_cell(buf, cx, cy, '█', line_style);
            } else if b_on {
                set_cell(buf, cx, cy, '▄', line_style);
            }
        }
    }

    if axis_w > 0 {
        let ax_x = area.x + plot_w as u16 + 1;
        let top_lbl = format!("{:>7}", fmt_compact_idr(max_px));
        let bot_lbl = format!("{:>7}", fmt_compact_idr(min_px));
        let st = theme.muted();
        for (i, ch) in top_lbl.chars().enumerate() {
            let px = ax_x + i as u16;
            if px < area.x + area.width {
                set_cell(buf, px, area.y, ch, st);
            }
        }
        if area.height >= 2 {
            for (i, ch) in bot_lbl.chars().enumerate() {
                let px = ax_x + i as u16;
                if px < area.x + area.width {
                    set_cell(buf, px, area.y + area.height - 1, ch, st);
                }
            }
        }
    }
}

/// Render half-block OHLC candlestick chart + bottom volume bars + SMA20 overlay + crosshair cursor.
#[allow(clippy::too_many_arguments)]
pub fn render_candlestick_chart(
    f: &mut Frame<'_>,
    area: Rect,
    title: &str,
    bars: &[OhlcvBar],
    sma20: &[Option<f64>],
    crosshair_idx: Option<usize>,
    theme: &SpotifyTheme,
    focused: bool,
) {
    let block = theme.panel_block_widget(title.trim(), focused);
    let inner = block.inner(area);
    f.render_widget(block, area);

    if inner.width < 6 || inner.height < 3 {
        return;
    }
    if bars.is_empty() {
        f.render_widget(
            Paragraph::new("  No local OHLCV bars stored for this symbol.").style(theme.muted()),
            inner,
        );
        return;
    }

    let show_tooltip = inner.height >= 6;
    let show_dates = inner.height >= 8;
    let show_axis = inner.width >= 26;
    let axis_w: u16 = if show_axis { 8 } else { 0 };
    let plot_w = inner.width.saturating_sub(axis_w).max(1) as usize;

    let selected_idx = crosshair_idx
        .map(|i| i.min(bars.len() - 1))
        .unwrap_or(bars.len() - 1);

    // Compute visible window keeping selected_idx in view
    let (vis_start, vis_end) = if bars.len() <= plot_w {
        (0, bars.len())
    } else if selected_idx + 1 >= plot_w {
        let end = (selected_idx + 1).max(plot_w).min(bars.len());
        (end - plot_w, end)
    } else {
        (0, plot_w)
    };
    let vis_bars = &bars[vis_start..vis_end];

    let tooltip_h: u16 = if show_tooltip { 1 } else { 0 };
    let date_h: u16 = if show_dates { 1 } else { 0 };
    let body_total_h = inner.height.saturating_sub(tooltip_h + date_h).max(1);
    let vol_h: u16 = if body_total_h >= 6 {
        (body_total_h / 4).clamp(1, 5)
    } else if body_total_h >= 4 {
        1
    } else {
        0
    };
    let price_h = body_total_h.saturating_sub(vol_h).max(1);

    let price_rect = Rect::new(
        inner.x,
        inner.y + tooltip_h,
        inner.width.saturating_sub(axis_w),
        price_h,
    );
    let vol_rect = Rect::new(
        inner.x,
        inner.y + tooltip_h + price_h,
        inner.width.saturating_sub(axis_w),
        vol_h,
    );

    // Tooltip row
    if show_tooltip {
        let sel = &bars[selected_idx];
        let sma_val = sma20.get(selected_idx).copied().flatten();
        let bull = sel.close >= sel.open;
        let chg_pct = if sel.open > 0.0 {
            ((sel.close / sel.open) - 1.0) * 100.0
        } else {
            0.0
        };
        let mut spans = vec![
            Span::styled(
                if crosshair_idx.is_some() { "◆ " } else { "● " },
                if crosshair_idx.is_some() {
                    theme.warning()
                } else {
                    theme.positive()
                },
            ),
            Span::styled(format!("{} ", sel.date), theme.header()),
            Span::styled(
                format!(
                    "O:{:.0} H:{:.0} L:{:.0} C:{:.0} ",
                    sel.open, sel.high, sel.low, sel.close
                ),
                if bull { theme.positive() } else { theme.negative() },
            ),
            Span::styled(
                format!("({:+.1}%) ", chg_pct),
                if bull { theme.positive() } else { theme.negative() },
            ),
            Span::styled(format!("V:{} ", fmt_compact_vol(sel.volume)), theme.label()),
        ];
        if let Some(sv) = sma_val {
            spans.push(Span::styled(format!("SMA20:{sv:.0}"), theme.warning()));
        }
        let tip_rect = Rect::new(inner.x, inner.y, inner.width, 1);
        f.render_widget(Paragraph::new(Line::from(spans)), tip_rect);
    }

    // Price range across visible bars and SMA20
    let mut min_px = f64::INFINITY;
    let mut max_px = f64::NEG_INFINITY;
    for (offset, b) in vis_bars.iter().enumerate() {
        if b.low.is_finite() {
            min_px = min_px.min(b.low);
        }
        if b.high.is_finite() {
            max_px = max_px.max(b.high);
        }
        if let Some(Some(sv)) = sma20.get(vis_start + offset) {
            if sv.is_finite() {
                min_px = min_px.min(*sv);
                max_px = max_px.max(*sv);
            }
        }
    }
    if !min_px.is_finite() || !max_px.is_finite() {
        min_px = 0.0;
        max_px = 1.0;
    }
    if (max_px - min_px).abs() < 1e-6 {
        min_px = (min_px - 1.0).max(0.0);
        max_px += 1.0;
    }
    let px_span = (max_px - min_px).max(1e-6);

    let sub_rows = (price_h as usize) * 2;
    let to_sub = |p: f64| -> usize {
        let norm = ((max_px - p) / px_span).clamp(0.0, 1.0);
        ((norm * (sub_rows.saturating_sub(1) as f64)).round() as usize)
            .min(sub_rows.saturating_sub(1))
    };

    let max_vol = vis_bars
        .iter()
        .map(|b| b.volume.max(0))
        .max()
        .unwrap_or(1)
        .max(1);

    let buf = f.buffer_mut();

    // Paint subtle crosshair vertical band first
    if let Some(ci) = crosshair_idx {
        if ci >= vis_start && ci < vis_end {
            let cx = price_rect.x + (ci - vis_start) as u16;
            let band_h = price_h + vol_h;
            fill_bg(buf, Rect::new(cx, price_rect.y, 1, band_h), theme.raised);
        }
    }

    // Draw candles, SMA20, and volume bars
    for (offset, bar) in vis_bars.iter().enumerate() {
        let bar_idx = vis_start + offset;
        let cx = price_rect.x + offset as u16;
        if cx >= price_rect.x + price_rect.width {
            break;
        }
        let is_cursor = crosshair_idx == Some(bar_idx);
        let cell_bg = if is_cursor && !theme.no_color {
            theme.raised
        } else {
            theme.panel
        };

        let bull = bar.close >= bar.open;
        let candle_fg = if bull { theme.accent } else { theme.negative };
        let candle_style = Style::default().fg(candle_fg).bg(cell_bg);
        let sma_style = Style::default().fg(theme.warning).bg(cell_bg);

        let hi = bar.high.max(bar.open).max(bar.close);
        let lo = bar.low.min(bar.open).min(bar.close);
        let body_hi = bar.open.max(bar.close);
        let body_lo = bar.open.min(bar.close);

        let wick_top = to_sub(hi);
        let wick_bot = to_sub(lo);
        let body_top = to_sub(body_hi);
        let body_bot = to_sub(body_lo);

        for ry in 0..(price_h as usize) {
            let sr_t = ry * 2;
            let sr_b = sr_t + 1;
            let t_body = sr_t >= body_top && sr_t <= body_bot;
            let b_body = sr_b >= body_top && sr_b <= body_bot;
            let t_wick = sr_t >= wick_top && sr_t <= wick_bot;
            let b_wick = sr_b >= wick_top && sr_b <= wick_bot;

            let cy = price_rect.y + ry as u16;
            if t_body && b_body {
                set_cell(buf, cx, cy, '█', candle_style);
            } else if t_body {
                set_cell(buf, cx, cy, '▀', candle_style);
            } else if b_body {
                set_cell(buf, cx, cy, '▄', candle_style);
            } else if t_wick || b_wick {
                set_cell(buf, cx, cy, '│', candle_style);
            }
        }

        // SMA20 overlay on non-body cells
        if let Some(Some(sv)) = sma20.get(bar_idx) {
            if sv.is_finite() {
                let sma_sr = to_sub(*sv);
                let ry = sma_sr / 2;
                let cy = price_rect.y + ry as u16;
                let sr_t = ry * 2;
                let sr_b = sr_t + 1;
                let has_body = (sr_t >= body_top && sr_t <= body_bot)
                    || (sr_b >= body_top && sr_b <= body_bot);
                if !has_body {
                    let has_wick = (sr_t >= wick_top && sr_t <= wick_bot)
                        || (sr_b >= wick_top && sr_b <= wick_bot);
                    let ch = if has_wick {
                        '┼'
                    } else if sma_sr % 2 == 0 {
                        '▀'
                    } else {
                        '▄'
                    };
                    set_cell(buf, cx, cy, ch, sma_style);
                }
            }
        }

        // Volume bars
        if vol_h > 0 && bar.volume > 0 {
            let vol_sub = (vol_h as usize) * 2;
            let vh = (((bar.volume as f64) / (max_vol as f64)) * (vol_sub as f64))
                .round()
                .clamp(1.0, vol_sub as f64) as usize;
            let top_sr = vol_sub.saturating_sub(vh);
            for ry in 0..(vol_h as usize) {
                let sr_t = ry * 2;
                let sr_b = sr_t + 1;
                let t_on = sr_t >= top_sr;
                let b_on = sr_b >= top_sr;
                let cy = vol_rect.y + ry as u16;
                if t_on && b_on {
                    set_cell(buf, cx, cy, '█', candle_style);
                } else if b_on {
                    set_cell(buf, cx, cy, '▄', candle_style);
                }
            }
        }
    }

    // Price axis labels on right
    if show_axis {
        let ax_x = inner.x + inner.width.saturating_sub(axis_w);
        let top_lbl = format!("{:>7}", fmt_compact_idr(max_px));
        let mid_lbl = format!("{:>7}", fmt_compact_idr((max_px + min_px) * 0.5));
        let bot_lbl = format!("{:>7}", fmt_compact_idr(min_px));
        let axis_style = theme.muted();

        let write_str = |buf: &mut Buffer, x: u16, y: u16, s: &str, st: Style| {
            for (i, ch) in s.chars().enumerate() {
                let px = x + i as u16;
                if px < inner.x + inner.width {
                    set_cell(buf, px, y, ch, st);
                }
            }
        };

        write_str(buf, ax_x + 1, price_rect.y, &top_lbl, axis_style);
        if price_h >= 3 {
            write_str(
                buf,
                ax_x + 1,
                price_rect.y + price_h / 2,
                &mid_lbl,
                axis_style,
            );
        }
        if price_h >= 2 {
            write_str(
                buf,
                ax_x + 1,
                price_rect.y + price_h - 1,
                &bot_lbl,
                axis_style,
            );
        }
        if vol_h > 0 {
            let v_lbl = format!("{:>7}", fmt_compact_vol(max_vol));
            write_str(buf, ax_x + 1, vol_rect.y, &v_lbl, axis_style);
        }
    }

    // Bottom date axis
    if show_dates {
        let dy = inner.y + inner.height - 1;
        let first_d = vis_bars.first().map(|b| b.date.as_str()).unwrap_or("");
        let last_d = vis_bars.last().map(|b| b.date.as_str()).unwrap_or("");
        let date_rect = Rect::new(inner.x, dy, inner.width.saturating_sub(axis_w), 1);
        let avail = date_rect.width as usize;
        let line_str = if avail >= first_d.len() + last_d.len() + 2 {
            let gap = avail - first_d.len() - last_d.len();
            format!("{first_d}{}{last_d}", " ".repeat(gap))
        } else {
            last_d.chars().take(avail).collect()
        };
        f.render_widget(Paragraph::new(line_str).style(theme.muted()), date_rect);
    }
}

fn resample_values(pts: &[EquityPoint], width: usize, use_drawdown: bool) -> Vec<f64> {
    if pts.is_empty() || width == 0 {
        return Vec::new();
    }
    if pts.len() == 1 {
        let v = if use_drawdown {
            pts[0].drawdown_pct
        } else {
            pts[0].equity_idr
        };
        return vec![v; width];
    }
    (0..width)
        .map(|col| {
            let idx = ((col * (pts.len() - 1)) / (width - 1).max(1)).min(pts.len() - 1);
            if use_drawdown {
                pts[idx].drawdown_pct
            } else {
                pts[idx].equity_idr
            }
        })
        .collect()
}

/// Render Equity Curve vs Benchmark Curve + Underwater Drawdown Chart.
pub fn render_equity_drawdown_chart(
    f: &mut Frame<'_>,
    area: Rect,
    title: &str,
    equity: &[EquityPoint],
    benchmark: &[EquityPoint],
    theme: &SpotifyTheme,
    focused: bool,
) {
    let block = theme.panel_block_widget(title.trim(), focused);
    let inner = block.inner(area);
    f.render_widget(block, area);

    if inner.width < 6 || inner.height < 3 {
        return;
    }
    if equity.is_empty() {
        f.render_widget(
            Paragraph::new("  No backtest equity curve available.").style(theme.muted()),
            inner,
        );
        return;
    }

    let show_legend = inner.height >= 5;
    let legend_h: u16 = if show_legend { 1 } else { 0 };
    let body_h = inner.height.saturating_sub(legend_h).max(2);
    let has_sep = body_h >= 5;
    let dd_h: u16 = if body_h >= 4 {
        (body_h / 3).clamp(1, 5)
    } else {
        0
    };
    let sep_h: u16 = if has_sep && dd_h > 0 { 1 } else { 0 };
    let eq_h = body_h.saturating_sub(dd_h + sep_h).max(1);

    let axis_w: u16 = if inner.width >= 26 { 9 } else { 0 };
    let plot_w = inner.width.saturating_sub(axis_w).max(1) as usize;

    let eq_vals = resample_values(equity, plot_w, false);
    let bm_vals = if benchmark.is_empty() {
        Vec::new()
    } else {
        resample_values(benchmark, plot_w, false)
    };
    let dd_vals = resample_values(equity, plot_w, true);

    let mut min_eq = f64::INFINITY;
    let mut max_eq = f64::NEG_INFINITY;
    for &v in eq_vals.iter().chain(bm_vals.iter()) {
        if v.is_finite() {
            min_eq = min_eq.min(v);
            max_eq = max_eq.max(v);
        }
    }
    if !min_eq.is_finite() || !max_eq.is_finite() {
        min_eq = 0.0;
        max_eq = 1.0;
    }
    if (max_eq - min_eq).abs() < 1e-6 {
        min_eq = (min_eq - 1.0).max(0.0);
        max_eq += 1.0;
    }
    let eq_span = (max_eq - min_eq).max(1e-6);

    let min_dd = dd_vals
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0_f64, f64::min)
        .min(-0.5);

    if show_legend {
        let start_d = equity.first().map(|p| p.date.as_str()).unwrap_or("");
        let end_d = equity.last().map(|p| p.date.as_str()).unwrap_or("");
        let spans = vec![
            Span::styled(" ━ ", theme.positive()),
            Span::styled("Equity  ", theme.label()),
            Span::styled("┈ ", theme.label()),
            Span::styled("Benchmark  ", theme.muted()),
            Span::styled("▌ ", theme.negative()),
            Span::styled(format!("MaxDD {min_dd:.1}%  "), theme.negative()),
            Span::styled(format!("{start_d}..{end_d}"), theme.muted()),
        ];
        f.render_widget(
            Paragraph::new(Line::from(spans)),
            Rect::new(inner.x, inner.y, inner.width, 1),
        );
    }

    let eq_y0 = inner.y + legend_h;
    let sep_y = eq_y0 + eq_h;
    let dd_y0 = sep_y + sep_h;
    let eq_sub = (eq_h as usize) * 2;
    let to_eq_sub = |v: f64| -> usize {
        let norm = ((max_eq - v) / eq_span).clamp(0.0, 1.0);
        ((norm * (eq_sub.saturating_sub(1) as f64)).round() as usize)
            .min(eq_sub.saturating_sub(1))
    };

    let buf = f.buffer_mut();

    // Plot benchmark + strategy equity
    for col in 0..plot_w {
        let cx = inner.x + col as u16;
        let bm_sr = bm_vals.get(col).copied().map(to_eq_sub);
        let eq_sr = eq_vals.get(col).copied().map(to_eq_sub);

        if let Some(bs) = bm_sr {
            let cy = eq_y0 + (bs / 2) as u16;
            let ch = if bs % 2 == 0 { '▀' } else { '▄' };
            set_cell(
                buf,
                cx,
                cy,
                ch,
                Style::default().fg(theme.text_secondary).bg(theme.panel),
            );
        }
        if let Some(es) = eq_sr {
            let cy = eq_y0 + (es / 2) as u16;
            match bm_sr {
                Some(bs) if bs / 2 == es / 2 && bs != es && !theme.no_color => {
                    // Top half vs bottom half distinct colors
                    if es < bs {
                        set_cell(
                            buf,
                            cx,
                            cy,
                            '▀',
                            Style::default().fg(theme.accent).bg(theme.text_secondary),
                        );
                    } else {
                        set_cell(
                            buf,
                            cx,
                            cy,
                            '▄',
                            Style::default().fg(theme.accent).bg(theme.text_secondary),
                        );
                    }
                }
                _ => {
                    let ch = if es % 2 == 0 { '▀' } else { '▄' };
                    set_cell(
                        buf,
                        cx,
                        cy,
                        ch,
                        Style::default().fg(theme.accent).bg(theme.panel),
                    );
                }
            }
        }
    }

    // Separator
    if sep_h > 0 {
        let sep_style = Style::default().fg(theme.border).bg(theme.panel);
        for col in 0..plot_w {
            set_cell(buf, inner.x + col as u16, sep_y, '─', sep_style);
        }
    }

    // Underwater drawdown area
    if dd_h > 0 {
        let dd_sub = (dd_h as usize) * 2;
        let dd_span = min_dd.abs().max(1e-6);
        let dd_style = Style::default().fg(theme.negative).bg(theme.panel);
        for col in 0..plot_w {
            let d = dd_vals.get(col).copied().unwrap_or(0.0).min(0.0);
            if d >= -1e-6 {
                continue;
            }
            let depth = (((d.abs() / dd_span) * (dd_sub as f64)).round() as usize).min(dd_sub);
            if depth == 0 {
                continue;
            }
            let cx = inner.x + col as u16;
            for ry in 0..(dd_h as usize) {
                let sr_t = ry * 2;
                let sr_b = sr_t + 1;
                let t_on = sr_t < depth;
                let b_on = sr_b < depth;
                let cy = dd_y0 + ry as u16;
                if t_on && b_on {
                    set_cell(buf, cx, cy, '█', dd_style);
                } else if t_on {
                    set_cell(buf, cx, cy, '▀', dd_style);
                }
            }
        }
    }

    // Axis labels
    if show_legend && axis_w > 0 {
        let ax_x = inner.x + inner.width.saturating_sub(axis_w);
        let write_str = |buf: &mut Buffer, x: u16, y: u16, s: &str, st: Style| {
            for (i, ch) in s.chars().enumerate() {
                let px = x + i as u16;
                if px < inner.x + inner.width {
                    set_cell(buf, px, y, ch, st);
                }
            }
        };
        write_str(
            buf,
            ax_x + 1,
            eq_y0,
            &format!("{:>8}", fmt_compact_idr(max_eq)),
            theme.muted(),
        );
        if eq_h >= 2 {
            write_str(
                buf,
                ax_x + 1,
                eq_y0 + eq_h - 1,
                &format!("{:>8}", fmt_compact_idr(min_eq)),
                theme.muted(),
            );
        }
        if dd_h > 0 {
            write_str(
                buf,
                ax_x + 1,
                dd_y0 + dd_h - 1,
                &format!("{:>7.1}%", min_dd),
                theme.negative(),
            );
        }
    }
}

/// Render 12-month KSEI flow delta bar chart (Smart-vs-Retail / Foreign 3M delta with zero axis).
pub fn render_ksei_bar_chart(
    f: &mut Frame<'_>,
    area: Rect,
    title: &str,
    ksei_rows: &[KseiFlowDelta],
    theme: &SpotifyTheme,
    focused: bool,
) {
    let block = theme.panel_block_widget(title.trim(), focused);
    let inner = block.inner(area);
    f.render_widget(block, area);

    if inner.width < 6 || inner.height < 3 {
        return;
    }
    if ksei_rows.is_empty() {
        f.render_widget(
            Paragraph::new("  No KSEI flow delta rows for this symbol.").style(theme.muted()),
            inner,
        );
        return;
    }

    let start = ksei_rows.len().saturating_sub(12);
    let rows = &ksei_rows[start..];

    let show_header = inner.height >= 5;
    let show_months = inner.height >= 6;
    let header_h: u16 = if show_header { 1 } else { 0 };
    let month_h: u16 = if show_months { 1 } else { 0 };
    let plot_h = inner.height.saturating_sub(header_h + month_h).max(1);

    if show_header {
        if let Some(last) = rows.last() {
            let spread = last.smart_vs_retail_d3m.unwrap_or(0.0) * 100.0;
            let fi = last.foreign_d3m.unwrap_or(0.0) * 100.0;
            let sp_st = if spread >= 0.0 {
                theme.positive()
            } else {
                theme.negative()
            };
            let spans = vec![
                Span::styled(format!(" PIT {} ", last.avail_date), theme.muted()),
                Span::styled("│ Smart-Retail 3M: ", theme.label()),
                Span::styled(
                    format!("{} {spread:+.2}%", if spread >= 0.0 { "▲" } else { "▼" }),
                    sp_st,
                ),
                Span::styled(format!(" │ Foreign 3M: {fi:+.2}%"), theme.label()),
            ];
            f.render_widget(
                Paragraph::new(Line::from(spans)),
                Rect::new(inner.x, inner.y, inner.width, 1),
            );
        }
    }

    let vals: Vec<f64> = rows
        .iter()
        .map(|r| {
            r.smart_vs_retail_d3m
                .or(r.foreign_d3m)
                .unwrap_or(0.0)
                * 100.0
        })
        .collect();
    let max_abs = vals
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(0.1);

    let axis_w: u16 = if inner.width >= 24 { 7 } else { 0 };
    let plot_w = inner.width.saturating_sub(axis_w).max(1) as usize;
    let plot_y0 = inner.y + header_h;

    let zero_row = (plot_h as usize) / 2;
    let up_rows = zero_row;
    let down_rows = (plot_h as usize).saturating_sub(zero_row + 1);

    let buf = f.buffer_mut();

    // Zero axis line
    let axis_style = Style::default().fg(theme.border_strong).bg(theme.panel);
    for col in 0..plot_w {
        set_cell(
            buf,
            inner.x + col as u16,
            plot_y0 + zero_row as u16,
            '─',
            axis_style,
        );
    }

    let n = vals.len().max(1);
    let slot_w = (plot_w / n).max(1);
    let bar_w = if slot_w >= 3 { slot_w - 1 } else { 1 }.min(4);

    for (idx, (&v, row)) in vals.iter().zip(rows.iter()).enumerate() {
        let base_col = idx * slot_w;
        if base_col >= plot_w {
            break;
        }
        let st = if v >= 0.0 {
            Style::default().fg(theme.accent).bg(theme.panel)
        } else {
            Style::default().fg(theme.negative).bg(theme.panel)
        };

        if v >= 0.0 && up_rows > 0 {
            let sub = up_rows * 2;
            let h = (((v / max_abs) * (sub as f64)).round() as usize).min(sub);
            for bx in 0..bar_w {
                let cx = inner.x + (base_col + bx) as u16;
                if cx >= inner.x + plot_w as u16 {
                    break;
                }
                for step in 0..up_rows {
                    let sr_b = step * 2 + 1;
                    let sr_t = step * 2 + 2;
                    let cy = plot_y0 + (zero_row - 1 - step) as u16;
                    if h >= sr_t {
                        set_cell(buf, cx, cy, '█', st);
                    } else if h >= sr_b {
                        set_cell(buf, cx, cy, '▄', st);
                    }
                }
            }
        } else if v < 0.0 && down_rows > 0 {
            let sub = down_rows * 2;
            let h = (((v.abs() / max_abs) * (sub as f64)).round() as usize).min(sub);
            for bx in 0..bar_w {
                let cx = inner.x + (base_col + bx) as u16;
                if cx >= inner.x + plot_w as u16 {
                    break;
                }
                for step in 0..down_rows {
                    let sr_t = step * 2 + 1;
                    let sr_b = step * 2 + 2;
                    let cy = plot_y0 + (zero_row + 1 + step) as u16;
                    if h >= sr_b {
                        set_cell(buf, cx, cy, '█', st);
                    } else if h >= sr_t {
                        set_cell(buf, cx, cy, '▀', st);
                    }
                }
            }
        }

        if show_months {
            let my = plot_y0 + plot_h;
            let m_lbl = row.date.get(5..7).unwrap_or("--");
            for (ci, ch) in m_lbl.chars().take(slot_w).enumerate() {
                let cx = inner.x + (base_col + ci) as u16;
                if cx < inner.x + plot_w as u16 {
                    set_cell(buf, cx, my, ch, theme.muted().bg(theme.panel));
                }
            }
        }
    }

    if axis_w > 0 {
        let ax_x = inner.x + inner.width.saturating_sub(axis_w);
        let write_str = |buf: &mut Buffer, x: u16, y: u16, s: &str, st: Style| {
            for (i, ch) in s.chars().enumerate() {
                let px = x + i as u16;
                if px < inner.x + inner.width {
                    set_cell(buf, px, y, ch, st);
                }
            }
        };
        write_str(
            buf,
            ax_x,
            plot_y0,
            &format!("{:+5.1}%", max_abs),
            theme.positive(),
        );
        write_str(buf, ax_x, plot_y0 + zero_row as u16, "  0.0%", theme.muted());
        if plot_h >= 3 {
            write_str(
                buf,
                ax_x,
                plot_y0 + plot_h - 1,
                &format!("{:-5.1}%", -max_abs),
                theme.negative(),
            );
        }
    }
    let _ = Modifier::BOLD;
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    fn sample_ohlcv(n: usize) -> Vec<OhlcvBar> {
        (0..n)
            .map(|i| {
                let base = 9000.0 + (i as f64) * 25.0 + ((i % 4) as f64 - 1.5) * 40.0;
                OhlcvBar {
                    date: format!("2026-01-{:02}", (i % 28) + 1),
                    ticker: "BBCA.JK".into(),
                    open: base,
                    high: base + 80.0,
                    low: base - 60.0,
                    close: if i % 3 == 0 { base - 20.0 } else { base + 35.0 },
                    volume: 1_000_000 + (i as i64) * 50_000,
                    log_return: Some(0.005),
                }
            })
            .collect()
    }

    fn sample_equity(n: usize) -> (Vec<EquityPoint>, Vec<EquityPoint>) {
        let mut eq = Vec::new();
        let mut bm = Vec::new();
        for i in 0..n {
            let e = 100_000_000.0 + (i as f64) * 400_000.0 - if i % 7 == 0 { 1_500_000.0 } else { 0.0 };
            let b = 100_000_000.0 + (i as f64) * 220_000.0;
            eq.push(EquityPoint {
                date: format!("2026-01-{:02}", (i % 28) + 1),
                equity_idr: e,
                drawdown_pct: if i % 7 == 0 { -3.5 } else { -0.8 },
            });
            bm.push(EquityPoint {
                date: format!("2026-01-{:02}", (i % 28) + 1),
                equity_idr: b,
                drawdown_pct: -1.2,
            });
        }
        (eq, bm)
    }

    fn sample_ksei() -> Vec<KseiFlowDelta> {
        (1..=12)
            .map(|m| KseiFlowDelta {
                symbol: "BBCA.JK".into(),
                code: "BBCA".into(),
                date: format!("2026-{m:02}-01"),
                avail_date: format!("2026-{m:02}-05"),
                sector: Some("Financials".into()),
                foreign_pct: 0.45,
                foreign_inst_pct: 0.40,
                local_inst_pct: 0.35,
                local_retail_pct: 0.20,
                foreign_d1m: Some(0.004),
                foreign_d3m: Some(if m % 2 == 0 { 0.012 } else { -0.008 }),
                foreign_inst_d1m: Some(0.003),
                local_retail_d1m: Some(-0.002),
                smart_vs_retail_d3m: Some(if m % 3 == 0 { -0.015 } else { 0.018 }),
            })
            .collect()
    }

    #[test]
    fn charts_render_normal_and_tiny_viewports_without_panics() {
        let theme = SpotifyTheme::new(false);
        let bars = sample_ohlcv(80);
        let sma20: Vec<Option<f64>> = bars.iter().map(|b| Some(b.close * 0.99)).collect();
        let (eq, bm) = sample_equity(60);
        let ksei = sample_ksei();

        for (w, h) in [(120, 36), (40, 14), (12, 5), (0, 0)] {
            let backend = TestBackend::new(w, h);
            let mut term = Terminal::new(backend).unwrap();
            term.draw(|f| {
                render_candlestick_chart(
                    f,
                    f.area(),
                    " CANDLES ",
                    &bars,
                    &sma20,
                    Some(40),
                    &theme,
                    true,
                );
            })
            .unwrap();

            term.draw(|f| {
                render_equity_drawdown_chart(
                    f,
                    f.area(),
                    " EQUITY ",
                    &eq,
                    &bm,
                    &theme,
                    true,
                );
            })
            .unwrap();

            term.draw(|f| {
                render_ksei_bar_chart(f, f.area(), " KSEI ", &ksei, &theme, false);
            })
            .unwrap();
        }
    }

    #[test]
    fn sparkline_and_gauge_spans_handle_all_sizes() {
        let theme = SpotifyTheme::new(false);
        let spans = gauge_bar_spans(0.0, 12, theme.positive(), theme.track_style());
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].content.chars().count(), 12);
        let half = gauge_bar_spans(50.0, 12, theme.warning(), theme.track_style());
        assert_eq!(half.len(), 2);
        assert_eq!(half[0].content.chars().count(), 6);
        assert_eq!(half[1].content.chars().count(), 6);

        let bars = sample_ohlcv(40);
        for (w, h) in [(60, 4), (20, 2), (4, 1), (0, 0)] {
            let backend = TestBackend::new(w, h);
            let mut term = Terminal::new(backend).unwrap();
            term.draw(|f| render_mini_price_sparkline(f, f.area(), &bars, &theme))
                .unwrap();
            term.draw(|f| render_mini_price_sparkline(f, f.area(), &[], &theme))
                .unwrap();
        }
    }

    #[test]
    fn charts_handle_empty_and_flat_series() {
        let theme = SpotifyTheme::new(false);
        let flat_bars = vec![OhlcvBar {
            date: "2026-01-01".into(),
            ticker: "BBCA.JK".into(),
            open: 9000.0,
            high: 9000.0,
            low: 9000.0,
            close: 9000.0,
            volume: 0,
            log_return: None,
        }];
        let backend = TestBackend::new(80, 20);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| {
            render_candlestick_chart(f, f.area(), " FLAT ", &flat_bars, &[None], Some(0), &theme, true);
        })
        .unwrap();
        term.draw(|f| {
            render_candlestick_chart(f, f.area(), " EMPTY ", &[], &[], None, &theme, true);
        })
        .unwrap();
        term.draw(|f| {
            render_equity_drawdown_chart(f, f.area(), " EMPTY ", &[], &[], &theme, false);
        })
        .unwrap();
        term.draw(|f| {
            render_ksei_bar_chart(f, f.area(), " EMPTY ", &[], &theme, false);
        })
        .unwrap();
    }
}
