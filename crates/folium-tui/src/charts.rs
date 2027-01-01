//! High-craft Obsidian Emerald Ratatui chart renderers:
//! - Unicode Braille 2x4 subpixel canvas with integer Bresenham interpolation
//! - Polished OHLC candlesticks with subtle #282828 gridlines & volume separator
//! - Dual-plane Equity vs Benchmark + underwater drawdown
//! - Single-row stacked probability bar, diverging SHAP driver bars, confidence pips, micro-sparks
//!
//! Safe on all viewport dimensions down to 0x0.

use folium_backtest::EquityPoint;
use folium_domain::{KseiFlowDelta, OhlcvBar};
use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::{Color, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;

use crate::theme::ObsidianTheme;

const BRAILLE_DOT: [[u8; 4]; 2] = [
    [0x01, 0x02, 0x04, 0x40], // left column: dots 1, 2, 3, 7
    [0x08, 0x10, 0x20, 0x80], // right column: dots 4, 5, 6, 8
];

const SPARK_CHARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// 2x4 subpixel Unicode Braille drawing surface (`U+2800..U+28FF`).
pub struct BrailleCanvas {
    pub w: usize,
    pub h: usize,
    cells: Vec<u8>,
}

impl BrailleCanvas {
    pub fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            cells: vec![0; w.saturating_mul(h)],
        }
    }

    pub fn pixel_w(&self) -> usize {
        self.w.saturating_mul(2)
    }

    pub fn pixel_h(&self) -> usize {
        self.h.saturating_mul(4)
    }

    pub fn set(&mut self, px: usize, py: usize) {
        let cx = px / 2;
        let cy = py / 4;
        if cx < self.w && cy < self.h {
            self.cells[cy * self.w + cx] |= BRAILLE_DOT[px % 2][py % 4];
        }
    }

    pub fn line(&mut self, mut x0: i32, mut y0: i32, x1: i32, y1: i32) {
        let dx = (x1 - x0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let dy = -(y1 - y0).abs();
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        let pw = self.pixel_w() as i32;
        let ph = self.pixel_h() as i32;
        if pw == 0 || ph == 0 {
            return;
        }
        loop {
            if x0 >= 0 && y0 >= 0 && x0 < pw && y0 < ph {
                self.set(x0 as usize, y0 as usize);
            }
            if x0 == x1 && y0 == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x0 += sx;
            }
            if e2 <= dx {
                err += dx;
                y0 += sy;
            }
        }
    }

    pub fn bits(&self, cx: usize, cy: usize) -> u8 {
        if cx < self.w && cy < self.h {
            self.cells[cy * self.w + cx]
        } else {
            0
        }
    }

    pub fn glyph(&self, cx: usize, cy: usize) -> char {
        let b = self.bits(cx, cy);
        if b == 0 {
            ' '
        } else {
            char::from_u32(0x2800 | (b as u32)).unwrap_or(' ')
        }
    }
}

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

fn write_str_clip(buf: &mut Buffer, x: u16, y: u16, max_x: u16, s: &str, st: Style) {
    for (i, ch) in s.chars().enumerate() {
        let px = x.saturating_add(i as u16);
        if px < max_x {
            set_cell(buf, px, y, ch, st);
        } else {
            break;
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

fn resample_f64(vals: &[f64], width: usize) -> Vec<f64> {
    if vals.is_empty() || width == 0 {
        return Vec::new();
    }
    if vals.len() == 1 {
        return vec![vals[0]; width];
    }
    (0..width)
        .map(|i| {
            let pos = (i as f64) * ((vals.len() - 1) as f64) / ((width - 1).max(1) as f64);
            let lo = pos.floor() as usize;
            let hi = (lo + 1).min(vals.len() - 1);
            let frac = pos - (lo as f64);
            vals[lo] * (1.0 - frac) + vals[hi] * frac
        })
        .collect()
}

/// Render a horizontal progress/utilization gauge bar string (`█`/`░`).
pub fn gauge_bar_string(pct: f64, width: usize) -> String {
    let w = width.clamp(4, 40);
    let filled = (((pct.clamp(0.0, 100.0) / 100.0) * (w as f64)).round() as usize).min(w);
    let empty = w.saturating_sub(filled);
    format!("{}{}", "█".repeat(filled), "░".repeat(empty))
}

/// Render a high-contrast two-span gauge bar (`━` filled, `─` track).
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

/// Largest-remainder segment allocator guaranteeing returned counts sum to exact `width`.
/// When `min_one_idx` points to a positive-weight segment that rounded to 0, steals 1 cell from the largest donor (>1).
fn allocate_segments(weights: &[f64], width: usize, min_one_idx: Option<usize>) -> Vec<usize> {
    if weights.is_empty() || width == 0 {
        return vec![0; weights.len()];
    }
    let clean: Vec<f64> = weights
        .iter()
        .map(|&v| if v.is_finite() { v.max(0.0) } else { 0.0 })
        .collect();
    let total: f64 = clean.iter().sum();
    if total <= 1e-9 {
        return vec![0; weights.len()];
    }

    let raw: Vec<f64> = clean.iter().map(|&v| (v / total) * (width as f64)).collect();
    let mut counts: Vec<usize> = raw.iter().map(|&r| r.floor() as usize).collect();
    let assigned: usize = counts.iter().sum();
    let mut rem = width.saturating_sub(assigned);
    let mut fracs: Vec<(usize, f64)> = raw
        .iter()
        .enumerate()
        .map(|(i, &r)| (i, r - r.floor()))
        .collect();
    fracs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut k = 0usize;
    while rem > 0 {
        counts[fracs[k % weights.len()].0] += 1;
        rem -= 1;
        k += 1;
    }

    if let Some(idx) = min_one_idx {
        if idx < weights.len() && clean[idx] > 1e-9 && counts[idx] == 0 && width >= 2 {
            if let Some((donor, _)) = counts
                .iter()
                .enumerate()
                .filter(|&(j, &c)| j != idx && c > 1)
                .max_by_key(|&(_, &c)| c)
            {
                counts[donor] -= 1;
                counts[idx] += 1;
            }
        }
    }
    counts
}

/// Single-row 3-segment stacked probability bar (`PROFIT | NEUTRAL | LOSS`) summing to exact `width`.
pub fn stacked_prob_bar_spans(
    profit: f64,
    neutral: f64,
    loss: f64,
    width: usize,
    theme: &ObsidianTheme,
) -> Vec<Span<'static>> {
    let w = width.clamp(6, 60);
    let counts = allocate_segments(&[profit, neutral, loss], w, None);
    if counts.iter().sum::<usize>() == 0 {
        return vec![Span::styled("─".repeat(w), theme.track_style())];
    }

    let styles = [
        Style::default().fg(theme.accent),
        theme.track_style(),
        theme.negative_glyph(),
    ];
    let glyphs = if theme.no_color {
        ['█', '▒', '░']
    } else {
        ['━', '━', '━']
    };
    let mut out = Vec::with_capacity(3);
    for idx in 0..3 {
        if counts[idx] > 0 {
            out.push(Span::styled(glyphs[idx].to_string().repeat(counts[idx]), styles[idx]));
        }
    }
    out
}

/// Inline range meter (`SL ━━━━●──── TP` or `BBL ━━━●── BBU`) highlighting extreme positions.
pub fn render_range_meter_spans(
    low: f64,
    current: f64,
    high: f64,
    width: usize,
    left_label: &str,
    right_label: &str,
    theme: &ObsidianTheme,
) -> Vec<Span<'static>> {
    let w = width.clamp(5, 40);
    let (norm, pos) = if !low.is_finite() || !current.is_finite() || !high.is_finite() || high <= low {
        (0.5_f64, w / 2)
    } else {
        let n = ((current - low) / (high - low)).clamp(0.0, 1.0);
        let p = ((n * (w.saturating_sub(1) as f64)).round() as usize).min(w - 1);
        (n, p)
    };
    let at_extreme = !(0.1..=0.9).contains(&norm);
    let left_st = if at_extreme {
        theme.track_style()
    } else {
        Style::default().fg(theme.accent)
    };
    let marker_st = if at_extreme {
        theme.warning()
    } else {
        Style::default().fg(theme.accent_hover)
    };

    let mut spans = Vec::with_capacity(5);
    spans.push(Span::styled(format!("{left_label} "), theme.muted()));
    if pos > 0 {
        spans.push(Span::styled("━".repeat(pos), left_st));
    }
    spans.push(Span::styled("●", marker_st));
    let right_len = w.saturating_sub(pos + 1);
    if right_len > 0 {
        spans.push(Span::styled("─".repeat(right_len), theme.track_style()));
    }
    spans.push(Span::styled(format!(" {right_label}"), theme.muted()));
    spans
}

/// Stacked KSEI ownership cohort bar (`Foreign Inst | Local Inst | Local Retail | Other`).
pub fn ksei_ownership_bar_spans(
    ksei: &KseiFlowDelta,
    width: usize,
    theme: &ObsidianTheme,
) -> Vec<Span<'static>> {
    let w = width.clamp(8, 48);
    let fi = if ksei.foreign_inst_pct.is_finite() {
        ksei.foreign_inst_pct.max(0.0)
    } else {
        0.0
    };
    let li = if ksei.local_inst_pct.is_finite() {
        ksei.local_inst_pct.max(0.0)
    } else {
        0.0
    };
    let lr = if ksei.local_retail_pct.is_finite() {
        ksei.local_retail_pct.max(0.0)
    } else {
        0.0
    };
    if fi + li + lr <= 1e-9 {
        return vec![Span::styled("─".repeat(w), theme.track_style())];
    }
    let scale = if fi.max(li).max(lr) > 1.05 { 100.0 } else { 1.0 };
    let other = (scale - (fi + li + lr)).max(0.0);
    let counts = allocate_segments(&[fi, li, lr, other], w, None);
    let styles = [
        Style::default().fg(theme.accent),
        Style::default().fg(theme.warning),
        theme.muted(),
        theme.track_style(),
    ];
    let glyphs = if theme.no_color {
        ['█', '▓', '▒', '░']
    } else {
        ['━', '━', '━', '━']
    };
    let mut out = Vec::with_capacity(4);
    for idx in 0..4 {
        if counts[idx] > 0 {
            out.push(Span::styled(glyphs[idx].to_string().repeat(counts[idx]), styles[idx]));
        }
    }
    out
}

/// Compact factor pillar progress line (`QUAL ━━━━━━━── 18.4%`).
pub fn factor_pillar_line(
    label: &str,
    pct_score: Option<f64>,
    raw_value: &str,
    label_w: usize,
    bar_w: usize,
    theme: &ObsidianTheme,
) -> Line<'static> {
    let lw = label_w.clamp(3, 16);
    let bw = bar_w.clamp(4, 30);
    let lbl: String = if label.chars().count() > lw {
        label.chars().take(lw).collect()
    } else {
        format!("{label:<lw$}")
    };
    let (score, bar_st, val_st) = match pct_score.filter(|v| v.is_finite()) {
        Some(s) => {
            let c = s.clamp(0.0, 100.0);
            let st = if c >= 65.0 {
                theme.positive()
            } else if c >= 35.0 {
                theme.warning()
            } else {
                theme.negative_glyph()
            };
            (c, st, theme.label())
        }
        None => (0.0, theme.track_style(), theme.muted()),
    };
    let mut spans = vec![Span::styled(format!("{lbl} "), theme.muted())];
    spans.extend(gauge_bar_spans(score, bw, bar_st, theme.track_style()));
    spans.push(Span::styled(format!(" {raw_value}"), val_st));
    Line::from(spans)
}

/// Zero-centered diverging bar line for fold returns (`unit = "%"`) or AUC edge vs 0.50 (`unit = ""`).
pub fn signed_bar_line(
    label: &str,
    value: f64,
    max_abs: f64,
    unit: &str,
    label_w: usize,
    half_bar_w: usize,
    theme: &ObsidianTheme,
) -> Line<'static> {
    let lw = label_w.clamp(4, 24);
    let hw = half_bar_w.clamp(2, 16);
    let trunc_name: String = if label.chars().count() > lw {
        let mut s: String = label.chars().take(lw.saturating_sub(1)).collect();
        s.push('.');
        s
    } else {
        label.to_string()
    };
    let lbl = format!("{trunc_name:<lw$} ");

    let val = if value.is_finite() { value } else { 0.0 };
    let denom = if max_abs.is_finite() && max_abs > 1e-9 {
        max_abs
    } else {
        1.0
    };
    let len = (((val.abs() / denom) * (hw as f64)).round() as usize)
        .min(hw)
        .max(usize::from(val.abs() > 1e-9));
    let val_txt = if unit == "%" {
        format!(" {val:+.1}%")
    } else {
        format!(" {val:+.3}{unit}")
    };

    let mut spans = vec![Span::styled(lbl, theme.label())];
    if val >= 0.0 {
        spans.push(Span::raw(" ".repeat(hw)));
        spans.push(Span::styled("│", theme.track_style()));
        spans.push(Span::styled("━".repeat(len), Style::default().fg(theme.accent)));
        spans.push(Span::raw(" ".repeat(hw.saturating_sub(len))));
        spans.push(Span::styled(val_txt, theme.positive()));
    } else {
        spans.push(Span::raw(" ".repeat(hw.saturating_sub(len))));
        spans.push(Span::styled("━".repeat(len), theme.negative_glyph()));
        spans.push(Span::styled("│", theme.track_style()));
        spans.push(Span::raw(" ".repeat(hw)));
        spans.push(Span::styled(val_txt, theme.label()));
    }
    Line::from(spans)
}

/// Stacked capital allocation bar (`Net Deployed | Risk-at-Stop | Free Cash`) preserving thin non-zero stop risk.
pub fn capital_bar_spans(
    deployed_equity: f64,
    free_cash: f64,
    risk_at_stop: f64,
    width: usize,
    theme: &ObsidianTheme,
) -> Vec<Span<'static>> {
    let w = width.clamp(8, 48);
    let dep = if deployed_equity.is_finite() {
        deployed_equity.max(0.0)
    } else {
        0.0
    };
    let cash = if free_cash.is_finite() {
        free_cash.max(0.0)
    } else {
        0.0
    };
    let risk = if risk_at_stop.is_finite() {
        risk_at_stop.max(0.0)
    } else {
        0.0
    };
    let net_dep = (dep - risk).max(0.0);
    if net_dep + risk + cash <= 1e-9 {
        return vec![Span::styled("─".repeat(w), theme.track_style())];
    }
    let counts = allocate_segments(&[net_dep, risk, cash], w, Some(1));
    let styles = [
        Style::default().fg(theme.accent),
        theme.negative_glyph(),
        theme.track_style(),
    ];
    let glyphs = if theme.no_color {
        ['█', '▓', '░']
    } else {
        ['━', '━', '━']
    };
    let mut out = Vec::with_capacity(3);
    for idx in 0..3 {
        if counts[idx] > 0 {
            out.push(Span::styled(glyphs[idx].to_string().repeat(counts[idx]), styles[idx]));
        }
    }
    out
}

/// Zero-centered diverging SHAP driver impact bar (`label  ━━━│     -0.06`).
pub fn shap_driver_line(
    name: &str,
    value: f64,
    max_abs: f64,
    label_w: usize,
    half_bar_w: usize,
    theme: &ObsidianTheme,
) -> Line<'static> {
    let lw = label_w.clamp(4, 24);
    let hw = half_bar_w.clamp(2, 16);
    let trunc_name: String = if name.chars().count() > lw {
        let mut s: String = name.chars().take(lw.saturating_sub(1)).collect();
        s.push('.');
        s
    } else {
        name.to_string()
    };
    let lbl = format!("{trunc_name:<lw$} ");

    let val = if value.is_finite() { value } else { 0.0 };
    let denom = if max_abs.is_finite() && max_abs > 1e-9 {
        max_abs
    } else {
        1.0
    };
    let len = (((val.abs() / denom) * (hw as f64)).round() as usize)
        .min(hw)
        .max(usize::from(val.abs() > 1e-9));

    let mut spans = vec![Span::styled(lbl, theme.label())];
    if val >= 0.0 {
        spans.push(Span::raw(" ".repeat(hw)));
        spans.push(Span::styled("│", theme.track_style()));
        spans.push(Span::styled("━".repeat(len), Style::default().fg(theme.accent)));
        spans.push(Span::raw(" ".repeat(hw.saturating_sub(len))));
        spans.push(Span::styled(format!(" {val:+.2}"), theme.positive()));
    } else {
        spans.push(Span::raw(" ".repeat(hw.saturating_sub(len))));
        spans.push(Span::styled("━".repeat(len), theme.negative_glyph()));
        spans.push(Span::styled("│", theme.track_style()));
        spans.push(Span::raw(" ".repeat(hw)));
        spans.push(Span::styled(format!(" {val:+.2}"), theme.label()));
    }
    Line::from(spans)
}

/// 5-pip confidence indicator (`●●●●○`).
pub fn confidence_pips_spans(level: u8, max_level: u8, theme: &ObsidianTheme) -> Vec<Span<'static>> {
    let max_l = max_level.clamp(1, 5);
    let lvl = level.min(max_l);
    let mut spans = Vec::with_capacity(2);
    if lvl > 0 {
        spans.push(Span::styled("●".repeat(lvl as usize), theme.warning()));
    }
    if lvl < max_l {
        spans.push(Span::styled(
            "○".repeat((max_l - lvl) as usize),
            theme.track_style(),
        ));
    }
    spans
}

/// Compact inline micro-sparkline (`▁▂▃▄▅▆▇█`) for table rows.
pub fn micro_spark_string(vals: &[f64], width: usize) -> String {
    let finite: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() || width == 0 {
        return " ".repeat(width);
    }
    let resampled = resample_f64(&finite, width);
    let mut mn = f64::INFINITY;
    let mut mx = f64::NEG_INFINITY;
    for &v in &resampled {
        mn = mn.min(v);
        mx = mx.max(v);
    }
    let span = mx - mn;
    resampled
        .into_iter()
        .map(|v| {
            if span.abs() < 1e-9 {
                SPARK_CHARS[3]
            } else {
                let idx = (((v - mn) / span).clamp(0.0, 1.0) * 7.0).round() as usize;
                SPARK_CHARS[idx.min(7)]
            }
        })
        .collect()
}

/// High-resolution 2x4 Braille line chart supporting single and dual-plane series with zero bg artifacts.
#[allow(clippy::too_many_arguments)]
pub fn render_braille_line_chart(
    f: &mut Frame<'_>,
    area: Rect,
    primary: &[f64],
    secondary: Option<&[f64]>,
    primary_fg: Color,
    secondary_fg: Color,
    theme: &ObsidianTheme,
) {
    if area.width < 4 || area.height == 0 {
        return;
    }
    let prim_clean: Vec<f64> = primary.iter().copied().filter(|v| v.is_finite()).collect();
    if prim_clean.is_empty() {
        f.render_widget(
            Paragraph::new(" No series data cached").style(theme.muted()),
            area,
        );
        return;
    }
    let sec_clean: Vec<f64> = secondary
        .map(|s| s.iter().copied().filter(|v| v.is_finite()).collect())
        .unwrap_or_default();

    let axis_w: u16 = if area.width >= 20 { 8 } else { 0 };
    let plot_w = area.width.saturating_sub(axis_w).max(1) as usize;
    let plot_h = area.height as usize;

    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in prim_clean.iter().chain(sec_clean.iter()) {
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    if (max_v - min_v).abs() < 1e-6 {
        min_v = (min_v - 1.0).max(0.0);
        max_v += 1.0;
    }
    let span = (max_v - min_v).max(1e-6);

    let mut c_prim = BrailleCanvas::new(plot_w, plot_h);
    let mut c_sec = BrailleCanvas::new(plot_w, plot_h);
    let pw = c_prim.pixel_w();
    let ph = c_prim.pixel_h();

    let to_py = |v: f64| -> i32 {
        let norm = ((max_v - v) / span).clamp(0.0, 1.0);
        (norm * (ph.saturating_sub(1) as f64)).round() as i32
    };

    let p_pts = resample_f64(&prim_clean, pw);
    let mut last_dot: Option<(usize, usize)> = None;
    for (x, &v) in p_pts.iter().enumerate() {
        let y = to_py(v);
        if x == 0 {
            c_prim.set(0, y.clamp(0, ph.saturating_sub(1) as i32) as usize);
        } else {
            let prev_y = to_py(p_pts[x - 1]);
            c_prim.line((x - 1) as i32, prev_y, x as i32, y);
        }
        if x + 1 == p_pts.len() {
            last_dot = Some((x / 2, (y.clamp(0, ph.saturating_sub(1) as i32) as usize) / 4));
        }
    }

    if !sec_clean.is_empty() {
        let s_pts = resample_f64(&sec_clean, pw);
        for (x, &v) in s_pts.iter().enumerate() {
            let y = to_py(v);
            if x == 0 {
                c_sec.set(0, y.clamp(0, ph.saturating_sub(1) as i32) as usize);
            } else {
                let prev_y = to_py(s_pts[x - 1]);
                c_sec.line((x - 1) as i32, prev_y, x as i32, y);
            }
        }
    }

    let buf = f.buffer_mut();
    fill_bg(buf, area, theme.panel);

    let bg = theme.panel;
    let term_dot = if sec_clean.is_empty() { last_dot } else { None };
    for cy in 0..plot_h {
        for cx in 0..plot_w {
            let pb = c_prim.bits(cx, cy);
            let sb = c_sec.bits(cx, cy);
            let combined = pb | sb;
            if combined == 0 {
                continue;
            }
            let ch = char::from_u32(0x2800 | (combined as u32)).unwrap_or(' ');
            let fg = if theme.no_color {
                Color::Reset
            } else if term_dot == Some((cx, cy)) && primary_fg == theme.accent {
                theme.accent_hover
            } else if pb != 0 {
                primary_fg
            } else {
                secondary_fg
            };
            set_cell(
                buf,
                area.x + cx as u16,
                area.y + cy as u16,
                ch,
                Style::default().fg(fg).bg(bg),
            );
        }
    }

    if axis_w > 0 {
        let ax_x = area.x + plot_w as u16 + 1;
        let max_x = area.x + area.width;
        write_str_clip(
            buf,
            ax_x,
            area.y,
            max_x,
            &format!("{:>7}", fmt_compact_idr(max_v)),
            theme.muted(),
        );
        if plot_h >= 2 {
            write_str_clip(
                buf,
                ax_x,
                area.y + area.height - 1,
                max_x,
                &format!("{:>7}", fmt_compact_idr(min_v)),
                theme.muted(),
            );
        }
    }
}

/// Borderless Braille price curve for the CMD spotlight card.
pub fn render_mini_price_sparkline(
    f: &mut Frame<'_>,
    area: Rect,
    bars: &[OhlcvBar],
    theme: &ObsidianTheme,
) {
    if area.width < 4 || area.height == 0 {
        return;
    }
    if bars.is_empty() {
        f.render_widget(
            Paragraph::new(" No local OHLCV bars (press [/] for live symbol)").style(theme.muted()),
            area,
        );
        return;
    }
    let closes: Vec<f64> = bars.iter().map(|b| b.close).collect();
    let first_c = closes.first().copied().unwrap_or(0.0);
    let last_c = closes.last().copied().unwrap_or(0.0);
    let fg = if last_c >= first_c {
        theme.accent
    } else {
        theme.negative
    };
    render_braille_line_chart(f, area, &closes, None, fg, theme.text_dim, theme);
}

/// Render half-block OHLC candlestick chart + `#282828` gridlines + SMA20 dots + volume divider + crosshair.
#[allow(clippy::too_many_arguments)]
pub fn render_candlestick_chart(
    f: &mut Frame<'_>,
    area: Rect,
    title: &str,
    bars: &[OhlcvBar],
    sma20: &[Option<f64>],
    crosshair_idx: Option<usize>,
    theme: &ObsidianTheme,
    focused: bool,
) {
    let block = if focused {
        theme.panel_frame_widget(title.trim(), true)
    } else {
        theme.panel_card_widget(title.trim())
    };
    let inner = block.inner(area);
    f.render_widget(block, area);

    if inner.width < 6 || inner.height < 3 {
        return;
    }
    if bars.is_empty() {
        f.render_widget(
            Paragraph::new(" No local OHLCV bars stored. Press [/] to jump to a live symbol.")
                .style(theme.muted()),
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
    let vol_sep_h: u16 = if body_total_h >= 7 { 1 } else { 0 };
    let vol_h: u16 = if body_total_h >= 6 {
        (body_total_h / 4).clamp(1, 5)
    } else if body_total_h >= 4 {
        1
    } else {
        0
    };
    let price_h = body_total_h.saturating_sub(vol_h + vol_sep_h).max(1);

    let price_rect = Rect::new(
        inner.x,
        inner.y + tooltip_h,
        inner.width.saturating_sub(axis_w),
        price_h,
    );
    let vol_sep_y = price_rect.y + price_h;
    let vol_rect = Rect::new(
        inner.x,
        vol_sep_y + vol_sep_h,
        inner.width.saturating_sub(axis_w),
        vol_h,
    );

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
                theme.label(),
            ),
            Span::styled(
                if bull { "▲" } else { "▼" },
                if bull {
                    theme.positive()
                } else {
                    theme.negative_glyph()
                },
            ),
            Span::styled(
                format!("{chg_pct:+.1}% "),
                if bull { theme.positive() } else { theme.label() },
            ),
            Span::styled(format!("V:{} ", fmt_compact_vol(sel.volume)), theme.muted()),
        ];
        if let Some(sv) = sma_val {
            spans.push(Span::styled(format!("SMA20:{sv:.0}"), theme.warning()));
        }
        f.render_widget(
            Paragraph::new(Line::from(spans)),
            Rect::new(inner.x, inner.y, inner.width, 1),
        );
    }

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

    // Subtle #282828 dashed horizontal gridlines at 25% / 50% / 75%
    if price_h >= 6 {
        let grid_st = Style::default().fg(theme.border).bg(theme.panel);
        for pct in [0.25_f64, 0.50, 0.75] {
            let gy = price_rect.y + (((price_h - 1) as f64) * pct).round() as u16;
            for gx in price_rect.x..price_rect.x + price_rect.width {
                set_cell(buf, gx, gy, '┈', grid_st);
            }
        }
    }

    // Volume hairline divider
    if vol_sep_h > 0 {
        let sep_st = Style::default().fg(theme.border).bg(theme.panel);
        for gx in price_rect.x..price_rect.x + price_rect.width {
            set_cell(buf, gx, vol_sep_y, '─', sep_st);
        }
    }

    // Crosshair vertical highlight band
    if let Some(ci) = crosshair_idx {
        if ci >= vis_start && ci < vis_end {
            let cx = price_rect.x + (ci - vis_start) as u16;
            let band_h = price_h + vol_sep_h + vol_h;
            fill_bg(buf, Rect::new(cx, price_rect.y, 1, band_h), theme.raised);
        }
    }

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
        let doji = (bar.close - bar.open).abs() < 1e-6;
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
            if doji && (t_body || b_body) {
                set_cell(buf, cx, cy, '─', candle_style);
            } else if t_body && b_body {
                set_cell(buf, cx, cy, '█', candle_style);
            } else if t_body {
                set_cell(buf, cx, cy, '▀', candle_style);
            } else if b_body {
                set_cell(buf, cx, cy, '▄', candle_style);
            } else if t_wick || b_wick {
                set_cell(buf, cx, cy, '│', candle_style);
            }
        }

        // Minimal amber SMA20 dot strictly on empty/grid cells (no wick collisions)
        if let Some(Some(sv)) = sma20.get(bar_idx) {
            if sv.is_finite() {
                let sma_sr = to_sub(*sv);
                let ry = sma_sr / 2;
                let cy = price_rect.y + ry as u16;
                let sr_t = ry * 2;
                let sr_b = sr_t + 1;
                let occupied = (sr_t >= wick_top && sr_t <= wick_bot)
                    || (sr_b >= wick_top && sr_b <= wick_bot);
                if !occupied {
                    set_cell(buf, cx, cy, '·', sma_style);
                }
            }
        }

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

    if show_axis {
        let ax_x = inner.x + inner.width.saturating_sub(axis_w) + 1;
        let max_x = inner.x + inner.width;
        write_str_clip(buf, ax_x, price_rect.y, max_x, &format!("{:>7}", fmt_compact_idr(max_px)), theme.muted());
        if price_h >= 3 {
            write_str_clip(
                buf,
                ax_x,
                price_rect.y + price_h / 2,
                max_x,
                &format!("{:>7}", fmt_compact_idr((max_px + min_px) * 0.5)),
                theme.muted(),
            );
        }
        if price_h >= 2 {
            write_str_clip(
                buf,
                ax_x,
                price_rect.y + price_h - 1,
                max_x,
                &format!("{:>7}", fmt_compact_idr(min_px)),
                theme.muted(),
            );
        }
        if vol_h > 0 {
            write_str_clip(
                buf,
                ax_x,
                vol_rect.y,
                max_x,
                &format!("{:>7}", fmt_compact_vol(max_vol)),
                theme.muted(),
            );
        }
    }

    if show_dates {
        let dy = inner.y + inner.height - 1;
        let first_d = vis_bars.first().map(|b| b.date.as_str()).unwrap_or("");
        let last_d = vis_bars.last().map(|b| b.date.as_str()).unwrap_or("");
        let avail = inner.width.saturating_sub(axis_w) as usize;
        let line_str = if avail >= first_d.len() + last_d.len() + 2 {
            format!("{first_d}{}{last_d}", " ".repeat(avail - first_d.len() - last_d.len()))
        } else {
            last_d.chars().take(avail).collect()
        };
        f.render_widget(
            Paragraph::new(line_str).style(theme.muted()),
            Rect::new(inner.x, dy, avail as u16, 1),
        );
    }
}

fn resample_equity(pts: &[EquityPoint], width: usize, use_drawdown: bool) -> Vec<f64> {
    if pts.is_empty() || width == 0 {
        return Vec::new();
    }
    let src: Vec<f64> = pts
        .iter()
        .map(|p| if use_drawdown { p.drawdown_pct } else { p.equity_idr })
        .collect();
    resample_f64(&src, width)
}

/// Render dual-plane Braille Equity vs Benchmark curve above a half-block underwater drawdown chart.
pub fn render_equity_drawdown_chart(
    f: &mut Frame<'_>,
    area: Rect,
    title: &str,
    equity: &[EquityPoint],
    benchmark: &[EquityPoint],
    theme: &ObsidianTheme,
    focused: bool,
) {
    let block = if focused {
        theme.panel_frame_widget(title.trim(), true)
    } else {
        theme.panel_card_widget(title.trim())
    };
    let inner = block.inner(area);
    f.render_widget(block, area);

    if inner.width < 6 || inner.height < 3 {
        return;
    }
    if equity.is_empty() {
        f.render_widget(
            Paragraph::new(" No backtest equity curve yet. Press [r] to run selected strategy.")
                .style(theme.muted()),
            inner,
        );
        return;
    }

    let show_legend = inner.height >= 5;
    let legend_h: u16 = if show_legend { 1 } else { 0 };
    let body_h = inner.height.saturating_sub(legend_h).max(2);
    let dd_h: u16 = if body_h >= 4 {
        (body_h / 3).clamp(1, 5)
    } else {
        0
    };
    let sep_h: u16 = if body_h >= 5 && dd_h > 0 { 1 } else { 0 };
    let eq_h = body_h.saturating_sub(dd_h + sep_h).max(1);

    let eq_vals: Vec<f64> = equity.iter().map(|p| p.equity_idr).collect();
    let bm_vals: Vec<f64> = benchmark.iter().map(|p| p.equity_idr).collect();
    let dd_min = equity
        .iter()
        .map(|p| p.drawdown_pct)
        .filter(|v| v.is_finite())
        .fold(0.0_f64, f64::min);

    if show_legend {
        let start_d = equity.first().map(|p| p.date.as_str()).unwrap_or("");
        let end_d = equity.last().map(|p| p.date.as_str()).unwrap_or("");
        let spans = vec![
            Span::styled("━ ", Style::default().fg(theme.accent)),
            Span::styled("Equity  ", theme.label()),
            Span::styled("┈ ", theme.muted()),
            Span::styled("Benchmark  ", theme.muted()),
            Span::styled("▌ ", if dd_min < -0.05 { theme.negative_glyph() } else { theme.muted() }),
            Span::styled(format!("MaxDD {dd_min:.1}%  "), theme.label()),
            Span::styled(format!("{start_d}..{end_d}"), theme.muted()),
        ];
        f.render_widget(
            Paragraph::new(Line::from(spans)),
            Rect::new(inner.x, inner.y, inner.width, 1),
        );
    }

    let eq_rect = Rect::new(inner.x, inner.y + legend_h, inner.width, eq_h);
    let bm_opt = if bm_vals.is_empty() {
        None
    } else {
        Some(bm_vals.as_slice())
    };
    render_braille_line_chart(
        f,
        eq_rect,
        &eq_vals,
        bm_opt,
        theme.accent,
        theme.text_dim,
        theme,
    );

    if dd_h == 0 {
        return;
    }

    let axis_w: u16 = if inner.width >= 20 { 8 } else { 0 };
    let plot_w = inner.width.saturating_sub(axis_w).max(1) as usize;
    let sep_y = eq_rect.y + eq_h;
    let dd_y0 = sep_y + sep_h;
    let dd_resampled = resample_equity(equity, plot_w, true);
    let dd_span = dd_min.abs().max(0.5);

    let buf = f.buffer_mut();
    if sep_h > 0 {
        let sep_st = Style::default().fg(theme.border).bg(theme.panel);
        for col in 0..plot_w {
            set_cell(buf, inner.x + col as u16, sep_y, '─', sep_st);
        }
    }

    let dd_sub = (dd_h as usize) * 2;
    let dd_style = Style::default().fg(theme.negative).bg(theme.panel);
    for (col, &d_raw) in dd_resampled.iter().enumerate() {
        let d = d_raw.min(0.0);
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
            let cy = dd_y0 + ry as u16;
            if sr_t < depth && sr_b < depth {
                set_cell(buf, cx, cy, '█', dd_style);
            } else if sr_t < depth {
                set_cell(buf, cx, cy, '▀', dd_style);
            }
        }
    }

    if axis_w > 0 {
        let ax_x = inner.x + plot_w as u16 + 1;
        write_str_clip(
            buf,
            ax_x,
            dd_y0 + dd_h - 1,
            inner.x + inner.width,
            &format!("{:>6.1}%", dd_min),
            theme.muted(),
        );
    }
}

/// Render 12-month KSEI flow delta bar chart (Smart-vs-Retail / Foreign 3M delta with zero axis).
pub fn render_ksei_bar_chart(
    f: &mut Frame<'_>,
    area: Rect,
    title: &str,
    ksei_rows: &[KseiFlowDelta],
    theme: &ObsidianTheme,
    focused: bool,
) {
    let block = if focused {
        theme.panel_frame_widget(title.trim(), true)
    } else {
        theme.panel_card_widget(title.trim())
    };
    let inner = block.inner(area);
    f.render_widget(block, area);

    if inner.width < 6 || inner.height < 3 {
        return;
    }
    if ksei_rows.is_empty() {
        f.render_widget(
            Paragraph::new(" No KSEI flow delta rows for this symbol.").style(theme.muted()),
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
            let sp_pos = spread >= 0.0;
            let spans = vec![
                Span::styled(format!("PIT {} ", last.avail_date), theme.muted()),
                Span::styled("S-R 3M ", theme.muted()),
                Span::styled(
                    if sp_pos { "▲" } else { "▼" },
                    if sp_pos {
                        theme.positive()
                    } else {
                        theme.negative_glyph()
                    },
                ),
                Span::styled(
                    format!("{spread:+.2}% "),
                    if sp_pos { theme.positive() } else { theme.label() },
                ),
                Span::styled(format!("F3M {fi:+.2}%"), theme.muted()),
            ];
            f.render_widget(
                Paragraph::new(Line::from(spans)),
                Rect::new(inner.x, inner.y, inner.width, 1),
            );
        }
    }

    let vals: Vec<f64> = rows
        .iter()
        .map(|r| r.smart_vs_retail_d3m.or(r.foreign_d3m).unwrap_or(0.0) * 100.0)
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
    let axis_style = Style::default().fg(theme.border_strong).bg(theme.panel);
    for col in 0..plot_w {
        set_cell(buf, inner.x + col as u16, plot_y0 + zero_row as u16, '─', axis_style);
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
                    let cy = plot_y0 + (zero_row - 1 - step) as u16;
                    if h >= step * 2 + 2 {
                        set_cell(buf, cx, cy, '█', st);
                    } else if h > step * 2 {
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
                    let cy = plot_y0 + (zero_row + 1 + step) as u16;
                    if h >= step * 2 + 2 {
                        set_cell(buf, cx, cy, '█', st);
                    } else if h > step * 2 {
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
        let max_x = inner.x + inner.width;
        write_str_clip(buf, ax_x, plot_y0, max_x, &format!("{:+5.1}%", max_abs), theme.muted());
        write_str_clip(buf, ax_x, plot_y0 + zero_row as u16, max_x, "  0.0%", theme.muted());
        if plot_h >= 3 {
            write_str_clip(
                buf,
                ax_x,
                plot_y0 + plot_h - 1,
                max_x,
                &format!("{:-5.1}%", -max_abs),
                theme.muted(),
            );
        }
    }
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
    fn braille_canvas_and_micro_viz_contracts() {
        let theme = ObsidianTheme::new(false);
        let mut c = BrailleCanvas::new(10, 4);
        c.line(0, 0, 19, 15);
        assert_ne!(c.glyph(0, 0), ' ');
        assert_ne!(c.glyph(9, 3), ' ');
        c.set(999, 999); // silent OOB no-op

        // Largest-remainder rounding sums to exact width
        for width in [6, 17, 30, 44] {
            let spans = stacked_prob_bar_spans(0.423, 0.093, 0.484, width, &theme);
            let total_chars: usize = spans.iter().map(|s| s.content.chars().count()).sum();
            assert_eq!(total_chars, width);
        }
        assert_eq!(stacked_prob_bar_spans(0.0, 0.0, 0.0, 12, &theme).len(), 1);

        let pos = shap_driver_line("ret_1d", 0.10, 0.10, 10, 6, &theme);
        let neg = shap_driver_line("debt_to_equity_long", -0.05, 0.10, 10, 6, &theme);
        assert!(pos.to_string().contains("+0.10"));
        assert!(neg.to_string().contains("-0.05"));

        let pips = confidence_pips_spans(4, 5, &theme);
        assert_eq!(pips.len(), 2);
        assert_eq!(pips[0].content.chars().count(), 4);
        assert_eq!(pips[1].content.chars().count(), 1);

        let spark = micro_spark_string(&[1.0, 2.0, 3.0, 4.0, 5.0], 5);
        assert_eq!(spark.chars().count(), 5);
        assert_eq!(micro_spark_string(&[], 4).len(), 4);
    }

    #[test]
    fn micro_graphics_segments_edge_cases_and_no_color() {
        let theme = ObsidianTheme::new(false);
        let no_color = ObsidianTheme::new(true);

        // KSEI ownership bar sums to exact width (both 0..1 and 0..100 inputs + NO_COLOR glyphs)
        let ksei = KseiFlowDelta {
            symbol: "BBCA.JK".into(),
            code: "BBCA".into(),
            date: "2026-01-01".into(),
            avail_date: "2026-01-05".into(),
            sector: Some("Financials".into()),
            foreign_pct: 0.45,
            foreign_inst_pct: 0.40,
            local_inst_pct: 0.30,
            local_retail_pct: 0.20,
            foreign_d1m: None,
            foreign_d3m: None,
            foreign_inst_d1m: None,
            local_retail_d1m: None,
            smart_vs_retail_d3m: Some(0.01),
        };
        for w in [8, 17, 24, 48] {
            let spans = ksei_ownership_bar_spans(&ksei, w, &theme);
            assert_eq!(spans.iter().map(|s| s.content.chars().count()).sum::<usize>(), w);
        }
        let ksei_nc = ksei_ownership_bar_spans(&ksei, 20, &no_color);
        let nc_txt: String = ksei_nc.iter().map(|s| s.content.as_ref()).collect();
        assert_eq!(nc_txt.chars().count(), 20);
        assert!(nc_txt.contains('█') && nc_txt.contains('▓') && nc_txt.contains('▒'));

        let ksei_zero = KseiFlowDelta {
            foreign_inst_pct: 0.0,
            local_inst_pct: 0.0,
            local_retail_pct: 0.0,
            ..ksei.clone()
        };
        assert_eq!(ksei_ownership_bar_spans(&ksei_zero, 12, &theme).len(), 1);

        // Capital bar preserves 1-cell thin non-zero stop-risk via min_one_idx=Some(1)
        let cap = capital_bar_spans(50_000_000.0, 50_000_000.0, 100_000.0, 20, &theme);
        assert_eq!(cap.iter().map(|s| s.content.chars().count()).sum::<usize>(), 20);
        assert_eq!(cap.len(), 3);
        let cap_nc = capital_bar_spans(50_000_000.0, 50_000_000.0, 100_000.0, 20, &no_color);
        let cap_nc_txt: String = cap_nc.iter().map(|s| s.content.as_ref()).collect();
        assert!(cap_nc_txt.contains('▓'), "thin risk segment dropped in NO_COLOR");
        assert_eq!(capital_bar_spans(0.0, 0.0, 0.0, 10, &theme).len(), 1);

        // Range meter handles normal, extreme, flat, NaN, and tiny widths
        let rm = render_range_meter_spans(8000.0, 8500.0, 9000.0, 11, "SL", "TP", &theme);
        let rm_txt: String = rm.iter().map(|s| s.content.as_ref()).collect();
        assert!(rm_txt.starts_with("SL ") && rm_txt.ends_with(" TP") && rm_txt.contains('●'));
        let rm_flat = render_range_meter_spans(9000.0, 9000.0, 9000.0, 3, "L", "H", &theme);
        assert!(rm_flat.iter().map(|s| s.content.as_ref()).collect::<String>().contains('●'));
        let rm_nan = render_range_meter_spans(f64::NAN, 100.0, 200.0, 9, "L", "H", &theme);
        assert!(rm_nan.iter().map(|s| s.content.as_ref()).collect::<String>().contains('●'));

        // Factor pillar handles Some and None
        let fp_ok = factor_pillar_line("QUAL", Some(82.0), "18.4%", 4, 8, &theme);
        assert!(fp_ok.to_string().contains("QUAL") && fp_ok.to_string().contains("18.4%"));
        let fp_none = factor_pillar_line("GROW", None, "--", 4, 8, &theme);
        assert!(fp_none.to_string().contains("GROW") && fp_none.to_string().contains("--"));

        // Signed bar handles percent and AUC edge formatting + NaN
        let sb_pos = signed_bar_line("Fold 1", 4.2, 8.0, "%", 8, 6, &theme);
        assert!(sb_pos.to_string().contains("+4.2%"));
        let sb_neg = signed_bar_line("Fold 2", -3.1, 8.0, "%", 8, 6, &theme);
        assert!(sb_neg.to_string().contains("-3.1%"));
        let sb_auc = signed_bar_line("lgbm_v1", 0.142, 0.25, "", 10, 6, &theme);
        assert!(sb_auc.to_string().contains("+0.142"));
        let sb_nan = signed_bar_line("nan", f64::NAN, 0.0, "", 6, 4, &theme);
        assert!(sb_nan.to_string().contains("+0.000"));
    }

    #[test]
    fn sparkline_and_gauge_spans_handle_all_sizes() {
        let theme = ObsidianTheme::new(false);
        let spans = gauge_bar_spans(0.0, 12, theme.positive(), theme.track_style());
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].content.chars().count(), 12);
        let half = gauge_bar_spans(50.0, 12, theme.warning(), theme.track_style());
        assert_eq!(half.len(), 2);
        assert_eq!(half[0].content.chars().count(), 6);
        assert_eq!(half[1].content.chars().count(), 6);

        let bars = sample_ohlcv(40);
        for (w, h) in [(60, 6), (20, 2), (4, 1), (0, 0)] {
            let backend = TestBackend::new(w, h);
            let mut term = Terminal::new(backend).unwrap();
            term.draw(|f| render_mini_price_sparkline(f, f.area(), &bars, &theme))
                .unwrap();
            term.draw(|f| render_mini_price_sparkline(f, f.area(), &[], &theme))
                .unwrap();
        }
    }

    #[test]
    fn charts_render_normal_and_tiny_viewports_without_panics() {
        let theme = ObsidianTheme::new(false);
        let bars = sample_ohlcv(80);
        let sma20: Vec<Option<f64>> = bars.iter().map(|b| Some(b.close * 0.99)).collect();
        let (eq, bm) = sample_equity(60);
        let ksei = sample_ksei();

        for (w, h) in [(120, 36), (40, 14), (12, 5), (0, 0)] {
            let backend = TestBackend::new(w, h);
            let mut term = Terminal::new(backend).unwrap();
            term.draw(|f| {
                render_candlestick_chart(f, f.area(), "CANDLES", &bars, &sma20, Some(40), &theme, true);
            })
            .unwrap();
            term.draw(|f| {
                render_equity_drawdown_chart(f, f.area(), "EQUITY", &eq, &bm, &theme, true);
            })
            .unwrap();
            term.draw(|f| {
                render_ksei_bar_chart(f, f.area(), "KSEI", &ksei, &theme, false);
            })
            .unwrap();
        }
    }

    #[test]
    fn charts_handle_empty_and_flat_series() {
        let theme = ObsidianTheme::new(false);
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
            render_candlestick_chart(f, f.area(), "FLAT", &flat_bars, &[None], Some(0), &theme, true);
        })
        .unwrap();
        term.draw(|f| {
            render_candlestick_chart(f, f.area(), "EMPTY", &[], &[], None, &theme, true);
        })
        .unwrap();
        term.draw(|f| {
            render_equity_drawdown_chart(f, f.area(), "EMPTY", &[], &[], &theme, false);
        })
        .unwrap();
        term.draw(|f| {
            render_ksei_bar_chart(f, f.area(), "EMPTY", &[], &theme, false);
        })
        .unwrap();
    }
}
