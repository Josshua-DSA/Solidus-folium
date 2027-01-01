use folium_backtest::BacktestReport;
use folium_domain::{FoliumConfig, KseiFlowDelta, ScreenerPitRow, LOT_SIZE};
use ratatui::text::{Line, Span};
use ratatui::widgets::Cell;

use crate::theme::ObsidianTheme;
use crate::Screen;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortKey {
    Rank,
    AlphaZ,
    Ksei3m,
    Ret20d,
}

impl SortKey {
    pub fn next(self) -> Self {
        match self {
            SortKey::Rank => SortKey::AlphaZ,
            SortKey::AlphaZ => SortKey::Ksei3m,
            SortKey::Ksei3m => SortKey::Ret20d,
            SortKey::Ret20d => SortKey::Rank,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            SortKey::Rank => "Rank",
            SortKey::AlphaZ => "AlphaZ",
            SortKey::Ksei3m => "KSEI 3M",
            SortKey::Ret20d => "20D Ret",
        }
    }
}

pub fn fmt_idr_int(v: f64) -> String {
    if !v.is_finite() {
        return "--".into();
    }
    let neg = v < 0.0;
    let digits = format!("{:.0}", v.abs());
    let mut out = String::with_capacity(digits.len() + digits.len() / 3 + 1);
    if neg {
        out.push('-');
    }
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

pub fn fmt_idr_compact(v: f64) -> String {
    if !v.is_finite() {
        return "Rp --".into();
    }
    let neg = v < 0.0;
    let av = v.abs();
    let body = if av >= 1_000_000_000_000.0 {
        format!("Rp {:.2}T", av / 1_000_000_000_000.0)
    } else if av >= 1_000_000_000.0 {
        format!("Rp {:.2}B", av / 1_000_000_000.0)
    } else if av >= 1_000_000.0 {
        format!("Rp {:.2}M", av / 1_000_000.0)
    } else {
        format!("Rp {}", fmt_idr_int(av))
    };
    if neg {
        format!("-{body}")
    } else {
        body
    }
}

pub fn fmt_adv_compact(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_finite() && x > 0.0 => {
            if x >= 1_000_000_000_000.0 {
                format!("{:.1}T", x / 1_000_000_000_000.0)
            } else if x >= 1_000_000_000.0 {
                format!("{:.1}B", x / 1_000_000_000.0)
            } else if x >= 1_000_000.0 {
                format!("{:.0}M", x / 1_000_000.0)
            } else if x >= 1_000.0 {
                format!("{:.0}K", x / 1_000.0)
            } else {
                format!("{x:.0}")
            }
        }
        _ => "--".into(),
    }
}

pub(crate) fn short_str(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let count = s.chars().count();
    if count <= max_chars {
        s.to_string()
    } else if max_chars <= 2 {
        s.chars().take(max_chars).collect()
    } else {
        let mut out: String = s.chars().take(max_chars - 1).collect();
        out.push('.');
        out
    }
}

pub(crate) fn visible_window(selected: usize, total: usize, viewport_rows: usize) -> (usize, usize) {
    if total == 0 || viewport_rows == 0 {
        return (0, 0);
    }
    if total <= viewport_rows {
        return (0, total);
    }
    let sel = selected.min(total - 1);
    let half = viewport_rows / 2;
    let start = sel.saturating_sub(half).min(total - viewport_rows);
    (start, start + viewport_rows)
}

pub(crate) fn format_audit_details(raw: &str) -> String {
    if let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(raw) {
        let mut parts = Vec::new();
        if let Some(a) = map.get("active").and_then(|v| v.as_bool()) {
            parts.push(if a { "active=true" } else { "active=false" }.to_string());
        }
        if let Some(actor) = map.get("actor").and_then(|v| v.as_str()) {
            parts.push(format!("by {actor}"));
        }
        if let Some(reason) = map.get("reason").and_then(|v| v.as_str()) {
            if !reason.is_empty() {
                parts.push(reason.to_string());
            }
        }
        if !parts.is_empty() {
            return parts.join(" | ");
        }
    }
    raw.to_string()
}

pub(crate) fn sort_screener_rows(rows: &mut [ScreenerPitRow], key: SortKey) {
    rows.sort_by(|a, b| {
        let val = |r: &ScreenerPitRow| -> Option<f64> {
            match key {
                SortKey::Rank => r.factor_rank_pct,
                SortKey::AlphaZ => r.alpha_z,
                SortKey::Ksei3m => r.smart_vs_retail_d3m,
                SortKey::Ret20d => r.ret_20d,
            }
        };
        match (val(a), val(b)) {
            (Some(x), Some(y)) => y
                .partial_cmp(&x)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.symbol.cmp(&b.symbol)),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => a.symbol.cmp(&b.symbol),
        }
    });
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmdUniverse {
    All,
    LiveOnly,
    Idx500,
}

impl CmdUniverse {
    pub fn next(self) -> Self {
        match self {
            CmdUniverse::All => CmdUniverse::LiveOnly,
            CmdUniverse::LiveOnly => CmdUniverse::Idx500,
            CmdUniverse::Idx500 => CmdUniverse::All,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            CmdUniverse::All => "ALL",
            CmdUniverse::LiveOnly => "LIVE",
            CmdUniverse::Idx500 => "IDX500",
        }
    }
}

pub(crate) fn strip_jk(symbol: &str) -> &str {
    symbol.strip_suffix(".JK").unwrap_or(symbol)
}

pub(crate) fn split_ticker_spans(symbol: &str, theme: &ObsidianTheme) -> Vec<Span<'static>> {
    if let Some(base) = symbol.strip_suffix(".JK") {
        vec![
            Span::styled(base.to_string(), theme.header()),
            Span::styled(".JK", theme.muted()),
        ]
    } else {
        vec![Span::styled(symbol.to_string(), theme.header())]
    }
}

/// AA-safe dual-encoded percentage cell (red glyph `▼` + #B3B3B3 text for negative, neutral at 0%).
pub(crate) fn signed_pct_cell(val: Option<f64>, scale: f64, width: usize, theme: &ObsidianTheme) -> Cell<'static> {
    let Some(raw) = val else {
        return Cell::from(Line::from(format!("{:>width$}", "--")).right_aligned()).style(theme.muted());
    };
    if !raw.is_finite() {
        return Cell::from(Line::from(format!("{:>width$}", "--")).right_aligned()).style(theme.muted());
    }
    let pct = raw * scale;
    if pct.abs() < 0.05 {
        return Cell::from(Line::from(format!("{:>width$}", format!("{pct:+.1}%"))).right_aligned())
            .style(theme.label());
    }
    if pct > 0.0 {
        Cell::from(
            Line::from(vec![
                Span::styled("▲", theme.positive()),
                Span::styled(format!("{pct:+.1}%"), theme.positive()),
            ])
            .right_aligned(),
        )
    } else {
        Cell::from(
            Line::from(vec![
                Span::styled("▼", theme.negative_glyph()),
                Span::styled(format!("{pct:+.1}%"), theme.label()),
            ])
            .right_aligned(),
        )
    }
}

/// AA-safe dual-encoded percentage spans (supports `invert` for USD/IDR).
pub(crate) fn signed_pct_spans(
    val: Option<f64>,
    scale: f64,
    decimals: usize,
    invert: bool,
    theme: &ObsidianTheme,
) -> Vec<Span<'static>> {
    let Some(raw) = val else {
        return vec![Span::styled("--", theme.muted())];
    };
    if !raw.is_finite() {
        return vec![Span::styled("--", theme.muted())];
    }
    let pct = if (raw * scale).abs() < 0.005 { 0.0 } else { raw * scale };
    if pct.abs() < 0.005 {
        return vec![Span::styled(format!("{pct:+.decimals$}%"), theme.label())];
    }
    let good = if invert { pct < 0.0 } else { pct > 0.0 };
    if good {
        vec![Span::styled(
            format!("{}{pct:+.decimals$}%", if pct > 0.0 { "▲" } else { "▼" }),
            theme.positive(),
        )]
    } else {
        vec![
            Span::styled(if pct > 0.0 { "▲" } else { "▼" }, theme.negative_glyph()),
            Span::styled(format!("{pct:+.decimals$}%"), theme.label()),
        ]
    }
}

pub(crate) fn parse_driver_pairs(raw: Option<&str>) -> Vec<(String, f64)> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(s) {
        match val {
            serde_json::Value::Array(arr) => {
                for item in arr {
                    match item {
                        serde_json::Value::String(txt) => {
                            if let Some((k, v)) = txt.split_once(':') {
                                if let Ok(num) = v.trim().parse::<f64>() {
                                    if num.is_finite() {
                                        out.push((k.trim().to_string(), num));
                                    }
                                }
                            }
                        }
                        serde_json::Value::Object(map) => {
                            let name = map
                                .get("feature")
                                .or_else(|| map.get("name"))
                                .and_then(|x| x.as_str())
                                .unwrap_or("driver");
                            let num = map
                                .get("value")
                                .or_else(|| map.get("shap"))
                                .or_else(|| map.get("impact"))
                                .and_then(|x| x.as_f64())
                                .unwrap_or(0.0);
                            if num.is_finite() {
                                out.push((name.to_string(), num));
                            }
                        }
                        _ => {}
                    }
                }
                return out;
            }
            serde_json::Value::Object(map) => {
                for (k, v) in map {
                    if let Some(num) = v.as_f64() {
                        if num.is_finite() {
                            out.push((k, num));
                        }
                    }
                }
                return out;
            }
            _ => {}
        }
    }
    for part in s.split([',', ';', '|']) {
        if let Some((k, v)) = part.split_once(':') {
            if let Ok(num) = v.trim().parse::<f64>() {
                if num.is_finite() {
                    out.push((k.trim().to_string(), num));
                }
            }
        }
    }
    out
}

/// Shared tab layout hitboxes used identically by `draw_topbar` and `handle_mouse`.
pub(crate) fn tab_hitboxes(width: u16, has_ks: bool) -> Vec<(Screen, u16, u16)> {
    let mut x: usize = 10; // "◆ FOLIUM  "
    if has_ks {
        x += 14; // " KILL-SWITCH  "
    }
    x += if width < 84 { 4 } else { 9 }; // mode indicator + spacing
    let tabs: &[(Screen, &str)] = if width < 84 {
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
    let mut out = Vec::with_capacity(tabs.len());
    for &(scr, lbl) in tabs {
        let len = lbl.len();
        out.push((scr, x as u16, (x + len) as u16));
        x += len + 1;
    }
    out
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct IdxSizingPreview {
    pub(crate) max_lots: i64,
    pub(crate) notional_idr: f64,
    pub(crate) vol_kelly_lots: i64,
    pub(crate) vol_kelly_notional_idr: f64,
    pub(crate) risk_sl_idr: f64,
    pub(crate) risk_nav_pct: f64,
    pub(crate) tp_gain_idr: f64,
    pub(crate) rt_fee_pct: f64,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_idx_sizing(
    nav_idr: f64,
    cash_idr: f64,
    price_idr: f64,
    sl_idr: f64,
    tp_idr: f64,
    p_profit: Option<f64>,
    p_loss: Option<f64>,
    est_vol_ann: Option<f64>,
    cfg: &FoliumConfig,
) -> IdxSizingPreview {
    let buy_fee = cfg.commission_buy_pct + cfg.bei_levy_pct;
    let rt_fee_pct =
        (cfg.commission_buy_pct + cfg.commission_sell_pct + cfg.sell_tax_pct + 2.0 * cfg.bei_levy_pct)
            * 100.0;
    let fin_funds = nav_idr.is_finite() && cash_idr.is_finite();
    let cap = if fin_funds {
        (nav_idr * cfg.risk.max_position_pct).min(cash_idr).max(0.0)
    } else {
        0.0
    };
    let lot_cost = price_idr * (LOT_SIZE as f64) * (1.0 + buy_fee);
    let max_lots = if lot_cost.is_finite() && lot_cost > 0.0 && cap.is_finite() {
        (cap / lot_cost).floor().max(0.0) as i64
    } else {
        0
    };
    let vol_kelly_pct = folium_backtest::vol_kelly_position_pct(
        cfg.risk.max_position_pct,
        p_profit,
        p_loss,
        est_vol_ann,
        0.20,
    );
    let vk_cap = if fin_funds {
        (nav_idr * vol_kelly_pct).min(cash_idr).max(0.0)
    } else {
        0.0
    };
    let vol_kelly_lots = if lot_cost.is_finite() && lot_cost > 0.0 && vk_cap.is_finite() {
        ((vk_cap / lot_cost).floor().max(0.0) as i64).min(max_lots)
    } else {
        0
    };
    let vol_kelly_notional_idr = (vol_kelly_lots as f64) * (LOT_SIZE as f64) * price_idr.max(0.0);
    let shares = (max_lots as f64) * (LOT_SIZE as f64);
    let notional_idr = shares * price_idr.max(0.0);
    let risk_sl_idr = (price_idr - sl_idr).max(0.0) * shares;
    let risk_nav_pct = if nav_idr.is_finite() && nav_idr > 0.0 {
        (risk_sl_idr / nav_idr) * 100.0
    } else {
        0.0
    };
    let tp_gain_idr = (tp_idr - price_idr).max(0.0) * shares;
    IdxSizingPreview {
        max_lots,
        notional_idr,
        vol_kelly_lots,
        vol_kelly_notional_idr,
        risk_sl_idr,
        risk_nav_pct,
        tp_gain_idr,
        rt_fee_pct,
    }
}

pub(crate) fn compute_benchmark_alpha(rep: &BacktestReport) -> Option<(f64, f64)> {
    if rep.benchmark_curve.len() < 2 {
        return None;
    }
    let first = rep.benchmark_curve.first()?.equity_idr;
    let last = rep.benchmark_curve.last()?.equity_idr;
    if !first.is_finite() || !last.is_finite() || first <= 0.0 {
        return None;
    }
    let bench_ret = (last / first - 1.0) * 100.0;
    let alpha = rep.metrics.total_return_pct - bench_ret;
    Some((bench_ret, alpha))
}

pub(crate) fn retail_ksei_tag(ksei: &[KseiFlowDelta]) -> (&'static str, Option<f64>) {
    match ksei.last().and_then(|k| k.smart_vs_retail_d3m) {
        Some(v) if v > 0.005 => ("ACCUM", Some(v)),
        Some(v) if v < -0.005 => ("DISTRIB", Some(v)),
        Some(v) => ("NEUTRAL", Some(v)),
        None => ("NO DATA", None),
    }
}

pub(crate) fn fmt_contract_semver(contract: Option<&str>) -> Option<String> {
    let c = contract?.trim();
    if c.is_empty() {
        return None;
    }
    match c {
        "v2" => Some("v2.0.0".to_string()),
        "v1" => Some("v1.0.0".to_string()),
        other if other.starts_with('v') => Some(other.to_string()),
        other => Some(format!("v{other}")),
    }
}
