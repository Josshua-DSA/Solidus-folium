use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::path::Path;

use arrow::array::{
    Array, Date32Array, Date64Array, Float32Array, Float64Array, Int32Array, Int64Array,
    LargeStringArray, StringArray, StringViewArray, TimestampMillisecondArray,
    TimestampNanosecondArray,
};
use chrono::{DateTime, Duration, NaiveDate};
use folium_domain::{is_idx_ara_locked, is_idx_arb_locked, OhlcvBar, Side, SEN_PER_IDR};
use folium_execution::TransactionCostModel;
use folium_features::math::{
    annualized_volatility, deflated_sharpe_ratio, max_drawdown, pain_ratio, sharpe_ratio,
    sortino_ratio, ulcer_index,
};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum BacktestError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("parquet error: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),
    #[error("arrow error: {0}")]
    Arrow(#[from] arrow::error::ArrowError),
    #[error("schema error: {0}")]
    Schema(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BacktestConfig {
    pub initial_capital_idr: f64,
    pub momentum_window: usize,
    pub position_pct: f64,
    pub commission_pct: f64,
    pub slippage_pct: f64,
    pub min_adv20_idr: f64,
    pub max_adv_participation: f64,
    pub use_vol_kelly_sizing: bool,
    pub target_annual_vol: f64,
    pub n_trials: usize,
    pub min_hold_bars: usize,
    pub max_positions: usize,
    pub max_daily_entries: usize,
    pub stop_loss_atr_mult: f64,
    pub take_profit_atr_mult: f64,
    pub max_hold_bars: usize,
    pub min_breadth_50d: f64,
    pub max_vol_20d_daily: f64,
    #[serde(default = "default_min_meta_confidence")]
    pub min_meta_confidence: f64,
}

fn default_min_meta_confidence() -> f64 {
    0.50
}

impl Default for BacktestConfig {
    fn default() -> Self {
        Self {
            initial_capital_idr: 100_000_000.0,
            momentum_window: 20,
            position_pct: 0.25,
            commission_pct: 0.0015,
            slippage_pct: 0.0005,
            min_adv20_idr: 1_000_000_000.0,
            max_adv_participation: 0.05,
            use_vol_kelly_sizing: true,
            target_annual_vol: 0.20,
            n_trials: 9,
            min_hold_bars: 5,
            max_positions: 8,
            max_daily_entries: 2,
            stop_loss_atr_mult: 3.0,
            take_profit_atr_mult: 1.5,
            max_hold_bars: 10,
            min_breadth_50d: 0.45,
            max_vol_20d_daily: 0.045,
            min_meta_confidence: 0.50,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EquityPoint {
    pub date: String,
    pub equity_idr: f64,
    pub drawdown_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BacktestTrade {
    pub date: String,
    pub ticker: String,
    pub side: String,
    pub shares: i64,
    pub price_idr: f64,
    pub pnl_idr: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BacktestMetrics {
    pub total_return_pct: f64,
    pub cagr_pct: f64,
    pub sharpe_ratio: f64,
    pub sortino_ratio: f64,
    pub max_drawdown_pct: f64,
    pub profit_factor: Option<f64>,
    pub win_rate_pct: f64,
    pub j_value: f64,
    pub n_trades: usize,
    #[serde(default)]
    pub ulcer_index: f64,
    #[serde(default)]
    pub pain_ratio: f64,
    #[serde(default)]
    pub deflated_sharpe: f64,
    #[serde(default)]
    pub blocked_illiquid: usize,
    #[serde(default)]
    pub blocked_ara_arb: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FoldMetrics {
    pub fold_id: i64,
    pub start_date: String,
    pub end_date: String,
    pub n_bars: usize,
    pub total_return_pct: f64,
    pub max_drawdown_pct: f64,
    pub sharpe: f64,
    pub n_trades: usize,
    pub win_rate: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArenaEntry {
    pub strategy_id: String,
    pub label: String,
    pub track: String,
    pub available: bool,
    pub total_return_pct: f64,
    pub cagr_pct: f64,
    pub sharpe: f64,
    pub sortino: f64,
    pub max_drawdown_pct: f64,
    pub win_rate: f64,
    pub profit_factor: f64,
    pub n_trades: usize,
    pub folds: Vec<FoldMetrics>,
    pub notes: String,
    #[serde(default)]
    pub ulcer_index: f64,
    #[serde(default)]
    pub deflated_sharpe: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BacktestReport {
    pub strategy: String,
    pub metrics: BacktestMetrics,
    pub equity_curve: Vec<EquityPoint>,
    pub trades: Vec<BacktestTrade>,
    #[serde(default)]
    pub folds: Vec<FoldMetrics>,
    #[serde(default)]
    pub benchmark_curve: Vec<EquityPoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OosPredRow {
    pub date: String,
    pub ticker: String,
    pub fold_id: i64,
    pub p_loss: f64,
    pub p_neutral: f64,
    pub p_profit: f64,
    pub alpha_z: Option<f64>,
    #[serde(default)]
    pub meta_confidence: Option<f64>,
    #[serde(default)]
    pub uncertainty: Option<f64>,
}

fn finite_or_zero(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

fn round_idx_px_sen(px: f64) -> i64 {
    let px_whole_idr = px.round().max(1.0) as i64;
    let tick = folium_domain::idx_tick_size_idr(px_whole_idr);
    (((px_whole_idr + tick / 2) / tick) * tick).max(1) * SEN_PER_IDR
}

// shortcut: single-asset inverse-vol + quarter-Kelly sizing with fixed b=1.5 instead of full cross-asset HRP covariance; upgrade when portfolio concurrently holds >= 8 positions
pub fn vol_kelly_position_pct(
    base_max_pct: f64,
    p_profit: Option<f64>,
    p_loss: Option<f64>,
    vol_20d_ann: Option<f64>,
    target_annual_vol: f64,
) -> f64 {
    if !base_max_pct.is_finite() || base_max_pct <= 0.0 {
        return 0.0;
    }
    const B: f64 = 1.5;
    let kelly_pct = match (p_profit, p_loss) {
        (Some(pp), Some(pl)) => {
            if !pp.is_finite() || !pl.is_finite() {
                return 0.0;
            }
            let raw_kelly = ((pp.clamp(0.0, 1.0) * B - pl.clamp(0.0, 1.0)) / B).max(0.0);
            if raw_kelly <= 1e-12 {
                return 0.0;
            }
            (0.25 * raw_kelly).min(base_max_pct)
        }
        _ => base_max_pct,
    };
    if let Some(v) = vol_20d_ann {
        if v.is_finite() && v > 0.05 && target_annual_vol.is_finite() && target_annual_vol > 0.0 {
            let vol_mult = (target_annual_vol / v).clamp(0.25, 1.0);
            return (kelly_pct * vol_mult).clamp(0.0, base_max_pct);
        }
    }
    kelly_pct.clamp(0.0, base_max_pct)
}

/// Momentum strategy returning {-1, 0, 1} signal per bar (strictly causal).
pub fn momentum_signals(bars: &[OhlcvBar], window: usize) -> Vec<i32> {
    let n = bars.len();
    let mut sig = vec![0; n];
    if window == 0 || n <= window {
        return sig;
    }
    for i in window..n {
        let prev = bars[i - window].close;
        let curr = bars[i].close;
        if prev > 0.0 && curr > 0.0 {
            let ret = (curr / prev) - 1.0;
            if ret > 0.02 {
                sig[i] = 1;
            } else if ret < -0.02 {
                sig[i] = -1;
            }
        }
    }
    sig
}

fn build_equity_curve(dates: &[String], vals: &[f64], initial_capital: f64) -> Vec<EquityPoint> {
    let mut peak = initial_capital;
    let mut curve = Vec::with_capacity(vals.len());
    for (d, &eq) in dates.iter().zip(vals.iter()) {
        if eq > peak {
            peak = eq;
        }
        let dd = if peak > 0.0 { (eq - peak) / peak } else { 0.0 };
        curve.push(EquityPoint {
            date: d.clone(),
            equity_idr: finite_or_zero(eq),
            drawdown_pct: finite_or_zero(dd * 100.0),
        });
    }
    curve
}

fn build_benchmark_curve(
    dates: &[String],
    by_ticker_date: &HashMap<String, HashMap<String, f64>>,
    initial_capital: f64,
) -> Vec<EquityPoint> {
    let mut prev_px: HashMap<&String, f64> = HashMap::new();
    let mut bench_vals = Vec::with_capacity(dates.len());
    let mut eq = initial_capital;

    for (idx, d) in dates.iter().enumerate() {
        if idx > 0 {
            let mut sum_ret = 0.0_f64;
            let mut cnt = 0usize;
            for (tk, pmap) in by_ticker_date {
                if let Some(&px) = pmap.get(d) {
                    if px > 0.0 {
                        if let Some(&prev) = prev_px.get(tk) {
                            if prev > 0.0 {
                                sum_ret += (px / prev) - 1.0;
                                cnt += 1;
                            }
                        }
                    }
                }
            }
            if cnt > 0 {
                eq *= 1.0 + (sum_ret / (cnt as f64));
            }
        }
        for (tk, pmap) in by_ticker_date {
            if let Some(&px) = pmap.get(d) {
                if px > 0.0 {
                    prev_px.insert(tk, px);
                }
            }
        }
        bench_vals.push(eq);
    }

    build_equity_curve(dates, &bench_vals, initial_capital)
}

fn compute_fold_slice(
    fold_id: i64,
    dates: &[String],
    vals: &[f64],
    base_equity: f64,
    trades: &[BacktestTrade],
) -> FoldMetrics {
    let start_date = dates.first().cloned().unwrap_or_default();
    let end_date = dates.last().cloned().unwrap_or_default();
    let final_eq = *vals.last().unwrap_or(&base_equity);
    let total_ret_pct = if base_equity > 0.0 {
        ((final_eq / base_equity) - 1.0) * 100.0
    } else {
        0.0
    };
    let daily_rets: Vec<f64> = vals
        .windows(2)
        .filter_map(|w| if w[0] > 0.0 { Some((w[1] / w[0]) - 1.0) } else { None })
        .collect();
    let mdd = max_drawdown(vals) * 100.0;
    let sh = sharpe_ratio(&daily_rets, 0.0, 252.0);

    let fold_trades: Vec<&BacktestTrade> = trades
        .iter()
        .filter(|t| t.date >= start_date && t.date <= end_date)
        .collect();
    let mut closed = 0usize;
    let mut wins = 0usize;
    for t in &fold_trades {
        if let Some(pnl) = t.pnl_idr {
            closed += 1;
            if pnl > 0.0 {
                wins += 1;
            }
        }
    }
    let win_rate = if closed > 0 {
        (wins as f64 / closed as f64) * 100.0
    } else {
        0.0
    };

    FoldMetrics {
        fold_id,
        start_date,
        end_date,
        n_bars: dates.len(),
        total_return_pct: finite_or_zero(total_ret_pct),
        max_drawdown_pct: finite_or_zero(mdd),
        sharpe: finite_or_zero(sh),
        n_trades: fold_trades.len(),
        win_rate: finite_or_zero(win_rate),
    }
}

fn compute_chronological_folds(
    dates: &[String],
    vals: &[f64],
    initial_capital: f64,
    trades: &[BacktestTrade],
    n_chunks: usize,
) -> Vec<FoldMetrics> {
    let n = dates.len();
    if n == 0 {
        return Vec::new();
    }
    let k = n_chunks.clamp(1, n);
    let mut folds = Vec::with_capacity(k);
    for i in 0..k {
        let s = (i * n) / k;
        let e = ((i + 1) * n) / k;
        if s >= e {
            continue;
        }
        let base = if s == 0 { initial_capital } else { vals[s - 1] };
        folds.push(compute_fold_slice(
            i as i64,
            &dates[s..e],
            &vals[s..e],
            base,
            trades,
        ));
    }
    folds
}

fn compute_named_folds(
    dates: &[String],
    vals: &[f64],
    fold_ids_by_date: &HashMap<String, i64>,
    initial_capital: f64,
    trades: &[BacktestTrade],
) -> Vec<FoldMetrics> {
    let mut distinct = BTreeSet::new();
    for d in dates {
        if let Some(&fid) = fold_ids_by_date.get(d) {
            distinct.insert(fid);
        }
    }
    if distinct.len() <= 1 {
        return compute_chronological_folds(dates, vals, initial_capital, trades, 4);
    }

    let mut grouped: BTreeMap<i64, (Vec<String>, Vec<f64>, f64)> = BTreeMap::new();
    for (idx, (d, &eq)) in dates.iter().zip(vals.iter()).enumerate() {
        let fid = *fold_ids_by_date.get(d).unwrap_or(&0);
        let base = if idx == 0 { initial_capital } else { vals[idx - 1] };
        let entry = grouped
            .entry(fid)
            .or_insert_with(|| (Vec::new(), Vec::new(), base));
        entry.0.push(d.clone());
        entry.1.push(eq);
    }

    let mut out: Vec<FoldMetrics> = grouped
        .into_iter()
        .map(|(fid, (ds, vs, base))| compute_fold_slice(fid, &ds, &vs, base, trades))
        .collect();
    out.sort_by(|a, b| a.start_date.cmp(&b.start_date));
    out
}

#[allow(clippy::too_many_arguments)]
fn finalize_report(
    strategy: String,
    dates: Vec<String>,
    equity_vals: Vec<f64>,
    trades: Vec<BacktestTrade>,
    by_ticker_date: &HashMap<String, HashMap<String, f64>>,
    initial_capital_idr: f64,
    gross_profit: f64,
    gross_loss: f64,
    wins: usize,
    closed: usize,
    fold_ids_by_date: Option<&HashMap<String, i64>>,
    n_trials: usize,
    blocked_illiquid: usize,
    blocked_ara_arb: usize,
) -> BacktestReport {
    let equity_curve = build_equity_curve(&dates, &equity_vals, initial_capital_idr);
    let benchmark_curve = build_benchmark_curve(&dates, by_ticker_date, initial_capital_idr);
    let folds = match fold_ids_by_date {
        Some(fmap) => compute_named_folds(&dates, &equity_vals, fmap, initial_capital_idr, &trades),
        None => compute_chronological_folds(&dates, &equity_vals, initial_capital_idr, &trades, 4),
    };

    let daily_rets: Vec<f64> = equity_vals
        .windows(2)
        .filter_map(|w| if w[0] > 0.0 { Some((w[1] / w[0]) - 1.0) } else { None })
        .collect();

    let final_eq = *equity_vals.last().unwrap_or(&initial_capital_idr);
    let total_ret = if initial_capital_idr > 0.0 {
        (final_eq / initial_capital_idr) - 1.0
    } else {
        0.0
    };
    let years = (equity_vals.len() as f64 / 252.0).max(1.0 / 252.0);
    let cagr = if initial_capital_idr > 0.0 && final_eq > 0.0 {
        (final_eq / initial_capital_idr).powf(1.0 / years) - 1.0
    } else {
        0.0
    };
    let sh = sharpe_ratio(&daily_rets, 0.0, 252.0);
    let so = sortino_ratio(&daily_rets, 0.0, 252.0);
    let mdd = max_drawdown(&equity_vals);
    let ui = ulcer_index(&equity_vals);
    let pr = pain_ratio(cagr * 100.0, ui);
    let dsr = deflated_sharpe_ratio(&daily_rets, n_trials, 252.0);
    let pf = if gross_loss > 1e-6 {
        Some(gross_profit / gross_loss)
    } else {
        None
    };
    let win_rate = if closed > 0 {
        (wins as f64 / closed as f64) * 100.0
    } else {
        0.0
    };
    let j_val = if mdd.abs() > 1e-6 {
        (sh * cagr) / mdd.abs()
    } else {
        0.0
    };

    BacktestReport {
        strategy,
        metrics: BacktestMetrics {
            total_return_pct: finite_or_zero(total_ret * 100.0),
            cagr_pct: finite_or_zero(cagr * 100.0),
            sharpe_ratio: finite_or_zero(sh),
            sortino_ratio: finite_or_zero(so),
            max_drawdown_pct: finite_or_zero(mdd * 100.0),
            profit_factor: pf.map(finite_or_zero),
            win_rate_pct: finite_or_zero(win_rate),
            j_value: finite_or_zero(j_val),
            n_trades: trades.len(),
            ulcer_index: finite_or_zero(ui),
            pain_ratio: finite_or_zero(pr),
            deflated_sharpe: finite_or_zero(dsr),
            blocked_illiquid,
            blocked_ara_arb,
        },
        equity_curve,
        trades,
        folds,
        benchmark_curve,
    }
}

#[derive(Clone, Copy)]
struct CausalBarStats<'a> {
    bar: &'a OhlcvBar,
    prev_close: Option<f64>,
    adv20_idr: Option<f64>,
    vol_20d_ann: Option<f64>,
    vol_20d_daily: Option<f64>,
    atr_14: Option<f64>,
}

struct CausalBarIndex<'a> {
    by_ticker_date: HashMap<String, HashMap<String, f64>>,
    stats_by_ticker_date: HashMap<&'a str, HashMap<&'a str, CausalBarStats<'a>>>,
    deduped_by_ticker: HashMap<&'a str, Vec<&'a OhlcvBar>>,
    mkt_breadth_50d_by_date: HashMap<String, f64>,
}

fn build_causal_bar_index<'a>(
    tickers_bars: impl IntoIterator<Item = (&'a str, &'a [OhlcvBar])>,
    min_adv20_idr: f64,
) -> CausalBarIndex<'a> {
    let mut by_ticker_date: HashMap<String, HashMap<String, f64>> = HashMap::new();
    let mut stats_by_ticker_date: HashMap<&'a str, HashMap<&'a str, CausalBarStats<'a>>> =
        HashMap::new();
    let mut deduped_by_ticker: HashMap<&'a str, Vec<&'a OhlcvBar>> = HashMap::new();
    // (all_cnt, all_above, liq_cnt, liq_above) per date; prefer liquid tickers when >= 5 have SMA50.
    let mut breadth_counts: HashMap<&'a str, (usize, usize, usize, usize)> = HashMap::new();

    for (tk, bars) in tickers_bars {
        let mut sorted_bars: Vec<&OhlcvBar> = bars.iter().collect();
        // Stable sort preserves input order so deduplication keeps the last bar per date.
        sorted_bars.sort_by(|a, b| a.date.cmp(&b.date));
        let mut deduped: Vec<&OhlcvBar> = Vec::with_capacity(sorted_bars.len());
        for bar in sorted_bars {
            if let Some(last) = deduped.last_mut() {
                if last.date == bar.date {
                    *last = bar;
                    continue;
                }
            }
            deduped.push(bar);
        }

        let pmap = by_ticker_date.entry(tk.to_string()).or_default();
        let mut smap: HashMap<&'a str, CausalBarStats<'a>> = HashMap::with_capacity(deduped.len());
        let mut rets_buf: Vec<f64> = Vec::with_capacity(20);
        let mut tr_buf: Vec<f64> = Vec::with_capacity(deduped.len());
        for (idx, &bar) in deduped.iter().enumerate() {
            pmap.insert(bar.date.clone(), bar.close);
            let prev_close = if idx > 0 {
                Some(deduped[idx - 1].close)
            } else {
                None
            };
            let tr = if idx == 0 {
                if bar.high.is_finite() && bar.low.is_finite() {
                    bar.high - bar.low
                } else {
                    f64::NAN
                }
            } else {
                let pc = deduped[idx - 1].close;
                if bar.high.is_finite() && bar.low.is_finite() && pc.is_finite() {
                    (bar.high - bar.low)
                        .max((bar.high - pc).abs())
                        .max((bar.low - pc).abs())
                } else {
                    f64::NAN
                }
            };
            tr_buf.push(tr);
            let atr_14 = if idx >= 13 {
                let mean = tr_buf[idx - 13..=idx].iter().sum::<f64>() / 14.0;
                if mean.is_finite() && mean > 0.0 {
                    Some(mean)
                } else {
                    None
                }
            } else {
                None
            };
            let win_start = idx.saturating_sub(19);
            let mut dv_sum = 0.0_f64;
            let mut dv_cnt = 0usize;
            for b in &deduped[win_start..=idx] {
                if b.close.is_finite() && b.close > 0.0 && b.volume > 0 {
                    let dv = b.close * (b.volume as f64);
                    if dv.is_finite() && dv > 0.0 {
                        dv_sum += dv;
                        dv_cnt += 1;
                    }
                }
            }
            let adv20_idr = if dv_cnt > 0 {
                let mean = dv_sum / (dv_cnt as f64);
                if mean.is_finite() && mean > 0.0 {
                    Some(mean)
                } else {
                    None
                }
            } else {
                None
            };
            if idx >= 49 && bar.close.is_finite() && bar.close > 0.0 {
                let mut sma_sum = 0.0_f64;
                let mut valid = true;
                for b in &deduped[idx - 49..=idx] {
                    if b.close.is_finite() && b.close > 0.0 {
                        sma_sum += b.close;
                    } else {
                        valid = false;
                        break;
                    }
                }
                if valid {
                    let sma_50 = sma_sum / 50.0;
                    if sma_50.is_finite() && sma_50 > 0.0 {
                        let above = usize::from(bar.close > sma_50);
                        let entry = breadth_counts
                            .entry(bar.date.as_str())
                            .or_insert((0, 0, 0, 0));
                        entry.0 += 1;
                        entry.1 += above;
                        let is_liquid = min_adv20_idr <= 0.0
                            || adv20_idr.map(|a| a >= min_adv20_idr).unwrap_or(false);
                        if is_liquid {
                            entry.2 += 1;
                            entry.3 += above;
                        }
                    }
                }
            }
            rets_buf.clear();
            let ret_start = win_start.max(1);
            if idx >= ret_start {
                for j in ret_start..=idx {
                    let prev = deduped[j - 1].close;
                    let curr = deduped[j].close;
                    if prev.is_finite() && prev > 0.0 && curr.is_finite() && curr > 0.0 {
                        rets_buf.push((curr / prev) - 1.0);
                    }
                }
            }
            let vol_20d_daily = if rets_buf.len() >= 5 {
                let daily_vol = annualized_volatility(&rets_buf, 1.0);
                if daily_vol.is_finite() {
                    Some(daily_vol)
                } else {
                    None
                }
            } else {
                None
            };
            let vol_20d_ann = vol_20d_daily.map(|v| v * 252.0_f64.sqrt());
            smap.insert(
                bar.date.as_str(),
                CausalBarStats {
                    bar,
                    prev_close,
                    adv20_idr,
                    vol_20d_ann,
                    vol_20d_daily,
                    atr_14,
                },
            );
        }
        stats_by_ticker_date.insert(tk, smap);
        deduped_by_ticker.insert(tk, deduped);
    }

    let mut mkt_breadth_50d_by_date: HashMap<String, f64> = HashMap::new();
    for (date, (all_cnt, all_above, liq_cnt, liq_above)) in breadth_counts {
        if liq_cnt >= 5 {
            mkt_breadth_50d_by_date.insert(date.to_string(), liq_above as f64 / liq_cnt as f64);
        } else if all_cnt >= 5 {
            mkt_breadth_50d_by_date.insert(date.to_string(), all_above as f64 / all_cnt as f64);
        }
    }

    CausalBarIndex {
        by_ticker_date,
        stats_by_ticker_date,
        deduped_by_ticker,
        mkt_breadth_50d_by_date,
    }
}

pub fn run_momentum_backtest(
    panels: &[(String, Vec<OhlcvBar>)],
    cfg: &BacktestConfig,
) -> BacktestReport {
    let cost_model = TransactionCostModel {
        commission_buy_pct: cfg.commission_pct,
        commission_sell_pct: cfg.commission_pct,
        slippage_pct: cfg.slippage_pct,
        ..TransactionCostModel::default()
    };

    let bar_index = build_causal_bar_index(
        panels
            .iter()
            .map(|(tk, bars)| (tk.as_str(), bars.as_slice())),
        cfg.min_adv20_idr,
    );

    let mut date_set: BTreeSet<String> = Default::default();
    let mut sig_by_ticker_date: HashMap<&str, HashMap<&str, i32>> = HashMap::new();

    for (tk, deduped) in &bar_index.deduped_by_ticker {
        let owned: Vec<OhlcvBar> = deduped.iter().map(|b| (*b).clone()).collect();
        let sigs = momentum_signals(&owned, cfg.momentum_window);
        let smap = sig_by_ticker_date.entry(*tk).or_default();
        for (bar, s) in deduped.iter().zip(sigs) {
            date_set.insert(bar.date.clone());
            smap.insert(bar.date.as_str(), s);
        }
    }

    let mut cash_idr = cfg.initial_capital_idr;
    let mut shares_held: HashMap<String, i64> = HashMap::new();
    let mut avg_cost: HashMap<String, f64> = HashMap::new();
    let mut last_price: HashMap<String, f64> = HashMap::new();
    let mut trades = Vec::new();
    let mut equity_vals = Vec::new();
    let mut dates_vec = Vec::new();
    let mut gross_profit = 0.0_f64;
    let mut gross_loss = 0.0_f64;
    let mut wins = 0usize;
    let mut closed = 0usize;
    let mut blocked_illiquid = 0usize;
    let mut blocked_ara_arb = 0usize;

    for date in date_set {
        for (tk, _) in panels {
            if let Some(&px) = bar_index.by_ticker_date.get(tk).and_then(|m| m.get(&date)) {
                if px.is_finite() && px > 0.0 {
                    last_price.insert(tk.clone(), px);
                }
            }
            let sig = *sig_by_ticker_date
                .get(tk.as_str())
                .and_then(|m| m.get(date.as_str()))
                .unwrap_or(&0);
            if sig == 0 {
                continue;
            }
            let Some(&st) = bar_index
                .stats_by_ticker_date
                .get(tk.as_str())
                .and_then(|m| m.get(date.as_str()))
            else {
                continue;
            };
            let (bar, prev_close, adv20) = (st.bar, st.prev_close, st.adv20_idr);
            let px = bar.close;
            if !px.is_finite() || px <= 0.0 {
                continue;
            }
            let held = *shares_held.get(tk).unwrap_or(&0);
            let rounded_px_sen = round_idx_px_sen(px);

            if sig == 1 && held == 0 {
                if cfg.min_adv20_idr > 0.0
                    && adv20.map(|a| a < cfg.min_adv20_idr).unwrap_or(true)
                {
                    blocked_illiquid += 1;
                    continue;
                }
                if prev_close.map(|pc| is_idx_ara_locked(bar, pc)).unwrap_or(false) {
                    blocked_ara_arb += 1;
                    continue;
                }
                let mut budget = cash_idr * cfg.position_pct;
                if cfg.max_adv_participation > 0.0 {
                    if let Some(a) = adv20 {
                        budget = budget.min(a * cfg.max_adv_participation);
                    }
                }
                let lots = (budget / (px * 100.0)).floor() as i64;
                if lots > 0 {
                    let qty = lots * 100;
                    if let Ok(cb) =
                        cost_model.compute_with_adv(Side::Buy, qty, rounded_px_sen, adv20)
                    {
                        let req = (-cb.cash_impact_sen as f64) / (SEN_PER_IDR as f64);
                        if req <= cash_idr {
                            cash_idr -= req;
                            let exec_idr = (cb.execution_price_sen as f64) / (SEN_PER_IDR as f64);
                            shares_held.insert(tk.clone(), qty);
                            avg_cost.insert(tk.clone(), exec_idr);
                            trades.push(BacktestTrade {
                                date: date.clone(),
                                ticker: tk.clone(),
                                side: "BUY".to_string(),
                                shares: qty,
                                price_idr: exec_idr,
                                pnl_idr: None,
                            });
                        }
                    }
                }
            } else if sig == -1 && held >= 100 {
                if prev_close.map(|pc| is_idx_arb_locked(bar, pc)).unwrap_or(false) {
                    blocked_ara_arb += 1;
                    continue;
                }
                if let Ok(cb) = cost_model.compute_with_adv(Side::Sell, held, rounded_px_sen, adv20)
                {
                    let proceeds = (cb.cash_impact_sen as f64) / (SEN_PER_IDR as f64);
                    let exec_idr = (cb.execution_price_sen as f64) / (SEN_PER_IDR as f64);
                    let entry = *avg_cost.get(tk).unwrap_or(&exec_idr);
                    let pnl = proceeds - entry * (held as f64);
                    cash_idr += proceeds;
                    shares_held.remove(tk);
                    avg_cost.remove(tk);
                    closed += 1;
                    if pnl > 0.0 {
                        gross_profit += pnl;
                        wins += 1;
                    } else {
                        gross_loss += pnl.abs();
                    }
                    trades.push(BacktestTrade {
                        date: date.clone(),
                        ticker: tk.clone(),
                        side: "SELL".to_string(),
                        shares: held,
                        price_idr: exec_idr,
                        pnl_idr: Some(pnl),
                    });
                }
            }
        }

        let mv: f64 = shares_held
            .iter()
            .map(|(tk, &qty)| (*last_price.get(tk).unwrap_or(&0.0)) * (qty as f64))
            .sum();
        equity_vals.push(cash_idr + mv);
        dates_vec.push(date);
    }

    finalize_report(
        "momentum".to_string(),
        dates_vec,
        equity_vals,
        trades,
        &bar_index.by_ticker_date,
        cfg.initial_capital_idr,
        gross_profit,
        gross_loss,
        wins,
        closed,
        None,
        cfg.n_trials,
        blocked_illiquid,
        blocked_ara_arb,
    )
}

pub fn replay_oos_predictions(
    bars_by_ticker: &HashMap<String, Vec<OhlcvBar>>,
    oos_rows: &[OosPredRow],
    cfg: &BacktestConfig,
    threshold: f64,
) -> BacktestReport {
    let cost_model = TransactionCostModel {
        commission_buy_pct: cfg.commission_pct,
        commission_sell_pct: cfg.commission_pct,
        slippage_pct: cfg.slippage_pct,
        ..TransactionCostModel::default()
    };

    if oos_rows.is_empty() {
        return finalize_report(
            "oos_replay".to_string(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            &HashMap::new(),
            cfg.initial_capital_idr,
            0.0,
            0.0,
            0,
            0,
            None,
            cfg.n_trials,
            0,
            0,
        );
    }

    let mut preds_by_date: BTreeMap<String, Vec<&OosPredRow>> = BTreeMap::new();
    let mut fold_ids_by_date: HashMap<String, i64> = HashMap::new();
    for r in oos_rows {
        preds_by_date.entry(r.date.clone()).or_default().push(r);
        fold_ids_by_date.entry(r.date.clone()).or_insert(r.fold_id);
    }

    let min_date = preds_by_date.keys().next().cloned().unwrap_or_default();
    let max_date = preds_by_date.keys().next_back().cloned().unwrap_or_default();

    let bar_index = build_causal_bar_index(
        bars_by_ticker
            .iter()
            .map(|(tk, bars)| (tk.as_str(), bars.as_slice())),
        cfg.min_adv20_idr,
    );
    let mut date_set: BTreeSet<String> = preds_by_date.keys().cloned().collect();
    for pmap in bar_index.by_ticker_date.values() {
        for d in pmap.keys() {
            if *d >= min_date && *d <= max_date {
                date_set.insert(d.clone());
            }
        }
    }

    let mut cash_idr = cfg.initial_capital_idr;
    let mut shares_held: HashMap<String, i64> = HashMap::new();
    let mut avg_cost: HashMap<String, f64> = HashMap::new();
    let mut entry_ref_close: HashMap<String, f64> = HashMap::new();
    let mut entry_atr_14: HashMap<String, Option<f64>> = HashMap::new();
    let mut bars_held: HashMap<String, usize> = HashMap::new();
    let mut last_price: HashMap<String, f64> = HashMap::new();
    let mut trades = Vec::new();
    let mut equity_vals = Vec::new();
    let mut dates_vec = Vec::new();
    let mut gross_profit = 0.0_f64;
    let mut gross_loss = 0.0_f64;
    let mut wins = 0usize;
    let mut closed = 0usize;
    let mut blocked_illiquid = 0usize;
    let mut blocked_ara_arb = 0usize;

    for date in date_set {
        for (tk, pmap) in &bar_index.by_ticker_date {
            if let Some(&px) = pmap.get(&date) {
                if px.is_finite() && px > 0.0 {
                    last_price.insert(tk.clone(), px);
                }
            }
        }

        let day_preds = preds_by_date.get(&date);
        let mut pred_map: HashMap<&str, &OosPredRow> =
            HashMap::with_capacity(day_preds.map(|v| v.len()).unwrap_or(0));
        if let Some(preds) = day_preds {
            for p in preds {
                pred_map.insert(p.ticker.as_str(), *p);
            }
        }

        // Exit held positions on ATR-matched SL/TP, vertical time stop, or bearish signal after min_hold_bars.
        let mut exited_today: BTreeSet<String> = BTreeSet::new();
        let held_tickers: Vec<String> = shares_held.keys().cloned().collect();
        for tk in held_tickers {
            let Some(&st) = bar_index
                .stats_by_ticker_date
                .get(tk.as_str())
                .and_then(|m| m.get(date.as_str()))
            else {
                continue;
            };
            let (bar, prev_close, adv20) = (st.bar, st.prev_close, st.adv20_idr);
            let held = *shares_held.get(&tk).unwrap_or(&0);
            let px = bar.close;
            if held < 100 || !px.is_finite() || px <= 0.0 {
                continue;
            }
            let held_bars = *bars_held
                .entry(tk.clone())
                .and_modify(|c| *c += 1)
                .or_insert(1);
            let ref_close = *entry_ref_close.get(&tk).unwrap_or(&px);
            let e_atr = entry_atr_14
                .get(&tk)
                .copied()
                .flatten()
                .filter(|a| a.is_finite() && *a > 0.0);
            // shortcut: fallback -5%/+3% barriers when entry ATR14 is unavailable during warmup (< 14 bars)
            let sl_hit = cfg.stop_loss_atr_mult > 0.0
                && match e_atr {
                    Some(atr) => px <= ref_close - cfg.stop_loss_atr_mult * atr,
                    None => px <= ref_close * 0.95,
                };
            let tp_hit = cfg.take_profit_atr_mult > 0.0
                && match e_atr {
                    Some(atr) => px >= ref_close + cfg.take_profit_atr_mult * atr,
                    None => px >= ref_close * 1.03,
                };
            let time_exit = cfg.max_hold_bars > 0 && held_bars >= cfg.max_hold_bars;
            let bearish = pred_map
                .get(tk.as_str())
                .map(|p| {
                    p.p_loss > p.p_profit + 0.03
                        || (p.p_profit < threshold * 0.75
                            && p.alpha_z.map(|z| z <= 0.0).unwrap_or(true))
                })
                .unwrap_or(false);
            let signal_exit = held_bars >= cfg.min_hold_bars && bearish;
            if sl_hit || tp_hit || time_exit || signal_exit {
                if prev_close.map(|pc| is_idx_arb_locked(bar, pc)).unwrap_or(false) {
                    blocked_ara_arb += 1;
                    continue;
                }
                let rounded_px_sen = round_idx_px_sen(px);
                if let Ok(cb) =
                    cost_model.compute_with_adv(Side::Sell, held, rounded_px_sen, adv20)
                {
                    let proceeds = (cb.cash_impact_sen as f64) / (SEN_PER_IDR as f64);
                    let exec_idr = (cb.execution_price_sen as f64) / (SEN_PER_IDR as f64);
                    let entry = *avg_cost.get(&tk).unwrap_or(&exec_idr);
                    let pnl = proceeds - entry * (held as f64);
                    cash_idr += proceeds;
                    shares_held.remove(&tk);
                    avg_cost.remove(&tk);
                    entry_ref_close.remove(&tk);
                    entry_atr_14.remove(&tk);
                    bars_held.remove(&tk);
                    exited_today.insert(tk.clone());
                    closed += 1;
                    if pnl > 0.0 {
                        gross_profit += pnl;
                        wins += 1;
                    } else {
                        gross_loss += pnl.abs();
                    }
                    trades.push(BacktestTrade {
                        date: date.clone(),
                        ticker: tk,
                        side: "SELL".to_string(),
                        shares: held,
                        price_idr: exec_idr,
                        pnl_idr: Some(pnl),
                    });
                }
            }
        }

        let breadth_blocked = cfg.min_breadth_50d > 0.0
            && bar_index
                .mkt_breadth_50d_by_date
                .get(&date)
                .map(|&brd| brd < cfg.min_breadth_50d)
                .unwrap_or(false);
        if let Some(day_preds) = day_preds.filter(|_| !breadth_blocked) {
            // Rank top-alpha / probability-threshold buy candidates
            let mut candidates: Vec<(&OosPredRow, f64)> = day_preds
                .iter()
                .filter(|p| {
                    !shares_held.contains_key(&p.ticker)
                        && !exited_today.contains(&p.ticker)
                        && p.p_profit >= threshold
                        && (p.p_profit - p.p_loss) >= 0.05
                        && p.alpha_z.map(|z| z > 0.0).unwrap_or(true)
                        && p.meta_confidence
                            .map(|c| c.is_finite() && c >= cfg.min_meta_confidence)
                            .unwrap_or(true)
                })
                .map(|p| {
                    let score = p.alpha_z.unwrap_or(p.p_profit - p.p_loss);
                    (*p, score)
                })
                .collect();
            candidates.sort_by(|a, b| {
                b.1.total_cmp(&a.1)
                    .then_with(|| a.0.ticker.cmp(&b.0.ticker))
            });

            let current_mv: f64 = shares_held
                .iter()
                .map(|(tk, &qty)| (*last_price.get(tk).unwrap_or(&0.0)) * (qty as f64))
                .sum();
            let current_equity = cash_idr + current_mv;
            let mut daily_entries = 0usize;

            for (cand, _) in candidates {
                if (cfg.max_positions > 0 && shares_held.len() >= cfg.max_positions)
                    || (cfg.max_daily_entries > 0 && daily_entries >= cfg.max_daily_entries)
                    || cash_idr < 10_000.0
                {
                    break;
                }
                let Some(&st) = bar_index
                    .stats_by_ticker_date
                    .get(cand.ticker.as_str())
                    .and_then(|m| m.get(date.as_str()))
                else {
                    continue;
                };
                let (bar, prev_close, adv20, vol20) =
                    (st.bar, st.prev_close, st.adv20_idr, st.vol_20d_ann);
                let px = bar.close;
                if !px.is_finite() || px <= 0.0 {
                    continue;
                }
                if cfg.max_vol_20d_daily > 0.0
                    && st
                        .vol_20d_daily
                        .map(|v| v > cfg.max_vol_20d_daily)
                        .unwrap_or(false)
                {
                    continue;
                }
                if cfg.min_adv20_idr > 0.0
                    && adv20.map(|a| a < cfg.min_adv20_idr).unwrap_or(true)
                {
                    blocked_illiquid += 1;
                    continue;
                }
                if prev_close.map(|pc| is_idx_ara_locked(bar, pc)).unwrap_or(false) {
                    blocked_ara_arb += 1;
                    continue;
                }
                let target_pct = if cfg.use_vol_kelly_sizing {
                    vol_kelly_position_pct(
                        cfg.position_pct,
                        Some(cand.p_profit),
                        Some(cand.p_loss),
                        vol20,
                        cfg.target_annual_vol,
                    )
                } else {
                    cfg.position_pct
                };
                let mut budget = (current_equity * target_pct).min(cash_idr);
                if cfg.max_adv_participation > 0.0 {
                    if let Some(a) = adv20 {
                        budget = budget.min(a * cfg.max_adv_participation);
                    }
                }
                let lots = (budget / (px * 100.0)).floor() as i64;
                if lots <= 0 {
                    continue;
                }
                let qty = lots * 100;
                let rounded_px_sen = round_idx_px_sen(px);
                if let Ok(cb) = cost_model.compute_with_adv(Side::Buy, qty, rounded_px_sen, adv20) {
                    let req = (-cb.cash_impact_sen as f64) / (SEN_PER_IDR as f64);
                    if req <= cash_idr {
                        cash_idr -= req;
                        daily_entries += 1;
                        let exec_idr = (cb.execution_price_sen as f64) / (SEN_PER_IDR as f64);
                        shares_held.insert(cand.ticker.clone(), qty);
                        avg_cost.insert(cand.ticker.clone(), exec_idr);
                        entry_ref_close.insert(cand.ticker.clone(), px);
                        entry_atr_14.insert(cand.ticker.clone(), st.atr_14);
                        bars_held.insert(cand.ticker.clone(), 0);
                        trades.push(BacktestTrade {
                            date: date.clone(),
                            ticker: cand.ticker.clone(),
                            side: "BUY".to_string(),
                            shares: qty,
                            price_idr: exec_idr,
                            pnl_idr: None,
                        });
                    }
                }
            }
        }

        let mv: f64 = shares_held
            .iter()
            .map(|(tk, &qty)| (*last_price.get(tk).unwrap_or(&0.0)) * (qty as f64))
            .sum();
        equity_vals.push(cash_idr + mv);
        dates_vec.push(date);
    }

    finalize_report(
        "oos_replay".to_string(),
        dates_vec,
        equity_vals,
        trades,
        &bar_index.by_ticker_date,
        cfg.initial_capital_idr,
        gross_profit,
        gross_loss,
        wins,
        closed,
        Some(&fold_ids_by_date),
        cfg.n_trials,
        blocked_illiquid,
        blocked_ara_arb,
    )
}

fn col_str_opt(col: &dyn Array, i: usize) -> Result<Option<String>, BacktestError> {
    if col.is_null(i) {
        return Ok(None);
    }
    if let Some(a) = col.as_any().downcast_ref::<StringArray>() {
        Ok(Some(a.value(i).to_string()))
    } else if let Some(a) = col.as_any().downcast_ref::<LargeStringArray>() {
        Ok(Some(a.value(i).to_string()))
    } else if let Some(a) = col.as_any().downcast_ref::<StringViewArray>() {
        Ok(Some(a.value(i).to_string()))
    } else {
        Err(BacktestError::Schema(format!(
            "expected string array, got {:?}",
            col.data_type()
        )))
    }
}

fn col_date_str(col: &dyn Array, i: usize) -> Result<String, BacktestError> {
    if let Some(s) = col
        .as_any()
        .downcast_ref::<StringArray>()
        .map(|a| a.value(i).to_string())
        .or_else(|| {
            col.as_any()
                .downcast_ref::<LargeStringArray>()
                .map(|a| a.value(i).to_string())
        })
        .or_else(|| {
            col.as_any()
                .downcast_ref::<StringViewArray>()
                .map(|a| a.value(i).to_string())
        })
    {
        return Ok(s);
    }
    let epoch = NaiveDate::from_ymd_opt(1970, 1, 1).expect("valid epoch");
    if let Some(a) = col.as_any().downcast_ref::<Date32Array>() {
        let d = epoch + Duration::days(a.value(i) as i64);
        return Ok(d.format("%Y-%m-%d").to_string());
    }
    if let Some(a) = col.as_any().downcast_ref::<Date64Array>() {
        let d = epoch + Duration::milliseconds(a.value(i));
        return Ok(d.format("%Y-%m-%d").to_string());
    }
    if let Some(a) = col.as_any().downcast_ref::<TimestampMillisecondArray>() {
        let dt = DateTime::from_timestamp_millis(a.value(i))
            .unwrap_or_else(|| DateTime::from_timestamp(0, 0).expect("epoch"));
        return Ok(dt.format("%Y-%m-%d").to_string());
    }
    if let Some(a) = col.as_any().downcast_ref::<TimestampNanosecondArray>() {
        let dt = DateTime::from_timestamp_nanos(a.value(i));
        return Ok(dt.format("%Y-%m-%d").to_string());
    }
    if let Some(a) = col.as_any().downcast_ref::<Int64Array>() {
        let v = a.value(i);
        if v >= 19_000_000 {
            let y = v / 10_000;
            let m = (v / 100) % 100;
            let d = v % 100;
            return Ok(format!("{y:04}-{m:02}-{d:02}"));
        }
        let d = epoch + Duration::days(v);
        return Ok(d.format("%Y-%m-%d").to_string());
    }
    if let Some(a) = col.as_any().downcast_ref::<Int32Array>() {
        let v = a.value(i) as i64;
        if v >= 19_000_000 {
            let y = v / 10_000;
            let m = (v / 100) % 100;
            let d = v % 100;
            return Ok(format!("{y:04}-{m:02}-{d:02}"));
        }
        let d = epoch + Duration::days(v);
        return Ok(d.format("%Y-%m-%d").to_string());
    }
    Err(BacktestError::Schema(format!(
        "unsupported date column dtype: {:?}",
        col.data_type()
    )))
}

fn col_f64_raw_opt(col: &dyn Array, i: usize) -> Result<Option<f64>, BacktestError> {
    if col.is_null(i) {
        return Ok(None);
    }
    if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
        Ok(Some(a.value(i)))
    } else if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
        Ok(Some(a.value(i) as f64))
    } else {
        Err(BacktestError::Schema(format!(
            "expected float array, got {:?}",
            col.data_type()
        )))
    }
}

fn col_f64_opt(col: &dyn Array, i: usize) -> Result<Option<f64>, BacktestError> {
    if col.is_null(i) {
        return Ok(None);
    }
    if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
        let v = a.value(i);
        Ok(if v.is_finite() { Some(v) } else { None })
    } else if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
        let v = a.value(i) as f64;
        Ok(if v.is_finite() { Some(v) } else { None })
    } else {
        Err(BacktestError::Schema(format!(
            "expected float array, got {:?}",
            col.data_type()
        )))
    }
}

fn col_i64_opt(col: &dyn Array, i: usize) -> Result<Option<i64>, BacktestError> {
    if col.is_null(i) {
        return Ok(None);
    }
    if let Some(a) = col.as_any().downcast_ref::<Int64Array>() {
        Ok(Some(a.value(i)))
    } else if let Some(a) = col.as_any().downcast_ref::<Int32Array>() {
        Ok(Some(a.value(i) as i64))
    } else {
        Err(BacktestError::Schema(format!(
            "expected int array, got {:?}",
            col.data_type()
        )))
    }
}

pub fn load_oos_parquet(path: &Path) -> Result<Vec<OosPredRow>, BacktestError> {
    let file = File::open(path)?;
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)?.build()?;
    let mut rows = Vec::new();

    for batch_res in reader {
        let batch = batch_res?;
        let date_col = batch
            .column_by_name("date")
            .ok_or_else(|| BacktestError::Schema("missing column 'date'".into()))?;
        let ticker_col = batch
            .column_by_name("ticker")
            .ok_or_else(|| BacktestError::Schema("missing column 'ticker'".into()))?;
        let p_loss_col = batch
            .column_by_name("p_loss")
            .ok_or_else(|| BacktestError::Schema("missing column 'p_loss'".into()))?;
        let p_neutral_col = batch
            .column_by_name("p_neutral")
            .ok_or_else(|| BacktestError::Schema("missing column 'p_neutral'".into()))?;
        let p_profit_col = batch
            .column_by_name("p_profit")
            .ok_or_else(|| BacktestError::Schema("missing column 'p_profit'".into()))?;
        let fold_col = batch.column_by_name("fold_id");
        let alpha_col = batch.column_by_name("alpha_z");
        let meta_conf_col = batch.column_by_name("meta_confidence");
        let uncertainty_col = batch.column_by_name("uncertainty");

        for i in 0..batch.num_rows() {
            let date = col_date_str(date_col.as_ref(), i)?;
            let ticker = col_str_opt(ticker_col.as_ref(), i)?
                .ok_or_else(|| BacktestError::Schema("null ticker in oos parquet".into()))?;
            let fold_id = match fold_col {
                Some(c) => col_i64_opt(c.as_ref(), i)?.unwrap_or(0),
                None => 0,
            };
            let p_loss = col_f64_opt(p_loss_col.as_ref(), i)?.unwrap_or(0.0);
            let p_neutral = col_f64_opt(p_neutral_col.as_ref(), i)?.unwrap_or(0.0);
            let p_profit = col_f64_opt(p_profit_col.as_ref(), i)?.unwrap_or(0.0);
            let alpha_z = match alpha_col {
                Some(c) => col_f64_opt(c.as_ref(), i)?,
                None => None,
            };
            let meta_confidence = match meta_conf_col {
                Some(c) => col_f64_raw_opt(c.as_ref(), i)?,
                None => None,
            };
            let uncertainty = match uncertainty_col {
                Some(c) => col_f64_opt(c.as_ref(), i)?,
                None => None,
            };
            rows.push(OosPredRow {
                date,
                ticker,
                fold_id,
                p_loss,
                p_neutral,
                p_profit,
                alpha_z,
                meta_confidence,
                uncertainty,
            });
        }
    }

    rows.sort_by(|a, b| a.date.cmp(&b.date).then_with(|| a.ticker.cmp(&b.ticker)));
    Ok(rows)
}

fn escape_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            _ => out.push(ch),
        }
    }
    out
}

fn render_svg_polyline(
    pts: &[EquityPoint],
    min_eq: f64,
    max_eq: f64,
    w: f64,
    h: f64,
    pad: f64,
) -> String {
    if pts.is_empty() {
        return String::new();
    }
    let span_x = (w - 2.0 * pad).max(1.0);
    let span_y = (h - 2.0 * pad).max(1.0);
    let range_y = (max_eq - min_eq).max(1.0);
    let n = pts.len().max(1);
    let mut coords = Vec::with_capacity(pts.len());
    for (i, p) in pts.iter().enumerate() {
        let x = if n == 1 {
            pad + span_x / 2.0
        } else {
            pad + (i as f64 / (n - 1) as f64) * span_x
        };
        let norm_y = ((p.equity_idr - min_eq) / range_y).clamp(0.0, 1.0);
        let y = pad + (1.0 - norm_y) * span_y;
        coords.push(format!("{x:.1},{y:.1}"));
    }
    coords.join(" ")
}

pub fn render_html_report(report: &BacktestReport, arena: &[ArenaEntry]) -> String {
    let strategy_esc = escape_html(&report.strategy);
    let m = &report.metrics;

    let mut min_eq = f64::INFINITY;
    let mut max_eq = f64::NEG_INFINITY;
    for p in report.equity_curve.iter().chain(report.benchmark_curve.iter()) {
        if p.equity_idr.is_finite() {
            min_eq = min_eq.min(p.equity_idr);
            max_eq = max_eq.max(p.equity_idr);
        }
    }
    if !min_eq.is_finite() || !max_eq.is_finite() {
        min_eq = 0.0;
        max_eq = 100_000_000.0;
    }

    let svg_w = 960.0_f64;
    let svg_h = 280.0_f64;
    let pad = 28.0_f64;
    let eq_line = render_svg_polyline(&report.equity_curve, min_eq, max_eq, svg_w, svg_h, pad);
    let bm_line = render_svg_polyline(&report.benchmark_curve, min_eq, max_eq, svg_w, svg_h, pad);

    let start_lbl = report
        .equity_curve
        .first()
        .map(|p| escape_html(&p.date))
        .unwrap_or_default();
    let end_lbl = report
        .equity_curve
        .last()
        .map(|p| escape_html(&p.date))
        .unwrap_or_default();

    let pf_str = m
        .profit_factor
        .map(|v| format!("{v:.2}"))
        .unwrap_or_else(|| "N/A".to_string());

    let mut arena_rows = String::new();
    for a in arena {
        let status_cls = if a.available { "pos" } else { "muted" };
        let status_txt = if a.available { "READY" } else { "UNAVAILABLE" };
        let ret_cls = if a.total_return_pct >= 0.0 { "pos" } else { "neg" };
        arena_rows.push_str(&format!(
            "<tr><td>{}</td><td>{}</td><td class=\"{}\">{}</td><td class=\"{}\">{:.2}%</td><td>{:.2}%</td><td>{:.2}</td><td>{:.2}</td><td>{:.0}%</td><td class=\"neg\">{:.2}%</td><td>{:.1}%</td><td>{}</td><td class=\"muted\">{}</td></tr>\n",
            escape_html(&a.label),
            escape_html(&a.track),
            status_cls,
            status_txt,
            ret_cls,
            a.total_return_pct,
            a.cagr_pct,
            a.sharpe,
            a.sortino,
            a.deflated_sharpe * 100.0,
            a.max_drawdown_pct,
            a.win_rate,
            a.n_trades,
            escape_html(&a.notes),
        ));
    }

    let mut fold_rows = String::new();
    for f in &report.folds {
        let ret_cls = if f.total_return_pct >= 0.0 { "pos" } else { "neg" };
        fold_rows.push_str(&format!(
            "<tr><td>Fold {}</td><td>{}</td><td>{}</td><td>{}</td><td class=\"{}\">{:.2}%</td><td class=\"neg\">{:.2}%</td><td>{:.2}</td><td>{}</td><td>{:.1}%</td></tr>\n",
            f.fold_id,
            escape_html(&f.start_date),
            escape_html(&f.end_date),
            f.n_bars,
            ret_cls,
            f.total_return_pct,
            f.max_drawdown_pct,
            f.sharpe,
            f.n_trades,
            f.win_rate,
        ));
    }

    let mut trade_rows = String::new();
    for t in report.trades.iter().rev().take(150) {
        let side_cls = if t.side == "BUY" { "pos" } else { "warn" };
        let pnl_cell = match t.pnl_idr {
            Some(v) => {
                let c = if v >= 0.0 { "pos" } else { "neg" };
                format!("<td class=\"{c}\">Rp {v:.0}</td>")
            }
            None => "<td class=\"muted\">-</td>".to_string(),
        };
        trade_rows.push_str(&format!(
            "<tr><td>{}</td><td>{}</td><td class=\"{}\">{}</td><td>{}</td><td>Rp {:.0}</td>{}</tr>\n",
            escape_html(&t.date),
            escape_html(&t.ticker),
            side_cls,
            escape_html(&t.side),
            t.shares,
            t.price_idr,
            pnl_cell,
        ));
    }

    let ret_cls = if m.total_return_pct >= 0.0 { "pos" } else { "neg" };

    format!(
        r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Folium Backtest Report - {strategy_esc}</title>
<style>
  :root {{
    --bg: #121212;
    --panel: #181818;
    --raised: #242424;
    --border: #282828;
    --border-strong: #535353;
    --text: #FFFFFF;
    --text-sec: #B3B3B3;
    --muted: #727272;
    --accent: #1DB954;
    --accent-hover: #1ED760;
    --neg: #E22134;
    --warn: #E8B84B;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.45;
  }}
  h1, h2 {{ margin: 0 0 12px 0; font-weight: 600; }}
  h1 {{ font-size: 1.5rem; }}
  h2 {{ font-size: 1.1rem; color: var(--text-sec); margin-top: 24px; }}
  .sub {{ color: var(--text-sec); font-size: 0.9rem; margin-bottom: 20px; }}
  .grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 12px; margin-bottom: 20px;
  }}
  .card {{
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 8px; padding: 14px;
  }}
  .kpi-label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; }}
  .kpi-val {{ font-size: 1.35rem; font-weight: 700; margin-top: 4px; }}
  .panel {{
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 8px; padding: 16px; margin-bottom: 20px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--text-sec); font-weight: 600; background: var(--raised); }}
  .pos {{ color: var(--accent); }}
  .neg {{ color: var(--neg); }}
  .warn {{ color: var(--warn); }}
  .muted {{ color: var(--muted); }}
  .legend {{ display: flex; gap: 16px; font-size: 0.85rem; color: var(--text-sec); margin-bottom: 8px; }}
  .swatch {{ display: inline-block; width: 14px; height: 3px; vertical-align: middle; margin-right: 6px; }}
</style>
</head>
<body>
  <h1>Folium Backtest &amp; Strategy Arena</h1>
  <div class="sub">Strategy: <strong>{strategy_esc}</strong> &middot; Window: {start_lbl} to {end_lbl}</div>

  <div class="grid">
    <div class="card"><div class="kpi-label">Total Return</div><div class="kpi-val {ret_cls}">{:.2}%</div></div>
    <div class="card"><div class="kpi-label">CAGR</div><div class="kpi-val">{:.2}%</div></div>
    <div class="card"><div class="kpi-label">Sharpe Ratio</div><div class="kpi-val">{:.2}</div></div>
    <div class="card"><div class="kpi-label">Sortino Ratio</div><div class="kpi-val">{:.2}</div></div>
    <div class="card"><div class="kpi-label">Max Drawdown</div><div class="kpi-val neg">{:.2}%</div></div>
    <div class="card"><div class="kpi-label">Win Rate</div><div class="kpi-val">{:.1}%</div></div>
    <div class="card"><div class="kpi-label">Profit Factor</div><div class="kpi-val">{pf_str}</div></div>
    <div class="card"><div class="kpi-label">Trades</div><div class="kpi-val">{}</div></div>
    <div class="card"><div class="kpi-label">Ulcer Index</div><div class="kpi-val">{:.2}%</div></div>
    <div class="card"><div class="kpi-label">Pain Ratio</div><div class="kpi-val">{:.2}</div></div>
    <div class="card"><div class="kpi-label">Deflated Sharpe</div><div class="kpi-val">{:.0}%</div></div>
  </div>

  <div class="panel">
    <h2>Equity vs Equal-Weight Benchmark</h2>
    <div class="legend">
      <span><span class="swatch" style="background:#1DB954;"></span>Strategy Equity</span>
      <span><span class="swatch" style="background:#B3B3B3;"></span>Benchmark (Buy &amp; Hold)</span>
    </div>
    <svg viewBox="0 0 {svg_w} {svg_h}" width="100%" height="260" role="img" aria-label="Equity Curve">
      <rect x="0" y="0" width="{svg_w}" height="{svg_h}" fill="#121212" rx="6" />
      <line x1="{pad}" y1="{pad}" x2="{pad}" y2="{y_bot}" stroke="#282828" stroke-width="1" />
      <line x1="{pad}" y1="{y_bot}" x2="{x_right}" y2="{y_bot}" stroke="#282828" stroke-width="1" />
      <polyline fill="none" stroke="#B3B3B3" stroke-width="1.5" stroke-dasharray="5,4" points="{bm_line}" />
      <polyline fill="none" stroke="#1DB954" stroke-width="2.2" points="{eq_line}" />
      <text x="{pad}" y="{y_lbl}" fill="#727272" font-size="11">{start_lbl}</text>
      <text x="{x_end_lbl}" y="{y_lbl}" fill="#727272" font-size="11" text-anchor="end">{end_lbl}</text>
      <text x="{x_right}" y="18" fill="#B3B3B3" font-size="11" text-anchor="end">Range: Rp {min_eq:.0} - Rp {max_eq:.0}</text>
    </svg>
  </div>

  <div class="panel">
    <h2>Strategy Arena Comparison</h2>
    <table>
      <thead>
        <tr><th>Strategy</th><th>Track</th><th>Status</th><th>Return</th><th>CAGR</th><th>Sharpe</th><th>Sortino</th><th>DSR</th><th>Max DD</th><th>Win Rate</th><th>Trades</th><th>Notes</th></tr>
      </thead>
      <tbody>{arena_rows}</tbody>
    </table>
  </div>

  <div class="panel">
    <h2>Walk-Forward Folds</h2>
    <table>
      <thead>
        <tr><th>Fold</th><th>Start</th><th>End</th><th>Bars</th><th>Return</th><th>Max DD</th><th>Sharpe</th><th>Trades</th><th>Win Rate</th></tr>
      </thead>
      <tbody>{fold_rows}</tbody>
    </table>
  </div>

  <div class="panel">
    <h2>Recent Trades (up to 150)</h2>
    <table>
      <thead>
        <tr><th>Date</th><th>Ticker</th><th>Side</th><th>Shares</th><th>Price</th><th>Realized P&amp;L</th></tr>
      </thead>
      <tbody>{trade_rows}</tbody>
    </table>
  </div>
</body>
</html>
"##,
        m.total_return_pct,
        m.cagr_pct,
        m.sharpe_ratio,
        m.sortino_ratio,
        m.max_drawdown_pct,
        m.win_rate_pct,
        m.n_trades,
        m.ulcer_index,
        m.pain_ratio,
        m.deflated_sharpe * 100.0,
        y_bot = svg_h - pad,
        x_right = svg_w - pad,
        y_lbl = svg_h - 8.0,
        x_end_lbl = svg_w - pad,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::arrow_writer::ArrowWriter;
    use std::sync::Arc;
    use tempfile::tempdir;

    fn sample_bars(ticker: &str, n: usize) -> Vec<OhlcvBar> {
        (0..n)
            .map(|i| {
                let px = 1000.0 + (i as f64) * 8.0 + ((i % 5) as f64) * 3.0;
                OhlcvBar {
                    date: format!("2026-{:02}-{:02}", 1 + (i / 28), (i % 28) + 1),
                    ticker: ticker.into(),
                    open: px,
                    high: px * 1.01,
                    low: px * 0.99,
                    close: px,
                    volume: 1_000_000,
                    log_return: None,
                }
            })
            .collect()
    }

    #[test]
    fn momentum_backtest_conserves_finite_metrics() {
        let bars = sample_bars("TEST.JK", 80);
        let rep = run_momentum_backtest(&[("TEST.JK".into(), bars)], &BacktestConfig::default());
        assert!(rep.metrics.total_return_pct.is_finite());
        assert!(rep.metrics.sharpe_ratio.is_finite());
        assert_eq!(rep.equity_curve.len(), 80);
        assert_eq!(rep.benchmark_curve.len(), 80);
        assert_eq!(rep.folds.len(), 4);
    }

    #[test]
    fn oos_parquet_handles_string_view_and_float32() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("oos.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("date", DataType::Utf8View, false),
            Field::new("ticker", DataType::Utf8View, false),
            Field::new("fold_id", DataType::Int32, false),
            Field::new("p_loss", DataType::Float32, false),
            Field::new("p_neutral", DataType::Float32, false),
            Field::new("p_profit", DataType::Float32, false),
            Field::new("alpha_z", DataType::Float32, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringViewArray::from(vec!["2026-01-02", "2026-01-03"])),
                Arc::new(StringViewArray::from(vec!["BBCA.JK", "BBCA.JK"])),
                Arc::new(Int32Array::from(vec![0, 1])),
                Arc::new(Float32Array::from(vec![0.1, 0.5])),
                Arc::new(Float32Array::from(vec![0.2, 0.2])),
                Arc::new(Float32Array::from(vec![0.7, 0.3])),
                Arc::new(Float32Array::from(vec![Some(1.4), Some(-0.6)])),
            ],
        )
        .unwrap();
        let f = File::create(&path).unwrap();
        let mut w = ArrowWriter::try_new(f, schema, None).unwrap();
        w.write(&batch).unwrap();
        w.close().unwrap();

        let rows = load_oos_parquet(&path).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].ticker, "BBCA.JK");
        assert!((rows[0].p_profit - 0.7).abs() < 1e-5);
        assert_eq!(rows[1].fold_id, 1);
    }

    #[test]
    fn replay_oos_and_render_html_work() {
        let mut bars_map = HashMap::new();
        bars_map.insert("BBCA.JK".into(), sample_bars("BBCA.JK", 20));
        let oos: Vec<OosPredRow> = (0..20)
            .map(|i| OosPredRow {
                date: format!("2026-01-{:02}", i + 1),
                ticker: "BBCA.JK".into(),
                fold_id: (i / 10) as i64,
                p_loss: if i > 14 { 0.65 } else { 0.15 },
                p_neutral: 0.20,
                p_profit: if i > 14 { 0.15 } else { 0.65 },
                alpha_z: Some(if i > 14 { -1.2 } else { 1.5 }),
                meta_confidence: None,
                uncertainty: None,
            })
            .collect();
        let mut rep = replay_oos_predictions(&bars_map, &oos, &BacktestConfig::default(), 0.45);
        rep.strategy = "test<script>alert(1)</script>".into();
        assert!(!rep.folds.is_empty());
        assert_eq!(rep.benchmark_curve.len(), rep.equity_curve.len());

        let html = render_html_report(&rep, &[]);
        assert!(html.contains("#121212"));
        assert!(html.contains("#1DB954"));
        assert!(!html.contains("<script>alert(1)</script>"));
        assert!(html.contains("&lt;script&gt;alert(1)&lt;/script&gt;"));
    }

    #[test]
    fn replay_oos_rejects_high_beta_coinflip_and_accepts_conviction_spread() {
        let mut bars_map = HashMap::new();
        bars_map.insert("BETA.JK".into(), sample_bars("BETA.JK", 6));
        bars_map.insert("ALFA.JK".into(), sample_bars("ALFA.JK", 6));
        let oos = vec![
            OosPredRow {
                date: "2026-01-01".into(),
                ticker: "BETA.JK".into(),
                fold_id: 0,
                p_loss: 0.48,
                p_neutral: 0.04,
                p_profit: 0.48,
                alpha_z: None,
                meta_confidence: None,
                uncertainty: None,
            },
            OosPredRow {
                date: "2026-01-02".into(),
                ticker: "BETA.JK".into(),
                fold_id: 0,
                p_loss: 0.45,
                p_neutral: 0.07,
                p_profit: 0.48,
                alpha_z: None,
                meta_confidence: None,
                uncertainty: None,
            },
            OosPredRow {
                date: "2026-01-03".into(),
                ticker: "ALFA.JK".into(),
                fold_id: 0,
                p_loss: 0.18,
                p_neutral: 0.20,
                p_profit: 0.62,
                alpha_z: None,
                meta_confidence: None,
                uncertainty: None,
            },
        ];
        // Both thresholds reject high-beta coin-flip/thin-spread rows while accepting conviction spread.
        let rep = replay_oos_predictions(&bars_map, &oos, &BacktestConfig::default(), 0.55);
        assert_eq!(rep.metrics.n_trades, 1);
        assert_eq!(rep.trades[0].ticker, "ALFA.JK");
        assert_eq!(rep.trades[0].side, "BUY");

        let rep_45 = replay_oos_predictions(&bars_map, &oos, &BacktestConfig::default(), 0.45);
        assert_eq!(rep_45.metrics.n_trades, 1);
        assert_eq!(rep_45.trades[0].ticker, "ALFA.JK");
    }

    #[test]
    fn replay_oos_blocks_illiquid_and_ara_arb_locked_bars() {
        let mk_bar = |date: &str, ticker: &str, high: f64, low: f64, close: f64, volume: i64| {
            OhlcvBar {
                date: date.into(),
                ticker: ticker.into(),
                open: close,
                high,
                low,
                close,
                volume,
                log_return: None,
            }
        };
        let bull = |date: &str, ticker: &str| OosPredRow {
            date: date.into(),
            ticker: ticker.into(),
            fold_id: 0,
            p_loss: 0.15,
            p_neutral: 0.15,
            p_profit: 0.70,
            alpha_z: Some(1.5),
            meta_confidence: None,
            uncertainty: None,
        };
        let bear = |date: &str, ticker: &str| OosPredRow {
            date: date.into(),
            ticker: ticker.into(),
            fold_id: 0,
            p_loss: 0.70,
            p_neutral: 0.15,
            p_profit: 0.15,
            alpha_z: Some(-1.5),
            meta_confidence: None,
            uncertainty: None,
        };

        // Illiquid BUY blocked (adv20 = 100M < 1B)
        let mut illiq_bars = HashMap::new();
        illiq_bars.insert(
            "ILLQ.JK".into(),
            vec![
                mk_bar("2026-01-01", "ILLQ.JK", 1010.0, 990.0, 1000.0, 100_000),
                mk_bar("2026-01-02", "ILLQ.JK", 1010.0, 990.0, 1000.0, 100_000),
            ],
        );
        let illiq_oos = vec![bull("2026-01-02", "ILLQ.JK")];
        let illiq_rep =
            replay_oos_predictions(&illiq_bars, &illiq_oos, &BacktestConfig::default(), 0.55);
        assert_eq!(illiq_rep.metrics.n_trades, 0);
        assert!(illiq_rep.metrics.blocked_illiquid >= 1);

        // ARA-locked BUY blocked (+25% limit locked at high for 1000 IDR prev_close)
        let mut ara_bars = HashMap::new();
        ara_bars.insert(
            "ARAX.JK".into(),
            vec![
                mk_bar("2026-01-01", "ARAX.JK", 1000.0, 1000.0, 1000.0, 5_000_000),
                mk_bar("2026-01-02", "ARAX.JK", 1250.0, 1100.0, 1250.0, 5_000_000),
            ],
        );
        let ara_oos = vec![bull("2026-01-02", "ARAX.JK")];
        let ara_rep = replay_oos_predictions(&ara_bars, &ara_oos, &BacktestConfig::default(), 0.55);
        assert_eq!(ara_rep.metrics.n_trades, 0);
        assert!(ara_rep.metrics.blocked_ara_arb >= 1);

        // ARB-locked SELL blocked (-25% limit locked at low), then exits once unlocked
        let mut arb_bars = HashMap::new();
        arb_bars.insert(
            "ARBX.JK".into(),
            vec![
                mk_bar("2026-01-01", "ARBX.JK", 1010.0, 990.0, 1000.0, 5_000_000),
                mk_bar("2026-01-02", "ARBX.JK", 900.0, 750.0, 750.0, 5_000_000),
                mk_bar("2026-01-03", "ARBX.JK", 800.0, 740.0, 770.0, 5_000_000),
            ],
        );
        let arb_oos = vec![
            bull("2026-01-01", "ARBX.JK"),
            bear("2026-01-02", "ARBX.JK"),
            bear("2026-01-03", "ARBX.JK"),
        ];
        let arb_rep = replay_oos_predictions(&arb_bars, &arb_oos, &BacktestConfig::default(), 0.55);
        assert_eq!(arb_rep.metrics.blocked_ara_arb, 1);
        assert_eq!(arb_rep.metrics.n_trades, 2);
        assert_eq!(arb_rep.trades[0].side, "BUY");
        assert_eq!(arb_rep.trades[1].side, "SELL");
        assert_eq!(arb_rep.trades[1].date, "2026-01-03");
    }

    #[test]
    fn vol_kelly_sizes_lower_on_high_volatility_than_low_volatility() {
        let low_vol = vol_kelly_position_pct(0.25, Some(0.65), Some(0.20), Some(0.15), 0.20);
        let high_vol = vol_kelly_position_pct(0.25, Some(0.65), Some(0.20), Some(0.60), 0.20);
        assert!(high_vol > 0.0);
        assert!(high_vol < low_vol);

        // Zero or negative expected edge returns 0.0
        assert_eq!(
            vol_kelly_position_pct(0.25, Some(0.30), Some(0.50), Some(0.20), 0.20),
            0.0
        );
        assert_eq!(
            vol_kelly_position_pct(0.25, Some(0.40), Some(0.60), Some(0.20), 0.20),
            0.0
        );

        // Missing probabilities fall back to base_max_pct * vol_mult
        let fallback = vol_kelly_position_pct(0.25, None, None, Some(0.40), 0.20);
        assert!((fallback - 0.125).abs() < 1e-12);

        // Non-finite probabilities fail closed to 0.0
        assert_eq!(
            vol_kelly_position_pct(0.25, Some(f64::NAN), Some(0.20), Some(0.20), 0.20),
            0.0
        );
    }

    #[test]
    fn replay_oos_deduplicates_duplicate_dates_keeping_last() {
        let mk_bar = |date: &str, high: f64, low: f64, close: f64, volume: i64| OhlcvBar {
            date: date.into(),
            ticker: "DUPX.JK".into(),
            open: close,
            high,
            low,
            close,
            volume,
            log_return: None,
        };
        let mut bars_map = HashMap::new();
        bars_map.insert(
            "DUPX.JK".into(),
            vec![
                mk_bar("2026-01-01", 1010.0, 990.0, 1000.0, 5_000_000),
                // Duplicate date: without dedup, the second row sees prev_close=1250 instead of 1000.
                mk_bar("2026-01-02", 1250.0, 1200.0, 1250.0, 5_000_000),
                mk_bar("2026-01-02", 1250.0, 1100.0, 1250.0, 5_000_000),
            ],
        );
        let oos = vec![OosPredRow {
            date: "2026-01-02".into(),
            ticker: "DUPX.JK".into(),
            fold_id: 0,
            p_loss: 0.15,
            p_neutral: 0.15,
            p_profit: 0.70,
            alpha_z: Some(1.5),
            meta_confidence: None,
            uncertainty: None,
        }];
        let rep = replay_oos_predictions(&bars_map, &oos, &BacktestConfig::default(), 0.55);
        assert_eq!(rep.metrics.n_trades, 0);
        assert_eq!(rep.metrics.blocked_ara_arb, 1);
    }

    #[test]
    fn momentum_backtest_blocks_illiquid_buy_under_adv_rules() {
        let bars: Vec<OhlcvBar> = (0..40)
            .map(|i| {
                let px = 1000.0 + (i as f64) * 20.0;
                OhlcvBar {
                    date: format!("2026-{:02}-{:02}", 1 + (i / 28), (i % 28) + 1),
                    ticker: "THIN.JK".into(),
                    open: px,
                    high: px * 1.01,
                    low: px * 0.99,
                    close: px,
                    volume: 100,
                    log_return: None,
                }
            })
            .collect();
        let rep = run_momentum_backtest(&[("THIN.JK".into(), bars)], &BacktestConfig::default());
        assert!(rep.metrics.total_return_pct.is_finite());
        assert!(rep.metrics.sharpe_ratio.is_finite());
        assert_eq!(rep.metrics.n_trades, 0);
        assert!(rep.metrics.blocked_illiquid >= 1);
    }

    #[test]
    fn replay_oos_computes_ulcer_pain_and_deflated_sharpe() {
        let mut smooth_bars = HashMap::new();
        let mut draw_bars = HashMap::new();
        let mut smooth_oos = Vec::new();
        let mut draw_oos = Vec::new();
        for i in 0..30 {
            let date = format!("2026-{:02}-{:02}", 1 + (i / 28), (i % 28) + 1);
            let s_px = 1000.0 + (i as f64) * 15.0;
            let d_px = if i < 10 {
                1000.0 + (i as f64) * 50.0
            } else {
                1450.0 - ((i - 10) as f64) * 30.0
            };
            smooth_bars.entry("SMTH.JK".into()).or_insert_with(Vec::new).push(OhlcvBar {
                date: date.clone(),
                ticker: "SMTH.JK".into(),
                open: s_px,
                high: s_px * 1.01,
                low: s_px * 0.99,
                close: s_px,
                volume: 5_000_000,
                log_return: None,
            });
            draw_bars.entry("DRAW.JK".into()).or_insert_with(Vec::new).push(OhlcvBar {
                date: date.clone(),
                ticker: "DRAW.JK".into(),
                open: d_px,
                high: d_px * 1.01,
                low: d_px * 0.99,
                close: d_px,
                volume: 5_000_000,
                log_return: None,
            });
            smooth_oos.push(OosPredRow {
                date: date.clone(),
                ticker: "SMTH.JK".into(),
                fold_id: 0,
                p_loss: 0.15,
                p_neutral: 0.15,
                p_profit: 0.70,
                alpha_z: Some(1.5),
                meta_confidence: None,
                uncertainty: None,
            });
            draw_oos.push(OosPredRow {
                date,
                ticker: "DRAW.JK".into(),
                fold_id: 0,
                p_loss: 0.15,
                p_neutral: 0.15,
                p_profit: 0.70,
                alpha_z: Some(1.5),
                meta_confidence: None,
                uncertainty: None,
            });
        }

        let cfg = BacktestConfig::default();
        let smooth_rep = replay_oos_predictions(&smooth_bars, &smooth_oos, &cfg, 0.55);
        let draw_rep = replay_oos_predictions(&draw_bars, &draw_oos, &cfg, 0.55);

        for rep in [&smooth_rep, &draw_rep] {
            assert!(rep.metrics.ulcer_index.is_finite() && rep.metrics.ulcer_index >= 0.0);
            assert!(rep.metrics.pain_ratio.is_finite());
            assert!(
                rep.metrics.deflated_sharpe.is_finite()
                    && (0.0..=1.0).contains(&rep.metrics.deflated_sharpe)
            );
        }
        assert!(draw_rep.metrics.ulcer_index > smooth_rep.metrics.ulcer_index);
    }

    #[test]
    fn replay_oos_enforces_min_hold_bars_and_max_daily_entries() {
        let mk_bar = |date: &str, ticker: &str, close: f64| OhlcvBar {
            date: date.into(),
            ticker: ticker.into(),
            open: close,
            high: close * 1.01,
            low: close * 0.99,
            close,
            volume: 5_000_000,
            log_return: None,
        };
        let bull = |date: &str, ticker: &str, score: f64| OosPredRow {
            date: date.into(),
            ticker: ticker.into(),
            fold_id: 0,
            p_loss: 0.15,
            p_neutral: 0.15,
            p_profit: 0.70,
            alpha_z: Some(score),
            meta_confidence: None,
            uncertainty: None,
        };
        let bear = |date: &str, ticker: &str| OosPredRow {
            date: date.into(),
            ticker: ticker.into(),
            fold_id: 0,
            p_loss: 0.70,
            p_neutral: 0.15,
            p_profit: 0.15,
            alpha_z: Some(-1.5),
            meta_confidence: None,
            uncertainty: None,
        };

        // 1. Mild next-day bearish flip on flat price must hold until bars_held >= min_hold_bars (5).
        let mut hold_bars = HashMap::new();
        let mut hold_oos = Vec::new();
        for i in 0..8 {
            let d = format!("2026-01-{:02}", i + 1);
            hold_bars
                .entry("HOLD.JK".into())
                .or_insert_with(Vec::new)
                .push(mk_bar(&d, "HOLD.JK", 1000.0));
            hold_oos.push(if i == 0 {
                bull(&d, "HOLD.JK", 1.5)
            } else {
                bear(&d, "HOLD.JK")
            });
        }
        let cfg = BacktestConfig {
            min_hold_bars: 5,
            max_positions: 8,
            max_daily_entries: 2,
            ..BacktestConfig::default()
        };
        let hold_rep = replay_oos_predictions(&hold_bars, &hold_oos, &cfg, 0.55);
        assert_eq!(hold_rep.metrics.n_trades, 2);
        assert_eq!(hold_rep.trades[0].side, "BUY");
        assert_eq!(hold_rep.trades[0].date, "2026-01-01");
        assert_eq!(hold_rep.trades[1].side, "SELL");
        assert_eq!(hold_rep.trades[1].date, "2026-01-06");

        // 2. Sharp -6% drop within min_hold_bars exits immediately via protective stop, even without a pred row.
        let mut stop_bars = HashMap::new();
        stop_bars.insert(
            "STOP.JK".into(),
            vec![
                mk_bar("2026-01-01", "STOP.JK", 1000.0),
                mk_bar("2026-01-02", "STOP.JK", 940.0),
                mk_bar("2026-01-03", "STOP.JK", 940.0),
            ],
        );
        let stop_oos = vec![
            bull("2026-01-01", "STOP.JK", 1.5),
            OosPredRow {
                date: "2026-01-03".into(),
                ticker: "STOP.JK".into(),
                fold_id: 0,
                p_loss: 0.30,
                p_neutral: 0.40,
                p_profit: 0.30,
                alpha_z: Some(0.0),
                meta_confidence: None,
                uncertainty: None,
            },
        ];
        let stop_rep = replay_oos_predictions(&stop_bars, &stop_oos, &cfg, 0.55);
        assert_eq!(stop_rep.metrics.n_trades, 2);
        assert_eq!(stop_rep.trades[0].side, "BUY");
        assert_eq!(stop_rep.trades[1].side, "SELL");
        assert_eq!(stop_rep.trades[1].date, "2026-01-02");

        // 3. 5 valid liquid BUY candidates on one day execute ONLY the top-2 highest-score tickers.
        let mut cap_bars = HashMap::new();
        let mut cap_oos = Vec::new();
        for (tk, score) in [
            ("AAA.JK", 1.1),
            ("BBB.JK", 2.5),
            ("CCC.JK", 1.9),
            ("DDD.JK", 3.2),
            ("EEE.JK", 0.8),
        ] {
            cap_bars.insert(
                tk.into(),
                vec![
                    mk_bar("2026-01-01", tk, 1000.0),
                    mk_bar("2026-01-02", tk, 1000.0),
                ],
            );
            cap_oos.push(bull("2026-01-02", tk, score));
        }
        let cap_rep = replay_oos_predictions(&cap_bars, &cap_oos, &cfg, 0.55);
        assert_eq!(cap_rep.metrics.n_trades, 2);
        let bought: Vec<&str> = cap_rep.trades.iter().map(|t| t.ticker.as_str()).collect();
        assert_eq!(bought, vec!["DDD.JK", "BBB.JK"]);

        // 4. Stopped-out ticker with a still-bullish prediction MUST NOT re-enter on the same bar.
        let mut same_bar_bars = HashMap::new();
        same_bar_bars.insert(
            "CHRN.JK".into(),
            vec![
                mk_bar("2026-01-01", "CHRN.JK", 1000.0),
                mk_bar("2026-01-02", "CHRN.JK", 940.0),
            ],
        );
        let same_bar_oos = vec![
            bull("2026-01-01", "CHRN.JK", 2.0),
            bull("2026-01-02", "CHRN.JK", 2.0),
        ];
        let same_bar_rep = replay_oos_predictions(&same_bar_bars, &same_bar_oos, &cfg, 0.55);
        assert_eq!(same_bar_rep.metrics.n_trades, 2);
        assert_eq!(same_bar_rep.trades[0].side, "BUY");
        assert_eq!(same_bar_rep.trades[1].side, "SELL");
        assert_eq!(same_bar_rep.trades[1].date, "2026-01-02");
    }

    #[test]
    fn replay_oos_matched_atr_tp_sl_and_breadth_gate() {
        let day = |i: usize| -> String {
            (NaiveDate::from_ymd_opt(2026, 1, 1).unwrap() + Duration::days(i as i64))
                .format("%Y-%m-%d")
                .to_string()
        };
        let mk_bar = |i: usize, ticker: &str, high: f64, low: f64, close: f64| OhlcvBar {
            date: day(i),
            ticker: ticker.into(),
            open: close,
            high,
            low,
            close,
            volume: 5_000_000,
            log_return: None,
        };
        let bull = |i: usize, ticker: &str| OosPredRow {
            date: day(i),
            ticker: ticker.into(),
            fold_id: 0,
            p_loss: 0.15,
            p_neutral: 0.15,
            p_profit: 0.70,
            alpha_z: Some(1.5),
            meta_confidence: None,
            uncertainty: None,
        };
        let bear = |i: usize, ticker: &str| OosPredRow {
            date: day(i),
            ticker: ticker.into(),
            fold_id: 0,
            p_loss: 0.70,
            p_neutral: 0.15,
            p_profit: 0.15,
            alpha_z: Some(-1.5),
            meta_confidence: None,
            uncertainty: None,
        };

        let cfg = BacktestConfig {
            stop_loss_atr_mult: 3.0,
            take_profit_atr_mult: 1.5,
            max_hold_bars: 10,
            min_breadth_50d: 0.45,
            max_vol_20d_daily: 0.045,
            min_hold_bars: 5,
            ..BacktestConfig::default()
        };

        // 1a. Early +1.5 ATR14 winner exits on bar 2 via tp_hit (not trapped by min_hold_bars = 5).
        // Warmup bars 0..=14 have TR = 20.0 -> ATR14 = 20.0 on bar 14; TP = 1000 + 1.5 * 20 = 1030.
        let mut tp_bars = HashMap::new();
        let mut tp_vec: Vec<OhlcvBar> = (0..=14)
            .map(|i| mk_bar(i, "TPWN.JK", 1010.0, 990.0, 1000.0))
            .collect();
        tp_vec.push(mk_bar(15, "TPWN.JK", 1025.0, 1005.0, 1015.0));
        tp_vec.push(mk_bar(16, "TPWN.JK", 1040.0, 1020.0, 1030.0));
        tp_vec.push(mk_bar(17, "TPWN.JK", 1040.0, 1020.0, 1030.0));
        tp_bars.insert("TPWN.JK".into(), tp_vec);
        let tp_oos = vec![
            bull(14, "TPWN.JK"),
            bear(15, "TPWN.JK"),
            bear(16, "TPWN.JK"),
            bear(17, "TPWN.JK"),
        ];
        let tp_rep = replay_oos_predictions(&tp_bars, &tp_oos, &cfg, 0.55);
        assert_eq!(tp_rep.metrics.n_trades, 2);
        assert_eq!(tp_rep.trades[0].side, "BUY");
        assert_eq!(tp_rep.trades[0].date, day(14));
        assert_eq!(tp_rep.trades[1].side, "SELL");
        assert_eq!(tp_rep.trades[1].date, day(16));

        // 1b. Tighter ATR14 = 10.0 triggers -3.0 ATR SL at 970.0 (above legacy -5% = 950.0).
        let mut sl_bars = HashMap::new();
        let mut sl_vec: Vec<OhlcvBar> = (0..=14)
            .map(|i| mk_bar(i, "SLTR.JK", 1005.0, 995.0, 1000.0))
            .collect();
        sl_vec.push(mk_bar(15, "SLTR.JK", 980.0, 965.0, 970.0));
        sl_vec.push(mk_bar(16, "SLTR.JK", 980.0, 965.0, 970.0));
        sl_bars.insert("SLTR.JK".into(), sl_vec);
        let sl_oos = vec![bull(14, "SLTR.JK"), bear(15, "SLTR.JK"), bear(16, "SLTR.JK")];
        let sl_rep = replay_oos_predictions(&sl_bars, &sl_oos, &cfg, 0.55);
        assert_eq!(sl_rep.metrics.n_trades, 2);
        assert_eq!(sl_rep.trades[1].side, "SELL");
        assert_eq!(sl_rep.trades[1].date, day(15));

        // 2. Bear market breadth (< 0.45 across 6 tickers with >= 50 bars) blocks new BUY entries.
        let mut brd_bars = HashMap::new();
        for idx in 0..6 {
            let tk = format!("BRD{idx}.JK");
            let bars: Vec<OhlcvBar> = (0..55)
                .map(|i| {
                    let close = if i < 50 {
                        1000.0
                    } else if idx < 2 {
                        1050.0
                    } else {
                        950.0
                    };
                    mk_bar(i, &tk, close + 5.0, close - 5.0, close)
                })
                .collect();
            brd_bars.insert(tk, bars);
        }
        let brd_oos = vec![bull(51, "BRD0.JK"), bull(52, "BRD1.JK")];
        let brd_blocked = replay_oos_predictions(&brd_bars, &brd_oos, &cfg, 0.55);
        assert_eq!(brd_blocked.metrics.n_trades, 0);
        let brd_open = replay_oos_predictions(
            &brd_bars,
            &brd_oos,
            &BacktestConfig {
                min_breadth_50d: 0.0,
                ..cfg.clone()
            },
            0.55,
        );
        assert!(brd_open.metrics.n_trades >= 1);

        // 3. Extreme daily volatility (> 4.5%/day) blocks noisy BUY entries.
        let mut vol_bars = HashMap::new();
        let vol_vec: Vec<OhlcvBar> = (0..22)
            .map(|i| {
                let close = if i % 2 == 0 { 1000.0 } else { 1120.0 };
                mk_bar(i, "NOIS.JK", close + 10.0, close - 10.0, close)
            })
            .collect();
        vol_bars.insert("NOIS.JK".into(), vol_vec);
        let vol_oos = vec![bull(20, "NOIS.JK")];
        let vol_blocked = replay_oos_predictions(&vol_bars, &vol_oos, &cfg, 0.55);
        assert_eq!(vol_blocked.metrics.n_trades, 0);
        let vol_open = replay_oos_predictions(
            &vol_bars,
            &vol_oos,
            &BacktestConfig {
                max_vol_20d_daily: 0.0,
                ..cfg.clone()
            },
            0.55,
        );
        assert_eq!(vol_open.metrics.n_trades, 1);

        // 4. max_hold_bars = 10 exits a flat position on bar 10 even with bullish preds and respects exited_today.
        let mut time_bars = HashMap::new();
        let time_vec: Vec<OhlcvBar> = (0..=10)
            .map(|i| mk_bar(i, "TIME.JK", 1010.0, 990.0, 1000.0))
            .collect();
        time_bars.insert("TIME.JK".into(), time_vec);
        let time_oos: Vec<OosPredRow> = (0..=10).map(|i| bull(i, "TIME.JK")).collect();
        let time_rep = replay_oos_predictions(&time_bars, &time_oos, &cfg, 0.55);
        assert_eq!(time_rep.metrics.n_trades, 2);
        assert_eq!(time_rep.trades[0].side, "BUY");
        assert_eq!(time_rep.trades[0].date, day(0));
        assert_eq!(time_rep.trades[1].side, "SELL");
        assert_eq!(time_rep.trades[1].date, day(10));
    }

    #[test]
    fn replay_oos_gates_meta_confidence_fail_closed() {
        let mut bars_map = HashMap::new();
        for tk in ["LOWM.JK", "NANM.JK", "OKM1.JK", "NON1.JK"] {
            bars_map.insert(tk.to_string(), sample_bars(tk, 6));
        }
        let mk = |tk: &str, meta_confidence: Option<f64>| OosPredRow {
            date: "2026-01-03".into(),
            ticker: tk.into(),
            fold_id: 0,
            p_loss: 0.15,
            p_neutral: 0.15,
            p_profit: 0.70,
            alpha_z: Some(1.5),
            meta_confidence,
            uncertainty: Some(0.10),
        };
        let oos = vec![
            mk("LOWM.JK", Some(0.49)),
            mk("NANM.JK", Some(f64::NAN)),
            mk("OKM1.JK", Some(0.50)),
            mk("NON1.JK", None),
        ];
        let cfg = BacktestConfig {
            max_daily_entries: 10,
            ..BacktestConfig::default()
        };
        let rep = replay_oos_predictions(&bars_map, &oos, &cfg, 0.65);
        let bought: BTreeSet<&str> = rep.trades.iter().map(|t| t.ticker.as_str()).collect();
        assert!(!bought.contains("LOWM.JK"));
        assert!(!bought.contains("NANM.JK"));
        assert!(bought.contains("OKM1.JK"));
        assert!(bought.contains("NON1.JK"));
    }
}
