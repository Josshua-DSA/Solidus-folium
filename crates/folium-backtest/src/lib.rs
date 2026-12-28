use std::collections::HashMap;

use folium_domain::{OhlcvBar, Side, SEN_PER_IDR};
use folium_execution::TransactionCostModel;
use folium_features::math::{max_drawdown, sharpe_ratio, sortino_ratio};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BacktestConfig {
    pub initial_capital_idr: f64,
    pub momentum_window: usize,
    pub position_pct: f64,
    pub commission_pct: f64,
    pub slippage_pct: f64,
}

impl Default for BacktestConfig {
    fn default() -> Self {
        Self {
            initial_capital_idr: 100_000_000.0,
            momentum_window: 20,
            position_pct: 0.25,
            commission_pct: 0.0015,
            slippage_pct: 0.0005,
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BacktestReport {
    pub strategy: String,
    pub metrics: BacktestMetrics,
    pub equity_curve: Vec<EquityPoint>,
    pub trades: Vec<BacktestTrade>,
}

fn finite_or_zero(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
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

    let mut date_set: std::collections::BTreeSet<String> = Default::default();
    let mut by_ticker_date: HashMap<String, HashMap<String, f64>> = HashMap::new();
    let mut sig_by_ticker_date: HashMap<String, HashMap<String, i32>> = HashMap::new();

    for (tk, bars) in panels {
        let sigs = momentum_signals(bars, cfg.momentum_window);
        let pmap = by_ticker_date.entry(tk.clone()).or_default();
        let smap = sig_by_ticker_date.entry(tk.clone()).or_default();
        for (bar, s) in bars.iter().zip(sigs) {
            date_set.insert(bar.date.clone());
            pmap.insert(bar.date.clone(), bar.close);
            smap.insert(bar.date.clone(), s);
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

    for date in date_set {
        for (tk, _) in panels {
            if let Some(&px) = by_ticker_date.get(tk).and_then(|m| m.get(&date)) {
                last_price.insert(tk.clone(), px);
            }
            let sig = *sig_by_ticker_date
                .get(tk)
                .and_then(|m| m.get(&date))
                .unwrap_or(&0);
            let Some(&px) = last_price.get(tk) else {
                continue;
            };
            if px <= 0.0 {
                continue;
            }
            let held = *shares_held.get(tk).unwrap_or(&0);
            let px_whole_idr = px.round().max(1.0) as i64;
            let tick = folium_domain::idx_tick_size_idr(px_whole_idr);
            let rounded_px_sen = (((px_whole_idr + tick / 2) / tick) * tick).max(1) * SEN_PER_IDR;

            if sig == 1 && held == 0 {
                let budget = cash_idr * cfg.position_pct;
                let lots = (budget / (px * 100.0)).floor() as i64;
                if lots > 0 {
                    let qty = lots * 100;
                    if let Ok(cb) = cost_model.compute(Side::Buy, qty, rounded_px_sen) {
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
                if let Ok(cb) = cost_model.compute(Side::Sell, held, rounded_px_sen) {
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

    let mut peak = cfg.initial_capital_idr;
    let mut equity_curve = Vec::with_capacity(equity_vals.len());
    for (d, &eq) in dates_vec.iter().zip(equity_vals.iter()) {
        if eq > peak {
            peak = eq;
        }
        let dd = if peak > 0.0 { (eq - peak) / peak } else { 0.0 };
        equity_curve.push(EquityPoint {
            date: d.clone(),
            equity_idr: finite_or_zero(eq),
            drawdown_pct: finite_or_zero(dd * 100.0),
        });
    }

    let daily_rets: Vec<f64> = equity_vals
        .windows(2)
        .filter_map(|w| {
            if w[0] > 0.0 {
                Some((w[1] / w[0]) - 1.0)
            } else {
                None
            }
        })
        .collect();

    let final_eq = *equity_vals.last().unwrap_or(&cfg.initial_capital_idr);
    let total_ret = if cfg.initial_capital_idr > 0.0 {
        (final_eq / cfg.initial_capital_idr) - 1.0
    } else {
        0.0
    };
    let years = (equity_vals.len() as f64 / 252.0).max(1.0 / 252.0);
    let cagr = if cfg.initial_capital_idr > 0.0 && final_eq > 0.0 {
        (final_eq / cfg.initial_capital_idr).powf(1.0 / years) - 1.0
    } else {
        0.0
    };
    let sh = sharpe_ratio(&daily_rets, 0.0, 252.0);
    let so = sortino_ratio(&daily_rets, 0.0, 252.0);
    let mdd = max_drawdown(&equity_vals);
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
        strategy: "momentum".to_string(),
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
        },
        equity_curve,
        trades,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn momentum_backtest_conserves_finite_metrics() {
        let bars: Vec<OhlcvBar> = (0..80)
            .map(|i| {
                let px = 1000.0 + (i as f64) * 8.0 + ((i % 5) as f64) * 3.0;
                OhlcvBar {
                    date: format!("2026-01-{:02}", (i % 28) + 1),
                    ticker: "TEST.JK".into(),
                    open: px,
                    high: px * 1.01,
                    low: px * 0.99,
                    close: px,
                    volume: 1_000_000,
                    log_return: None,
                }
            })
            .collect();
        let rep = run_momentum_backtest(&[("TEST.JK".into(), bars)], &BacktestConfig::default());
        assert!(rep.metrics.total_return_pct.is_finite());
        assert!(rep.metrics.sharpe_ratio.is_finite());
        assert_eq!(rep.equity_curve.len(), 28); // unique dates
    }
}
