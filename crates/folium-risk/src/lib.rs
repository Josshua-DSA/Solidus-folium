use std::collections::HashMap;

use folium_domain::{
    validate_idx_quantity, validate_idx_tick_sen, validate_ticker, RiskPolicy, Side, SEN_PER_IDR,
};
use folium_features::math::historical_var_95;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreTradeContext {
    pub ticker: String,
    pub side: Side,
    pub quantity_shares: i64,
    pub requested_price_sen: i64,
    pub estimated_total_cash_required_sen: i64,
    pub cash_sen: i64,
    pub holdings_shares: HashMap<String, i64>,
    pub prices_sen: HashMap<String, i64>,
    pub sectors: HashMap<String, String>,
    /// Daily return series per held/target ticker for historical 95% VaR.
    pub returns_by_ticker: HashMap<String, Vec<f64>>,
    pub current_drawdown_pct: f64,
    pub daily_pnl_pct: f64,
    pub kill_switch_active: bool,
    pub quote_age_secs: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiskVerdict {
    pub approved: bool,
    pub reasons: Vec<String>,
    pub post_trade_position_pct: f64,
    pub post_trade_sector_pct: f64,
    pub portfolio_var_95: Option<f64>,
}

pub struct PreTradeRiskGateway {
    pub policy: RiskPolicy,
}

impl PreTradeRiskGateway {
    pub fn new(policy: RiskPolicy) -> Self {
        Self { policy }
    }

    /// Fail-closed pre-trade check with directional rule:
    /// when portfolio limits are already breached, risk-reducing SELL orders
    /// (up to held shares) remain permitted while risk-increasing BUY orders are blocked.
    pub fn evaluate(&self, ctx: &PreTradeContext) -> RiskVerdict {
        let mut reasons = Vec::new();

        let ticker = match validate_ticker(&ctx.ticker) {
            Ok(t) => t,
            Err(e) => {
                return RiskVerdict {
                    approved: false,
                    reasons: vec![e.to_string()],
                    post_trade_position_pct: 0.0,
                    post_trade_sector_pct: 0.0,
                    portfolio_var_95: None,
                };
            }
        };

        if let Err(e) = validate_idx_quantity(ctx.quantity_shares) {
            reasons.push(e.to_string());
        }
        if let Err(e) = validate_idx_tick_sen(ctx.requested_price_sen) {
            reasons.push(e.to_string());
        }
        if ctx.kill_switch_active {
            reasons.push("kill-switch is ACTIVE - execution locked".to_string());
        }
        if ctx.quote_age_secs > self.policy.max_quote_age_secs {
            reasons.push(format!(
                "stale quote ({}s > max {}s)",
                ctx.quote_age_secs, self.policy.max_quote_age_secs
            ));
        }

        let current_held = *ctx.holdings_shares.get(&ticker).unwrap_or(&0);
        match ctx.side {
            Side::Buy => {
                if ctx.estimated_total_cash_required_sen > ctx.cash_sen {
                    reasons.push(format!(
                        "insufficient cash: need Rp {:.0}, available Rp {:.0}",
                        (ctx.estimated_total_cash_required_sen as f64) / (SEN_PER_IDR as f64),
                        (ctx.cash_sen as f64) / (SEN_PER_IDR as f64)
                    ));
                }
            }
            Side::Sell => {
                if ctx.quantity_shares > current_held {
                    reasons.push(format!(
                        "insufficient shares: selling {} but hold {}",
                        ctx.quantity_shares, current_held
                    ));
                }
            }
        }

        // Compute post-trade holdings & NAV
        let mut post_holdings = ctx.holdings_shares.clone();
        let entry = post_holdings.entry(ticker.clone()).or_insert(0);
        match ctx.side {
            Side::Buy => *entry += ctx.quantity_shares,
            Side::Sell => *entry -= ctx.quantity_shares,
        }
        let mut post_prices = ctx.prices_sen.clone();
        post_prices.insert(ticker.clone(), ctx.requested_price_sen);

        let mut total_mv_sen = 0_i64;
        let mut ticker_mv_sen = 0_i64;
        let target_sector = ctx
            .sectors
            .get(&ticker)
            .map(|s| s.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("Unclassified");
        let mut sector_mv_sen = 0_i64;

        for (tk, &sh) in &post_holdings {
            if sh <= 0 {
                continue;
            }
            let px = *post_prices.get(tk).unwrap_or(&0);
            let mv = sh.saturating_mul(px);
            total_mv_sen = total_mv_sen.saturating_add(mv);
            if tk == &ticker {
                ticker_mv_sen = mv;
            }
            let sec = ctx
                .sectors
                .get(tk)
                .map(|s| s.as_str())
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("Unclassified");
            if sec == target_sector {
                sector_mv_sen = sector_mv_sen.saturating_add(mv);
            }
        }

        let post_cash_sen = match ctx.side {
            Side::Buy => ctx.cash_sen.saturating_sub(ctx.estimated_total_cash_required_sen),
            Side::Sell => ctx
                .cash_sen
                .saturating_add(ctx.quantity_shares.saturating_mul(ctx.requested_price_sen)),
        };
        let nav_sen = post_cash_sen.saturating_add(total_mv_sen);
        let (pos_pct, sec_pct) = if nav_sen > 0 {
            (
                (ticker_mv_sen as f64) / (nav_sen as f64),
                (sector_mv_sen as f64) / (nav_sen as f64),
            )
        } else {
            (0.0, 0.0)
        };

        // Portfolio historical 95% VaR and directional breach checks apply to risk-increasing BUY orders
        let mut portfolio_var_95: Option<f64> = None;
        if ctx.side == Side::Buy {
            if !ctx.current_drawdown_pct.is_finite() {
                reasons.push("drawdown metric is non-finite (BUY locked)".to_string());
            } else if ctx.current_drawdown_pct <= self.policy.max_drawdown_stop {
                reasons.push(format!(
                    "drawdown {:.2}% breached stop {:.2}% (BUY locked)",
                    ctx.current_drawdown_pct * 100.0,
                    self.policy.max_drawdown_stop * 100.0
                ));
            }
            if !ctx.daily_pnl_pct.is_finite() {
                reasons.push("daily P&L metric is non-finite (BUY locked)".to_string());
            } else if ctx.daily_pnl_pct <= self.policy.daily_loss_limit {
                reasons.push(format!(
                    "daily loss {:.2}% breached limit {:.2}% (BUY locked)",
                    ctx.daily_pnl_pct * 100.0,
                    self.policy.daily_loss_limit * 100.0
                ));
            }

            let mut missing_price = false;
            for (tk, &sh) in &post_holdings {
                if sh > 0 && *post_prices.get(tk).unwrap_or(&0) <= 0 {
                    reasons.push(format!(
                        "missing or non-positive price for held position '{tk}' (BUY locked)"
                    ));
                    missing_price = true;
                }
            }

            if nav_sen <= 0 {
                reasons.push("post-trade NAV <= 0 (BUY locked)".to_string());
            } else if !missing_price {
                let mut weights: Vec<(&String, f64)> = Vec::new();
                let mut missing_bars = false;
                let mut min_len = usize::MAX;
                for (tk, &sh) in &post_holdings {
                    if sh <= 0 {
                        continue;
                    }
                    let px = *post_prices.get(tk).unwrap_or(&0);
                    let w = (sh.saturating_mul(px) as f64) / (nav_sen as f64);
                    match ctx.returns_by_ticker.get(tk) {
                        Some(rs) if rs.len() >= 20 => {
                            min_len = min_len.min(rs.len());
                            weights.push((tk, w));
                        }
                        _ => {
                            missing_bars = true;
                            break;
                        }
                    }
                }
                if missing_bars {
                    reasons.push(
                        "VaR check failed closed: constituent has <20 return bars".to_string(),
                    );
                } else if !weights.is_empty() && min_len >= 20 {
                    let mut port_rets = vec![0.0_f64; min_len];
                    let mut has_non_finite = false;
                    'rets: for (tk, w) in weights {
                        let rs = &ctx.returns_by_ticker[tk];
                        let start = rs.len() - min_len;
                        for (i, &r) in rs[start..].iter().enumerate() {
                            if !r.is_finite() {
                                has_non_finite = true;
                                break 'rets;
                            }
                            port_rets[i] += w * r;
                        }
                    }
                    if has_non_finite {
                        reasons.push(
                            "VaR check failed closed: invalid or non-finite portfolio returns"
                                .to_string(),
                        );
                    } else {
                        portfolio_var_95 = historical_var_95(&port_rets);
                        match portfolio_var_95 {
                            Some(var) if var.is_finite() => {
                                if var < self.policy.max_portfolio_var_95 {
                                    reasons.push(format!(
                                        "projected 95% VaR {:.2}% breaches limit {:.2}%",
                                        var * 100.0,
                                        self.policy.max_portfolio_var_95 * 100.0
                                    ));
                                }
                            }
                            _ => {
                                reasons.push(
                                    "VaR check failed closed: invalid or non-finite portfolio returns"
                                        .to_string(),
                                );
                            }
                        }
                    }
                }

                if pos_pct > self.policy.max_position_pct + 1e-9 {
                    reasons.push(format!(
                        "position weight {:.1}% exceeds max {:.1}%",
                        pos_pct * 100.0,
                        self.policy.max_position_pct * 100.0
                    ));
                }
                if sec_pct > self.policy.max_sector_pct + 1e-9 {
                    reasons.push(format!(
                        "sector '{target_sector}' weight {:.1}% exceeds max {:.1}%",
                        sec_pct * 100.0,
                        self.policy.max_sector_pct * 100.0
                    ));
                }
            }
        }

        RiskVerdict {
            approved: reasons.is_empty(),
            reasons,
            post_trade_position_pct: pos_pct,
            post_trade_sector_pct: sec_pct,
            portfolio_var_95,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DriftAlert {
    pub severity: String,
    pub code: String,
    pub message: String,
}

pub fn check_drift(
    drawdown_pct: f64,
    daily_pnl_pct: f64,
    policy: &RiskPolicy,
) -> Vec<DriftAlert> {
    let mut alerts = Vec::new();
    if drawdown_pct <= policy.max_drawdown_stop {
        alerts.push(DriftAlert {
            severity: "CRITICAL".to_string(),
            code: "MAX_DRAWDOWN".to_string(),
            message: format!(
                "Drawdown {:.2}% <= stop {:.2}%",
                drawdown_pct * 100.0,
                policy.max_drawdown_stop * 100.0
            ),
        });
    } else if drawdown_pct <= policy.max_drawdown_stop * 0.6 {
        alerts.push(DriftAlert {
            severity: "WARNING".to_string(),
            code: "DRAWDOWN_NEAR".to_string(),
            message: format!("Drawdown {:.2}% approaching stop", drawdown_pct * 100.0),
        });
    }
    if daily_pnl_pct <= policy.daily_loss_limit {
        alerts.push(DriftAlert {
            severity: "CRITICAL".to_string(),
            code: "DAILY_LOSS".to_string(),
            message: format!(
                "Daily P&L {:.2}% <= limit {:.2}%",
                daily_pnl_pct * 100.0,
                policy.daily_loss_limit * 100.0
            ),
        });
    }
    alerts
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_rets() -> Vec<f64> {
        vec![0.002, -0.003, 0.004, -0.001, 0.005, -0.004, 0.001, 0.002, -0.002, 0.003,
             0.001, -0.005, 0.003, 0.002, -0.001, 0.004, -0.002, 0.002, -0.003, 0.001,
             0.002, -0.001, 0.003, -0.002, 0.001]
    }

    #[test]
    fn buy_blocked_on_breach_but_risk_reducing_sell_allowed() {
        let gw = PreTradeRiskGateway::new(RiskPolicy::default());
        let mut rets = HashMap::new();
        rets.insert("BBCA.JK".to_string(), sample_rets());
        let mut holdings = HashMap::new();
        holdings.insert("BBCA.JK".to_string(), 1000);
        let mut prices = HashMap::new();
        prices.insert("BBCA.JK".to_string(), 9_000 * SEN_PER_IDR);

        let buy_ctx = PreTradeContext {
            ticker: "BBCA.JK".into(),
            side: Side::Buy,
            quantity_shares: 100,
            requested_price_sen: 9_000 * SEN_PER_IDR,
            estimated_total_cash_required_sen: 902_000 * SEN_PER_IDR,
            cash_sen: 50_000_000 * SEN_PER_IDR,
            holdings_shares: holdings.clone(),
            prices_sen: prices.clone(),
            sectors: HashMap::new(),
            returns_by_ticker: rets.clone(),
            current_drawdown_pct: -0.20, // breached!
            daily_pnl_pct: -0.01,
            kill_switch_active: false,
            quote_age_secs: 60,
        };
        let v_buy = gw.evaluate(&buy_ctx);
        assert!(!v_buy.approved);

        let sell_ctx = PreTradeContext {
            side: Side::Sell,
            estimated_total_cash_required_sen: 0,
            ..buy_ctx
        };
        let v_sell = gw.evaluate(&sell_ctx);
        assert!(v_sell.approved, "risk-reducing SELL should be allowed: {:?}", v_sell.reasons);
    }

    #[test]
    fn buy_fails_closed_when_var_bars_missing() {
        let gw = PreTradeRiskGateway::new(RiskPolicy::default());
        let ctx = PreTradeContext {
            ticker: "BBCA.JK".into(),
            side: Side::Buy,
            quantity_shares: 100,
            requested_price_sen: 9_000 * SEN_PER_IDR,
            estimated_total_cash_required_sen: 902_000 * SEN_PER_IDR,
            cash_sen: 100_000_000 * SEN_PER_IDR,
            holdings_shares: HashMap::new(),
            prices_sen: HashMap::new(),
            sectors: HashMap::new(),
            returns_by_ticker: HashMap::new(),
            current_drawdown_pct: 0.0,
            daily_pnl_pct: 0.0,
            kill_switch_active: false,
            quote_age_secs: 60,
        };
        let v = gw.evaluate(&ctx);
        assert!(!v.approved);
        assert!(v.reasons.iter().any(|r| r.contains("VaR")));
    }

    #[test]
    fn buy_fails_closed_on_nan_metrics_nonpositive_nav_nan_returns_and_missing_price() {
        let gw = PreTradeRiskGateway::new(RiskPolicy::default());
        let mut rets = HashMap::new();
        rets.insert("BBCA.JK".to_string(), sample_rets());
        let base = PreTradeContext {
            ticker: "BBCA.JK".into(),
            side: Side::Buy,
            quantity_shares: 100,
            requested_price_sen: 9_000 * SEN_PER_IDR,
            estimated_total_cash_required_sen: 902_000 * SEN_PER_IDR,
            cash_sen: 100_000_000 * SEN_PER_IDR,
            holdings_shares: HashMap::new(),
            prices_sen: HashMap::new(),
            sectors: HashMap::new(),
            returns_by_ticker: rets,
            current_drawdown_pct: 0.0,
            daily_pnl_pct: 0.0,
            kill_switch_active: false,
            quote_age_secs: 60,
        };

        // NaN drawdown blocks BUY
        let v_dd = gw.evaluate(&PreTradeContext {
            current_drawdown_pct: f64::NAN,
            ..base.clone()
        });
        assert!(!v_dd.approved);

        // NaN daily_pnl blocks BUY
        let v_pnl = gw.evaluate(&PreTradeContext {
            daily_pnl_pct: f64::NAN,
            ..base.clone()
        });
        assert!(!v_pnl.approved);

        // nav_sen <= 0 blocks BUY even when drawdown & daily_pnl are clean
        let v_nav = gw.evaluate(&PreTradeContext {
            cash_sen: 0,
            estimated_total_cash_required_sen: 2_000_000 * SEN_PER_IDR,
            ..base.clone()
        });
        assert!(!v_nav.approved);
        assert!(v_nav.reasons.iter().any(|r| r.contains("NAV")));

        // NaN in returns_by_ticker blocks BUY
        let mut bad_rets = sample_rets();
        bad_rets[10] = f64::NAN;
        let mut bad_rets_map = HashMap::new();
        bad_rets_map.insert("BBCA.JK".to_string(), bad_rets);
        let v_var = gw.evaluate(&PreTradeContext {
            returns_by_ticker: bad_rets_map,
            ..base.clone()
        });
        assert!(!v_var.approved);
        assert!(v_var.reasons.iter().any(|r| r.contains("VaR")));

        // Missing held price blocks BUY
        let mut holdings = HashMap::new();
        holdings.insert("ASII.JK".to_string(), 100);
        let mut rets_with_asii = base.returns_by_ticker.clone();
        rets_with_asii.insert("ASII.JK".to_string(), sample_rets());
        let v_px = gw.evaluate(&PreTradeContext {
            holdings_shares: holdings,
            returns_by_ticker: rets_with_asii,
            ..base
        });
        assert!(!v_px.approved);
        assert!(v_px.reasons.iter().any(|r| r.contains("ASII.JK")));
    }
}
