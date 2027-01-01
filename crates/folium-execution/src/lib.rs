use std::collections::HashMap;

use folium_domain::{
    round_half_even_i64, validate_idx_quantity, validate_idx_tick_sen, DomainError, LedgerEntry,
    Side,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ExecutionError {
    #[error("domain error: {0}")]
    Domain(#[from] DomainError),
    #[error("storage error: {0}")]
    Storage(#[from] folium_storage::StorageError),
    #[error("live broker execution is disabled in this release")]
    LiveDisabled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CostBreakdown {
    pub execution_price_sen: i64,
    pub notional_sen: i64,
    pub commission_sen: i64,
    pub tax_sen: i64,
    pub levy_sen: i64,
    /// Audit-only attribution; already embedded inside execution_price_sen.
    pub slippage_sen: i64,
    pub cash_impact_sen: i64,
}

#[derive(Debug, Clone)]
pub struct TransactionCostModel {
    pub commission_buy_pct: f64,
    pub commission_sell_pct: f64,
    pub sell_tax_pct: f64,
    pub bei_levy_pct: f64,
    pub slippage_pct: f64,
}

impl Default for TransactionCostModel {
    fn default() -> Self {
        Self {
            commission_buy_pct: 0.0015,
            commission_sell_pct: 0.0015,
            sell_tax_pct: 0.0010,
            bei_levy_pct: 0.00043,
            slippage_pct: 0.0005,
        }
    }
}

impl TransactionCostModel {
    /// Single-slippage accounting contract:
    /// execution_price_sen embeds slippage; slippage_sen is audit-only.
    pub fn compute(
        &self,
        side: Side,
        quantity_shares: i64,
        requested_price_sen: i64,
    ) -> Result<CostBreakdown, ExecutionError> {
        self.compute_with_adv(side, quantity_shares, requested_price_sen, None)
    }

    pub fn compute_with_adv(
        &self,
        side: Side,
        quantity_shares: i64,
        requested_price_sen: i64,
        adv20_idr: Option<f64>,
    ) -> Result<CostBreakdown, ExecutionError> {
        validate_idx_quantity(quantity_shares)?;
        validate_idx_tick_sen(requested_price_sen)?;
        for (name, rate) in [
            ("commission_buy_pct", self.commission_buy_pct),
            ("commission_sell_pct", self.commission_sell_pct),
            ("sell_tax_pct", self.sell_tax_pct),
            ("bei_levy_pct", self.bei_levy_pct),
            ("slippage_pct", self.slippage_pct),
        ] {
            if !rate.is_finite() || rate < 0.0 {
                return Err(ExecutionError::Domain(DomainError::Validation(format!(
                    "invalid cost rate '{name}': must be finite and >= 0"
                ))));
            }
        }

        let mut effective_slip = self.slippage_pct;
        if let Some(adv) = adv20_idr {
            if adv.is_finite() && adv > 0.0 {
                let req_notional_idr =
                    ((requested_price_sen as f64) / (folium_domain::SEN_PER_IDR as f64))
                        * (quantity_shares as f64);
                let participation = (req_notional_idr / adv).clamp(0.0, 1.0);
                // shortcut: simplified Almgren-Chriss sqrt impact with fixed Y=0.10; upgrade with orderbook spread data
                let impact = 0.10 * participation.sqrt();
                effective_slip = (self.slippage_pct + impact).min(0.05);
            }
        }

        let slip_mult = match side {
            Side::Buy => 1.0 + effective_slip,
            Side::Sell => 1.0 - effective_slip,
        };
        let execution_price_sen = round_half_even_i64((requested_price_sen as f64) * slip_mult);
        let notional_sen = execution_price_sen
            .checked_mul(quantity_shares)
            .ok_or_else(|| {
                ExecutionError::Domain(DomainError::Validation("monetary overflow".into()))
            })?;
        let slippage_sen = (execution_price_sen.saturating_sub(requested_price_sen))
            .abs()
            .saturating_mul(quantity_shares);

        let (commission_sen, tax_sen, levy_sen, cash_impact_sen) = match side {
            Side::Buy => {
                let comm = round_half_even_i64((notional_sen as f64) * self.commission_buy_pct);
                let total = notional_sen.checked_add(comm).ok_or_else(|| {
                    ExecutionError::Domain(DomainError::Validation("monetary overflow".into()))
                })?;
                let impact = total.checked_neg().ok_or_else(|| {
                    ExecutionError::Domain(DomainError::Validation("monetary overflow".into()))
                })?;
                (comm, 0, 0, impact)
            }
            Side::Sell => {
                let comm = round_half_even_i64((notional_sen as f64) * self.commission_sell_pct);
                let tax = round_half_even_i64((notional_sen as f64) * self.sell_tax_pct);
                let levy = round_half_even_i64((notional_sen as f64) * self.bei_levy_pct);
                let impact = notional_sen
                    .checked_sub(comm)
                    .and_then(|v| v.checked_sub(tax))
                    .and_then(|v| v.checked_sub(levy))
                    .ok_or_else(|| {
                        ExecutionError::Domain(DomainError::Validation("monetary overflow".into()))
                    })?;
                (comm, tax, levy, impact)
            }
        };

        Ok(CostBreakdown {
            execution_price_sen,
            notional_sen,
            commission_sen,
            tax_sen,
            levy_sen,
            slippage_sen,
            cash_impact_sen,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayedPosition {
    pub ticker: String,
    pub shares: i64,
    pub avg_price_sen: i64,
}

#[derive(Debug, Clone, Default)]
pub struct ReplayedAccountState {
    pub cash_sen: i64,
    pub realized_pnl_sen: i64,
    pub positions: HashMap<String, ReplayedPosition>,
}

/// Pure deterministic replay of append-only ledger entries in seq order.
pub fn replay_ledger(entries: &[LedgerEntry]) -> ReplayedAccountState {
    let mut state = ReplayedAccountState::default();
    for e in entries {
        state.cash_sen = state.cash_sen.saturating_add(e.cash_delta_sen);
        if e.shares_delta == 0 {
            continue;
        }
        let Some(ref ticker) = e.ticker else {
            continue;
        };
        let unit_px = e.unit_price_sen.unwrap_or(0);
        if e.shares_delta > 0 {
            let entry = state.positions.entry(ticker.clone()).or_insert(ReplayedPosition {
                ticker: ticker.clone(),
                shares: 0,
                avg_price_sen: 0,
            });
            let old_cost = (entry.shares as i128) * (entry.avg_price_sen as i128);
            let add_cost = (e.shares_delta as i128) * (unit_px as i128);
            let new_shares = entry.shares + e.shares_delta;
            entry.avg_price_sen = if new_shares > 0 {
                ((old_cost + add_cost) / (new_shares as i128)) as i64
            } else {
                0
            };
            entry.shares = new_shares;
        } else {
            let sell_qty = -e.shares_delta;
            if let Some(pos) = state.positions.get_mut(ticker) {
                let pnl = (unit_px - pos.avg_price_sen).saturating_mul(sell_qty.min(pos.shares));
                state.realized_pnl_sen = state.realized_pnl_sen.saturating_add(pnl);
                pos.shares -= sell_qty;
                if pos.shares <= 0 {
                    state.positions.remove(ticker);
                }
            }
        }
    }
    state
}

pub trait BrokerAdapter: Send + Sync {
    fn mode(&self) -> &'static str;
    fn preview_cost(
        &self,
        side: Side,
        quantity_shares: i64,
        requested_price_sen: i64,
    ) -> Result<CostBreakdown, ExecutionError>;
}

pub struct PaperBrokerAdapter {
    pub cost_model: TransactionCostModel,
}

impl BrokerAdapter for PaperBrokerAdapter {
    fn mode(&self) -> &'static str {
        "PAPER"
    }

    fn preview_cost(
        &self,
        side: Side,
        quantity_shares: i64,
        requested_price_sen: i64,
    ) -> Result<CostBreakdown, ExecutionError> {
        self.cost_model.compute(side, quantity_shares, requested_price_sen)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use folium_domain::SEN_PER_IDR;

    #[test]
    fn single_slippage_accounting_contract() {
        let model = TransactionCostModel::default();
        let cb = model.compute(Side::Buy, 100, 10_000 * SEN_PER_IDR).unwrap();
        assert_eq!(cb.execution_price_sen, 10_005 * SEN_PER_IDR);
        // cash_impact = -(notional_at_exec + comm), NEVER subtracts slippage_sen a second time
        assert_eq!(cb.cash_impact_sen, -(cb.notional_sen + cb.commission_sen));
        assert!(cb.slippage_sen > 0);
    }

    #[test]
    fn replay_ledger_handles_buy_and_partial_sell() {
        let entries = vec![
            LedgerEntry {
                seq: 1, entry_id: "1".into(), account_id: "a".into(), fill_id: None,
                entry_type: "DEPOSIT".into(), ticker: None, shares_delta: 0,
                cash_delta_sen: 10_000_000 * SEN_PER_IDR, unit_price_sen: None, notes: "".into(), created_at: "".into(),
            },
            LedgerEntry {
                seq: 2, entry_id: "2".into(), account_id: "a".into(), fill_id: None,
                entry_type: "BUY_NOTIONAL".into(), ticker: Some("BBCA.JK".into()), shares_delta: 200,
                cash_delta_sen: -1_800_000 * SEN_PER_IDR, unit_price_sen: Some(9_000 * SEN_PER_IDR), notes: "".into(), created_at: "".into(),
            },
            LedgerEntry {
                seq: 3, entry_id: "3".into(), account_id: "a".into(), fill_id: None,
                entry_type: "SELL_PROCEEDS".into(), ticker: Some("BBCA.JK".into()), shares_delta: -100,
                cash_delta_sen: 950_000 * SEN_PER_IDR, unit_price_sen: Some(9_500 * SEN_PER_IDR), notes: "".into(), created_at: "".into(),
            },
        ];
        let st = replay_ledger(&entries);
        assert_eq!(st.cash_sen, 9_150_000 * SEN_PER_IDR);
        assert_eq!(st.positions["BBCA.JK"].shares, 100);
        assert_eq!(st.realized_pnl_sen, 50_000 * SEN_PER_IDR);
    }

    #[test]
    fn adv_impact_slippage_scales_monotonically_without_double_counting() {
        let model = TransactionCostModel::default();
        let px = 10_000 * SEN_PER_IDR;
        let adv = 1_000_000_000.0;

        let base = model.compute(Side::Buy, 1_000, px).unwrap();
        let small = model.compute_with_adv(Side::Buy, 1_000, px, Some(adv)).unwrap();
        let large = model.compute_with_adv(Side::Buy, 5_000, px, Some(adv)).unwrap();

        assert!(small.slippage_sen > base.slippage_sen);
        assert!(large.slippage_sen > small.slippage_sen);
        assert_eq!(small.cash_impact_sen, -(small.notional_sen + small.commission_sen));
        assert_eq!(large.cash_impact_sen, -(large.notional_sen + large.commission_sen));

        for invalid in [None, Some(0.0), Some(-1.0), Some(f64::NAN)] {
            let cb = model.compute_with_adv(Side::Buy, 1_000, px, invalid).unwrap();
            assert_eq!(cb.execution_price_sen, base.execution_price_sen);
            assert_eq!(cb.slippage_sen, base.slippage_sen);
            assert_eq!(cb.cash_impact_sen, base.cash_impact_sen);
        }
    }

    #[test]
    fn rejects_invalid_rates_and_monetary_overflow() {
        let px = 10_000 * SEN_PER_IDR;
        let bad_models = [
            TransactionCostModel {
                commission_buy_pct: -0.001,
                ..Default::default()
            },
            TransactionCostModel {
                commission_sell_pct: f64::NAN,
                ..Default::default()
            },
            TransactionCostModel {
                sell_tax_pct: f64::INFINITY,
                ..Default::default()
            },
            TransactionCostModel {
                bei_levy_pct: -0.01,
                ..Default::default()
            },
            TransactionCostModel {
                slippage_pct: f64::NAN,
                ..Default::default()
            },
        ];
        for m in bad_models {
            assert!(matches!(
                m.compute(Side::Buy, 100, px),
                Err(ExecutionError::Domain(DomainError::Validation(_)))
            ));
        }

        let model = TransactionCostModel::default();
        let huge_px = 10_000_000_000_000_000_i64; // divisible by 2500 sen (25 IDR tick)
        assert!(matches!(
            model.compute(Side::Buy, 1_000, huge_px),
            Err(ExecutionError::Domain(DomainError::Validation(_)))
        ));
    }
}
