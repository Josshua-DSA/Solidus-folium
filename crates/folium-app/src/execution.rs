use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use chrono::Utc;
use folium_domain::{
    idr_to_sen, sen_to_idr, validate_ticker, FillRecord, ModelTrack, Side, SEN_PER_IDR,
};
use folium_execution::{replay_ledger, CostBreakdown};
use folium_risk::{check_drift, PreTradeContext, RiskVerdict};
use uuid::Uuid;

use crate::{
    AppError, AppResult, ExecuteOrderRequest, FoliumApp, OrderPreviewRequest,
    OrderPreviewResponse, PortfolioSummary, PositionView, RiskStatus, StoredPreview,
};

impl FoliumApp {
    pub fn is_kill_switch_active(&self) -> bool {
        self.kill_switch.load(Ordering::SeqCst)
    }

    pub fn set_kill_switch(&self, active: bool, actor: &str, reason: &str) -> RiskStatus {
        self.kill_switch.store(active, Ordering::SeqCst);
        let event_type = if active {
            "KILL_SWITCH_ENGAGED"
        } else {
            "KILL_SWITCH_CLEARED"
        };
        let severity = if active { "CRITICAL" } else { "INFO" };
        let details = serde_json::json!({
            "actor": actor,
            "reason": reason,
            "active": active,
        })
        .to_string();
        if let Err(e) = self.state.log_risk_event(
            "paper_default",
            event_type,
            severity,
            None,
            Some(if active { 1.0 } else { 0.0 }),
            None,
            &details,
        ) {
            tracing::warn!("failed to log kill-switch risk event: {e}");
        }
        self.risk_status().unwrap_or_else(|_| RiskStatus {
            kill_switch_active: active,
            drawdown_pct: 0.0,
            max_drawdown_stop: self.config.risk.max_drawdown_stop * 100.0,
            daily_pnl_pct: 0.0,
            daily_loss_limit: self.config.risk.daily_loss_limit * 100.0,
            recent_events: Vec::new(),
        })
    }

    pub fn risk_status(&self) -> AppResult<RiskStatus> {
        let summary = self.portfolio_summary().ok();
        let drawdown_pct = summary.as_ref().map(|s| s.drawdown_pct).unwrap_or(0.0);
        let recent_events = self.state.recent_risk_events("paper_default", 25)?;
        Ok(RiskStatus {
            kill_switch_active: self.is_kill_switch_active(),
            drawdown_pct,
            max_drawdown_stop: self.config.risk.max_drawdown_stop * 100.0,
            daily_pnl_pct: 0.0,
            daily_loss_limit: self.config.risk.daily_loss_limit * 100.0,
            recent_events,
        })
    }

    pub fn portfolio_summary(&self) -> AppResult<PortfolioSummary> {
        let account = self
            .state
            .ensure_default_account((self.config.initial_capital_idr * (SEN_PER_IDR as f64)) as i64)?;
        let entries = self.state.load_ledger_entries(&account.account_id)?;
        let replayed = replay_ledger(&entries);
        let (latest, sectors) = if replayed.positions.is_empty() {
            (HashMap::new(), HashMap::new())
        } else {
            let held_tickers: Vec<String> = replayed.positions.keys().cloned().collect();
            (
                self.market.get_latest_prices_for(&held_tickers).unwrap_or_default(),
                self.market.load_all_sectors().unwrap_or_default(),
            )
        };

        let mut mv_sen = 0_i64;
        let mut unreal_sen = 0_i64;
        let mut raw_positions = Vec::new();
        for (tk, pos) in &replayed.positions {
            let last_sen = latest
                .get(tk)
                .map(|b| (b.close * (SEN_PER_IDR as f64)).round() as i64)
                .unwrap_or(pos.avg_price_sen);
            let mv = pos.shares.saturating_mul(last_sen);
            let cost = pos.shares.saturating_mul(pos.avg_price_sen);
            let upnl = mv - cost;
            mv_sen = mv_sen.saturating_add(mv);
            unreal_sen = unreal_sen.saturating_add(upnl);
            raw_positions.push((tk.clone(), pos.shares, pos.avg_price_sen, last_sen, mv, cost, upnl));
        }
        let nav_sen = replayed.cash_sen.saturating_add(mv_sen);
        let total_ret = if account.initial_cash_sen > 0 {
            ((nav_sen - account.initial_cash_sen) as f64) / (account.initial_cash_sen as f64)
        } else {
            0.0
        };
        let dd = total_ret.min(0.0);

        let mut positions: Vec<PositionView> = raw_positions
            .into_iter()
            .map(|(tk, sh, avg_sen, last_sen, mv, cost, upnl)| PositionView {
                sector: sectors
                    .get(&tk)
                    .cloned()
                    .unwrap_or_else(|| "Unclassified".to_string()),
                ticker: tk,
                shares: sh,
                lots: sh / 100,
                avg_price_idr: sen_to_idr(avg_sen),
                last_price_idr: sen_to_idr(last_sen),
                market_value_idr: sen_to_idr(mv),
                cost_basis_idr: sen_to_idr(cost),
                unrealized_pnl_idr: sen_to_idr(upnl),
                unrealized_pnl_pct: if cost > 0 {
                    (upnl as f64 / cost as f64) * 100.0
                } else {
                    0.0
                },
                weight_pct: if nav_sen > 0 {
                    (mv as f64 / nav_sen as f64) * 100.0
                } else {
                    0.0
                },
            })
            .collect();
        positions.sort_by(|a, b| a.ticker.cmp(&b.ticker));

        let drift_alerts = check_drift(dd, 0.0, &self.config.risk);
        Ok(PortfolioSummary {
            account_id: account.account_id,
            mode: account.mode,
            cash_idr: sen_to_idr(replayed.cash_sen),
            market_value_idr: sen_to_idr(mv_sen),
            nav_idr: sen_to_idr(nav_sen),
            initial_cash_idr: sen_to_idr(account.initial_cash_sen),
            realized_pnl_idr: sen_to_idr(replayed.realized_pnl_sen),
            unrealized_pnl_idr: sen_to_idr(unreal_sen),
            total_return_pct: total_ret * 100.0,
            drawdown_pct: dd * 100.0,
            positions,
            drift_alerts,
        })
    }

    pub fn preview_order(&self, req: &OrderPreviewRequest) -> AppResult<OrderPreviewResponse> {
        if let Some(ref mid) = req.model_version_id {
            if let Some(m) = self.state.get_model(mid)? {
                if m.track != ModelTrack::Production {
                    return Err(AppError::Forbidden(format!(
                        "Research track model '{}' cannot execute live orders",
                        mid
                    )));
                }
            } else if mid.to_lowercase().contains("research") {
                return Err(AppError::Forbidden(format!(
                    "Research track model '{}' cannot execute live orders",
                    mid
                )));
            }
        }
        let ticker = validate_ticker(&req.ticker)?;
        let qty = req.lots.saturating_mul(100);
        let req_price_sen = idr_to_sen(req.price_idr)?;
        let cb: CostBreakdown = match self.cost_model.compute(req.side, qty, req_price_sen) {
            Ok(c) => c,
            Err(e) => {
                return Ok(OrderPreviewResponse {
                    verdict: "REJECTED".to_string(),
                    reasons: vec![e.to_string()],
                    ticker,
                    side: req.side,
                    quantity_shares: qty,
                    requested_price_idr: req.price_idr,
                    execution_price_idr: req.price_idr,
                    commission_idr: 0.0,
                    tax_idr: 0.0,
                    levy_idr: 0.0,
                    slippage_audit_idr: 0.0,
                    cash_impact_idr: 0.0,
                    post_trade_position_pct: 0.0,
                    post_trade_sector_pct: 0.0,
                    portfolio_var_95_pct: None,
                    preview_token: None,
                });
            }
        };

        let entries = self.state.load_ledger_entries("paper_default")?;
        let replayed = replay_ledger(&entries);
        let latest = self.market.get_latest_prices().unwrap_or_default();
        let sectors = self.market.load_all_sectors().unwrap_or_default();

        let mut holdings_shares = HashMap::new();
        let mut prices_sen = HashMap::new();
        let mut returns_by_ticker = HashMap::new();
        for (tk, pos) in &replayed.positions {
            holdings_shares.insert(tk.clone(), pos.shares);
            if let Some(b) = latest.get(tk) {
                prices_sen.insert(tk.clone(), (b.close * (SEN_PER_IDR as f64)).round() as i64);
            }
            if let Ok(bars) = self.market.load_ohlcv(tk, Some(252)) {
                let rs: Vec<f64> = bars.iter().filter_map(|b| b.log_return).collect();
                returns_by_ticker.insert(tk.clone(), rs);
            }
        }
        if !returns_by_ticker.contains_key(&ticker) {
            if let Ok(bars) = self.market.load_ohlcv(&ticker, Some(252)) {
                let rs: Vec<f64> = bars.iter().filter_map(|b| b.log_return).collect();
                returns_by_ticker.insert(ticker.clone(), rs);
            }
        }

        let required_cash_sen = match req.side {
            Side::Buy => -cb.cash_impact_sen,
            Side::Sell => 0,
        };
        let ctx = PreTradeContext {
            ticker: ticker.clone(),
            side: req.side,
            quantity_shares: qty,
            requested_price_sen: req_price_sen,
            estimated_total_cash_required_sen: required_cash_sen,
            cash_sen: replayed.cash_sen,
            holdings_shares,
            prices_sen,
            sectors,
            returns_by_ticker,
            current_drawdown_pct: 0.0,
            daily_pnl_pct: 0.0,
            kill_switch_active: self.is_kill_switch_active(),
            quote_age_secs: 0,
        };
        let verdict: RiskVerdict = self.risk_gateway.evaluate(&ctx);

        let token = if verdict.approved {
            let tok = Uuid::now_v7().to_string();
            if let Ok(mut map) = self.previews.lock() {
                map.retain(|_, v| v.created_at.elapsed() < Duration::from_secs(300));
                map.insert(
                    tok.clone(),
                    StoredPreview {
                        ticker: ticker.clone(),
                        side: req.side,
                        quantity_shares: qty,
                        requested_price_sen: req_price_sen,
                        created_at: Instant::now(),
                    },
                );
            }
            Some(tok)
        } else {
            None
        };

        Ok(OrderPreviewResponse {
            verdict: if verdict.approved { "APPROVED" } else { "REJECTED" }.to_string(),
            reasons: verdict.reasons,
            ticker,
            side: req.side,
            quantity_shares: qty,
            requested_price_idr: req.price_idr,
            execution_price_idr: sen_to_idr(cb.execution_price_sen),
            commission_idr: sen_to_idr(cb.commission_sen),
            tax_idr: sen_to_idr(cb.tax_sen),
            levy_idr: sen_to_idr(cb.levy_sen),
            slippage_audit_idr: sen_to_idr(cb.slippage_sen),
            cash_impact_idr: sen_to_idr(cb.cash_impact_sen),
            post_trade_position_pct: verdict.post_trade_position_pct * 100.0,
            post_trade_sector_pct: verdict.post_trade_sector_pct * 100.0,
            portfolio_var_95_pct: verdict.portfolio_var_95.map(|v| v * 100.0),
            preview_token: token,
        })
    }

    pub fn execute_order(&self, req: &ExecuteOrderRequest) -> AppResult<FillRecord> {
        if self.is_kill_switch_active() {
            return Err(AppError::Rejected(
                "kill-switch is ACTIVE - execution locked".to_string(),
            ));
        }
        if let Some(ref mid) = req.model_version_id {
            if let Some(m) = self.state.get_model(mid)? {
                if m.track != ModelTrack::Production {
                    return Err(AppError::Forbidden(format!(
                        "Research track model '{}' cannot execute live orders",
                        mid
                    )));
                }
            } else if mid.to_lowercase().contains("research") {
                return Err(AppError::Forbidden(format!(
                    "Research track model '{}' cannot execute live orders",
                    mid
                )));
            }
        }
        let ticker = validate_ticker(&req.ticker)?;
        let qty = req.lots.saturating_mul(100);
        let req_price_sen = idr_to_sen(req.price_idr)?;

        // Validate unexpired preview token
        let valid_token = if let Ok(mut map) = self.previews.lock() {
            if let Some(prev) = map.remove(&req.preview_token) {
                prev.created_at.elapsed() < Duration::from_secs(300)
                    && prev.ticker == ticker
                    && prev.side == req.side
                    && prev.quantity_shares == qty
                    && prev.requested_price_sen == req_price_sen
            } else {
                false
            }
        } else {
            false
        };
        if !valid_token {
            return Err(AppError::Rejected(
                "Invalid or expired preview_token; preview order again".to_string(),
            ));
        }

        // Re-evaluate risk fail-closed right before commit
        let check = self.preview_order(&OrderPreviewRequest {
            ticker: ticker.clone(),
            side: req.side,
            lots: req.lots,
            price_idr: req.price_idr,
            model_version_id: req.model_version_id.clone(),
        })?;
        if check.verdict != "APPROVED" {
            return Err(AppError::Rejected(check.reasons.join("; ")));
        }

        let cb = self.cost_model.compute(req.side, qty, req_price_sen)?;
        let fill = self.state.commit_filled_order(
            &req.idempotency_key,
            "paper_default",
            &ticker,
            req.side,
            "LIMIT",
            qty,
            req_price_sen,
            "paper_quote",
            &Utc::now().to_rfc3339(),
            Some("manual_ticket"),
            req.model_version_id.as_deref(),
            cb.execution_price_sen,
            cb.commission_sen,
            cb.tax_sen,
            cb.levy_sen,
            cb.slippage_sen,
        )?;
        Ok(fill)
    }

    pub fn export_ledger_csv(&self) -> AppResult<String> {
        let entries = self.state.load_ledger_entries("paper_default")?;
        let fills = self.state.list_fills("paper_default", 10_000)?;
        let fill_map: HashMap<String, FillRecord> =
            fills.into_iter().map(|f| (f.fill_id.clone(), f)).collect();

        let mut out = String::from(
            "seq,entry_id,account_id,fill_id,entry_type,ticker,shares_delta,cash_delta_idr,unit_price_idr,order_id,side,fill_shares,execution_price_idr,commission_idr,tax_idr,levy_idr,slippage_idr,executed_at,notes,created_at\n",
        );
        for e in entries {
            let unit_px = e
                .unit_price_sen
                .map(|s| format!("{:.2}", sen_to_idr(s)))
                .unwrap_or_default();
            let (oid, side, f_sh, exec_px, comm, tax, levy, slip, exec_at) = match e
                .fill_id
                .as_deref()
                .and_then(|fid| fill_map.get(fid))
            {
                Some(f) => (
                    f.order_id.as_str(),
                    f.side.as_str(),
                    f.quantity_shares.to_string(),
                    format!("{:.2}", sen_to_idr(f.execution_price_sen)),
                    format!("{:.2}", sen_to_idr(f.commission_sen)),
                    format!("{:.2}", sen_to_idr(f.tax_sen)),
                    format!("{:.2}", sen_to_idr(f.levy_sen)),
                    format!("{:.2}", sen_to_idr(f.slippage_sen)),
                    f.executed_at.as_str(),
                ),
                None => ("", "", String::new(), String::new(), String::new(), String::new(), String::new(), String::new(), ""),
            };
            let row = [
                e.seq.to_string(),
                csv_escape(&e.entry_id),
                csv_escape(&e.account_id),
                csv_escape(e.fill_id.as_deref().unwrap_or("")),
                csv_escape(&e.entry_type),
                csv_escape(e.ticker.as_deref().unwrap_or("")),
                e.shares_delta.to_string(),
                format!("{:.2}", sen_to_idr(e.cash_delta_sen)),
                unit_px,
                csv_escape(oid),
                csv_escape(side),
                f_sh,
                exec_px,
                comm,
                tax,
                levy,
                slip,
                csv_escape(exec_at),
                csv_escape(&e.notes),
                csv_escape(&e.created_at),
            ]
            .join(",");
            out.push_str(&row);
            out.push('\n');
        }
        Ok(out)
    }
}

fn csv_escape(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') || s.contains('\r') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}
