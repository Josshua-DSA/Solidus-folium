use std::collections::HashMap;
use std::sync::Arc;

use folium_domain::{KseiFlowDelta, MacroRegimeRow, OhlcvBar, ScreenerPitRow};
use folium_features::v2::{compute_v2_features_single, V2ContextBar, V2TabContext, LOOKBACK_BARS_V2};
use folium_features::{
    compute_features_single, export_dataset_parquet, sma, FeatureContract, LOOKBACK_BARS_REQUIRED,
};
use folium_ml::V2Prediction;

use crate::{AppResult, FoliumApp, ScannerSignal, TechnicalSnapshot, TickerInspectData};

const MIN_LIVE_BUY_ADV_IDR: f64 = 1_000_000_000.0;

pub(crate) struct V2MarketContext {
    daily: HashMap<String, V2ContextBar>,
    rank_ret_20d: HashMap<String, f64>,
    rank_vol_20d: HashMap<String, f64>,
    mkt_mom_20d: Option<f64>,
}

fn v2_signal_from_prediction(pred: &V2Prediction) -> &'static str {
    let [p_loss, _p_neutral, p_profit] = pred.probabilities;
    let edge = p_profit - p_loss;
    let meta_ok = pred
        .meta_confidence
        .map(|c| c.is_finite() && c >= 0.50)
        .unwrap_or(false);
    if p_profit >= 0.65 && edge >= 0.05 && meta_ok {
        "BUY"
    } else if p_loss >= 0.55 && edge <= -0.05 {
        "SELL"
    } else {
        "HOLD"
    }
}

fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        Some(values[mid])
    } else {
        Some((values[mid - 1] + values[mid]) / 2.0)
    }
}

fn build_v2_tab_ctx(
    macro_row: Option<&MacroRegimeRow>,
    screener_row: Option<&ScreenerPitRow>,
    ksei_row: Option<&KseiFlowDelta>,
    cs_rank_ret_20d: Option<f64>,
    cs_rank_vol_20d: Option<f64>,
    mkt_breadth_50d: Option<f64>,
    mkt_mom_20d: Option<f64>,
) -> V2TabContext {
    V2TabContext {
        cs_rank_ret_20d,
        cs_rank_vol_20d,
        // Snapshot ksei_flow_deltas stores ratios in [0, 1], matching v2 spec.
        ksei_foreign_pct: ksei_row.map(|k| k.foreign_pct),
        ksei_local_retail_pct: ksei_row.map(|k| k.local_retail_pct),
        ksei_foreign_d3m: ksei_row.and_then(|k| k.foreign_d3m),
        ksei_smart_vs_retail_d3m: ksei_row.and_then(|k| k.smart_vs_retail_d3m),
        pit_roe_ann: screener_row.and_then(|s| s.roe_ann),
        pit_net_margin: screener_row.and_then(|s| s.net_margin),
        pit_debt_to_equity: screener_row.and_then(|s| s.debt_to_equity),
        pit_earnings_yield: screener_row.and_then(|s| s.earnings_yield_pit),
        pit_earnings_yield_quarantined: screener_row.map(|s| s.ey_quarantined).unwrap_or(false),
        mkt_breadth_50d,
        mkt_mom_20d,
        usdidr_ret_20d: macro_row.and_then(|m| m.usdidr_ret_20d),
        eido_ret_20d: macro_row.and_then(|m| m.eido_ret_20d),
        brent_ret_20d: macro_row.and_then(|m| m.brent_ret_20d),
        us_10y_2y_spread: macro_row.and_then(|m| m.us_10y_2y_spread),
    }
}

fn percent_ranks(mut entries: Vec<(String, f64)>) -> HashMap<String, f64> {
    let n = entries.len();
    let mut out = HashMap::with_capacity(n);
    if n == 0 {
        return out;
    }
    entries.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && entries[j].1 == entries[i].1 {
            j += 1;
        }
        let avg_rank = ((i + j - 1) as f64) / 2.0;
        let pct = if n > 1 {
            avg_rank / ((n - 1) as f64)
        } else {
            0.5
        };
        for item in &entries[i..j] {
            out.insert(item.0.clone(), pct);
        }
        i = j;
    }
    out
}

fn build_v2_market_ctx(panel: &[(String, Vec<OhlcvBar>)]) -> V2MarketContext {
    // Aggregates market return/breadth using liquid tickers (ADV20 >= MIN_LIVE_BUY_ADV_IDR)
    // when >= 5 liquid tickers are present, falling back to all tickers on sparse dates/panels.
    struct DateAcc {
        rets_liq: Vec<f64>,
        rets_all: Vec<f64>,
        above_50_liq: usize,
        cnt_50_liq: usize,
        above_50_all: usize,
        cnt_50_all: usize,
    }
    let mut acc: HashMap<String, DateAcc> = HashMap::new();
    let mut rets_20d: Vec<(String, f64)> = Vec::new();
    let mut vols_20d: Vec<(String, f64)> = Vec::new();
    let mut mom_liq: Vec<f64> = Vec::new();
    let mut mom_all: Vec<f64> = Vec::new();

    for (tk, bars) in panel {
        let n = bars.len();
        if n == 0 {
            continue;
        }
        let closes: Vec<f64> = bars.iter().map(|b| b.close).collect();
        let sma50 = sma(&closes, 50);
        let mut dvol_prefix = Vec::with_capacity(n + 1);
        dvol_prefix.push(0.0_f64);
        for b in bars {
            let dv = if b.close.is_finite() && b.close > 0.0 && b.volume >= 0 {
                b.close * (b.volume as f64)
            } else {
                0.0
            };
            dvol_prefix.push(dvol_prefix.last().copied().unwrap_or(0.0) + dv);
        }
        let mut log_rets = vec![f64::NAN; n];
        let mut last_is_liq = false;
        for i in 0..n {
            let start = i.saturating_sub(19);
            let adv20 = (dvol_prefix[i + 1] - dvol_prefix[start]) / ((i - start + 1) as f64);
            let is_liq = adv20.is_finite() && adv20 >= MIN_LIVE_BUY_ADV_IDR;
            if i == n - 1 {
                last_is_liq = is_liq;
            }
            let entry = acc.entry(bars[i].date.clone()).or_insert_with(|| DateAcc {
                rets_liq: Vec::new(),
                rets_all: Vec::new(),
                above_50_liq: 0,
                cnt_50_liq: 0,
                above_50_all: 0,
                cnt_50_all: 0,
            });
            if i >= 1
                && closes[i - 1].is_finite()
                && closes[i].is_finite()
                && closes[i - 1] > 0.0
                && closes[i] > 0.0
            {
                let simple_r = (closes[i] / closes[i - 1] - 1.0).clamp(-0.35, 0.35);
                entry.rets_all.push(simple_r);
                if is_liq {
                    entry.rets_liq.push(simple_r);
                }
                log_rets[i] = (closes[i] / closes[i - 1]).ln().clamp(-0.35, 0.35);
            }
            if let Some(m50) = sma50[i] {
                if m50.is_finite() && closes[i].is_finite() {
                    entry.cnt_50_all += 1;
                    if closes[i] > m50 {
                        entry.above_50_all += 1;
                    }
                    if is_liq {
                        entry.cnt_50_liq += 1;
                        if closes[i] > m50 {
                            entry.above_50_liq += 1;
                        }
                    }
                }
            }
        }
        if n >= 21 && closes[n - 1].is_finite() && closes[n - 21].is_finite() && closes[n - 21] > 0.0
        {
            let r20 = closes[n - 1] / closes[n - 21] - 1.0;
            rets_20d.push((tk.clone(), r20));
            let r20_clamped = r20.clamp(-0.8, 2.0);
            mom_all.push(r20_clamped);
            if last_is_liq {
                mom_liq.push(r20_clamped);
            }
            let win = &log_rets[(n - 20)..n];
            if win.iter().all(|v| v.is_finite()) {
                let mean = win.iter().sum::<f64>() / 20.0;
                let var = win.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / 19.0;
                vols_20d.push((tk.clone(), var.sqrt()));
            }
        }
    }

    let mut daily: HashMap<String, V2ContextBar> = HashMap::with_capacity(acc.len());
    for (date, mut d) in acc {
        let mkt_ret_1d = if d.rets_liq.len() >= 5 {
            median(&mut d.rets_liq)
        } else {
            median(&mut d.rets_all)
        };
        let mkt_breadth_50d = if d.cnt_50_liq >= 5 {
            Some((d.above_50_liq as f64) / (d.cnt_50_liq as f64))
        } else if d.cnt_50_all > 0 {
            Some((d.above_50_all as f64) / (d.cnt_50_all as f64))
        } else {
            None
        };
        daily.insert(
            date,
            V2ContextBar {
                mkt_ret_1d,
                mkt_breadth_50d,
            },
        );
    }

    let mkt_mom_20d = if mom_liq.len() >= 5 {
        median(&mut mom_liq)
    } else {
        median(&mut mom_all)
    };

    V2MarketContext {
        daily,
        rank_ret_20d: percent_ranks(rets_20d),
        rank_vol_20d: percent_ranks(vols_20d),
        mkt_mom_20d,
    }
}

impl FoliumApp {
    fn max_price_date(&self) -> String {
        self.market
            .date_range()
            .ok()
            .and_then(|(_, max)| max)
            .unwrap_or_default()
    }

    fn get_or_build_v2_market_ctx(
        &self,
        max_date: &str,
        panel_opt: Option<&[(String, Vec<OhlcvBar>)]>,
    ) -> AppResult<Arc<V2MarketContext>> {
        if !max_date.is_empty() {
            if let Ok(guard) = self.v2_ctx_cache.lock() {
                if let Some((cached_date, ctx)) = guard.as_ref() {
                    if cached_date == max_date {
                        return Ok(ctx.clone());
                    }
                }
            }
        }
        let owned_panel;
        let panel = if let Some(p) = panel_opt {
            p
        } else {
            let mut all_vec: Vec<(String, Vec<OhlcvBar>)> = self
                .market
                .load_recent_ohlcv_all(220)?
                .into_iter()
                .collect();
            all_vec.sort_by(|a, b| a.0.cmp(&b.0));
            owned_panel = all_vec;
            &owned_panel
        };
        let ctx = Arc::new(build_v2_market_ctx(panel));
        if !max_date.is_empty() {
            if let Ok(mut guard) = self.v2_ctx_cache.lock() {
                *guard = Some((max_date.to_string(), ctx.clone()));
            }
        }
        Ok(ctx)
    }

    pub fn scan_signals(&self, limit: usize) -> AppResult<Vec<ScannerSignal>> {
        let clamped_limit = limit.clamp(1, 500);
        let model = self.try_load_production_model();
        let mut out = Vec::new();

        if let Some(m) = model
            .as_ref()
            .filter(|m| m.contract() == FeatureContract::V2Foundation)
        {
            let max_date = self.max_price_date();
            let cache_key = (m.version_id.clone(), max_date.clone(), clamped_limit);
            if !max_date.is_empty() {
                if let Ok(guard) = self.scan_cache.lock() {
                    if let Some((k, cached)) = guard.as_ref() {
                        if *k == cache_key {
                            return Ok(cached.clone());
                        }
                    }
                }
            }

            let macro_row = self.snapshot.macro_recent(2).ok().and_then(|mut v| v.pop());
            let screener_map: HashMap<String, ScreenerPitRow> = self
                .snapshot
                .screener(false, 0.0, 1000)
                .unwrap_or_default()
                .into_iter()
                .map(|r| (r.symbol.clone(), r))
                .collect();
            let ksei_map = self.snapshot.latest_ksei_all().unwrap_or_default();

            let mut full_panel: Vec<(String, Vec<OhlcvBar>)> = self
                .market
                .load_recent_ohlcv_all(220)?
                .into_iter()
                .collect();
            full_panel.sort_by(|a, b| a.0.cmp(&b.0));
            let mkt_ctx = self.get_or_build_v2_market_ctx(&max_date, Some(&full_panel))?;

            let mut selected: Vec<(String, Vec<OhlcvBar>, f64)> = Vec::new();
            let mut valid_indices: Vec<usize> = Vec::new();
            let mut seqs_flat: Vec<f32> = Vec::new();
            let mut tabs_flat: Vec<f32> = Vec::new();

            for (tk, bars) in full_panel.into_iter().take(clamped_limit) {
                if bars.len() < LOOKBACK_BARS_V2 {
                    continue;
                }
                let adv_window = &bars[bars.len().saturating_sub(20)..];
                let adv20 = adv_window
                    .iter()
                    .map(|b| b.close * (b.volume as f64))
                    .sum::<f64>()
                    / (adv_window.len() as f64);
                let ctx_bars: Vec<V2ContextBar> = bars
                    .iter()
                    .map(|b| mkt_ctx.daily.get(&b.date).copied().unwrap_or_default())
                    .collect();
                let tab_ctx = build_v2_tab_ctx(
                    macro_row.as_ref(),
                    screener_map.get(&tk),
                    ksei_map.get(&tk),
                    mkt_ctx.rank_ret_20d.get(&tk).copied(),
                    mkt_ctx.rank_vol_20d.get(&tk).copied(),
                    ctx_bars.last().and_then(|c| c.mkt_breadth_50d),
                    mkt_ctx.mkt_mom_20d,
                );
                let row_idx = selected.len();
                if let Some((seq, tab)) = compute_v2_features_single(&bars, &ctx_bars, &tab_ctx) {
                    seqs_flat.extend_from_slice(&seq);
                    tabs_flat.extend_from_slice(&tab);
                    valid_indices.push(row_idx);
                }
                selected.push((tk, bars, adv20));
            }

            let mut preds_by_row: Vec<Option<V2Prediction>> = vec![None; selected.len()];
            if !valid_indices.is_empty() {
                match m.predict_v2_batch(&seqs_flat, &tabs_flat, valid_indices.len()) {
                    Ok(preds) => {
                        for (row_idx, pred) in valid_indices.into_iter().zip(preds) {
                            preds_by_row[row_idx] = Some(pred);
                        }
                    }
                    Err(e) => {
                        tracing::warn!("predict_v2_batch failed in scan_signals: {e}");
                    }
                }
            }

            for ((tk, bars, adv20), pred_opt) in selected.into_iter().zip(preds_by_row) {
                let last = &bars[bars.len() - 1];
                let (
                    mut signal,
                    score_pct,
                    p_l,
                    p_n,
                    p_p,
                    track,
                    model_id,
                    meta_confidence,
                    uncertainty,
                    model_contract,
                ) = if let Some(p) = pred_opt {
                    let edge = p.probabilities[2] - p.probabilities[0];
                    let sig = v2_signal_from_prediction(&p);
                    let sc = ((edge as f64) * 50.0 + 50.0).clamp(0.0, 99.9);
                    (
                        sig.to_string(),
                        sc,
                        Some(p.probabilities[0] as f64),
                        Some(p.probabilities[1] as f64),
                        Some(p.probabilities[2] as f64),
                        "production".to_string(),
                        Some(m.version_id.clone()),
                        p.meta_confidence.map(|v| v as f64),
                        p.uncertainty.map(|v| v as f64),
                        Some("v2".to_string()),
                    )
                } else {
                    let (sig, sc, pl, pn, pp, tr, mid) = Self::momentum_fallback(&bars);
                    (sig, sc, pl, pn, pp, tr, mid, None, None, None)
                };
                if signal == "BUY" && (!adv20.is_finite() || adv20 < MIN_LIVE_BUY_ADV_IDR) {
                    signal = "HOLD".to_string();
                }
                out.push(ScannerSignal {
                    ticker: tk,
                    signal,
                    price_idr: last.close,
                    score_pct,
                    p_loss: p_l,
                    p_neutral: p_n,
                    p_profit: p_p,
                    stop_loss_idr: last.close * 0.97,
                    take_profit_idr: last.close * 1.045,
                    rr_ratio: 1.5,
                    track,
                    model_id,
                    meta_confidence,
                    uncertainty,
                    model_contract,
                });
            }
            out.sort_by(|a, b| b.score_pct.total_cmp(&a.score_pct));
            if !max_date.is_empty() {
                if let Ok(mut guard) = self.scan_cache.lock() {
                    *guard = Some((cache_key, out.clone()));
                }
            }
            return Ok(out);
        }

        let tickers = self.market.get_available_tickers()?;
        for tk in tickers.into_iter().take(clamped_limit) {
            let Ok(bars) = self.market.load_ohlcv(&tk, Some(60)) else {
                continue;
            };
            if bars.len() <= LOOKBACK_BARS_REQUIRED {
                continue;
            }
            let last = &bars[bars.len() - 1];
            let adv_window = &bars[bars.len().saturating_sub(20)..];
            let adv20 = adv_window
                .iter()
                .map(|b| b.close * (b.volume as f64))
                .sum::<f64>()
                / (adv_window.len() as f64);
            let feats = compute_features_single(&bars);
            let f_last = &feats[feats.len() - 1];

            let (mut signal, score_pct, p_l, p_n, p_p, track, model_id, model_contract) =
                if let Some(ref m) = model {
                    if let Ok(probs) = m.predict_single(f_last) {
                        let edge = probs[2] - probs[0];
                        let sig = if probs[2] >= 0.55 && edge >= 0.05 {
                            "BUY"
                        } else if probs[0] >= 0.50 && edge <= -0.05 {
                            "SELL"
                        } else {
                            "HOLD"
                        };
                        let sc = ((edge as f64) * 50.0 + 50.0).clamp(0.0, 99.9);
                        (
                            sig.to_string(),
                            sc,
                            Some(probs[0] as f64),
                            Some(probs[1] as f64),
                            Some(probs[2] as f64),
                            "production".to_string(),
                            Some(m.version_id.clone()),
                            Some("v1".to_string()),
                        )
                    } else {
                        let (s, sc, pl, pn, pp, tr, mid) = Self::momentum_fallback(&bars);
                        (s, sc, pl, pn, pp, tr, mid, None)
                    }
                } else {
                    let (s, sc, pl, pn, pp, tr, mid) = Self::momentum_fallback(&bars);
                    (s, sc, pl, pn, pp, tr, mid, None)
                };

            if signal == "BUY" && (!adv20.is_finite() || adv20 < MIN_LIVE_BUY_ADV_IDR) {
                signal = "HOLD".to_string();
            }

            let sl = last.close * 0.97;
            let tp = last.close * 1.045;
            out.push(ScannerSignal {
                ticker: tk,
                signal,
                price_idr: last.close,
                score_pct,
                p_loss: p_l,
                p_neutral: p_n,
                p_profit: p_p,
                stop_loss_idr: sl,
                take_profit_idr: tp,
                rr_ratio: 1.5,
                track,
                model_id,
                meta_confidence: None,
                uncertainty: None,
                model_contract,
            });
        }
        out.sort_by(|a, b| b.score_pct.total_cmp(&a.score_pct));
        Ok(out)
    }

    #[allow(clippy::type_complexity)]
    fn momentum_fallback(bars: &[OhlcvBar]) -> (String, f64, Option<f64>, Option<f64>, Option<f64>, String, Option<String>) {
        if bars.is_empty() {
            return ("HOLD".to_string(), 50.0, None, None, None, "momentum".to_string(), None);
        }
        let last = bars[bars.len() - 1].close;
        let prev = bars[bars.len().saturating_sub(21)].close;
        let ret = if prev > 0.0 { (last / prev) - 1.0 } else { 0.0 };
        let sig = if ret > 0.02 { "BUY" } else if ret < -0.02 { "SELL" } else { "HOLD" };
        let score = (50.0 + ret * 300.0).clamp(10.0, 99.0);
        (sig.to_string(), score, None, None, None, "momentum".to_string(), None)
    }

    pub fn inspect_ticker(&self, symbol: &str, limit: usize) -> AppResult<TickerInspectData> {
        let tk = folium_storage::normalize_idx_symbol(symbol);
        let ohlcv = self.market.load_ohlcv(&tk, Some(limit.clamp(30, 1000)))?;
        let intraday = self.market.load_intraday(&tk, 60).unwrap_or_default();
        let fundamentals = self.market.load_fundamentals(&tk).ok().flatten();
        let ksei_history = self.snapshot.ksei(&tk, 12).unwrap_or_default();

        let (ml_probs, ml_model_id, ml_meta_confidence, ml_uncertainty, ml_contract) =
            if let Some(m) = self.try_load_production_model() {
                match m.contract() {
                    FeatureContract::V1Flat29 if ohlcv.len() > LOOKBACK_BARS_REQUIRED => {
                        let feats = compute_features_single(&ohlcv);
                        let f_last = &feats[feats.len() - 1];
                        match m.predict_single(f_last) {
                            Ok(p) => (
                                Some(p),
                                Some(m.version_id.clone()),
                                None,
                                None,
                                Some("v1".to_string()),
                            ),
                            Err(_) => (None, None, None, None, None),
                        }
                    }
                    FeatureContract::V2Foundation => {
                        let extra = if ohlcv.len() == 220 {
                            None
                        } else {
                            self.market.load_ohlcv(&tk, Some(220)).ok()
                        };
                        let bars_v2 = extra.as_deref().unwrap_or(&ohlcv);
                        let max_date = self.max_price_date();
                        let mkt_ctx = self.get_or_build_v2_market_ctx(&max_date, None).ok();
                        let ctx_bars: Vec<V2ContextBar> = match mkt_ctx.as_ref() {
                            Some(ctx) => bars_v2
                                .iter()
                                .map(|b| ctx.daily.get(&b.date).copied().unwrap_or_default())
                                .collect(),
                            None => Vec::new(),
                        };
                        let macro_row = self.snapshot.macro_recent(2).ok().and_then(|mut v| v.pop());
                        let screener_row = self.snapshot.screener_row(&tk).ok().flatten();
                        let tab_ctx = build_v2_tab_ctx(
                            macro_row.as_ref(),
                            screener_row.as_ref(),
                            ksei_history.last(),
                            mkt_ctx.as_ref().and_then(|c| c.rank_ret_20d.get(&tk).copied()),
                            mkt_ctx.as_ref().and_then(|c| c.rank_vol_20d.get(&tk).copied()),
                            ctx_bars.last().and_then(|c| c.mkt_breadth_50d),
                            mkt_ctx.as_ref().and_then(|c| c.mkt_mom_20d),
                        );
                        match compute_v2_features_single(bars_v2, &ctx_bars, &tab_ctx)
                            .and_then(|(seq_flat, tab)| m.predict_v2(&seq_flat, &tab).ok())
                        {
                            Some(p) => (
                                Some(p.probabilities),
                                Some(m.version_id.clone()),
                                p.meta_confidence.map(|v| v as f64),
                                p.uncertainty.map(|v| v as f64),
                                Some("v2".to_string()),
                            ),
                            None => (None, None, None, None, None),
                        }
                    }
                    _ => (None, None, None, None, None),
                }
            } else {
                (None, None, None, None, None)
            };

        let research_signal = self
            .snapshot
            .research_for_ticker(&tk, 1)
            .ok()
            .and_then(|mut rows| rows.pop());
        let (technicals, sma_5_series, sma_20_series) = compute_technicals(&ohlcv);

        Ok(TickerInspectData {
            ticker: tk,
            ohlcv,
            intraday,
            fundamentals,
            ksei_history,
            ml_probs,
            ml_model_id,
            ml_meta_confidence,
            ml_uncertainty,
            ml_contract,
            technicals,
            sma_5_series,
            sma_20_series,
            research_signal,
        })
    }

    pub fn export_dataset(&self, out_path: &std::path::Path) -> AppResult<usize> {
        let tickers = self.market.get_available_tickers()?;
        let mut panels = Vec::new();
        for tk in tickers {
            if let Ok(bars) = self.market.load_ohlcv(&tk, None) {
                if bars.len() >= LOOKBACK_BARS_REQUIRED {
                    panels.push((tk, bars));
                }
            }
        }
        Ok(export_dataset_parquet(&panels, out_path)?)
    }

    pub async fn sync_batch(
        &self,
        top_n: Option<usize>,
    ) -> AppResult<Vec<(String, usize, Option<String>)>> {
        let mut tickers = match self.snapshot.screener(false, 0.0, 1000) {
            Ok(mut rows) if !rows.is_empty() => {
                rows.sort_by(|a, b| {
                    b.adv20_idr
                        .unwrap_or(0.0)
                        .total_cmp(&a.adv20_idr.unwrap_or(0.0))
                        .then_with(|| a.symbol.cmp(&b.symbol))
                });
                rows.into_iter().map(|r| r.symbol).collect()
            }
            _ => self.market.get_available_tickers()?,
        };
        if let Some(n) = top_n {
            tickers.truncate(n);
        }
        let total = tickers.len();
        let mut results = Vec::with_capacity(total);
        for (idx, tk) in tickers.into_iter().enumerate() {
            match self.sync_ticker(&tk).await {
                Ok(rows) => results.push((tk, rows, None)),
                Err(e) => results.push((tk, 0, Some(e.to_string()))),
            }
            if idx + 1 < total {
                tokio::time::sleep(std::time::Duration::from_millis(150)).await;
            }
        }
        self.clear_market_caches();
        Ok(results)
    }
}

fn ewm_span(vals: &[f64], span: usize) -> Vec<f64> {
    let n = vals.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 {
        return out;
    }
    let alpha = 2.0 / ((span as f64) + 1.0);
    out[0] = vals[0];
    for i in 1..n {
        out[i] = alpha * vals[i] + (1.0 - alpha) * out[i - 1];
    }
    out
}

fn compute_technicals(
    bars: &[OhlcvBar],
) -> (TechnicalSnapshot, Vec<Option<f64>>, Vec<Option<f64>>) {
    if bars.is_empty() {
        return (TechnicalSnapshot::default(), Vec::new(), Vec::new());
    }
    let closes: Vec<f64> = bars.iter().map(|b| b.close).collect();
    let sma_5_series: Vec<Option<f64>> = sma(&closes, 5)
        .into_iter()
        .map(|v| v.filter(|x| x.is_finite()))
        .collect();
    let sma_20_series: Vec<Option<f64>> = sma(&closes, 20)
        .into_iter()
        .map(|v| v.filter(|x| x.is_finite()))
        .collect();

    let sma_5 = sma_5_series.last().copied().flatten();
    let sma_20 = sma_20_series.last().copied().flatten();

    let feats = compute_features_single(bars);
    let last_feat = feats.last();
    let last_close = bars.last().map(|b| b.close).unwrap_or(0.0);

    let rsi_14 = last_feat.map(|f| f[22]).filter(|v| v.is_finite());
    let atr_14 = last_feat
        .map(|f| f[24] * last_close)
        .filter(|v| v.is_finite());
    let vol_20d_ann = last_feat
        .map(|f| f[21] * 252.0_f64.sqrt() * 100.0)
        .filter(|v| v.is_finite());

    let (macd, macd_signal, macd_hist) = if closes.len() >= 26 {
        let ema12 = ewm_span(&closes, 12);
        let ema26 = ewm_span(&closes, 26);
        let macd_line: Vec<f64> = ema12.iter().zip(ema26.iter()).map(|(a, b)| a - b).collect();
        let sig_line = ewm_span(&macd_line, 9);
        let m = macd_line.last().copied().filter(|v| v.is_finite());
        let s = sig_line.last().copied().filter(|v| v.is_finite());
        let h = match (m, s) {
            (Some(mv), Some(sv)) if (mv - sv).is_finite() => Some(mv - sv),
            _ => None,
        };
        (m, s, h)
    } else {
        (None, None, None)
    };

    let (bb_upper, bb_lower) = if let (Some(mean), true) = (sma_20, closes.len() >= 20) {
        let seg = &closes[(closes.len() - 20)..];
        let var = seg.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / 19.0;
        let std = var.sqrt();
        let up = mean + 2.0 * std;
        let lo = mean - 2.0 * std;
        (
            if up.is_finite() { Some(up) } else { None },
            if lo.is_finite() { Some(lo) } else { None },
        )
    } else {
        (None, None)
    };

    let snap = TechnicalSnapshot {
        rsi_14,
        macd,
        macd_signal,
        macd_hist,
        sma_5,
        sma_20,
        atr_14,
        bb_upper,
        bb_lower,
        vol_20d_ann,
    };
    (snap, sma_5_series, sma_20_series)
}

#[cfg(test)]
mod tests {
    use super::*;
    use folium_domain::{KseiFlowDelta, MacroRegimeRow, ScreenerPitRow};
    use folium_ml::V2Prediction;

    #[test]
    fn v2_gate_enforces_prob_edge_and_meta_confidence() {
        let base = V2Prediction {
            probabilities: [0.20, 0.15, 0.65],
            meta_confidence: Some(0.50),
            uncertainty: None,
        };
        assert_eq!(v2_signal_from_prediction(&base), "BUY");

        let no_meta = V2Prediction {
            meta_confidence: None,
            ..base
        };
        assert_eq!(v2_signal_from_prediction(&no_meta), "HOLD");

        let nan_meta = V2Prediction {
            meta_confidence: Some(f32::NAN),
            ..base
        };
        assert_eq!(v2_signal_from_prediction(&nan_meta), "HOLD");

        let low_meta = V2Prediction {
            meta_confidence: Some(0.49),
            ..base
        };
        assert_eq!(v2_signal_from_prediction(&low_meta), "HOLD");

        let low_prob = V2Prediction {
            probabilities: [0.20, 0.16, 0.64],
            ..base
        };
        assert_eq!(v2_signal_from_prediction(&low_prob), "HOLD");

        let sell = V2Prediction {
            probabilities: [0.55, 0.20, 0.25],
            meta_confidence: Some(0.10),
            uncertainty: None,
        };
        assert_eq!(v2_signal_from_prediction(&sell), "SELL");

        let tight_sell = V2Prediction {
            probabilities: [0.55, 0.0, 0.52],
            meta_confidence: None,
            uncertainty: None,
        };
        assert_eq!(v2_signal_from_prediction(&tight_sell), "HOLD");
    }

    #[test]
    fn v2_tab_ctx_preserves_fraction_units_and_quarantine() {
        let m = MacroRegimeRow {
            date: "2026-12-25".into(),
            avail_date: "2026-12-25".into(),
            usdidr_mid: Some(16000.0),
            usdidr_ret_20d: Some(0.01),
            eido_ret_20d: Some(-0.02),
            eido_flow_pct_20d: None,
            idx_etf_flow_pct_20d: None,
            brent_ret_20d: Some(0.03),
            gld_ret_20d: None,
            pihps_trad_mom_21d: None,
            us_10y_2y_spread: Some(0.17),
            regime_tag: None,
        };
        let s = ScreenerPitRow {
            symbol: "SMMT.JK".into(),
            market: "IDX".into(),
            in_idx500: true,
            sector: None,
            price_date: "2026-12-25".into(),
            close_idr: 1000.0,
            adv20_idr: Some(2e9),
            ret_20d: None,
            ret_60d: None,
            period: None,
            avail_date: None,
            avail_source: None,
            roe_ann: Some(0.18),
            net_margin: Some(0.12),
            debt_to_equity: Some(0.6),
            rev_yoy: None,
            earn_yoy: None,
            ocf_to_net_income: None,
            earnings_yield_pit: Some(0.45),
            ey_quarantined: true,
            foreign_d3m: None,
            smart_vs_retail_d3m: None,
            factor_rank_pct: None,
            currency_switched: false,
            detected_currency: None,
            revenue_quarantined: false,
            research_model_id: None,
            research_date: None,
            alpha_z: None,
            confidence_1_5: None,
            top_drivers: None,
        };
        let k = KseiFlowDelta {
            symbol: "SMMT.JK".into(),
            code: "SMMT".into(),
            date: "2026-11-30".into(),
            avail_date: "2026-12-05".into(),
            sector: None,
            foreign_pct: 0.42,
            foreign_inst_pct: 0.40,
            local_inst_pct: 0.30,
            local_retail_pct: 0.28,
            foreign_d1m: Some(0.01),
            foreign_d3m: Some(0.03),
            foreign_inst_d1m: None,
            local_retail_d1m: None,
            smart_vs_retail_d3m: Some(0.05),
        };
        let ctx = build_v2_tab_ctx(
            Some(&m),
            Some(&s),
            Some(&k),
            Some(0.8),
            Some(0.2),
            Some(0.55),
            Some(0.04),
        );
        assert_eq!(ctx.ksei_foreign_pct, Some(0.42));
        assert_eq!(ctx.ksei_local_retail_pct, Some(0.28));
        assert_eq!(ctx.ksei_foreign_d3m, Some(0.03));
        assert_eq!(ctx.ksei_smart_vs_retail_d3m, Some(0.05));
        assert_eq!(ctx.pit_roe_ann, Some(0.18));
        assert_eq!(ctx.usdidr_ret_20d, Some(0.01));
        assert!(ctx.pit_earnings_yield_quarantined);
    }

    #[test]
    fn v2_market_context_computes_ranks_and_breadth() {
        let make_bars = |ticker: &str, drift: f64| -> Vec<OhlcvBar> {
            let mut p = 1000.0_f64;
            (0..60)
                .map(|i| {
                    p *= (drift + ((i as f64) * 0.2).sin() * 0.002).exp();
                    OhlcvBar {
                        date: format!("2026-01-{:02}", i + 1),
                        ticker: ticker.into(),
                        open: p,
                        high: p * 1.01,
                        low: p * 0.99,
                        close: p,
                        volume: 1_000_000,
                        log_return: None,
                    }
                })
                .collect()
        };
        let panel = vec![
            ("AAA.JK".to_string(), make_bars("AAA.JK", -0.005)),
            ("BBB.JK".to_string(), make_bars("BBB.JK", 0.005)),
        ];
        let mkt = build_v2_market_ctx(&panel);
        assert_eq!(mkt.rank_ret_20d.get("AAA.JK").copied(), Some(0.0));
        assert_eq!(mkt.rank_ret_20d.get("BBB.JK").copied(), Some(1.0));
        assert!(mkt.mkt_mom_20d.is_some());
        let last_ctx = mkt.daily.get("2026-01-60").expect("latest daily ctx");
        assert_eq!(last_ctx.mkt_breadth_50d, Some(0.5));
        assert!(last_ctx.mkt_ret_1d.is_some());
    }
}
