use folium_domain::OhlcvBar;
use folium_features::{compute_features_single, export_dataset_parquet, sma, LOOKBACK_BARS_REQUIRED};

use crate::{AppResult, FoliumApp, ScannerSignal, TechnicalSnapshot, TickerInspectData};

const MIN_LIVE_BUY_ADV_IDR: f64 = 1_000_000_000.0;

impl FoliumApp {
    pub fn scan_signals(&self, limit: usize) -> AppResult<Vec<ScannerSignal>> {
        let tickers = self.market.get_available_tickers()?;
        let model = self.try_load_production_model();
        let mut out = Vec::new();
        for tk in tickers.into_iter().take(limit.clamp(1, 500)) {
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

            let (mut signal, score_pct, p_l, p_n, p_p, track, model_id) = if let Some(ref m) = model {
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
                    )
                } else {
                    Self::momentum_fallback(&bars)
                }
            } else {
                Self::momentum_fallback(&bars)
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
            });
        }
        out.sort_by(|a, b| b.score_pct.total_cmp(&a.score_pct));
        Ok(out)
    }

    #[allow(clippy::type_complexity)]
    fn momentum_fallback(bars: &[OhlcvBar]) -> (String, f64, Option<f64>, Option<f64>, Option<f64>, String, Option<String>) {
        let last = bars[bars.len() - 1].close;
        let prev = bars[bars.len() - 21].close;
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

        let (ml_probs, ml_model_id) = if ohlcv.len() > LOOKBACK_BARS_REQUIRED {
            if let Some(m) = self.try_load_production_model() {
                let feats = compute_features_single(&ohlcv);
                let f_last = &feats[feats.len() - 1];
                match m.predict_single(f_last) {
                    Ok(p) => (Some(p), Some(m.version_id.clone())),
                    Err(_) => (None, None),
                }
            } else {
                (None, None)
            }
        } else {
            (None, None)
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
