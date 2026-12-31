use folium_domain::OhlcvBar;

pub const SCHEMA_VERSION_V2: &str = "2.0.0";
pub const FEATURE_SCHEMA_HASH_V2: &str =
    "a8900c1c0004c6529b5c9e8a28042d579bdfe6b63dfe033f804be4894002754e";
pub const SEQ_LEN: usize = 120;
pub const SEQ_CHANNELS: usize = 12;
pub const TAB_CONTINUOUS_COUNT: usize = 24;
pub const TAB_DIM: usize = 48;
pub const FFD_WIDTH: usize = 40;
pub const LOOKBACK_BARS_V2: usize = 180;
pub const EPS: f64 = 1e-10;

pub const SEQ_FEATURE_NAMES_V2: [&str; SEQ_CHANNELS] = [
    "log_ret_1d",
    "hl_range",
    "co_body",
    "wick_imbalance",
    "vol_log_z20",
    "fracdiff_d04",
    "fracdiff_d06",
    "dist_ema20",
    "dist_ema60",
    "parkinson_vol_10",
    "rel_ret_vs_mkt_1d",
    "mkt_breadth_50d",
];

pub const TAB_CONTINUOUS_NAMES_V2: [&str; TAB_CONTINUOUS_COUNT] = [
    "ret_5d",
    "ret_20d",
    "ret_60d",
    "mom_60_5",
    "drawdown_60d",
    "rsi_14_norm",
    "atr_ratio_14",
    "vol_ratio_5_20",
    "cs_rank_ret_20d",
    "cs_rank_vol_20d",
    "ksei_foreign_pct",
    "ksei_local_retail_pct",
    "ksei_foreign_d3m",
    "ksei_smart_vs_retail_d3m",
    "pit_roe_ann",
    "pit_net_margin",
    "pit_debt_to_equity",
    "pit_earnings_yield",
    "mkt_breadth_50d",
    "mkt_mom_20d",
    "usdidr_ret_20d",
    "eido_ret_20d",
    "brent_ret_20d",
    "us_10y_2y_spread",
];

#[derive(Debug, Clone, Copy, Default)]
pub struct V2ContextBar {
    pub mkt_ret_1d: Option<f64>,
    pub mkt_breadth_50d: Option<f64>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct V2TabContext {
    pub cs_rank_ret_20d: Option<f64>,
    pub cs_rank_vol_20d: Option<f64>,
    pub ksei_foreign_pct: Option<f64>,
    pub ksei_local_retail_pct: Option<f64>,
    pub ksei_foreign_d3m: Option<f64>,
    pub ksei_smart_vs_retail_d3m: Option<f64>,
    pub pit_roe_ann: Option<f64>,
    pub pit_net_margin: Option<f64>,
    pub pit_debt_to_equity: Option<f64>,
    pub pit_earnings_yield: Option<f64>,
    pub pit_earnings_yield_quarantined: bool,
    pub mkt_breadth_50d: Option<f64>,
    pub mkt_mom_20d: Option<f64>,
    pub usdidr_ret_20d: Option<f64>,
    pub eido_ret_20d: Option<f64>,
    pub brent_ret_20d: Option<f64>,
    pub us_10y_2y_spread: Option<f64>,
}

pub fn get_weights_ffd_fixed(d: f64, width: usize) -> Vec<f64> {
    if width == 0 {
        return Vec::new();
    }
    let mut w = vec![1.0_f64; width];
    for k in 1..width {
        w[k] = -w[k - 1] * (d - (k as f64) + 1.0) / (k as f64);
    }
    w
}

pub fn frac_diff_ffd_fixed(close_prices: &[f64], d: f64, width: usize) -> Vec<f64> {
    let n = close_prices.len();
    let mut out = vec![f64::NAN; n];
    if width == 0 || n < width {
        return out;
    }
    let w_rev: Vec<f64> = get_weights_ffd_fixed(d, width).into_iter().rev().collect();
    for i in (width - 1)..n {
        let seg = &close_prices[(i + 1 - width)..=i];
        if seg.iter().any(|&p| !p.is_finite() || p <= 0.0) {
            continue;
        }
        out[i] = w_rev.iter().zip(seg.iter()).map(|(w, p)| w * p.ln()).sum();
    }
    out
}

fn rolling_mean_finite(arr: &[f64], window: usize) -> Vec<f64> {
    let n = arr.len();
    let mut out = vec![f64::NAN; n];
    if window == 0 || n < window {
        return out;
    }
    for i in (window - 1)..n {
        let seg = &arr[(i + 1 - window)..=i];
        if seg.iter().any(|v| !v.is_finite()) {
            continue;
        }
        out[i] = seg.iter().sum::<f64>() / (window as f64);
    }
    out
}

fn rolling_std_ddof1_finite(arr: &[f64], window: usize) -> Vec<f64> {
    let n = arr.len();
    let mut out = vec![f64::NAN; n];
    if window < 2 || n < window {
        return out;
    }
    let denom = (window - 1) as f64;
    for i in (window - 1)..n {
        let seg = &arr[(i + 1 - window)..=i];
        if seg.iter().any(|v| !v.is_finite()) {
            continue;
        }
        let mean: f64 = seg.iter().sum::<f64>() / (window as f64);
        let var: f64 = seg.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / denom;
        out[i] = var.sqrt();
    }
    out
}

fn ewm_adjust_false(arr: &[f64], span: usize) -> Vec<f64> {
    // shortcut: matches v1 seeding at close[0] without NaN-skipping.
    let n = arr.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 {
        return out;
    }
    let alpha = 2.0 / ((span as f64) + 1.0);
    out[0] = arr[0];
    for i in 1..n {
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1];
    }
    out
}

fn compute_log_ret_1d(close: &[f64]) -> Vec<f64> {
    let n = close.len();
    let mut log_ret = vec![f64::NAN; n];
    for i in 1..n {
        if close[i - 1].is_finite() && close[i].is_finite() && close[i - 1] > 0.0 && close[i] > 0.0
        {
            log_ret[i] = (close[i] / close[i - 1]).ln().clamp(-0.35, 0.35);
        }
    }
    log_ret
}

/// Computes full [N][12] f64 v2 sequence matrix with NaN during warmup.
/// Empty `ctx_bars` is treated as missing market context (zeros after warmup).
pub fn compute_v2_sequence_matrix(
    bars: &[OhlcvBar],
    ctx_bars: &[V2ContextBar],
) -> Vec<[f64; SEQ_CHANNELS]> {
    let n = bars.len();
    assert!(
        ctx_bars.is_empty() || ctx_bars.len() == n,
        "ctx_bars length mismatch: {} vs {}",
        ctx_bars.len(),
        n
    );
    let mut out = vec![[f64::NAN; SEQ_CHANNELS]; n];
    if n == 0 {
        return out;
    }

    let open: Vec<f64> = bars.iter().map(|b| b.open).collect();
    let high: Vec<f64> = bars.iter().map(|b| b.high).collect();
    let low: Vec<f64> = bars.iter().map(|b| b.low).collect();
    let close: Vec<f64> = bars.iter().map(|b| b.close).collect();
    let volume: Vec<f64> = bars.iter().map(|b| b.volume as f64).collect();

    let log_ret = compute_log_ret_1d(&close);
    let lv: Vec<f64> = volume.iter().map(|&v| (v.max(0.0) + 1.0).ln()).collect();
    let lv_mean = rolling_mean_finite(&lv, 20);
    let lv_std = rolling_std_ddof1_finite(&lv, 20);

    let ffd_04 = frac_diff_ffd_fixed(&close, 0.4, FFD_WIDTH);
    let ffd_06 = frac_diff_ffd_fixed(&close, 0.6, FFD_WIDTH);

    let ema20 = ewm_adjust_false(&close, 20);
    let ema60 = ewm_adjust_false(&close, 60);

    let pk_denom = 4.0 * 2.0_f64.ln();
    let pk_term: Vec<f64> = (0..n)
        .map(|i| {
            if high[i].is_finite() && low[i].is_finite() {
                let r = (high[i].max(EPS) / low[i].max(EPS)).ln();
                (r * r) / pk_denom
            } else {
                f64::NAN
            }
        })
        .collect();
    let pk_mean = rolling_mean_finite(&pk_term, 10);

    for i in 0..n {
        out[i][0] = log_ret[i];
        if high[i].is_finite() && low[i].is_finite() && close[i].is_finite() {
            out[i][1] = (high[i] - low[i]) / (close[i] + EPS);
            out[i][3] = ((close[i] - low[i]) - (high[i] - close[i])) / (high[i] - low[i] + EPS);
        }
        if close[i].is_finite() && open[i].is_finite() {
            out[i][2] = (close[i] - open[i]) / (open[i] + EPS);
        }
        if i >= 19 && lv_mean[i].is_finite() && lv_std[i].is_finite() {
            out[i][4] = if lv_std[i] > 1e-6 {
                ((lv[i] - lv_mean[i]) / (lv_std[i] + 1e-6)).clamp(-5.0, 5.0)
            } else {
                0.0
            };
        }
        out[i][5] = ffd_04[i];
        out[i][6] = ffd_06[i];
        if close[i].is_finite() && ema20[i].is_finite() && ema20[i].abs() > 0.0 {
            out[i][7] = close[i] / ema20[i] - 1.0;
        }
        if close[i].is_finite() && ema60[i].is_finite() && ema60[i].abs() > 0.0 {
            out[i][8] = close[i] / ema60[i] - 1.0;
        }
        if i >= 9 && pk_mean[i].is_finite() && pk_mean[i] >= 0.0 {
            out[i][9] = pk_mean[i].sqrt();
        }
        let ctx = ctx_bars.get(i);
        if log_ret[i].is_finite() {
            out[i][10] = match ctx.and_then(|c| c.mkt_ret_1d) {
                Some(m) if m.is_finite() => log_ret[i] - m,
                _ => 0.0,
            };
        }
        out[i][11] = match ctx.and_then(|c| c.mkt_breadth_50d) {
            Some(b) if b.is_finite() => b - 0.5,
            _ => 0.0,
        };
    }

    out
}

/// Computes flattened `[SEQ_LEN * SEQ_CHANNELS]` (row-major `[t * 12 + c]`) and `[48]` f32 tensors.
/// Returns `None` if `bars.len() < LOOKBACK_BARS_V2`, context length mismatches, or the last bar is non-finite.
pub fn compute_v2_features_single(
    bars: &[OhlcvBar],
    ctx_bars: &[V2ContextBar],
    tab_ctx: &V2TabContext,
) -> Option<(Vec<f32>, [f32; TAB_DIM])> {
    let n = bars.len();
    if n < LOOKBACK_BARS_V2 || (!ctx_bars.is_empty() && ctx_bars.len() != n) {
        return None;
    }
    let last = n - 1;
    let lb = &bars[last];
    if !(lb.open.is_finite() && lb.high.is_finite() && lb.low.is_finite() && lb.close.is_finite()) {
        return None;
    }

    let seq_mat = compute_v2_sequence_matrix(bars, ctx_bars);
    let mut seq_flat = Vec::with_capacity(SEQ_LEN * SEQ_CHANNELS);
    for row in &seq_mat[(n - SEQ_LEN)..] {
        for &v in row {
            seq_flat.push(if v.is_finite() { v as f32 } else { 0.0 });
        }
    }

    let mut tab = [0.0_f32; TAB_DIM];
    let set_tab = |tab: &mut [f32; TAB_DIM], idx: usize, val: Option<f64>, bounds: Option<(f64, f64)>| {
        if let Some(v) = val {
            if v.is_finite() {
                let c = match bounds {
                    Some((lo, hi)) => v.clamp(lo, hi),
                    None => v,
                };
                tab[idx] = c as f32;
                tab[TAB_CONTINUOUS_COUNT + idx] = 1.0;
            }
        }
    };

    let ret = |lookback: usize, base_off: usize| -> Option<f64> {
        let num = bars[last - base_off].close;
        let den = bars[last - lookback].close;
        if num.is_finite() && den.is_finite() && num > 0.0 && den > 0.0 {
            Some(num / den - 1.0)
        } else {
            None
        }
    };

    set_tab(&mut tab, 0, ret(5, 0), Some((-1.0, 2.0)));
    set_tab(&mut tab, 1, ret(20, 0), Some((-1.0, 3.0)));
    set_tab(&mut tab, 2, ret(60, 0), Some((-1.0, 5.0)));
    set_tab(&mut tab, 3, ret(60, 5), Some((-1.0, 5.0)));

    let win60 = &bars[(last - 59)..=last];
    if win60.iter().all(|b| b.close.is_finite()) && bars[last].close > 0.0 {
        let max60 = win60.iter().map(|b| b.close).fold(f64::NEG_INFINITY, f64::max);
        if max60 > 0.0 {
            set_tab(&mut tab, 4, Some(bars[last].close / max60 - 1.0), Some((-1.0, 0.0)));
        }
    }

    let mut gain_sum = 0.0_f64;
    let mut loss_sum = 0.0_f64;
    let mut rsi_ok = true;
    for idx in (last - 13)..=last {
        if !(bars[idx].close.is_finite() && bars[idx - 1].close.is_finite()) {
            rsi_ok = false;
            break;
        }
        let d = bars[idx].close - bars[idx - 1].close;
        gain_sum += d.max(0.0);
        loss_sum += (-d).max(0.0);
    }
    if rsi_ok {
        let rsi = 100.0 - (100.0 / (1.0 + (gain_sum / 14.0) / (loss_sum / 14.0 + EPS)));
        set_tab(&mut tab, 5, Some((rsi - 50.0) / 50.0), None);
    }

    let mut tr_sum = 0.0_f64;
    let mut tr_ok = true;
    for idx in (last - 13)..=last {
        let b = &bars[idx];
        let pc = bars[idx - 1].close;
        if !(b.high.is_finite() && b.low.is_finite() && pc.is_finite()) {
            tr_ok = false;
            break;
        }
        let tr = (b.high - b.low).max((b.high - pc).abs()).max((b.low - pc).abs());
        tr_sum += tr;
    }
    if tr_ok {
        let atr14 = tr_sum / 14.0;
        set_tab(&mut tab, 6, Some(atr14 / (bars[last].close + EPS)), None);
    }

    let lr: Vec<f64> = seq_mat[(last - 19)..=last].iter().map(|r| r[0]).collect();
    if lr.iter().all(|v| v.is_finite()) {
        let std_ddof1 = |slice: &[f64]| -> f64 {
            let m = slice.iter().sum::<f64>() / (slice.len() as f64);
            let var = slice.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / ((slice.len() - 1) as f64);
            var.sqrt()
        };
        let vol5 = std_ddof1(&lr[15..]);
        let vol20 = std_ddof1(&lr);
        set_tab(&mut tab, 7, Some(vol5 / (vol20 + EPS) - 1.0), Some((-1.0, 4.0)));
    }

    set_tab(&mut tab, 8, tab_ctx.cs_rank_ret_20d, None);
    set_tab(&mut tab, 9, tab_ctx.cs_rank_vol_20d, None);
    set_tab(&mut tab, 10, tab_ctx.ksei_foreign_pct, None);
    set_tab(&mut tab, 11, tab_ctx.ksei_local_retail_pct, None);
    set_tab(&mut tab, 12, tab_ctx.ksei_foreign_d3m, None);
    set_tab(&mut tab, 13, tab_ctx.ksei_smart_vs_retail_d3m, None);
    set_tab(&mut tab, 14, tab_ctx.pit_roe_ann, Some((-2.0, 2.0)));
    set_tab(&mut tab, 15, tab_ctx.pit_net_margin, Some((-2.0, 2.0)));
    set_tab(&mut tab, 16, tab_ctx.pit_debt_to_equity, Some((0.0, 10.0)));
    if !tab_ctx.pit_earnings_yield_quarantined {
        if let Some(ey) = tab_ctx.pit_earnings_yield {
            if ey.is_finite() && ey.abs() <= 2.0 {
                set_tab(&mut tab, 17, Some(ey), None);
            }
        }
    }
    set_tab(&mut tab, 18, tab_ctx.mkt_breadth_50d.map(|b| b - 0.5), None);
    set_tab(&mut tab, 19, tab_ctx.mkt_mom_20d, None);
    set_tab(&mut tab, 20, tab_ctx.usdidr_ret_20d, None);
    set_tab(&mut tab, 21, tab_ctx.eido_ret_20d, None);
    set_tab(&mut tab, 22, tab_ctx.brent_ret_20d, None);
    set_tab(&mut tab, 23, tab_ctx.us_10y_2y_spread, None);

    Some((seq_flat, tab))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FeatureContract, FEATURE_SCHEMA_HASH, LOOKBACK_BARS_REQUIRED};
    use arrow::array::{Array, BooleanArray, Float32Array, Float64Array, Int64Array, LargeStringArray, StringArray, StringViewArray};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use std::collections::BTreeMap;
    use std::fs::File;
    use std::path::PathBuf;

    fn col_str(col: &dyn Array, i: usize) -> String {
        if let Some(a) = col.as_any().downcast_ref::<StringArray>() {
            a.value(i).to_string()
        } else if let Some(a) = col.as_any().downcast_ref::<LargeStringArray>() {
            a.value(i).to_string()
        } else if let Some(a) = col.as_any().downcast_ref::<StringViewArray>() {
            a.value(i).to_string()
        } else {
            panic!("unexpected string array dtype: {:?}", col.data_type())
        }
    }

    fn opt_f64(col: &Float64Array, i: usize) -> Option<f64> {
        if col.is_null(i) {
            None
        } else {
            let v = col.value(i);
            if v.is_nan() { None } else { Some(v) }
        }
    }

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
    }

    #[test]
    fn feature_contract_round_trip() {
        let root = repo_root();
        let spec_text = std::fs::read_to_string(root.join("spec/feature_spec_v2.json")).unwrap();
        let spec: serde_json::Value = serde_json::from_str(&spec_text).unwrap();
        assert_eq!(
            spec["feature_schema_hash"].as_str().unwrap(),
            FEATURE_SCHEMA_HASH_V2
        );

        let v1 = FeatureContract::from_schema_hash(FEATURE_SCHEMA_HASH);
        assert_eq!(v1, Some(FeatureContract::V1Flat29));
        assert_eq!(v1.unwrap().schema_hash(), FEATURE_SCHEMA_HASH);
        assert_eq!(v1.unwrap().lookback_bars(), LOOKBACK_BARS_REQUIRED);

        let v2 = FeatureContract::from_schema_hash(FEATURE_SCHEMA_HASH_V2);
        assert_eq!(v2, Some(FeatureContract::V2Foundation));
        assert_eq!(v2.unwrap().schema_hash(), FEATURE_SCHEMA_HASH_V2);
        assert_eq!(v2.unwrap().lookback_bars(), LOOKBACK_BARS_V2);

        assert_eq!(FeatureContract::from_schema_hash("deadbeef"), None);
    }

    #[test]
    fn golden_features_v2_parity_under_1e6() {
        let root = repo_root();
        let ohlcv_file = File::open(root.join("spec/golden_ohlcv.parquet")).unwrap();
        let o_reader = ParquetRecordBatchReaderBuilder::try_new(ohlcv_file)
            .unwrap()
            .build()
            .unwrap();
        let mut by_ticker: BTreeMap<String, Vec<OhlcvBar>> = BTreeMap::new();
        for batch_res in o_reader {
            let b = batch_res.unwrap();
            let d = b.column_by_name("date").unwrap();
            let t = b.column_by_name("ticker").unwrap();
            let o = b.column_by_name("open").unwrap().as_any().downcast_ref::<Float64Array>().unwrap();
            let h = b.column_by_name("high").unwrap().as_any().downcast_ref::<Float64Array>().unwrap();
            let l = b.column_by_name("low").unwrap().as_any().downcast_ref::<Float64Array>().unwrap();
            let c = b.column_by_name("close").unwrap().as_any().downcast_ref::<Float64Array>().unwrap();
            let v = b.column_by_name("volume").unwrap().as_any().downcast_ref::<Int64Array>().unwrap();
            for i in 0..b.num_rows() {
                let ts = col_str(t.as_ref(), i);
                let ds = col_str(d.as_ref(), i);
                by_ticker.entry(ts.clone()).or_default().push(OhlcvBar {
                    date: ds,
                    ticker: ts,
                    open: o.value(i),
                    high: h.value(i),
                    low: l.value(i),
                    close: c.value(i),
                    volume: v.value(i),
                    log_return: None,
                });
            }
        }
        for bars in by_ticker.values_mut() {
            bars.sort_by(|a, b| a.date.cmp(&b.date));
        }

        let exp_file = File::open(root.join("spec/golden_features_v2_expected.parquet")).unwrap();
        let e_reader = ParquetRecordBatchReaderBuilder::try_new(exp_file)
            .unwrap()
            .build()
            .unwrap();

        struct TickerExp {
            dates: Vec<String>,
            ctx_bars: Vec<V2ContextBar>,
            seq_exp: Vec<[f64; SEQ_CHANNELS]>,
            tab_ctx: V2TabContext,
            tab_exp: [f32; TAB_DIM],
        }
        impl Default for TickerExp {
            fn default() -> Self {
                Self {
                    dates: Vec::new(),
                    ctx_bars: Vec::new(),
                    seq_exp: Vec::new(),
                    tab_ctx: V2TabContext::default(),
                    tab_exp: [0.0; TAB_DIM],
                }
            }
        }
        let mut exp_map: BTreeMap<String, TickerExp> = BTreeMap::new();
        for batch_res in e_reader {
            let b = batch_res.unwrap();
            let d = b.column_by_name("date").unwrap();
            let t = b.column_by_name("ticker").unwrap();
            let mr = b.column_by_name("mkt_ret_1d").unwrap().as_any().downcast_ref::<Float64Array>().unwrap();
            let mb = b.column_by_name("mkt_breadth_50d").unwrap().as_any().downcast_ref::<Float64Array>().unwrap();
            let seq_cols: Vec<&Float64Array> = SEQ_FEATURE_NAMES_V2
                .iter()
                .map(|n| b.column_by_name(&format!("seq_{n}")).unwrap().as_any().downcast_ref::<Float64Array>().unwrap())
                .collect();
            let tab_cols: Vec<&Float32Array> = TAB_CONTINUOUS_NAMES_V2
                .iter()
                .map(|n| b.column_by_name(&format!("tab_{n}")).unwrap().as_any().downcast_ref::<Float32Array>().unwrap())
                .collect();
            let mask_cols: Vec<&Float32Array> = TAB_CONTINUOUS_NAMES_V2
                .iter()
                .map(|n| b.column_by_name(&format!("tab_mask_{n}")).unwrap().as_any().downcast_ref::<Float32Array>().unwrap())
                .collect();
            let ctx_f = |name: &str| {
                b.column_by_name(&format!("tab_ctx_{name}"))
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .unwrap()
            };
            let q_col = b
                .column_by_name("tab_ctx_pit_earnings_yield_quarantined")
                .unwrap()
                .as_any()
                .downcast_ref::<BooleanArray>()
                .unwrap();

            for i in 0..b.num_rows() {
                let ts = col_str(t.as_ref(), i);
                let ds = col_str(d.as_ref(), i);
                let entry = exp_map.entry(ts).or_default();
                entry.dates.push(ds);
                entry.ctx_bars.push(V2ContextBar {
                    mkt_ret_1d: opt_f64(mr, i),
                    mkt_breadth_50d: opt_f64(mb, i),
                });
                let mut srow = [f64::NAN; SEQ_CHANNELS];
                for ci in 0..SEQ_CHANNELS {
                    srow[ci] = if seq_cols[ci].is_null(i) {
                        f64::NAN
                    } else {
                        seq_cols[ci].value(i)
                    };
                }
                entry.seq_exp.push(srow);
                if !tab_cols[0].is_null(i) && !tab_cols[0].value(i).is_nan() {
                    entry.tab_ctx = V2TabContext {
                        cs_rank_ret_20d: opt_f64(ctx_f("cs_rank_ret_20d"), i),
                        cs_rank_vol_20d: opt_f64(ctx_f("cs_rank_vol_20d"), i),
                        ksei_foreign_pct: opt_f64(ctx_f("ksei_foreign_pct"), i),
                        ksei_local_retail_pct: opt_f64(ctx_f("ksei_local_retail_pct"), i),
                        ksei_foreign_d3m: opt_f64(ctx_f("ksei_foreign_d3m"), i),
                        ksei_smart_vs_retail_d3m: opt_f64(ctx_f("ksei_smart_vs_retail_d3m"), i),
                        pit_roe_ann: opt_f64(ctx_f("pit_roe_ann"), i),
                        pit_net_margin: opt_f64(ctx_f("pit_net_margin"), i),
                        pit_debt_to_equity: opt_f64(ctx_f("pit_debt_to_equity"), i),
                        pit_earnings_yield: opt_f64(ctx_f("pit_earnings_yield"), i),
                        pit_earnings_yield_quarantined: q_col.value(i),
                        mkt_breadth_50d: opt_f64(ctx_f("mkt_breadth_50d"), i),
                        mkt_mom_20d: opt_f64(ctx_f("mkt_mom_20d"), i),
                        usdidr_ret_20d: opt_f64(ctx_f("usdidr_ret_20d"), i),
                        eido_ret_20d: opt_f64(ctx_f("eido_ret_20d"), i),
                        brent_ret_20d: opt_f64(ctx_f("brent_ret_20d"), i),
                        us_10y_2y_spread: opt_f64(ctx_f("us_10y_2y_spread"), i),
                    };
                    for j in 0..TAB_CONTINUOUS_COUNT {
                        entry.tab_exp[j] = tab_cols[j].value(i);
                        entry.tab_exp[TAB_CONTINUOUS_COUNT + j] = mask_cols[j].value(i);
                    }
                }
            }
        }

        assert_eq!(exp_map.len(), 3);
        let mut max_diff = 0.0_f64;
        for (ticker, exp) in exp_map {
            let bars = &by_ticker[&ticker];
            assert_eq!(bars.len(), exp.dates.len());
            let raw_seq = compute_v2_sequence_matrix(bars, &exp.ctx_bars);
            assert_eq!(raw_seq.len(), bars.len());
            for (r, (act_row, exp_row)) in raw_seq.iter().zip(exp.seq_exp.iter()).enumerate() {
                for ci in 0..SEQ_CHANNELS {
                    assert_eq!(
                        act_row[ci].is_nan(),
                        exp_row[ci].is_nan(),
                        "NaN mismatch {ticker} row={r} ch={}",
                        SEQ_FEATURE_NAMES_V2[ci]
                    );
                    if !exp_row[ci].is_nan() {
                        let diff = (act_row[ci] - exp_row[ci]).abs();
                        max_diff = max_diff.max(diff);
                        assert!(diff < 1e-6, "raw seq diff {diff} on {ticker} row={r} ch={ci}");
                    }
                }
            }

            let (seq_flat, tab) =
                compute_v2_features_single(bars, &exp.ctx_bars, &exp.tab_ctx)
                    .expect("expected Some((seq_flat, tab))");
            assert_eq!(seq_flat.len(), SEQ_LEN * SEQ_CHANNELS);
            let start = bars.len() - SEQ_LEN;
            for t in 0..SEQ_LEN {
                for ci in 0..SEQ_CHANNELS {
                    let act = seq_flat[t * SEQ_CHANNELS + ci];
                    let ev = exp.seq_exp[start + t][ci];
                    let exp_f32 = if ev.is_finite() { ev as f32 } else { 0.0 };
                    assert!(act.is_finite());
                    let diff = (act as f64 - exp_f32 as f64).abs();
                    max_diff = max_diff.max(diff);
                    assert!(diff < 1e-6, "seq_flat diff {diff} on {ticker} t={t} ch={ci}");
                }
            }
            for j in 0..TAB_DIM {
                assert!(tab[j].is_finite());
                let diff = (tab[j] as f64 - exp.tab_exp[j] as f64).abs();
                max_diff = max_diff.max(diff);
                assert!(
                    diff < 1e-6,
                    "tab diff {diff} on {ticker} j={j}: act={} exp={}",
                    tab[j],
                    exp.tab_exp[j]
                );
            }
        }
        assert!(max_diff < 1e-6);
    }

    #[test]
    fn ffd_fixed_width_invariant_across_lengths() {
        let mut price = 1000.0_f64;
        let close_500: Vec<f64> = (0..500)
            .map(|i| {
                let r = ((i as f64) * 0.13).sin() * 0.015 + 0.0004;
                price *= r.exp();
                price
            })
            .collect();
        let close_200 = &close_500[..200];

        for d in [0.4_f64, 0.6_f64] {
            let w = get_weights_ffd_fixed(d, FFD_WIDTH);
            assert_eq!(w.len(), FFD_WIDTH);
            assert_eq!(w[0], 1.0);
            let f200 = frac_diff_ffd_fixed(close_200, d, FFD_WIDTH);
            let f500 = frac_diff_ffd_fixed(&close_500, d, FFD_WIDTH);
            assert_eq!(f200.len(), 200);
            assert_eq!(f500.len(), 500);
            for v in f200.iter().take(39) {
                assert!(v.is_nan());
            }
            for i in 39..200 {
                assert!(f200[i].is_finite());
                assert_eq!(f200[i].to_bits(), f500[i].to_bits());
            }
        }
    }

    #[test]
    fn perturbation_causality_and_fail_closed() {
        let n = 220usize;
        let mut p = 500.0_f64;
        let bars: Vec<OhlcvBar> = (0..n)
            .map(|i| {
                let r = ((i as f64) * 0.19).cos() * 0.01;
                p *= r.exp();
                OhlcvBar {
                    date: format!("2025-01-{:03}", i),
                    ticker: "SYN".into(),
                    open: p * 0.998,
                    high: p * 1.012,
                    low: p * 0.988,
                    close: p,
                    volume: 10_000 + (i as i64) * 50,
                    log_return: None,
                }
            })
            .collect();
        let ctx: Vec<V2ContextBar> = (0..n)
            .map(|i| V2ContextBar {
                mkt_ret_1d: Some(((i as f64) * 0.11).sin() * 0.005),
                mkt_breadth_50d: Some(0.5 + ((i as f64) * 0.07).cos() * 0.2),
            })
            .collect();

        assert!(compute_v2_features_single(&bars[..179], &ctx[..179], &V2TabContext::default()).is_none());

        let mut nan_last = bars.clone();
        nan_last.last_mut().unwrap().close = f64::NAN;
        assert!(compute_v2_features_single(&nan_last, &ctx, &V2TabContext::default()).is_none());

        let base = compute_v2_sequence_matrix(&bars, &ctx);
        let t_future = 190usize;
        let mut bars_p = bars.clone();
        let mut ctx_p = ctx.clone();
        for i in t_future..n {
            bars_p[i].open *= 1.7;
            bars_p[i].high *= 2.0;
            bars_p[i].low *= 0.6;
            bars_p[i].close *= 1.8;
            bars_p[i].volume *= 100;
            ctx_p[i].mkt_ret_1d = Some(0.12);
            ctx_p[i].mkt_breadth_50d = Some(0.95);
        }
        let pert = compute_v2_sequence_matrix(&bars_p, &ctx_p);
        for i in 0..t_future {
            for ci in 0..SEQ_CHANNELS {
                assert_eq!(base[i][ci].is_nan(), pert[i][ci].is_nan());
                if !base[i][ci].is_nan() {
                    assert_eq!(base[i][ci].to_bits(), pert[i][ci].to_bits());
                }
            }
        }
        assert_ne!(base[t_future][0], pert[t_future][0]);
    }
}
