use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{Float64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use folium_domain::OhlcvBar;
use parquet::arrow::arrow_writer::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use thiserror::Error;

pub mod v2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeatureContract {
    V1Flat29,
    V2Foundation,
}

impl FeatureContract {
    pub fn from_schema_hash(hash: &str) -> Option<Self> {
        if hash == FEATURE_SCHEMA_HASH {
            Some(Self::V1Flat29)
        } else if hash == v2::FEATURE_SCHEMA_HASH_V2 {
            Some(Self::V2Foundation)
        } else {
            None
        }
    }

    pub fn schema_hash(self) -> &'static str {
        match self {
            Self::V1Flat29 => FEATURE_SCHEMA_HASH,
            Self::V2Foundation => v2::FEATURE_SCHEMA_HASH_V2,
        }
    }

    pub fn lookback_bars(self) -> usize {
        match self {
            Self::V1Flat29 => LOOKBACK_BARS_REQUIRED,
            Self::V2Foundation => v2::LOOKBACK_BARS_V2,
        }
    }
}

pub const FEATURE_SCHEMA_HASH: &str =
    "90016f7aa96659cd9fa7504c672933fac7de2671779fbb6b7cae52bb20a9d461";
pub const FEATURE_COUNT: usize = 29;
pub const LOOKBACK_BARS_REQUIRED: usize = 21;
pub const EPS: f64 = 1e-10;

pub const FEATURE_NAMES: [&str; FEATURE_COUNT] = [
    "lag_1", "lag_2", "lag_3", "lag_4", "lag_5", "lag_6", "lag_7", "lag_8", "lag_9", "lag_10",
    "lag_11", "lag_12", "lag_13", "lag_14", "lag_15", "lag_16", "lag_17", "lag_18", "lag_19",
    "lag_20", "vol_5", "vol_20", "rsi_14", "mean_10", "atr_ratio", "bb_pos", "vwap_dev",
    "obv_slope", "macd",
];

#[derive(Debug, Error)]
pub enum FeatureError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("parquet error: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),
    #[error("arrow error: {0}")]
    Arrow(#[from] arrow::error::ArrowError),
}

fn rolling_mean(arr: &[f64], window: usize) -> Vec<f64> {
    let n = arr.len();
    let mut out = vec![f64::NAN; n];
    if window == 0 || n < window {
        return out;
    }
    for i in (window - 1)..n {
        let seg = &arr[(i + 1 - window)..=i];
        if seg.iter().any(|v| v.is_nan()) {
            continue;
        }
        let sum: f64 = seg.iter().sum();
        out[i] = sum / (window as f64);
    }
    out
}

fn rolling_std_ddof1(arr: &[f64], window: usize) -> Vec<f64> {
    let n = arr.len();
    let mut out = vec![f64::NAN; n];
    if window < 2 || n < window {
        return out;
    }
    let denom = (window - 1) as f64;
    for i in (window - 1)..n {
        let seg = &arr[(i + 1 - window)..=i];
        if seg.iter().any(|v| v.is_nan()) {
            continue;
        }
        let mean: f64 = seg.iter().sum::<f64>() / (window as f64);
        let var: f64 = seg.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / denom;
        out[i] = var.sqrt();
    }
    out
}

fn rolling_sum(arr: &[f64], window: usize) -> Vec<f64> {
    let n = arr.len();
    let mut out = vec![f64::NAN; n];
    if window == 0 || n < window {
        return out;
    }
    for i in (window - 1)..n {
        let seg = &arr[(i + 1 - window)..=i];
        if seg.iter().any(|v| v.is_nan()) {
            continue;
        }
        out[i] = seg.iter().sum();
    }
    out
}

fn ewm_adjust_false(arr: &[f64], span: usize) -> Vec<f64> {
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

/// Computes canonical [N][29] f64 features matching spec/feature_spec.json v1.0.0.
pub fn compute_features_single(bars: &[OhlcvBar]) -> Vec<[f64; FEATURE_COUNT]> {
    let n = bars.len();
    let mut out = vec![[f64::NAN; FEATURE_COUNT]; n];
    if n == 0 {
        return out;
    }

    let high: Vec<f64> = bars.iter().map(|b| b.high).collect();
    let low: Vec<f64> = bars.iter().map(|b| b.low).collect();
    let close: Vec<f64> = bars.iter().map(|b| b.close).collect();
    let volume: Vec<f64> = bars.iter().map(|b| b.volume as f64).collect();

    let mut log_ret = vec![f64::NAN; n];
    for i in 1..n {
        if close[i - 1] > 0.0 && close[i] > 0.0 {
            log_ret[i] = (close[i] / close[i - 1]).ln();
        }
    }

    for lag in 1..=20 {
        for i in lag..n {
            out[i][lag - 1] = log_ret[i - lag];
        }
    }

    let vol_5 = rolling_std_ddof1(&log_ret, 5);
    let vol_20 = rolling_std_ddof1(&log_ret, 20);
    let mean_10 = rolling_mean(&log_ret, 10);

    let mut delta = vec![f64::NAN; n];
    let mut gain = vec![f64::NAN; n];
    let mut loss = vec![f64::NAN; n];
    for i in 1..n {
        let d = close[i] - close[i - 1];
        delta[i] = d;
        gain[i] = d.max(0.0);
        loss[i] = (-d).max(0.0);
    }
    let avg_gain = rolling_mean(&gain, 14);
    let avg_loss = rolling_mean(&loss, 14);

    let mut tr = vec![f64::NAN; n];
    tr[0] = high[0] - low[0];
    for i in 1..n {
        let tr1 = high[i] - low[i];
        let tr2 = (high[i] - close[i - 1]).abs();
        let tr3 = (low[i] - close[i - 1]).abs();
        tr[i] = tr1.max(tr2).max(tr3);
    }
    let atr = rolling_mean(&tr, 14);

    let sma20 = rolling_mean(&close, 20);
    let std20 = rolling_std_ddof1(&close, 20);

    let typical: Vec<f64> = (0..n).map(|i| (high[i] + low[i] + close[i]) / 3.0).collect();
    let typical_vol: Vec<f64> = (0..n).map(|i| typical[i] * volume[i]).collect();
    let vol20 = rolling_sum(&volume, 20);
    let typ_vol20 = rolling_sum(&typical_vol, 20);

    let mut obv = vec![f64::NAN; n];
    if n > 1 {
        let mut acc = 0.0;
        for i in 1..n {
            let sign = if delta[i] > 0.0 {
                1.0
            } else if delta[i] < 0.0 {
                -1.0
            } else {
                0.0
            };
            acc += sign * volume[i];
            obv[i] = acc;
        }
    }

    let ema_fast = ewm_adjust_false(&close, 12);
    let ema_slow = ewm_adjust_false(&close, 26);
    let macd_line: Vec<f64> = (0..n).map(|i| ema_fast[i] - ema_slow[i]).collect();
    let signal_line = ewm_adjust_false(&macd_line, 9);

    for i in 0..n {
        out[i][20] = vol_5[i];
        out[i][21] = vol_20[i];
        if !avg_gain[i].is_nan() && !avg_loss[i].is_nan() {
            let rs = avg_gain[i] / (avg_loss[i] + EPS);
            out[i][22] = 100.0 - (100.0 / (1.0 + rs));
        }
        out[i][23] = mean_10[i];
        if !atr[i].is_nan() {
            out[i][24] = atr[i] / (close[i] + EPS);
        }
        if !sma20[i].is_nan() && !std20[i].is_nan() {
            let upper = sma20[i] + 2.0 * std20[i];
            let lower = sma20[i] - 2.0 * std20[i];
            out[i][25] = (close[i] - lower) / (upper - lower + EPS);
        }
        if !typ_vol20[i].is_nan() && !vol20[i].is_nan() {
            let vwap = typ_vol20[i] / (vol20[i] + EPS);
            out[i][26] = (close[i] - vwap) / (vwap + EPS);
        }
        if i >= 20 && !obv[i].is_nan() && !obv[i - 20].is_nan() {
            out[i][27] = obv[i] - obv[i - 20];
        }
        out[i][28] = macd_line[i] - signal_line[i];
    }

    out
}

pub fn sma(values: &[f64], period: usize) -> Vec<Option<f64>> {
    let n = values.len();
    let mut out = vec![None; n];
    if period == 0 || n < period {
        return out;
    }
    for i in (period - 1)..n {
        let sum: f64 = values[(i + 1 - period)..=i].iter().sum();
        out[i] = Some(sum / (period as f64));
    }
    out
}

/// Chronological Triple Barrier Labeling returning (label, touch_idx).
pub fn label_triple_barrier(
    bars: &[OhlcvBar],
    barrier_pct: f64,
    horizon: usize,
    both_hit_label: i32,
) -> Vec<Option<(i32, usize)>> {
    let n = bars.len();
    let mut out = vec![None; n];
    if n <= horizon {
        return out;
    }
    for t in 0..(n - horizon) {
        let entry = bars[t].close;
        if !entry.is_finite() || entry <= 0.0 {
            continue;
        }
        let upper = entry * (1.0 + barrier_pct);
        let lower = entry * (1.0 - barrier_pct);
        let mut chosen = (1, t + horizon);
        for (j, bar) in bars.iter().enumerate().skip(t + 1).take(horizon) {
            let hit_up = bar.high >= upper;
            let hit_dn = bar.low <= lower;
            if hit_up && hit_dn {
                chosen = (both_hit_label, j);
                break;
            }
            if hit_up {
                chosen = (2, j);
                break;
            }
            if hit_dn {
                chosen = (0, j);
                break;
            }
        }
        out[t] = Some(chosen);
    }
    out
}

/// Fixed-width fractional differentiation weights (De Prado, 2018).
pub fn get_weights_ffd(d: f64, threshold: f64) -> Vec<f64> {
    let mut w = vec![1.0_f64];
    let mut k = 1usize;
    loop {
        let next = -w[w.len() - 1] * (d - (k as f64) + 1.0) / (k as f64);
        if next.abs() < threshold || k > 2000 {
            break;
        }
        w.push(next);
        k += 1;
    }
    w
}

pub fn frac_diff_ffd_log(close_prices: &[f64], d: f64, threshold: f64) -> Vec<f64> {
    let n = close_prices.len();
    let log_p: Vec<f64> = close_prices.iter().map(|p| p.ln()).collect();
    let mut w = get_weights_ffd(d, threshold);
    let max_w = n / 2;
    if w.len() > max_w && max_w > 1 {
        w.truncate(max_w);
    }
    let width = w.len().saturating_sub(1);
    let mut out = vec![f64::NAN; n];
    if width < 1 {
        return out;
    }
    let w_rev: Vec<f64> = w.into_iter().rev().collect();
    for i in width..n {
        let seg = &log_p[(i - width)..=i];
        out[i] = w_rev.iter().zip(seg.iter()).map(|(a, b)| a * b).sum();
    }
    out
}

// Slice 1: pure stateless financial math
pub mod math {
    pub fn sharpe_ratio(returns: &[f64], risk_free_annual: f64, periods_per_year: f64) -> f64 {
        if returns.len() < 2 {
            return 0.0;
        }
        let rf_per = risk_free_annual / periods_per_year;
        let excess: Vec<f64> = returns.iter().map(|r| r - rf_per).collect();
        let mean = excess.iter().sum::<f64>() / (excess.len() as f64);
        let var = excess.iter().map(|r| (r - mean) * (r - mean)).sum::<f64>()
            / ((excess.len() - 1) as f64);
        let std = var.sqrt();
        if std <= 1e-12 {
            return 0.0;
        }
        (mean / std) * periods_per_year.sqrt()
    }

    pub fn sortino_ratio(returns: &[f64], risk_free_annual: f64, periods_per_year: f64) -> f64 {
        if returns.len() < 2 {
            return 0.0;
        }
        let rf_per = risk_free_annual / periods_per_year;
        let excess: Vec<f64> = returns.iter().map(|r| r - rf_per).collect();
        let mean = excess.iter().sum::<f64>() / (excess.len() as f64);
        let down: Vec<f64> = excess.iter().copied().filter(|&r| r < 0.0).collect();
        if down.len() < 2 {
            return 0.0;
        }
        let d_var = down.iter().map(|r| r * r).sum::<f64>() / (down.len() as f64);
        let d_std = d_var.sqrt();
        if d_std <= 1e-12 {
            return 0.0;
        }
        (mean / d_std) * periods_per_year.sqrt()
    }

    pub fn max_drawdown(equity_curve: &[f64]) -> f64 {
        if equity_curve.is_empty() {
            return 0.0;
        }
        let mut peak = equity_curve[0];
        let mut max_dd = 0.0_f64;
        for &v in equity_curve {
            if v > peak {
                peak = v;
            }
            if peak > 0.0 {
                let dd = (v - peak) / peak;
                if dd < max_dd {
                    max_dd = dd;
                }
            }
        }
        max_dd
    }

    pub fn historical_var_95(returns: &[f64]) -> Option<f64> {
        if returns.len() < 20 {
            return None;
        }
        let mut sorted: Vec<f64> = returns.iter().copied().filter(|r| r.is_finite()).collect();
        if sorted.len() < 20 {
            return None;
        }
        sorted.sort_by(|a, b| a.total_cmp(b));
        let idx = ((sorted.len() as f64) * 0.05).floor() as usize;
        Some(sorted[idx.min(sorted.len() - 1)])
    }

    pub fn annualized_volatility(returns: &[f64], periods_per_year: f64) -> f64 {
        if !periods_per_year.is_finite() || periods_per_year <= 0.0 {
            return 0.0;
        }
        let finite: Vec<f64> = returns.iter().copied().filter(|r| r.is_finite()).collect();
        if finite.len() < 2 {
            return 0.0;
        }
        let n = finite.len() as f64;
        let mean = finite.iter().sum::<f64>() / n;
        let var = finite.iter().map(|r| (r - mean) * (r - mean)).sum::<f64>() / (n - 1.0);
        var.sqrt() * periods_per_year.sqrt()
    }

    pub fn ulcer_index(equity_curve: &[f64]) -> f64 {
        let mut peak = f64::NEG_INFINITY;
        let mut sum_sq = 0.0_f64;
        let mut n = 0usize;
        for &v in equity_curve {
            if !v.is_finite() {
                continue;
            }
            if v > peak {
                peak = v;
            }
            let dd_pct = if peak > 0.0 {
                (((v - peak) / peak) * 100.0).min(0.0)
            } else {
                0.0
            };
            sum_sq += dd_pct * dd_pct;
            n += 1;
        }
        if n == 0 {
            0.0
        } else {
            (sum_sq / (n as f64)).sqrt()
        }
    }

    pub fn pain_ratio(cagr_pct: f64, ulcer_idx: f64) -> f64 {
        if cagr_pct.is_finite() && ulcer_idx.is_finite() && ulcer_idx > 1e-6 {
            cagr_pct / ulcer_idx
        } else {
            0.0
        }
    }

    // Abramowitz-Stegun 7.1.26 erf approximation (max error ~1.5e-7).
    fn erf_approx(x: f64) -> f64 {
        let sign = if x < 0.0 { -1.0 } else { 1.0 };
        let x = x.abs();
        let t = 1.0 / (1.0 + 0.3275911 * x);
        let y = 1.0
            - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
                + 0.254829592)
                * t
                * (-x * x).exp();
        sign * y
    }

    fn normal_cdf(x: f64) -> f64 {
        0.5 * (1.0 + erf_approx(x / std::f64::consts::SQRT_2))
    }

    // Acklam rational approximation for inverse standard normal CDF.
    fn inv_norm_cdf(p: f64) -> f64 {
        const A: [f64; 6] = [
            -3.969683028665376e+01,
            2.209460984245205e+02,
            -2.759285104469687e+02,
            1.38357751867269e+02,
            -3.066479806614716e+01,
            2.506628277459239e+00,
        ];
        const B: [f64; 5] = [
            -5.447609879822406e+01,
            1.615858368580409e+02,
            -1.556989798598866e+02,
            6.680131188771972e+01,
            -1.328068155288572e+01,
        ];
        const C: [f64; 6] = [
            -7.784894002430293e-03,
            -3.223964580411365e-01,
            -2.400758277161838e+00,
            -2.549732539343734e+00,
            4.374664141464968e+00,
            2.938163982698783e+00,
        ];
        const D: [f64; 4] = [
            7.784695709041462e-03,
            3.224671290700398e-01,
            2.445134137142996e+00,
            3.754408661907416e+00,
        ];
        let p = p.clamp(1e-12, 1.0 - 1e-12);
        let p_low = 0.02425;
        let p_high = 1.0 - p_low;
        if p < p_low {
            let q = (-2.0 * p.ln()).sqrt();
            (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
                / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
        } else if p <= p_high {
            let q = p - 0.5;
            let r = q * q;
            (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
                / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
        } else {
            let q = (-2.0 * (1.0 - p).ln()).sqrt();
            -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
                / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
        }
    }

    /// Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio probability in [0, 1].
    pub fn deflated_sharpe_ratio(returns: &[f64], n_trials: usize, _periods_per_year: f64) -> f64 {
        let gamma = std::f64::consts::EULER_GAMMA;
        let finite: Vec<f64> = returns.iter().copied().filter(|r| r.is_finite()).collect();
        let n_obs = finite.len();
        if n_obs < 10 {
            return 0.0;
        }
        let n_f = n_obs as f64;
        let mean = finite.iter().sum::<f64>() / n_f;
        let diffs: Vec<f64> = finite.iter().map(|r| r - mean).collect();
        let sum_sq = diffs.iter().map(|d| d * d).sum::<f64>();
        let m2 = sum_sq / n_f;
        let std_pop = m2.sqrt();
        let var = sum_sq / (n_f - 1.0);
        let std = var.sqrt();
        if std_pop <= 1e-12 || std <= 1e-12 {
            return 0.0;
        }
        let sr = mean / std;
        let m3 = diffs.iter().map(|d| d.powi(3)).sum::<f64>() / n_f;
        let m4 = diffs.iter().map(|d| d.powi(4)).sum::<f64>() / n_f;
        let skew = m3 / std_pop.powi(3);
        let kurt = m4 / std_pop.powi(4);

        let n = n_trials.max(1);
        let sr0 = if n == 1 {
            0.0
        } else {
            // shortcut: uses i.i.d. zero-SR null SE and independent n_trials instead of empirical cross-trial SR dispersion; upgrade with aligned cross-trial return matrix
            let sigma_sr = 1.0 / ((n_obs - 1) as f64).sqrt();
            let nf = n as f64;
            sigma_sr
                * ((1.0 - gamma) * inv_norm_cdf(1.0 - 1.0 / nf)
                    + gamma * inv_norm_cdf(1.0 - 1.0 / (nf * std::f64::consts::E)))
        };
        let denom = ((1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr).max(1e-9)
            / ((n_obs - 1) as f64))
            .sqrt();
        let z = (sr - sr0) / denom;
        if !z.is_finite() {
            return 0.0;
        }
        normal_cdf(z).clamp(0.0, 1.0)
    }
}

pub fn export_dataset_parquet(
    panels: &[(String, Vec<OhlcvBar>)],
    out_path: &Path,
) -> Result<usize, FeatureError> {
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut dates = Vec::new();
    let mut tickers = Vec::new();
    let mut closes = Vec::new();
    let mut feat_cols: Vec<Vec<f64>> = (0..FEATURE_COUNT).map(|_| Vec::new()).collect();

    for (ticker, bars) in panels {
        let feats = compute_features_single(bars);
        for (bar, row) in bars.iter().zip(feats.iter()) {
            dates.push(bar.date.clone());
            tickers.push(ticker.clone());
            closes.push(bar.close);
            for (c, &val) in row.iter().enumerate() {
                feat_cols[c].push(val);
            }
        }
    }

    let mut fields = vec![
        Field::new("date", DataType::Utf8, false),
        Field::new("ticker", DataType::Utf8, false),
        Field::new("close", DataType::Float64, false),
    ];
    for name in FEATURE_NAMES {
        fields.push(Field::new(name, DataType::Float64, true));
    }
    let schema = Arc::new(Schema::new(fields));

    let mut arrays: Vec<Arc<dyn arrow::array::Array>> = vec![
        Arc::new(StringArray::from(dates.clone())),
        Arc::new(StringArray::from(tickers)),
        Arc::new(Float64Array::from(closes)),
    ];
    for col in feat_cols {
        arrays.push(Arc::new(Float64Array::from(col)));
    }
    let batch = RecordBatch::try_new(schema.clone(), arrays)?;

    let file = File::create(out_path)?;
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(6)?))
        .build();
    let mut writer = ArrowWriter::try_new(file, schema, Some(props))?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(dates.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Array, Int64Array, LargeStringArray, StringViewArray};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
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

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
    }

    #[test]
    fn golden_features_parity_under_1e6() {
        let root = repo_root();
        let spec_text = std::fs::read_to_string(root.join("spec/feature_spec.json")).unwrap();
        let spec: serde_json::Value = serde_json::from_str(&spec_text).unwrap();
        assert_eq!(spec["feature_schema_hash"].as_str().unwrap(), FEATURE_SCHEMA_HASH);

        // Read golden_ohlcv.parquet
        let ohlcv_file = File::open(root.join("spec/golden_ohlcv.parquet")).unwrap();
        let reader = ParquetRecordBatchReaderBuilder::try_new(ohlcv_file)
            .unwrap()
            .build()
            .unwrap();
        let mut by_ticker: std::collections::BTreeMap<String, Vec<OhlcvBar>> = Default::default();
        for batch_res in reader {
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

        let mut actual_rows: std::collections::HashMap<(String, String), [f64; FEATURE_COUNT]> = Default::default();
        for (tk, mut bars) in by_ticker {
            bars.sort_by(|a, b| a.date.cmp(&b.date));
            let feats = compute_features_single(&bars);
            for (bar, row) in bars.into_iter().zip(feats) {
                actual_rows.insert((tk.clone(), bar.date), row);
            }
        }

        // Read golden_features_expected.parquet
        let exp_file = File::open(root.join("spec/golden_features_expected.parquet")).unwrap();
        let exp_reader = ParquetRecordBatchReaderBuilder::try_new(exp_file)
            .unwrap()
            .build()
            .unwrap();
        let mut max_diff = 0.0_f64;
        for batch_res in exp_reader {
            let b = batch_res.unwrap();
            let d = b.column_by_name("date").unwrap();
            let t = b.column_by_name("ticker").unwrap();
            for (fi, &fname) in FEATURE_NAMES.iter().enumerate() {
                let col = b.column_by_name(fname).unwrap().as_any().downcast_ref::<Float64Array>().unwrap();
                for i in 0..b.num_rows() {
                    let ts = col_str(t.as_ref(), i);
                    let ds = col_str(d.as_ref(), i);
                    let act = actual_rows[&(ts.clone(), ds.clone())][fi];
                    let exp = if col.is_null(i) { f64::NAN } else { col.value(i) };
                    assert_eq!(
                        act.is_nan(),
                        exp.is_nan(),
                        "NaN mask mismatch on {fname} {ts} {ds}"
                    );
                    if !exp.is_nan() {
                        let diff = (act - exp).abs();
                        if diff > max_diff {
                            max_diff = diff;
                        }
                        assert!(
                            diff < 1e-6,
                            "parity fail {fname} {ts} {ds}: act={act} exp={exp} diff={diff}"
                        );
                    }
                }
            }
        }
        assert!(max_diff < 1e-6);
    }

    #[test]
    fn math_slice_and_tbl_sanity() {
        let eq = [100.0, 110.0, 99.0, 105.0];
        assert!((math::max_drawdown(&eq) - (-0.10)).abs() < 1e-12);
        let sh = math::sharpe_ratio(&[0.01, 0.02, -0.005, 0.015, 0.01], 0.0, 252.0);
        assert!(sh > 0.0);

        let bars = vec![
            OhlcvBar { date: "2026-01-01".into(), ticker: "T".into(), open: 100.0, high: 100.5, low: 99.5, close: 100.0, volume: 100, log_return: None },
            OhlcvBar { date: "2026-01-02".into(), ticker: "T".into(), open: 100.0, high: 104.0, low: 99.5, close: 103.5, volume: 100, log_return: None },
            OhlcvBar { date: "2026-01-03".into(), ticker: "T".into(), open: 100.0, high: 105.0, low: 95.0, close: 100.0, volume: 100, log_return: None },
            OhlcvBar { date: "2026-01-04".into(), ticker: "T".into(), open: 100.0, high: 101.0, low: 99.0, close: 100.0, volume: 100, log_return: None },
        ];
        let lbls = label_triple_barrier(&bars, 0.03, 3, 0);
        assert_eq!(lbls[0], Some((2, 1)));
        assert_eq!(lbls[1], None);
    }

    #[test]
    fn annualized_volatility_ulcer_pain_and_dsr() {
        let vol = math::annualized_volatility(&[0.01, -0.02, 0.015, -0.005, 0.008], 252.0);
        assert!(vol.is_finite() && vol > 0.0);
        assert_eq!(math::annualized_volatility(&[0.01], 252.0), 0.0);
        assert_eq!(math::annualized_volatility(&[], 252.0), 0.0);
        assert_eq!(math::annualized_volatility(&[0.01, 0.01, 0.01], 252.0), 0.0);
        assert_eq!(math::annualized_volatility(&[0.01, 0.02], 0.0), 0.0);

        let rising = [100.0, 102.0, 105.0, 110.0];
        let brief_dip = [100.0, 98.0, 100.0, 100.0];
        let deep_long = [100.0, 90.0, 85.0, 88.0];
        assert_eq!(math::ulcer_index(&rising), 0.0);
        assert_eq!(math::ulcer_index(&[]), 0.0);
        assert!(math::ulcer_index(&deep_long) > math::ulcer_index(&brief_dip));
        assert!(math::ulcer_index(&brief_dip) > 0.0);

        assert!((math::pain_ratio(20.0, 5.0) - 4.0).abs() < 1e-12);
        assert_eq!(math::pain_ratio(20.0, 0.0), 0.0);

        let pos_pat = [0.024, -0.016, 0.018, -0.010, 0.022, -0.014, 0.015, -0.007];
        let pos: Vec<f64> = pos_pat.iter().copied().cycle().take(96).collect();
        let neg: Vec<f64> = pos.iter().map(|r| -r).collect();
        let dsr1 = math::deflated_sharpe_ratio(&pos, 1, 252.0);
        let dsr9 = math::deflated_sharpe_ratio(&pos, 9, 252.0);
        let dsr50 = math::deflated_sharpe_ratio(&pos, 50, 252.0);
        assert!(dsr1 > 0.90, "expected dsr1 > 0.90, got {dsr1}");
        assert!(dsr1 > dsr9 && dsr9 > dsr50, "expected {dsr1} > {dsr9} > {dsr50}");
        let dsr_neg = math::deflated_sharpe_ratio(&neg, 1, 252.0);
        assert!(dsr_neg < 0.10, "expected dsr_neg < 0.10, got {dsr_neg}");
        assert_eq!(math::deflated_sharpe_ratio(&pos[..9], 1, 252.0), 0.0);
        assert_eq!(math::deflated_sharpe_ratio(&[0.01; 12], 1, 252.0), 0.0);

        let two_pt: Vec<f64> = [0.01, -0.01].into_iter().cycle().take(10).collect();
        let dsr_two_pt = math::deflated_sharpe_ratio(&two_pt, 1, 252.0);
        assert!(dsr_two_pt.is_finite() && (dsr_two_pt - 0.5).abs() < 1e-6);

        // Shifted n=10 balanced two-point series catches kurt < 1.0 distortion from sample std.
        let shifted: Vec<f64> = [0.02, 0.0].into_iter().cycle().take(10).collect();
        let dsr_shifted = math::deflated_sharpe_ratio(&shifted, 1, 252.0);
        assert!(
            (dsr_shifted - 0.997_787).abs() < 1e-4,
            "expected population-kurtosis DSR ~0.997787, got {dsr_shifted}"
        );
    }
}
