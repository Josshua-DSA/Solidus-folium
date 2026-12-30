use std::time::Duration;

use chrono::{DateTime, Datelike, Timelike, Utc, Weekday};
use chrono_tz::Asia::Jakarta;
use folium_domain::OhlcvBar;
use serde::Deserialize;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum FeedError {
    #[error("http error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("parse error: {0}")]
    Parse(String),
}

pub fn jats_session_status(now_utc: DateTime<Utc>) -> (&'static str, bool, String) {
    let wib = now_utc.with_timezone(&Jakarta);
    let clock = wib.format("%d %b %y %H:%M:%S WIB").to_string();
    let wd = wib.weekday();
    if matches!(wd, Weekday::Sat | Weekday::Sun) {
        return ("CLOSED (WKND)", false, clock);
    }
    let mins = wib.hour() * 60 + wib.minute();
    if (540..690).contains(&mins) {
        ("JATS S1", true, clock)
    } else if (690..810).contains(&mins) {
        ("JATS BREAK", false, clock)
    } else if (810..960).contains(&mins) {
        ("JATS S2", true, clock)
    } else {
        ("JATS CLOSED", false, clock)
    }
}

pub struct MarketFeedClient {
    http: reqwest::Client,
}

#[derive(Debug, Deserialize)]
struct YahooChartResp {
    chart: YahooChartBody,
}

#[derive(Debug, Deserialize)]
struct YahooChartBody {
    result: Option<Vec<YahooResult>>,
}

#[derive(Debug, Deserialize)]
struct YahooResult {
    timestamp: Option<Vec<i64>>,
    indicators: YahooIndicators,
}

#[derive(Debug, Deserialize)]
struct YahooIndicators {
    quote: Vec<YahooQuote>,
}

#[derive(Debug, Deserialize)]
struct YahooQuote {
    open: Vec<Option<f64>>,
    high: Vec<Option<f64>>,
    low: Vec<Option<f64>>,
    close: Vec<Option<f64>>,
    volume: Vec<Option<i64>>,
}

impl MarketFeedClient {
    pub fn new() -> Result<Self, FeedError> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(15))
            .user_agent("FoliumTerminal/0.1")
            .build()?;
        Ok(Self { http })
    }

    pub async fn fetch_yahoo_daily(
        &self,
        ticker: &str,
        range: &str,
    ) -> Result<Vec<OhlcvBar>, FeedError> {
        let url = format!(
            "https://query1.finance.yahoo.com/v8/finance/chart/{}?interval=1d&range={}",
            ticker, range
        );
        let resp: YahooChartResp = self.http.get(&url).send().await?.error_for_status()?.json().await?;
        let Some(results) = resp.chart.result else {
            return Err(FeedError::Parse(format!("empty yahoo result for {ticker}")));
        };
        let Some(first) = results.into_iter().next() else {
            return Ok(Vec::new());
        };
        let timestamps = first.timestamp.unwrap_or_default();
        let Some(quote) = first.indicators.quote.into_iter().next() else {
            return Ok(Vec::new());
        };

        let mut bars = Vec::new();
        for (i, ts) in timestamps.into_iter().enumerate() {
            let (Some(o), Some(h), Some(l), Some(c)) = (
                quote.open.get(i).copied().flatten(),
                quote.high.get(i).copied().flatten(),
                quote.low.get(i).copied().flatten(),
                quote.close.get(i).copied().flatten(),
            ) else {
                continue;
            };
            let v = quote.volume.get(i).copied().flatten().unwrap_or(0).max(0);
            if !(o.is_finite() && h.is_finite() && l.is_finite() && c.is_finite() && o > 0.0 && h >= l && l > 0.0 && c > 0.0) {
                continue;
            }
            let Some(dt) = DateTime::from_timestamp(ts, 0) else {
                continue;
            };
            let date = dt.with_timezone(&Jakarta).format("%Y-%m-%d").to_string();
            bars.push(OhlcvBar {
                date,
                ticker: ticker.to_string(),
                open: o,
                high: h,
                low: l,
                close: c,
                volume: v,
                log_return: None,
            });
        }
        Ok(bars)
    }

    pub async fn fetch_binance_klines(
        &self,
        symbol: &str,
        interval: &str,
        limit: usize,
    ) -> Result<Vec<OhlcvBar>, FeedError> {
        let url = format!(
            "https://fapi.binance.com/fapi/v1/klines?symbol={}&interval={}&limit={}",
            symbol.to_uppercase(),
            interval,
            limit.clamp(1, 500)
        );
        let rows: Vec<Vec<serde_json::Value>> =
            self.http.get(&url).send().await?.error_for_status()?.json().await?;
        let mut bars = Vec::with_capacity(rows.len());
        for r in rows {
            if r.len() < 6 {
                continue;
            }
            let ms = r[0].as_i64().unwrap_or(0);
            let o = r[1].as_str().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
            let h = r[2].as_str().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
            let l = r[3].as_str().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
            let c = r[4].as_str().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
            let v = r[5].as_str().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0) as i64;
            if let Some(dt) = DateTime::from_timestamp_millis(ms) {
                if o > 0.0 && h >= l && l > 0.0 && c > 0.0 {
                    bars.push(OhlcvBar {
                        date: dt.format("%Y-%m-%d").to_string(),
                        ticker: symbol.to_uppercase(),
                        open: o,
                        high: h,
                        low: l,
                        close: c,
                        volume: v.max(0),
                        log_return: None,
                    });
                }
            }
        }
        Ok(bars)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jats_hours_wib_check() {
        // 2026-12-28 is Monday; 02:30 UTC = 09:30 WIB (Session 1)
        let s1 = DateTime::parse_from_rfc3339("2026-12-28T02:30:00Z").unwrap().to_utc();
        assert_eq!(jats_session_status(s1).0, "JATS S1");
        assert!(jats_session_status(s1).1);
        // 05:00 UTC = 12:00 WIB (Break)
        let brk = DateTime::parse_from_rfc3339("2026-12-28T05:00:00Z").unwrap().to_utc();
        assert_eq!(jats_session_status(brk).0, "JATS BREAK");
        // 07:00 UTC = 14:00 WIB (Session 2)
        let s2 = DateTime::parse_from_rfc3339("2026-12-28T07:00:00Z").unwrap().to_utc();
        assert_eq!(jats_session_status(s2).0, "JATS S2");
    }
}
