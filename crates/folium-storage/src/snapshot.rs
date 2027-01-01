use std::collections::HashMap;
use std::path::PathBuf;

use folium_domain::{KseiFlowDelta, MacroRegimeRow, ScreenerPitRow, SnapshotMeta};
use rusqlite::{params, Connection, OpenFlags, OptionalExtension};

use crate::{ResearchSignalRow, StorageResult};

pub struct SnapshotRepo {
    path: PathBuf,
}

impl SnapshotRepo {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn is_available(&self) -> bool {
        self.path.is_file()
    }

    fn connect_ro(&self) -> StorageResult<Option<Connection>> {
        if !self.path.is_file() {
            return Ok(None);
        }
        let conn = Connection::open_with_flags(&self.path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        conn.execute_batch("PRAGMA busy_timeout=5000;")?;
        Ok(Some(conn))
    }

    pub fn meta(&self) -> StorageResult<SnapshotMeta> {
        let Some(conn) = self.connect_ro()? else {
            return Ok(SnapshotMeta {
                available: false,
                data_as_of: None,
                built_at_utc: None,
                idx_survivorship_note: None,
                active_research_model_id: None,
            });
        };
        let mut stmt = conn.prepare("SELECT key, value FROM snapshot_meta")?;
        let mut kv = HashMap::new();
        for row in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
            let (k, v) = row?;
            kv.insert(k, v);
        }
        Ok(SnapshotMeta {
            available: true,
            data_as_of: kv.remove("data_as_of"),
            built_at_utc: kv.remove("built_at_utc"),
            idx_survivorship_note: kv.remove("idx_survivorship_note"),
            active_research_model_id: kv
                .remove("active_research_model_id")
                .filter(|s| !s.is_empty()),
        })
    }

    pub fn ksei(&self, symbol: &str, months: usize) -> StorageResult<Vec<KseiFlowDelta>> {
        let Some(conn) = self.connect_ro()? else {
            return Ok(Vec::new());
        };
        let sym = normalize_idx_symbol(symbol);
        let mut stmt = conn.prepare(
            "SELECT symbol, code, date, avail_date, sector, foreign_pct, foreign_inst_pct,
                    local_inst_pct, local_retail_pct, foreign_d1m, foreign_d3m,
                    foreign_inst_d1m, local_retail_d1m, smart_vs_retail_d3m
             FROM (
               SELECT * FROM ksei_flow_deltas WHERE symbol = ?1 ORDER BY date DESC LIMIT ?2
             ) sub ORDER BY date ASC",
        )?;
        let rows = stmt
            .query_map(params![sym, months.clamp(1, 24) as i64], map_ksei_row)?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn latest_ksei_all(&self) -> StorageResult<HashMap<String, KseiFlowDelta>> {
        let Some(conn) = self.connect_ro()? else {
            return Ok(HashMap::new());
        };
        let mut stmt = conn.prepare(
            "SELECT symbol, code, date, avail_date, sector, foreign_pct, foreign_inst_pct,
                    local_inst_pct, local_retail_pct, foreign_d1m, foreign_d3m,
                    foreign_inst_d1m, local_retail_d1m, smart_vs_retail_d3m
             FROM (
               SELECT *, ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY date DESC) AS rn
               FROM ksei_flow_deltas
             ) sub
             WHERE rn = 1",
        )?;
        let mut map = HashMap::new();
        for row in stmt.query_map([], map_ksei_row)? {
            let r = row?;
            map.insert(r.symbol.clone(), r);
        }
        Ok(map)
    }

    pub fn screener_row(&self, symbol: &str) -> StorageResult<Option<ScreenerPitRow>> {
        let Some(conn) = self.connect_ro()? else {
            return Ok(None);
        };
        let sym = normalize_idx_symbol(symbol);
        let active_model: Option<String> = conn
            .query_row(
                "SELECT value FROM snapshot_meta WHERE key = 'active_research_model_id'",
                [],
                |r| r.get(0),
            )
            .optional()?
            .filter(|s: &String| !s.is_empty());
        conn.query_row(
            "SELECT s.symbol, s.market, s.in_idx500, s.sector, s.price_date, s.close_idr,
                    s.adv20_idr, s.ret_20d, s.ret_60d, s.period, s.avail_date, s.avail_source,
                    s.roe_ann, s.net_margin, s.debt_to_equity, s.rev_yoy, s.earn_yoy,
                    s.ocf_to_net_income, s.earnings_yield_pit, s.ey_quarantined,
                    s.foreign_d3m, s.smart_vs_retail_d3m, s.factor_rank_pct,
                    s.currency_switched, s.detected_currency, s.revenue_quarantined,
                    r.model_id, r.date, r.alpha_z, r.confidence_1_5, r.top_drivers
             FROM screener_pit_latest s
             LEFT JOIN research_oos_replay r
               ON r.model_id = ?1 AND r.ticker = s.symbol
              AND r.date = (
                  SELECT MAX(date) FROM research_oos_replay
                  WHERE model_id = ?1 AND ticker = s.symbol AND date <= s.price_date
              )
             WHERE s.symbol = ?2
             LIMIT 1",
            params![active_model, sym],
            map_screener_row,
        )
        .optional()
        .map_err(Into::into)
    }

    pub fn screener(
        &self,
        in_idx500: bool,
        min_adv20: f64,
        limit: usize,
    ) -> StorageResult<Vec<ScreenerPitRow>> {
        let Some(conn) = self.connect_ro()? else {
            return Ok(Vec::new());
        };
        let active_model: Option<String> = conn
            .query_row(
                "SELECT value FROM snapshot_meta WHERE key = 'active_research_model_id'",
                [],
                |r| r.get(0),
            )
            .optional()?
            .filter(|s: &String| !s.is_empty());

        let filter_idx = if in_idx500 { 1 } else { 0 };
        let mut stmt = conn.prepare(
            "SELECT s.symbol, s.market, s.in_idx500, s.sector, s.price_date, s.close_idr,
                    s.adv20_idr, s.ret_20d, s.ret_60d, s.period, s.avail_date, s.avail_source,
                    s.roe_ann, s.net_margin, s.debt_to_equity, s.rev_yoy, s.earn_yoy,
                    s.ocf_to_net_income, s.earnings_yield_pit, s.ey_quarantined,
                    s.foreign_d3m, s.smart_vs_retail_d3m, s.factor_rank_pct,
                    s.currency_switched, s.detected_currency, s.revenue_quarantined,
                    r.model_id, r.date, r.alpha_z, r.confidence_1_5, r.top_drivers
             FROM screener_pit_latest s
             LEFT JOIN research_oos_replay r
               ON r.model_id = ?1 AND r.ticker = s.symbol
              AND r.date = (
                  SELECT MAX(date) FROM research_oos_replay
                  WHERE model_id = ?1 AND ticker = s.symbol AND date <= s.price_date
              )
             WHERE (?2 = 0 OR s.in_idx500 = 1)
               AND COALESCE(s.adv20_idr, 0.0) >= ?3
             ORDER BY s.factor_rank_pct IS NULL ASC, s.factor_rank_pct DESC, s.symbol ASC
             LIMIT ?4",
        )?;
        let rows = stmt
            .query_map(
                params![active_model, filter_idx, min_adv20, limit.clamp(1, 1000) as i64],
                map_screener_row,
            )?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn macro_recent(&self, days: usize) -> StorageResult<Vec<MacroRegimeRow>> {
        let Some(conn) = self.connect_ro()? else {
            return Ok(Vec::new());
        };
        let mut stmt = conn.prepare(
            "SELECT date, avail_date, usdidr_mid, usdidr_ret_20d, eido_ret_20d,
                    eido_flow_pct_20d, idx_etf_flow_pct_20d, brent_ret_20d, gld_ret_20d,
                    pihps_trad_mom_21d, us_10y_2y_spread, regime_tag
             FROM (
               SELECT * FROM macro_regime_daily ORDER BY date DESC LIMIT ?1
             ) sub ORDER BY date ASC",
        )?;
        let rows = stmt
            .query_map(params![days.clamp(1, 756) as i64], |r| {
                Ok(MacroRegimeRow {
                    date: r.get(0)?,
                    avail_date: r.get(1)?,
                    usdidr_mid: r.get(2)?,
                    usdidr_ret_20d: r.get(3)?,
                    eido_ret_20d: r.get(4)?,
                    eido_flow_pct_20d: r.get(5)?,
                    idx_etf_flow_pct_20d: r.get(6)?,
                    brent_ret_20d: r.get(7)?,
                    gld_ret_20d: r.get(8)?,
                    pihps_trad_mom_21d: r.get(9)?,
                    us_10y_2y_spread: r.get(10)?,
                    regime_tag: r.get(11)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    fn resolve_research_model_id(&self, conn: &Connection, explicit: Option<&str>) -> StorageResult<Option<String>> {
        if let Some(id) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
            return Ok(Some(id.to_string()));
        }
        let has_meta: bool = conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='snapshot_meta')",
                [],
                |r| r.get(0),
            )
            .unwrap_or(false);
        if has_meta {
            let active: Option<String> = conn
                .query_row(
                    "SELECT value FROM snapshot_meta WHERE key = 'active_research_model_id'",
                    [],
                    |r| r.get(0),
                )
                .optional()?
                .filter(|s: &String| !s.trim().is_empty());
            if active.is_some() {
                return Ok(active);
            }
        }
        let has_replay: bool = conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='research_oos_replay')",
                [],
                |r| r.get(0),
            )
            .unwrap_or(false);
        if !has_replay {
            return Ok(None);
        }
        let latest: Option<String> = conn
            .query_row(
                "SELECT model_id FROM research_oos_replay ORDER BY date DESC LIMIT 1",
                [],
                |r| r.get(0),
            )
            .optional()?;
        Ok(latest)
    }

    pub fn research_for_ticker(&self, symbol: &str, limit: usize) -> StorageResult<Vec<ResearchSignalRow>> {
        let Some(conn) = self.connect_ro()? else {
            return Ok(Vec::new());
        };
        let has_table: bool = conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='research_oos_replay')",
                [],
                |r| r.get(0),
            )
            .unwrap_or(false);
        if !has_table {
            return Ok(Vec::new());
        }
        let Some(model_id) = self.resolve_research_model_id(&conn, None)? else {
            return Ok(Vec::new());
        };
        let sym = normalize_idx_symbol(symbol);
        let mut stmt = conn.prepare(
            "SELECT model_id, date, ticker, fold_id, p_loss, p_neutral, p_profit, alpha_z, confidence_1_5, top_drivers
             FROM (
               SELECT model_id, date, ticker, fold_id, p_loss, p_neutral, p_profit, alpha_z, confidence_1_5, top_drivers
               FROM research_oos_replay
               WHERE model_id = ?1 AND ticker = ?2
               ORDER BY date DESC
               LIMIT ?3
             ) sub
             ORDER BY date ASC",
        )?;
        let rows = stmt
            .query_map(params![model_id, sym, limit.clamp(1, 2000) as i64], |r| {
                Ok(ResearchSignalRow {
                    model_id: r.get(0)?,
                    date: r.get(1)?,
                    ticker: r.get(2)?,
                    fold_id: r.get(3)?,
                    p_loss: r.get(4)?,
                    p_neutral: r.get(5)?,
                    p_profit: r.get(6)?,
                    alpha_z: r.get(7)?,
                    confidence_1_5: r.get(8)?,
                    top_drivers: r.get(9)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn research_oos_rows(&self, model_id: Option<&str>) -> StorageResult<Vec<ResearchSignalRow>> {
        let Some(conn) = self.connect_ro()? else {
            return Ok(Vec::new());
        };
        let has_table: bool = conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='research_oos_replay')",
                [],
                |r| r.get(0),
            )
            .unwrap_or(false);
        if !has_table {
            return Ok(Vec::new());
        }
        let Some(resolved) = self.resolve_research_model_id(&conn, model_id)? else {
            return Ok(Vec::new());
        };
        let mut stmt = conn.prepare(
            "SELECT model_id, date, ticker, fold_id, p_loss, p_neutral, p_profit, alpha_z, confidence_1_5, top_drivers
             FROM research_oos_replay
             WHERE model_id = ?1
             ORDER BY date ASC, ticker ASC",
        )?;
        let rows = stmt
            .query_map(params![resolved], |r| {
                Ok(ResearchSignalRow {
                    model_id: r.get(0)?,
                    date: r.get(1)?,
                    ticker: r.get(2)?,
                    fold_id: r.get(3)?,
                    p_loss: r.get(4)?,
                    p_neutral: r.get(5)?,
                    p_profit: r.get(6)?,
                    alpha_z: r.get(7)?,
                    confidence_1_5: r.get(8)?,
                    top_drivers: r.get(9)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }
}

fn map_ksei_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<KseiFlowDelta> {
    Ok(KseiFlowDelta {
        symbol: r.get(0)?,
        code: r.get(1)?,
        date: r.get(2)?,
        avail_date: r.get(3)?,
        sector: r.get(4)?,
        foreign_pct: r.get(5)?,
        foreign_inst_pct: r.get(6)?,
        local_inst_pct: r.get(7)?,
        local_retail_pct: r.get(8)?,
        foreign_d1m: r.get(9)?,
        foreign_d3m: r.get(10)?,
        foreign_inst_d1m: r.get(11)?,
        local_retail_d1m: r.get(12)?,
        smart_vs_retail_d3m: r.get(13)?,
    })
}

fn map_screener_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<ScreenerPitRow> {
    Ok(ScreenerPitRow {
        symbol: r.get(0)?,
        market: r.get(1)?,
        in_idx500: r.get::<_, i64>(2)? != 0,
        sector: r.get(3)?,
        price_date: r.get(4)?,
        close_idr: r.get(5)?,
        adv20_idr: r.get(6)?,
        ret_20d: r.get(7)?,
        ret_60d: r.get(8)?,
        period: r.get(9)?,
        avail_date: r.get(10)?,
        avail_source: r.get(11)?,
        roe_ann: r.get(12)?,
        net_margin: r.get(13)?,
        debt_to_equity: r.get(14)?,
        rev_yoy: r.get(15)?,
        earn_yoy: r.get(16)?,
        ocf_to_net_income: r.get(17)?,
        earnings_yield_pit: r.get(18)?,
        ey_quarantined: r.get::<_, i64>(19)? != 0,
        foreign_d3m: r.get(20)?,
        smart_vs_retail_d3m: r.get(21)?,
        factor_rank_pct: r.get(22)?,
        currency_switched: r.get::<_, i64>(23)? != 0,
        detected_currency: r.get(24)?,
        revenue_quarantined: r.get::<_, i64>(25)? != 0,
        research_model_id: r.get(26)?,
        research_date: r.get(27)?,
        alpha_z: r.get(28)?,
        confidence_1_5: r.get(29)?,
        top_drivers: r.get(30)?,
    })
}

pub fn normalize_idx_symbol(symbol: &str) -> String {
    let s = symbol.trim().to_uppercase();
    if s.ends_with(".JK") || s.starts_with('^') {
        s
    } else {
        format!("{s}.JK")
    }
}
