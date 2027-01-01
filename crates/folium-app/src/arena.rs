use std::collections::{BTreeSet, HashMap};

use folium_backtest::{
    load_oos_parquet, replay_oos_predictions, run_momentum_backtest, ArenaEntry, BacktestConfig,
    BacktestReport, OosPredRow,
};
use folium_domain::{ModelTrack, ModelVersion, OhlcvBar};

use crate::{AppError, AppResult, BacktestRequest, FoliumApp};

const DEFAULT_OOS_THRESHOLD: f64 = 0.55;
const V2_OOS_THRESHOLD: f64 = 0.65;

fn resolve_oos_threshold(rows: &[OosPredRow], explicit: Option<f64>) -> f64 {
    if let Some(t) = explicit {
        return t;
    }
    if rows.iter().any(|r| r.meta_confidence.is_some()) {
        V2_OOS_THRESHOLD
    } else {
        DEFAULT_OOS_THRESHOLD
    }
}

impl FoliumApp {
    fn prod_oos_parquet_path(&self, model_id: &str) -> Option<std::path::PathBuf> {
        let model = self.state.get_model(model_id).ok().flatten()?;
        if model.track != ModelTrack::Production {
            return None;
        }
        let primary = self
            .config
            .artifacts_dir
            .join(&model.bundle_dir)
            .join("oos_predictions.parquet");
        if primary.is_file() {
            return Some(primary);
        }
        let fallback = self
            .config
            .artifacts_dir
            .join("models")
            .join(model_id)
            .join("oos_predictions.parquet");
        if fallback.is_file() {
            Some(fallback)
        } else {
            None
        }
    }

    pub fn run_backtest(&self, cfg: &BacktestConfig) -> AppResult<BacktestReport> {
        let tickers = self.market.get_available_tickers().unwrap_or_default();
        let mut panels = Vec::new();
        for tk in tickers.into_iter().take(25) {
            if let Ok(bars) = self.market.load_ohlcv(&tk, Some(600)) {
                if bars.len() > cfg.momentum_window + 5 {
                    panels.push((tk, bars));
                }
            }
        }
        Ok(run_momentum_backtest(&panels, cfg))
    }

    pub fn run_backtest_mode(&self, req: &BacktestRequest) -> AppResult<BacktestReport> {
        let mode = req
            .mode
            .as_deref()
            .unwrap_or("momentum")
            .trim()
            .to_lowercase();
        if mode.is_empty() || mode == "momentum" {
            return self.run_backtest(&req.config);
        }
        if mode == "oos_replay" || mode == "oos" {
            let (oos_rows, strategy_name) = if let Some(explicit_id) = req
                .model_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                if let Some(parquet_path) = self.prod_oos_parquet_path(explicit_id) {
                    let rows = load_oos_parquet(&parquet_path).map_err(|e| {
                        AppError::Rejected(format!("failed to load OOS parquet: {e}"))
                    })?;
                    (rows, explicit_id.to_string())
                } else {
                    let snap_rows = self.snapshot.research_oos_rows(Some(explicit_id))?;
                    if !snap_rows.is_empty() {
                        let name = snap_rows[0].model_id.clone();
                        let mapped: Vec<OosPredRow> = snap_rows
                            .into_iter()
                            .map(|r| OosPredRow {
                                date: r.date,
                                ticker: r.ticker,
                                fold_id: r.fold_id,
                                p_loss: r.p_loss,
                                p_neutral: r.p_neutral,
                                p_profit: r.p_profit,
                                alpha_z: r.alpha_z,
                                meta_confidence: None,
                                uncertainty: None,
                            })
                            .collect();
                        (mapped, name)
                    } else {
                        let legacy = self
                            .config
                            .artifacts_dir
                            .join("models")
                            .join(explicit_id)
                            .join("oos_predictions.parquet");
                        if legacy.is_file() {
                            let rows = load_oos_parquet(&legacy).map_err(|e| {
                                AppError::Rejected(format!("failed to load OOS parquet: {e}"))
                            })?;
                            (rows, explicit_id.to_string())
                        } else {
                            (Vec::new(), explicit_id.to_string())
                        }
                    }
                }
            } else {
                let active_prod = self.state.get_active_production_model().ok().flatten();
                let active_parquet = active_prod
                    .as_ref()
                    .and_then(|m| self.prod_oos_parquet_path(&m.version_id).map(|p| (m, p)));
                if let Some((m, parquet_path)) = active_parquet {
                    let rows = load_oos_parquet(&parquet_path).map_err(|e| {
                        AppError::Rejected(format!("failed to load OOS parquet: {e}"))
                    })?;
                    (rows, m.version_id.clone())
                } else {
                    let snap_rows = self.snapshot.research_oos_rows(None)?;
                    if !snap_rows.is_empty() {
                        let name = snap_rows[0].model_id.clone();
                        let mapped: Vec<OosPredRow> = snap_rows
                            .into_iter()
                            .map(|r| OosPredRow {
                                date: r.date,
                                ticker: r.ticker,
                                fold_id: r.fold_id,
                                p_loss: r.p_loss,
                                p_neutral: r.p_neutral,
                                p_profit: r.p_profit,
                                alpha_z: r.alpha_z,
                                meta_confidence: None,
                                uncertainty: None,
                            })
                            .collect();
                        (mapped, name)
                    } else {
                        let fallback_id = active_prod
                            .map(|m| m.version_id)
                            .unwrap_or_else(|| "xgboost_v001".to_string());
                        let legacy = self
                            .config
                            .artifacts_dir
                            .join("models")
                            .join(&fallback_id)
                            .join("oos_predictions.parquet");
                        if legacy.is_file() {
                            let rows = load_oos_parquet(&legacy).map_err(|e| {
                                AppError::Rejected(format!("failed to load OOS parquet: {e}"))
                            })?;
                            (rows, fallback_id)
                        } else {
                            (Vec::new(), fallback_id)
                        }
                    }
                }
            };

            let threshold = resolve_oos_threshold(&oos_rows, req.threshold);
            let bars_by_ticker = self.load_bars_for_oos(&oos_rows);
            let mut rep =
                replay_oos_predictions(&bars_by_ticker, &oos_rows, &req.config, threshold);
            rep.strategy = strategy_name;
            return Ok(rep);
        }

        Err(AppError::Rejected(format!("unknown backtest mode: {mode}")))
    }

    fn load_bars_for_oos(&self, oos_rows: &[OosPredRow]) -> HashMap<String, Vec<OhlcvBar>> {
        let tickers: BTreeSet<&str> = oos_rows.iter().map(|r| r.ticker.as_str()).collect();
        if tickers.len() > 25 {
            if let Ok(all) = self.market.load_all_ohlcv() {
                return all
                    .into_iter()
                    .filter(|(tk, bars)| tickers.contains(tk.as_str()) && !bars.is_empty())
                    .collect();
            }
        }
        let mut bars_by_ticker = HashMap::new();
        for tk in tickers {
            if let Ok(bars) = self.market.load_ohlcv(tk, None) {
                if !bars.is_empty() {
                    bars_by_ticker.insert(tk.to_string(), bars);
                }
            }
        }
        bars_by_ticker
    }

    pub fn run_arena(&self) -> AppResult<Vec<ArenaEntry>> {
        let _sf = self.arena_lock.lock().unwrap_or_else(|e| e.into_inner());
        let max_date = self
            .market
            .date_range()
            .ok()
            .and_then(|(_, max)| max)
            .unwrap_or_default();
        let all_models = self.state.list_models().unwrap_or_default();
        let mut model_sig: Vec<String> = all_models
            .iter()
            .map(|m| format!("{}:{}:{}", m.version_id, m.stage, m.manifest_sha256))
            .collect();
        model_sig.sort();
        let meta = self.snapshot_meta()?;
        let res_id = meta
            .active_research_model_id
            .clone()
            .unwrap_or_else(|| "idx_multimodal_lgbm_v1".to_string());
        let cache_key = format!("{max_date}|{}|{res_id}", model_sig.join(","));

        if let Ok(guard) = self.arena_cache.lock() {
            if let Some((k, cached)) = guard.as_ref() {
                if *k == cache_key {
                    return Ok(cached.clone());
                }
            }
        }

        let cfg = BacktestConfig {
            n_trials: all_models.len().max(1),
            ..BacktestConfig::default()
        };
        let mut entries = Vec::new();
        let all_bars = self.market.load_all_ohlcv().unwrap_or_default();

        // 1. Momentum baseline (first 25 sorted tickers, last 600 bars each)
        let mut sorted_tks: Vec<&String> = all_bars.keys().collect();
        sorted_tks.sort();
        let mut panels = Vec::new();
        for tk in sorted_tks.into_iter().take(25) {
            if let Some(bars) = all_bars.get(tk) {
                let start = bars.len().saturating_sub(600);
                let slice = &bars[start..];
                if slice.len() > cfg.momentum_window + 5 {
                    panels.push((tk.clone(), slice.to_vec()));
                }
            }
        }
        let mom = run_momentum_backtest(&panels, &cfg);
        entries.push(report_to_arena_entry(
            "momentum_20d",
            "Momentum 20D",
            "baseline",
            true,
            &mom,
            "20-bar causal price momentum over top 25 tickers",
        ));

        // 2. Dynamically discover registered production models, with legacy fallback entries
        let mut prod_candidates: Vec<(String, String, std::path::PathBuf)> = Vec::new();
        let mut seen_ids: Vec<String> = Vec::new();
        let mut reg_prod: Vec<ModelVersion> = all_models
            .into_iter()
            .filter(|m| m.track == ModelTrack::Production)
            .collect();
        reg_prod.sort_by(|a, b| a.version_id.cmp(&b.version_id));
        for m in reg_prod {
            let primary = self
                .config
                .artifacts_dir
                .join(&m.bundle_dir)
                .join("oos_predictions.parquet");
            let p = if primary.is_file() {
                primary
            } else {
                self.config
                    .artifacts_dir
                    .join("models")
                    .join(&m.version_id)
                    .join("oos_predictions.parquet")
            };
            let label = format!("{} (Prod)", Self::humanize_model_label(&m.version_id));
            seen_ids.push(m.version_id.clone());
            prod_candidates.push((m.version_id, label, p));
        }
        for (id, label) in [
            ("xgboost_v001", "XGBoost v001 (Prod)"),
            ("lightgbm_v001", "LightGBM v001 (Prod)"),
        ] {
            if !seen_ids.iter().any(|s| s == id) {
                prod_candidates.push((
                    id.to_string(),
                    label.to_string(),
                    self.config
                        .artifacts_dir
                        .join("models")
                        .join(id)
                        .join("oos_predictions.parquet"),
                ));
            }
        }
        for (id, label, p) in prod_candidates {
            if p.is_file() {
                match load_oos_parquet(&p) {
                    Ok(rows) if !rows.is_empty() => {
                        let threshold = resolve_oos_threshold(&rows, None);
                        let rep = replay_oos_predictions(&all_bars, &rows, &cfg, threshold);
                        entries.push(report_to_arena_entry(
                            &id,
                            &label,
                            "production",
                            true,
                            &rep,
                            &format!("OOS replay ({} predictions)", rows.len()),
                        ));
                    }
                    Ok(_) => entries.push(unavailable_arena_entry(
                        &id,
                        &label,
                        "production",
                        "oos_predictions.parquet has 0 rows",
                    )),
                    Err(e) => entries.push(unavailable_arena_entry(
                        &id,
                        &label,
                        "production",
                        &format!("Failed to read OOS parquet: {e}"),
                    )),
                }
            } else {
                entries.push(unavailable_arena_entry(
                    &id,
                    &label,
                    "production",
                    &format!("Artifact not found: {}", p.display()),
                ));
            }
        }

        // 3. Research model from snapshot
        let res_label = if res_id == "idx_multimodal_lgbm_v1" {
            "IDX Multimodal LGBM (Research)".to_string()
        } else {
            format!("{res_id} (Research)")
        };
        let res_rows = self.snapshot.research_oos_rows(Some(&res_id))?;
        if res_rows.is_empty() {
            entries.push(unavailable_arena_entry(
                &res_id,
                &res_label,
                "research",
                "No research_oos_replay rows in folium_snapshot.db",
            ));
        } else {
            let mapped: Vec<OosPredRow> = res_rows
                .into_iter()
                .map(|r| OosPredRow {
                    date: r.date,
                    ticker: r.ticker,
                    fold_id: r.fold_id,
                    p_loss: r.p_loss,
                    p_neutral: r.p_neutral,
                    p_profit: r.p_profit,
                    alpha_z: r.alpha_z,
                    meta_confidence: None,
                    uncertainty: None,
                })
                .collect();
            let threshold = resolve_oos_threshold(&mapped, None);
            let rep = replay_oos_predictions(&all_bars, &mapped, &cfg, threshold);
            entries.push(report_to_arena_entry(
                &res_id,
                &res_label,
                "research",
                true,
                &rep,
                &format!("Snapshot research replay ({} rows)", mapped.len()),
            ));
        }

        if let Ok(mut guard) = self.arena_cache.lock() {
            *guard = Some((cache_key, entries.clone()));
        }

        Ok(entries)
    }

    fn humanize_model_label(version_id: &str) -> String {
    let mut parts = version_id.split('_');
    let Some(first) = parts.next() else {
        return version_id.to_string();
    };
    let head = match first {
        "xgboost" => "XGBoost".to_string(),
        "lightgbm" => "LightGBM".to_string(),
        "neural" => "Neural".to_string(),
        "ensemble" => "Ensemble".to_string(),
        "autoencoder" => "Autoencoder".to_string(),
        other => {
            let mut ch = other.chars();
            match ch.next() {
                Some(c) => c.to_uppercase().collect::<String>() + ch.as_str(),
                None => String::new(),
            }
        }
    };
    let rest: Vec<&str> = parts.collect();
    if rest.is_empty() {
        head
    } else {
        format!("{head} {}", rest.join(" "))
    }
}
}

fn report_to_arena_entry(
    strategy_id: &str,
    label: &str,
    track: &str,
    available: bool,
    rep: &BacktestReport,
    notes: &str,
) -> ArenaEntry {
    ArenaEntry {
        strategy_id: strategy_id.to_string(),
        label: label.to_string(),
        track: track.to_string(),
        available,
        total_return_pct: rep.metrics.total_return_pct,
        cagr_pct: rep.metrics.cagr_pct,
        sharpe: rep.metrics.sharpe_ratio,
        sortino: rep.metrics.sortino_ratio,
        max_drawdown_pct: rep.metrics.max_drawdown_pct,
        win_rate: rep.metrics.win_rate_pct,
        profit_factor: rep.metrics.profit_factor.unwrap_or(0.0),
        n_trades: rep.metrics.n_trades,
        folds: rep.folds.clone(),
        notes: notes.to_string(),
        ulcer_index: rep.metrics.ulcer_index,
        deflated_sharpe: rep.metrics.deflated_sharpe,
    }
}

fn unavailable_arena_entry(
    strategy_id: &str,
    label: &str,
    track: &str,
    notes: &str,
) -> ArenaEntry {
    ArenaEntry {
        strategy_id: strategy_id.to_string(),
        label: label.to_string(),
        track: track.to_string(),
        available: false,
        total_return_pct: 0.0,
        cagr_pct: 0.0,
        sharpe: 0.0,
        sortino: 0.0,
        max_drawdown_pct: 0.0,
        win_rate: 0.0,
        profit_factor: 0.0,
        n_trades: 0,
        folds: Vec::new(),
        notes: notes.to_string(),
        ulcer_index: 0.0,
        deflated_sharpe: 0.0,
    }
}
