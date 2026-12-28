# Folium Wave 1 ML Dataset Packs & Snapshot Bridge Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the 3 remaining data defects in `data/eulerpool/clean_parquet/`, package 3 zero-leakage dual-compatible Local/Kaggle EDA dataset packs (`~400 MB`), ship canonical `targets.py` + atomic `<5 MB` `data/folium_snapshot.db`, and verify end-to-end readiness offline.

**Architecture:** Re-use `scripts/build_clean_folium_datasets.py` as the single PIT cleaning stage (3 targeted fixes + 3 new assertions -> `33/33` PASS). Build a shared pure-Polars `ml_lab/src/ml_lab/packs/targets.py` helper copied (SHA-256 verified) into every pack emitted by `scripts/build_ml_packs.py`. Build an offline `scripts/build_folium_snapshot.py` materializing the 5-table read-only SQLite rollup (`data/folium_snapshot.db < 5 MB`) via write-temp + `integrity_check` + `fsync` + `os.replace`. Rust `folium-server` endpoints, `403` enforcement, and TUI/Svelte UI remain deferred until the companion Rust spec is approved.

**Tech Stack:** Python `>=3.11` (`./venv/bin/python`), `polars`, `pyarrow`, `sqlite3`, `pytest 9.1.1`

**Spec:** [`docs/superpowers/specs/2026-12-28-folium-ml-packs-and-value-features-design.md`](../specs/2026-12-28-folium-ml-packs-and-value-features-design.md)

## Global Constraints

- Data cutoff is `2026-12-28` (`AUDIT_CUTOFF_DATE`); zero rows with `date > 2026-12-28`, `avail_date > 2026-12-28`, or `period` ending in `'e'`/`'E'` may enter any clean table or pack.
- `valuation_history` is banned across all packs (including future Pack 4).
- All pack tables use ZSTD compression level `6`, `float32` for numeric float columns, `pl.Date` for dates, and `pl.String` for identifiers.
- Each pack must stay `< 5 GB` on disk (`~390–430 MB` combined for Wave 1 Packs 1–3).
- `data/folium_snapshot.db` must stay strictly `< 5,242,880` bytes (`5 MB`), built atomically (`tmp` -> `PRAGMA integrity_check` -> `fsync` -> `os.replace`), leaving `data/ihsg_trading.db` and `data/folium_state.db` untouched.
- `.gitignore` must exclude `data/eulerpool/` (already ignored) and `data/folium_snapshot.db*` (added in Task 4); never stage `artifacts/registry.db`, `pembenahan.md`, `.env`, or the paused Rust spec.
- Every IDX `DATA_CARD.md` and `snapshot_meta` row must carry the explicit IDX survivorship-bias disclosure (887 active IDX issuers, no delisted IDX cohort).
- All local build/test commands run sandboxed (`BypassSandbox: false`); zero network calls or Eulerpool API calls.

## Review Focus

1. Same-bar TP+SL both-hit and truncated tail (`< horizon` bars remaining) in `targets.py` -> resolves conservatively to `0 (LOSS)` and excludes incomplete tail rows (pinned in Task 2: `test_tbl_same_bar_both_hit_is_loss_and_tail_excluded`).
2. Non-UTC / duplicate sub-daily timestamps and numeric-suffixed alias collisions (`BLOCK_15752`, `BNB_38210`) in `crypto_top50_daily.parquet` -> deduplicates identical price arrays and collapses to last UTC observation per `(symbol, date)` (pinned in Task 3: `test_crypto_top50_dedup_and_utc_close`).
3. Future projection rows (`GDPPOT`, `NROU` through `2036`) in `fred_obs` and `2026-11` `+35d` overflow in `us_sp500_insider_sentiment` -> stripped so the Hard Pre-Upload Gate never sees `date > 2026-12-28` or `avail_date > 2026-12-28` (pinned in Task 3: `test_pre_upload_gate_rejects_future_and_valuation_history`).
4. Corrupt IDX `earnings_yield_pit` outliers (e.g., `SMMT.JK` `~1.94e6`) and omitted `--research-bundle` -> quarantines `|ey| > 2.0` (`ey_quarantined = 1`, `earnings_yield_pit = NULL`) and builds cleanly with empty `research_oos_replay` (pinned in Task 4: `test_snapshot_quarantines_ey_and_handles_no_bundle`).
5. Partial/interrupted snapshot rebuild or rejected `track != "research"` manifest -> failed build leaves prior valid `folium_snapshot.db` untouched, and non-research manifest raises `ValueError` (pinned in Task 4: `test_snapshot_atomic_on_error_and_rejects_non_research`).

---

### Task 1: Fix 3 Pre-Upload Data Defects & Re-Audit Clean Parquets

**Files:**
- Modify: `scripts/build_clean_folium_datasets.py` (`build_us_candles`, `build_idx_ksei_pit`, `build_commodities`, `verify_and_audit`)
- Test: `tests/test_clean_dataset_fixes.py`

**Interfaces:**
- Consumes: raw dumps under `data/eulerpool/raw/{us_top,sp500_exited,idx500,idx_rest,macro}`
- Produces:
  - Fixed `build_us_candles()` filtering `currency == "USD"` (retaining 960 USD symbols)
  - Fixed `build_idx_ksei_pit()` whitelisting `currency == "IDR"` (normalizing `"IDR"`, `"INDR"`, `""`, `"KOPI"` -> `"IDR"`)
  - Fixed `build_commodities()` with per-row `gap_days`, `row_freq` (`"daily"` if `gap_days <= 4` else `"low_freq"`), per-row `avail_date` (`+1d` daily / `+35d` low_freq), `log_ret_1p` (only across consecutive `"daily"` bars with `gap_days <= 4`), and `log_ret_obs`
  - 3 new hard assertions in `verify_and_audit`: `us_sp500_candles_clean.parquet:usd_only`, `commodities_clean.parquet:no_cross_cadence_ret`, `idx_ksei_pit.parquet:idr_only` (`33/33` total)

- [ ] **Step 1: Write failing unit tests in `tests/test_clean_dataset_fixes.py`**

```python
import datetime as dt
import polars as pl
from scripts import build_clean_folium_datasets as bcfd

def test_us_candles_filter_usd_only(tmp_path, monkeypatch):
    # Write 1 USD ticker and 1 EUR ticker into mock sp500_exited/candles + call build_us_candles()
    # Assert output has only currency == "USD" rows and 0 non-USD/null symbols.
    ...

def test_ksei_normalizes_indr_and_kopi_to_idr(tmp_path, monkeypatch):
    # Write mock ksei_investor_types + ksei_securities with currency "INDR" and "KOPI"
    # Assert output idx_ksei_pit.parquet has unique currency == ["IDR"].
    ...

def test_commodities_per_row_cadence_lag_and_returns(tmp_path, monkeypatch):
    # Mock series: monthly 2024 (gap 30d), weekly 2025 (gap 7d), daily 2026 (gap 1d, 3d weekend, 4d holiday)
    # Assert gap_days <= 4 -> row_freq == "daily" and avail_date == date + 1d;
    # gap_days > 4 (including gap_days == 7) -> row_freq == "low_freq" and avail_date == date + 35d;
    # log_ret_1p is null on all rows with gap_days > 4 or first row, non-null on consecutive daily bars.
    ...
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `./venv/bin/python -m pytest tests/test_clean_dataset_fixes.py -v`
Expected: FAIL (EUR ticker retained, `"KOPI"` retained, `gap_days == 7` labeled `"daily"` and `log_ret_1p` populated across monthly/weekly gaps).

- [ ] **Step 3: Implement the 3 fixes + 3 assertions in `scripts/build_clean_folium_datasets.py`**

  - In `build_us_candles()`: filter `raw_df` to `pl.col("currency") == "USD"` before `_clean_candles_df` (preserving overlaps via universe tags); verify `null_count` of currency is 0.
  - In `build_idx_ksei_pit()`: map `raw_cur in {"IDR", "INDR", "", "KOPI"}` to `"IDR"`, else drop (or raise if unexpected foreign currency — raise `ValueError` after logging if any unknown non-empty currency appears in IDX KSEI).
  - In `build_commodities()`: sort ascending per symbol, compute per-row `gap_days = (dt - prev_dt).days` (for row 0 use next row's gap if available, else `30`), set `row_freq = "daily"` if `gap_days <= 4` else `"low_freq"`, `avail_date = dt + timedelta(days=1 if row_freq == "daily" else 35)`, `log_ret_obs = ln(px / prev_px)` (always for `i > 0`), and `log_ret_1p = ln(px / prev_px)` **only** when `row_freq == "daily"` and `prev_row_freq == "daily"` and `gap_days <= 4`.
  - In `verify_and_audit()`: add `us_sp500_candles_clean.parquet:usd_only` (`currency != "USD"` or null == 0), `commodities_clean.parquet:no_cross_cadence_ret` (`log_ret_1p.is_not_null() & (gap_days > 4)` == 0), and `idx_ksei_pit.parquet:idr_only` (`currency != "IDR"` or null == 0).

- [ ] **Step 4: Run unit tests to verify they pass**

Run: `./venv/bin/python -m pytest tests/test_clean_dataset_fixes.py -v`
Expected: `3 passed`.

- [ ] **Step 5: Re-run full clean dataset build & verify `33/33` audit assertions**

Run: `./venv/bin/python scripts/build_clean_folium_datasets.py`
Expected: exit `0`, `[clean] DONE | assertions=33 passed=True`, `us_sp500_candles_clean.parquet` reports `symbols == 960`, `sp500_exited_symbols == 374` (exact verified count).

- [ ] **Step 6: Commit code & tests by path**

```bash
git add -- scripts/build_clean_folium_datasets.py tests/test_clean_dataset_fixes.py
git commit -m "fix(data): drop non-USD US collisions, fix KSEI currency and commodity cadence" -- scripts/build_clean_folium_datasets.py tests/test_clean_dataset_fixes.py
```

---

### Task 2: Canonical Zero-Leakage Target & Purged Embargo Helper

**Files:**
- Create: `ml_lab/src/ml_lab/__init__.py`
- Create: `ml_lab/src/ml_lab/packs/__init__.py`
- Create: `ml_lab/src/ml_lab/packs/targets.py`
- Test: `tests/test_ml_packs_targets.py`

**Interfaces:**
- Consumes: adjusted OHLCV Polars DataFrames (`symbol`, `date`, `high_adj`, `low_adj`, `close_adj`) and optional `benchmark_df` (`date`, `bench_ret`)
- Produces (canonical module copied verbatim into each pack by Task 3):
  - `make_tbl_targets(candles_df: pl.DataFrame, horizon: int = 21, pt_mult: float = 1.5, sl_mult: float = 1.5, atr_window: int = 20, benchmark_df: pl.DataFrame | None = None) -> pl.DataFrame` returning `(entry_date, symbol, label, ret_at_touch, label_end_date)` with `label ∈ {0, 1, 2}` (`0=LOSS, 1=NEUTRAL, 2=PROFIT`)
  - `make_excess_rank_targets(candles_df: pl.DataFrame, benchmark_df: pl.DataFrame, horizon: int = 21, n_quantiles: int = 5) -> pl.DataFrame` returning `(entry_date, symbol, excess_ret, rank_pct, quantile, label_end_date)`
  - `purge_train_mask(entry_dates: Sequence[Any], label_end_dates: Sequence[Any], test_start_date: Any, test_end_date: Any, embargo_steps: int = 21, unique_index: Sequence[Any] | None = None) -> list[bool]`

- [ ] **Step 1: Write failing tests in `tests/test_ml_packs_targets.py`**

Tests to include:
- `test_tbl_day1_tp_not_overridden_by_later_both_hit`: Day-1 hits TP, Day-2 hits both TP & SL -> asserts `label == 2` and `label_end_date == day1`.
- `test_tbl_same_bar_both_hit_is_loss_and_tail_excluded`: Day-1 hits both TP & SL -> asserts `label == 0`; last `horizon` bars (plus initial `atr_window` warmup) are absent from output; every output row satisfies `entry_date < label_end_date`.
- `test_tbl_with_benchmark_subtracts_excess_return`: passing `benchmark_df` with positive benchmark drift flips a borderline raw TP bar to `NEUTRAL`/`LOSS` on excess basis.
- `test_excess_rank_targets_quantiles_and_end_date`: 5 symbols on same date produce `quantile ∈ {0..4}` (or `{1..5}` documented consistently — use `0..n_quantiles-1` explicitly in docstring and test), monotonic with `excess_ret`, and `entry_date < label_end_date`.
- `test_purge_train_mask_trading_days_and_hourly_embargo`: verifies overlapping `label_end_date >= test_start_date` samples are `False`, exactly `embargo_steps` unique sorted bars after `test_end_date` are `False` (skipping weekends cleanly), and `embargo_steps=24` works identically on hourly `datetime` timestamps.

- [ ] **Step 2: Run tests to verify they fail**

Run: `./venv/bin/python -m pytest tests/test_ml_packs_targets.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ml_lab'`.

- [ ] **Step 3: Create `ml_lab/src/ml_lab/__init__.py`, `ml_lab/src/ml_lab/packs/__init__.py`, and `ml_lab/src/ml_lab/packs/targets.py`**

Implementation details pinned by spec:
- Compute SMA `ATR` (`atr_window`, normalized by `close_adj` -> `vol_t = atr / close_adj`) strictly from bars `<= entry_date` on `high_adj`/`low_adj`/`close_adj`.
- For `make_tbl_targets`, scan `[t+1 .. t+horizon]` chronologically per `symbol`; if `benchmark_df` provided, subtract cumulative benchmark return from bar high/low/close returns relative to `close_adj[t]`. Check both-hit first -> `0 (LOSS)`; else TP -> `2 (PROFIT)`; else SL -> `0 (LOSS)`; if no barrier hit -> `1 (NEUTRAL)` at `t+horizon`. Drop rows lacking full `atr_window` warmup or full `horizon` forward bars.
- In `purge_train_mask`, if `unique_index` is `None`, build `sorted(set(entry_dates) | set(label_end_dates))`; find `test_end_pos` via bisect and embargo the next `embargo_steps` positions after `test_end_date`. Keep only rows where `label_end_date < test_start_date` OR (`entry_date > embargo_cutoff`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `PYTHONPATH=ml_lab/src ./venv/bin/python -m pytest tests/test_ml_packs_targets.py -v`
Expected: `5 passed`.

- [ ] **Step 5: Commit by path**

```bash
git add -- ml_lab/src/ml_lab/__init__.py ml_lab/src/ml_lab/packs/__init__.py ml_lab/src/ml_lab/packs/targets.py tests/test_ml_packs_targets.py
git commit -m "feat(ml): add canonical zero-leakage targets and purged embargo helper" -- ml_lab/src/ml_lab/__init__.py ml_lab/src/ml_lab/packs/__init__.py ml_lab/src/ml_lab/packs/targets.py tests/test_ml_packs_targets.py
```

---

### Task 3: Wave 1 Topic Pack Builder, EDA Starters & Hard Pre-Upload Gate

**Files:**
- Create: `scripts/build_ml_packs.py`
- Test: `tests/test_build_ml_packs.py`

**Interfaces:**
- Consumes: `data/eulerpool/clean_parquet/*.parquet`, `audit_report.json`, `data/eulerpool/parquet/{us_sp500_insider_sentiment,sp500_membership_history,us_ipo_listings}.parquet`, `data/eulerpool/parquet/shards/shard_macro_etf_fx__{fx_hourly,fred_obs,ecb_obs}/`, `data/eulerpool/parquet/shards/shard_news_msci_energy__{crypto_quotes,jkp_factor_returns,macro_vintages}/`, and `ml_lab/src/ml_lab/packs/targets.py`
- Produces:
  - `build_crypto_top50_daily(crypto_quotes_dir: pathlib.Path, fx_hourly_dir: pathlib.Path) -> pl.DataFrame`
  - `build_macro_obs_core(obs_dir: pathlib.Path, series_lag_map: dict[str, int], cutoff: date) -> pl.DataFrame`
  - `validate_pre_upload_gate(pack_dir: pathlib.Path, audit_path: pathlib.Path, canonical_targets_path: pathlib.Path, max_bytes: int = 5 * 1024**3) -> dict[str, Any]`
  - `build_all_packs(out_root: pathlib.Path = ...) -> dict[str, Any]` emitting `folium-idx-alpha`, `folium-us-sp500-survfree`, `folium-cross-asset-macro-fx` with `dataset-metadata.json`, `DATA_CARD.md`, `quality_summary.json`, `targets.py`, `eda_starter.py`, and `tables/*.parquet` (`float32`, ZSTD level `6`)

- [ ] **Step 1: Write failing tests in `tests/test_build_ml_packs.py`**

Tests to include:
- `test_crypto_top50_dedup_and_utc_close`: synthetic quotes containing `BLOCK` + duplicate `BLOCK_15752` (identical prices), `BNB` + `BNB_38210`, inactive old token (`max_date < 2026-12-01`), sub-daily timestamps (`00:00Z` and `23:00Z`), and `fx_hourly` `BTCUSD`/`ETHUSD` -> asserts 0 duplicate alias suffixes, 0 identical series fingerprints, 1 row per `(symbol, date)` equal to the latest UTC timestamp, and `BTCUSD`/`ETHUSD` present with `source == "fx_hourly"`.
- `test_pre_upload_gate_rejects_future_and_valuation_history`: asserts `validate_pre_upload_gate` raises `ValueError` for (a) a `*valuation_history*.parquet` file, (b) a row with `date > 2026-12-28` (e.g., `GDPPOT` `2036-10-01`) or `avail_date > 2026-12-28` (e.g., `2026-11` insider sentiment `+35d`), (c) a `period` ending in `'e'`, (d) mismatched `targets.py` SHA-256, and (e) missing fix assertions in `audit_report.json`.
- `test_cast_float32_preserves_dates_and_strings`: asserts float64 numeric columns become `Float32` while `Date`, `String`, and `Boolean` columns stay untouched.

- [ ] **Step 2: Run tests to verify they fail**

Run: `./venv/bin/python -m pytest tests/test_build_ml_packs.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.build_ml_packs'`.

- [ ] **Step 3: Implement `scripts/build_ml_packs.py`**

Pin exact Spec §6.1–§6.4 contents:
- Curated `FRED_CORE_LAGS`:
  - Daily `+1d`: `DGS10, DGS2, DGS3MO, T10Y2Y, DFF, DFEDTARU, VIXCLS, BAA10Y, BAMLH0A0HYM2, DTWEXBGS, DFII10, T10YIE, T5YIE, T5YIFR, DCOILBRENTEU, DCOILWTICO, DHHNGSP, DEXCHUS, DEXJPUS, DEXUSEU, RRPONTSYD`
  - Weekly `+7d`: `NFCI, STLFSI4, WALCL`
  - Monthly `+45d`: `FEDFUNDS, CPIAUCSL, INDPRO, PCOPPUSDM, PALLFNFINDEXM`
  - Quarterly `+120d`: `GDPC1`
  - Explicitly exclude `GDPPOT`, `NROU`, and filter `date <= 2026-12-28` and `avail_date <= 2026-12-28`.
- Curated `ECB_CORE_LAGS`: daily `+1d` for `EXR/D.{IDR,USD,CNY,SGD,JPY}.EUR.SP00.A` and `FM/B.U2.EUR.4F.KR.DFR.LEV`; monthly `+35d` for Euro 10Y yield (matched by substring `U2_10Y.YLD` or `10Y.YLD`).
- `us_insider_sentiment.parquet`: derive `month_end`, `avail_date = month_end + 35d`, drop rows with `avail_date > 2026-12-28`.
- `jkp_factor_returns.parquet`: assign `avail_date = date + 45d` (all `<= 2025-02-14`), keeping `idn` + `usa`.
- `folium-idx-alpha` ETF slice: `EIDO, IDX, EEM, VWO, SPY, TLT, GLD, COPX, XLE, REMX, EWM, THD, EPHE, VNM, EWJ, FXI`.
- `eda_starter.py` template uses the exact zero-edit resolver checking `FOLIUM_PACK_DIR` -> `Path(f"/kaggle/input/{SLUG}").exists()` -> `data/eulerpool/ml_packs/{SLUG}`, prints schemas/null rates/date bounds, runs `targets.py` smoke computation, and checks PIT assertions with only `polars` + stdlib.
- `DATA_CARD.md` for `folium-idx-alpha` explicitly discloses IDX survivorship bias (887 active issuers, no delisted cohort); `folium-us-sp500-survfree` discloses `us_microstructure_pit` covers only 6/374 exited names; `folium-cross-asset-macro-fx` discloses `crypto_top50_daily` is close-only.
- Write all pack outputs to a temp dir first, run `validate_pre_upload_gate(...)`, and move atomically into `data/eulerpool/ml_packs/<slug>/`.

- [ ] **Step 4: Run unit tests to verify they pass**

Run: `./venv/bin/python -m pytest tests/test_build_ml_packs.py -v`
Expected: `3 passed`.

- [ ] **Step 5: Build Wave 1 Packs 1–3 & smoke-test all 3 `eda_starter.py` scripts**

Run:
```bash
./venv/bin/python scripts/build_ml_packs.py
for s in folium-idx-alpha folium-us-sp500-survfree folium-cross-asset-macro-fx; do
  FOLIUM_PACK_DIR="data/eulerpool/ml_packs/$s" ./venv/bin/python "data/eulerpool/ml_packs/$s/eda_starter.py"
done
du -sh data/eulerpool/ml_packs/*
```
Expected: exit `0` on build and all 3 EDA starters; combined size `~350–500 MB`, each pack well below `5 GB`.

- [ ] **Step 6: Commit by path**

```bash
git add -- scripts/build_ml_packs.py tests/test_build_ml_packs.py
git commit -m "feat(ml-packs): add Wave 1 Local+Kaggle dataset pack builder and pre-upload gate" -- scripts/build_ml_packs.py tests/test_build_ml_packs.py
```

---

### Task 4: Atomic `<5 MB` Read-Only SQLite Snapshot Builder & Research Importer

**Files:**
- Modify: `.gitignore` (append `data/folium_snapshot.db*`)
- Create: `scripts/build_folium_snapshot.py`
- Test: `tests/test_folium_snapshot.py`

**Interfaces:**
- Consumes: `data/eulerpool/clean_parquet/{idx_candles_clean,idx_ksei_pit,idx_fundamentals_pit,macro_fx_usdidr_clean,etf_daily_clean,etf_flows_clean,commodities_clean,pihps_food_index_clean,us_long_history_macro_clean,audit_report.json}` + optional `--research-bundle <dir>` (`manifest.json` + `oos_predictions.parquet`)
- Produces:
  - `build_snapshot(out_path: pathlib.Path, research_bundles: list[pathlib.Path] | None = None) -> dict[str, Any]`
  - Atomic `data/folium_snapshot.db` (`< 5,242,880` bytes) with exact 5 tables & indexes from Spec §7.1: `snapshot_meta`, `ksei_flow_deltas` (last 12m/sym), `screener_pit_latest` (887 rows, `ey_quarantined`, `currency_switched`, `revenue_quarantined`), `macro_regime_daily` (last 756 trading days using `GLD`, `BRENT_CRUDE`, `traditional market` PIHPS, AUM-normalized `EIDO` & `IDX` `flow_pct_20d_sum`), `research_oos_replay` (last 252 trading days, max 3 recent research models)

- [ ] **Step 1: Write failing tests in `tests/test_folium_snapshot.py`**

Tests to include:
- `test_snapshot_quarantines_ey_and_handles_no_bundle`: synthetic `SMMT.JK` row with `earnings_yield_pit = 1.94e6` -> asserts `ey_quarantined == 1` and `earnings_yield_pit is None`, `research_oos_replay` has 0 rows, `snapshot_meta` contains `data_as_of == "2026-12-28"` and `idx_survivorship_note`, and `?mode=ro` URI query succeeds.
- `test_snapshot_atomic_on_error_and_rejects_non_research`: pre-seed valid `out_path` with `schema_version = "1"`; run `build_snapshot(..., research_bundles=[prod_bundle])` where `manifest.json` has `"track": "production"` -> asserts `ValueError` raised, previous `out_path` contents remain intact and readable, and no `.tmp` file leaks behind.
- `test_snapshot_imports_research_bundle_and_caps_models`: import 4 valid `research` bundles -> asserts only 3 most recent `model_id`s retained in `research_oos_replay`, capped to 252 dates each.

- [ ] **Step 2: Run tests to verify they fail**

Run: `./venv/bin/python -m pytest tests/test_folium_snapshot.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.build_folium_snapshot'`.

- [ ] **Step 3: Update `.gitignore` & implement `scripts/build_folium_snapshot.py`**

- Append `data/folium_snapshot.db*` to `.gitignore` (covers `.db`, `-wal`, `-shm`, `.db.tmp`).
- Implement exact DDL from Spec §7.1 (including `ey_quarantined`, `eido_flow_pct_20d`, `idx_etf_flow_pct_20d`, `gld_ret_20d`, `pihps_trad_mom_21d`).
- Compute `factor_rank_pct` as NaN-safe mean of cross-sectional percentile ranks (`roe_ann`, `rev_yoy`, `ocf_to_net_income`, `earnings_yield_pit`, `smart_vs_retail_d3m`) inside `in_idx500 == True` (requiring `>= 3` non-null pillars, else `NULL`).
- Write to `out_path.with_suffix(".db.tmp")`, run `PRAGMA integrity_check`, assert `size_bytes < 5_242_880`, call `os.fsync()`, and swap via `os.replace(tmp_path, out_path)`; remove `tmp_path` in `except` block before re-raising.
- Never touch `data/ihsg_trading.db` or `data/folium_state.db`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `./venv/bin/python -m pytest tests/test_folium_snapshot.py -v`
Expected: `3 passed`.

- [ ] **Step 5: Build live `data/folium_snapshot.db` & verify size + integrity**

Run: `./venv/bin/python scripts/build_folium_snapshot.py && ls -la data/folium_snapshot.db && git check-ignore -v data/folium_snapshot.db`
Expected: exit `0`, file size strictly `< 5,242,880` bytes, `git check-ignore` matches `.gitignore`.

- [ ] **Step 6: Commit by path**

```bash
git add -- .gitignore scripts/build_folium_snapshot.py tests/test_folium_snapshot.py
git commit -m "feat(snapshot): build atomic <5MB read-only SQLite rollup and research importer" -- .gitignore scripts/build_folium_snapshot.py tests/test_folium_snapshot.py
```

---

### Task 5: End-to-End Offline Pipeline Verification & Kaggle Readiness Check

**Files:**
- Create: `tests/test_ml_packs_e2e.py`

**Interfaces:**
- Consumes: live built `data/eulerpool/clean_parquet/audit_report.json`, `data/eulerpool/ml_packs/*`, `data/folium_snapshot.db`
- Produces: reproducible single-command offline gate confirming every Wave 1 spec requirement passes

- [ ] **Step 1: Write `tests/test_ml_packs_e2e.py`**

Assertions covering Spec §9:
- `audit_report.json` has `all_assertions_passed is True` and `len(assertions) == 33` (including `usd_only`, `no_cross_cadence_ret`, `idr_only`).
- All 3 packs exist under `data/eulerpool/ml_packs/`, each `< 5 GB`, total `< 1 GB`, 0 `*valuation_history*` files, `targets.py` SHA-256 matches `ml_lab/src/ml_lab/packs/targets.py`, valid `dataset-metadata.json`, non-empty `DATA_CARD.md` (IDX card mentions `survivorship`), and `quality_summary.json`.
- `eda_starter.py` exits `0` for all 3 packs with `FOLIUM_PACK_DIR` set.
- `data/folium_snapshot.db` exists, `< 5,242,880` bytes, `PRAGMA integrity_check == 'ok'`, opens with `?mode=ro`, `snapshot_meta['data_as_of'] == '2026-12-28'`, `screener_pit_latest` has `887` rows, `currency_switched == 1` count matches `audit_report.json` (`73`), and `SMMT.JK` has `ey_quarantined == 1`.
- `git check-ignore` exits `0` for `.env`, `data/eulerpool`, and `data/folium_snapshot.db`.

- [ ] **Step 2: Run full Wave 1 test suite**

Run: `./venv/bin/python -m pytest tests/test_clean_dataset_fixes.py tests/test_ml_packs_targets.py tests/test_build_ml_packs.py tests/test_folium_snapshot.py tests/test_ml_packs_e2e.py -v`
Expected: all tests `PASSED` with `0` failures and `0` skipped.

- [ ] **Step 3: Commit by path**

```bash
git add -- tests/test_ml_packs_e2e.py
git commit -m "test(ml-packs): add end-to-end Wave 1 packs and snapshot verification suite" -- tests/test_ml_packs_e2e.py
```

---

### Deferred (Out of Scope for This Plan — Gated on Companion Rust Spec Approval)
- Adding `track` column to `folium_state.db.model_versions`, Rust `folium-ml` / `folium-server` `403` enforcement, and `GET /api/v1/snapshot/{meta,ksei,screener}` endpoints.
- TUI `[2] SCAN` / `[3] INSPECT` and Web GUI `/` / `/scanner` Paperium widgets.
- Wave 2 (`folium-global-pretrain-compact`, Macro Regime UI Strip, Walk-Forward Arena UI) and Wave 3 (US screener toggle, Post-IPO Trajectory overlay).
