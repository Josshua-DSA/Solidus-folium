# Folium ML Dataset Packs (Local + Kaggle) & High-Value Terminal Features — Design Specification

**Status:** Approved (Option 1 — Offline Python Wave 1 Now; Rust/Svelte API & UI Deferred to Companion Rewrite)  
**Date:** 2026-12-28  
**Companions:** [`2026-12-28-folium-rust-architecture-design.md`](2026-12-28-folium-rust-architecture-design.md), [`context/DESIGN.md`](../../../context/DESIGN.md) v0.3, [`context/PRD.md`](../../../context/PRD.md)  
**Source Lake:** `data/eulerpool/` (19 GB local, cutoff `2026-12-28`, gitignored)  
**Delivery Sequencing (Approved):** Execute Wave 1 offline Python deliverables now (3 data fixes in `build_clean_folium_datasets.py`, Wave 1 Packs 1–3, canonical `ml_lab/src/ml_lab/packs/targets.py`, and atomic `data/folium_snapshot.db < 5 MB`). Defer Rust `folium-server` API endpoints, `403` `research`-track enforcement, and TUI/Svelte UI work until `2026-12-28-folium-rust-architecture-design.md` is approved.  

---

## 1. Intent & Why

Turn the completed 19 GB Eulerpool harvest (~200M raw/consolidated rows across IDX, US S&P 500 + Top 100 IPO + exited S&P 500, global equities, cross-asset FX/commodities, and academic factors) into two immediately useful deliverables without breaking Folium Terminal's lightweight Rust runtime:

1. **Topic-scoped, EDA-ready dataset packs** that run with **zero code edits** on both this local machine (16 GB RAM, RTX 3050 6 GB VRAM) and Kaggle (`20 GB` dataset cap, `30 GB` CPU RAM, `T4×2` / `P100`), free of look-ahead bias and pre-upload data defects.
2. **High-significance, anti-slop Folium Terminal features** inside the existing 6 TUI screens and 4 Web GUI views that sharpen an Indonesian investor's trading decision in `<10 seconds`, while keeping the Rust daemon `<40 MB` RSS and preventing `research`-track models from ever triggering live orders with train/serve skew.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- Fix the **3 remaining data defects** in [`scripts/build_clean_folium_datasets.py`](../../../scripts/build_clean_folium_datasets.py) before any pack export or Kaggle upload.
- Package **Wave 1 Core Packs 1–3 (`~400 MB` total)** under `data/eulerpool/ml_packs/<slug>/`, each with standardized metadata, data card, quality report, `eda_starter.py`, shared `targets.py`, and zero-edit Local/Kaggle path resolution.
- Define a strict **hot/cold boundary** using an atomic, read-only **`data/folium_snapshot.db` (`<5 MB`)** SQLite rollup so Rust serves sub-10ms UI views with zero Arrow/Parquet runtime dependencies.
- Lock a **Two-Track (`production` vs `research`) Kaggle → Folium contract** so multi-factor Kaggle models can be replayed leak-free inside `[5] BACKTEST` while only `v1.0.0` live-parity ONNX models can execute live orders.
- Specify **2 Wave 1 signature UI features** (KSEI Smart-Money vs Retail Divergence Ribbon + IDX PIT Multi-Factor Screener) styled strictly in Paperium Bloomberg-Claude v0.3 (`context/DESIGN.md`).

### Non-Goals
- **Pack 4 (`folium-global-pretrain-compact`, `~1.3 GB`)** from `global_g1/g2/g3` (154M rows) is **deferred to Wave 2**, gated on Wave 1 OOS baselines justifying the global currency/split-glitch audit.
- **Macro/Commodity/USD-IDR Regime UI Strip** and **Walk-Forward Model Arena UI** are **deferred to Wave 2** *(though `macro_regime_daily` and `research_oos_replay` tables are provisioned in `data/folium_snapshot.db` now so Wave 2 needs no schema break)*.
- **Cross-market US Screener toggle** and **Post-IPO T+0..T+250 Trajectory overlay** are **deferred to Wave 3**.
- No embedded DuckDB/Polars/Arrow runtime inside `folium-server`.
- No new Web GUI routes beyond `/`, `/scanner`, `/backtest`, and `/portfolio`, and no new TUI tabs beyond `[1]`–`[6]`.
- No live daily fetchers for KSEI, PIHPS, or Eulerpool PIT fundamentals in Wave 1 (remains static `AS-OF 2026-12-28` research snapshot).

### Anti-Goals (Failure Conditions)
- Including `valuation_history` in any pack (known 12–15 month forward look-ahead & snapshot FX bias) — **banned across all packs including Wave 2 Pack 4**.
- Pre-baking a static `labels.parquet` (hides target horizon and breaks purged embargo flexibility).
- Rendering fake real-time pulsing/ticking indicators on `<= 2026-12-28` snapshot data.
- Allowing a `research`-track model (trained on offline KSEI/macro/PIT fundamentals) to submit or enable live Order Ticket execution.
- Committing `.env`, `data/eulerpool/`, `data/eulerpool/ml_packs/`, or `data/folium_snapshot.db` to Git.

---

## 3. Constraints & Domain Invariants

- **Local compute:** 12 CPU cores, 16 GB RAM (~13.3 GB free), NVIDIA RTX 3050 Laptop 6 GB VRAM.
- **Kaggle limits:** `<= 20 GB` dataset upload limit (Wave 1 packs kept `< 5 GB` each; actual total `~400 MB`), 30 GB CPU RAM, T4×2 / P100 16 GB VRAM, read-only `/kaggle/input/<slug>/`.
- **Rust daemon budget:** `22–40 MB` RSS (`folium-server`), `8–16 MB` RSS (`folium-tui`), zero `libpython`, zero Arrow/Parquet crate in daemon.
- **Git hygiene:**
  - `data/eulerpool/ml_packs/<slug>/` is automatically ignored by `.gitignore:41:data/eulerpool/`.
  - `data/folium_snapshot.db` (and `-wal`/`-shm` sidecars) **must be added to `.gitignore`** during implementation.
- **Explicit survivorship-bias disclosure:** `idx_candles_clean` covers **887 currently listed IDX issuers** (only 1 symbol ends before `2026-01-01`; delisted/bankrupt IDX firms are absent). Every IDX `DATA_CARD.md` and Paper Card/backtest note must disclose upward survivorship bias. By contrast, Pack 2 (`us_sp500`) includes **374 clean USD exited S&P 500 issuers** (`sp500_membership_history` starts `1996-01-02`).

---

## 4. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
| --- | --- | --- | --- |
| **Option A — Wave 1 Core Packs (1–3) + `<5 MB` SQLite Bridge + 2 High-Impact UI Features** | Fix 3 data bugs, ship Packs 1–3 (`~400 MB`), `targets.py`, Two-Track contract, atomic `folium_snapshot.db`, and 2 IDX decision widgets. Defer Pack 4 & extra UI waves. | Fastest path to clean Kaggle/local EDA **and** visible Folium terminal value with minimal scope/rework risk. | **Selected by user** |
| **Option B — Dataset-First (All 4 Packs, Minimal Replay Bridge)** | Clean/publish Packs 1–4 (`~1.8 GB`) including global 154M-row pre-training audit; defer all UI upgrades. | Maximizes immediate GPU pre-training scope, but leaves terminal UX unchanged in Wave 1 and spends upfront time auditing `global_g1..g3` split glitches. | Rejected |
| **Option C — Full Vertical Suite (4 Packs + `v2` ETL + 4 UI Features)** | Build all 4 packs, `spec v2` live ETL, and all 4 Paperium widgets together. | Maximum showcase, highest schedule/rework risk and violates Rust daemon & live-skew discipline without live KSEI/PIHPS feeds. | Rejected |

*(Agent call)* Wave 1 selects **KSEI Smart-Money vs Retail Divergence Ribbon** and **IDX PIT Multi-Factor Screener** as its 2 UI features because both operate immediately inside `[2] SCAN`, `[3] INSPECT`, `/`, and `/scanner` for daily IDX selection. `macro_regime_daily` is populated inside `data/folium_snapshot.db` so Wave 2 can mount the Macro/FX Regime Strip with zero backend schema migration.

---

## 5. Mandatory Pre-Upload Data Fixes (`scripts/build_clean_folium_datasets.py`)

Before any pack is built or uploaded, patch these 3 verified defects and re-run `scripts/build_clean_folium_datasets.py` + `audit_report.json`:

1. **`build_us_candles` (`L366–409`) — Drop 86 non-USD foreign ticker collisions:**
   - Exited S&P 500 lookups on bare `symbol` pulled foreign listings (`314,600` rows, `4.2%`, e.g., VND/EUR/CAD/GBX plus 5 null-currency symbols: `CXO, ETFC, FBS, USH, USS`).
   - Fix: filter `pl.col("currency") == "USD"` before writing `us_sp500_candles_clean.parquet`, retaining **960 clean USD equities** (503 active S&P 500, 100 Top IPO, 374 exited S&P 500; overlaps preserved via flags).
   - Assertion added to `audit_report.json`: `us_sp500_candles_clean.parquet:usd_only` (`non_usd_or_null == 0`).

2. **`build_commodities` (`L1313–1339`) — Per-row cadence-aware PIT lag & returns:**
   - Non-energy spots (`COAL`, `PALM_OIL`, `NICKEL`, `XAU`, `HG`, etc.) are monthly `2017–2024` (12 obs/yr), semi-weekly `2025`, and daily `2026`, while `COKING_COAL`/`UREA` have 38 weekly rows (`gap_days == 7`) in `2025–2026`. Using one median `gap` per symbol mixes weekly/monthly lags and returns with daily bars.
   - *(Agent call)* Fix: sort `(symbol, date)` ascending, compute `gap_days = (dt - prev_dt).days` per row (`None` on first row, fallback to next row's gap), tag `row_freq = "daily"` if `gap_days <= 4` (covers weekends `3d` + single holiday `4d`) else `"low_freq"` (`lag_days = 1` for `"daily"`, `lag_days = 35` for `"low_freq"`), and compute `log_ret_1p` **only** when consecutive rows share `row_freq == "daily"` and `gap_days <= 4` (otherwise `None`; expose `log_ret_obs` separately for raw obs-to-obs change).
   - Assertions added: `commodities_clean.parquet:no_cross_cadence_ret` (`0` rows where `log_ret_1p` is non-null with `gap_days > 4`).

3. **`build_idx_ksei_pit` (`L456`) — Whitelist `currency == 'IDR'`:**
   - `raw_cur` currently normalizes only `INDR -> IDR`, leaving 10 `KOPI.JK` 2009 rows tagged `'KOPI'`.
   - Fix: map `raw_cur` to `"IDR"` for `{"IDR", "INDR", "", "KOPI"}` (or whitelist `"IDR"` and quarantine unknown codes into `currency_raw`, normalizing `currency = "IDR"` since all KSEI equity securities settle on IDX in IDR — *(Agent call)* keep `currency = "IDR"` + drop/flag any non-IDR if discovered).
   - Assertion added: `idx_ksei_pit.parquet:idr_only` (`currency != "IDR"` count `== 0`).

---

## 6. Wave 1 Topic Dataset Packs (`data/eulerpool/ml_packs/<slug>/`)

Built by a new standalone offline script (`scripts/build_ml_packs.py`, sandboxed, 0 API credits). All numeric float columns cast from `float64` to **`float32`** (except identifiers/dates/flags and precision-sensitive `adj_factor` if needed — *(Agent call)* cast prices/returns/features/ratios to `float32`, keep dates as `pl.Date` and IDs as `pl.String`). Compressed with ZSTD level 6.

### 6.1 Pack Inventory (`~390–430 MB` total)

| Pack Slug | Est. Size | Key Tables (`tables/*.parquet`) | Primary Targets (`targets.py`) | Default Purged Split |
| --- | ---: | --- | --- | --- |
| **`folium-idx-alpha`** | `~105 MB` | `idx_candles.parquet` (887 syms / 455 `in_idx500`), `idx_fundamentals_pit.parquet` (883 syms, 73 FX-switched flagged, 269 neg-rev quarantined), `idx_ksei_pit.parquet` (887 codes, 2009–2026), `macro_fx_usdidr.parquet` (BI/ECB 2001–2026), `pihps_food_index.parquet` (2017–2026), `etf_daily_idx.parquet` & `etf_flows_idx.parquet` (`EIDO`, `IDX`, `EEM`, `VWO`, `SPY`, `TLT`, `GLD`, `COPX`, `XLE`, `REMX`, `EWM`, `THD`, `EPHE`, `VNM`, `EWJ`, `FXI` — strictly `idx_avail_date`) | Vol-scaled Triple Barrier (10d/21d, `±k * ATR_20`) on excess return vs `idx500` EW; cross-sectional 21d rank quintile; 21d realized-vol regime | Train `<=2021`, Val `2022–2023`, Test `2024–2026` (`embargo = 21` trading days) |
| **`folium-us-sp500-survfree`** | `~220–260 MB` | `us_candles.parquet` (960 USD syms: 503 active, 100 Top IPO, 374 exited), `us_fundamentals_pit.parquet` (939 syms, 349 exited, `eps_surprise_pct` 1993+), `us_microstructure_pit.parquet` (592 active/IPO — explicitly warns 6/374 exited coverage), `us_insider_sentiment.parquet` (1993–2026 MSPR from `parquet/us_sp500_insider_sentiment.parquet`), `sp500_membership_history.parquet` (PIT intervals `1996+`), `us_ipo_listings.parquet` (`2018–2026`), `etf_daily.parquet` & `etf_flows.parquet` | 5d/21d PIT-masked cross-sectional excess-return rank (masked to `sp500_membership_history` when running S&P 500 studies); PEAD post-earnings drift (`+5d/+21d`); 21d drawdown flag | Train `<=2019`, Val `2020–2022`, Test `2023–2026` (`embargo = 21` trading days) |
| **`folium-cross-asset-macro-fx`** | `~65 MB` | `fx_hourly.parquet` (14 instruments `2015–2026-11`, incl. `close_ask`, `avg_spread`, `quotes`), `crypto_top50_daily.parquet` (deduplicated top 50 active coins + daily UTC `BTCUSD`/`ETHUSD` from `fx_hourly`, close-only documented), `risk_factor_returns.parquet` (128 daily/monthly factors `1927–2026`), `jkp_factor_returns.parquet` (153 `idn` + `usa` factors `1926–2024`, `avail_date = month_end + 45d`), `us_long_history_macro.parquet` (`1947–2026`), `macro_vintages.parquet` (10 ALFRED-style US series w/ `valid_from`/`valid_to`), `commodities_clean.parquet` (cadence-fixed 114 series), `fred_obs_core.parquet` & `ecb_obs_core.parquet` | 24h FX log-return/volatility (spread-aware); 21d risk-on/off credit/curve regime | Hourly FX: `<=2023` / `2024` / `2025–2026` (`embargo = 24h`); Daily macro: `<=2021` / `2022–2023` / `2024–2026` |

*(Agent call)* Detailed Pack 2–3 hygiene rules (settled after builder-check):
- **`valuation_history`** tables are strictly omitted across all packs (including Wave 2 Pack 4).
- **`us_sp500_insider_sentiment`** (`parquet/us_sp500_insider_sentiment.parquet`, `1993–2026`): assign `avail_date = month_end + 35d` and drop any rows with `avail_date > 2026-12-28` (prevents `2026-11` leaking past cutoff).
- **`jkp_factor_returns`**: assign `avail_date = month_end + 45d` (`1926–2024`, all `<= 2025-02-14`).
- **`fred_obs_core.parquet`**: strip ALL `date > 2026-12-28` projection rows (`GDPPOT`, `NROU` excluded entirely). Include curated series only: daily (`+1d` lag: `DGS10, DGS2, DGS3MO, T10Y2Y, DFF, DFEDTARU, VIXCLS, BAA10Y, BAMLH0A0HYM2, DTWEXBGS, DFII10, T10YIE, T5YIE, T5YIFR, DCOILBRENTEU, DCOILWTICO, DHHNGSP, DEXCHUS, DEXJPUS, DEXUSEU, RRPONTSYD`), weekly (`+7d`: `NFCI, STLFSI4, WALCL`), monthly (`+45d`: `FEDFUNDS, CPIAUCSL, INDPRO, PCOPPUSDM, PALLFNFINDEXM`), quarterly (`+120d`: `GDPC1`). Note revised macro backtests should prefer `macro_vintages.parquet`.
- **`ecb_obs_core.parquet`**: include daily FX crosses `EXR/D.{IDR,USD,CNY,SGD,JPY}.EUR.SP00.A` (`+1d` lag), policy rate `FM/B.U2.EUR.4F.KR.DFR.LEV` (`+1d`), and monthly Euro 10Y yield (`+35d`).
- **`crypto_top50_daily.parquet`**: strip numeric-suffixed duplicate aliases (`_<digits>`, e.g., `BLOCK_15752`, `AUR_8831`, `ARK_*`, `BNB_*`) and deduplicate identical series by first/last/length price fingerprint; collapse sub-daily quotes to daily UTC close (last observation `<= 23:59:59Z` per `(symbol, date)`); rank active non-duplicate coins (`max_date >= 2026-12-01`) by `(unique_days DESC, recent_365d_days DESC)` and take top 48 + append daily-collapsed `BTCUSD` & `ETHUSD` from `fx_hourly` (`source='fx_hourly'`), documenting close-only limitation in `DATA_CARD.md`.

### 6.2 Standard Per-Pack Bundle Layout
```text
data/eulerpool/ml_packs/<slug>/
  dataset-metadata.json   # Kaggle CLI manifest (id placeholder: "<username>/<slug>", title, licenses)
  DATA_CARD.md            # Schemas, row counts, date bounds, PIT lag table, survivorship & caveat disclosures
  quality_summary.json    # Subset of audit assertions, per-column null %, date/cadence stats, SHA-256 of tables
  targets.py              # Identical copy of shared ~50-line helper (also canonical at ml_lab/src/ml_lab/packs/targets.py)
  eda_starter.py          # Jupytext/percent-format (# %%) script runnable as .py or Kaggle notebook
  tables/*.parquet        # ZSTD float32 Parquet tables with explicit avail_date columns
```

**Zero-edit Local/Kaggle path resolver (inside `eda_starter.py` and documented in `DATA_CARD.md`):**
```python
from pathlib import Path
import os

SLUG = "<slug>"
DATA_DIR = Path(
    os.getenv("FOLIUM_PACK_DIR")
    or (f"/kaggle/input/{SLUG}" if Path(f"/kaggle/input/{SLUG}").exists() else f"data/eulerpool/ml_packs/{SLUG}")
)
```
*(Agent call)* Checking `Path(f"/kaggle/input/{SLUG}").exists()` (rather than only `Path("/kaggle/input").exists()`) avoids breaking local machines or Kaggle notebooks that attach differently named datasets.

### 6.3 Shared `targets.py` Contract (~50 lines, zero pre-baked `labels.parquet`)
Canonical file: `ml_lab/src/ml_lab/packs/targets.py`, copied verbatim into each pack bundle and SHA-256 verified by the pack builder:
- `make_tbl_targets(candles_df, horizon=21, pt_mult=1.5, sl_mult=1.5, atr_window=20, benchmark_df=None) -> pl.DataFrame`:
  - Uses `high_adj`, `low_adj`, `close_adj` and SMA `ATR_20` (normalized by `close_adj`). When `benchmark_df` (`[date, bench_ret]`) is passed, subtracts cumulative benchmark return from bar barriers to label excess return (used for Pack 1 `idx500` EW).
  - Scans `[t+1 .. t+horizon]` chronologically per `symbol` (no day-1 hit overridden by a later both-hit bar; requires full `horizon` bars available). *(Agent call)* Same-bar TP+SL both-hit resolves conservatively to **`0 (LOSS)`**.
  - Returns `(entry_date, symbol, label, ret_at_touch, label_end_date)` where `label ∈ {0: LOSS, 1: NEUTRAL, 2: PROFIT}` and `entry_date < label_end_date`.
- `make_excess_rank_targets(candles_df, benchmark_df, horizon=21, n_quantiles=5) -> pl.DataFrame`:
  - Returns `(entry_date, symbol, excess_ret, rank_pct, quantile, label_end_date)`.
- `purge_train_mask(entry_dates, label_end_dates, test_start_date, test_end_date, embargo_steps=21, unique_index=None)`:
  - Drops every training sample where `label_end_date >= test_start_date` and removes the next `embargo_steps` **trading bars** (or `embargo_steps = 24` hourly bars when passed hourly timestamps for Pack 3 FX) after `test_end_date`. *(Agent call)* Operates on sorted unique trading dates/timestamps rather than raw calendar days so weekends/holidays never shrink the embargo window.

### 6.4 Hard Pre-Upload Gate
`scripts/build_ml_packs.py` aborts with non-zero exit (writing nothing final) if:
- `data/eulerpool/clean_parquet/audit_report.json` has `all_assertions_passed != true` or is missing any of the 3 new fix assertions.
- Any file matching `*valuation_history*` is detected inside a pack's `tables/`.
- Any single pack exceeds `5 GB` on disk (Kaggle comfort buffer far below `20 GB`).
- `targets.py` copy SHA-256 does not match canonical `ml_lab/src/ml_lab/packs/targets.py`.
- Any pack `tables/*.parquet` contains a column matching `period` ending in `'e'` or `date > '2026-12-28'`.

---

## 7. Hot/Cold Bridge & Two-Track Kaggle → Folium Contract

### 7.1 Atomic Read-Only SQLite Snapshot (`data/folium_snapshot.db`, `< 5 MB`)
Built offline by `scripts/build_folium_snapshot.py` (reads `clean_parquet/` + optional `research` model bundles; writes to `data/folium_snapshot.db.tmp`, runs `PRAGMA integrity_check`, `fsync`, and swaps atomically via `os.replace`). `folium-server` opens it strictly read-only (`?mode=ro`, `immutable=0` or `PRAGMA query_only=ON`). If the file is absent, snapshot endpoints return empty payloads with `available: false` and the UI displays `—` with a build hint. `ihsg_trading.db` and `folium_state.db` are **never modified** by the snapshot builder.

```sql
CREATE TABLE snapshot_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
-- Required keys: schema_version ('1'), data_as_of ('2026-12-28'), built_at_utc,
--   idx_survivorship_note, active_research_model_id (nullable), source_audit_sha256

CREATE TABLE ksei_flow_deltas (
    symbol TEXT NOT NULL,
    code TEXT NOT NULL,
    date TEXT NOT NULL,              -- YYYY-MM-DD month-end KSEI date
    avail_date TEXT NOT NULL,        -- date + 7d strict PIT
    sector TEXT,
    foreign_pct REAL NOT NULL,
    foreign_inst_pct REAL NOT NULL,
    local_inst_pct REAL NOT NULL,
    local_retail_pct REAL NOT NULL,
    foreign_d1m REAL,
    foreign_d3m REAL,
    foreign_inst_d1m REAL,
    local_retail_d1m REAL,
    smart_vs_retail_d3m REAL,        -- (foreign_inst_d3m + local_inst_d3m) - local_retail_d3m
    PRIMARY KEY (symbol, date)
);
CREATE INDEX idx_ksei_symbol_avail ON ksei_flow_deltas (symbol, avail_date DESC);

CREATE TABLE screener_pit_latest (
    symbol TEXT PRIMARY KEY,
    market TEXT NOT NULL DEFAULT 'IDX',
    in_idx500 INTEGER NOT NULL,
    sector TEXT,
    price_date TEXT NOT NULL,
    close_idr REAL NOT NULL,
    adv20_idr REAL,
    ret_20d REAL,
    ret_60d REAL,
    period TEXT,
    avail_date TEXT,                 -- PIT date of fundamental row used
    avail_source TEXT,               -- 'earnings_cal' | 'statutory_lag'
    roe_ann REAL,
    net_margin REAL,
    debt_to_equity REAL,
    rev_yoy REAL,
    earn_yoy REAL,
    ocf_to_net_income REAL,
    earnings_yield_pit REAL,         -- (eps_norm * 4) / close_idr when abs(ey) <= 2.0
    ey_quarantined INTEGER NOT NULL DEFAULT 0, -- 1 when raw |ey| > 2.0 (e.g. corrupt SMMT.JK)
    foreign_d3m REAL,
    smart_vs_retail_d3m REAL,
    factor_rank_pct REAL,            -- 0..100 cross-sectional composite inside in_idx500
    currency_switched INTEGER NOT NULL DEFAULT 0,
    detected_currency TEXT,
    revenue_quarantined INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX idx_screener_rank ON screener_pit_latest (in_idx500, factor_rank_pct DESC);

CREATE TABLE macro_regime_daily (
    date TEXT PRIMARY KEY,
    avail_date TEXT NOT NULL,
    usdidr_mid REAL,
    usdidr_ret_20d REAL,
    eido_ret_20d REAL,
    eido_flow_pct_20d REAL,          -- AUM-normalized flow_pct_20d_sum (iShares EIDO)
    idx_etf_flow_pct_20d REAL,       -- AUM-normalized flow_pct_20d_sum (VanEck IDX, 93.5% nonzero)
    brent_ret_20d REAL,              -- BRENT_CRUDE daily commodity
    gld_ret_20d REAL,                -- GLD daily ETF proxy (dense vs sparse pre-2026 XAU)
    pihps_trad_mom_21d REAL,         -- price_type == 'traditional market'
    us_10y_2y_spread REAL,
    regime_tag TEXT                  -- 'RISK_ON' | 'NEUTRAL' | 'FX_STRESS' | 'INFLATION_PRESSURE'
);
-- Note: Populated now (last 756 trading days -> ~110 KB) for zero-migration Wave 2 UI. *(Agent call)* Uses GLD, traditional PIHPS, and AUM-normalized ETF flows to avoid sparse/unnormalized columns.

CREATE TABLE research_oos_replay (
    model_id TEXT NOT NULL,
    date TEXT NOT NULL,
    ticker TEXT NOT NULL,
    fold_id INTEGER NOT NULL,
    p_loss REAL NOT NULL,
    p_neutral REAL NOT NULL,
    p_profit REAL NOT NULL,
    alpha_z REAL,
    confidence_1_5 INTEGER,
    top_drivers TEXT,                -- JSON array max 3: [{"f":"ksei_inst_3m","v":0.41},...]
    PRIMARY KEY (model_id, date, ticker)
);
CREATE INDEX idx_research_ticker_date ON research_oos_replay (model_id, ticker, date DESC);
```

*(Agent call)* Store only the **last 12 monthly snapshots per IDX symbol** in `ksei_flow_deltas` (`~10,600` rows, `~1.2 MB`), **887 rows** in `screener_pit_latest` (`~200 KB`), **756 daily rows** in `macro_regime_daily` (`~100 KB`), and **latest 252 trading days** of `research_oos_replay` per imported research model (`<= 2 MB`, capping total DB file strictly `< 5 MB`). Older multi-decade rows stay in cold Parquet (`clean_parquet/` & `ml_packs/`).

### 7.2 Two-Track Kaggle → Folium Artifact Contract

Every training run (local or Kaggle) outputs a self-contained directory containing `manifest.json` with an explicit `"track"` field:

1. **`production` track (`● LIVE`, `#2EE06D`):**
   - Strictly follows [`2026-12-28-folium-rust-architecture-design.md`](2026-12-28-folium-rust-architecture-design.md) §9.3–§9.4: `spec/feature_spec.json` `v1.0.0` (29 live OHLCV technical features), immutable bundle (`model.onnx` opset 17 / `ai.onnx.ml 3` / `zipmap=False`, `manifest.json`, `golden_vectors.json`, `oos_predictions.parquet`).
   - Fail-closed load gate in Rust `folium-ml`: SHA-256 verification, `feature_schema_hash` equality, `max_abs_diff <= 1e-5`, exact `argmax` match.
   - Eligible for live Order Ticket & Paper/Live execution.

2. **`research` track (`⚠ RESEARCH AS-OF 2026-12-28`, `#F2C94C`):**
   - Used for Kaggle/local multi-factor models (KSEI, PIT fundamentals, macro, FX, LightGBM/XGBoost/CatBoost/LSTM/PatchTST) that cannot yet run live because live feeds lack KSEI/PIHPS/Eulerpool PIT history.
   - Ships a **2-file minimum bundle** (zero local PyTorch/GPU required):
     - `manifest.json`: `model_id`, `track: "research"`, `model_type`, `data_end_date` (`<= "2026-12-28"`), `feature_spec_version` (e.g., `"idx-multimodal-r1"`), `feature_schema_hash`, `oos_sharpe`, `oos_max_dd`, `oos_auc_ovr`, `pack_slug`, `survivorship_note`.
     - `oos_predictions.parquet`: columns `[date, ticker, fold_id, p_loss, p_neutral, p_profit, alpha_z, confidence_1_5, top_drivers]` (`top_drivers`: top 3 signed attribution strings/objects, e.g. `ksei_inst_3m:+0.41`).
   - Imported into `folium_snapshot.db` (`research_oos_replay`) by `scripts/build_folium_snapshot.py --research-bundle <dir>` for Wave 2 `[5] BACKTEST` replay and Paper Card evidence.
   - **Hard-blocked from live execution** at BOTH layers *(Agent call)*:
     - `folium_state.db.model_versions` adds `track TEXT NOT NULL DEFAULT 'production' CHECK (track IN ('production', 'research'))`. Both `POST /api/v1/orders` (when carrying a `model_version_id`) and `POST /api/v1/models/{id}/promote` reject any `track != "production"` model ID with `403` (`"Research track models cannot execute live orders"`), and `folium-ml` enforces the same check on load.
     - Frontend/TUI: Selecting a `research`-only row populates inspection context, displays flat `#F2C94C` provenance tag `⚠ RESEARCH AS-OF 2026-12-28`, and keeps Submit disabled (`opacity: 0.5`, `"Research track: replay only"`).

### 7.3 Additive Read-Only API Contract (`folium-server`)
Extend `folium-server` with 3 small read-only endpoints backed solely by `data/folium_snapshot.db` (`?mode=ro`):
- `GET /api/v1/snapshot/meta` → `{ available, data_as_of, built_at_utc, idx_survivorship_note, active_research_model_id }`
- `GET /api/v1/snapshot/ksei/{symbol}?months=12` → chronological monthly array of `ksei_flow_deltas` rows + `smart_vs_retail_d3m`
- `GET /api/v1/snapshot/screener?in_idx500=true&min_adv20=0&sort=factor_rank_pct&limit=100` → sorted `screener_pit_latest` rows + provenance header `data_as_of` + joined latest `research_oos_replay` row (`date <= price_date`, active `research_model_id`) exposing `{ research_model_id, research_date, alpha_z, confidence_1_5, top_drivers }` (nullable when no research bundle imported) *(Agent call)*.

---

## 8. Wave 1 Signature UI Features (Paperium v0.3 + Anti-Slop)

Both features fit strictly inside the **existing** TUI (`[2] SCAN`, `[3] INSPECT`) and Web GUI (`/`, `/scanner`) shells with `context/DESIGN.md` v0.3 tokens (`#0B0A09` bg, `#141210` panel, `#2E2A26` 1px borders, `2px` radius, zero shadows, `JetBrains Mono` `tabular-nums`, `#FFB000` headers, `▲ ▼ ●` dual-coding, `#F6F4F4`/`#2C2727` `Newsreader` Paper Card). **Zero** pulsing/ticking animations on static snapshot panes; **one** flat provenance tag in the pane header (`● LIVE` `#2EE06D` vs `⚠ RESEARCH AS-OF 2026-12-28` `#F2C94C`).

### 8.1 Feature 1 — KSEI Smart-Money vs Retail Divergence Ribbon
- **User decision (`<10s`):** Confirm institutional absorption or reject retail-crowded breakouts before sizing a 100-share IDX lot.
- **TUI (`[3] INSPECT`):** Compact 1-band ribbon between chart/volume and Fundamentals showing latest 3M ownership delta (`Foreign+Inst` vs `Local Retail`), PIT `avail_date`, and raw accumulation/distribution text (zero decorative emojis).
- **Web (`/` right-hand chart bottom & Paper Card):** Stepped monthly overlay aligned beneath volume (only showing values at `avail_date`, never interpolated backward) + `#F6F4F4` `Newsreader` summary noting the 3M institutional vs retail spread and mandatory disclaimer: `"Simulasi sudut pandang. Bukan nasihat investasi."`.

```text
┌─ [3] INSPECT  BBCA.JK                         ⚠ RESEARCH AS-OF 2026-12-28 ─┐
│ Candlestick + Volume (LIVE Yahoo / SQLite OHLCV)                           │
├────────────────────────────────────────────────────────────────────────────┤
│ KSEI 3M Δ (PIT 2026-12-07)  FOR+INST ▲ +0.84%  |  RETAIL ▼ -0.61%          │
│ ▓▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░░   SMART-RETAIL SPREAD ▲ +1.45%  (12M: +2.10%)     │
└────────────────────────────────────────────────────────────────────────────┘
```

### 8.2 Feature 2 — IDX PIT Multi-Factor Screener
- **User decision (`<10s`):** Filter out stale/FX-distorted filings and pick verified multi-factor IDX setups (`in_idx500` toggle) docked next to the fail-closed Order Ticket.
- **TUI (`[2] SCAN`) & Web (`/scanner`):** Dense `<= 8`-column mono table replacing snapshot-only screening:
  `Ticker | Close | Rank | ROE | RevYoY | KSEI 3M | EarnYld | Flags`
  - `Flags`: `FX` (`#F2C94C` when `currency_switched == 1` — marks the 73 historical IDR↔USD switchers), `Q!` (`#FF5C5C` when `revenue_quarantined == 1`), `ST` when `avail_source == 'statutory_lag'`.
  - Clicking/selecting a row opens the `#F6F4F4` Paper Card narrative with `top_drivers` evidence (if a `research` bundle is loaded) + mandatory `"Simulasi sudut pandang. Bukan nasihat investasi."`.
  - **Order Ticket discipline:** Submit stays locked strictly unless live `PreTradeRiskGateway` returns `APPROVED` on a fresh live quote; any `research` signal badge locks Submit with `"Research track: replay only"`.

```text
┌─ [2] SCAN · IDX PIT SCREENER (455 non-penny)  ⚠ RESEARCH AS-OF 2026-12-28 ─┐
│ Ticker   Close    Rank   ROE     RevYoY   KSEI 3M   EYld    Flags          │
│ ▎ADRO.JK  2,370   94.2   22.1%   +14.2%   ▲ +1.1%   11.8%   FX             │
│  BBCA.JK  5,950   91.8   21.4%    +9.6%   ▲ +0.8%    7.9%   —              │
│  ITMG.JK 24,925   88.5   19.0%    -3.1%   ▼ -0.4%   12.4%   FX ST          │
│  ... (live Order Ticket docked right; Submit locked unless LIVE APPROVED)  │
└────────────────────────────────────────────────────────────────────────────┘
```
*(Illustrative layout numbers only; runtime renders solely from `data/folium_snapshot.db`.)*

---

## 9. Verification Plan & Acceptance Gates

All local tests run sandboxed (`BypassSandbox: false`):
1. **3 Data Fixes (`scripts/build_clean_folium_datasets.py`):** Re-run and verify `data/eulerpool/clean_parquet/audit_report.json` shows `all_assertions_passed: true` including:
   - `us_sp500_candles_clean.parquet:usd_only` (`0` non-USD/null rows, `960` symbols).
   - `commodities_clean.parquet:no_cross_cadence_ret` (`0` jumps across `gap_days > 4`).
   - `idx_ksei_pit.parquet:idr_only` (`0` rows with `currency != 'IDR'`).
2. **Wave 1 Pack Builder & Pre-Upload Gate (`scripts/build_ml_packs.py`):**
   - Verify all 3 packs exist under `data/eulerpool/ml_packs/`, each `< 5 GB`, total `~350–450 MB`.
   - Confirm `0` files named `*valuation_history*`, `0` future dates, `0` `'e'`-suffixed periods, matching `targets.py` SHA-256, valid `dataset-metadata.json`, and non-empty `DATA_CARD.md` + `quality_summary.json`.
   - Run `FOLIUM_PACK_DIR=data/eulerpool/ml_packs/<slug> ./venv/bin/python data/eulerpool/ml_packs/<slug>/eda_starter.py` smoke test on all 3 packs (exit `0`) + simulate Kaggle env resolution.
3. **`targets.py` Zero-Leakage Unit Tests (`pytest`):**
   - Synthetic bar test verifying day-1 TP hit is not overridden by day-2 both-hit, `entry_date < label_end_date`, and `purge_train_mask` drops all overlapping intervals + applies `embargo_days`.
4. **Atomic SQLite Snapshot (`scripts/build_folium_snapshot.py`):**
   - Verify `du -b data/folium_snapshot.db` `< 5,242,880` bytes (`5 MB`), `PRAGMA integrity_check == 'ok'`, `data_as_of == '2026-12-28'`, `73` currency-switched IDX tickers flagged, `0` partial-write states during rebuild, and `?mode=ro` read works concurrently.
   - Confirm `.gitignore` excludes `data/folium_snapshot.db` (`git check-ignore -v data/folium_snapshot.db`).
5. **Two-Track Hard-Lock & UI Smoke Checks:**
   - Negative test: calling `POST /api/v1/orders` or `POST /api/v1/models/{id}/promote` with a `track: "research"` model ID returns `403` and fails closed.
   - When `data/folium_snapshot.db` is absent, `/api/v1/snapshot/meta` returns `{ available: false }` cleanly without crashing `folium-server`.
   - Visual check of `[2] SCAN`, `[3] INSPECT`, `/`, `/scanner` confirms `⚠ RESEARCH AS-OF 2026-12-28` provenance tag, `<= 8` columns, `tabular-nums`, Paper Card disclaimer, and zero fake ticking animations.

---

## 10. What Is Left to the Builder

- Exact composite weighting formula for `factor_rank_pct` inside `screener_pit_latest` (recommend equal-weight cross-sectional percentile rank of `roe_ann`, `rev_yoy`, `ocf_to_net_income`, `earnings_yield_pit`, `smart_vs_retail_d3m` with NaN-safe mean and minimum 3 non-null pillars).
- Exact `regime_tag` threshold cutoffs inside `macro_regime_daily` (document chosen thresholds in `snapshot_meta` and `DATA_CARD.md`).
- Visual styling polish of the `eda_starter.py` charts (matplotlib/seaborn optional; keep core script runnable with `polars` + stdlib so Kaggle cold-start stays fast).
- Whether `folium-server` exposes snapshot endpoints via `rusqlite` directly (matching existing `ihsg_trading.db` pattern) or merges read-only pool config.
- Exact `folium_snapshot.db` retention cap for multiple imported `research` model IDs (keep most recent 3 model IDs by default to stay `< 5 MB`).
