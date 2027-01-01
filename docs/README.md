# Folium Terminal Technical Guide

Engineering reference for architecture, repository layout, out-of-sample benchmarks, CLI and data operations, guardrails, Docker Compose, and test gates. For the product overview and quick start, see [../README.md](../README.md).

## Architecture

```mermaid
flowchart LR
    ETL["ETL Scripts (scripts/)"] --> DB["SQLite: Market and State DBs"]
    ETL --> SNAP["Read-Only Snapshot (<5 MiB)"]
    ML["Isolated ML Lab (ml_lab/) and Kaggle GPU"] --> GATE["Fail-Closed Importer (SHA-256 + ONNX Parity)"]
    GATE --> PROD["Production ONNX (track=production)"]
    GATE --> RES["Research Replay Bundles (track=research, 403-locked)"]
    DB --> CORE["Rust Core (12 Crates: Domain, Features, Risk, Execution, Backtest)"]
    SNAP --> CORE
    PROD --> CORE
    RES --> CORE
    CORE --> TUI["Ratatui TUI (6 Workspaces)"]
    CORE --> WEB["Axum Daemon (127.0.0.1) + Embedded Svelte 5 UI"]
```

## Repository Structure

```text
Finance-Pro/
  Cargo.toml              12-crate Rust workspace manifest
  config/config.yaml      Runtime risk, capital, fee, and universe config
  crates/folium-*         Core Rust libraries, TUI, server, and CLI binary
  web/                    Svelte 5 + Vite frontend embedded into folium-server
  ml_lab/                 Isolated uv Python/Jupyter ML lab and Kaggle notebooks
  scripts/                Dataset ETL, snapshot builder, ML pack generator, harvesters
  spec/                   Feature contracts (v2.0.0 dual-input + v1.0.0 29-feature) and golden parity fixtures
  tests/                  Active Python ETL and ML-pack verification tests
  data/                   Local SQLite DBs (market, state, <5 MiB snapshot) and datasets
  artifacts/              Verified production ONNX models and research replay bundles
  docs/                   Technical guide (this file), assets/ SVG brand visuals, and design records
```

### 12-Crate Rust Workspace and Companion Paths

| Path | Responsibility |
| :--- | :--- |
| `crates/folium-domain` | Shared types, `config/config.yaml` loader, IDX lot/tick math (*fraksi harga*), and `production`/`research` track guards |
| `crates/folium-storage` | SQLite repositories (`market.rs`, `snapshot.rs`, `state.rs`) for OHLCV bars, read-only snapshots, append-only ledger, and model registry |
| `crates/folium-features` | Dual-input v2.0.0 (`seq_in` + `tab_in`) matching [../spec/feature_spec_v2.json](../spec/feature_spec_v2.json) and legacy v1 29-feature engineering matching [../spec/feature_spec.json](../spec/feature_spec.json), plus Parquet export |
| `crates/folium-ml` | Dynamic ONNX Runtime inference engine (`production` track only): supports v2.0.0 dual-input (`seq_in [batch, 120, 12]` + `tab_in [batch, 48]` returning `label`, `probabilities`, `meta_confidence`, and `uncertainty`) and legacy v1 (`[batch, 29]` returning `[batch, 3]` probabilities) |
| `crates/folium-market-feed` | Yahoo Finance daily OHLCV sync and JATS trading session clock |
| `crates/folium-risk` | Pre-trade risk gateway, position/sector limits, drift monitoring, and audited kill-switch |
| `crates/folium-execution` | IDX transaction cost model (commission, sell tax, BEI levy, slippage) and append-only ledger replay |
| `crates/folium-backtest` | Walk-Forward Arena, net-edge replay gating, metrics, and HTML report generator |
| `crates/folium-app` | Application facade (`execution.rs`, `market.rs`, `arena.rs`) shared by TUI and daemon |
| `crates/folium-server` | Localhost Axum HTTP/WS daemon (`127.0.0.1`) serving embedded `web/dist` with ephemeral bootstrap token auth |
| `crates/folium-tui` | Obsidian Emerald Ratatui terminal UI (`CMD`, `SCAN`, `INSPECT`, `PORTFOLIO`, `BACKTEST`, `SYSTEM`) with Unicode Braille charts |
| `crates/folium-cli` | Single `folium` binary entry point defined in [../Cargo.toml](../Cargo.toml) |
| `web/` | Svelte 5 + Vite + TypeScript frontend (`src/App.svelte`, `src/lib/api.ts`) embedded at build time via `rust-embed` |
| `ml_lab/` | Isolated `uv`-managed Python lab (`folium-ml` CLI, `kaggle_import.py`, `registry.py`, `validation.py`, and notebooks in [../ml_lab/kaggle/README.md](../ml_lab/kaggle/README.md)) |
| `scripts/` | `build_folium_snapshot.py`, `build_ml_packs.py`, `build_clean_folium_datasets.py`, `generate_feature_golden.py`, and `harvest/` |
| `config/` | Runtime configuration at [../config/config.yaml](../config/config.yaml) |
| `tests/` | ETL, snapshot, clean dataset, and ML-pack end-to-end pytest suites |
| `spec/` | [../spec/feature_spec_v2.json](../spec/feature_spec_v2.json), [../spec/feature_spec.json](../spec/feature_spec.json), `golden_ohlcv.parquet`, and `golden_features_expected.parquet` |
| `docs/` | This technical guide and `docs/superpowers/` plans/specs |

## Verified Out-of-Sample Benchmarks

### Purged 4-Fold Walk-Forward Leaderboard (12 Registered Models)

Every model uses chronological `PurgedWalkForwardCV` (`label_end_date < test_start`, post-test embargo) with fold-local preprocessing and purged validation tails for early stopping and temperature scaling.

| Model | Track | Stage | Contract / Target | ROC-AUC (OvR) | Macro F1 | Log Loss | Runtime / Architecture |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `neural_v004` | `production` | **`production`** | `v2.0.0` Profile A 10D | 0.5678 | 0.3669 | 0.9973 | `151.60 MiB` (`158,964,437` B) ONNX opset 15, 10-member Dual-Scale (`48/48` golden parity `5.96e-08`) |
| `neural_v003` | `production` | `staging` | `v2.0.0` Profile A 10D | 0.5813 | 0.3755 | 0.9877 | `29.24 MiB` (`30,658,231` B) ONNX opset 15 dual-input |
| `idx_multimodal_dl_v1` | `research` | `staging` | multimodal 5D | **0.7328** | **0.5232** | **0.8855** | Snapshot replay (60-bar sequence + KSEI + PIT fundamentals + macro) |
| `idx_tsfm_master_v2` | `research` | `staging` | TSFM 5D | 0.7290 | 0.5115 | 0.8915 | Active snapshot (`5,974` rows), `amazon/chronos-bolt-small` 48M + Cross-Stock (`+0.1185` OOS RankIC, `+1.39` ICIR) |
| `idx_tsfm_master_v1` | `research` | `staging` | TSFM 5D | 0.7278 | 0.5026 | 0.8933 | `amazon/chronos-bolt-small` 48M + Cross-Stock ensemble (`cs_tr2`, `cs_tr3`, `cs_mixer`) |
| `idx_tsfm_master_v1_edge` | `research` | `staging` | TSFM 5D | 0.7278 | 0.5026 | 0.8933 | Derived `p_profit - p_loss` replay bundle (60D bear-market edge below) |
| `idx_multimodal_lgbm_v1` | `research` | `archived` | multimodal 5D | 0.7275 | 0.5044 | 0.8890 | Registry research multimodal baseline |
| `neural_v002` | `production` | `archived` | `v1.0.0` 5D | **0.7207** | **0.5221** | **0.9005** | `693 KB` (`693,832` B) ONNX opset 15 (`gru`, `tcn`, `attn` + GRN; S&P 500 pretrained) |
| `idx_multimodal_dl_v2` | `research` | `staging` | multimodal 5D | 0.7150 | 0.5027 | 0.9119 | 2-arch multimodal ensemble (`gru_attn`, `tcn_tr`; `674,487` rows) |
| `neural_v001` | `production` | `archived` | `v1.0.0` 5D | 0.7148 | 0.5150 | 0.9171 | Live ONNX opset 15 (`[batch, 29]`, S&P 500 pretrained) |
| `lightgbm_v001` | `production` | `staging` | `v1.0.0` 5D | 0.6423 | 0.4299 | 0.9794 | Live ONNX opset 15 (`[batch, 29]`) |
| `xgboost_v001` | `production` | `archived` | `v1.0.0` 5D | 0.6420 | 0.4277 | 0.9806 | Live ONNX opset 15 (`[batch, 29]`) |

*(All 12 registered entries match `data/folium_state.db` and `artifacts/models/` + `artifacts/research/`. `v2.0.0` models use Profile A `10D +1.5 ATR14 TP / -3.0 ATR14 SL` with `ADV20 >= Rp 1B/day`, `close >= 200`, and `min_breadth_50d = 0.45`, so their raw OOS metrics are not apples-to-apples comparable to `v1.0.0` `5D +/-3%` baselines. `neural_v004` passes CPU ONNX Runtime verification on 48/48 golden vectors with `max_abs_diff = 5.96e-08`, `batch1_pt_vs_ort_max_diff = 1.79e-7`, and `batch1_vs_batch48_max_diff = 2.38e-7`; `neural_v002` passed on `797,667` panel rows / `587,939` OOS rows with `py_vs_onnx_max_abs_diff = 1.19e-7`.)*

### 60-Day Bear-Market Edge: `idx_tsfm_master_v1_edge`

Derived strictly from `idx_tsfm_master_v1` using `alpha_z = p_profit - p_loss` (no extra training pass or test leakage):

| Metric | Value | Source / Scope |
| :--- | :--- | :--- |
| Backbone | `amazon/chronos-bolt-small` (48M) | Pretrained TSFM + 3-member Cross-Stock Transformer/Mixer |
| Full 4-fold OOS (AUC / F1 / LogLoss) | `0.7278 / 0.5026 / 0.8933` | `661,383` total rows, `469,660` OOS rows |
| Replay window rows | `5,974` | Active `<5 MiB` read-only `data/folium_snapshot.db` |
| 60-day bear-market `RankIC` | **+0.1672** | `metrics.json` (`replay_60d_rank_ic`) |
| 60-day bear-market `ICIR` | **+0.97** | `metrics.json` (`replay_60d_icir`) |
| Realized market beta | `0.70-0.77` | Bear-market cross-sectional replay window |

### Walk-Forward Arena Replay (457-Ticker Stability-Gated vs Historical Baselines)

Live Arena (`978,593` rows, `2015-01-02..2026-12-23`): ML models replay across the full 457-ticker DB with Layer 4 + 5 + 6 rules (`ADV20 >= Rp 1B/day`, 5% ADV participation cap, simplified Almgren-Chriss sqrt impact slippage capped at 5%, ARA/ARB locks, quarter-Kelly inverse-vol sizing, `min_hold_bars=5`, `max_positions=8`, `max_daily_entries=2`, `-5%` protective stop, no same-bar re-entry after exit, IDX fees). `Momentum 20D` runs on the first 25 tickers (`limit 600`) with Layer 5 ADV/ARA-ARB/impact rules only (no Vol-Kelly, `min_hold_bars`, position/daily caps, or `-5%` stop):

| Strategy | Track | Total Return | Sharpe | Max Drawdown | Win Rate | Trades |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `XGBoost v001` | `production` | **+0.2%** | **0.03** | **-2.9%** | 44.8% | 116 |
| `LightGBM v001` | `production` | -4.2% | -0.33 | -7.5% | **45.2%** | 376 |
| `Neural v001` | `production` | -15.2% | -0.46 | -24.2% | 38.3% | 1,360 |
| `Momentum 20D` *(25-ticker)* | `baseline` | -17.7% | -0.27 | -36.8% | 29.7% | 470 |
| `Neural v002` | `production` | -29.6% | -1.13 | -29.6% | 38.4% | 1,855 |

*Momentum 20D snapshot diagnostics: Ulcer Index `16.95%`, Pain Ratio `-0.39`, Deflated Sharpe Ratio `2%`, gated `2,159` illiquid bars and `7` ARA/ARB bars.*

Unthrottled Layer 5+4+6 comparison (before `min_hold_bars=5` / `max_daily_entries=2` / `-5%` stop):

| Strategy | Track | Total Return | Sharpe | Max Drawdown | Win Rate | Trades |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `LightGBM v001` | `production` | **+7.9%** | 0.24 | -16.5% | **65.6%** | 424 |
| `XGBoost v001` | `production` | +3.9% | **0.28** | **-4.8%** | 63.3% | 120 |
| `Momentum 20D` | `baseline` | -17.7% | -0.27 | -36.8% | 29.7% | 470 |
| `Neural v002` | `production` | -25.5% | -0.56 | -28.0% | 50.0% | 2,228 |
| `Neural v001` | `production` | -35.8% | -0.46 | -46.4% | 48.7% | 2,087 |

*Historical note (44-ticker baseline, flat 0.05% slippage, `2023-08-01..2026-08-21`): `Neural v001` +109.5% (Sharpe 0.79, MaxDD -18.7%, Win 47.9%, 239 trades), `LightGBM v001` +68.9% (0.59, -44.4%, 63.8%, 348), `Neural v002` +55.6% (0.49, -23.7%, 51.3%, 379), `XGBoost v001` +29.1% (0.35, -33.6%, 67.9%, 106), `Momentum 20D` -26.6% (-0.80, -42.1%, 27.0%, 697).*

> Caveat: Historical IDX datasets still carry upward survivorship bias toward currently listed issuers. Market-impact slippage now uses a simplified sqrt ADV20 approximation (`Y=0.10`, capped at 5%) rather than historical L2 order-book spreads. Notice that enforcing `min_hold_bars=5` sharply lowered Max Drawdown across every ML strategy, while also giving back short-term profits on `LightGBM`/`XGBoost` because exits on bars 1-4 were suppressed.

## CLI and Data Operations Reference

### Runtime and Inspection Commands

| Command | Purpose |
| :--- | :--- |
| `folium tui` | Launch interactive Ratatui TUI (auto-attaches to daemon, falls back to local mode). Flags: `--daemon`, `--local`, `--url <URL>`, `--snapshot cmd\|scan\|inspect\|portfolio\|backtest\|system` |
| `folium ui --port 8000` | Start loopback HTTP/WS daemon and open the embedded Svelte 5 web UI (`--no-open` prints the bootstrap URL only) |
| `folium daemon --port 8000` | Run headless Axum HTTP/WS server bound strictly to `127.0.0.1` |
| `folium status` | Print JSON health summary across DBs, snapshot metadata, risk state, and active models |
| `folium migrate` | Execute idempotent additive SQLite migrations on market and state schemas |
| `folium models` | List registered ML model versions, tracks (`production` / `research`), stages, and OOS metrics |
| `folium promote <version_id> [--reason "..."]` | Atomically promote a registered `production`-track model and run fail-closed ONNX load verification confirming the loaded model matches `<version_id>` |
| `folium backtest` | Run the baseline momentum backtest on local SQLite OHLCV bars and print metrics JSON |
| `folium export-dataset --out ml_lab/data/panel_features.parquet` | Export canonical 29-feature panel Parquet from `data/ihsg_trading.db` |
| `folium sync <TICKER> \| --top N \| --all` | Sync daily OHLCV bars from Yahoo Finance into `data/ihsg_trading.db` (single ticker, top-N liquid names, or full universe) |

### Market Data Backfill and ML Pack Scripts

```bash
# Backfill local SQLite market DB (data/ihsg_trading.db: 457 IDX tickers, 978,593 rows, 2015-01-02..2026-12-23)
python3 scripts/sync_market_db_from_parquet.py

# Rebuild clean datasets, Kaggle ML packs, and the <5 MiB read-only snapshot
# (preserves existing research_oos_replay rows unless --clear-research is passed)
python3 scripts/build_clean_folium_datasets.py
python3 scripts/build_ml_packs.py
python3 scripts/build_folium_snapshot.py

# Explicitly wipe existing research_oos_replay rows when rebuilding without --research-bundle
python3 scripts/build_folium_snapshot.py --clear-research
```

### Kaggle Bundle Import Gate (`ml_lab/`) and 5 Training Tracks

`ml_lab/` maintains its own `uv` virtual environment (`ml_lab/.venv/`), isolated from the Rust runtime:

```bash
# Stage a production ONNX bundle (SHA-256, schema hash, anti-leakage, CPU ONNX batch=1/48 parity)
ml_lab/.venv/bin/folium-ml import-kaggle ml_lab/neural_v002_bundle.zip

# Override version_id in a staged copy for production bundles (e.g., neural_v004)
ml_lab/.venv/bin/folium-ml import-kaggle ml_lab/neural_v003_foundation_bundle.zip --version-id neural_v004

# Promote on import, or promote an already-staged bundle when manifest_sha256 matches
ml_lab/.venv/bin/folium-ml import-kaggle ml_lab/neural_v002_bundle.zip --promote

# Stage a research replay bundle and rebuild the <5 MiB data/folium_snapshot.db
ml_lab/.venv/bin/folium-ml import-kaggle ml_lab/idx_tsfm_master_v2_bundle.zip --rebuild-snapshot
```

| Track | Notebook | Output / Model | Contract / Notes |
| :--- | :--- | :--- | :--- |
| 1 | `01_idx_production_dl_onnx.ipynb` | `neural_v002` | Live `v1.0.0` `[batch, 29]` ONNX, 3-arch ensemble (Conv+GRU, TCN, Self-Attention + GRN) |
| 2 | `02_idx_multimodal_sequence_research.ipynb` | `idx_multimodal_dl_v2` | Research-only 60-bar multimodal sequence ensemble (`gru_attn`, `tcn_tr`) |
| 3 | `03_idx_tsfm_cross_stock_alpha.ipynb` | `idx_tsfm_master_v2` | Research-only `amazon/chronos-bolt-small` 48M + Cross-Stock Transformer/Mixer |
| 4 | `04_idx_foundation_v3_onnx.ipynb` | `neural_v003` / `neural_v004` | `v2.0.0` dual-input `seq_in` + `tab_in`, 10-member Dual-Scale FP32 ONNX (`~151.60 MiB` for `neural_v004`; `GPU T4 x2`) |
| 5 | `05_idx_nongru_foundation_v5_onnx.ipynb` | `neural_v005` | `v2.0.0` 100% non-recurrent 8-member Dual-Scale (`PatchTST`, `ModernTCN`, `SAE_ResMixer`, `iTransformer`), ~80.3M params, ~300 MB zip / ~306 MiB FP32 ONNX (`TPU VM` `torch_xla` `bfloat16` or `GPU T4 x2` `FP16 AMP`) |

See [../ml_lab/kaggle/README.md](../ml_lab/kaggle/README.md) for the full 5-track curriculum and Kaggle dataset attachments.

## Guardrails, Security, and Anti-Leakage Controls

- **Track isolation:** `track='research'` bundles are replay-only and blocked from live order execution and promotion (`403 / ResearchTrackBlocked`).
- **Single-active-production invariant:** SQLite retains the partial unique index `uq_production_per_type ON model_versions (model_type) WHERE stage = 'production'`, and promotion logic in `folium-storage` and `ml_lab` atomically archives all previously active `production` models across every `model_type` so only one production model is live at any time.
- **Liquidity gate:** Live BUY signal scans in `folium-app` apply `MIN_LIVE_BUY_ADV_IDR` (`Rp 1B/day` 20-day average traded value) to filter out illiquid names before surfacing entries.
- **Pre-trade risk and kill-switch:** [../config/config.yaml](../config/config.yaml) configures `backtest.initial_capital`, `risk.max_position_pct`, `risk.max_sector_pct`, `risk.daily_loss_limit`, and `risk.max_drawdown_stop` (mapped into `FoliumConfig` in `crates/folium-domain`). Pressing `K` in the TUI toggles the audited kill-switch and pins a persistent banner across narrow viewports. Orders and fills write to an append-only ledger.
- **Localhost ephemeral-token auth:** `folium daemon` binds strictly to `127.0.0.1`. Startup writes an ephemeral token consumed via `/auth/bootstrap?token=...`; no external network listener is exposed by default.
- **Anti-leakage and import verification:** chronological `PurgedWalkForwardCV`, backward `join_asof` (`avail_date <= date`, `date <= 2026-12-28`), fold-local `RobustNorm` baked into ONNX graphs, feature contract hashes `a8900c1c0004c6529b5c9e8a28042d579bdfe6b63dfe033f804be4894002754e` ([../spec/feature_spec_v2.json](../spec/feature_spec_v2.json), `v2.0.0` dual-input `seq_in` + `tab_in` with `meta_confidence` and `uncertainty`) and `90016f7aa96659cd9fa7504c672933fac7de2671779fbb6b7cae52bb20a9d461` ([../spec/feature_spec.json](../spec/feature_spec.json), `v1.0.0` 29-feature), Zip Slip protection, probability simplex checks, ONNX `check_model` (no `ZipMap`), and CPU ONNX Runtime golden parity checks (`batch=1` and `batch=48`; `neural_v004` matches 48/48 golden vectors within `5.96e-08`).
- **Secrets hygiene:** copy [../.env.example](../.env.example) to `.env` for local overrides. Never commit `.env` or `~/.kaggle/access_token`.

## Docker Compose

See [../docker-compose.yml](../docker-compose.yml). The daemon service uses `network_mode: host` so `127.0.0.1` ephemeral-token authentication works from the host browser without binding `0.0.0.0`.

```bash
# Start local loopback daemon
docker compose up -d daemon

# Run interactive Ratatui TUI inside container
docker compose run --rm tui
```

## Verification Gates

```bash
# Rust workspace tests, strict clippy, and release build
cargo test --workspace --offline
cargo clippy --workspace --all-targets --offline -- -D warnings
cargo build --release -p folium-cli --offline

# Python ETL and ml_lab tests (root pyproject.toml covers tests/ and ml_lab/tests/)
ml_lab/.venv/bin/pytest -q
```

## Legacy Archive

The pre-Rust Python v7 implementation is preserved under annotated git tag `archive/python-v7` (`2f7eb74`):

```bash
git show archive/python-v7
```

## Disclaimer

Folium Terminal is built for research, simulation, and informational use only. Algorithmic trading carries substantial risk of loss, especially in emerging markets such as IDX. Past performance does not guarantee future results.
