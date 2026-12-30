# Folium Terminal (v2)

![Rust](https://img.shields.io/badge/Rust-12_crates-000000?logo=rust&logoColor=white)
![Svelte 5](https://img.shields.io/badge/Svelte_5-Vite-FF3E00?logo=svelte&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-opset_15-005CED)
![Exchange](https://img.shields.io/badge/Exchange-IDX-1DB954)
![License](https://img.shields.io/badge/License-MIT-555555)

Quantitative research and paper-execution terminal for the Indonesian Stock Exchange (IDX), built on a modular 12-crate Rust workspace, an embedded Spotify Dark Svelte 5 web UI, and an isolated Python/Jupyter ML lab with fail-closed ONNX model gating.

The previous Python v7 implementation is preserved in git history under annotated tag `archive/python-v7` (`2f7eb74`).

## Architecture

```mermaid
flowchart LR
    ETL["ETL Scripts (scripts/)"] --> DB["SQLite: Market & State DBs"]
    ETL --> SNAP["Read-Only Snapshot (<5 MiB)"]
    ML["Isolated ML Lab (ml_lab/) & Kaggle GPU"] --> GATE["Fail-Closed Importer (SHA-256 + ONNX Parity)"]
    GATE --> PROD["Production ONNX Models (track=production)"]
    GATE --> RES["Research Replay Bundles (track=research, 403-locked)"]
    DB --> CORE["Rust Core (12 Crates: Domain, Features, Risk, Execution, Backtest)"]
    SNAP --> CORE
    PROD --> CORE
    RES --> CORE
    CORE --> TUI["Ratatui TUI (6 Workspaces)"]
    CORE --> WEB["Axum Localhost Daemon (127.0.0.1) + Svelte 5 Web UI"]
```

## Verified Out-of-Sample Benchmarks

### Purged 4-Fold Walk-Forward Model Leaderboard

All models below are evaluated chronologically with purged label horizons and post-test embargo (`label_end_date < test_start`).

| Model | Track | Type | ROC-AUC (OvR) | Macro F1 | Log Loss | Runtime |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `idx_multimodal_dl_v1` | `research` | `neural` | **0.7328** | **0.5232** | **0.8855** | Snapshot replay (60-bar seq + KSEI + PIT fundamentals + macro) |
| `idx_multimodal_lgbm_v1` | `research` | `lightgbm` | 0.7275 | 0.5044 | 0.8890 | Registry research baseline |
| `neural_v001` | `production` | `neural` | **0.7148** | **0.5150** | **0.9171** | Live ONNX opset 15 (`[batch, 29]`, S&P 500 pretrained) |
| `lightgbm_v001` | `production` | `lightgbm` | 0.6423 | 0.4299 | 0.9794 | Live ONNX opset 15 (`[batch, 29]`) |
| `xgboost_v001` | `production` | `xgboost` | 0.6420 | 0.4277 | 0.9806 | Live ONNX opset 15 (`[batch, 29]`) |

### Walk-Forward Arena Replay (Net-Edge Conviction Gating)

Arena entries require `p_profit >= 0.55` and net spread `p_profit - p_loss >= 0.05` with exit hysteresis and IDX round-trip transaction fees applied (`2023-08-01..2026-08-21` live OHLCV window).

| Strategy | Track | Total Return | Sharpe | Max Drawdown | Trades |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Neural v001** | `production` | **+109.5%** | **0.79** | **-18.7%** | 239 |
| LightGBM v001 | `production` | +68.9% | 0.59 | -44.4% | 348 |
| XGBoost v001 | `production` | +29.1% | 0.35 | -33.6% | 106 |
| Momentum 20D | `baseline` | -26.6% | -0.80 | -42.1% | 697 |

> Caveat: Historical IDX datasets exhibit upward survivorship bias toward currently listed issuers and do not yet model market-impact slippage on large orders in illiquid stocks.

## Repository Layout

| Path | Responsibility |
| :--- | :--- |
| `crates/folium-domain` | Shared types, `config/config.yaml` loader, IDX lot/tick math, and production/research track guards |
| `crates/folium-storage` | SQLite repositories (`market.rs`, `snapshot.rs`, `state.rs`) for OHLCV, snapshots, ledger, and model registry |
| `crates/folium-features` | Canonical 29-feature engineering matching [spec/feature_spec.json](spec/feature_spec.json) and Parquet export |
| `crates/folium-ml` | Dynamic ONNX Runtime inference engine (`production` track only) |
| `crates/folium-market-feed` | Yahoo Finance sync and JATS trading session clock |
| `crates/folium-risk` | Pre-trade risk gateway, position/sector limits, drift monitoring, and kill-switch |
| `crates/folium-execution` | IDX transaction cost model and append-only ledger replay |
| `crates/folium-backtest` | Walk-Forward Arena, net-edge replay gating, metrics, and HTML report generator |
| `crates/folium-app` | Application facade (`execution.rs`, `market.rs`, `arena.rs`) |
| `crates/folium-server` | Localhost Axum HTTP/WS daemon (`127.0.0.1`) serving embedded `web/dist` with ephemeral token auth |
| `crates/folium-tui` | Spotify Dark Ratatui terminal UI (`CMD`, `SCAN`, `INSPECT`, `PORTFOLIO`, `BACKTEST`, `SYSTEM`) |
| `crates/folium-cli` | Single `folium` binary entry point |
| `web/` | Svelte 5 + Vite frontend compiled and embedded into `folium-server` |
| `ml_lab/` | Isolated `uv`-managed Python/Jupyter lab (`folium-ml` CLI, ONNX importer, 4-phase Kaggle DL notebooks in [ml_lab/kaggle/](ml_lab/kaggle/README.md)) |
| `scripts/` | Dataset ETL scripts (`build_folium_snapshot.py`, `build_ml_packs.py`, `build_clean_folium_datasets.py`, `harvest/`) |
| `config/` | Runtime configuration (`config/config.yaml`) |
| `tests/` | Active ETL and ML-pack verification tests |
| `spec/`, `docs/` | Feature specification contract and architecture design records |

## Quick Start

### 1. Build Release Binary

```bash
cd web && npm ci && npm run build && cd ..
cargo build --release -p folium-cli --offline
```

### 2. Run Terminal UI and Web Daemon

```bash
# Interactive Ratatui TUI (auto-attaches to running daemon, otherwise local mode)
./target/release/folium tui

# Non-interactive snapshot of any workspace: cmd, scan, inspect, portfolio, backtest, system
./target/release/folium tui --snapshot cmd

# Start HTTP/WS daemon and open embedded Svelte 5 Web UI
./target/release/folium ui --port 8000

# Headless daemon (binds loopback 127.0.0.1:8000)
./target/release/folium daemon --port 8000

# Operational commands
./target/release/folium status
./target/release/folium migrate
./target/release/folium models
./target/release/folium backtest
./target/release/folium export-dataset --out ml_lab/data/panel_features.parquet
./target/release/folium sync BBCA.JK
```

### 3. ML Lab and Kaggle Imports (`ml_lab/`)

`ml_lab/` runs in its own virtual environment (`ml_lab/.venv/`) isolated from the Rust binary:

```bash
# Validate and stage a Kaggle production ONNX bundle (SHA-256, schema hash, anti-leakage, batch=1 parity)
ml_lab/.venv/bin/folium-ml import-kaggle ml_lab/neural_v002_bundle.zip

# Promote after verifying out-of-sample metrics beat the active baseline
ml_lab/.venv/bin/folium-ml import-kaggle ml_lab/neural_v002_bundle.zip --promote

# Import a research replay bundle and rebuild the <5 MiB snapshot
ml_lab/.venv/bin/folium-ml import-kaggle ml_lab/idx_multimodal_dl_v2_bundle.zip --rebuild-snapshot
```

See [ml_lab/kaggle/README.md](ml_lab/kaggle/README.md) for the 4-phase multi-architecture training workflow (`neural_v002` and `idx_multimodal_dl_v2`).

### 4. Docker Compose

```bash
# Start local daemon (uses network_mode: host for 127.0.0.1 ephemeral-token bootstrap)
docker compose up -d daemon

# Run interactive TUI container
docker compose run --rm tui
```

## Guardrails and Anti-Leakage Controls

- **Track isolation:** `track='research'` bundles are replay-only and blocked from promotion or live order execution (`403 / ResearchTrackBlocked`).
- **Pre-trade risk & kill-switch:** configurable `initial_capital_idr`, `max_position_pct`, `max_sector_pct`, `daily_loss_limit`, and `max_drawdown_stop` in [config/config.yaml](config/config.yaml), backed by an audited runtime kill-switch and append-only ledger.
- **Local-only daemon:** `folium daemon` binds strictly to `127.0.0.1` with ephemeral bootstrap tokens.
- **Strict PIT & fail-closed gating:** chronological `PurgedWalkForwardCV`, backward `join_asof` (`avail_date <= date`), fold-local `RobustNorm` baked into ONNX graphs, Zip Slip protection, probability simplex checks, and CPU ONNX Runtime golden parity checks.
- **Secrets hygiene:** `.env` (template: `.env.example`) and `~/.kaggle/access_token` are never committed.

## Verification Gates

```bash
# Rust tests, strict lint, and release build
cargo test --workspace --offline
cargo clippy --workspace --all-targets --offline -- -D warnings
cargo build --release -p folium-cli --offline

# Python ETL and ml_lab tests (root pyproject.toml covers tests/ and ml_lab/tests/)
ml_lab/.venv/bin/pytest -q
```

## Legacy Archive

The complete pre-Rust Python v7 codebase remains accessible without cluttering the working tree:

```bash
git show archive/python-v7
```

## Disclaimer

Built for research, simulation, and informational use only. Algorithmic trading carries substantial risk, especially in emerging markets such as IDX. Past performance does not guarantee future results.
