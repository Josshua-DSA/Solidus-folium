# Folium Terminal (v2)

Quantitative research and paper-execution terminal for the Indonesian Stock Exchange (IDX), built on a modular Rust workspace, embedded Svelte 5 web UI, and an isolated Python/Jupyter ML lab.

The previous Python v7 stack is preserved in git history under tag `archive/python-v7` (`2f7eb74`).

## Architecture

| Path | Responsibility |
| --- | --- |
| `crates/folium-domain` | Shared domain types, config loader (`config/config.yaml`), IDX lot/tick math, and track guards |
| `crates/folium-storage` | SQLite repositories (`market.rs`, `snapshot.rs`, `state.rs`) for OHLCV, snapshots, ledger, and model registry |
| `crates/folium-features` | Canonical 29-feature engineering and Parquet dataset export |
| `crates/folium-ml` | ONNX Runtime dynamic model inference (`production` and `research` tracks) |
| `crates/folium-market-feed` | Yahoo Finance sync and JATS market session status |
| `crates/folium-risk` | Pre-trade risk gateway, exposure limits, drift checks, and kill-switch |
| `crates/folium-execution` | IDX transaction cost model and append-only ledger replay |
| `crates/folium-backtest` | Walk-Forward Arena, metrics, and HTML report rendering |
| `crates/folium-app` | Application facade (`execution.rs`, `market.rs`, `arena.rs`) |
| `crates/folium-server` | Localhost Axum HTTP/WS daemon (`127.0.0.1`) serving embedded `web/dist` with ephemeral token auth |
| `crates/folium-tui` | Spotify Dark Ratatui terminal UI (`format.rs`, `state.rs`, `input.rs`, `screens/`) |
| `crates/folium-cli` | `folium` binary entry point |
| `web/` | Svelte 5 + Vite frontend embedded into `folium-server` |
| `ml_lab/` | Isolated `uv`-managed Python/Jupyter lab (`folium-ml` CLI, ONNX export, Kaggle DL notebooks in `ml_lab/kaggle/`) |
| `scripts/` | Dataset ETL scripts (`build_folium_snapshot.py`, `build_ml_packs.py`, `build_clean_folium_datasets.py`, `harvest/`) |
| `config/config.yaml` | Capital, risk limits, and IDX execution settings |
| `tests/` | Active ETL and ML-pack verification tests |
| `spec/`, `docs/` | Architecture specifications and design records |

## Quick Start

### Build Release Binary

```bash
cd web && npm ci && npm run build && cd ..
cargo build --release -p folium-cli --offline
```

### Run Terminal UI and Daemon

```bash
# Interactive TUI (auto-attaches to daemon if running, otherwise local mode)
./target/release/folium tui

# Render a non-interactive snapshot of a workspace (cmd, scan, inspect, portfolio, backtest, system)
./target/release/folium tui --snapshot cmd

# Start HTTP/WS daemon + open Web GUI in browser
./target/release/folium ui --port 8000

# Headless daemon (binds 127.0.0.1:8000)
./target/release/folium daemon --port 8000

# Operational commands
./target/release/folium status
./target/release/folium migrate
./target/release/folium models
./target/release/folium backtest
./target/release/folium export-dataset --out ml_lab/data/panel_features.parquet
./target/release/folium sync BBCA.JK
```

### ML Lab (`ml_lab/`)

`ml_lab/` keeps its own virtual environment (`ml_lab/.venv/`) separate from the Rust runtime:

```bash
# Import a trained Kaggle DL bundle with fail-closed validation
ml_lab/.venv/bin/folium-ml --help
```

Zero-leakage Kaggle notebooks and workflow instructions live in [ml_lab/kaggle/README.md](ml_lab/kaggle/README.md).

### Docker

```bash
# Start local daemon (uses network_mode: host for 127.0.0.1 ephemeral-token auth)
docker compose up -d daemon

# Run interactive TUI container
docker compose run --rm tui
```

## Verification Gates

```bash
# Rust tests, strict lint, and release build
cargo test --workspace --offline
cargo clippy --workspace --all-targets --offline -- -D warnings
cargo build --release -p folium-cli --offline

# Python ETL + ml_lab tests (root pyproject.toml covers tests/ and ml_lab/tests/)
ml_lab/.venv/bin/pytest -q
```

## Configuration

Edit `config/config.yaml` to adjust `initial_capital_idr`, `risk.max_position_pct`, `risk.max_sector_pct`, `risk.daily_loss_limit`, `risk.max_drawdown_stop`, and IDX execution parameters.

Secrets (`.env` with `EULERPOOL_API_KEY`, see `.env.example`, and `~/.kaggle/access_token`) are never committed.

## Legacy Archive

To inspect or recover the pre-Rust Python v7 codebase:

```bash
git show archive/python-v7
```

## Disclaimer

Built for research, simulation, and informational use only. Algorithmic trading carries substantial risk, especially in emerging markets such as IDX. Past performance does not guarantee future results.
