# Folium Terminal

![Rust](https://img.shields.io/badge/Rust-12_crates-000000?logo=rust&logoColor=white)
![Svelte 5](https://img.shields.io/badge/Svelte_5-Vite-FF3E00?logo=svelte&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-opset_15-005CED)
![Chronos-Bolt](https://img.shields.io/badge/Chronos--Bolt-48M-4B32C3)
![Exchange](https://img.shields.io/badge/Exchange-IDX-1DB954)
![License](https://img.shields.io/badge/License-MIT-555555)

Quantitative research and paper-execution terminal for the Indonesian Stock Exchange (IDX). Runs as a single Rust binary with a Spotify Dark terminal UI, an embedded Svelte 5 web UI, and an isolated Python/Kaggle ML lab gated by fail-closed ONNX checks.

## Why Folium Terminal

- **Native Rust speed:** Twelve workspace crates compile into one `folium` binary covering domain math, SQLite storage, canonical 29-feature engineering, dynamic ONNX Runtime inference, risk gating, execution, and backtesting, with zero Python dependency at runtime.
- **Spotify Dark dual UI:** Run the Ratatui terminal UI directly in your shell or launch the embedded Svelte 5 web interface over loopback `127.0.0.1` against the same `folium-app` core and live WebSocket event stream.
- **Zero-leakage deep learning stack:** PyTorch ensembles and pretrained `amazon/chronos-bolt-small` (48M) pipelines train inside an isolated `ml_lab/` workflow using `PurgedWalkForwardCV`, backward `join_asof` joins, fold-local `RobustNorm` baked into ONNX graphs, and SHA-256 plus golden-vector import gates.
- **Institutional guardrails:** IDX lot (100-share) and tick (*fraksi harga*) validation, `production` versus `research` track isolation (`403 / ResearchTrackBlocked`), configurable position/sector/drawdown limits, an append-only ledger, and a one-key kill-switch (`K`) lock down every order path.

## Inside the 6 Workspaces

| Key | Workspace | What you see and do |
| :--- | :--- | :--- |
| `1` | `CMD` | Market regime summary, macro snapshot, spotlight ticker Braille curve, KSEI ownership movers, and pinned kill-switch status |
| `2` | `SCAN` | IDX screener with PIT fundamentals, KSEI 12M smart-vs-retail ownership deltas, ADV liquidity filter, net-edge (`p_profit - p_loss`) conviction gating, and model signal ranking |
| `3` | `INSPECT` | Interactive Unicode Braille OHLC + volume + SMA20 chart with crosshair, KSEI 12M flow delta bars, live ONNX probability distribution (`LOSS` / `NEUTRAL` / `PROFIT`), and Gradient x Input feature driver bars |
| `4` | `PORTFOLIO` | Cash, holdings, mark-to-market P&L, lot/tick-validated paper order ticket, risk budget meters, and append-only ledger history |
| `5` | `BACKTEST` | Walk-Forward Arena replay comparing production ONNX models and baselines under net-edge gating (`p_profit >= 0.55`, `p_profit - p_loss >= 0.05`), exit hysteresis, and IDX fees |
| `6` | `SYSTEM` | Model registry, single-active-production promotion per `model_type`, staged bundle inspection, risk policy settings, database health, and one-key kill-switch toggle (`K`) |

## Out-of-Sample Highlights

Chronological purged 4-fold walk-forward results (`label_end_date < test_start`, post-test embargo):

| Highlight | Track | Metric Summary | Runtime / Notes |
| :--- | :--- | :--- | :--- |
| `neural_v002` | `production` | **0.7207** AUC / **0.5221** F1 / **0.9005** LogLoss | `693 KB` ONNX 3-arch ensemble (Conv+GRU, TCN, Self-Attention + GRN) |
| `lightgbm_v001` | `production` | 0.6423 AUC / 0.4299 F1 / 0.9794 LogLoss | Live ONNX opset 15 (`[batch, 29]`) |
| `xgboost_v001` | `production` | 0.6420 AUC / 0.4277 F1 / 0.9806 LogLoss | Live ONNX opset 15 (`[batch, 29]`) |
| `idx_tsfm_master_v1_edge` | `research` | 0.7278 AUC / **+0.1672** 60D RankIC / **+0.97** ICIR | `amazon/chronos-bolt-small` 48M backbone, beta `0.70-0.77` (replay only) |

Walk-Forward Arena 44-ticker baseline (`2023-08-01..2026-08-21`, net-edge gated with IDX fees):

| Strategy | Total Return | Sharpe | Max DD | Win Rate | Trades |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Neural v001` | **+109.5%** | **0.79** | **-18.7%** | n/r | 239 |
| `LightGBM v001` | +68.9% | 0.59 | -44.4% | n/r | 348 |
| `Neural v002` | +55.6% | 0.49 | -23.7% | 51.3% | 379 |
| `XGBoost v001` | +29.1% | 0.35 | -33.6% | n/r | 106 |
| `Momentum 20D` | -26.6% | -0.80 | -42.1% | n/r | 697 |

*Historical IDX datasets carry upward survivorship bias toward currently listed issuers and do not yet model market-impact slippage on large orders in illiquid names.*

See the full 8-model purged leaderboard, fold details, and operations commands in [docs/README.md](docs/README.md).

## 60-Second Quick Start

```bash
# Build embedded Svelte 5 web bundle and Rust release binary
cd web && npm ci && npm run build && cd ..
cargo build --release -p folium-cli --offline

# Launch Spotify Dark terminal UI (auto-attaches to daemon, else local mode)
./target/release/folium tui

# Render any workspace snapshot without entering interactive mode
./target/release/folium tui --snapshot cmd

# Start loopback daemon (127.0.0.1:8000) and open the Svelte 5 web UI
./target/release/folium ui --port 8000
```

## Documentation Hub

- [docs/README.md](docs/README.md): system architecture diagram, 12-crate workspace layout, full OOS benchmarks, CLI and data operations reference, guardrails, Docker Compose, and verification gates.
- [ml_lab/kaggle/README.md](ml_lab/kaggle/README.md): 4-phase Kaggle GPU deep learning workflow (`neural_v002`, `idx_multimodal_dl_v2`, `idx_tsfm_master_v2`) and fail-closed importer contract.
- [spec/feature_spec.json](spec/feature_spec.json): canonical 29-feature schema contract shared between Rust (`folium-features`) and Python (`ml_lab`).
- [config/config.yaml](config/config.yaml): risk limits, initial capital, fees, and walk-forward settings.

The pre-Rust Python v7 codebase remains in git history at tag `archive/python-v7` (`git show archive/python-v7`).

## Disclaimer

For research, simulation, and informational use only. Algorithmic trading carries capital risk, particularly in emerging markets like IDX. Past results do not guarantee future performance.
