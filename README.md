<p align="center">
  <img src="docs/assets/folium-logo.svg" alt="Folium Terminal - Stability in Equity Investing" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-12_crates-000000?logo=rust&logoColor=white" alt="Rust 12 crates" />
  <img src="https://img.shields.io/badge/Svelte_5-Vite-FF3E00?logo=svelte&logoColor=white" alt="Svelte 5 Vite" />
  <img src="https://img.shields.io/badge/ONNX_Runtime-opset_15-005CED" alt="ONNX Runtime opset 15" />
  <img src="https://img.shields.io/badge/Chronos--Bolt-48M-4B32C3" alt="Chronos-Bolt 48M" />
  <img src="https://img.shields.io/badge/Exchange-IDX-1DB954" alt="Exchange IDX" />
  <img src="https://img.shields.io/badge/License-MIT-555555" alt="License MIT" />
</p>

Folium Terminal is a local, zero-leakage quantitative research and paper-execution terminal for the Indonesian Stock Exchange (IDX). It compiles into a single Rust binary with an **Obsidian Emerald** dual interface (Ratatui TUI and embedded Svelte 5 web UI) paired with an isolated Python/Kaggle ML lab gated by fail-closed ONNX parity checks.

## Philosophy, Vision & Mission

### Philosophy (Why *Folium*)

Named from the Latin *folium* (both a leaf and a ledger folio), Folium is built around one core conviction: **stability in equity investing**. Lasting returns come from steady growth anchored in strong roots, not speculative noise. Every workspace, model gate, and risk rule favors capital preservation, low-beta resilience (`0.70-0.77` realized bear-market beta), and verifiable out-of-sample evidence over hype.

### Vision

Make institutional-grade, leak-free quantitative equity research and disciplined risk control accessible on any local workstation for Indonesian stock market investors.

### Mission

1. **Protect downside before chasing upside:** Enforce IDX lot (100-share) and tick (*fraksi harga*) math, position/sector/drawdown caps, liquidity gating (`ADV20 >= Rp 1B/day`), an append-only ledger, and a one-key kill-switch (`K`) on every order path.
2. **Keep every signal honest and reproducible:** Gate every model through chronological `PurgedWalkForwardCV`, backward point-in-time joins, strict `production` versus `research` track isolation (`403 / ResearchTrackBlocked`), SHA-256 checksums, and CPU ONNX golden parity checks.
3. **Deliver calm, distraction-free clarity:** Present OHLC structure, KSEI institutional-vs-retail ownership flows, macro regimes, and probabilistic ONNX verdicts inside a fast, zero-cloud **Obsidian Emerald** terminal and loopback web interface.

## Product Showcase (Real Terminal Captures)

Rendered directly from the live release binary (`./target/release/folium tui --snapshot ...`) against `978,593` OHLCV bars covering `457` live IDX tickers (`2015-01-02..2026-12-23`):

<p align="center">
  <img src="docs/assets/screen-inspect.svg" alt="Folium Terminal 3:INSPECT real capture" width="100%" />
</p>
<p align="center"><sub><strong>3:INSPECT</strong>: Unicode Braille OHLC + volume + SMA20 chart, KSEI 12M flow delta bars, retail 4-pillar verdict, technicals, and live <code>neural_v002</code> ONNX probability distribution.</sub></p>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/screen-cmd.svg" alt="Folium Terminal 1:CMD real capture" width="100%" />
      <p align="center"><sub><strong>1:CMD</strong>: Live IDX watchlist, Braille spotlight curve, PIT fundamentals, risk guardrails, and 6-factor macro regime.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/screen-system.svg" alt="Folium Terminal 6:SYSTEM real capture" width="100%" />
      <p align="center"><sub><strong>6:SYSTEM</strong>: Real capture of the earlier 9-model <code>neural_v002</code> baseline (live registry now holds 12 models with <code>neural_v004</code> active in <code>production</code>), <code>403 RESEARCH LOCKED</code> isolation, <code>457/500</code> live coverage, and survivorship notice.</sub></p>
    </td>
  </tr>
</table>

## Why Folium Terminal

- **Native Rust speed:** Twelve workspace crates compile into one `folium` binary covering domain math, SQLite storage, canonical v1 (`29` flat) and v2.0.0 dual-input (`seq_in` + `tab_in`) feature engineering, dynamic ONNX Runtime inference, risk gating, execution, and backtesting, with zero Python dependency at runtime.
- **Obsidian Emerald dual UI:** High-contrast dark palette (`#121212` obsidian canvas, `#1DB954` emerald signal accent) shared across the Ratatui terminal UI and the embedded Svelte 5 web interface over loopback `127.0.0.1` against the same `folium-app` core and live WebSocket event stream.
- **Zero-leakage deep learning stack:** PyTorch ensembles and pretrained `amazon/chronos-bolt-small` (48M) pipelines train inside an isolated `ml_lab/` workflow using `PurgedWalkForwardCV`, backward `join_asof` joins, fold-local `RobustNorm` baked into ONNX graphs, and SHA-256 plus golden-vector import gates.
- **Institutional guardrails:** IDX lot and tick validation, global single-active-production promotion, `production` versus `research` track isolation (`403 / ResearchTrackBlocked`), configurable position/sector/drawdown limits, an append-only ledger, and a one-key kill-switch (`K`) lock down every order path.

## Inside the 6 Workspaces

| Key | Workspace | What you see and do |
| :--- | :--- | :--- |
| `1` | `CMD` | Market regime summary, macro snapshot, spotlight ticker Braille curve, KSEI ownership movers, and pinned kill-switch status |
| `2` | `SCAN` | IDX screener with PIT fundamentals, KSEI 12M smart-vs-retail ownership deltas, `ADV20 >= Rp 1B/day` liquidity filter, net-edge (`p_profit - p_loss`) conviction gating, and model signal ranking |
| `3` | `INSPECT` | Interactive Unicode Braille OHLC + volume + SMA20 chart with crosshair, KSEI 12M flow delta bars, live ONNX probability distribution (`LOSS` / `NEUTRAL` / `PROFIT`, plus `meta_confidence` and `uncertainty` on v2.0.0 models), and Gradient x Input feature driver bars |
| `4` | `PORTFOLIO` | Cash, holdings, mark-to-market P&L, lot/tick-validated paper order ticket, Vol-Kelly + hard-cap sizing preview, risk budget meters, and append-only ledger history |
| `5` | `BACKTEST` | Walk-Forward Arena replay with `ADV20 >= Rp 1B/day` gating, 5% participation cap, sqrt ADV market-impact slippage, ARA/ARB locks, Vol-Kelly sizing, `min_hold=5` / `max_pos=8` / `top-2/day` caps, `-5%` protective stop, Ulcer Index, Pain Ratio, and Deflated Sharpe Ratio |
| `6` | `SYSTEM` | Model registry (12 registered models), global single-active-production promotion (`folium promote <version_id>`), staged bundle inspection, risk policy settings, database health, survivorship notice, and one-key kill-switch toggle (`K`) |

## Verified Out-of-Sample Highlights

Chronological purged 4-fold walk-forward results (`label_end_date < test_start`, post-test embargo):

| Highlight | Track | Metric Summary | Runtime / Notes |
| :--- | :--- | :--- | :--- |
| `neural_v004` *(active)* | `production` | 0.5678 AUC / 0.3669 F1 / 0.9973 LogLoss *(Profile A 10D)* | `151.60 MiB` 10-member Dual-Scale ONNX (`v2.0.0` `seq_in` + `tab_in`), **48/48** golden parity (`5.96e-08`) |
| `neural_v002` *(archived)* | `production` | **0.7207** AUC / **0.5221** F1 / **0.9005** LogLoss *(v1 5D)* | `693 KB` ONNX 3-arch ensemble (Conv+GRU, TCN, Self-Attention + GRN) |
| `lightgbm_v001` *(staging)* | `production` | 0.6423 AUC / 0.4299 F1 / 0.9794 LogLoss *(v1 5D)* | Live ONNX opset 15 (`[batch, 29]`) |
| `xgboost_v001` *(archived)* | `production` | 0.6420 AUC / 0.4277 F1 / 0.9806 LogLoss *(v1 5D)* | Live ONNX opset 15 (`[batch, 29]`) |
| `idx_tsfm_master_v2` | `research` | 0.7290 AUC / **+0.1185** OOS RankIC / **+1.39** ICIR | Active snapshot replay (`5,974` rows), `amazon/chronos-bolt-small` 48M |
| `idx_tsfm_master_v1_edge` | `research` | 0.7278 AUC / **+0.1672** 60D RankIC / **+0.97** ICIR | `amazon/chronos-bolt-small` 48M backbone, beta `0.70-0.77` (replay only) |

*Note: `neural_v004` (`v2.0.0`) trains on Profile A (`10D +1.5 ATR14 TP / -3.0 ATR14 SL`, `ADV20 >= Rp 1B/day`, `close >= 200`, `min_breadth_50d = 0.45`), so its headline AUC/F1/LogLoss are not apples-to-apples comparable to the v1 `5D +/-3%` baselines.*

Walk-Forward Arena live stability-gated replay (ML models over 457 tickers with `ADV20 >= Rp 1B/day`, 5% ADV cap, sqrt market-impact slippage, ARA/ARB locks, Vol-Kelly sizing, `min_hold=5`, `max_pos=8`, `max_daily_entries=2`, `-5%` protective stop, no same-bar stop re-entry, IDX fees; `Momentum 20D` runs on 25 tickers with ADV/ARA-ARB/impact rules only):

| Strategy | Total Return | Sharpe | Max DD | Win Rate | Trades |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `XGBoost v001` | **+0.2%** | **0.03** | **-2.9%** | 44.8% | 116 |
| `LightGBM v001` | -4.2% | -0.33 | -7.5% | **45.2%** | 376 |
| `Neural v001` | -15.2% | -0.46 | -24.2% | 38.3% | 1,360 |
| `Momentum 20D` *(25-ticker baseline)* | -17.7% | -0.27 | -36.8% | 29.7% | 470 |
| `Neural v002` | -29.6% | -1.13 | -29.6% | 38.4% | 1,855 |

*Under unthrottled Layer 5+4+6 rules (before `min_hold=5`), `LightGBM v001` returned `+7.9%` (MaxDD `-16.5%`, Win `65.6%`) and `XGBoost v001` returned `+3.9%` (MaxDD `-4.8%`, Win `63.3%`), whereas `Neural v001/v002` lost `-35.8%` / `-25.5%` from heavy fee/impact turnover (`2,087` / `2,228` trades). Historical IDX datasets still carry upward survivorship bias toward currently listed issuers and use a simplified sqrt impact approximation rather than L2 order-book spreads.*

See the full 12-model registry, purged leaderboard, historical 44-ticker baseline, and operations commands in [docs/README.md](docs/README.md).

## 60-Second Quick Start

```bash
# Build embedded Svelte 5 web bundle and Rust release binary
cd web && npm ci && npm run build && cd ..
cargo build --release -p folium-cli --offline

# Launch Obsidian Emerald terminal UI (auto-attaches to daemon, else local mode)
./target/release/folium tui

# Render any workspace snapshot without entering interactive mode
./target/release/folium tui --snapshot cmd

# Start loopback daemon (127.0.0.1:8000) and open the Svelte 5 web UI
./target/release/folium ui --port 8000
```

## Documentation Hub

- [docs/README.md](docs/README.md): system architecture diagram, 12-crate workspace layout, full OOS benchmarks, CLI and data operations reference, guardrails, Docker Compose, and verification gates.
- [ml_lab/kaggle/README.md](ml_lab/kaggle/README.md): 5-track Kaggle GPU/TPU deep learning workflow (`neural_v002`, `idx_multimodal_dl_v2`, `idx_tsfm_master_v2`, Track 4 `neural_v003`/`neural_v004`, and Track 5 non-GRU `neural_v005`) and fail-closed importer contract.
- [spec/feature_spec_v2.json](spec/feature_spec_v2.json): dual-input `v2.0.0` schema contract (`seq_in [batch, 120, 12]` + `tab_in [batch, 48]`) shared between Rust (`folium-features` / `folium-ml`) and Python (`ml_lab`).
- [spec/feature_spec.json](spec/feature_spec.json): legacy `v1.0.0` canonical 29-feature schema contract shared between Rust (`folium-features`) and Python (`ml_lab`).
- [config/config.yaml](config/config.yaml): risk limits, initial capital, fees, and walk-forward settings.

The pre-Rust Python v7 codebase remains in git history at tag `archive/python-v7` (`git show archive/python-v7`).

## Disclaimer

For research, simulation, and informational use only. Algorithmic trading carries capital risk, particularly in emerging markets like IDX. Past results do not guarantee future performance.
