# Folium Terminal — Rust Runtime, Embedded Web GUI & Isolated ML Lab Design Specification

- **Product Name:** Folium Terminal (official product name; CLI binary `folium`)
- **Theme Spec:** Spotify Dark (`#121212` bg, `#181818` panel, `#242424`/`#282828` raised/border, `#FFFFFF`/`#B3B3B3`/`#727272` text, `#1DB954` accent, `#E22134` negative, `#E8B84B` warning)
- **Date:** 2026-12-28
- **Status:** Approved (Spotify Dark Theme + Wave 1 Snapshot Integration + Legacy Deferred Deletion)
- **Target Deployment:** Single-user local Linux (`x86_64`) workstation (personal quant trading workstation & academic thesis / Tugas Akhir reproducibility)
- **Supersedes (on cutover):** Fragmented naming (`Finance-Pro`, `Paperium`, `Quant Trading IDX v7` in runtime code), PyQt6 desktop GUI (`frontend/gui/`), Rich/Questionary TUI (`frontend/cli/`), in-process Python API/runtime (`app/`, `pipeline/`, `model/`, `shared/`)

---

## 1. Intent & Why

Today Finance-Pro / Folium Terminal is a monolithic Python application where `PyQt6`, `pyqtgraph`, `pandas`, `numpy`, `scipy`, `scikit-learn`, `xgboost`, `lightgbm`, `mlflow`, and `dvc` all execute inside a single OS process:

1. **Heavy runtime footprint & sluggish UX:** Cold startup takes 4–9 seconds, idle RSS sits at 350–650 MB (climbing to ~1.2 GB during LQ45 scans/backtests), `CandlestickItem.paint()` runs an uncached Python draw loop per hover event, and synchronous `gc.collect()` plus full-table SQLite scans (`get_latest_prices()` loading and pivoting all 119,266 rows of `prices`) stall the UI thread.
2. **Broken & disconnected architecture:** `app/api/main.py` (FastAPI) exposes REST/WebSocket routes that neither `frontend/gui/` nor `frontend/cli/` ever call (`0` HTTP/WS requests). Instead, frontends violate layer boundaries with 34 direct imports into `pipeline/` and `model/`, while GUI workers fail silently (`except Exception: pass`) due to drifted signatures (`save_prices(df, ticker)`, nonexistent `model.features` and `registry.list_models()`). The Rich TUI crashes on launch (`KeyPressReader` missing context manager) and displays hardcoded mocks.
3. **High-severity P0 financial & ML defects (`pembenahan.md`):**
   - `ExecutionEngine` accepts `0` and `-100` share quantities.
   - Slippage is deducted twice between `ExecutionEngine` and `PortfolioService`.
   - `PortfolioService` passes positive risk limits (`0.03`, `0.15`) to `RiskManager` expecting negative thresholds (`-0.03`, `-0.15`), while `max_sector_pct` and `max_portfolio_var_95` are never enforced.
   - `order_dialog.py` is fail-open on risk exceptions and executes orders with a synthetic `Rp 5,000` fallback price, swallowing persistence errors while reporting "Trade Executed".
   - Portfolio cash/positions/transactions live in RAM (`PortfolioService`) or non-atomic `user_profile.json`, and profile restore double-deducts cash.
   - Training and inference (`cli.py`, `scanner_service.py`) synthesize fake OHLCV (`high = close * 1.002`, `low = close * 0.998`, `volume = 1_000_000`), stack tickers alphabetically into positional splits, and suffer Triple Barrier sequence lookahead leakage (`entry_idx = idx - window_size + 1`) plus reversed `frac_diff_ffd` convolution weights — resulting in the current `xgboost_v001` production model scoring `AUC = 0.508` (worse than random).

**Goal of this redesign:** Move all operational services, quantitative engines, data ingestion, HTTP/WS daemon, and daily terminal/web UI to a fast, fail-closed **Rust runtime** (~22–40 MB daemon idle RSS, ~30–60 ms cold start, ~8–16 MB TUI client), porting verified deterministic logic slice-by-slice with [`erkamyaman/rust-anything`](https://github.com/erkamyaman/rust-anything), while isolating Python + Jupyter local ML research and training inside a dedicated **`ml_lab/`** workspace.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **Correctness & Fail-Closed Safety First:** Fix P0/P1 domain & ML defects before/during porting so no buggy behavior is locked into Rust golden gates: strictly positive IDX 100-share lots, single-counted slippage, fail-closed `PreTradeRiskGateway`, durable append-only SQLite financial ledger, zero TBL lookahead leakage, real OHLCV everywhere, and chronological multi-ticker purged walk-forward validation.
2. **Primary Rust TUI (`folium`):** Build a flicker-free `ratatui` + `crossterm` workstation adhering strictly to `context/DESIGN.md` Paperium Bloomberg-Claude v0.3 tokens, supporting automatic live-synced daemon mode (`● DAEMON`) and instant in-process fallback (`● LOCAL`).
3. **Simple High-Taste Embedded Web GUI (`folium ui`):** Serve a 4-view Svelte 5 + Tailwind v4 + TradingView Lightweight Charts v5 SPA embedded inside the Rust Axum binary via `rust-embed` (`127.0.0.1:8000`) for visual charting, scanner+order ticket, backtest curves, and portfolio overview.
4. **Isolated `ml_lab/` & Zero-Skew ONNX Bridge:** Isolate Python >=3.11 + `uv` + Jupyter + PyTorch (replacing TensorFlow/Keras) inside `ml_lab/`. Train production models directly on Rust-exported Parquet (`folium export-dataset`) for `0.0` train/serve feature skew, and export immutable ONNX bundles (`model.onnx` + `manifest.json` + `golden_vectors.json`) verified fail-closed by Rust `ort` at model load.
5. **Compile-Time Architecture Enforcement & Clean Legacy Removal:** Enforce strict layer boundaries via Cargo workspace crate DAGs, and cleanly deprecate/remove `frontend/gui/` (PyQt6), `frontend/cli/` (Rich), and PyInstaller packaging once parity is verified.

### Non-Goals
- Multi-user SaaS authentication, RBAC, or public internet hosting (single-user localhost workstation only).
- Real-money live IDX broker order routing in this milestone (execution stays `PAPER` / `SANDBOX` behind a clean `BrokerAdapter` trait; `LIVE` stays hard-disabled until real broker reconciliation, kill-switch, and integration tests are explicitly built).
- Native Tauri v2 desktop packaging in v1 (the embedded SPA design allows zero-rewrite Tauri wrapping later if ever desired).
- Replicating operational admin/training commands (`fetch`, `clean`, `features`, `train`, `models`, `scheduler`, `health`, log tailing) inside the Web GUI — those stay in the Rust TUI/CLI and `ml_lab` CLI.
- 1:1 behavioral porting of `app/optimization/portfolio_optimizer.py` (uses SciPy SLSQP over a non-smooth objective; portfolio optimization research remains in `ml_lab/` or is redesigned separately).

### Anti-Goals
- Running `rust-anything record` on unpatched buggy Python slices (would freeze lookahead bias, `0`-lot orders, and double slippage into Rust).
- Leaving any silent `except: pass`, synthetic fallback price (`Rp 5,000`), fake OHLCV (`±0.2%`), or `production -> staging` silent fallback anywhere in the runtime.
- AI-slop UI patterns: neon glows, drop shadows, rounded marketing cards, hero banners, emoji chrome (`🚀📊🔍💼`), white text on `#FF7517`/`#FFB000`, or placing numeric data tables inside light `#F6F4F4` paper cards.
- Linking the operational Rust binaries (`folium`, `folium-server`) to `libpython`, `.venv`, `mlflow`, `dvc`, or `PyQt6`.

---

## 3. Constraints & Domain Invariants

1. **Toolchain Bootstrap (`x86_64` Linux):** `rustc`, `cargo`, and `rust-anything` are not currently installed on the workstation; Phase 0 of implementation bootstraps Rust (`rustup`) and `rust-anything` (`cargo install rust-anything` or `npm install -g rust-anything`) plus `rust-anything doctor` verification.
2. **IDX Market & Lot Constraints:**
   - **Lot size:** 1 lot = 100 shares. `quantity_shares` must be a strictly positive integer (`> 0`) and an exact multiple of 100.
   - **IDX Tick-Size Fractions (Fraksi Harga):** Price validation/rounding enforces IDX brackets:
     - `< Rp 200`: tick `Rp 1`
     - `Rp 200 .. < Rp 500`: tick `Rp 2`
     - `Rp 500 .. < Rp 2,000`: tick `Rp 5`
     - `Rp 2,000 .. < Rp 5,000`: tick `Rp 10`
     - `>= Rp 5,000`: tick `Rp 25`
   - **Gocap & Liquidity Filter:** `blacklist.min_price >= 200`, `min_avg_volume >= 1_000_000` (configurable via `config/config.yaml`).
   - **IDX Transaction Cost Contract:** Buy commission `0.15%`, Sell commission `0.15%` + PPh final sell tax `0.10%` + BEI/KPEI levy `0.043%`, simulated slippage `0.05%`.
   - **WIB Trading Hours (`Asia/Jakarta`):** Session 1 `09:00–11:30 WIB`, Session 2 `13:30–16:00 WIB` (Mon–Fri, excluding IDX holidays; configurable holiday calendar rather than hardcoded 2024–2025 only).
3. **Exact Monetary Arithmetic & Single-Slippage Accounting:**
   - All cash, price, fee, and ledger values in SQLite use integer minor units `*_sen` (`1 IDR = 100 sen`, `i64`); in Rust memory they map to `rust_decimal::Decimal`.
   - **Single Accounting Contract:** `execution_price_sen = round_half_even(requested_price * (1 ± slippage_pct))`. Order cash impact is strictly `execution_price_sen * quantity_shares ± (commission_sen + tax_sen + levy_sen)`. `slippage_sen` is persisted on `fills` solely for execution-quality attribution and is **never** deducted from cash a second time.
4. **Data Continuity & Path Resolution:**
   - Existing `data/ihsg_trading.db` (~13 MB: `119,266` daily `prices` rows, `1,936` `intraday_ohlcv` rows) must be preserved in-place through non-destructive SQLite migrations (`CREATE INDEX`, `ALTER TABLE`).
   - Preserve dual-mode path resolution (`FOLIUM_HOME` env override → local repo root when `data/` and `config/config.yaml` exist → `~/.folium/` otherwise) and existing `config/config.yaml` keys.

---

## 4. Approaches Considered

| Dimension | Approach A — Unified Rust Workspace + Ratatui TUI + Embedded Web GUI + ONNX (Chosen) | Approach B — Rust TUI + Tauri v2 Desktop App + Pure-Rust GBDT | Approach C — 2-Stage Strangler-Fig Keeping PyQt6 in Stage 1 |
|---|---|---|---|
| **Daily UI Delivery** | Primary `ratatui` TUI (`folium`) + simple 4-view Svelte 5 / Lightweight Charts SPA compiled into `folium-server` via `rust-embed` (`folium ui` / `--app`) | Same TUI + Tauri v2 desktop binary wrapping the Web GUI via Linux WebKitGTK | Phase 1 refactors legacy PyQt6 widgets to call Rust HTTP API; Phase 2 deletes PyQt6 and builds new UI |
| **ML Inference Runtime** | Unified **ONNX (`ort`, opset 17)** supporting XGBoost, LightGBM, PyTorch LSTM, and PyTorch Autoencoder under one verification gate | Pure-Rust XGBoost JSON / LightGBM txt tree evaluator only | Same as A or B |
| **Memory & Startup** | Daemon **22–40 MB** idle RSS, **30–60 ms** cold start; TUI client **8–16 MB**; GUI runs in browser/Chromium tab (0–2 MB daemon overhead) | Daemon **12–24 MB** idle RSS, **15–35 ms** cold start; Tauri adds **45–90 MB** WebKitGTK processes | Retains **250+ MB** PyQt6/Python UI RSS throughout Phase 1 |
| **Linux & Chart Ergonomics** | 60–120 FPS Lightweight Charts on Chromium/Firefox, SSH-forwardable, zero WebKitGTK Wayland/NVIDIA bugs; zero-lock-in Tauri path later | Requires `libwebkit2gtk-4.1`, prone to Linux Wayland/NVIDIA DMABUF blank screens and wheel-zoom canvas jitter | Inherits existing PyQt6 `CandlestickItem` and thread-lifecycle debt |
| **Build & Scope Tradeoff** | Adds ~20 MB `libonnxruntime` distribution dependency and requires Chromium `--app` (or browser tab) for GUI | Smallest GBDT-only daemon, but locks out neural models (LSTM/AE) until ONNX is added later | Wastes substantial effort rewriting PyQt6 UI code slated for immediate deletion |

**Why Approach A wins:** It delivers the full 10–15x RAM reduction and <60 ms startup immediately without throwaway PyQt6 refactoring (eliminating Approach C's waste), avoids Linux WebKitGTK regressions while keeping Tauri v2 trivially optional later (beating Approach B), and supports both GBDT and PyTorch LSTM/Autoencoder thesis models through a single ONNX contract.

---

## 5. System Architecture & Unified Decisions

### 5.1 Repository & Cargo Workspace Layout

```text
Finance-Pro/
├── Cargo.toml                     # Workspace root (resolver = "2")
├── crates/
│   ├── folium-domain/             # L0: Pure types (Decimal, Lot, Tick, Order/Fill/LedgerEntry, RiskPolicy, Config)
│   ├── folium-storage/            # L1: SQLite WAL pools, migrations, market repo, ledger repo, registry repo
│   ├── folium-features/           # L1: Canonical 29 features, TBL, fracdiff, financial math, Parquet exporter
│   ├── folium-ml/                 # L1: Production-only ONNX (`ort`) loader, SHA-256 + schema-hash + golden gate
│   ├── folium-market-feed/        # L1: Async reqwest/WS feeds (Yahoo v8 + Binance), WIB scheduler, quote freshness
│   ├── folium-risk/               # L2: Unified fail-closed PreTradeRiskGateway + DriftMonitor
│   ├── folium-execution/          # L2: ExecutionEngine, TransactionCostModel, Ledger PositionManager, Broker trait
│   ├── folium-backtest/           # L2: Event Backtester, Momentum/MLSignal/Combiner, Metrics, Purged WF, Reports
│   ├── folium-app/                # L3: Application Service Facade (Data, Scanner, Portfolio, Backtest, Broker, Model)
│   ├── folium-server/             # L4 (bin): Axum REST + WS broadcast hub + embedded `web/dist` (`rust-embed`)
│   ├── folium-tui/                # L4 (bin/lib): Ratatui + Crossterm TUI (Daemon HTTP/WS + LocalEmbedded backends)
│   └── folium-cli/                # L4 (bin `folium`): Unified CLI (tui, ui, daemon, sync, backtest, export-dataset, ledger, migrate)
├── web/                           # Embedded Local Web GUI (Svelte 5 + TypeScript + Vite + Tailwind v4 + Lightweight Charts v5)
├── spec/                          # Git-tracked cross-language contract (`feature_spec.json`, `golden_*.parquet`)
├── ml_lab/                        # Completely isolated Python/Jupyter research & training project (`uv` managed)
├── data/
│   ├── ihsg_trading.db            # Market OHLCV / intraday / fundamentals cache
│   └── folium_state.db            # Durable financial ledger, orders, fills, risk audit, model registry v2
├── artifacts/
│   └── models/<version_id>/       # Immutable ONNX bundles (`model.onnx`, `manifest.json`, `golden_vectors.json`, `metrics.json`)
└── config/config.yaml             # Shared runtime parameters
```

### 5.2 Compile-Time Dependency DAG

Cargo crate boundaries permanently enforce unidirectional dependencies (preventing the 34 layer violations identified in `pembenahan.md`):

```text
L0: folium-domain (zero I/O, zero async, zero DB/HTTP)
      ▲
      ├── L1: folium-storage      -> [folium-domain]
      ├── L1: folium-features     -> [folium-domain]
      ├── L1: folium-ml           -> [folium-domain]
      └── L1: folium-market-feed  -> [folium-domain]
            ▲
            ├── L2: folium-risk      -> [folium-domain]
            ├── L2: folium-execution -> [folium-domain, folium-risk, folium-storage]
            └── L2: folium-backtest  -> [folium-domain, folium-features, folium-risk, folium-execution]
                  ▲
                  └── L3: folium-app -> [L0..L2]
                        ▲
                        ├── L4: folium-server -> [folium-domain, folium-app]
                        ├── L4: folium-tui    -> [folium-domain, folium-app (optional local feature)]
                        └── L4: folium-cli    -> [folium-domain, folium-app, folium-server, folium-tui]
```

- `folium-backtest` **never** depends on `folium-ml` directly; `MLSignalStrategy` and `WalkForwardValidator` accept predictions via dependency injection.
- `folium-tui` (in daemon mode) and `web/` communicate exclusively through `folium-server` HTTP/WS contracts, never touching SQLite or ML files directly.

### 5.3 Unified 2-DB SQLite WAL Topology

Splitting volatile market caches from durable financial state prevents SQLite write contention during market syncs, protects financial history from DVC/data resets, enables `synchronous=FULL` strictly for money/registry mutations, and establishes **one** registry (`data/folium_state.db`, retiring `artifacts/registry.db`).

#### A. Market DB (`data/ihsg_trading.db`)
`PRAGMA journal_mode=WAL; synchronous=NORMAL; busy_timeout=30000; foreign_keys=ON; mmap_size=67108864;`

```sql
CREATE TABLE IF NOT EXISTS prices (
    date       TEXT    NOT NULL,
    ticker     TEXT    NOT NULL,
    open       REAL    NOT NULL CHECK (open > 0),
    high       REAL    NOT NULL CHECK (high > 0),
    low        REAL    NOT NULL CHECK (low > 0),
    close      REAL    NOT NULL CHECK (close > 0),
    volume     INTEGER NOT NULL CHECK (volume >= 0),
    log_return REAL,
    PRIMARY KEY (date, ticker)
);
-- Eliminates full-table scan in get_latest_prices() and per-ticker range queries
CREATE INDEX IF NOT EXISTS idx_prices_ticker_date ON prices (ticker, date);

CREATE TABLE IF NOT EXISTS fundamentals (
    ticker         TEXT PRIMARY KEY,
    pe             REAL,
    pb             REAL,
    dividend_yield REAL,
    roe            REAL,
    der            REAL,
    eps            REAL,
    market_cap     REAL,
    sector         TEXT,               -- Replaces hardcoded Python get_sector_mapping()
    last_updated   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS intraday_ohlcv (
    timestamp  TEXT    NOT NULL,
    ticker     TEXT    NOT NULL,
    open       REAL    NOT NULL,
    high       REAL    NOT NULL,
    low        REAL    NOT NULL,
    close      REAL    NOT NULL,
    volume     INTEGER NOT NULL,
    PRIMARY KEY (timestamp, ticker)
);
CREATE INDEX IF NOT EXISTS idx_intraday_ticker ON intraday_ohlcv (ticker, timestamp);
```

*(Additive migration for existing `ihsg_trading.db`: `CREATE INDEX IF NOT EXISTS idx_prices_ticker_date`, `ALTER TABLE fundamentals ADD COLUMN sector TEXT` if absent, tracked in `ihsg_trading.db` `PRAGMA user_version`.)*

#### B. Durable State & Model Registry DB (`data/folium_state.db`)
`PRAGMA journal_mode=WAL; synchronous=FULL; busy_timeout=30000; foreign_keys=ON;`

```sql
CREATE TABLE IF NOT EXISTS schema_migrations (
    version    INTEGER PRIMARY KEY,
    name       TEXT NOT NULL,
    checksum   TEXT NOT NULL,
    applied_at TEXT NOT NULL
);

-- Atomic Model Registry v2 (single source of truth shared with ml_lab/)
CREATE TABLE IF NOT EXISTS model_version_seq (
    model_type TEXT PRIMARY KEY,
    next_num   INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS model_versions (
    version_id          TEXT PRIMARY KEY,              -- e.g. "xgboost_v001"
    model_type          TEXT NOT NULL CHECK (model_type IN ('xgboost', 'lightgbm', 'ensemble', 'autoencoder')),
    version_num         INTEGER NOT NULL,
    track               TEXT NOT NULL DEFAULT 'production'
                        CHECK (track IN ('production', 'research')),
    stage               TEXT NOT NULL DEFAULT 'staging'
                        CHECK (stage IN ('staging', 'production', 'archived', 'rejected')),
    runtime_format      TEXT NOT NULL DEFAULT 'onnx' CHECK (runtime_format IN ('onnx', 'pkl_legacy')),
    opset_version       INTEGER NOT NULL,
    bundle_dir          TEXT NOT NULL,                 -- relative to artifacts/, e.g. "models/xgboost_v001"
    manifest_sha256     TEXT NOT NULL,
    artifact_sha256     TEXT NOT NULL,
    feature_schema_hash TEXT NOT NULL,                 -- SHA-256 of canonical spec/feature_spec.json
    created_at          TEXT NOT NULL,
    promoted_at         TEXT,
    oos_f1_macro        REAL,
    oos_auc_ovr         REAL,
    oos_log_loss        REAL,
    description         TEXT NOT NULL DEFAULT '',
    metrics_json        TEXT NOT NULL DEFAULT '{}',
    config_json         TEXT NOT NULL DEFAULT '{}',
    tags_json           TEXT NOT NULL DEFAULT '[]',
    UNIQUE (model_type, version_num)
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_production_per_type
    ON model_versions (model_type) WHERE stage = 'production';
CREATE INDEX IF NOT EXISTS idx_model_type_stage
    ON model_versions (model_type, stage, created_at DESC);

CREATE TABLE IF NOT EXISTS promotion_audit_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    version_id TEXT NOT NULL REFERENCES model_versions(version_id),
    from_stage TEXT,
    to_stage   TEXT NOT NULL,
    actor      TEXT NOT NULL,
    reason     TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

-- Accounts & Durable Append-Only Trade Ledger (Agent call: PAPER simulation + hard-disabled LIVE stub; unused SANDBOX/DEMO retired per BrokerService stub audit & P0.4 no-synthetic rule)
CREATE TABLE IF NOT EXISTS accounts (
    account_id       TEXT PRIMARY KEY,
    name             TEXT NOT NULL,
    mode             TEXT NOT NULL CHECK (mode IN ('PAPER', 'LIVE')),
    currency         TEXT NOT NULL DEFAULT 'IDR',
    initial_cash_sen INTEGER NOT NULL CHECK (initial_cash_sen >= 0),
    created_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    order_id            TEXT PRIMARY KEY,              -- UUIDv7
    idempotency_key     TEXT NOT NULL UNIQUE,
    account_id          TEXT NOT NULL REFERENCES accounts(account_id),
    ticker              TEXT NOT NULL CHECK (length(trim(ticker)) > 0),
    side                TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
    order_type          TEXT NOT NULL DEFAULT 'MARKET' CHECK (order_type IN ('MARKET', 'LIMIT')),
    quantity_shares     INTEGER NOT NULL CHECK (quantity_shares > 0 AND quantity_shares % 100 = 0),
    requested_price_sen INTEGER NOT NULL CHECK (requested_price_sen > 0),
    price_source        TEXT NOT NULL,
    price_timestamp     TEXT NOT NULL,
    status              TEXT NOT NULL CHECK (status IN ('PENDING', 'FILLED', 'REJECTED', 'CANCELLED')),
    reject_reason       TEXT,
    strategy_id         TEXT,
    model_version_id    TEXT REFERENCES model_versions(version_id),
    created_at          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_orders_account_time ON orders (account_id, created_at DESC);

CREATE TABLE IF NOT EXISTS fills (
    fill_id             TEXT PRIMARY KEY,              -- UUIDv7
    order_id            TEXT NOT NULL UNIQUE REFERENCES orders(order_id),
    account_id          TEXT NOT NULL REFERENCES accounts(account_id),
    ticker              TEXT NOT NULL,
    side                TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
    quantity_shares     INTEGER NOT NULL CHECK (quantity_shares > 0 AND quantity_shares % 100 = 0),
    execution_price_sen INTEGER NOT NULL CHECK (execution_price_sen > 0),
    commission_sen      INTEGER NOT NULL CHECK (commission_sen >= 0),
    tax_sen             INTEGER NOT NULL DEFAULT 0 CHECK (tax_sen >= 0),
    levy_sen            INTEGER NOT NULL DEFAULT 0 CHECK (levy_sen >= 0),
    slippage_sen        INTEGER NOT NULL DEFAULT 0 CHECK (slippage_sen >= 0), -- audit only
    executed_at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_fills_account_time ON fills (account_id, executed_at DESC);

CREATE TABLE IF NOT EXISTS ledger_entries (
    seq            INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_id       TEXT NOT NULL UNIQUE,
    account_id     TEXT NOT NULL REFERENCES accounts(account_id),
    fill_id        TEXT REFERENCES fills(fill_id),
    entry_type     TEXT NOT NULL CHECK (entry_type IN (
                       'DEPOSIT', 'WITHDRAWAL', 'POSITION_SEED',
                       'BUY_NOTIONAL', 'SELL_PROCEEDS',
                       'COMMISSION', 'TAX', 'LEVY', 'ADJUSTMENT'
                   )),
    ticker         TEXT,
    shares_delta   INTEGER NOT NULL DEFAULT 0,
    cash_delta_sen INTEGER NOT NULL DEFAULT 0,
    unit_price_sen INTEGER,
    notes          TEXT NOT NULL DEFAULT '',
    created_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ledger_account_seq ON ledger_entries (account_id, seq);

-- Daily NAV & High-Water-Mark checkpoints (Agent call: O(1) drawdown/daily-loss & 30D equity curve; rebuildable from ledger_entries)
CREATE TABLE IF NOT EXISTS nav_snapshots (
    account_id          TEXT NOT NULL REFERENCES accounts(account_id),
    date                TEXT NOT NULL,
    cash_sen            INTEGER NOT NULL,
    market_value_sen    INTEGER NOT NULL,
    nav_sen             INTEGER NOT NULL,
    high_water_mark_sen INTEGER NOT NULL,
    PRIMARY KEY (account_id, date)
);

CREATE TRIGGER IF NOT EXISTS trg_ledger_no_update BEFORE UPDATE ON ledger_entries
BEGIN SELECT RAISE(ABORT, 'ledger_entries is append-only'); END;
CREATE TRIGGER IF NOT EXISTS trg_ledger_no_delete BEFORE DELETE ON ledger_entries
BEGIN SELECT RAISE(ABORT, 'ledger_entries is append-only'); END;
CREATE TRIGGER IF NOT EXISTS trg_fills_no_update BEFORE UPDATE ON fills
BEGIN SELECT RAISE(ABORT, 'fills is append-only'); END;
CREATE TRIGGER IF NOT EXISTS trg_fills_no_delete BEFORE DELETE ON fills
BEGIN SELECT RAISE(ABORT, 'fills is append-only'); END;

CREATE TABLE IF NOT EXISTS risk_audit_log (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id   TEXT NOT NULL REFERENCES accounts(account_id),
    event_type   TEXT NOT NULL,
    severity     TEXT NOT NULL CHECK (severity IN ('INFO', 'WARNING', 'CRITICAL')),
    ticker       TEXT,
    metric_value REAL,
    threshold    REAL,
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at   TEXT NOT NULL
);
```

- **State Replay & Legacy Migration (`folium migrate`):**
  - On startup, `PositionManager` replays `ledger_entries` in `seq` order inside `folium_state.db` to reconstruct exact cash balance (`cash_sen`), holdings, average cost basis, and realized P&L, updating `nav_snapshots` checkpoints.
  - `folium migrate` runs once idempotently to: (a) convert existing `user_profile.json` into an initial `DEPOSIT` (`rdn_balance`) + `POSITION_SEED` rows (`cash_delta_sen = 0`, permanently fixing double cash deduction) and copy UI settings into atomically written `preferences.toml` (`temp -> fsync -> os.replace`); (b) seed `fundamentals.sector` in `ihsg_trading.db` from legacy `pipeline/universe.py::get_sector_mapping()` so sector risk checks work out of the box (Agent call); and (c) migrate legacy rows from `artifacts/registry.db` marked `runtime_format='pkl_legacy', stage='archived'` so legacy pickle files are never loaded in production.

### 5.4 Daemon Server, Local Auth & API Contract (`folium-server`)

- **Bind Address:** `127.0.0.1:8000` by default (configurable via `--port` / `FOLIUM_PORT` / `config.yaml`). Never binds `0.0.0.0` unless explicitly requested.
- **Local Ephemeral Auth & Strict CORS (Agent call):**
  - Closes the current security hole (`allow_origins=["*"]` + `allow_credentials=True` + unauthenticated `/trade` mutations).
  - On daemon startup, `folium-server` generates a 256-bit random session token written atomically to `<folium_home>/daemon.token` (POSIX permissions `0600`) and cleans it up on graceful shutdown.
  - `folium-tui` and `folium-cli` read `<folium_home>/daemon.token` and send `Authorization: Bearer <token>` on REST and WebSocket upgrade requests.
  - `folium ui` opens `http://127.0.0.1:8000/auth/bootstrap?token=<ephemeral>`, which sets an `HttpOnly; SameSite=Strict` session cookie and redirects to `/`.
  - CORS allows only `http://127.0.0.1:<port>` and `http://localhost:<port>` (plus Vite dev origin `http://127.0.0.1:5173` in debug builds).
- **Endpoints & Fail-Closed Execution Flow:**
  - `GET /health` → `{ status, service, api_version, mode, ws_clients, db_ok, prod_model }`
  - `WS /ws/events` → JSON stream powered by `tokio::sync::broadcast`: `PriceTick`, `OrderFilled`, `PortfolioUpdated`, `RiskAlert`, `BacktestProgress`, `SyncProgress`, `SystemMetrics` (plus `PING`/`PONG` heartbeat).
  - `GET /api/v1/data/{status, tickers, ohlcv/{ticker}, prices/latest, fundamentals/{ticker}}`
  - `POST /api/v1/scanner/{momentum, combined}` (uses real OHLCV + production ONNX model; rejects if no production model exists when `mode=combined|ml`, unless explicitly running momentum-only)
  - `POST /api/v1/backtest` (runs async or sync job with sanitized finite floats; `Inf`/`NaN` serialized as `null` — never crashes JSON)
  - `POST /api/v1/orders/preview` → evaluates `PreTradeRiskGateway` + IDX tick/lot/cost math and returns `{ verdict: "APPROVED" | "REJECTED", reasons: [...], cost_breakdown, post_trade_risk, preview_token, expires_at }`.
  - `POST /api/v1/orders` → requires `idempotency_key` + valid non-expired `preview_token`, re-evaluates `PreTradeRiskGateway` inside SQLite `BEGIN IMMEDIATE` transaction, writes `orders` + `fills` + `ledger_entries`, broadcasts `OrderFilled` & `PortfolioUpdated`, and only returns HTTP `200/201` after DB commit succeeds. (Legacy unsafe `POST /api/v1/portfolio/trade` is retired.)
  - `GET /api/v1/portfolio/{summary, history}` (computes true `total_unrealized_pnl` from `ledger` + latest DB/live quotes)
  - `GET/POST /api/v1/broker/*`, `GET/POST /api/v1/models/*`, `POST /api/v1/jobs/sync`
  - **Wave 1 Snapshot Read-Only Endpoints (`data/folium_snapshot.db` `?mode=ro`; returns `{ available: false }` gracefully when absent):**
    - `GET /api/v1/snapshot/meta`
    - `GET /api/v1/snapshot/ksei/{symbol}`
    - `GET /api/v1/snapshot/screener`
    - `GET /api/v1/snapshot/macro`
  - **Research-Track Hard-Lock (`403 Forbidden`):** `POST /api/v1/orders` (when carrying a `research` `model_version_id`) and `POST /api/v1/models/{id}/promote` reject any `track != "production"` model fail-closed.

### 5.5 Market Data Ingestion (`folium-market-feed` + `ml_lab/` Ingest Helper)

- **Pure Rust (`reqwest` + `tokio-tungstenite`):**
  - **Binance Futures/Spot (`crypto_fetcher` equivalent):** 100% pure Rust via public REST `/fapi/v1/klines` and WS `wss://fstream.binance.com`. Retires `ccxt` dependency.
  - **Yahoo Finance OHLCV (daily & 1h intraday):** Async `reqwest` client targeting Yahoo `/v8/finance/chart/{ticker}` with bounded concurrency, exponential backoff retries, and quote freshness timestamps (`price_source`, `price_timestamp`).
  - **WIB Scheduler:** Structured `tokio` tasks with `tokio_util::sync::CancellationToken`, honoring JATS trading hours (`09:00–16:00 WIB`), real retry counters, and automatic incremental `log_return` repair (querying prior close `< min(batch_date)` inside SQLite).
- **Thin Python Fallback Helper (`ml_lab/src/ml_lab/ingest/`):**
  - Keeps `yfinance` inside `ml_lab/` strictly as an optional offline CLI tool for crumb-heavy fundamentals (`/quoteSummary`) and corporate-action/split/dividend backfills, writing directly to `data/ihsg_trading.db` under WAL. Operational Rust runtime never spawns or depends on Python for daily OHLCV/price operations.

---

## 6. `erkamyaman/rust-anything` Incremental Migration & Verification Strategy

`rust-anything` verifies Rust ports by recording real Python execution traces and gating Rust outputs against them (`worth-it` → `analyze` → `record` → `port` → `diff` → `gate`).

### 6.1 Phase 0 — Mandatory Pre-Record Python Fixes
Running `rust-anything record` before closing these P0/P1 defects would lock buggy financial and ML behavior into Rust golden tests. Fix these **first** in Python:

| ID | Target Files | Defect | Required Pre-Record Fix |
|---|---|---|---|
| **P0.1** | `app/execution/execution_engine.py`, `position_manager.py` | Only checks `qty % 100 == 0` -> accepts `0`, `-100`, non-finite/`<=0` prices, empty ticker | Enforce `isinstance(qty, int) and qty > 0 and qty % 100 == 0`, finite `price > 0`, valid non-empty ticker |
| **P0.2** | `shared/features/feature_builder.py`, `triple_barrier.py` | `build_ml_dataset()` sets `entry_idx = idx - window_size + 1` (sequence lookahead); TBL slices `horizon - 1` bars and overrides earlier hits if a later day hits both barriers | Set `entry_idx = idx`, drop rows lacking full `tbl_horizon`, slice exact `[t+1 .. t+horizon]`, evaluate chronologically day-by-day returning `(label, touch_idx)` |
| **P0.3** | `shared/features/fractional_diff.py` | `np.dot(weights, values)` applies `w_0=1.0` to the *oldest* bar; `find_min_adf_d` uses `ln(price)` while `transform` uses raw `price` | Reverse `weights[::-1]`, transform `ln(close)` consistently, freeze `(d, threshold, weight_len)` |
| **P1.1** | `app/execution/execution_engine.py`, `portfolio_service.py` | `exec_price` includes slippage AND `cost` deducts `slippage_cost` a second time | Unify on single-slippage accounting matching `TransactionCostModel` |
| **P1.7** | `pipeline/storage.py` | Incremental `save_prices()` sets first batch row `log_return = NULL` | Query prior close `< min(batch_date)` from SQLite before computing `log_return` |
| **P1.6 / ML** | `app/backtest/walk_forward.py`, `app/services/scanner_service.py`, `cli.py` | Stacked ticker positional split leaks dates across tickers; scanner/trainer fabricate `±0.2%` OHLCV | Split by global chronological dates with `purge >= tbl_horizon`; feed real OHLCV from `ihsg_trading.db` |

### 6.2 Ordered `rust-anything` Porting Slices
1. **Slice 1 (Pilot): `shared/financial_math/` → `folium-features::math`**
   - Pure stateless math (`sharpe_ratio`, `sortino_ratio`, `max_drawdown`, `DCFValuation`, `CashflowMetrics`). Target tolerance: `Decimal("0.01")` for IDR math, `1e-12` for float ratios. Validates the full `rust-anything` harness end-to-end.
2. **Slice 2: `shared/features/` → `folium-features`**
   - Technical features (after fixing real OHLCV `typical_price = (H+L+C)/3`, `atr_ratio` epsilon, `ddof=1` rolling std, `ewm(adjust=False)` MACD), `TripleBarrierLabeler`, `FractionalDifferencer`, `fundamental_features`. Gate tolerance: `< 1e-6` and identical `NaN`/warmup masks.
3. **Slice 3: `app/backtest/` → `folium-backtest`**
   - `transaction_cost.py`, `metrics.py`, `benchmark_runner.py`, `backtester.py` (excluding `walk_forward.py` which is replaced by purged date-panel CV). Exact trade log, cash conservation, equity curve, and metric parity (`j_value`, `calmar_ratio`, `profit_factor`).
4. **Slice 4: `app/strategies/` → `folium-backtest::strategies`**
   - `momentum_strategy.py`, `ml_signal_strategy.py`, `signal_combiner.py`. Exact `{-1, 0, 1}` signal matrix parity.
5. **Slice 5: `app/execution/execution_engine.py` + `drift_monitor.py` → `folium-execution` / `folium-risk`**
   - Deterministic fill cost/lot logic and drawdown/concentration drift events.

### 6.3 Greenfield Rust Components (Do NOT 1:1 Port)
- **`folium-storage`:** 2-DB SQLite WAL schema, migration runner (`schema_migrations`), atomic `BEGIN IMMEDIATE` repositories, append-only ledger replay.
- **`folium-risk` (`PreTradeRiskGateway`):** Fail-closed pre-trade checks enforcing projected post-trade `max_position_pct`, `max_sector_pct` (mapping tickers without fundamental sector to `"Unclassified"` capped at 30% [Agent call]), available cash + fees, historical 95% VaR (`max_portfolio_var_95`, computed from weighted constituent 252-day historical returns in `ihsg_trading.db`, failing closed if any constituent has `< 20` price bars [Agent call]), `daily_loss_limit`, `max_drawdown_stop`, IDX tick fractions, quote staleness TTL, and kill-switch lock. **Directional rule (grounded in `user_profile.json`):** when portfolio concentration/sector/drawdown/daily-loss limits are already breached, risk-reducing `SELL` orders (up to held shares) remain allowed while risk-increasing `BUY` orders are blocked. Any engine/DB error disables execution.
- **`folium-storage` & Cleaning/Filtering Rules:** Raw `prices` in `ihsg_trading.db` are never mutated into synthetic flat `O=H=L=C` forward-fill bars; invalid bars (`O/H/L/C <= 0`, `high < low`, `volume < 0`) are rejected/flagged on ingest, and mass-anomaly dates (`>25%` across `>50%` of tickers) are dropped at read/export time (Agent call). `BlacklistFilter` removes the `SRIL.JK`/`WIKA.JK` contradiction and runs as a rolling 20-day point-in-time liquidity filter per date during `export-dataset` and `folium-backtest` to eliminate survivorship bias (Agent call).
- **`folium-ml`:** Production-only ONNX (`ort`) loader, SHA-256 verification, `feature_schema_hash` verification, and startup `golden_vectors.json` self-check.
- **`folium-server`, `folium-market-feed`, `folium-tui`, `web/`:** Async Tokio/Axum daemon, real WebSocket broadcast hub, Binance/Yahoo Rust feeds, Ratatui TUI, and embedded Svelte Web GUI.

---

## 7. Primary Interface — Rust TUI (`crates/folium-tui`)

### 7.1 Stack & TTY Safety
- **Crates:** `ratatui` (differential cell buffer — zero flicker), `crossterm` (`event-stream` raw mode + alternate screen + mouse scroll), `tokio::select!` (keyboard/mouse stream + `DomainEvent` broadcast + 1 Hz clock/metrics ticker; `~0%` idle CPU), `reqwest` + `tokio-tungstenite` (daemon mode), `rust_decimal`, `unicode-width`.
- **RAII `TerminalGuard` & Panic Hook:** Installed before entering raw mode so panics, `SIGINT`, or `SIGTERM` always restore cursor and terminal state cleanly.
- **Non-TTY Pre-Flight (`std::io::IsTerminal`):** If `stdin` or `stdout` is not a TTY, refuse raw mode and exit with code `2` + actionable stderr (`"folium tui requires an interactive TTY..."`). Support `--snapshot <view>` via `ratatui::backend::TestBackend` for headless/CI verification.
- **Color Fallback:** Truecolor RGB default, deterministic 256-color fallback, and full `NO_COLOR` support preserving dual-coding glyphs (`▲ ▼ ● ⚠ ✖`).

### 7.2 Dual-Mode `TerminalBackend` (Auto-Discovery + Live Sync)
`crates/folium-tui` programs against an async `TerminalBackend` trait with two implementations:
1. **`DaemonClientBackend` (`● DAEMON`):** Connects via `http://127.0.0.1:8000` + `ws://127.0.0.1:8000/ws/events` using `<folium_home>/daemon.token`. Keeps TUI and Embedded Web GUI 100% live-synchronized via the daemon's single-writer ledger and broadcast hub. On WebSocket drop, displays `⚠ RECONNECTING`, retries with exponential backoff, and **hard-locks order submission (fail-closed)** until resynced.
2. **`LocalEmbeddedBackend` (`● LOCAL`):** Links `folium-app` directly inside `folium` binary using WAL SQLite (`busy_timeout=30000`) for `<30 ms` cold start with no running daemon required.
- **Resolution:** Default `folium` / `folium tui` probes `GET http://127.0.0.1:8000/health` (150 ms timeout) → attaches `DaemonClientBackend` if online, else boots `LocalEmbeddedBackend`. Overrides: `--daemon` (fail if offline), `--local`, `--url <addr>`.

### 7.3 Visual Craft & Workspace Map (Spotify Dark Theme)
- **Strict Tokens (`theme.rs`):** `#121212` (`bg`), `#181818` (`panel`), `#242424` / `#282828` (`raised` / alternating row), `#282828` (`border`), `#535353` (`border-strong`), `#FFFFFF` (`text-primary`), `#B3B3B3` (`text-secondary`), `#727272` (`text-muted`), `#1DB954` + `#000000` (`accent`/`on-accent` active tab, focused border/bar `▎`, primary CTA, BUY, positive; hover `#1ED760`), `#E22134` + `#FFFFFF` (`negative`/`on-negative` SELL, loss, error, risk breach), `#E8B84B` + `#121212` (`warning`/`on-warning` warnings, `FX` flag, `⚠ RESEARCH AS-OF 2026-12-28` tag). Zero decorative emojis; zero nano-nano blue/cyan/purple/orange rainbow; `▲`/`▼`/`●` dual-coding everywhere.
- **2-Line Chrome + 1-Line Footer:**
  - Row 1: `FOLIUM` | Mode pill (`● DAEMON` / `● LOCAL` / `● PAPER`) | Tabs `[1]CMD [2]SCAN [3]INSPECT [4]PORTFOLIO [5]BACKTEST [6]SYSTEM` | `JATS S1 ●` + WIB clock.
  - Row 2 (toggleable `T`): Live mono Ticker Tape (`IHSG`, `LQ45`, held tickers with `▲`/`▼`).
  - Footer: Active alert or `:` / `/` inline prompt | `RAM 14MB | JOBS 0 | [o]Order [/]Jump [?]Help [q]Quit`.
- **6 Live Workspaces (zero mock screens; missing data shows `—` + action hint):**
  1. `[1] CMD`: Live Watchlist table + `RiskManager` gauges (DD, daily loss, concentration, kill-switch) + JATS window + live Ledger Portfolio snapshot & setup checklist.
  2. `[2] SCAN`: Live Alpha Scanner table (≤8 columns, `Ticker → Signal Chip → Price → Score → Stop Loss → Take Profit → R:R`) + model consensus + Paper Card rationale with mandatory `"Simulasi sudut pandang. Bukan nasihat investasi."`.
  3. `[3] INSPECT`: Native `ratatui` half-block candlestick (`▀▄█│`) + volume histogram + Braille SMA/EMA overlays + crosshair scrubbing (`←`/`→`), Fundamentals pane, Technicals + real ML class probabilities + Hour-0 Intraday (`09:00–11:00 WIB`), optional `w` to open browser chart only on explicit request.
  4. `[4] PORTFOLIO`: Exact `Decimal` NAV summary + 30D Braille equity curve + Holdings table (`Ticker → Signal → Position Size → Avg/Last → P&L (%) → Drawdown → Sharpe`) + append-only Transaction Ledger (`e` exports CSV) + live rolling correlation/sector risk alerts.
  5. `[5] BACKTEST`: Inline config bar (`c`) + streaming progress (>2s only) + Strategy vs IHSG metrics + Walk-Forward fold table + dual Braille OOS Equity & Underwater Drawdown charts (`e` exports HTML/JSON/CSV).
  6. `[6] SYSTEM`: Sub-tabs (`[`/`]`) for Model Registry (`folium_state.db`, promote/demote), Broker & Paper Gateway status, and SQLite/Scheduler/Log diagnostics.
- **Global `[o]` Order Ticket Modal (Fail-Closed):** Auto-fills active ticker, enforces IDX tick fractions & 100-share lots, queries `/api/v1/orders/preview` (or local `PreTradeRiskGateway`) on every change, hard-locks Submit unless `verdict == APPROVED` + quote fresh + backend healthy, and executes via 2-step confirmation carrying `preview_token` + `idempotency_key`.

---

## 8. Secondary Interface — Embedded Local Web GUI (`web/` via `rust-embed`)

### 8.1 Stack & Delivery
- **Stack:** **Svelte 5 + TypeScript + Vite + Tailwind CSS v4 + TradingView Lightweight Charts v5** (~45 KB gzipped canvas engine, 60–120 FPS). Self-hosted WOFF2 fonts (`JetBrains Mono`, `IBM Plex Sans Condensed`, `Newsreader`) bundled inside `web/dist/` (~150–250 KB total gzipped) and compiled directly into `folium-server` via `rust-embed` (zero external CDN requests at runtime).
- **Launch (`folium ui`):** Starts `folium-server` if not already running on `127.0.0.1:8000` (or attaches to existing daemon), prints URL, and opens `http://127.0.0.1:8000/auth/bootstrap?token=...` in the default browser (or Chromium `--app=http://127.0.0.1:8000/...` when `--app` is passed).

### 8.2 Anti-Slop Design Discipline (Spotify Dark Theme)
- **Strict Spotify Dark Palette:** `--bg: #121212`, `--panel: #181818`, `--raised: #242424`, `--border: #282828`, `--border-strong: #535353`, `--text-primary: #FFFFFF`, `--text-secondary: #B3B3B3`, `--text-muted: #727272`, `--accent: #1DB954` (hover `#1ED760`, `--on-accent: #000000`), `--negative: #E22134` (`--on-negative: #FFFFFF`), `--warning: #E8B84B` (`--on-warning: #121212`), `2px` sharp radius everywhere (`9999px` only for live connection dot), **zero box shadows**, zero marketing chrome, zero decorative emojis.
- **Typography & Controls:** Monospace (`tabular-nums`) for numeric tables and KPIs; clean sans-serif for navigation/labels/forms. One primary `#1DB954` CTA (`--on-accent: #000000`) per screen; `2px solid #1DB954` `:focus-visible` ring; mandatory `▲`/`▼`/`●` dual-coding on every direction color.
- **Fixed `100dvh` Zero-Page-Scroll Shell:**
  - `40px` Command Bar (`FOLIUM` wordmark, 4 view tabs with hotkeys `1`–`4`, `/` or `Ctrl+K` quick ticker jump, connection/JATS status pill + WIB clock — no RAM/thread clutter).
  - `26px` Ticker Tape strip.
  - `calc(100dvh - 66px)` workspace split with hairline `1px` borders and equal outer edges.

### 8.3 Exactly 4 Focused Views
1. **`/` Chart & Tape (75% / 25%):** Full-height Lightweight Charts candlestick + linked volume histogram (`#2EE06D`/`#FF5C5C` on `#0B0A09` with `#2E2A26` grid), timeframe pills (`1D/1W/1M/1Y/ALL`), `SMA5`/`SMA20`/`VWAP` toggles, crosshair OHLCV readout; right rail holds keyboard-navigable watchlist + `#F6F4F4` **Paper Card** showing ML stance chip (5-dot bar), `Newsreader` rationale, and `"Simulasi sudut pandang. Bukan nasihat investasi."`.
2. **`/scanner` Scanner + Docked Order Ticket (65% / 35%):** Dense ≤8-column scanner table (`Ticker → Signal/Action → Price → Score → Stop Loss → Take Profit → R:R`) synced via WebSocket; clicking a row pre-fills the right-hand fail-closed IDX Order Ticket (lot size, IDX tick validation, live preview breakdown, single `#FF7517` `Submit Order` button).
3. **`/backtest` Backtest Lab:** `48px` inline config strip + `Run Backtest` CTA → synchronized Lightweight Charts **NAV vs IHSG Equity Curve** + **Underwater Drawdown Area (`#FF5C5C`)** → hairline-divided flat metrics strip (`Total Return`, `CAGR`, `Sharpe`, `Sortino`, `Max DD`, `Profit Factor`) + scrollable trade log.
4. **`/portfolio` Portfolio & Risk (65% / 35%):** Top NAV/RDN/Unrealized-P&L summary strip, holdings table in strict `DESIGN.md` order (`Ticker → Signal/Action → Position Size → P&L (%) → Drawdown → Sharpe Ratio`), sector allocation bars using `DESIGN.md` Chart Palette, risk limit checks, and `#F6F4F4` daily portfolio Paper Card.

---

## 9. Isolated Python/Jupyter ML Lab (`ml_lab/`) & ONNX/Parquet Bridge

### 9.1 Workspace Isolation
- `ml_lab/` is a standalone `uv`-managed Python `>=3.11` project (`ml_lab/pyproject.toml`, `ml_lab/uv.lock`, `ml_lab/.venv/`) completely separated from Rust builds and runtime execution.
- Contains: `configs/`, `data/` (gitignored Rust-exported Parquet snapshots), `mlruns/` (optional MLflow), `notebooks/` (4 clean EDA/GBDT/PyTorch LSTM+AE/ONNX-parity notebooks), `src/ml_lab/{data,features,labeling,validation,models,export,registry,ingest,cli.py}`, and `tests/`.
- **PyTorch unifies neural models:** Replace TensorFlow/Keras (`model/autoencoder.py`, `model/ensemble.py`) with PyTorch (`nn.Module`) to remove protobuf conflicts and standardize ONNX export. Remove `dvc` from runtime dependencies.

### 9.2 Mandatory Fixes in the Training Pipeline
1. **Real OHLCV Panel:** Load real `(date, ticker, open, high, low, close, volume)` from Rust-exported Parquet or `?mode=ro` `ihsg_trading.db`; validate `close > 0`, `open > 0`, `high >= max(open, close)`, `low <= min(open, close)`, `volume >= 0`. Drop/flag invalid bars instead of inventing `±0.2%` bounds.
2. **TBL Exact Horizon & Chronological Barrier Scan:** Inspect exact `[t+1 .. t+horizon]` bars (requiring full horizon availability), loop day-by-day chronologically so an unambiguous Day-1 TP/SL hit is never overridden by a later both-hit day, and return `(label, touch_idx)` so `label_end_date` is known for purging.
3. **Zero Sequence Leakage:** Set `entry_idx = idx` (end of feature sequence) and assert `max(feature_window_dates) <= entry_date < min(label_window_dates)`.
4. **Fixed `frac_diff_ffd`:** Reverse weights (`weights[::-1]`) before dot product, compute consistently on `ln(close)`, freeze `(d, threshold, weight_len)` in training and manifest, fail closed if inference history `< weight_len`.
5. **Chronological Multi-Ticker `PurgedWalkForwardCV`:** Keep `(entry_date, ticker, label_end_date)` aligned with `X, y`; split strictly on **unique sorted calendar dates**; purge every training sample where `label_end_date >= test_start_date`; apply `embargo_days = max(tbl_horizon, ceil(0.01 * n_dates))` after `test_end_date`; instantiate a fresh model per fold; fit scalers/selectors strictly inside each fold's training dates; carve a purged validation tail for early stopping.

### 9.3 Canonical Feature Spec & Zero-Skew Parity
- **`spec/feature_spec.json` (Git-tracked):** Canonical single source of truth defining exact ordered feature names for **v1.0.0 serving** (29 technical features: `lag_1..lag_20`, `vol_5`, `vol_20`, `rsi_14`, `mean_10`, `atr_ratio`, `bb_pos`, `vwap_dev`, `obv_slope`, `macd`), exact mathematical conventions (`ddof = 1` for rolling std, `eps = 1e-10` on `atr_ratio`, `typical_price = (high + low + close) / 3.0`, SMA-14 RSI, `ewm(adjust=false)` MACD seeded at `close[0]`, `NaN` warmup policy), and `feature_schema_hash = sha256(canonical_json(spec))`.
  - **Scope of `fundamental_features` & `frac_diff_ffd`:** Because `ihsg_trading.db` `fundamentals` stores only latest snapshots (0 historical dates), `fundamental_features` are strictly scoped to `[3] INSPECT` UI/advisory screening and excluded from historical ML training/serving to avoid lookahead bias. Fixed `frac_diff_ffd` is ported to `folium-features` and `ml_lab/` for offline R&D and only enters live serving in a future `v2` feature spec with globally frozen `(d, threshold, weight_len)` in `manifest.json` (Agent call).
- **Model Input Tensor & Combiner Contracts (`model_type`):**
  - `xgboost` / `lightgbm`: `[batch, 29]` `float32` technical feature vector (`spec v1.0.0`).
  - `autoencoder`: standalone 3-class classifier head (`model/autoencoder.py` architecture) taking `[batch, 29]` normalized by `StandardScaler` parameters persisted in `manifest.json` `preprocessing`, emitting `[batch, 3]` probabilities directly (Agent call).
  - `ensemble`: dual-input model combining `xgb.onnx` (`[batch, 29]` technical features) + `lstm.onnx` (`[batch, 100, 5]` normalized OHLCV window matching `FeatureBuilder.normalize_ohlcv_sequence`, `export-dataset` optionally emits aligned sequence tensors when training ensemble). Combiner weights in `manifest.json` declaratively support `"equal"`, `"weighted"`, and `"logistic"` (stacking) modes (Agent call).
- **Leak-Free ML Backtest Replay (`folium-backtest` + `ml_lab/`):** Each `ml_lab/` bundle exports `oos_predictions.parquet` (`[date, ticker, fold_id, p_loss, p_neutral, p_profit]`) generated during `PurgedWalkForwardCV`. `[5] BACKTEST` replays `oos_predictions.parquet` for zero-leakage historical walk-forward equity curves and fold tables, and restricts live `model.onnx` inference simulation strictly to dates `> training_provenance.data_end_date` (Agent call).
- **Rust-First Dataset Export:** `folium export-dataset --out ml_lab/data/panel_features.parquet` computes features in `crates/folium-features` (`f64` internally, matching serving) and writes Parquet with embedded `feature_schema_hash`. Training `ml_lab/` models directly on Rust-exported Parquet guarantees **0.0 train/serve skew**.
- **Dual-Language CI Golden Gate:** `spec/golden_ohlcv.parquet` + `spec/golden_features_expected.parquet` are tested by both `cargo test -p folium-features` and `uv run --directory ml_lab pytest` asserting identical `NaN` masks, `feature_schema_hash`, and `max(|rust_f64 - py_f64|) < 1e-6`.

### 9.4 ONNX Export & Fail-Closed Rust Verification
- **Export Standard:** `opset_version = 17` (`ai.onnx.ml` opset `3` for XGBoost/LightGBM via `onnxmltools` with `zipmap=False`, emitting `[batch]` `int64` labels and `[batch, 3]` `float32` probabilities; `torch.onnx.export` for PyTorch LSTM/Autoencoder). Ensemble bundles export separate `xgb.onnx` + `lstm.onnx` sub-models orchestrated via declarative `"equal" | "weighted" | "logistic"` combiner parameters in `manifest.json`.
- **Immutable Bundle (`artifacts/models/<version_id>/`):**
  - `model.onnx` (or `xgb.onnx` + `lstm.onnx` for ensemble)
  - `oos_predictions.parquet` (`[date, ticker, fold_id, p_loss, p_neutral, p_profit]` out-of-fold predictions for leak-free historical WF backtesting)
  - `manifest.json`: `schema_version`, `version_id`, `model_type`, `runtime` (opset, input/output shapes/dtypes), `artifacts` (roles + SHA-256), `feature_contract` (`feature_spec_version`, `feature_schema_hash`, ordered `feature_names`, `lookback_bars_required`, `sequence_window`), `preprocessing` (`StandardScaler` params / frozen FFD params / `missing_value_policy: "fail_closed"`), `label_contract` (`0: LOSS, 1: NEUTRAL, 2: PROFIT`), `ensemble_combiner`, `training_provenance` (dates, purged CV metrics), and `golden_verification` (`path`, `sha256`, `max_abs_tol: 1e-5`, `argmax_must_match: true`).
  - `golden_vectors.json`: 32–64 real OOS `(inputs, expected_probabilities, expected_labels)` covering all 3 classes.
  - `metrics.json`: fold-by-fold & aggregate OOS metrics.
- **Rust Load Gate (`folium-ml`):**
  1. Queries `data/folium_state.db` strictly `WHERE model_type = ? AND stage = 'production'` (no silent fallback to `staging` or legacy `.pkl`; dev staging override requires explicit `--allow-staging`).
  2. Verifies SHA-256 of `manifest.json`, `.onnx` files, and `golden_vectors.json`.
  3. Verifies `manifest.feature_contract.feature_schema_hash == folium_features::FEATURE_SCHEMA_HASH`.
  4. Runs `golden_vectors.json` through `ort::Session` once on load, rejecting activation if `max_abs_diff > 1e-5` or any `argmax` mismatches.
- **Atomic Registration (`ml_lab`):** `BEGIN IMMEDIATE` transaction increments `model_version_seq`, inserts immutable `model_versions` row (never `INSERT OR REPLACE`), and records `promotion_audit_log` on promote/demote.

---

## 10. Phased Rollout, Legacy Deprecation & Git Hygiene

1. **Phase 0 — Freeze & Pre-Record Safety:** Freeze legacy `frontend/gui/` and `frontend/cli/` (do not migrate Nord themes on legacy code). Fix P0/P1 Python bugs, freeze `spec/feature_spec.json` + `spec/golden_ohlcv.parquet`, and bootstrap `rustc`/`cargo`/`rust-anything` (`rust-anything doctor`).
2. **Phase 1 — `ml_lab/`, Ledger Schema & First Real ONNX Model:** Scaffold `ml_lab/` (`uv`), migrate PyTorch models, implement `folium_state.db` v2 schema + `folium migrate` for `user_profile.json` & legacy registry, train real-OHLCV purged walk-forward model, export `xgboost_v001` ONNX bundle + golden vectors.
3. **Phase 2 — Rust Core Workspace via `rust-anything` + Greenfield Engines:** Implement `folium-domain`, `folium-storage`, `folium-features` (with Parquet exporter), `folium-backtest`, `folium-execution`, `folium-risk` (`PreTradeRiskGateway`), `folium-ml` (`ort`), `folium-market-feed`, and `folium-app` — passing `rust-anything gate` on Slices 1–5 and `<1e-6` / `<1e-5` golden parity gates.
4. **Phase 3 — Rust Server, TUI & Embedded Web GUI:** Implement `folium-server` (Axum + `/ws/events` + ephemeral local auth + `rust-embed`), `folium-tui` (`ratatui` 6 workspaces + `[o]` modal + `--snapshot` tests), `web/` (4 Svelte 5 + Lightweight Charts v5 views), and `folium-cli`.
5. **Phase 4 — Cutover, Cleanup & Docs Reconciliation (Legacy Deletion Deferred):** Symlink `~/.local/bin/folium` to `target/release/folium` (launching `folium-tui` by default; `folium ui` for Web GUI). **Keep legacy `frontend/gui/`, `frontend/cli/`, `main.py`, root `cli.py`, `tests/test_gui/`, and `tests/test_app/test_tui_app.py` intact until the user tests and confirms the Rust binary.** Delete legacy files and untrack obsolete binaries only after explicit user sign-off. Untrack mutable runtime binaries (`artifacts/registry.db`, `artifacts/saved_models/*.pkl`, DVC cache) via `git rm --cached`, replace blanket `*.json` in `.gitignore` with scoped artifact/data ignore patterns, update `context/{ARCHITECTURE,DESIGN,SCHEMA,PRD,IMPLEMENTATION,checkpoint}.md` to match the implemented system, and run full CI verification (`cargo test`, `clippy`, `vite build`, `ml_lab` pytest, `--snapshot` & Playwright/API smoke tests).

---

## 11. What Is Left to the Builder

- Exact minor crate versions in `Cargo.toml` and npm dependencies in `web/package.json`.
- Internal module/file decomposition within each Rust crate and Svelte component directory.
- Exact Rust typed error enums (`thiserror`) and structured `tracing` log formats.
- Exact CLI subcommand flag aliases beyond the core commands (`tui`, `ui`, `daemon`, `sync`, `backtest`, `export-dataset`, `ledger`, `migrate`, `models`, `status`).
- GitHub Actions CI workflow YAML structure and criterion benchmark harness implementation details.
