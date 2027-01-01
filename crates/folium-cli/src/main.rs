use std::path::PathBuf;
use std::sync::Arc;

use clap::{Parser, Subcommand};
use folium_app::FoliumApp;
use folium_backtest::BacktestConfig;
use folium_domain::FoliumConfig;
use folium_tui::TuiLaunchOptions;

#[derive(Parser)]
#[command(name = "folium", version, about = "Folium Terminal - Obsidian Emerald Rust Quant Platform")]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Launch interactive Ratatui TUI (default)
    Tui {
        #[arg(long)]
        daemon: bool,
        #[arg(long)]
        local: bool,
        #[arg(long, default_value = "http://127.0.0.1:8000")]
        url: String,
        #[arg(long)]
        snapshot: Option<String>,
    },
    /// Start HTTP/WS daemon with embedded Web GUI
    Daemon {
        #[arg(long, default_value_t = 8000)]
        port: u16,
    },
    /// Start daemon and open Obsidian Emerald Web GUI in browser
    Ui {
        #[arg(long, default_value_t = 8000)]
        port: u16,
        #[arg(long)]
        no_open: bool,
    },
    /// Print system & database status JSON
    Status,
    /// Run idempotent additive SQLite migrations
    Migrate,
    /// Export canonical 29-feature Parquet dataset from ihsg_trading.db
    ExportDataset {
        #[arg(long, default_value = "ml_lab/data/panel_features.parquet")]
        out: PathBuf,
    },
    /// Run momentum backtest on local SQLite OHLCV
    Backtest,
    /// Sync daily OHLCV bars from Yahoo Finance for one ticker or in batch
    Sync {
        ticker: Option<String>,
        #[arg(long)]
        top: Option<usize>,
        #[arg(long)]
        all: bool,
    },
    /// List registered ML models and tracks
    Models,
    /// Promote a registered production-track model and verify fail-closed ONNX load
    Promote {
        version_id: String,
        #[arg(long, default_value = "CLI promotion")]
        reason: String,
    },
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "warn".into()),
        )
        .init();

    let cli = Cli::parse();
    let cfg = FoliumConfig::load_default();
    let app = Arc::new(FoliumApp::new(cfg)?);

    match cli.command.unwrap_or(Commands::Tui {
        daemon: false,
        local: false,
        url: "http://127.0.0.1:8000".into(),
        snapshot: None,
    }) {
        Commands::Tui {
            daemon,
            local,
            url,
            snapshot,
        } => {
            folium_tui::run_tui(
                app,
                TuiLaunchOptions {
                    daemon_only: daemon,
                    local_only: local,
                    daemon_url: url,
                    snapshot,
                },
            )
            .await?;
        }
        Commands::Daemon { port } => {
            folium_server::run_server(app, port).await?;
        }
        Commands::Ui { port, no_open } => {
            let app_clone = app.clone();
            let token_path = app.config.token_path.clone();
            let server_task = tokio::spawn(async move {
                let _ = folium_server::run_server(app_clone, port).await;
            });
            for _ in 0..40 {
                if token_path.is_file() {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            }
            if let Ok(tok) = std::fs::read_to_string(&token_path) {
                let url = format!("http://127.0.0.1:{port}/auth/bootstrap?token={}", tok.trim());
                println!("Folium Web GUI: {url}");
                if !no_open {
                    let _ = open::that(&url);
                }
            }
            server_task.await?;
        }
        Commands::Status => {
            println!("{}", serde_json::to_string_pretty(&app.health())?);
        }
        Commands::Migrate => {
            println!("{}", app.migrate_legacy()?);
        }
        Commands::ExportDataset { out } => {
            let n = app.export_dataset(&out)?;
            println!("Exported {n} rows to {}", out.display());
        }
        Commands::Backtest => {
            let rep = app.run_backtest(&BacktestConfig::default())?;
            println!("{}", serde_json::to_string_pretty(&rep.metrics)?);
        }
        Commands::Sync { ticker, top, all } => {
            if let Some(t) = ticker {
                let n = app.sync_ticker(&t).await?;
                println!("Synced {n} rows for {t}");
            } else if all || top.is_some() {
                let results = app.sync_batch(if all { None } else { top }).await?;
                let mut ok = 0usize;
                let mut failed = 0usize;
                let mut total_rows = 0usize;
                let mut errs = Vec::new();
                for (tk, rows, err) in results {
                    if let Some(msg) = err {
                        failed += 1;
                        if errs.len() < 5 {
                            errs.push(format!("{tk}: {msg}"));
                        }
                    } else {
                        ok += 1;
                        total_rows += rows;
                    }
                }
                println!("Batch sync complete: ok={ok}, failed={failed}, total_rows={total_rows}");
                for e in errs {
                    println!("  error: {e}");
                }
            } else {
                anyhow::bail!("Provide a ticker, --top <N>, or --all");
            }
        }
        Commands::Models => {
            println!("{}", serde_json::to_string_pretty(&app.list_models()?)?);
        }
        Commands::Promote { version_id, reason } => {
            let m = app.promote_model(&version_id, "cli", &reason)?;
            let loaded = app.try_load_production_model().ok_or_else(|| {
                anyhow::anyhow!(
                    "Promoted model '{}' failed fail-closed ONNX load verification",
                    m.version_id
                )
            })?;
            anyhow::ensure!(
                loaded.version_id == m.version_id,
                "Loaded production model '{}' does not match promoted '{}'",
                loaded.version_id,
                m.version_id
            );
            println!("{}", serde_json::to_string_pretty(&m)?);
        }
    }
    Ok(())
}
