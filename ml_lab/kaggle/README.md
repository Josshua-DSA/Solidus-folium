# Folium Kaggle Deep Learning Workflow

Clean, zero-leakage workflow for training PyTorch Deep Learning models on Kaggle GPU and importing verified artifacts straight into the Folium Rust runtime (`folium-ml` / TUI / Web GUI).

## 4-Step Workflow

1. **Upload ML Packs to Kaggle Datasets (private):**
   - `data/eulerpool/ml_packs/folium-idx-alpha/` (~71 MB)
   - `data/eulerpool/ml_packs/folium-us-sp500-survfree/` (~295 MB, optional for transfer pretraining)
2. **Upload & Run a Notebook on Kaggle GPU (`T4 x2` or `P100`):**
   - **Track 1 (Live Drop-in Production ONNX `[batch, 29]`):** `01_idx_production_dl_onnx.ipynb` -> outputs `/kaggle/working/neural_v001_bundle.zip`
   - **Track 2 (Multimodal 60-Bar Sequence Research):** `02_idx_multimodal_sequence_research.ipynb` -> outputs `/kaggle/working/idx_multimodal_dl_v1_bundle.zip`
3. **Download the `.zip` artifact bundle** from Kaggle Output.
4. **Validate & Import via the fail-closed CLI gate:**

```bash
# Track 1 (staging first, inspect in [5] BACKTEST Arena & [6] SYSTEM before promoting)
ml_lab/.venv/bin/folium-ml import-kaggle ~/Downloads/neural_v001_bundle.zip

# Promote only after beating production baselines out-of-sample
ml_lab/.venv/bin/folium-ml import-kaggle ~/Downloads/neural_v001_bundle.zip --promote

# Track 2 (research-only replay + rebuild <5 MB folium_snapshot.db)
ml_lab/.venv/bin/folium-ml import-kaggle ~/Downloads/idx_multimodal_dl_v1_bundle.zip --rebuild-snapshot
```

> Research-track bundles are always blocked from live order execution and promotion (`403 / ResearchTrackBlocked`).

## Anti-Leakage Contract ("Don't Be Spoiled")

| Control | Enforced Mechanism |
| :--- | :--- |
| Temporal split | Chronological `PurgedWalkForwardCV` (`label_end_date < test_start`, post-test embargo) |
| Normalization | Fold-local `RobustNorm` (median/IQR) fit **only** on purged `X_train`; baked into ONNX buffers for live parity |
| Early stopping | Chronological purged validation tail of `X_train` (never `X_test`) |
| S&P 500 pretrain | Strictly `us_label_end_date < fold_test_start` (Notebook 01) or `< 2023-01-01` (Notebook 02) |
| Exogenous joins | Strict backward `join_asof` (`avail_date <= date`, `idx_avail_date <= date`, `<= 2026-12-28`) |
| Feature parity | Exact `spec/feature_spec.json` 29-feature schema hash `90016f7aa96659cd9fa7504c672933fac7de2671779fbb6b7cae52bb20a9d461` |
| Import gate | SHA-256 checksums, Zip Slip protection, probability simplex check, `date <= 2026-12-28`, ONNX `check_model`, no `ZipMap`, CPU ONNX Runtime golden parity |

## Baseline Gates to Beat (Out-of-Sample)

| Model | Track | OOS AUC (OvR) | OOS F1 (Macro) | OOS Log Loss |
| :--- | :--- | :---: | :---: | :---: |
| `xgboost_v001` | `production` | `0.6420` | `0.4277` | `0.9806` |
| `lightgbm_v001` | `production` | `0.6423` | `0.4299` | `0.9794` |
| `idx_multimodal_lgbm_v1` | `research` | `0.7275` | `0.5044` | `0.8890` |
