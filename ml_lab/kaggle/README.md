# Folium Kaggle Deep Learning Workflow (v2)

Clean, zero-leakage 4-phase workflow for training multi-architecture PyTorch Deep Learning ensembles on Kaggle GPU and importing verified artifacts straight into the Folium Rust runtime (`folium-ml` / TUI / Web GUI).

## 4-Step Workflow

1. **Upload ML Packs to Kaggle Datasets (private):**
   - `data/eulerpool/ml_packs/folium-idx-alpha/` (~71 MB)
   - `data/eulerpool/ml_packs/folium-us-sp500-survfree/` (~280 MB, recommended for Phase 1 transfer pretraining)
2. **Upload & Run a Notebook via `Save Version -> Save & Run All (Commit)` with GPU (`~35-60 min` each):**
   - **Track 1 (Live Drop-in Production ONNX `[batch, 29]`):** `01_idx_production_dl_onnx.ipynb` (`neural_v002`, 3-arch ensemble: Conv+GRU, Dilated TCN, explicit dot-product Self-Attention + GRN; auto-installs `onnx` and `onnxruntime` in Cell 0 if missing) -> outputs `/kaggle/working/neural_v002_bundle.zip`
   - **Track 2 (Multimodal 60-Bar Sequence Research):** `02_idx_multimodal_sequence_research.ipynb` (`idx_multimodal_dl_v2`, 2-arch ensemble: Conv+GRU+Attn, Dilated TCN+Transformer with cross-modal gated fusion; no extra pip installs needed) -> outputs `/kaggle/working/idx_multimodal_dl_v2_bundle.zip`
   - **Track 3 (Pretrained Chronos-Bolt TSFM + Cross-Stock Alpha Transformer):** `03_idx_tsfm_cross_stock_alpha.ipynb` (`idx_tsfm_master_v2`, `amazon/chronos-bolt-small` 48M pretrained backbone + 3-member Cross-Stock Transformer/Mixer ensemble with volatility-adjusted `excess_ret / vol_20d` ListNet + Pearson IC loss and `p_profit - p_loss` `alpha_z` export; Internet On, auto-installs `chronos-forecasting`, use `GPU P100`, ~25-45 min) -> outputs `/kaggle/working/idx_tsfm_master_v2_bundle.zip`
   - **Track 4 (Foundation Multimodal v2.0.0 Production ONNX, ~150 MB FP32):** `04_idx_foundation_v3_onnx.ipynb` (`neural_v003`, dual-input `seq_in [batch, 120, 12]` + `tab_in [batch, 48]`, `FEATURE_SCHEMA_HASH_V2 = a8900c1c0004c6529b5c9e8a28042d579bdfe6b63dfe033f804be4894002754e`, 10-member Dual-Scale ensemble Bank A Fast + Bank B Macro of `MultiScalePatchTST` + `ModernTCN` + `ConvBiGRUAttn` + `TFTGatedFusion` + `SAE_ResMixer` (~39.6M params, ~151 MB FP32 ONNX) + Stage-2 `RegimeMetaGater`, Profile A High-WR `+1.5 ATR14 TP / -3.0 ATR14 SL` 10D + `min_breadth_50d = 0.45`, strict expanding 4-fold walk-forward, entry-only `ADV20 >= Rp 1B/day` & `close_adj >= 200` (`>= 2005-01-01`); attach `folium-idx-alpha`, `folium-us-sp500-survfree`, and recommended `folium-cross-asset-macro-fx`; use `GPU T4 x2` ~4.5-5.5 hrs with `BATCH_SIZE=256`) -> outputs `/kaggle/working/neural_v003_foundation_bundle.zip`
   - **Track 5 (Non-Recurrent Foundation v2.0.0 Production ONNX, ~300 MB zip / ~306 MiB FP32):** `05_idx_nongru_foundation_v5_onnx.ipynb` (`neural_v005`, 100% non-recurrent 8-member Dual-Scale ensemble `MultiScalePatchTST` + `ModernTCN` + `SAE_ResMixer` + `InvertedChannelTransformer` (`iTransformer`), `d_model=480`, `ff_dim=1280`, `n_heads=8`, `bottleneck=128`, ~80.3M params, zero GRU/LSTM nodes, native dual backend `TPU VM v3-8/v5e-8` (`torch_xla` `bfloat16`) or `GPU T4 x2` (`FP16 AMP`), 1-ep US pretrain + 3-ep frozen warmup with checkpoint recording from `P2-WU` ep 1 + ultra-gentle `backbone lr=1.0e-5` fine-tune + 3x candidate-weighted `meta_confidence` BCE on `p_profit >= 0.55`; Internet ON for TPU `polars`/`onnxruntime`) -> outputs `/kaggle/working/neural_v005_nongru_bundle.zip`
3. **Download the `.zip` artifact bundle** from Kaggle Output (place in `ml_lab/`).
4. **Validate & Import via the fail-closed CLI gate:**

```bash
# Track 1 (staging first, inspect in [5] BACKTEST Arena & [6] SYSTEM before promoting)
ml_lab/.venv/bin/folium-ml import-kaggle ml_lab/neural_v002_bundle.zip

# Promote only after beating neural_v001 out-of-sample
ml_lab/.venv/bin/folium-ml import-kaggle ml_lab/neural_v002_bundle.zip --promote

# Track 2 (research-only replay + rebuild <5 MiB folium_snapshot.db)
ml_lab/.venv/bin/folium-ml import-kaggle ml_lab/idx_multimodal_dl_v2_bundle.zip --rebuild-snapshot

# Track 3 (pretrained Chronos-Bolt + Cross-Stock Transformer research replay)
ml_lab/.venv/bin/folium-ml import-kaggle ml_lab/idx_tsfm_master_v2_bundle.zip --rebuild-snapshot

# Track 4 (v2.0.0 dual-input ~150 MB FP32 ONNX 10-member ensemble, stage first)
ml_lab/.venv/bin/folium-ml import-kaggle ml_lab/neural_v003_foundation_bundle.zip

# Track 5 (v2.0.0 100% non-recurrent ~300 MB zip / ~306 MiB FP32 ONNX 8-member TPU/GPU ensemble, stage first)
ml_lab/.venv/bin/folium-ml import-kaggle ml_lab/neural_v005_nongru_bundle.zip
```

> Research-track bundles are always blocked from live order execution and promotion (`403 / ResearchTrackBlocked`).

## 4-Phase Curriculum (v2)

| Phase | Purpose |
| :--- | :--- |
| Phase 1 | Multi-task S&P 500 pretraining (`label_end_date < fold_test_start` or `<= 2022-12-31`, 12 epochs, Cosine LR) |
| Phase 2 | IDX `RobustNorm` re-fit (strictly on purged `X_fit`) + frozen sequence backbone warmup (4 epochs) |
| Phase 3 | Full fine-tuning with differential LR, Gaussian jitter (`0.03`), cross-sectional `excess_ret` auxiliary loss, Cosine LR + early stopping on purged `X_val` |
| Phase 4 | SWA refinement (kept only if purged val LogLoss improves or ties within `1e-4`) + scalar Temperature Scaling + simplex ensemble blend weights on purged `X_val` |

## Anti-Leakage Contract

| Control | Enforced Mechanism |
| :--- | :--- |
| Temporal split | Chronological `PurgedWalkForwardCV` (`label_end_date < test_start`, post-test embargo) |
| Normalization | Fold-local `RobustNorm` (median/IQR) fit **only** on purged `X_train`; baked into ONNX buffers |
| Early stopping & calibration | Chronological purged validation tail of `X_train` (never `X_test`) |
| S&P 500 pretrain | Strictly `us_label_end_date < fold_test_start` (Notebook 01) or `<= 2022-12-31` (Notebook 02) |
| Exogenous joins | Strict backward `join_asof` (`avail_date <= date`, `idx_avail_date <= date`, `<= 2026-12-28`) |
| Feature parity | Exact `spec/feature_spec.json` 29-feature schema hash `90016f7aa96659cd9fa7504c672933fac7de2671779fbb6b7cae52bb20a9d461` |
| Import gate | SHA-256 checksums, Zip Slip protection, probability simplex check, `date <= 2026-12-28`, ONNX `check_model`, no `ZipMap`, CPU ONNX Runtime `batch=1` & `batch=48` golden parity |

## Current Baseline Gates to Beat (Out-of-Sample)

| Model | Track | OOS AUC (OvR) | OOS F1 (Macro) | OOS Log Loss |
| :--- | :--- | :---: | :---: | :---: |
| `xgboost_v001` | `production` | `0.6420` | `0.4277` | `0.9806` |
| `lightgbm_v001` | `production` | `0.6423` | `0.4299` | `0.9794` |
| `neural_v001` | `production` | `0.7148` | `0.5150` | `0.9171` |
| `neural_v002` | `production` | `0.7207` | `0.5221` | `0.9005` |
| `idx_multimodal_lgbm_v1` | `research` | `0.7275` | `0.5044` | `0.8890` |
| `idx_multimodal_dl_v1` | `research` | `0.7328` | `0.5232` | `0.8855` |
| `idx_tsfm_master_v1` | `research` | `0.7278` | `0.5026` | `0.8933` |

> Active snapshot uses `idx_tsfm_master_v1_edge` (derived strictly from `idx_tsfm_master_v1`'s `p_profit - p_loss`, 60-day bear-market `RankIC +0.1672`, `ICIR +0.97`, beta `0.70-0.77`).
