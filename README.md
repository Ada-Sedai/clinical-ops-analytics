# Predictive Lab & Clinical Operations Analytics Engine

An end-to-end Life-Science Operations AI & BI platform uniting **Biobank / Reagent Cold-Chain Telemetry** (`-80°C` ultra-low freezers & `2–8°C` refrigerators) with **Clinical Laboratory Turnaround Time (TAT)** bottleneck forecasting, unsupervised equipment degradation detection, and GMP/CLIA alerting.

## Key Empirical Proof Points (Out-of-Sample Chronological Holdout)

| Track | Baseline | Model | Verified Impact |
| :--- | :---: | :---: | :--- |
| **Cold-Chain 4h Forecast** | `1.033°C` RMSE | **`0.895°C` RMSE** *(XGBoost $\Delta y$)* | **`13.32%` holdout / `22.46%` CV RMSE reduction** |
| **Clinical Lab TAT 2h Forecast** | `7.60 min` MAE | **`5.40 min` MAE** *(XGBoost)* | **`28.97%` MAE / `26.09%` RMSE reduction** (`30.6%` on STAT Chemistry) |
| **`-80°C` Compressor Degradation** | Breaches `-70°C` Day 82 | **Isolation Forest** flags Day 71 | **`11.02 days` (`264.5 hrs`) early warning** (`0.33%` control FP rate) |
| **GMP Alert-Fatigue Filter** | `1,300` raw threshold crossings | `33` cold-chain incidents | **`97.46%` alert noise reduction** (`71` door spikes $\rightarrow$ `1` on healthy fridge) |
| **Real Hospital Validation (`MIMIC-IV`)** | `76.94m` Global / `68.66m` Dept$\times$Prio | **`58.30 min` MAE** *(L1-XGBoost)* | **`24.2%` vs Global / `15.1%` vs Dept$\times$Prio** on `2,798` unseen ICU specimens |

## Architecture & Project Layout
```text
clinical-ops-analytics/
├── sql/
│   ├── 01_schema.sql            # Normalized OLTP tables + composite (entity, time DESC) indexes
│   ├── 02_feature_views.sql     # Causal LAG/PRECEDING feature store + gapless generate_series spine
│   └── 03_bi_star_views.sql     # 5 Kimball Star-Schema views for Power BI & Streamlit
├── src/
│   ├── config.py                # URL-safe .env configuration loader
│   ├── db.py                    # Database bootstrap & SQL runner
│   ├── simulate_and_ingest.py   # 90-day physics-informed simulator (114,024 records via execute_values)
│   ├── features.py              # Cyclical sin/cos encodings & leakage-free loaders
│   ├── train_and_predict.py     # TimeSeriesSplit CV, delta-XGBoost & healthy-window Isolation Forest
│   └── alert_engine.py          # USP <1079> persistence gating + incident cooldown state machine
├── app/
│   └── dashboard.py             # 4-tab Streamlit Command Center + PostgreSQL write-back + What-If UI
├── models/                      # Saved .joblib models & metrics_summary.json scorecard
└── run_pipeline.py              # 1-command end-to-end pipeline runner
```

## Quickstart
```powershell
# 1. Configure DB_PASSWORD in .env, then run the full pipeline:
.\.venv\Scripts\python.exe run_pipeline.py

# 2. Launch the Interactive Streamlit Operations Command Center:
.\.venv\Scripts\streamlit.exe run app/dashboard.py
```
