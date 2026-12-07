# Power BI Desktop -> Power BI Service Cloud Deployment Guide

Because your `clinical_ops_db` dataset and `vw_bi_*` views now run live on **Neon Serverless PostgreSQL**, **Power BI Service (`app.powerbi.com`)** can refresh directly in the cloud **without** an On-Premises Data Gateway!

## 1. Open Power BI Desktop Pre-Connected to Neon Cloud
1. Double-click `powerbi/clinical_ops_cloud.pbids` in Windows File Explorer.
2. When Power BI Desktop prompts for credentials, click **Database** on the left tab *(important: do NOT stay on the default "Windows" tab!)*.
3. Enter your Neon username (`neondb_owner`) and password from `DATABASE_URL_UNPOOLED` in your local `.env` file, then click **Connect**.

## 2. Select Your 6 Kimball Star-Schema Views
Check these 6 views in the Navigator and click **Load** (Import mode is fastest and works on Power BI Free/Pro):
- `vw_bi_dim_equipment`
- `vw_bi_dim_assay`
- `vw_bi_fact_cold_chain`
- `vw_bi_fact_assay_tat_hourly`
- `vw_bi_fact_alerts`
- `vw_bi_real_mimic_validation`

## 3. Ready-to-Paste DAX Proof-Point Measures
In Power BI Desktop, click **Modeling -> New Measure** and paste:

```dax
Cold-Chain XGBoost MAE Reduction % =
VAR BaseMAE = AVERAGE('vw_bi_fact_cold_chain'[abs_error_baseline_c])
VAR XgbMAE  = AVERAGE('vw_bi_fact_cold_chain'[abs_error_xgb_c])
RETURN DIVIDE(BaseMAE - XgbMAE, BaseMAE, 0)
```

```dax
Clinical TAT XGBoost MAE Reduction % =
VAR BaseMAE = AVERAGE('vw_bi_fact_assay_tat_hourly'[abs_error_baseline_min])
VAR XgbMAE  = AVERAGE('vw_bi_fact_assay_tat_hourly'[abs_error_xgb_min])
RETURN DIVIDE(BaseMAE - XgbMAE, BaseMAE, 0)
```

```dax
Real MIMIC-IV MAE Reduction vs Dept % =
VAR DeptMAE = AVERAGE('vw_bi_real_mimic_validation'[abs_err_dept_baseline])
VAR XgbMAE  = AVERAGE('vw_bi_real_mimic_validation'[abs_err_xgb])
RETURN DIVIDE(DeptMAE - XgbMAE, DeptMAE, 0)
```

```dax
GMP Alert-Fatigue Noise Suppression % =
VAR RawBreaches = CALCULATE(COUNTROWS('vw_bi_fact_cold_chain'), 'vw_bi_fact_cold_chain'[raw_threshold_breach] = TRUE())
VAR ActionableAlerts = CALCULATE(COUNTROWS('vw_bi_fact_alerts'), 'vw_bi_fact_alerts'[domain] IN {"COLD_CHAIN_GMP", "COMPRESSOR_DEGRADATION"})
RETURN DIVIDE(RawBreaches - ActionableAlerts, RawBreaches, 0)
```

## 4. Publish to Power BI Service (`app.powerbi.com`) with Cloud Refresh
1. Save your report (`Clinical_Ops_Analytics.pbix`) and click **Home -> Publish** -> select **My workspace** (or your portfolio workspace).
2. Open `https://app.powerbi.com` -> go to your workspace -> click the **`...` (More options) -> Settings** on the semantic model (`Clinical_Ops_Analytics`).
3. Expand **Data source credentials** -> click **Edit credentials**:
   - **Authentication method:** `Basic`
   - **User name / Password:** Your Neon `neondb_owner` credentials from `.env`
   - **Privacy level:** `Organizational` (or `Public` for open demo data)
   - Keep **Encrypt connection** checked -> click **Sign in**.
4. Expand **Refresh** -> toggle **Scheduled refresh** ON (no gateway needed!).
