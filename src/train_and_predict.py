"""Phase 4: Time-Series Forecasting (Baseline vs. XGBoost) & Isolation Forest Anomaly Detection.

Key ML Engineering Choices:
  1. Chronological Holdout (Days 1-68 Train, Days 69-90 Future Test) + 4-Fold TimeSeriesSplit CV.
  2. Residual / Delta Target Framing for Cold-Chain Forecasting:
     Decision trees cannot extrapolate raw levels beyond training min/max. Predicting the 4-hour
     temperature delta `y(t+4h) - y(t)` and adding `y(t)` back allows XGBoost to track unseen
     thermal excursions while learning door-spike mean reversion and compressor strain momentum.
  3. Unsupervised Isolation Forest fitted ONLY on healthy baseline days (Days 1-28) per unit:
     Detects silent multivariate mechanical strain (rising compressor load + watts/load ratio)
     days BEFORE temperature crosses regulatory GMP thresholds.
"""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.config import PROJECT_ROOT
from src.db import get_psycopg2_conn
from src.features import (
    COLD_CHAIN_FEATURES,
    HOURLY_TAT_FEATURES,
    load_cold_chain_feature_matrix,
    load_hourly_tat_feature_matrix,
)

MODELS_DIR: Path = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)


# Stationary / scale-invariant subset for predicting 4-hour temperature delta across units
COLD_CHAIN_DELTA_FEATURES = [
    "temp_deviation_c",
    "ambient_temp_c",
    "compressor_load_pct",
    "door_open_seconds",
    "temp_velocity_1h",
    "temp_velocity_4h",
    "temp_roll_std_2h",
    "load_roll_avg_4h",
    "load_delta_6h",
    "watts_per_load_pct",
    "door_seconds_roll_1h",
    "is_ult_freezer",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]

ANOMALY_FEATURES = [
    "sustained_temp_offset_6h",
    "load_roll_avg_4h",
    "power_roll_avg_4h",
    "watts_per_load_pct",
    "load_delta_6h",
]


def evaluate_predictions(y_true: np.ndarray, y_base: np.ndarray, y_model: np.ndarray) -> dict:
    """Compute MAE, RMSE, and percentage error reduction vs. baseline."""
    base_mae = float(mean_absolute_error(y_true, y_base))
    model_mae = float(mean_absolute_error(y_true, y_model))
    base_rmse = float(root_mean_squared_error(y_true, y_base))
    model_rmse = float(root_mean_squared_error(y_true, y_model))

    mae_red_pct = 100.0 * (base_mae - model_mae) / base_mae
    rmse_red_pct = 100.0 * (base_rmse - model_rmse) / base_rmse
    return {
        "baseline_mae": round(base_mae, 4),
        "model_mae": round(model_mae, 4),
        "mae_reduction_pct": round(mae_red_pct, 2),
        "baseline_rmse": round(base_rmse, 4),
        "model_rmse": round(model_rmse, 4),
        "rmse_reduction_pct": round(rmse_red_pct, 2),
    }


def train_cold_chain_forecaster(df: pd.DataFrame, split_ts: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """Train 4-hour ahead Cold-Chain XGBoost delta forecaster and benchmark against Naive Persistence."""
    work = df.copy()
    work["is_ult_freezer"] = (work["equipment_category"] == "ULT_FREEZER_80C").astype(float)
    work["roll_offset_2h"] = work["temperature_c"] - work["temp_roll_avg_2h"]
    work["roll_offset_6h"] = work["temperature_c"] - work["temp_roll_avg_6h"]

    feature_cols = COLD_CHAIN_DELTA_FEATURES + ["roll_offset_2h", "roll_offset_6h"]

    # Target framing: 4-hour delta y(t+4h) - y(t); Naive baseline predicts delta = 0 -> y_hat = y(t)
    work["target_delta_4h"] = work["target_temp_next_4h"] - work["temperature_c"]

    train_df = work[work["recorded_at"] < split_ts].sort_values("recorded_at").reset_index(drop=True)
    test_df = work[work["recorded_at"] >= split_ts].sort_values("recorded_at").reset_index(drop=True)

    # 4-fold walk-forward TimeSeriesSplit CV inside the training history
    tscv = TimeSeriesSplit(n_splits=4)
    cv_rmse_reductions = []
    for tr_idx, val_idx in tscv.split(train_df):
        tr_sub, val_sub = train_df.iloc[tr_idx], train_df.iloc[val_idx]
        cv_model = XGBRegressor(
            n_estimators=220,
            max_depth=4,
            learning_rate=0.045,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            random_state=42,
            n_jobs=-1,
        )
        cv_model.fit(tr_sub[feature_cols], tr_sub["target_delta_4h"])
        val_pred_temp = val_sub["temperature_c"].to_numpy() + cv_model.predict(val_sub[feature_cols])
        fold_metrics = evaluate_predictions(
            val_sub["target_temp_next_4h"].to_numpy(),
            val_sub["temperature_c"].to_numpy(),
            val_pred_temp,
        )
        cv_rmse_reductions.append(fold_metrics["rmse_reduction_pct"])

    # Fit final model on full chronological training period (Days 1-68)
    final_xgb = XGBRegressor(
        n_estimators=260,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        random_state=42,
        n_jobs=-1,
    )
    final_xgb.fit(train_df[feature_cols], train_df["target_delta_4h"])
    joblib.dump({"model": final_xgb, "features": feature_cols}, MODELS_DIR / "cold_chain_xgb.joblib", compress=3)

    test_df["baseline_pred"] = test_df["temperature_c"]  # Naive persistence y(t)
    test_df["model_pred"] = test_df["temperature_c"] + final_xgb.predict(test_df[feature_cols])

    overall_metrics = evaluate_predictions(
        test_df["target_temp_next_4h"].to_numpy(),
        test_df["baseline_pred"].to_numpy(),
        test_df["model_pred"].to_numpy(),
    )
    overall_metrics["cv_mean_rmse_reduction_pct"] = round(float(np.mean(cv_rmse_reductions)), 2)

    # Also evaluate specifically during active disturbance/drift moments (door openings or excursions)
    active_mask = (test_df["door_seconds_roll_1h"] > 0) | (test_df["temp_deviation_c"].abs() > 1.5)
    overall_metrics["disturbance_subset"] = evaluate_predictions(
        test_df.loc[active_mask, "target_temp_next_4h"].to_numpy(),
        test_df.loc[active_mask, "baseline_pred"].to_numpy(),
        test_df.loc[active_mask, "model_pred"].to_numpy(),
    )

    # Top feature importances
    importances = pd.Series(final_xgb.feature_importances_, index=feature_cols).sort_values(ascending=False)
    overall_metrics["top_features"] = {k: round(float(v), 4) for k, v in importances.head(6).items()}

    return test_df, overall_metrics


def train_cold_chain_anomaly_detector(df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Fit per-unit Isolation Forest strictly on healthy Days 1-28 to detect early mechanical strain."""
    work = df.copy()
    work["sustained_temp_offset_6h"] = work["temp_roll_avg_6h"] - work["target_temp_c"]

    healthy_cutoff = work["recorded_at"].min() + pd.Timedelta(days=28)

    scored_test = test_df.copy()
    scored_test["sustained_temp_offset_6h"] = scored_test["temp_roll_avg_6h"] - scored_test["target_temp_c"]
    scored_test["anomaly_score"] = 0.0
    scored_test["is_anomaly"] = False

    models_bundle = {}
    for code, unit_df in work.groupby("equipment_code"):
        healthy_sub = unit_df[unit_df["recorded_at"] < healthy_cutoff]
        scaler = StandardScaler()
        X_healthy = scaler.fit_transform(healthy_sub[ANOMALY_FEATURES])

        iso = IsolationForest(
            n_estimators=200,
            contamination=0.015,  # Expect ~1.5% extreme multivariate tail during healthy operations
            random_state=42,
            n_jobs=-1,
        )
        iso.fit(X_healthy)
        models_bundle[code] = {"scaler": scaler, "iso": iso}

        mask = scored_test["equipment_code"] == code
        X_test_unit = scaler.transform(scored_test.loc[mask, ANOMALY_FEATURES])
        # Flip sign of decision_function so higher positive score = more anomalous
        raw_anom_score = -iso.decision_function(X_test_unit)
        preds = iso.predict(X_test_unit) == -1

        scored_test.loc[mask, "anomaly_score"] = np.round(raw_anom_score, 4)
        scored_test.loc[mask, "is_anomaly"] = preds

    joblib.dump(models_bundle, MODELS_DIR / "cold_chain_isoforest.joblib", compress=3)

    # Compute early-warning lead time on degrading Biobank Freezer FRZ-ULT-01!
    ult01 = scored_test[scored_test["equipment_code"] == "FRZ-ULT-01"].sort_values("recorded_at")
    # Sustained anomaly = at least 4 consecutive 15-min intervals (1 hour) flagged anomalous
    sustained_anom = ult01["is_anomaly"].rolling(4, min_periods=4).sum() == 4
    first_anom_ts = ult01.loc[sustained_anom, "recorded_at"].min()
    first_gmp_breach_ts = ult01.loc[ult01["temperature_c"] > ult01["max_temp_c"], "recorded_at"].min()

    lead_hours = float((first_gmp_breach_ts - first_anom_ts).total_seconds() / 3600.0)
    ctrl_fp_rate = 100.0 * float(
        scored_test.loc[scored_test["equipment_code"] == "FRZ-ULT-02", "is_anomaly"].mean()
    )

    anom_summary = {
        "frz_ult_01_first_sustained_anomaly_utc": str(first_anom_ts),
        "frz_ult_01_first_gmp_breach_utc": str(first_gmp_breach_ts),
        "early_warning_lead_time_hours": round(lead_hours, 1),
        "early_warning_lead_time_days": round(lead_hours / 24.0, 2),
        "healthy_control_false_positive_pct": round(ctrl_fp_rate, 2),
    }
    return scored_test, anom_summary


def train_hourly_tat_forecaster(df: pd.DataFrame, split_ts: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """Train 2-hour ahead Clinical Lab Turnaround Time (TAT) XGBoost forecaster vs. Naive Baseline."""
    work = df.copy()
    # One-hot encode analyzer identity so one unified model captures analyzer-specific queue dynamics
    work["is_chem_anz"] = (work["analyzer_code"] == "CHEM-ANZ-01").astype(float)
    work["is_hema_anz"] = (work["analyzer_code"] == "HEMA-ANZ-01").astype(float)
    feature_cols = HOURLY_TAT_FEATURES + ["is_chem_anz", "is_hema_anz"]

    train_df = work[work["hour_bucket"] < split_ts].sort_values("hour_bucket").reset_index(drop=True)
    test_df = work[work["hour_bucket"] >= split_ts].sort_values("hour_bucket").reset_index(drop=True)

    tscv = TimeSeriesSplit(n_splits=4)
    cv_rmse_reductions = []
    for tr_idx, val_idx in tscv.split(train_df):
        tr_sub, val_sub = train_df.iloc[tr_idx], train_df.iloc[val_idx]
        cv_model = XGBRegressor(
            n_estimators=260,
            max_depth=5,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            random_state=42,
            n_jobs=-1,
        )
        cv_model.fit(tr_sub[feature_cols], tr_sub["target_tat_next_2h"])
        preds = cv_model.predict(val_sub[feature_cols])
        fold_m = evaluate_predictions(
            val_sub["target_tat_next_2h"].to_numpy(),
            val_sub["avg_tat_min"].to_numpy(),
            preds,
        )
        cv_rmse_reductions.append(fold_m["rmse_reduction_pct"])

    final_xgb = XGBRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        random_state=42,
        n_jobs=-1,
    )
    final_xgb.fit(train_df[feature_cols], train_df["target_tat_next_2h"])
    joblib.dump({"model": final_xgb, "features": feature_cols}, MODELS_DIR / "hourly_tat_xgb.joblib", compress=3)

    test_df["baseline_pred"] = test_df["avg_tat_min"]  # Current hour TAT persistence baseline
    test_df["model_pred"] = np.maximum(5.0, final_xgb.predict(test_df[feature_cols]))

    # Residual-based bottleneck anomaly flag (unexpected queue surge > 12 min above expectation)
    residual = test_df["target_tat_next_2h"] - test_df["model_pred"]
    res_std = float(residual.std())
    test_df["anomaly_score"] = np.round(np.abs(residual) / max(res_std, 1e-6), 4)
    test_df["is_anomaly"] = test_df["anomaly_score"] > 2.5

    overall_metrics = evaluate_predictions(
        test_df["target_tat_next_2h"].to_numpy(),
        test_df["baseline_pred"].to_numpy(),
        test_df["model_pred"].to_numpy(),
    )
    overall_metrics["cv_mean_rmse_reduction_pct"] = round(float(np.mean(cv_rmse_reductions)), 2)

    # Breakdown per analyzer (especially Core STAT Chemistry CHEM-ANZ-01!)
    by_analyzer = {}
    for code, sub in test_df.groupby("analyzer_code"):
        by_analyzer[code] = evaluate_predictions(
            sub["target_tat_next_2h"].to_numpy(),
            sub["baseline_pred"].to_numpy(),
            sub["model_pred"].to_numpy(),
        )
    overall_metrics["by_analyzer"] = by_analyzer

    importances = pd.Series(final_xgb.feature_importances_, index=feature_cols).sort_values(ascending=False)
    overall_metrics["top_features"] = {k: round(float(v), 4) for k, v in importances.head(6).items()}

    return test_df, overall_metrics


def persist_forecasts_to_postgres(cc_test: pd.DataFrame, tat_test: pd.DataFrame) -> int:
    """Write out-of-sample Baseline vs. XGBoost predictions & anomaly flags into `ml_forecasts`."""
    rows: list[tuple] = []

    # 1. Cold-chain 4h-ahead predictions (forecast_timestamp = recorded_at + 4 hours)
    for r in cc_test.itertuples(index=False):
        horizon_ts = (r.recorded_at + pd.Timedelta(hours=4)).to_pydatetime()
        rows.append(
            (
                "COLD_CHAIN_TEMP",
                r.equipment_code,
                horizon_ts,
                round(float(r.target_temp_next_4h), 3),
                round(float(r.baseline_pred), 3),
                round(float(r.model_pred), 3),
                round(float(r.anomaly_score), 4),
                bool(r.is_anomaly),
                "xgb_v1",
            )
        )

    # 2. Clinical Lab TAT 2h-ahead predictions (forecast_timestamp = hour_bucket + 2 hours)
    for r in tat_test.itertuples(index=False):
        horizon_ts = (r.hour_bucket + pd.Timedelta(hours=2)).to_pydatetime()
        rows.append(
            (
                "HOURLY_ASSAY_TAT",
                r.analyzer_code,
                horizon_ts,
                round(float(r.target_tat_next_2h), 3),
                round(float(r.baseline_pred), 3),
                round(float(r.model_pred), 3),
                round(float(r.anomaly_score), 4),
                bool(r.is_anomaly),
                "xgb_v1",
            )
        )

    conn = get_psycopg2_conn()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE ml_forecasts RESTART IDENTITY;")
                execute_values(
                    cur,
                    """
                    INSERT INTO ml_forecasts (
                        stream_type, target_entity_code, forecast_timestamp,
                        actual_value, baseline_pred, model_pred,
                        anomaly_score, is_anomaly, model_version
                    ) VALUES %s;
                    """,
                    rows,
                    page_size=5000,
                )
    finally:
        conn.close()

    return len(rows)


def run_phase4_pipeline() -> None:
    cc_df = load_cold_chain_feature_matrix(dropna_supervised=True)
    tat_df = load_hourly_tat_feature_matrix(dropna_supervised=True)

    # Chronological 75% / 25% split: Days 1-68 Train, Days 69-90 Future Holdout Test
    split_ts = cc_df["recorded_at"].min() + pd.Timedelta(days=67)  # ~Day 68 since first 24h dropped for lag_24h
    print(f"[SPLIT] Chronological Train < {split_ts} | Out-of-Sample Future Test >= {split_ts}")

    print("[1/4] Training 4-hour Cold-Chain XGBoost Forecaster vs. Naive Persistence...")
    cc_test, cc_metrics = train_cold_chain_forecaster(cc_df, split_ts=split_ts)

    print("[2/4] Fitting Unsupervised Isolation Forest on Healthy Cold-Chain Baseline...")
    cc_test_scored, anom_metrics = train_cold_chain_anomaly_detector(cc_df, cc_test)

    print("[3/4] Training 2-hour Clinical Assay TAT XGBoost Forecaster vs. Naive Persistence...")
    tat_test, tat_metrics = train_hourly_tat_forecaster(tat_df, split_ts=split_ts)

    print("[4/4] Persisting out-of-sample forecasts & anomaly scores to PostgreSQL `ml_forecasts`...")
    n_saved = persist_forecasts_to_postgres(cc_test_scored, tat_test)

    summary = {
        "split_timestamp_utc": str(split_ts),
        "cold_chain_4h_forecast": cc_metrics,
        "cold_chain_anomaly_detection": anom_metrics,
        "clinical_tat_2h_forecast": tat_metrics,
        "persisted_forecast_rows": n_saved,
    }
    summary_path = MODELS_DIR / "metrics_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n================= PHASE 4 PROOF-POINT SCORECARD =================")
    print(
        f"Cold-Chain 4h Forecast (All Units): "
        f"Baseline RMSE={cc_metrics['baseline_rmse']:.3f}C -> XGBoost RMSE={cc_metrics['model_rmse']:.3f}C "
        f"({cc_metrics['rmse_reduction_pct']:+.2f}% error reduction!)"
    )
    dist = cc_metrics["disturbance_subset"]
    print(
        f"Cold-Chain Active Door/Drift Events: "
        f"Baseline RMSE={dist['baseline_rmse']:.3f}C -> XGBoost RMSE={dist['model_rmse']:.3f}C "
        f"({dist['rmse_reduction_pct']:+.2f}% error reduction!)"
    )
    print(
        f"Isolation Forest Early Warning (FRZ-ULT-01): "
        f"Flagged compressor degradation {anom_metrics['early_warning_lead_time_hours']} hours "
        f"({anom_metrics['early_warning_lead_time_days']} days) BEFORE -70C GMP breach! "
        f"(Healthy control FP rate: {anom_metrics['healthy_control_false_positive_pct']}%)"
    )
    print(
        f"Clinical TAT 2h Forecast (All Analyzers): "
        f"Baseline RMSE={tat_metrics['baseline_rmse']:.2f}m -> XGBoost RMSE={tat_metrics['model_rmse']:.2f}m "
        f"({tat_metrics['rmse_reduction_pct']:+.2f}% error reduction!)"
    )
    chem_m = tat_metrics["by_analyzer"]["CHEM-ANZ-01"]
    print(
        f"Core Chemistry Analyzer (CHEM-ANZ-01): "
        f"Baseline RMSE={chem_m['baseline_rmse']:.2f}m -> XGBoost RMSE={chem_m['model_rmse']:.2f}m "
        f"({chem_m['rmse_reduction_pct']:+.2f}% error reduction!)"
    )
    print(f"[READY] Saved {n_saved:,} forecast rows to PostgreSQL & metrics to models/metrics_summary.json")


if __name__ == "__main__":
    run_phase4_pipeline()
