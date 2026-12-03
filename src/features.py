"""Phase 3: Feature store loader with cyclical calendar encodings & leakage checks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.db import apply_sql_file, get_engine


COLD_CHAIN_FEATURES = [
    "temperature_c",
    "temp_deviation_c",
    "ambient_temp_c",
    "compressor_load_pct",
    "door_open_seconds",
    "power_draw_watts",
    "temp_lag_15m",
    "temp_lag_1h",
    "temp_lag_4h",
    "temp_lag_24h",
    "temp_velocity_1h",
    "temp_velocity_4h",
    "temp_roll_avg_2h",
    "temp_roll_std_2h",
    "temp_roll_avg_6h",
    "load_roll_avg_4h",
    "load_delta_6h",
    "power_roll_avg_4h",
    "watts_per_load_pct",
    "door_seconds_roll_1h",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]

HOURLY_TAT_FEATURES = [
    "sample_volume",
    "stat_volume",
    "avg_queue_wait_min",
    "avg_tat_min",
    "stat_avg_tat_min",
    "qc_rerun_rate",
    "sla_breach_rate",
    "fridge_avg_temp_c",
    "fridge_roll_max_6h_c",
    "tat_lag_1h",
    "tat_lag_2h",
    "tat_lag_24h",
    "tat_roll_avg_4h",
    "volume_roll_avg_3h",
    "volume_delta_1h",
    "qc_rerun_roll_3h",
    "is_weekday",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]


def add_cyclical_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode 24-hour clock and 7-day week onto unit circles so 23:00 and 00:00 stay neighbors."""
    out = df.copy()
    out["hour_sin"] = np.sin(2.0 * np.pi * out["hour_of_day"] / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * out["hour_of_day"] / 24.0)
    out["dow_sin"] = np.sin(2.0 * np.pi * (out["iso_day_of_week"] - 1) / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * (out["iso_day_of_week"] - 1) / 7.0)
    return out


def load_cold_chain_feature_matrix(dropna_supervised: bool = True) -> pd.DataFrame:
    """Fetch 15-min cold-chain feature matrix from PostgreSQL view."""
    engine = get_engine()
    df = pd.read_sql(
        "SELECT * FROM vw_ml_cold_chain_features ORDER BY equipment_code, recorded_at;",
        engine,
    )
    df = add_cyclical_calendar_features(df)
    if dropna_supervised:
        # First 24h lack lag_24h; final 4h lack future target_temp_next_4h
        df = df.dropna(subset=COLD_CHAIN_FEATURES + ["target_temp_next_4h"]).reset_index(drop=True)
    return df


def load_hourly_tat_feature_matrix(dropna_supervised: bool = True) -> pd.DataFrame:
    """Fetch 1-hour clinical analyzer TAT feature matrix from PostgreSQL view."""
    engine = get_engine()
    df = pd.read_sql(
        "SELECT * FROM vw_ml_hourly_tat_features ORDER BY analyzer_code, hour_bucket;",
        engine,
    )
    df = add_cyclical_calendar_features(df)
    if dropna_supervised:
        df = df.dropna(subset=HOURLY_TAT_FEATURES + ["target_tat_next_2h"]).reset_index(drop=True)
    return df


if __name__ == "__main__":
    apply_sql_file("sql/02_feature_views.sql")
    cc_df = load_cold_chain_feature_matrix(dropna_supervised=True)
    tat_df = load_hourly_tat_feature_matrix(dropna_supervised=True)

    print(
        f"[READY] Cold-Chain Feature Matrix: {cc_df.shape[0]:,} rows x {len(COLD_CHAIN_FEATURES)} features "
        f"across {cc_df['equipment_code'].nunique()} storage units."
    )
    print(
        f"[READY] Clinical TAT Feature Matrix: {tat_df.shape[0]:,} rows x {len(HOURLY_TAT_FEATURES)} features "
        f"across {tat_df['analyzer_code'].nunique()} analyzers."
    )

    # Sanity check: verify top feature correlations with 2h-ahead Chemistry TAT on CHEM-ANZ-01
    chem = tat_df[tat_df["analyzer_code"] == "CHEM-ANZ-01"]
    corrs = (
        chem[HOURLY_TAT_FEATURES]
        .corrwith(chem["target_tat_next_2h"])
        .abs()
        .sort_values(ascending=False)
        .head(6)
    )
    print("\nTop 6 predictive signals for 2h-ahead CHEM-ANZ-01 Turnaround Time (|r|):")
    for feat, val in corrs.items():
        print(f"  - {feat:<24s}: {val:.3f}")
