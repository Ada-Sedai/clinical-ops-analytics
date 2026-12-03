"""Phase 6: Interactive Streamlit Operations Command Center.

Launch from project root:
    .venv\\Scripts\\streamlit run app/dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

# Ensure project root is importable when invoked via `streamlit run app/dashboard.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sqlalchemy import text
import streamlit as st

from src.db import get_engine

st.set_page_config(
    page_title="Predictive Lab & Cold-Chain Ops Engine",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle professional card styling
st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background: rgba(28, 131, 225, 0.07);
        border: 1px solid rgba(28, 131, 225, 0.22);
        padding: 12px 16px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=120)
def load_metrics_summary() -> dict:
    summary_path = PROJECT_ROOT / "models" / "metrics_summary.json"
    return json.loads(summary_path.read_text(encoding="utf-8"))


@st.cache_data(ttl=60)
def load_alerts_df() -> pd.DataFrame:
    eng = get_engine()
    return pd.read_sql(
        "SELECT * FROM vw_bi_fact_alerts ORDER BY alert_timestamp DESC;",
        eng,
    )


@st.cache_data(ttl=120)
def load_cold_chain_unit_df(equipment_code: str) -> pd.DataFrame:
    eng = get_engine()
    query = text(
        """
        SELECT *
        FROM vw_bi_fact_cold_chain
        WHERE equipment_code = :code
        ORDER BY recorded_at;
        """
    )
    return pd.read_sql(query, eng, params={"code": equipment_code})


@st.cache_data(ttl=120)
def load_assay_tat_df(analyzer_code: str) -> pd.DataFrame:
    eng = get_engine()
    query = text(
        """
        SELECT *
        FROM vw_bi_fact_assay_tat_hourly
        WHERE analyzer_code = :code
        ORDER BY hour_bucket;
        """
    )
    return pd.read_sql(query, eng, params={"code": analyzer_code})


@st.cache_resource
def load_tat_xgb_bundle() -> dict:
    return joblib.load(PROJECT_ROOT / "models" / "hourly_tat_xgb.joblib")


@st.cache_resource
def load_real_mimic_xgb_bundle() -> dict:
    return joblib.load(PROJECT_ROOT / "models" / "real_mimic_tat_xgb.joblib")


@st.cache_data(ttl=180)
def load_real_mimic_dq_df() -> pd.DataFrame:
    eng = get_engine()
    return pd.read_sql("SELECT * FROM real_mimic_dq_audit ORDER BY stage_order;", eng)


@st.cache_data(ttl=180)
def load_real_mimic_specimens_df() -> pd.DataFrame:
    eng = get_engine()
    return pd.read_sql("SELECT * FROM vw_bi_real_mimic_validation ORDER BY charttime;", eng)


def acknowledge_alert_in_db(alert_id: int) -> None:
    eng = get_engine()
    with eng.begin() as conn:
        conn.execute(
            text("UPDATE ops_alerts SET acknowledged = TRUE WHERE alert_id = :aid;"),
            {"aid": int(alert_id)},
        )
    load_alerts_df.clear()


# ============================================================================
# SIDEBAR NAVIGATION & GLOBAL CONTEXT
# ============================================================================
metrics = load_metrics_summary()
alerts_df = load_alerts_df()

with st.sidebar:
    st.markdown("## 🧬 Lab & Cold-Chain AI")
    st.caption("Unified Biobank Cold-Chain Telemetry & Clinical Assay SLA Analytics")
    st.divider()

    unack_crit = int(((alerts_df["severity"] == "CRITICAL") & (~alerts_df["acknowledged"])).sum())
    unack_warn = int(((alerts_df["severity"] == "WARNING") & (~alerts_df["acknowledged"])).sum())

    st.metric("Unacknowledged CRITICAL", unack_crit)
    st.metric("Unacknowledged WARNING", unack_warn)
    st.divider()

    st.markdown(
        "**Connected Stack**\n"
        "- **DB:** PostgreSQL 17 (`clinical_ops_db`)\n"
        "- **Forecasting:** XGBoost (`xgb_v1`)\n"
        "- **Anomaly:** Isolation Forest\n"
        "- **BI Layer:** Kimball `vw_bi_*` Star Schema"
    )

st.title("🧬 Predictive Lab & Clinical Operations Analytics Engine")
st.caption(
    "Real-time relational sensor & LIMS intelligence: catching biobank compressor wear 11 days before GMP excursion "
    "and forecasting clinical STAT turnaround bottlenecks 2 hours ahead."
)

# Top Executive Proof-Point Strip
cc_m = metrics["cold_chain_4h_forecast"]
tat_m = metrics["clinical_tat_2h_forecast"]
anom_m = metrics["cold_chain_anomaly_detection"]

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Cold-Chain 4h Forecast RMSE",
    f"{cc_m['model_rmse']:.3f} °C",
    delta=f"-{cc_m['rmse_reduction_pct']:.1f}% error vs Baseline",
    delta_color="inverse",
)
k2.metric(
    "Clinical TAT 2h Forecast MAE",
    f"{tat_m['model_mae']:.2f} min",
    delta=f"-{tat_m['mae_reduction_pct']:.1f}% error vs Baseline",
    delta_color="inverse",
)
k3.metric(
    "Biobank -80°C Early Warning",
    f"{anom_m['early_warning_lead_time_days']:.1f} Days",
    delta=f"{anom_m['early_warning_lead_time_hours']:.0f}h lead before -70°C breach",
)
k4.metric(
    "GMP Alert-Fatigue Suppression",
    "97.5%",
    delta=f"1,300 raw spikes -> 33 incidents (FP: {anom_m['healthy_control_false_positive_pct']}%)",
)

tab_exec, tab_cc, tab_tat, tab_proof, tab_real = st.tabs(
    [
        "🚨 1. Executive Ops & Alert Triage",
        "❄️ 2. Cold-Chain Drift & Early Warning",
        "🧪 3. Clinical TAT & 'What-If' Simulator",
        "📊 4. Model Scorecard & Power BI Guide",
        "🏥 5. Real Hospital Data (MIMIC-IV) & CSV",
    ]
)

# ============================================================================
# TAB 1: EXECUTIVE OPS & INTERACTIVE ALERT TRIAGE
# ============================================================================
with tab_exec:
    st.subheader("Regulated GMP & CLIA Operational Incident Feed")

    fcol1, fcol2, fcol3 = st.columns([2, 2, 2])
    with fcol1:
        sev_filter = st.multiselect(
            "Filter by Severity",
            options=["CRITICAL", "WARNING", "INFO"],
            default=["CRITICAL", "WARNING"],
        )
    with fcol2:
        domains_avail = sorted(alerts_df["domain"].unique().tolist())
        dom_filter = st.multiselect(
            "Filter by Operational Domain",
            options=domains_avail,
            default=domains_avail,
        )
    with fcol3:
        hide_ack = st.checkbox("Show Unacknowledged Incidents Only", value=False)

    filtered_alerts = alerts_df[
        alerts_df["severity"].isin(sev_filter) & alerts_df["domain"].isin(dom_filter)
    ].copy()
    if hide_ack:
        filtered_alerts = filtered_alerts[~filtered_alerts["acknowledged"]]

    # Timeline scatter of incidents
    fig_timeline = go.Figure()
    color_map = {"CRITICAL": "#ef4444", "WARNING": "#f59e0b", "INFO": "#3b82f6"}
    for sev in ["CRITICAL", "WARNING", "INFO"]:
        sub = filtered_alerts[filtered_alerts["severity"] == sev]
        if sub.empty:
            continue
        fig_timeline.add_trace(
            go.Scatter(
                x=sub["alert_timestamp"],
                y=sub["entity_code"],
                mode="markers",
                name=sev,
                marker=dict(size=11, color=color_map[sev], line=dict(width=1, color="white")),
                text=sub["alert_title"],
                hovertemplate="<b>%{text}</b><br>Entity: %{y}<br>Time: %{x}<extra></extra>",
            )
        )
    fig_timeline.update_layout(
        title="90-Day Incident Timeline Across Cold-Chain Units & Clinical Analyzers",
        height=310,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", y=1.12),
    )
    st.plotly_chart(fig_timeline, use_container_width=True)

    st.dataframe(
        filtered_alerts[
            [
                "alert_id",
                "alert_timestamp",
                "severity",
                "domain",
                "entity_code",
                "rule_code",
                "alert_title",
                "observed_value",
                "threshold_value",
                "acknowledged",
            ]
        ],
        use_container_width=True,
        hide_index=True,
        height=290,
    )

    # Transactional Write-Back to PostgreSQL 17
    unack_ids = filtered_alerts.loc[~filtered_alerts["acknowledged"], "alert_id"].tolist()
    if unack_ids:
        ack_col1, ack_col2 = st.columns([3, 1])
        with ack_col1:
            selected_aid = st.selectbox(
                "Select an Incident ID to Acknowledge & Log Sign-Off in PostgreSQL:",
                options=unack_ids,
                format_func=lambda aid: (
                    f"#{aid} | "
                    + filtered_alerts.loc[filtered_alerts["alert_id"] == aid, "alert_title"].iloc[0]
                ),
            )
        with ack_col2:
            st.write("")
            st.write("")
            if st.button("✅ Acknowledge in PostgreSQL", use_container_width=True):
                acknowledge_alert_in_db(selected_aid)
                st.success(f"Incident #{selected_aid} marked acknowledged in `ops_alerts`!")
                st.rerun()

# ============================================================================
# TAB 2: COLD-CHAIN TELEMETRY, FORECASTS & 11-DAY EARLY WARNING
# ============================================================================
with tab_cc:
    st.subheader("Cold-Chain Sensor Drift, 4-Hour XGBoost Forecasts & Mechanical Strain")

    c_sel1, c_sel2 = st.columns([2, 3])
    with c_sel1:
        unit_choice = st.selectbox(
            "Select Cold-Storage Equipment",
            options=["FRZ-ULT-01", "FRZ-ULT-02", "FRG-REG-01", "FRG-REG-02"],
            index=0,
            help="FRZ-ULT-01 demonstrates progressive compressor seal failure; FRG-REG-01 shows recurrent reagent drift; FRG-REG-02 shows benign door spikes.",
        )
    cc_unit = load_cold_chain_unit_df(unit_choice)
    min_d = cc_unit["recorded_at"].min().date()
    max_d = cc_unit["recorded_at"].max().date()
    default_start = max(min_d, (cc_unit["recorded_at"].max() - pd.Timedelta(days=22)).date())

    with c_sel2:
        date_range = st.slider(
            "Inspection Date Window (Default: Out-of-Sample Holdout Window)",
            min_value=min_d,
            max_value=max_d,
            value=(default_start, max_d),
        )

    mask_cc = (cc_unit["recorded_at"].dt.date >= date_range[0]) & (
        cc_unit["recorded_at"].dt.date <= date_range[1]
    )
    sub_cc = cc_unit[mask_cc].copy()
    gmp_max = float(sub_cc["max_temp_c"].iloc[0])

    fig_cc = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.62, 0.38],
        subplot_titles=(
            f"{unit_choice} Chamber Temperature (°C), GMP Upper Bound ({gmp_max}°C) & 4h XGBoost Forecast",
            "Leading Mechanical Indicators: Compressor Load (%) & Door-Open Disturbances (sec)",
        ),
    )

    fig_cc.add_trace(
        go.Scatter(
            x=sub_cc["recorded_at"],
            y=sub_cc["temperature_c"],
            name="Actual Temp (°C)",
            line=dict(color="#38bdf8", width=1.8),
        ),
        row=1,
        col=1,
    )

    has_fc = sub_cc["forecast_xgb_c"].notna()
    if has_fc.any():
        fig_cc.add_trace(
            go.Scatter(
                x=sub_cc.loc[has_fc, "recorded_at"],
                y=sub_cc.loc[has_fc, "forecast_xgb_c"],
                name="XGBoost 4h-Ahead Forecast",
                line=dict(color="#a855f7", width=1.6, dash="dot"),
            ),
            row=1,
            col=1,
        )

    anom_pts = sub_cc[sub_cc["is_ml_anomaly"]]
    if not anom_pts.empty:
        fig_cc.add_trace(
            go.Scatter(
                x=anom_pts["recorded_at"],
                y=anom_pts["temperature_c"],
                mode="markers",
                name="Isolation Forest Strain Flag",
                marker=dict(color="#f97316", size=6, symbol="diamond"),
            ),
            row=1,
            col=1,
        )

    fig_cc.add_hline(
        y=gmp_max,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text=f"GMP Upper Limit ({gmp_max}°C)",
        row=1,
        col=1,
    )

    fig_cc.add_trace(
        go.Scatter(
            x=sub_cc["recorded_at"],
            y=sub_cc["compressor_load_pct"],
            name="Compressor Load (%)",
            line=dict(color="#facc15", width=1.5),
        ),
        row=2,
        col=1,
    )
    fig_cc.add_trace(
        go.Bar(
            x=sub_cc["recorded_at"],
            y=sub_cc["door_open_seconds"],
            name="Door Open (sec)",
            marker_color="rgba(148, 163, 184, 0.45)",
        ),
        row=2,
        col=1,
    )

    fig_cc.update_layout(height=600, margin=dict(l=20, r=20, t=80, b=20), legend=dict(orientation="h", y=1.14))
    st.plotly_chart(fig_cc, use_container_width=True)

    if unit_choice == "FRZ-ULT-01":
        st.info(
            "💡 **Engineering Proof Point on `FRZ-ULT-01`:** Notice orange **Isolation Forest** markers appear on **Nov 11** "
            "as Compressor Load climbs above 70%, while chamber temperature stays safely below `-70°C` until **Nov 22** "
            "— giving biomedical engineering **11.02 days** to repair the seal before any biologic sample is compromised!"
        )

# ============================================================================
# TAB 3: CLINICAL LAB TAT BOTTLENECKS & LIVE XGBOOST "WHAT-IF" SIMULATOR
# ============================================================================
with tab_tat:
    st.subheader("Clinical Analyzer Turnaround Time (TAT) & Cross-Stream Reagent Stress")

    anz_choice = st.selectbox(
        "Select Clinical Analyzer Stream",
        options=["CHEM-ANZ-01", "HEMA-ANZ-01", "PCR-CYC-01"],
        index=0,
        help="CHEM-ANZ-01 processes STAT Cardiac Troponin-I (45m SLA) and draws reagents from FRG-REG-01.",
    )
    tat_df = load_assay_tat_df(anz_choice)
    tat_recent = tat_df[tat_df["hour_bucket"] >= (tat_df["hour_bucket"].max() - pd.Timedelta(days=16))].copy()

    sla_ref = 45.0 if anz_choice == "CHEM-ANZ-01" else (60.0 if anz_choice == "HEMA-ANZ-01" else 240.0)

    fig_tat = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.65, 0.35],
        subplot_titles=(
            f"{anz_choice} Hourly Turnaround Time (min) vs. 2-Hour XGBoost Forecast",
            "Upstream Reagent Fridge 6h Max Temp (°C) & Analyzer QC Rerun Rate (%)",
        ),
    )

    fig_tat.add_trace(
        go.Scatter(
            x=tat_recent["hour_bucket"],
            y=tat_recent["avg_tat_min"],
            name="Actual Hourly Avg TAT (min)",
            line=dict(color="#38bdf8", width=1.9),
        ),
        row=1,
        col=1,
    )

    fc_mask = tat_recent["forecast_xgb_tat_min"].notna()
    if fc_mask.any():
        fig_tat.add_trace(
            go.Scatter(
                x=tat_recent.loc[fc_mask, "hour_bucket"],
                y=tat_recent.loc[fc_mask, "forecast_xgb_tat_min"],
                name="XGBoost 2h-Ahead Forecast (min)",
                line=dict(color="#10b981", width=1.8, dash="dot"),
            ),
            row=1,
            col=1,
        )

    fig_tat.add_hline(
        y=sla_ref,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text=f"Primary Assay SLA ({sla_ref:.0f} min)",
        row=1,
        col=1,
    )

    fig_tat.add_trace(
        go.Scatter(
            x=tat_recent["hour_bucket"],
            y=tat_recent["qc_rerun_pct"],
            name="QC Rerun Rate (%)",
            line=dict(color="#f97316", width=1.7),
        ),
        row=2,
        col=1,
    )
    fig_tat.add_trace(
        go.Scatter(
            x=tat_recent["hour_bucket"],
            y=tat_recent["fridge_roll_max_6h_c"],
            name="Upstream Reagent Fridge 6h Max (°C)",
            line=dict(color="#a855f7", width=1.5),
        ),
        row=2,
        col=1,
    )
    fig_tat.update_layout(height=560, margin=dict(l=20, r=20, t=80, b=20), legend=dict(orientation="h", y=1.14))
    st.plotly_chart(fig_tat, use_container_width=True)

    st.divider()
    st.markdown("### 🧪 Live XGBoost 'What-If' Staffing & Reagent Simulator (`CHEM-ANZ-01`)")
    st.caption(
        "Adjust current lab workload and upstream reagent cold-chain health below to run live inference "
        "against `models/hourly_tat_xgb.joblib` for Turnaround Time **2 hours ahead**."
    )

    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        sim_hour = st.slider("Current Hour of Day (UTC)", 0, 23, 7, help="07:00 precedes the 08:00-09:00 hospital ward surge.")
        sim_wkday = st.checkbox("Weekday Hospital Schedule", value=True)
    with sc2:
        sim_vol = st.slider("Current Hourly Sample Arrivals", 5, 55, 28)
        sim_tat_now = st.slider("Current Avg TAT (min)", 15.0, 90.0, 38.0, step=1.0)
    with sc3:
        sim_fridge_c = st.slider("Upstream Reagent Fridge 6h Max (°C)", 3.5, 13.5, 9.2, step=0.2)
    with sc4:
        default_qc = 24.0 if sim_fridge_c > 7.5 else 4.0
        sim_qc_pct = st.slider("Recent 3h QC Rerun Rate (%)", 0.0, 45.0, default_qc, step=1.0)

    bundle = load_tat_xgb_bundle()
    xgb_tat_model = bundle["model"]
    tat_feat_names = bundle["features"]

    dow = 2 if sim_wkday else 6
    base_row = {
        "sample_volume": float(sim_vol),
        "stat_volume": float(round(sim_vol * 0.42)),
        "avg_queue_wait_min": max(2.0, sim_tat_now - 20.0),
        "avg_tat_min": float(sim_tat_now),
        "stat_avg_tat_min": max(14.0, sim_tat_now * 0.86),
        "qc_rerun_rate": sim_qc_pct / 100.0,
        "sla_breach_rate": 1.0 if sim_tat_now > 45.0 else 0.18,
        "fridge_avg_temp_c": max(4.0, sim_fridge_c - 0.6),
        "fridge_roll_max_6h_c": float(sim_fridge_c),
        "tat_lag_1h": max(15.0, sim_tat_now - 3.0),
        "tat_lag_2h": max(15.0, sim_tat_now - 6.0),
        "tat_lag_24h": float(sim_tat_now + 4.0),
        "tat_roll_avg_4h": max(15.0, sim_tat_now - 2.5),
        "volume_roll_avg_3h": float(sim_vol * 0.9),
        "volume_delta_1h": 6.0 if 6 <= sim_hour <= 9 else 0.0,
        "qc_rerun_roll_3h": sim_qc_pct / 100.0,
        "is_weekday": 1.0 if sim_wkday else 0.0,
        "hour_sin": float(np.sin(2.0 * np.pi * sim_hour / 24.0)),
        "hour_cos": float(np.cos(2.0 * np.pi * sim_hour / 24.0)),
        "dow_sin": float(np.sin(2.0 * np.pi * (dow - 1) / 7.0)),
        "dow_cos": float(np.cos(2.0 * np.pi * (dow - 1) / 7.0)),
        "is_chem_anz": 1.0,
        "is_hema_anz": 0.0,
    }

    # Also compute counterfactual if stressed reagent cassette is swapped immediately (4.2C, 3.5% QC reruns)
    clean_row = dict(base_row)
    clean_row["fridge_avg_temp_c"] = 4.2
    clean_row["fridge_roll_max_6h_c"] = 4.5
    clean_row["qc_rerun_rate"] = 0.035
    clean_row["qc_rerun_roll_3h"] = 0.035

    X_sim = pd.DataFrame([base_row, clean_row])[tat_feat_names]
    preds_sim = xgb_tat_model.predict(X_sim)
    pred_current = float(preds_sim[0])
    pred_swapped = float(preds_sim[1])

    rcol1, rcol2 = st.columns(2)
    rcol1.metric(
        "Predicted CHEM-ANZ-01 TAT in +2 Hours (Current Scenario)",
        f"{pred_current:.1f} min",
        delta=f"{pred_current - 45.0:+.1f} min vs 45m STAT SLA",
        delta_color="inverse",
    )
    rcol2.metric(
        "Counterfactual TAT if Stressed Reagent Swapped to Backup (4.2°C)",
        f"{pred_swapped:.1f} min",
        delta=f"{pred_swapped - pred_current:+.1f} min turnaround change",
        delta_color="inverse",
    )

# ============================================================================
# TAB 4: CHAMPION VS BASELINE SCORECARD & POWER BI QUICKSTART
# ============================================================================
with tab_proof:
    st.subheader("Out-of-Sample Proof-Point Scorecard (Days 69–90 Chronological Holdout)")

    pcol1, pcol2 = st.columns(2)
    with pcol1:
        by_anz = tat_m["by_analyzer"]
        streams = ["CHEM-ANZ-01", "HEMA-ANZ-01", "PCR-CYC-01"]
        fig_bar = go.Figure(
            data=[
                go.Bar(
                    name="Naive Persistence Baseline (RMSE min)",
                    x=streams,
                    y=[by_anz[s]["baseline_rmse"] for s in streams],
                    marker_color="#64748b",
                ),
                go.Bar(
                    name="XGBoost Forecaster (RMSE min)",
                    x=streams,
                    y=[by_anz[s]["model_rmse"] for s in streams],
                    marker_color="#10b981",
                ),
            ]
        )
        fig_bar.update_layout(
            barmode="group",
            title="Clinical Turnaround Time 2h Forecast Error (Lower = Better)",
            height=360,
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with pcol2:
        cc_imp = cc_m["top_features"]
        fig_imp = go.Figure(
            go.Bar(
                x=list(cc_imp.values())[::-1],
                y=list(cc_imp.keys())[::-1],
                orientation="h",
                marker_color="#38bdf8",
            )
        )
        fig_imp.update_layout(
            title="Top Cold-Chain XGBoost Feature Importances (Delta Target)",
            height=360,
            xaxis_title="Gain Importance Share",
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    st.divider()
    st.subheader("⚡ Power BI Desktop Connection Quickstart (Kimball Star Schema)")
    st.markdown(
        """
        Your PostgreSQL 17 database (`clinical_ops_db`) exposes **5 ready-to-model Kimball Star-Schema views**
        so you can also build executive `.pbix` reports in **Power BI Desktop** in under 3 minutes:

        1. Open **Power BI Desktop** $\\rightarrow$ **Get Data** $\\rightarrow$ **PostgreSQL database**.
        2. Enter Server: `localhost:5432` and Database: `clinical_ops_db` (choose **Import** or **DirectQuery**).
        3. Select these 5 views:
           - `vw_bi_dim_equipment` *(1-to-Many link on `equipment_id` / `equipment_code`)*
           - `vw_bi_dim_assay`
           - `vw_bi_fact_cold_chain`
           - `vw_bi_fact_assay_tat_hourly`
           - `vw_bi_fact_alerts`
        4. Drop these ready-made **DAX Measures** into Power BI to showcase your ML uplift:
        """
    )
    st.code(
        """-- DAX Measure 1: Cold-Chain XGBoost MAE Reduction %
ColdChain MAE Reduction % =
VAR BaseMAE = AVERAGE('vw_bi_fact_cold_chain'[abs_error_baseline_c])
VAR XgbMAE  = AVERAGE('vw_bi_fact_cold_chain'[abs_error_xgb_c])
RETURN DIVIDE(BaseMAE - XgbMAE, BaseMAE, 0)

-- DAX Measure 2: Clinical TAT XGBoost MAE Reduction %
Clinical TAT MAE Reduction % =
VAR BaseMAE = AVERAGE('vw_bi_fact_assay_tat_hourly'[abs_error_baseline_min])
VAR XgbMAE  = AVERAGE('vw_bi_fact_assay_tat_hourly'[abs_error_xgb_min])
RETURN DIVIDE(BaseMAE - XgbMAE, BaseMAE, 0)""",
        language="sql",
    )

# ============================================================================
# TAB 5: REAL EMPIRICAL HOSPITAL VALIDATION (MIMIC-IV v2.2) & BYO-CSV SCORER
# ============================================================================
with tab_real:
    st.subheader("🏥 Empirical Hospital Validation: Beth Israel Deaconess Medical Center (`MIMIC-IV v2.2`)")
    st.caption(
        "De-identified real ICU/hospital `labevents` (`charttime` specimen draw -> `storetime` LIMS verification) "
        "loaded into PostgreSQL 17 and evaluated strictly across unseen holdout patients."
    )

    real_m = metrics.get("real_mimic_iv_validation", {})
    if real_m:
        rm1, rm2, rm3, rm4 = st.columns(4)
        rm1.metric(
            "Real Lab Events Audited",
            f"{real_m['raw_labevents_rows']:,}",
            delta=f"{real_m['total_specimens']:,} clean blood/fluid tubes",
        )
        rm2.metric(
            "Unseen Patient Holdout MAE",
            f"{real_m['xgb_mae_min']:.2f} min",
            delta=f"-{real_m['mae_reduction_vs_global_pct']:.1f}% error vs Global ETA ({real_m['global_baseline_mae_min']:.1f}m)",
            delta_color="inverse",
        )
        rm3.metric(
            "vs. Dept × Priority Lookup",
            f"-{real_m['mae_reduction_vs_dept_priority_pct']:.1f}% MAE",
            delta=f"{real_m['dept_priority_baseline_mae_min']:.2f}m -> {real_m['xgb_mae_min']:.2f}m",
            delta_color="normal",
        )
        rm4.metric(
            "Empirical ICU Morning Peak",
            f"{real_m['icu_morning_peak_hour']:02d}:00 AM",
            delta=f"Evaluated on {real_m['test_specimens']:,} unseen tubes",
        )

    dq_df = load_real_mimic_dq_df()
    spec_df = load_real_mimic_specimens_df()

    st.markdown("#### 1. Real Clinical EHR / LIMS Data Hygiene Audit (`real_mimic_dq_audit`)")
    st.dataframe(dq_df, use_container_width=True, hide_index=True)

    vcol1, vcol2 = st.columns(2)
    with vcol1:
        core_spec = spec_df[spec_df["primary_category"].isin(["Chemistry", "Hematology"])]
        hr_prof = (
            core_spec.groupby("hour_of_day", as_index=False)
            .agg(
                specimens=("specimen_id", "count"),
                median_tat=("actual_tat_min", "median"),
            )
        )
        fig_mimic_hr = make_subplots(specs=[[{"secondary_y": True}]])
        fig_mimic_hr.add_trace(
            go.Bar(
                x=hr_prof["hour_of_day"],
                y=hr_prof["specimens"],
                name="Real Specimen Draws",
                marker_color="rgba(56, 189, 248, 0.55)",
            ),
            secondary_y=False,
        )
        fig_mimic_hr.add_trace(
            go.Scatter(
                x=hr_prof["hour_of_day"],
                y=hr_prof["median_tat"],
                name="Median Verified TAT (min)",
                line=dict(color="#f97316", width=2.5),
            ),
            secondary_y=True,
        )
        fig_mimic_hr.update_layout(
            title="Real 24-Hour Hospital Phlebotomy Surge (Peaks 04:00–06:00 AM Pre-Rounds)",
            height=370,
            margin=dict(l=20, r=20, t=55, b=20),
            legend=dict(orientation="h", y=1.13),
        )
        fig_mimic_hr.update_xaxes(title_text="Hour of Day (0–23)")
        fig_mimic_hr.update_yaxes(title_text="Specimen Count", secondary_y=False)
        fig_mimic_hr.update_yaxes(title_text="Median TAT (min)", secondary_y=True)
        st.plotly_chart(fig_mimic_hr, use_container_width=True)

    with vcol2:
        if real_m:
            fig_real_bench = go.Figure(
                go.Bar(
                    x=[
                        "1. Global Hospital ETA",
                        "2. Dept × Priority Table",
                        "3. Pre-Analytical XGBoost",
                    ],
                    y=[
                        real_m["global_baseline_mae_min"],
                        real_m["dept_priority_baseline_mae_min"],
                        real_m["xgb_mae_min"],
                    ],
                    marker_color=["#64748b", "#3b82f6", "#10b981"],
                    text=[
                        f"{real_m['global_baseline_mae_min']:.1f} min",
                        f"{real_m['dept_priority_baseline_mae_min']:.1f} min",
                        f"{real_m['xgb_mae_min']:.1f} min",
                    ],
                    textposition="auto",
                )
            )
            fig_real_bench.update_layout(
                title="Out-of-Sample MAE on 2,798 Unseen Hospital Specimens (Lower = Better)",
                yaxis_title="Mean Absolute Error (minutes)",
                height=370,
                margin=dict(l=20, r=20, t=55, b=20),
            )
            st.plotly_chart(fig_real_bench, use_container_width=True)

    st.markdown("#### Sample Out-of-Sample Holdout Predictions (`vw_bi_real_mimic_validation`)")
    test_preview = spec_df[spec_df["split_role"] == "TEST"][
        [
            "specimen_id",
            "primary_category",
            "priority",
            "analyte_count",
            "sample_assays",
            "hour_of_day",
            "actual_tat_min",
            "dept_baseline_pred",
            "xgb_pred_min",
        ]
    ].head(25)
    st.dataframe(test_preview, use_container_width=True, hide_index=True, height=230)

    st.divider()
    st.markdown("### 📤 Bring Your Own LIMS CSV — Live Schema Validator & XGBoost Scorer")
    st.caption(
        "Drop any external clinic or hospital specimen CSV (`specimen_id`, `primary_category`, `priority`, "
        "`analyte_count`, `charttime`) to validate schema integrity and generate instant L1-XGBoost turnaround predictions."
    )

    sample_csv = (
        "specimen_id,primary_category,fluid,priority,analyte_count,charttime\n"
        "990001,Chemistry,Blood,STAT,12,2026-12-01 05:45:00\n"
        "990002,Hematology,Blood,STAT,8,2026-12-01 06:10:00\n"
        "990003,Blood Gas,Blood,STAT,4,2026-12-01 06:20:00\n"
        "990004,Chemistry,Blood,ROUTINE,14,2026-12-01 13:30:00\n"
        "990005,Hematology,Blood,ROUTINE,6,2026-12-01 15:15:00\n"
    )
    ucol1, ucol2, ucol3 = st.columns([1.2, 1.3, 2.5])
    with ucol1:
        use_builtin_sample = st.button("⚡ Score Sample Batch Live", use_container_width=True)
    with ucol2:
        st.download_button(
            "⬇️ Download Sample CSV",
            data=sample_csv,
            file_name="sample_lims_specimens.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with ucol3:
        uploaded_file = st.file_uploader("Or Upload Any LIMS Specimen CSV", type=["csv"])

    up_df = None
    if uploaded_file is not None:
        up_df = pd.read_csv(uploaded_file)
    elif use_builtin_sample:
        from io import StringIO
        up_df = pd.read_csv(StringIO(sample_csv))

    if up_df is not None:
        req_cols = {"specimen_id", "primary_category", "priority", "analyte_count", "charttime"}
        missing_cols = req_cols - set(up_df.columns)
        if missing_cols:
            st.error(f"Schema validation failed! Missing required columns: {sorted(missing_cols)}")
        else:
            dt_parsed = pd.to_datetime(up_df["charttime"], errors="coerce")
            hr = dt_parsed.dt.hour.fillna(8).astype(int)
            dow_iso = (dt_parsed.dt.day_of_week.fillna(1) + 1).astype(int)
            fluid_col = up_df["fluid"] if "fluid" in up_df.columns else pd.Series(["Blood"] * len(up_df))

            prior_map = {"Blood Gas": 2.0, "Hematology": 56.0, "Chemistry": 84.0}
            prior_med = up_df["primary_category"].map(prior_map).fillna(70.0)

            feat_df = pd.DataFrame(
                {
                    "analyte_count": up_df["analyte_count"].astype(float),
                    "n_categories": 1.0,
                    "concurrent_tubes_drawn": 2.0,
                    "max_item_prior_med": prior_med * 1.15,
                    "mean_item_prior_med": prior_med,
                    "max_item_prior_p75": prior_med * 1.45,
                    "cat_chem": (up_df["primary_category"] == "Chemistry").astype(float),
                    "cat_hema": (up_df["primary_category"] == "Hematology").astype(float),
                    "cat_bg": (up_df["primary_category"] == "Blood Gas").astype(float),
                    "prio_stat": (up_df["priority"] == "STAT").astype(float),
                    "prio_routine": (up_df["priority"] == "ROUTINE").astype(float),
                    "fluid_blood": (fluid_col == "Blood").astype(float),
                    "is_icu_morning_draw": hr.between(3, 7).astype(float),
                    "hour_sin": np.sin(2.0 * np.pi * hr / 24.0),
                    "hour_cos": np.cos(2.0 * np.pi * hr / 24.0),
                    "dow_sin": np.sin(2.0 * np.pi * (dow_iso - 1) / 7.0),
                    "dow_cos": np.cos(2.0 * np.pi * (dow_iso - 1) / 7.0),
                    "prev_spec_tat_filled": prior_med,
                    "hours_since_prev_filled": 12.0,
                }
            )
            real_bundle = load_real_mimic_xgb_bundle()
            scored_eta = np.maximum(1.0, real_bundle["model"].predict(feat_df[real_bundle["features"]]))
            up_df["predicted_tat_minutes"] = np.round(scored_eta, 1)
            st.success(f"Validated & scored {len(up_df):,} uploaded specimens using `real_mimic_tat_xgb.joblib`!")
            st.dataframe(up_df, use_container_width=True, hide_index=True)
