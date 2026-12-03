-- ============================================================================
-- PHASE 5: POWER BI & STREAMLIT KIMBALL STAR-SCHEMA ANALYTICAL VIEWS
-- Project: Predictive Lab & Clinical Operations Analytics Engine
-- ============================================================================
-- ARCHITECTURAL WHY:
--   BI tools (Power BI Desktop, Tableau) perform best on a clean Kimball Star
--   Schema: denormalized Dimension views (`vw_bi_dim_*`) surrounding clean
--   numeric Fact views (`vw_bi_fact_*`) with pre-aligned timestamps and
--   pre-computed Baseline vs. XGBoost residuals for 1-line DAX KPIs.
-- ============================================================================

-- 1. Dimension: Lab & Cold-Chain Equipment
CREATE OR REPLACE VIEW vw_bi_dim_equipment AS
SELECT
    equipment_id,
    equipment_code,
    equipment_name,
    equipment_category,
    lab_zone,
    target_temp_c,
    min_temp_c,
    max_temp_c,
    installed_date,
    status
FROM lab_equipment;

-- 2. Dimension: Clinical Assay Catalog
CREATE OR REPLACE VIEW vw_bi_dim_assay AS
SELECT
    assay_id,
    assay_code,
    assay_name,
    analyzer_category,
    default_priority,
    sla_tat_minutes,
    requires_cold_reagent
FROM assay_catalog;

-- 3. Fact: Cold-Chain Telemetry + Out-of-Sample ML Forecasts & Errors
CREATE OR REPLACE VIEW vw_bi_fact_cold_chain AS
SELECT
    t.telemetry_id,
    t.equipment_id,
    e.equipment_code,
    e.equipment_name,
    e.equipment_category,
    e.lab_zone,
    t.recorded_at,
    (t.recorded_at AT TIME ZONE 'UTC')::DATE AS recorded_date,
    t.temperature_c,
    e.target_temp_c,
    e.min_temp_c,
    e.max_temp_c,
    t.ambient_temp_c,
    t.compressor_load_pct,
    t.door_open_seconds,
    t.power_draw_watts,
    ROUND((t.power_draw_watts / NULLIF(t.compressor_load_pct, 0)), 3) AS watts_per_load_pct,
    (t.temperature_c > e.max_temp_c OR t.temperature_c < e.min_temp_c) AS raw_threshold_breach,
    f.baseline_pred AS forecast_baseline_c,
    f.model_pred    AS forecast_xgb_c,
    ABS(t.temperature_c - f.baseline_pred) AS abs_error_baseline_c,
    ABS(t.temperature_c - f.model_pred)    AS abs_error_xgb_c,
    f.anomaly_score,
    COALESCE(f.is_anomaly, FALSE)          AS is_ml_anomaly
FROM cold_chain_telemetry t
JOIN lab_equipment e USING (equipment_id)
LEFT JOIN ml_forecasts f
    ON f.stream_type = 'COLD_CHAIN_TEMP'
   AND f.target_entity_code = e.equipment_code
   AND f.forecast_timestamp = t.recorded_at;

-- 4. Fact: Hourly Clinical Analyzer TAT, Reagent Stress & ML Forecasts
CREATE OR REPLACE VIEW vw_bi_fact_assay_tat_hourly AS
SELECT
    h.analyzer_id,
    h.analyzer_code,
    h.analyzer_category,
    h.reagent_fridge_code,
    h.hour_bucket,
    (h.hour_bucket AT TIME ZONE 'UTC')::DATE AS run_date,
    h.hour_of_day,
    h.is_weekday,
    h.sample_volume,
    h.stat_volume,
    ROUND(h.avg_queue_wait_min::NUMERIC, 2)   AS avg_queue_wait_min,
    ROUND(h.avg_tat_min::NUMERIC, 2)          AS avg_tat_min,
    ROUND(h.stat_avg_tat_min::NUMERIC, 2)     AS stat_avg_tat_min,
    ROUND((100.0 * h.qc_rerun_rate)::NUMERIC, 2)   AS qc_rerun_pct,
    ROUND((100.0 * h.sla_breach_rate)::NUMERIC, 2) AS sla_breach_pct,
    ROUND(h.fridge_avg_temp_c::NUMERIC, 2)    AS fridge_avg_temp_c,
    ROUND(h.fridge_roll_max_6h_c::NUMERIC, 2) AS fridge_roll_max_6h_c,
    (h.fridge_roll_max_6h_c > 7.5)            AS is_reagent_thermally_stressed,
    f.baseline_pred                           AS forecast_baseline_tat_min,
    f.model_pred                              AS forecast_xgb_tat_min,
    ABS(h.avg_tat_min::NUMERIC - f.baseline_pred) AS abs_error_baseline_min,
    ABS(h.avg_tat_min::NUMERIC - f.model_pred)    AS abs_error_xgb_min,
    f.anomaly_score,
    COALESCE(f.is_anomaly, FALSE)             AS is_ml_anomaly
FROM vw_ml_hourly_tat_features h
LEFT JOIN ml_forecasts f
    ON f.stream_type = 'HOURLY_ASSAY_TAT'
   AND f.target_entity_code = h.analyzer_code
   AND f.forecast_timestamp = h.hour_bucket;

-- 5. Fact: Actionable Domain & Predictive Operations Alerts
CREATE OR REPLACE VIEW vw_bi_fact_alerts AS
SELECT
    a.alert_id,
    a.alert_timestamp,
    (a.alert_timestamp AT TIME ZONE 'UTC')::DATE AS alert_date,
    a.severity,
    a.domain,
    a.entity_code,
    e.equipment_name,
    e.lab_zone,
    a.rule_code,
    a.alert_title,
    a.alert_detail,
    a.observed_value,
    a.threshold_value,
    a.acknowledged
FROM ops_alerts a
LEFT JOIN lab_equipment e
    ON e.equipment_code = a.entity_code;
