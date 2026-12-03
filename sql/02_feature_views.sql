-- ============================================================================
-- PHASE 3: CAUSAL SQL WINDOW VIEWS & TIME-SERIES FEATURE STORE
-- Project: Predictive Lab & Clinical Operations Analytics Engine
-- ============================================================================
-- KEY MASTERY PRINCIPLES IMPLEMENTED HERE:
--   1. STRICT CAUSALITY (NO DATA LEAKAGE):
--      Every input feature (`X`) uses ONLY `LAG(...)` or `ROWS BETWEEN N PRECEDING
--      AND CURRENT ROW`. `LEAD(...)` is used EXCLUSIVELY to construct the future
--      ground-truth target (`y`) for supervised training & backtesting.
--   2. GAPLESS TIME SPINE (`generate_series`):
--      Event logs (`clinical_assay_runs`) can have quiet overnight hours with 0
--      arrivals. Applying `LAG(col, 1)` on a sparse `GROUP BY` silently shifts
--      time steps! Building an explicit hourly spine guarantees `LAG(..., 1)` is
--      always strictly `t - 1 hour`.
--   3. CROSS-STREAM FEATURE FUSION:
--      `vw_ml_hourly_tat_features` joins upstream `cold_chain_telemetry` reagent
--      temperatures directly onto downstream analyzer throughput logs.
-- ============================================================================

-- ----------------------------------------------------------------------------
-- VIEW 1: Cold-Chain Sensor Drift & Anomaly Feature Store (15-min grain)
-- Target (`y`): `target_temp_next_4h` (16 intervals = 4 hours ahead)
-- ----------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_ml_cold_chain_features AS
WITH base AS (
    SELECT
        t.equipment_id,
        e.equipment_code,
        e.equipment_category,
        e.target_temp_c::DOUBLE PRECISION AS target_temp_c,
        e.min_temp_c::DOUBLE PRECISION    AS min_temp_c,
        e.max_temp_c::DOUBLE PRECISION    AS max_temp_c,
        t.recorded_at,
        t.temperature_c::DOUBLE PRECISION       AS temperature_c,
        t.ambient_temp_c::DOUBLE PRECISION      AS ambient_temp_c,
        t.compressor_load_pct::DOUBLE PRECISION AS compressor_load_pct,
        t.door_open_seconds,
        t.power_draw_watts::DOUBLE PRECISION    AS power_draw_watts,

        -- Causal lags (15m steps: 4 steps = 1h, 16 steps = 4h, 24 steps = 6h, 96 steps = 24h)
        LAG(t.temperature_c::DOUBLE PRECISION, 1)  OVER w AS temp_lag_15m,
        LAG(t.temperature_c::DOUBLE PRECISION, 4)  OVER w AS temp_lag_1h,
        LAG(t.temperature_c::DOUBLE PRECISION, 16) OVER w AS temp_lag_4h,
        LAG(t.temperature_c::DOUBLE PRECISION, 96) OVER w AS temp_lag_24h,

        -- Causal rolling statistics (strictly PRECEDING -> CURRENT ROW)
        AVG(t.temperature_c::DOUBLE PRECISION) OVER (
            PARTITION BY t.equipment_id ORDER BY t.recorded_at
            ROWS BETWEEN 7 PRECEDING AND CURRENT ROW
        ) AS temp_roll_avg_2h,
        STDDEV_SAMP(t.temperature_c::DOUBLE PRECISION) OVER (
            PARTITION BY t.equipment_id ORDER BY t.recorded_at
            ROWS BETWEEN 7 PRECEDING AND CURRENT ROW
        ) AS temp_roll_std_2h,
        AVG(t.temperature_c::DOUBLE PRECISION) OVER (
            PARTITION BY t.equipment_id ORDER BY t.recorded_at
            ROWS BETWEEN 23 PRECEDING AND CURRENT ROW
        ) AS temp_roll_avg_6h,

        -- Mechanical / compressor strain indicators (leading indicators of seal/valve wear!)
        AVG(t.compressor_load_pct::DOUBLE PRECISION) OVER (
            PARTITION BY t.equipment_id ORDER BY t.recorded_at
            ROWS BETWEEN 15 PRECEDING AND CURRENT ROW
        ) AS load_roll_avg_4h,
        LAG(t.compressor_load_pct::DOUBLE PRECISION, 24) OVER w AS load_lag_6h,
        AVG(t.power_draw_watts::DOUBLE PRECISION) OVER (
            PARTITION BY t.equipment_id ORDER BY t.recorded_at
            ROWS BETWEEN 15 PRECEDING AND CURRENT ROW
        ) AS power_roll_avg_4h,

        -- Door-opening disturbance memory (distinguishes benign transient vs true failure!)
        SUM(t.door_open_seconds) OVER (
            PARTITION BY t.equipment_id ORDER BY t.recorded_at
            ROWS BETWEEN 3 PRECEDING AND CURRENT ROW
        ) AS door_seconds_roll_1h,

        -- SUPERVISED TARGET ONLY: Temperature 4 hours (16 x 15min) into the future
        LEAD(t.temperature_c::DOUBLE PRECISION, 16) OVER w AS target_temp_next_4h

    FROM cold_chain_telemetry t
    JOIN lab_equipment e USING (equipment_id)
    WINDOW w AS (PARTITION BY t.equipment_id ORDER BY t.recorded_at)
)
SELECT
    equipment_id,
    equipment_code,
    equipment_category,
    recorded_at,
    target_temp_c,
    min_temp_c,
    max_temp_c,
    temperature_c,
    ambient_temp_c,
    compressor_load_pct,
    door_open_seconds,
    power_draw_watts,
    (temperature_c - target_temp_c)                             AS temp_deviation_c,
    temp_lag_15m,
    temp_lag_1h,
    temp_lag_4h,
    temp_lag_24h,
    (temperature_c - temp_lag_1h)                               AS temp_velocity_1h,
    (temperature_c - temp_lag_4h)                               AS temp_velocity_4h,
    temp_roll_avg_2h,
    COALESCE(temp_roll_std_2h, 0.0)                             AS temp_roll_std_2h,
    temp_roll_avg_6h,
    load_roll_avg_4h,
    (compressor_load_pct - COALESCE(load_lag_6h, compressor_load_pct)) AS load_delta_6h,
    power_roll_avg_4h,
    (power_draw_watts / NULLIF(compressor_load_pct, 0.0))       AS watts_per_load_pct,
    door_seconds_roll_1h,
    EXTRACT(HOUR FROM recorded_at)::INTEGER                     AS hour_of_day,
    EXTRACT(ISODOW FROM recorded_at)::INTEGER                   AS iso_day_of_week,
    target_temp_next_4h
FROM base;


-- ----------------------------------------------------------------------------
-- VIEW 2: Hourly Clinical Lab Turnaround Time (TAT) Feature Store (1-hr grain)
-- Target (`y`): `target_tat_next_2h` (Average Analyzer TAT 2 hours ahead)
-- ----------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_ml_hourly_tat_features AS
WITH bounds AS (
    SELECT
        date_trunc('hour', MIN(received_at)) AS min_hr,
        date_trunc('hour', MAX(received_at)) AS max_hr
    FROM clinical_assay_runs
),
analyzers AS (
    -- Map each clinical analyzer to its primary upstream reagent storage unit
    SELECT DISTINCT
        r.analyzer_id,
        e_anz.equipment_code AS analyzer_code,
        e_anz.equipment_category AS analyzer_category,
        r.reagent_storage_id,
        e_frg.equipment_code AS reagent_fridge_code
    FROM clinical_assay_runs r
    JOIN lab_equipment e_anz ON e_anz.equipment_id = r.analyzer_id
    LEFT JOIN lab_equipment e_frg ON e_frg.equipment_id = r.reagent_storage_id
),
hourly_spine AS (
    -- Gapless hourly grid across all analyzers
    SELECT
        a.analyzer_id,
        a.analyzer_code,
        a.analyzer_category,
        a.reagent_storage_id,
        a.reagent_fridge_code,
        gs AS hour_bucket
    FROM analyzers a
    CROSS JOIN bounds b
    CROSS JOIN LATERAL generate_series(b.min_hr, b.max_hr, INTERVAL '1 hour') AS gs
),
hourly_runs AS (
    SELECT
        analyzer_id,
        date_trunc('hour', received_at) AS hour_bucket,
        COUNT(*)::INTEGER AS sample_volume,
        SUM(CASE WHEN priority = 'STAT' THEN 1 ELSE 0 END)::INTEGER AS stat_volume,
        AVG(queue_wait_minutes::DOUBLE PRECISION) AS avg_queue_wait_min,
        AVG(total_tat_minutes::DOUBLE PRECISION)  AS avg_tat_min,
        AVG(CASE WHEN priority = 'STAT' THEN total_tat_minutes::DOUBLE PRECISION END) AS stat_avg_tat_min,
        AVG(CASE WHEN qc_rerun_flag THEN 1.0 ELSE 0.0 END) AS qc_rerun_rate,
        AVG(CASE WHEN sla_breached THEN 1.0 ELSE 0.0 END)  AS sla_breach_rate
    FROM clinical_assay_runs
    GROUP BY analyzer_id, date_trunc('hour', received_at)
),
hourly_fridge AS (
    SELECT
        equipment_id AS reagent_storage_id,
        date_trunc('hour', recorded_at) AS hour_bucket,
        AVG(temperature_c::DOUBLE PRECISION) AS fridge_avg_temp_c,
        MAX(temperature_c::DOUBLE PRECISION) AS fridge_max_temp_c
    FROM cold_chain_telemetry
    GROUP BY equipment_id, date_trunc('hour', recorded_at)
),
joined AS (
    SELECT
        s.analyzer_id,
        s.analyzer_code,
        s.analyzer_category,
        s.reagent_fridge_code,
        s.hour_bucket,
        COALESCE(r.sample_volume, 0)         AS sample_volume,
        COALESCE(r.stat_volume, 0)           AS stat_volume,
        COALESCE(r.avg_queue_wait_min, 2.5)  AS avg_queue_wait_min,
        COALESCE(r.avg_tat_min, 18.0)        AS avg_tat_min,
        COALESCE(r.stat_avg_tat_min, r.avg_tat_min, 16.0) AS stat_avg_tat_min,
        COALESCE(r.qc_rerun_rate, 0.0)       AS qc_rerun_rate,
        COALESCE(r.sla_breach_rate, 0.0)     AS sla_breach_rate,
        COALESCE(f.fridge_avg_temp_c, 4.2)   AS fridge_avg_temp_c,
        COALESCE(f.fridge_max_temp_c, 4.5)   AS fridge_max_temp_c
    FROM hourly_spine s
    LEFT JOIN hourly_runs r
        ON r.analyzer_id = s.analyzer_id AND r.hour_bucket = s.hour_bucket
    LEFT JOIN hourly_fridge f
        ON f.reagent_storage_id = s.reagent_storage_id AND f.hour_bucket = s.hour_bucket
)
SELECT
    analyzer_id,
    analyzer_code,
    analyzer_category,
    reagent_fridge_code,
    hour_bucket,
    sample_volume,
    stat_volume,
    avg_queue_wait_min,
    avg_tat_min,
    stat_avg_tat_min,
    qc_rerun_rate,
    sla_breach_rate,
    fridge_avg_temp_c,
    -- Cross-stream 6-hour rolling max reagent fridge temp (captures reagent thermal degradation!)
    MAX(fridge_max_temp_c) OVER (
        PARTITION BY analyzer_id ORDER BY hour_bucket
        ROWS BETWEEN 5 PRECEDING AND CURRENT ROW
    ) AS fridge_roll_max_6h_c,

    -- Causal throughput & queue velocity features
    LAG(avg_tat_min, 1)  OVER w AS tat_lag_1h,
    LAG(avg_tat_min, 2)  OVER w AS tat_lag_2h,
    LAG(avg_tat_min, 24) OVER w AS tat_lag_24h,
    AVG(avg_tat_min) OVER (
        PARTITION BY analyzer_id ORDER BY hour_bucket
        ROWS BETWEEN 3 PRECEDING AND CURRENT ROW
    ) AS tat_roll_avg_4h,
    AVG(sample_volume::DOUBLE PRECISION) OVER (
        PARTITION BY analyzer_id ORDER BY hour_bucket
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ) AS volume_roll_avg_3h,
    (sample_volume - COALESCE(LAG(sample_volume, 1) OVER w, sample_volume)) AS volume_delta_1h,
    AVG(qc_rerun_rate) OVER (
        PARTITION BY analyzer_id ORDER BY hour_bucket
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ) AS qc_rerun_roll_3h,

    EXTRACT(HOUR FROM hour_bucket)::INTEGER   AS hour_of_day,
    EXTRACT(ISODOW FROM hour_bucket)::INTEGER AS iso_day_of_week,
    CASE WHEN EXTRACT(ISODOW FROM hour_bucket) <= 5 THEN 1 ELSE 0 END AS is_weekday,

    -- SUPERVISED TARGET ONLY: Analyzer average TAT 2 hours ahead
    LEAD(avg_tat_min, 2) OVER w AS target_tat_next_2h
FROM joined
WINDOW w AS (PARTITION BY analyzer_id ORDER BY hour_bucket);
