-- ============================================================================
-- PHASE 1: RELATIONAL TELEMETRY & CLINICAL OPS SCHEMA (PostgreSQL 17)
-- Project: Predictive Lab & Clinical Operations Analytics Engine
-- ============================================================================
-- ARCHITECTURAL WHY:
--   1. Reference / Dimension tables (`lab_equipment`, `assay_catalog`) store
--      domain thresholds (GMP min/max temp, clinical SLA turnaround targets)
--      separately from high-volume telemetry so regulatory limits can be
--      updated without rewriting millions of log rows.
--   2. Fact / Telemetry tables (`cold_chain_telemetry`, `clinical_assay_runs`)
--      are linked via `reagent_storage_id`: when a reagent fridge suffers
--      thermal drift, downstream analyzers experience higher QC rerun rates
--      and Turnaround Time (TAT) bottlenecks.
--   3. Composite B-Tree indexes on `(entity_id, timestamp DESC)` accelerate
--      both SQL lag/rolling-window feature engineering and BI queries.
-- ============================================================================

-- 1. Equipment Registry (Cold-Chain Storage Units + Clinical Analyzers)
CREATE TABLE IF NOT EXISTS lab_equipment (
    equipment_id        SERIAL PRIMARY KEY,
    equipment_code      VARCHAR(32) UNIQUE NOT NULL,   -- e.g., 'FRZ-ULT-01', 'CHEM-ANZ-01'
    equipment_name      VARCHAR(100) NOT NULL,
    equipment_category  VARCHAR(32) NOT NULL CHECK (
        equipment_category IN ('ULT_FREEZER_80C', 'REAGENT_FRIDGE_4C', 'CHEM_ANALYZER', 'PCR_CYCLER', 'HEMATOLOGY_ANALYZER')
    ),
    lab_zone            VARCHAR(50) NOT NULL,          -- e.g., 'Biobank Wing A', 'Core STAT Lab'
    target_temp_c       NUMERIC(6, 2),                 -- NULL for non-thermal analyzers
    min_temp_c          NUMERIC(6, 2),                 -- Lower GMP/CLIA bound
    max_temp_c          NUMERIC(6, 2),                 -- Upper GMP/CLIA bound
    installed_date      DATE NOT NULL,
    status              VARCHAR(20) NOT NULL DEFAULT 'ACTIVE' CHECK (
        status IN ('ACTIVE', 'MAINTENANCE', 'DECOMMISSIONED')
    )
);

-- 2. Clinical Assay Catalog & Regulatory SLA Targets
CREATE TABLE IF NOT EXISTS assay_catalog (
    assay_id                SERIAL PRIMARY KEY,
    assay_code              VARCHAR(32) UNIQUE NOT NULL, -- e.g., 'TROP_I_STAT', 'CBC_DIFF', 'VIRAL_PCR'
    assay_name              VARCHAR(100) NOT NULL,
    analyzer_category       VARCHAR(32) NOT NULL,        -- Matches lab_equipment.equipment_category
    default_priority        VARCHAR(16) NOT NULL CHECK (default_priority IN ('STAT', 'ROUTINE')),
    sla_tat_minutes         INTEGER NOT NULL CHECK (sla_tat_minutes > 0),
    requires_cold_reagent   BOOLEAN NOT NULL DEFAULT TRUE
);

-- 3. High-Frequency Cold-Chain Sensor Telemetry (15-min intervals)
CREATE TABLE IF NOT EXISTS cold_chain_telemetry (
    telemetry_id        BIGSERIAL PRIMARY KEY,
    equipment_id        INTEGER NOT NULL REFERENCES lab_equipment(equipment_id) ON DELETE CASCADE,
    recorded_at         TIMESTAMPTZ NOT NULL,
    temperature_c       NUMERIC(6, 2) NOT NULL,
    ambient_temp_c      NUMERIC(5, 2) NOT NULL,
    compressor_load_pct NUMERIC(5, 2) NOT NULL CHECK (compressor_load_pct BETWEEN 0 AND 100),
    door_open_seconds   INTEGER NOT NULL DEFAULT 0 CHECK (door_open_seconds >= 0),
    power_draw_watts    NUMERIC(7, 2) NOT NULL CHECK (power_draw_watts >= 0),
    UNIQUE (equipment_id, recorded_at)
);

CREATE INDEX IF NOT EXISTS idx_cold_chain_equip_time
    ON cold_chain_telemetry (equipment_id, recorded_at DESC);

-- 4. Clinical Lab Sample & Assay Execution Logs
CREATE TABLE IF NOT EXISTS clinical_assay_runs (
    run_id              BIGSERIAL PRIMARY KEY,
    sample_barcode      VARCHAR(40) UNIQUE NOT NULL,
    assay_id            INTEGER NOT NULL REFERENCES assay_catalog(assay_id),
    analyzer_id         INTEGER NOT NULL REFERENCES lab_equipment(equipment_id),
    reagent_storage_id  INTEGER REFERENCES lab_equipment(equipment_id), -- Links cold-chain health -> assay QC!
    priority            VARCHAR(16) NOT NULL CHECK (priority IN ('STAT', 'ROUTINE')),
    received_at         TIMESTAMPTZ NOT NULL,
    started_at          TIMESTAMPTZ NOT NULL,
    completed_at        TIMESTAMPTZ NOT NULL,
    queue_wait_minutes  NUMERIC(7, 2) NOT NULL CHECK (queue_wait_minutes >= 0),
    processing_minutes  NUMERIC(7, 2) NOT NULL CHECK (processing_minutes > 0),
    total_tat_minutes   NUMERIC(7, 2) NOT NULL CHECK (total_tat_minutes > 0),
    qc_rerun_flag       BOOLEAN NOT NULL DEFAULT FALSE,
    sla_breached        BOOLEAN NOT NULL DEFAULT FALSE,
    CHECK (started_at >= received_at AND completed_at >= started_at)
);

CREATE INDEX IF NOT EXISTS idx_assay_runs_received
    ON clinical_assay_runs (received_at DESC);

CREATE INDEX IF NOT EXISTS idx_assay_runs_analyzer_time
    ON clinical_assay_runs (analyzer_id, received_at DESC);

-- 5. ML Forecasting Ledger (Baseline vs. Challenger Model Proof Points)
CREATE TABLE IF NOT EXISTS ml_forecasts (
    forecast_id             BIGSERIAL PRIMARY KEY,
    stream_type             VARCHAR(32) NOT NULL CHECK (
        stream_type IN ('COLD_CHAIN_TEMP', 'HOURLY_ASSAY_TAT')
    ),
    target_entity_code      VARCHAR(32) NOT NULL,      -- Equipment code or Assay/Lab stream code
    forecast_timestamp      TIMESTAMPTZ NOT NULL,      -- Timestamp being predicted
    actual_value            NUMERIC(8, 3),             -- Populated for historical evaluation / backtest
    baseline_pred           NUMERIC(8, 3) NOT NULL,    -- Naive persistence / moving-average baseline
    model_pred              NUMERIC(8, 3) NOT NULL,    -- XGBoost / Gradient Boosted forecast
    anomaly_score           NUMERIC(6, 4),             -- Isolation Forest / residual score
    is_anomaly              BOOLEAN NOT NULL DEFAULT FALSE,
    model_version           VARCHAR(32) NOT NULL DEFAULT 'xgb_v1',
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (stream_type, target_entity_code, forecast_timestamp, model_version)
);

CREATE INDEX IF NOT EXISTS idx_forecasts_stream_time
    ON ml_forecasts (stream_type, target_entity_code, forecast_timestamp DESC);

-- 6. Domain-Specific Operational & Regulatory Alerts
CREATE TABLE IF NOT EXISTS ops_alerts (
    alert_id            BIGSERIAL PRIMARY KEY,
    alert_timestamp     TIMESTAMPTZ NOT NULL,
    severity            VARCHAR(16) NOT NULL CHECK (severity IN ('INFO', 'WARNING', 'CRITICAL')),
    domain              VARCHAR(32) NOT NULL CHECK (
        domain IN ('COLD_CHAIN_GMP', 'COMPRESSOR_DEGRADATION', 'CLINICAL_TAT_SLA', 'CROSS_STREAM_REAGENT_RISK')
    ),
    entity_code         VARCHAR(32) NOT NULL,
    rule_code           VARCHAR(40) NOT NULL,          -- e.g., 'GMP_SUSTAINED_EXCURSION_30M', 'PRED_FREEZER_DRIFT_4H'
    alert_title         VARCHAR(140) NOT NULL,
    alert_detail        TEXT NOT NULL,
    observed_value      NUMERIC(8, 3),
    threshold_value     NUMERIC(8, 3),
    acknowledged        BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE INDEX IF NOT EXISTS idx_alerts_time_sev
    ON ops_alerts (alert_timestamp DESC, severity);
