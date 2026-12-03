-- ============================================================================
-- PHASE 7: REAL EMPIRICAL HOSPITAL VALIDATION SCHEMA (MIMIC-IV Demo v2.2)
-- Source: Beth Israel Deaconess Medical Center (PhysioNet Open Access Demo)
-- ============================================================================

-- 1. Clinical Data Hygiene & Anomaly Audit Funnel
CREATE TABLE IF NOT EXISTS real_mimic_dq_audit (
    stage_order     INTEGER PRIMARY KEY,
    stage_name      VARCHAR(80) NOT NULL,
    row_count       INTEGER NOT NULL,
    dropped_count   INTEGER NOT NULL,
    clinical_reason TEXT NOT NULL
);

-- 2. Validated Real Hospital Specimen Turnaround Logs + Out-of-Sample Predictions
CREATE TABLE IF NOT EXISTS real_mimic_specimens (
    specimen_id         BIGINT PRIMARY KEY,
    subject_id          INTEGER NOT NULL,
    hadm_id             DOUBLE PRECISION,
    primary_category    VARCHAR(32) NOT NULL,
    fluid               VARCHAR(32) NOT NULL,
    priority            VARCHAR(20) NOT NULL,
    analyte_count       INTEGER NOT NULL,
    sample_assays       VARCHAR(180) NOT NULL,
    charttime           TIMESTAMP NOT NULL,
    storetime           TIMESTAMP NOT NULL,
    hour_of_day         INTEGER NOT NULL,
    iso_day_of_week     INTEGER NOT NULL,
    actual_tat_min      NUMERIC(8, 2) NOT NULL,
    sla_target_min      INTEGER NOT NULL,
    sla_breached        BOOLEAN NOT NULL,
    split_role          VARCHAR(12) NOT NULL CHECK (split_role IN ('TRAIN', 'TEST')),
    naive_global_pred   NUMERIC(8, 2),
    dept_baseline_pred  NUMERIC(8, 2),
    xgb_pred_min        NUMERIC(8, 2)
);

CREATE INDEX IF NOT EXISTS idx_real_mimic_split_cat
    ON real_mimic_specimens (split_role, primary_category);

-- 3. Power BI Ready View over Real MIMIC-IV Holdout & Full Specimens
CREATE OR REPLACE VIEW vw_bi_real_mimic_validation AS
SELECT
    specimen_id,
    subject_id,
    primary_category,
    fluid,
    priority,
    analyte_count,
    sample_assays,
    charttime,
    hour_of_day,
    iso_day_of_week,
    actual_tat_min,
    sla_target_min,
    sla_breached,
    split_role,
    naive_global_pred,
    dept_baseline_pred,
    xgb_pred_min,
    ABS(actual_tat_min - dept_baseline_pred) AS abs_err_dept_baseline,
    ABS(actual_tat_min - xgb_pred_min)       AS abs_err_xgb
FROM real_mimic_specimens;
