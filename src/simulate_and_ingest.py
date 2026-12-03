"""Phase 2: Physics-informed life-science telemetry simulator & bulk PostgreSQL loader.

Generates 90 days of:
  1. Cold-chain telemetry (15-min intervals across 4 storage units = 34,560 rows)
     - Normal diurnal HVAC cycles + benign door-open transients
     - Progressive compressor seal/valve degradation on FRZ-ULT-01 (power & load rise before temp breaches!)
     - Recurrent condenser thermal drift episodes on FRG-REG-01 (stressing chemistry reagents)
  2. Clinical LIMS assay runs (~48,000 sample runs across 3 analyzers & 4 assays)
     - Realistic hospital arrival waves (06:30-11:00 weekday morning phlebotomy surge, ED overnight STATs)
     - Queue backlog dynamics (M/G/1-like carryover congestion across hours)
     - Cross-stream causal link: thermal stress in FRG-REG-01 spikes QC reruns & TAT on CHEM-ANZ-01!
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import time
import numpy as np
import pandas as pd
import psycopg2
from psycopg2.extras import execute_values

from src.db import get_psycopg2_conn


EQUIPMENT_SEED = [
    # code, name, category, zone, target_c, min_c, max_c, installed_date
    ("FRZ-ULT-01", "Biobank Ultra-Low Freezer #1", "ULT_FREEZER_80C", "Biobank Wing A", -80.0, -85.0, -70.0, "2022-03-15"),
    ("FRZ-ULT-02", "Biobank Ultra-Low Freezer #2", "ULT_FREEZER_80C", "Biobank Wing A", -80.0, -85.0, -70.0, "2023-08-01"),
    ("FRG-REG-01", "Core Chemistry Reagent Fridge #1", "REAGENT_FRIDGE_4C", "Core STAT Lab", 4.5, 2.0, 8.0, "2021-11-10"),
    ("FRG-REG-02", "Molecular & Hema Reagent Fridge #2", "REAGENT_FRIDGE_4C", "Molecular Suite", 4.0, 2.0, 8.0, "2024-01-20"),
    ("CHEM-ANZ-01", "High-Throughput Chemistry Analyzer A1", "CHEM_ANALYZER", "Core STAT Lab", None, None, None, "2022-06-01"),
    ("HEMA-ANZ-01", "Automated Hematology Cell Counter H1", "HEMATOLOGY_ANALYZER", "Core STAT Lab", None, None, None, "2023-02-14"),
    ("PCR-CYC-01", "Multiplex RT-PCR Thermal Cycler M1", "PCR_CYCLER", "Molecular Suite", None, None, None, "2023-09-10"),
]

ASSAY_SEED = [
    # code, name, analyzer_category, default_priority, sla_tat_minutes, requires_cold_reagent
    ("TROP_I_STAT", "High-Sensitivity Cardiac Troponin-I", "CHEM_ANALYZER", "STAT", 45, True),
    ("CMP_14", "Comprehensive Metabolic Panel (14-Analyte)", "CHEM_ANALYZER", "ROUTINE", 120, True),
    ("CBC_DIFF", "Complete Blood Count with Automated Diff", "HEMATOLOGY_ANALYZER", "STAT", 60, True),
    ("VIRAL_PCR", "Respiratory Viral 4-Plex RT-PCR", "PCR_CYCLER", "ROUTINE", 240, True),
]


def simulate_cold_chain(
    equip_id_map: dict[str, int],
    start_ts: datetime,
    days: int = 90,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Simulate 15-minute sensor telemetry for all 4 cold-chain storage units."""
    rng = np.random.default_rng(seed)
    n_steps = days * 96  # 96 intervals of 15 minutes per day
    timestamps = pd.date_range(start=start_ts, periods=n_steps, freq="15min", tz="UTC")

    hours = timestamps.hour + timestamps.minute / 60.0
    day_idx = np.arange(n_steps) / 96.0
    is_weekday = (timestamps.day_of_week < 5).astype(float)

    # Lab HVAC ambient temperature: ~21.5C at night, ~23.2C mid-afternoon
    ambient_base = 22.2 + 0.9 * np.sin(2 * np.pi * (hours - 9.0) / 24.0)

    records: list[pd.DataFrame] = []
    frg_reg_01_temp_series: pd.Series | None = None

    for code in ["FRZ-ULT-01", "FRZ-ULT-02", "FRG-REG-01", "FRG-REG-02"]:
        eq_id = equip_id_map[code]
        is_ult = code.startswith("FRZ")
        target = -80.0 if is_ult else (4.5 if code == "FRG-REG-01" else 4.0)

        ambient = ambient_base + rng.normal(0, 0.25, n_steps)

        # Door openings happen mostly during lab active shifts (07:00 - 18:00), higher on weekdays
        active_window = ((hours >= 7.0) & (hours <= 18.0)).astype(float)
        door_prob = 0.015 + 0.065 * active_window * (0.4 + 0.6 * is_weekday)
        door_open_events = rng.random(n_steps) < door_prob
        door_seconds = np.where(
            door_open_events,
            rng.integers(12, 95, size=n_steps),
            0,
        )

        # Thermal response with autoregressive inertia (Newton's law of cooling + disturbances)
        temp = np.zeros(n_steps, dtype=float)
        comp_load = np.zeros(n_steps, dtype=float)
        power_w = np.zeros(n_steps, dtype=float)

        temp[0] = target + rng.normal(0, 0.2)

        for t in range(1, n_steps):
            d = day_idx[t]
            # Baseline compressor degradation / fault physics
            drift_push = 0.0
            cooling_efficiency = 1.0
            degradation_load_penalty = 0.0
            power_inefficiency = 1.0

            if code == "FRZ-ULT-01" and d >= 70.0:
                # Progressive vacuum seal + compressor valve wear over final 20 days:
                # Days 70-78: Silent phase — load & power climb while controller still holds ~ -78C to -75C.
                # Days 79-90: Capacity saturates — cooling_efficiency drops and temp drifts past -70C GMP limit!
                severity = (d - 70.0) / 20.0  # 0.0 -> 1.0
                degradation_load_penalty = 24.0 * severity + 16.0 * (severity**2)
                power_inefficiency = 1.0 + 0.34 * severity
                if severity <= 0.42:
                    drift_push = 0.95 * (severity / 0.42)
                else:
                    sat = (severity - 0.42) / 0.58  # 0.0 -> 1.0 over Days 78.4 - 90
                    cooling_efficiency = 1.0 - 0.55 * sat
                    drift_push = 0.95 + 1.45 * (sat**1.2)

            elif code == "FRG-REG-01":
                # Two condenser icing / thermostat drift episodes: Days 32-36.5 and Days 80-87.5
                if 32.0 <= d <= 36.5:
                    ep = np.sin(np.pi * (d - 32.0) / 4.5)
                    cooling_efficiency = 1.0 - 0.45 * ep
                    drift_push = 0.62 * ep
                    degradation_load_penalty = 22.0 * ep
                elif 80.0 <= d <= 87.5:
                    ep = np.sin(np.pi * (d - 80.0) / 7.5)
                    cooling_efficiency = 1.0 - 0.52 * ep
                    drift_push = 0.74 * ep
                    degradation_load_penalty = 28.0 * ep

            # Door-open transient heat influx (decays naturally via restoring pull in next steps)
            door_heat = (door_seconds[t] / 60.0) * (2.10 if is_ult else 2.65)
            ambient_coupling = 0.018 * (ambient[t] - 22.0)
            restoring_pull = -0.24 * cooling_efficiency * (temp[t - 1] - target)
            noise = rng.normal(0, 0.16 if is_ult else 0.09)

            temp[t] = temp[t - 1] + restoring_pull + door_heat + drift_push + ambient_coupling + noise

            # Compressor load responds to temperature error, ambient heat, and mechanical wear
            temp_error = max(0.0, temp[t] - target)
            base_load = (54.0 if is_ult else 34.0) + 3.2 * temp_error + 1.4 * (ambient[t] - 22.0)
            comp_load[t] = np.clip(
                base_load + degradation_load_penalty + rng.normal(0, 2.0),
                10.0,
                100.0,
            )
            rated_watts = 920.0 if is_ult else 260.0
            power_w[t] = rated_watts * (0.35 + 0.65 * (comp_load[t] / 100.0)) * power_inefficiency + rng.normal(0, 8.0)

        comp_load[0] = comp_load[1]
        power_w[0] = power_w[1]

        df_unit = pd.DataFrame(
            {
                "equipment_id": eq_id,
                "recorded_at": timestamps,
                "temperature_c": np.round(temp, 2),
                "ambient_temp_c": np.round(ambient, 2),
                "compressor_load_pct": np.round(comp_load, 2),
                "door_open_seconds": door_seconds,
                "power_draw_watts": np.round(np.maximum(power_w, 40.0), 2),
            }
        )
        records.append(df_unit)

        if code == "FRG-REG-01":
            frg_reg_01_temp_series = pd.Series(temp, index=timestamps)

    assert frg_reg_01_temp_series is not None
    return pd.concat(records, ignore_index=True), frg_reg_01_temp_series


def simulate_clinical_assays(
    equip_id_map: dict[str, int],
    assay_info_map: dict[str, dict],
    frg_reg_01_temp: pd.Series,
    start_ts: datetime,
    days: int = 90,
    seed: int = 101,
) -> pd.DataFrame:
    """Simulate hospital sample arrivals, analyzer queue congestion, and reagent-induced QC reruns."""
    rng = np.random.default_rng(seed)
    hourly_index = pd.date_range(start=start_ts, periods=days * 24, freq="1h", tz="UTC")

    # 6-hour rolling max temperature of FRG-REG-01 drives Chemistry reagent instability
    frg01_hourly_max6h = frg_reg_01_temp.resample("1h").max().rolling(6, min_periods=1).max()

    analyzer_for_assay = {
        "TROP_I_STAT": ("CHEM-ANZ-01", "FRG-REG-01", 16.0, 26),  # (analyzer, fridge, base_proc_min, hourly_cap)
        "CMP_14": ("CHEM-ANZ-01", "FRG-REG-01", 24.0, 26),
        "CBC_DIFF": ("HEMA-ANZ-01", "FRG-REG-02", 12.0, 24),
        "VIRAL_PCR": ("PCR-CYC-01", "FRG-REG-02", 78.0, 10),
    }

    # Track carryover backlog (in sample equivalents) per analyzer from hour to hour
    analyzer_backlog = {"CHEM-ANZ-01": 0.0, "HEMA-ANZ-01": 0.0, "PCR-CYC-01": 0.0}

    rows: list[tuple] = []
    sample_seq = 100_000

    for hr_ts in hourly_index:
        hr = hr_ts.hour
        is_wkday = hr_ts.day_of_week < 5

        # Realistic hospital phlebotomy arrival curve:
        # Sharp morning ward draw peak (06:00-10:00), afternoon clinic peak (13:00-16:00), overnight ED baseline
        morning_surge = 1.65 * np.exp(-0.5 * ((hr - 8.0) / 1.8) ** 2) if is_wkday else 0.75 * np.exp(-0.5 * ((hr - 8.5) / 2.2) ** 2)
        clinic_wave = 0.65 * np.exp(-0.5 * ((hr - 14.0) / 2.3) ** 2) if is_wkday else 0.20
        volume_mult = 0.35 + morning_surge + clinic_wave

        # Expected hourly arrivals per assay
        lam_map = {
            "TROP_I_STAT": 4.2 + 4.5 * volume_mult,   # Emergency + inpatient cardiac STATs
            "CMP_14": 5.0 + 9.8 * volume_mult,        # Heavy morning inpatient chemistry load
            "CBC_DIFF": 5.5 + 8.5 * volume_mult,      # Morning hematology load
            "VIRAL_PCR": 1.8 + 2.8 * volume_mult,     # Molecular respiratory panel
        }

        counts = {code: int(rng.poisson(lam)) for code, lam in lam_map.items()}

        # Check chemistry reagent thermal stress from FRG-REG-01
        frg01_recent_temp = float(frg01_hourly_max6h.get(hr_ts, 4.5))
        chem_thermal_stress = max(0.0, frg01_recent_temp - 7.2)  # Stress begins above 7.2C

        # Update analyzer backlogs per hour
        chem_arrivals = counts["TROP_I_STAT"] + counts["CMP_14"]
        # When chemistry reagents were thermally stressed, calibration/QC pauses reduce effective capacity!
        chem_effective_cap = 26.0 - (4.5 if chem_thermal_stress > 0.5 else 0.0)
        # Scheduled brief preventative analyzer check on Wednesdays 11:00-12:00
        if hr_ts.day_of_week == 2 and hr in (11, 12):
            chem_effective_cap -= 7.0

        analyzer_backlog["CHEM-ANZ-01"] = max(0.0, analyzer_backlog["CHEM-ANZ-01"] + chem_arrivals - chem_effective_cap)
        analyzer_backlog["HEMA-ANZ-01"] = max(0.0, analyzer_backlog["HEMA-ANZ-01"] + counts["CBC_DIFF"] - 22.0)
        analyzer_backlog["PCR-CYC-01"] = max(0.0, analyzer_backlog["PCR-CYC-01"] + counts["VIRAL_PCR"] - 8.5)

        for assay_code, n_samples in counts.items():
            if n_samples == 0:
                continue
            anz_code, frg_code, base_proc_min, _ = analyzer_for_assay[assay_code]
            assay_meta = assay_info_map[assay_code]
            backlog = analyzer_backlog[anz_code]

            for _ in range(n_samples):
                sample_seq += 1
                barcode = f"SMP-2026-{sample_seq:06d}"

                # Priority assignment
                if assay_meta["default_priority"] == "STAT":
                    priority = "STAT" if rng.random() < 0.85 else "ROUTINE"
                else:
                    priority = "STAT" if rng.random() < 0.15 else "ROUTINE"

                offset_sec = int(rng.integers(0, 3599))
                received_at = hr_ts + timedelta(seconds=offset_sec)

                # STAT samples jump ahead of part of the routine queue, but still feel heavy analyzer saturation
                priority_queue_factor = 0.52 if priority == "STAT" else 1.15
                queue_wait = (
                    2.5
                    + priority_queue_factor * (backlog * (1.85 if anz_code != "PCR-CYC-01" else 5.2))
                    + rng.gamma(shape=1.8, scale=2.2)
                )

                # QC rerun probability rises sharply on CHEM-ANZ-01 when FRG-REG-01 drifted warm
                rerun_prob = 0.035
                if anz_code == "CHEM-ANZ-01" and chem_thermal_stress > 0:
                    rerun_prob = min(0.42, 0.035 + 0.11 * chem_thermal_stress)

                qc_rerun = bool(rng.random() < rerun_prob)
                proc_min = base_proc_min * (1.85 if qc_rerun else 1.0) + rng.normal(0, 1.8)
                proc_min = max(5.0, proc_min)

                total_tat = queue_wait + proc_min
                started_at = received_at + timedelta(minutes=float(queue_wait))
                completed_at = started_at + timedelta(minutes=float(proc_min))
                sla_breached = bool(total_tat > assay_meta["sla_tat_minutes"])

                rows.append(
                    (
                        barcode,
                        assay_meta["assay_id"],
                        equip_id_map[anz_code],
                        equip_id_map[frg_code],
                        priority,
                        received_at.to_pydatetime(),
                        started_at.to_pydatetime(),
                        completed_at.to_pydatetime(),
                        round(float(queue_wait), 2),
                        round(float(proc_min), 2),
                        round(float(total_tat), 2),
                        qc_rerun,
                        sla_breached,
                    )
                )

    cols = [
        "sample_barcode",
        "assay_id",
        "analyzer_id",
        "reagent_storage_id",
        "priority",
        "received_at",
        "started_at",
        "completed_at",
        "queue_wait_minutes",
        "processing_minutes",
        "total_tat_minutes",
        "qc_rerun_flag",
        "sla_breached",
    ]
    return pd.DataFrame(rows, columns=cols)


def seed_and_ingest(days: int = 90) -> None:
    """Populate reference tables and bulk-load 90 days of simulated telemetry + assay logs."""
    t0 = time.perf_counter()
    conn = get_psycopg2_conn()
    try:
        with conn:
            with conn.cursor() as cur:
                # Clean reset for reproducible idempotent runs
                cur.execute(
                    """
                    TRUNCATE TABLE
                        ops_alerts,
                        ml_forecasts,
                        clinical_assay_runs,
                        cold_chain_telemetry,
                        assay_catalog,
                        lab_equipment
                    RESTART IDENTITY CASCADE;
                    """
                )

                # 1. Insert equipment registry
                execute_values(
                    cur,
                    """
                    INSERT INTO lab_equipment (
                        equipment_code, equipment_name, equipment_category, lab_zone,
                        target_temp_c, min_temp_c, max_temp_c, installed_date
                    ) VALUES %s
                    RETURNING equipment_code, equipment_id;
                    """,
                    EQUIPMENT_SEED,
                )
                equip_id_map = {code: eid for code, eid in cur.fetchall()}

                # 2. Insert assay catalog
                execute_values(
                    cur,
                    """
                    INSERT INTO assay_catalog (
                        assay_code, assay_name, analyzer_category,
                        default_priority, sla_tat_minutes, requires_cold_reagent
                    ) VALUES %s
                    RETURNING assay_code, assay_id, default_priority, sla_tat_minutes;
                    """,
                    ASSAY_SEED,
                )
                assay_info_map = {
                    code: {
                        "assay_id": aid,
                        "default_priority": prio,
                        "sla_tat_minutes": sla,
                    }
                    for code, aid, prio, sla in cur.fetchall()
                }

                # End window anchored at 2026-11-30 00:00 UTC so dates align cleanly with current calendar
                end_ts = datetime(2026, 11, 30, 0, 0, tzinfo=timezone.utc)
                start_ts = end_ts - timedelta(days=days)

                print(f"[1/3] Simulating {days} days of 15-min cold-chain telemetry...")
                df_cc, frg01_series = simulate_cold_chain(equip_id_map, start_ts=start_ts, days=days)

                print(f"[2/3] Simulating {days} days of clinical LIMS assay runs & queue dynamics...")
                df_assays = simulate_clinical_assays(
                    equip_id_map,
                    assay_info_map,
                    frg_reg_01_temp=frg01_series,
                    start_ts=start_ts,
                    days=days,
                )

                print(f"[3/3] Bulk-ingesting {len(df_cc):,} sensor rows + {len(df_assays):,} assay runs via execute_values...")
                cc_tuples = list(
                    df_cc[
                        [
                            "equipment_id",
                            "recorded_at",
                            "temperature_c",
                            "ambient_temp_c",
                            "compressor_load_pct",
                            "door_open_seconds",
                            "power_draw_watts",
                        ]
                    ].itertuples(index=False, name=None)
                )
                execute_values(
                    cur,
                    """
                    INSERT INTO cold_chain_telemetry (
                        equipment_id, recorded_at, temperature_c, ambient_temp_c,
                        compressor_load_pct, door_open_seconds, power_draw_watts
                    ) VALUES %s;
                    """,
                    cc_tuples,
                    page_size=5000,
                )

                assay_tuples = list(df_assays.itertuples(index=False, name=None))
                execute_values(
                    cur,
                    """
                    INSERT INTO clinical_assay_runs (
                        sample_barcode, assay_id, analyzer_id, reagent_storage_id,
                        priority, received_at, started_at, completed_at,
                        queue_wait_minutes, processing_minutes, total_tat_minutes,
                        qc_rerun_flag, sla_breached
                    ) VALUES %s;
                    """,
                    assay_tuples,
                    page_size=5000,
                )

        elapsed = time.perf_counter() - t0
        print(f"[SUCCESS] Ingested {len(df_cc) + len(df_assays):,} total relational records in {elapsed:.2f}s!")
    finally:
        conn.close()


if __name__ == "__main__":
    seed_and_ingest(days=90)
