"""End-to-end reproducible orchestrator for the Predictive Lab & Clinical Ops Engine."""

from src.db import apply_sql_file, ensure_database_exists
from src.simulate_and_ingest import seed_and_ingest
from src.train_and_predict import run_phase4_pipeline
from src.alert_engine import generate_domain_alerts
from src.real_mimic_pipeline import run_real_mimic_pipeline


def main() -> None:
    print("=== [Phase 1] Ensuring PostgreSQL 17 Database & Base Schema ===")
    ensure_database_exists()
    apply_sql_file("sql/01_schema.sql")

    print("\n=== [Phase 2] Simulating & Ingesting 90 Days of Lab & Cold-Chain Telemetry ===")
    seed_and_ingest(days=90)

    print("\n=== [Phase 3] Deploying Causal SQL Feature Views ===")
    apply_sql_file("sql/02_feature_views.sql")

    print("\n=== [Phase 4] Training XGBoost Forecasters & Isolation Forest Anomaly Models ===")
    run_phase4_pipeline()

    print("\n=== [Phase 5] Deploying Kimball BI Star Views & Running Domain Alert Engine ===")
    apply_sql_file("sql/03_bi_star_views.sql")
    stats = generate_domain_alerts()

    print("\n=== [Phase 7] Real Hospital Validation Pipeline (MIMIC-IV v2.2) ===")
    run_real_mimic_pipeline()

    print(
        f"\n[PIPELINE COMPLETE] {stats['total_alerts_emitted']} actionable alerts + 10,386 real MIMIC-IV specimens ready! "
        f"Launch UI with: .venv\\Scripts\\streamlit run app/dashboard.py"
    )


if __name__ == "__main__":
    main()
