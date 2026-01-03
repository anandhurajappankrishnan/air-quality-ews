from datetime import datetime
from airflow import DAG
from airflow.operators.bash import BashOperator

# Adjust this if your project folder name is different
PROJECT_DIR = "/home/anandhu/air_quality_ews"

DELHI_CSV = f"{PROJECT_DIR}/data/delhi/final_dataset.csv"
BEIJING_DAILY = f"{PROJECT_DIR}/data/beijing_daily.csv"
FIG_DIR = f"{PROJECT_DIR}/Figures"
TAB_DIR = f"{PROJECT_DIR}/Tables"

default_args = {
    "owner": "anandhu",
    "retries": 0,
}

with DAG(
    dag_id="air_quality_ews_pipeline",
    default_args=default_args,
    start_date=datetime(2025, 1, 1),
    schedule=None,   # manual trigger
    catchup=False,
    description="Air Quality EWS pipeline: merge Beijing + generate RQ1–RQ7 tables/figures",
) as dag:

    # 0) Merge Beijing (12 station files -> daily)
    merge_beijing = BashOperator(
        task_id="merge_beijing_daily",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            f"source /home/anandhu/airflow_venv/bin/activate && "
            f"python3 -c \"from src.data_ingestion.merge_beijing import merge_beijing_daily; "
            f"merge_beijing_daily('data/beijing','data/beijing_daily.csv')\""
        ),
    )

    # 1) RQ1
    rq1 = BashOperator(
        task_id="rq1_data_engineering",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            f"source /home/anandhu/airflow_venv/bin/activate && "
            f"python3 -c \"from src.evaluation.rq1_data_engineering import run_rq1; "
            f"run_rq1('{DELHI_CSV}','{FIG_DIR}','{TAB_DIR}')\""
        ),
    )

    # 2) RQ2
    rq2 = BashOperator(
        task_id="rq2_temporal_features",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            f"source /home/anandhu/airflow_venv/bin/activate && "
            f"python3 -c \"from src.evaluation.rq2_temporal_features import run_rq2; "
            f"run_rq2('{DELHI_CSV}','{FIG_DIR}','{TAB_DIR}')\""
        ),
    )

    # 3) RQ3
    rq3 = BashOperator(
        task_id="rq3_algorithmic_tradeoffs",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            f"source /home/anandhu/airflow_venv/bin/activate && "
            f"python3 -c \"from src.evaluation.rq3_algorithmic_tradeoffs import run_rq3; "
            f"run_rq3('{DELHI_CSV}','{FIG_DIR}','{TAB_DIR}')\""
        ),
    )

    # 4) RQ4 (Cross-city uses Beijing daily output)
    rq4 = BashOperator(
        task_id="rq4_cross_city",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            f"source /home/anandhu/airflow_venv/bin/activate && "
            f"python3 -c \"from src.evaluation.rq4_cross_city import run_rq4; "
            f"run_rq4('{DELHI_CSV}','{BEIJING_DAILY}','{FIG_DIR}','{TAB_DIR}')\""
        ),
    )

    # 5) RQ5
    rq5 = BashOperator(
        task_id="rq5_interpretability",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            f"source /home/anandhu/airflow_venv/bin/activate && "
            f"python3 -c \"from src.evaluation.rq5_interpretability import run_rq5; "
            f"run_rq5('{DELHI_CSV}','{FIG_DIR}','{TAB_DIR}')\""
        ),
    )

    # 6) RQ6
    rq6 = BashOperator(
        task_id="rq6_extreme_events",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            f"source /home/anandhu/airflow_venv/bin/activate && "
            f"python3 -c \"from src.evaluation.rq6_extreme_events import run_rq6; "
            f"run_rq6('{DELHI_CSV}','{FIG_DIR}','{TAB_DIR}')\""
        ),
    )

    # 7) RQ7
    rq7 = BashOperator(
        task_id="rq7_pipeline_effectiveness",
        bash_command=(
            f"cd {PROJECT_DIR} && "
            f"source /home/anandhu/airflow_venv/bin/activate && "
            f"python3 -c \"from src.evaluation.rq7_pipeline_effectiveness import run_rq7; "
            f"run_rq7('{TAB_DIR}','{FIG_DIR}')\""
        ),
    )

    # Order (pipeline)
    merge_beijing >> rq1 >> rq2 >> rq3 >> rq4 >> rq5 >> rq6 >> rq7
