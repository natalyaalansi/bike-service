from datetime import datetime, timezone

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.bash import BashOperator

with DAG(
    "bike_release",
    start_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    params={"variant": Param("short", enum=["baseline", "long", "short"])},
) as dag:
    command = "/opt/bike/bin/python -m pipeline.run "
    prepare = BashOperator(
        task_id="prepare", cwd="/work",
        bash_command=command + "prepare {{ params.variant }}",
    )
    batch = " {{ ti.xcom_pull(task_ids='prepare') }}"
    evaluate = BashOperator(task_id="evaluate", cwd="/work", bash_command=command + "evaluate" + batch)
    validate = BashOperator(task_id="validate", cwd="/work", bash_command=command + "validate" + batch)
    publish = BashOperator(task_id="publish", cwd="/work", bash_command=command + "publish" + batch)
    prepare >> evaluate >> validate >> publish
