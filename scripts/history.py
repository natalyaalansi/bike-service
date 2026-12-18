import json
import sqlite3

db = sqlite3.connect("file:/opt/airflow/airflow.db?mode=ro", uri=True)
runs = db.execute("""
    SELECT run_id, state, start_date, end_date
    FROM dag_run WHERE dag_id = 'bike_release' ORDER BY start_date
""").fetchall()
history = []
for run_id, state, start, end in runs:
    tasks = db.execute("""
        SELECT task_id, state FROM task_instance
        WHERE dag_id = 'bike_release' AND run_id = ? ORDER BY start_date
    """, (run_id,))
    history.append({
        "run_id": run_id,
        "state": state,
        "start_utc": start,
        "end_utc": end,
        "tasks": dict(tasks),
    })
print(json.dumps(history, indent=2))
