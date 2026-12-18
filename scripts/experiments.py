import json
from pathlib import Path

from mlflow import MlflowClient

client = MlflowClient()
experiment = client.get_experiment_by_name("bike-repairs")
versions = {
    v.run_id: v.version
    for v in client.search_model_versions("name = 'bike-repairs'")
}
runs = []
for run in client.search_runs([experiment.experiment_id], order_by=["start_time ASC"]):
    runs.append({
        "run_id": run.info.run_id,
        "status": run.info.status,
        "registry_version": versions.get(run.info.run_id),
        "params": run.data.params,
        "metrics": run.data.metrics,
        "model_sha256": run.data.tags.get("model_sha256"),
        "artifacts": [a.path for a in client.list_artifacts(run.info.run_id)],
    })
print(json.dumps({
    "experiment": experiment.name,
    "experiment_id": experiment.experiment_id,
    "current": Path("state/current").read_text(),
    "runs": runs,
}, indent=2))
