import subprocess
import sys

from mlflow import MlflowClient

from pipeline.run import NAME, STATE


def versions():
    client = MlflowClient()
    return {v.run_id for v in client.search_model_versions(f"name = '{NAME}'")}


current = STATE / "current"
before = current.read_text()
registered = versions()
if before not in registered:
    sys.exit("Current model is missing from Registry")

result = subprocess.run(
    [sys.executable, "-m", "pipeline.run", "all", "baseline"],
    stderr=subprocess.PIPE, text=True,
)
print(result.stderr)
if result.returncode != 1 or "Blocked: accuracy=" not in result.stderr:
    sys.exit("Expected a quality gate failure")

if current.read_text() != before or versions() != registered:
    sys.exit("Blocked run affected the release")
print("Current model unchanged:", before)
