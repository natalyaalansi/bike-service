import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from app.model import FEATURES, SEED, train
from pipeline.evaluate import evaluate, read_csv
from pipeline.gate import MIN_ACCURACY, passed

STATE = Path("state")
NAME = "bike-repairs"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(variant):
    batch = STATE / "batches" / uuid4().hex
    batch.mkdir(parents=True)
    for file in ["data/train.csv", "eval/cases.csv"]:
        shutil.copy(file, batch)
    meta = {
        "variant": variant,
        "commit": os.getenv("CODE_VERSION", "local"),
        "train_sha256": sha(batch / "train.csv"),
        "eval_sha256": sha(batch / "cases.csv"),
        "command": f"python -m pipeline.run all {variant}",
        "python": platform.python_version(),
        **{p: version(p) for p in ["scikit-learn", "numpy", "scipy", "mlflow", "cloudpickle"]},
    }
    save(batch / "inputs.json", meta)
    return batch


def track(batch):
    import mlflow

    meta = load(batch / "inputs.json")
    variant = meta["variant"]
    model = train(read_csv(batch / "train.csv"), variant)
    report = evaluate(model, read_csv(batch / "cases.csv"))
    save(batch / "eval.json", report)

    if not mlflow.get_experiment_by_name(NAME):
        mlflow.create_experiment(NAME, artifact_location=(STATE / "runs").resolve().as_uri())
    mlflow.set_experiment(NAME)
    with mlflow.start_run(run_name=variant) as run:
        analyzer, sizes = FEATURES[variant]
        clf = model[-1]
        mlflow.set_tags({k: meta[k] for k in ("commit", "train_sha256", "eval_sha256", "variant")})
        mlflow.set_tag("mlflow.source.git.commit", meta["commit"])
        mlflow.log_params({
            **meta, "analyzer": analyzer, "ngram_range": sizes, "seed": SEED,
            "C": clf.C, "max_iter": clf.max_iter, "solver": clf.solver,
            "threshold": MIN_ACCURACY, "features": len(model[0].vocabulary_),
        })
        mlflow.log_metrics({"accuracy": report["accuracy"], "invalid_ok": report["invalid_ok"]})
        mlflow.log_artifact(str(batch / "eval.json"))
        mlflow.log_artifact(str(batch / "inputs.json"))
        example = ["Слетает цепь"]
        signature = mlflow.models.infer_signature(example, model.predict(example))
        mlflow.sklearn.log_model(model, "model", signature=signature, pip_requirements=[
            f"{pkg}=={meta[pkg]}" for pkg in ("scikit-learn", "numpy", "scipy", "cloudpickle")
        ], serialization_format="pickle")
        model_path = Path(mlflow.artifacts.download_artifacts(run_id=run.info.run_id, artifact_path="model/model.pkl"))
        shutil.copy(model_path, batch)
        result = {
            **meta, "run_id": run.info.run_id, "sha256": sha(batch / "model.pkl"),
            "report_sha256": sha(batch / "eval.json"), "accuracy": report["accuracy"],
        }
        mlflow.set_tag("model_sha256", result["sha256"])
        save(batch / "result.json", result)
        print(json.dumps(result))


def validate(batch):
    result = load(batch / "result.json")
    report = load(batch / "eval.json")
    if sha(batch / "eval.json") != result["report_sha256"] or not passed(report):
        sys.exit(f"Blocked: accuracy={report['accuracy']}, invalid_ok={report['invalid_ok']}")
    save(batch / "approved.json", result)
    print("Approved", result["run_id"])


def publish(batch):
    from mlflow import MlflowClient

    result = load(batch / "result.json")
    if load(batch / "approved.json") != result or sha(batch / "model.pkl") != result["sha256"]:
        sys.exit("Version mismatch")
    if sha(batch / "eval.json") != result["report_sha256"] or not passed(load(batch / "eval.json")):
        sys.exit("Report mismatch")

    client = MlflowClient()
    run_id = result["run_id"]
    dest = STATE / "releases" / run_id
    if not dest.exists():
        if not client.search_registered_models(f"name = '{NAME}'"):
            client.create_registered_model(NAME)
        source = client.get_run(run_id).info.artifact_uri + "/model"
        registered = client.create_model_version(NAME, source, run_id=run_id)
        result["registry_version"] = registered.version
        tmp = batch / "release"
        tmp.mkdir(exist_ok=True)
        shutil.copy(batch / "model.pkl", tmp)
        save(tmp / "version.json", result)
        dest.parent.mkdir(exist_ok=True)
        tmp.rename(dest)

    pointer = batch / "current"
    pointer.write_text(run_id)
    pointer.replace(STATE / "current")
    print("Published", run_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["all", "prepare", "evaluate", "validate", "publish"])
    parser.add_argument("value")
    args = parser.parse_args()
    if args.step in ("prepare", "all"):
        if args.value not in FEATURES:
            parser.error("Unknown model")
        path = prepare(args.value)
        print(path.name)
        if args.step == "all":
            track(path)
            validate(path)
            publish(path)
    else:
        step = {"evaluate": track, "validate": validate, "publish": publish}[args.step]
        step(STATE / "batches" / args.value)
