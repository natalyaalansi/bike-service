import csv
import json
import sys
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix

from app.model import train, valid
from pipeline.gate import passed


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def evaluate(model, cases):
    y, pred, results = [], [], []
    invalid_ok = 0
    for case in cases:
        text = case["text"]
        label = model.predict([text])[0] if valid(text) else "invalid"
        if case["category"] == "invalid":
            invalid_ok += int(label == "invalid")
        else:
            y.append(case["expected"])
            pred.append(label)
        results.append({**case, "prediction": label})

    labels = ["wheel", "brake", "drive", "invalid"]
    return {
        "accuracy": accuracy_score(y, pred),
        "invalid_ok": invalid_ok,
        "labels": labels,
        "matrix": confusion_matrix(y, pred, labels=labels).tolist(),
        "cases": results,
    }


if __name__ == "__main__":
    model = train(read_csv(Path("data/train.csv")), sys.argv[1])
    report = evaluate(model, read_csv("eval/cases.csv"))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    sys.exit(0 if passed(report) else 1)
