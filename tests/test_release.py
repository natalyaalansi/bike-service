from unittest.mock import Mock

import pytest

from app import api
from pipeline.evaluate import read_csv
from pipeline.run import save, sha, validate


def test_separate_samples():
    train = read_csv("data/train.csv")
    cases = read_csv("eval/cases.csv")
    assert len({row["id"] for row in cases}) == len(cases)

    texts = {row["text"].strip().casefold() for row in train}
    assert all(row["text"].strip().casefold() not in texts for row in cases)


def test_changed_report(tmp_path):
    report = tmp_path / "eval.json"
    save(report, {"accuracy": 0.72, "invalid_ok": 2})
    save(tmp_path / "result.json", {"report_sha256": sha(report), "run_id": "abc"})
    save(report, {"accuracy": 1.0, "invalid_ok": 2})

    with pytest.raises(SystemExit):
        validate(tmp_path)
    assert not (tmp_path / "approved.json").exists()


def test_corrupt_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RELEASE_ID", "abc")
    folder = tmp_path / "state/releases/abc"
    folder.mkdir(parents=True)
    model = folder / "model.pkl"
    model.write_bytes(b"original")
    save(folder / "version.json", {"run_id": "abc", "sha256": sha(model)})
    model.write_bytes(b"changed")

    loads = Mock()
    monkeypatch.setattr(api.pickle, "loads", loads)
    with pytest.raises(RuntimeError, match="Повреждена"):
        api.load_release()
    loads.assert_not_called()
