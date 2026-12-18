import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app import api
from app.model import train
from pipeline.evaluate import evaluate, read_csv
from pipeline.gate import passed


@pytest.fixture
def client(monkeypatch):
    model = train(read_csv("data/train.csv"), "short")
    info = {"run_id": "abc", "registry_version": 2, "variant": "short", "commit": "test"}
    monkeypatch.setattr(api, "load_release", lambda: (model, info))
    with TestClient(api.app) as c:
        yield c


def test_status(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/version").json()["run_id"] == "abc"


def test_ticket(client, capsys):
    text = "Нужно поменять камеру"
    response = client.post("/predict", json={"text": text})
    body = response.json()
    assert response.status_code == 200
    assert body["label"] == "wheel"
    assert body["version"] == "abc"
    assert response.headers["X-Request-ID"] == body["request_id"]
    log = capsys.readouterr().out
    event = json.loads(log)
    assert event["request_id"] == body["request_id"]
    assert event["result"] == body["label"]
    assert text not in str(event)


def test_limit(client):
    response = client.post("/predict", json={"text": "а" * 300})
    assert response.status_code == 200


@pytest.mark.parametrize("payload", [
    {}, {"text": ""}, {"text": "  "}, {"text": "123 !!!"}, {"text": 1},
    {"text": "я" * 301}, {"text": "цепь", "extra": "private"},
])
def test_no_inference(client, payload, capsys):
    api.app.state.model = Mock()
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    api.app.state.model.predict.assert_not_called()
    assert "private" not in capsys.readouterr().out + response.text


def test_failure(client, capsys):
    api.app.state.model = Mock()
    api.app.state.model.predict.side_effect = RuntimeError("secret")
    response = client.post("/predict", json={"text": "цепь"})
    assert response.status_code == 500
    assert "secret" not in capsys.readouterr().out + response.text


def test_threshold():
    assert passed({"accuracy": 0.8, "invalid_ok": 2})
    assert not passed({"accuracy": 0.79, "invalid_ok": 2})
    assert not passed({"accuracy": 1, "invalid_ok": 1})


@pytest.mark.parametrize("variant,expected", [("baseline", False), ("long", True), ("short", True)])
def test_eval(variant, expected):
    model = train(read_csv("data/train.csv"), variant)
    report = evaluate(model, read_csv("eval/cases.csv"))
    assert passed(report) is expected
