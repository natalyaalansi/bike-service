import json
import os
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen

base = "http://127.0.0.1:" + os.getenv("API_PORT", "8000")


def call(path, payload=None, expected=200):
    data = json.dumps(payload).encode() if payload is not None else None
    req = Request(base + path, data, {"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=5) as response:
            status, body = response.status, json.load(response)
    except HTTPError as exc:
        status, body = exc.code, json.load(exc)
    print(path, status, json.dumps(body, ensure_ascii=False))
    if status != expected:
        sys.exit("Unexpected HTTP status")
    return body


if call("/health")["status"] != "ok":
    sys.exit("Unavailable")
info = call("/version")
if len(sys.argv) > 1 and info["variant"] != sys.argv[1]:
    sys.exit("Unexpected version")

for text, label in [
    ("Лопнула камера", "wheel"),
    ("Поменять колодки", "brake"),
    ("Слетает цепь", "drive"),
]:
    answer = call("/predict", {"text": text})
    if answer["label"] != label or answer["version"] != info["run_id"] or not answer["request_id"]:
        sys.exit("Unexpected prediction")

call("/predict", {"text": " "}, 422)
call("/predict", {"text": "а" * 301}, 422)
