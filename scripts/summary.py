import json
import sys
from statistics import mean

rows = []
for line in sys.stdin:
    if line.startswith("{"):
        event = json.loads(line)
        if event.get("route") == "/predict":
            rows.append(event)

if not rows:
    sys.exit("No predictions")

times = [r["elapsed_ms"] for r in rows]
valid = [r for r in rows if r["inference_ms"] is not None]
print(json.dumps({
    "requests": len(rows),
    "client_errors": sum(400 <= r["status"] < 500 for r in rows),
    "server_errors": sum(r["status"] >= 500 for r in rows),
    "mean_ms": round(mean(times), 3),
    "max_ms": max(times),
    "mean_inference_ms": round(mean(r["inference_ms"] for r in valid), 3) if valid else None,
    "chars_total": sum(r["chars"] for r in valid),
}, indent=2))
