import json
import statistics
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent

with open(BASE / "results.json", encoding="utf-8") as f:
    results = json.load(f)

latencies = sorted(
    r["latency_seconds"] for r in results
)

total = len(results)

if not total:
    raise RuntimeError("No evaluation results")

answered = sum(
    r["status"] == "answered"
    for r in results
)

no_evidence = sum(
    r["status"] == "no_evidence"
    for r in results
)

grounding_failed = sum(
    r["status"] == "grounding_failed"
    for r in results
)

report = {
    "total_questions": total,
    "average_latency": round(statistics.mean(latencies), 3),
    "median_latency": round(statistics.median(latencies), 3),
    "p95_latency": latencies[math.ceil(0.95 * total) - 1],
    "minimum_latency": min(latencies),
    "maximum_latency": max(latencies),
    "answered": answered,
    "no_evidence": no_evidence,
    "grounding_failed": grounding_failed,
    "answer_rate": round(answered / total * 100, 2)
}

print(json.dumps(report, indent=4))

with open(BASE / "benchmark.json", "w") as f:
    json.dump(report, f, indent=4)