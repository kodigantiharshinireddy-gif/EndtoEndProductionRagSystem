import json
import time
from pathlib import Path
from types import SimpleNamespace

from app.db import connection
from app.graph import graph


BASE = Path(__file__).resolve().parent


def collect_results():

    with open(BASE / "dataset.json", encoding="utf-8") as f:
        dataset = json.load(f)

    # Use an existing document owner's identity
    with connection() as conn:

        doc = conn.execute("""
            SELECT *
            FROM documents
            WHERE status = 'ready'
              AND title = 'DBMS_Full_Notes.pdf'
            LIMIT 1
        """).fetchone()

    if not doc:
        raise RuntimeError("Evaluation document not found")

    principal = SimpleNamespace(
        tenant=doc["tenant_id"],
        groups=[],
        subject=doc["owner_sub"]
    )

    results = []

    for item in dataset:

        question = item["question"]

        print("\nEvaluating:", question)

        start = time.perf_counter()

        response = graph.invoke({
            "principal": principal,
            "question": question,
            "history": []
        })

        latency = time.perf_counter() - start

        contexts = [
            hit["metadata"].get("text", "")
            for hit in response.get("passages", [])
        ]

        result = {
            "user_input": question,
            "response": response["answer"],
            "retrieved_contexts": contexts,
            "reference": item["reference"],
            "latency_seconds": round(latency, 3),
            "status": response.get("status", "answered")
        }

        results.append(result)

        print("Answer:", response["answer"])
        print("Contexts:", len(contexts))
        print("Latency:", round(latency, 3), "seconds")
        print("Status:", result["status"])

    with open(
        BASE / "results.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            results,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\nEvaluation results saved successfully")


if __name__ == "__main__":
    collect_results()