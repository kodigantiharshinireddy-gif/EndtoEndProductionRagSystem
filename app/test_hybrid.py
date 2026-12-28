from types import SimpleNamespace
from app.db import connection
from app.graph import retrieve


def test():

    with connection() as conn:
        doc = conn.execute("""
            SELECT *
            FROM documents
            WHERE status = 'ready'
              AND title = 'DBMS_Full_Notes.pdf'
            LIMIT 1
        """).fetchone()

    if not doc:
        print("Document not found")
        return

    principal = SimpleNamespace(
        tenant=doc["tenant_id"],
        groups=[],
        subject=doc["owner_sub"]
    )

    questions = [
        "What are ACID properties?",
        "Explain database normalization",
        "What is the difference between SQL and NoSQL?",
        "How does a spacecraft land on Mars?"
    ]

    for question in questions:

        print("\n" + "=" * 60)
        print("QUESTION:", question)

        result = retrieve({
            "principal": principal,
            "question": question,
            "history": []
        })

        hits = result["passages"]

        print("Retrieved passages:", len(hits))

        for i, hit in enumerate(hits, 1):

            print("\nRank:", i)
            print("Title:", hit["metadata"]["title"])
            print("Page:", hit["metadata"]["page"])
            print("RRF score:", hit.get("rrf_score"))
            print("Rerank score:", hit.get("rerank_score"))
            print("Text:", hit["metadata"]["text"][:250])

        if not hits:
            print("No relevant evidence found")

        texts = [
            " ".join(h["metadata"]["text"].split()).lower()
            for h in hits
        ]

        assert len(texts) == len(set(texts)), \
            "Duplicate passages found"

        print("\nDeduplication test passed")


if __name__ == "__main__":
    test()