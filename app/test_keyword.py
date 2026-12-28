from app.db import connection
from app.keyword import keyword_search


def test():

    with connection() as conn:
        doc = conn.execute("""
            SELECT *
            FROM documents
            WHERE status = 'ready'
              AND title = 'DBMS_Full_Notes.pdf'
            ORDER BY created_at DESC
            LIMIT 1
        """).fetchone()

    if not doc:
        print("No document found")
        return

    query = "ACID"

    print("Query:", query)

    hits = keyword_search(
        tenant=doc["tenant_id"],
        query=query,
        groups=[],
        owner=doc["owner_sub"],
        limit=5
    )

    print("Results:", len(hits))

    for i, hit in enumerate(hits, 1):

        print("\nRank:", i)
        print("Score:", hit["score"])
        print("Title:", hit["metadata"]["title"])
        print("Page:", hit["metadata"]["page"])
        print("Text:", hit["metadata"]["text"][:300])

    # Test unauthorized access
    blocked = keyword_search(
        tenant=doc["tenant_id"],
        query=query,
        groups=[],
        owner="unauthorized-test-user",
        limit=5
    )

    assert len(blocked) == 0, "ACL test failed"

    print("\nACL test passed")

    # Test tenant isolation
    isolated = keyword_search(
        tenant="nonexistent-test-tenant",
        query=query,
        groups=[],
        owner=doc["owner_sub"],
        limit=5
    )

    assert len(isolated) == 0, "Tenant isolation failed"

    print("Tenant isolation test passed")


if __name__ == "__main__":
    test()