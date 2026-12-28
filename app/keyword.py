from app.db import connection
from app.observability import trace


@trace("store_chunks")
def store_chunks(conn, doc, vectors):

    rows = [
        (
            v["id"],
            str(doc["id"]),
            str(doc["tenant_id"]),
            str(doc["current_version"]),
            v["metadata"]["title"],
            v["metadata"]["page"],
            v["metadata"]["text"]
        )
        for v in vectors
    ]

    with conn.cursor() as cur:

        cur.executemany("""
            INSERT INTO document_chunks (
                id,
                document_id,
                tenant_id,
                version,
                title,
                page,
                content
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)

            ON CONFLICT (id)
            DO UPDATE SET
                title = EXCLUDED.title,
                page = EXCLUDED.page,
                content = EXCLUDED.content
        """, rows)


@trace("keyword_search")
def keyword_search(
    tenant,
    query,
    groups,
    owner,
    limit=20
):

    with connection() as conn:

        rows = conn.execute("""
            SELECT
                c.id,
                c.document_id,
                c.title,
                c.page,
                c.content,

                ts_rank_cd(
                    c.search_vector,
                    websearch_to_tsquery('english', %s)
                ) AS score

            FROM document_chunks c

            JOIN documents d
                ON d.id::text = c.document_id
                AND d.tenant_id::text = c.tenant_id
                AND d.current_version::text = c.version

            WHERE c.tenant_id = %s

                AND d.status = 'ready'

                AND (
                    d.owner_sub = %s
                    OR d.allowed_groups::text[]
                        && %s::text[]
                )

                AND c.search_vector @@
                    websearch_to_tsquery('english', %s)

            ORDER BY score DESC, c.id

            LIMIT %s

        """, (
            query,
            str(tenant),
            owner,
            list(groups),
            query,
            limit
        )).fetchall()

    return [
        {
            "id": r["id"],
            "score": float(r["score"]),
            "metadata": {
                "document_id": r["document_id"],
                "title": r["title"],
                "page": r["page"],
                "text": r["content"]
            }
        }
        for r in rows
    ]
@trace("validate_candidates")
def validate_candidates(hits, tenant, groups, owner):

    if not hits:
        return []

    ids = [h["id"] for h in hits]

    with connection() as conn:

        rows = conn.execute("""
            SELECT c.id

            FROM document_chunks c

            JOIN documents d
                ON d.id::text = c.document_id
                AND d.tenant_id = c.tenant_id
                AND d.current_version::text = c.version

            WHERE c.id = ANY(%s::text[])

                AND c.tenant_id = %s

                AND d.status = 'ready'

                AND (
                    d.owner_sub = %s
                    OR d.allowed_groups && %s::text[]
                )

        """, (
            ids,
            str(tenant),
            owner,
            list(groups)
        )).fetchall()

    authorized_ids = {row["id"] for row in rows}

    return [
        h for h in hits
        if h["id"] in authorized_ids
    ]