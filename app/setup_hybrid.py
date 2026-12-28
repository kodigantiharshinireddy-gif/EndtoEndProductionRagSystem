from app.db import connection


def setup():

    with connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS document_chunks (
                id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                version TEXT NOT NULL,
                title TEXT,
                page INTEGER,
                content TEXT NOT NULL,

                search_vector TSVECTOR
                GENERATED ALWAYS AS (
                    to_tsvector('english', content)
                ) STORED
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_chunks_search
            ON document_chunks
            USING GIN(search_vector)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_chunks_tenant
            ON document_chunks(tenant_id)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_chunks_document
            ON document_chunks(document_id)
        """)

    print("Hybrid search database setup successful")


if __name__ == "__main__":
    setup()