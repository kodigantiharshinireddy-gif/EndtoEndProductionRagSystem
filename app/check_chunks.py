from app.db import connection

with connection() as conn:

    rows = conn.execute("""
        SELECT
            title,
            COUNT(*) AS total_chunks
        FROM document_chunks
        GROUP BY title
    """).fetchall()

    for row in rows:
        print(row)