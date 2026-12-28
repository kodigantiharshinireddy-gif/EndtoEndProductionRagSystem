from app.db import connection

with connection() as conn:

    rows = conn.execute("""
        SELECT column_name, data_type, udt_name
        FROM information_schema.columns
        WHERE table_name = 'documents'
        ORDER BY ordinal_position
    """).fetchall()

    for row in rows:
        print(row)