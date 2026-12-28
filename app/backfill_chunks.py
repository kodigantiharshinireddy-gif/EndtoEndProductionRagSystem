from pathlib import Path
from app.db import connection
from app.aws import client
from app.config import settings
from app.keyword import store_chunks
from worker.ingest import parse, chunks


def backfill():

    s = settings()

    with connection() as conn:
        documents = conn.execute("""
            SELECT *
            FROM documents
            WHERE status = 'ready'
        """).fetchall()

    print(f"Found {len(documents)} ready documents")

    for doc in documents:

        print(f"Processing: {doc['title']}")

        obj = client('s3').get_object(
            Bucket=s.s3_bucket,
            Key=doc['s3_key']
        )

        if obj['ContentLength'] > s.max_upload_bytes:
            raise ValueError("Upload too large")

        blob = obj['Body'].read(s.max_upload_bytes + 1)

        if len(blob) > s.max_upload_bytes:
            raise ValueError("Upload too large")

        suffix = Path(doc['s3_key']).suffix.lower()

        pages = parse(blob, suffix)

        parts = [
            (page, part)
            for page, text in pages
            for part in chunks(text)
        ]

        records = []

        for i, (page, part) in enumerate(parts):

            records.append({
                "id": f'{doc["id"]}:{doc["current_version"]}:{i}',
                "metadata": {
                    "title": doc["title"],
                    "page": page,
                    "text": part
                }
            })

        with connection() as conn:

            store_chunks(conn, doc, records)

        print(f"Stored {len(records)} chunks")

    print("Backfill completed successfully")


if __name__ == "__main__":
    backfill()