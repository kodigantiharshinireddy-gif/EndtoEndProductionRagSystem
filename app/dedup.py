from app.observability import trace


@trace("deduplicate")
def deduplicate(hits):

    seen = set()
    unique = []

    for hit in hits:

        text = hit["metadata"].get("text", "")
        key = " ".join(text.split()).lower()

        if not key or key in seen:
            continue

        seen.add(key)
        unique.append(hit)

    return unique