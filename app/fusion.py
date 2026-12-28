from app.observability import trace


@trace("rrf")
def reciprocal_rank_fusion(
    dense_hits,
    sparse_hits,
    k=60,
    top_k=20
):

    scores = {}
    documents = {}

    for hits in [dense_hits, sparse_hits]:

        seen = set()

        for rank, hit in enumerate(hits, start=1):

            doc_id = hit["id"]

            if doc_id in seen:
                continue

            seen.add(doc_id)

            documents.setdefault(doc_id, hit)

            scores[doc_id] = (
                scores.get(doc_id, 0)
                + 1 / (k + rank)
            )

    ranked = [
        {
            **documents[doc_id],
            "rrf_score": score
        }
        for doc_id, score in scores.items()
    ]

    ranked.sort(
        key=lambda h: h["rrf_score"],
        reverse=True
    )

    return ranked[:top_k]