import logging
from functools import lru_cache
# from sentence_transformers import CrossEncoder
from app.observability import trace

log = logging.getLogger(__name__)



@lru_cache(maxsize=1)
def reranker_model():

    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device="cpu"
    )
@trace("rerank")
def rerank(query, hits, top_k=5, min_score=0.0):

    if not hits:
        return []

    try:
        model = reranker_model()

        pairs = [
            (query, h["metadata"].get("text", ""))
            for h in hits
        ]

        scores = model.predict(pairs)

        ranked = [
            {**hit, "rerank_score": float(score)}
            for hit, score in zip(hits, scores)
        ]

        # Sort by relevance
        ranked.sort(
            key=lambda h: h["rerank_score"],
            reverse=True
        )

        # Remove low-relevance passages
        ranked = [
            h for h in ranked
            if h["rerank_score"] >= min_score
        ]

        log.info(
            "Reranking: %d candidates, %d passed threshold",
            len(hits),
            len(ranked)
        )

        return ranked[:top_k]

    except Exception:
        log.exception(
            "Reranking failed; using vector search results"
        )

        return hits[:top_k]