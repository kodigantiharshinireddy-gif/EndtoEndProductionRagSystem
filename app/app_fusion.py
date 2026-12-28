from app.fusion import reciprocal_rank_fusion

dense_hits = [
    {
        "id": "1",
        "metadata": {"text": "RAG architecture"}
    },
    {
        "id": "2",
        "metadata": {"text": "Cross-encoder reranking"}
    },
    {
        "id": "3",
        "metadata": {"text": "Vector embeddings"}
    }
]

sparse_hits = [
    {
        "id": "2",
        "metadata": {"text": "Cross-encoder reranking"}
    },
    {
        "id": "4",
        "metadata": {"text": "Database normalization"}
    },
    {
        "id": "1",
        "metadata": {"text": "RAG architecture"}
    }
]

results = reciprocal_rank_fusion(
    dense_hits,
    sparse_hits,
    top_k=4
)

print("===== AFTER RANK FUSION =====")

for hit in results:
    print(hit["metadata"]["text"])
    print("RRF score:", hit["rrf_score"])
    print()