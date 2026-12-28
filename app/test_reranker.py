from app.reranker import rerank

query = "How can we improve the relevance of retrieved documents before passing them to the LLM?"

hits = [
    {
        "id": "1",
        "score": 0.95,
        "metadata": {
            "text": "ACID properties ensure reliable database transactions."
        }
    },
    {
        "id": "2",
        "score": 0.92,
        "metadata": {
            "text": "Embeddings convert text into numerical vectors for semantic search."
        }
    },
    {
        "id": "3",
        "score": 0.85,
        "metadata": {
            "text": "Reranking uses a cross-encoder to score retrieved documents based on their relevance to the user query before passing them to the LLM."
        }
    },
    {
        "id": "4",
        "score": 0.90,
        "metadata": {
            "text": "Normalization reduces data redundancy in relational databases."
        }
    },
    {
        "id": "5",
        "score": 0.88,
        "metadata": {
            "text": "RAG combines document retrieval with large language model generation."
        }
    }
]

print("QUERY:", query)

print("\n===== BEFORE RERANKING =====\n")

for hit in sorted(hits, key=lambda h: h["score"], reverse=True):
    print(hit["metadata"]["text"])
    print("Vector score:", hit["score"])
    print()

results = rerank(query, hits, top_k=3)

print("\n===== AFTER RERANKING =====\n")

for result in results:
    print(result["metadata"]["text"])
    print("Vector score:", result["score"])
    print("Rerank score:", result.get("rerank_score"))
    print()