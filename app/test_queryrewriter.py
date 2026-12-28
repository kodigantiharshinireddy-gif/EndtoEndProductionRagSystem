from app.query_rewriter import rewrite_query


questions = [
    "What are ACID properties?",
    "Explain database normalization",
    "What is the difference between SQL and NoSQL?",
    "How does a spacecraft land on Mars?"
]


for question in questions:

    result = rewrite_query(question)

    print("\n" + "=" * 60)

    print("Original:", question)

    print("Semantic:", result["semantic_query"])

    print("Keyword:", result["keyword_query"])


# Conversation-aware rewriting test

history = [
    {
        "role": "user",
        "content": "What is database normalization?"
    },
    {
        "role": "assistant",
        "content": "Normalization reduces data redundancy."
    }
]

result = rewrite_query(
    "What are its advantages?",
    history
)

print("\n" + "=" * 60)
print("FOLLOW-UP TEST")

print("Original: What are its advantages?")

print("Semantic:", result["semantic_query"])

print("Keyword:", result["keyword_query"])