from app.grounding import validate_grounding


question = "What are ACID properties?"

evidence = """
[1] ACID stands for Atomicity, Consistency,
Isolation and Durability.
"""

answers = [
    (
        "Correct answer",
        "ACID stands for Atomicity, Consistency, "
        "Isolation and Durability. [1]"
    ),

    (
        "Hallucinated answer",
        "ACID stands for Atomicity, Consistency, "
        "Isolation and Durability. [1] "
        "It was invented by Microsoft in 2015."
    ),

    (
        "Completely unsupported answer",
        "ACID is a programming language developed by Google."
    )
]


for name, generated_answer in answers:

    result = validate_grounding(
        question,
        evidence,
        generated_answer
    )

    print("\n" + "=" * 60)

    print("Test:", name)

    print("Answer:", generated_answer)

    print("Grounded:", result["grounded"])

    print("Reason:", result["reason"])