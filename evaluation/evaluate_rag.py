import json
from pathlib import Path

from ragas import EvaluationDataset, evaluate

from ragas.metrics import (
    Faithfulness,
    ResponseRelevancy,
    LLMContextPrecisionWithReference,
    LLMContextRecall
)

from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig

from langchain_aws import (
    ChatBedrockConverse,
    BedrockEmbeddings
)

from app.config import settings
from app.aws import client


BASE = Path(__file__).resolve().parent
s = settings()


# 1. Bedrock completion checker

def bedrock_is_finished(response):

    if not response.generations:
        return False

    for generations in response.generations:

        if not generations:
            return False

        for generation in generations:

            message = getattr(
                generation, "message", None
            )

            metadata = (
                getattr(message, "response_metadata", {})
                or {}
            )

            info = generation.generation_info or {}

            reason = (
                metadata.get("stopReason")
                or metadata.get("stop_reason")
                or metadata.get("finish_reason")
                or info.get("finish_reason")
                or info.get("stop_reason")
                or info.get("stopReason")
            )

            print("Bedrock stop reason:", reason)

            if reason not in (
                "end_turn",
                "stop_sequence",
                "stop",
                "STOP"
            ):
                print("Metadata:", metadata)
                return False

    return True


# 2. Initialize Bedrock LLM

bedrock_llm = ChatBedrockConverse(
    model=s.bedrock_chat_model,
    region_name=s.aws_region,
    client=client("bedrock-runtime"),
    temperature=0,
    max_tokens=4096
)

llm = LangchainLLMWrapper(bedrock_llm)

# Override completion detection without subclassing

llm.is_finished = bedrock_is_finished


# 3. Initialize embeddings

embeddings = LangchainEmbeddingsWrapper(
    BedrockEmbeddings(
        model_id=s.bedrock_embed_model,
        region_name=s.aws_region,
        client=client("bedrock-runtime")
    )
)


# 4. Load results

with open(
    BASE / "results.json",
    encoding="utf-8"
) as f:

    rows = json.load(f)


# 5. Prepare dataset

dataset = EvaluationDataset.from_list([
    {
        "user_input": r["user_input"],
        "response": r["response"],
        "retrieved_contexts": r["retrieved_contexts"],
        "reference": r["reference"]
    }
    for r in rows
])


# 6. Evaluate

results = evaluate(
    dataset=dataset,
    metrics=[
        Faithfulness(),
        ResponseRelevancy(),
        LLMContextPrecisionWithReference(),
        LLMContextRecall()
    ],
    llm=llm,
    embeddings=embeddings,
    run_config=RunConfig(
        timeout=180,
        max_workers=1,
        max_retries=2
    ),
    raise_exceptions=True
)


# 7. Display and save results

print("\n========== RAGAS RESULTS ==========\n")

print(results)

results.to_pandas().to_csv(
    BASE / "ragas_scores.csv",
    index=False
)

print("\nEvaluation completed successfully.")