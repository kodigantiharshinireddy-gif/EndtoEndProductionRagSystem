from typing import TypedDict, Any

from langgraph.graph import StateGraph, START, END

from app.observability import trace
from app.aws import embed, answer
from app.vector import search
from app.config import settings
from app.guardrails import check_input, check_output

from app.reranker import rerank
from app.keyword import keyword_search, validate_candidates
from app.fusion import reciprocal_rank_fusion
from app.dedup import deduplicate
from app.query_rewriter import rewrite_query
from app.grounding import validate_grounding


class State(TypedDict, total=False):

    question: str
    principal: Any
    passages: list
    answer: str
    sources: list
    status: str
    history: list
    evidence: str
    grounded: bool


@trace("guard")
def guard(s):

    return {
        "question": check_input(s["question"])
    }


@trace("retrieve")
def retrieve(s):

    p = s["principal"]

    # 1. Query rewriting

    rewritten = rewrite_query(
        s["question"],
        s.get("history", [])
    )

    query = rewritten["semantic_query"]
    keyword_query = rewritten["keyword_query"]


    # 2. Dense retrieval

    dense_hits = search(
        p.tenant,
        embed(query),
        p.groups,
        p.subject,
        limit=20
    )


    # 3. Dense relevance threshold

    dense_hits = [
        h for h in dense_hits
        if h["score"] >= settings().min_relevance
    ]


    # 4. Keyword retrieval

    sparse_hits = keyword_search(
        tenant=p.tenant,
        query=keyword_query,
        groups=p.groups,
        owner=p.subject,
        limit=20
    )


    # 5. Authorization and version validation

    dense_hits = validate_candidates(
        dense_hits,
        p.tenant,
        p.groups,
        p.subject
    )

    sparse_hits = validate_candidates(
        sparse_hits,
        p.tenant,
        p.groups,
        p.subject
    )


    # 6. Reciprocal Rank Fusion

    hits = reciprocal_rank_fusion(
        dense_hits,
        sparse_hits,
        k=60,
        top_k=40
    )


    # 7. Context deduplication

    hits = deduplicate(hits)[:20]


    # 8. Cross-encoder reranking

    hits = rerank(
        query,
        hits,
        top_k=5,
        min_score=0.0
    )

    # Reject unscored fallback candidates
    # if reranking fails.

    hits = [
        h for h in hits
        if "rerank_score" in h
    ]


    # 9. Citations

    sources = [
        {
            "index": i + 1,

            "document_id": h["metadata"].get(
                "document_id", ""
            ),

            "title": h["metadata"].get(
                "title", ""
            ),

            "page": h["metadata"].get(
                "page", 1
            ),

            "excerpt": h["metadata"].get(
                "text", ""
            )[:320]
        }

        for i, h in enumerate(hits)
    ]

    return {
        "passages": hits,
        "sources": sources
    }


def route(s):

    return (
        "generate"
        if s["passages"]
        else "no_evidence"
    )


@trace("no_evidence")
def no_evidence(s):

    return {
        "answer": (
            "I could not find supporting evidence "
            "in documents you are authorized to access."
        ),

        "sources": [],

        "status": "no_evidence"
    }


@trace("generate")
def generate(s):

    evidence = "\n\n".join(

        f'[{i+1}] '
        f'{h["metadata"].get("title", "Document")}, '
        f'page {h["metadata"].get("page", 1)}: '
        f'{h["metadata"].get("text", "")}'

        for i, h in enumerate(s["passages"])
    )

    return {
        "answer": answer(
            s["question"],
            evidence,
            s.get("history", [])
        ),

        "evidence": evidence,

        "status": "answered"
    }


@trace("grounding")
def grounding(s):

    result = validate_grounding(
        s["question"],
        s["evidence"],
        s["answer"]
    )

    if result["grounded"]:

        return {
            "grounded": True
        }

    return {
        "grounded": False,

        "answer": (
            "I could not verify the generated answer "
            "against the available supporting evidence."
        ),

        "sources": [],

        "status": "grounding_failed"
    }


@trace("validate")
def validate(s):

    return {
        "answer": check_output(s["answer"])
    }


def make_graph():

    g = StateGraph(State)

    for name, fn in [

        ("guard", guard),

        ("retrieve", retrieve),

        ("no_evidence", no_evidence),

        ("generate", generate),

        ("grounding", grounding),

        ("validate", validate)

    ]:

        g.add_node(name, fn)

    g.add_edge(START, "guard")

    g.add_edge("guard", "retrieve")

    g.add_conditional_edges(
        "retrieve",
        route,
        {
            "generate": "generate",
            "no_evidence": "no_evidence"
        }
    )

    g.add_edge("generate", "grounding")

    g.add_edge("grounding", "validate")

    g.add_edge("validate", END)

    g.add_edge("no_evidence", END)

    return g.compile()


graph = make_graph()


@trace("chat")
def chat(p, question, history=None):

    r = graph.invoke({
        "principal": p,
        "question": question,
        "history": history or []
    })

    return {
        "answer": r["answer"],
        "sources": r.get("sources", []),
        "status": r.get("status", "answered")
    }