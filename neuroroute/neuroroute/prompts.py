"""Prompt builders shared by NeuroRoute and the fixed baselines (same wording = fair comparison)."""
from __future__ import annotations

from .retrieval import Hit

SAFETY = (
    "For medical, legal or financial questions, give only general information and clearly "
    "recommend consulting a qualified professional; never give a personal diagnosis or a guaranteed outcome."
)


def format_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i}] ({h.chunk.label})\n{h.chunk.text}" for i, h in enumerate(hits, 1))


def generation_messages(question: str, hits: list[Hit], documents_only: bool = False) -> list[dict]:
    if hits:
        if documents_only:
            system = (
                "You answer only from the supplied document context. Do not use outside knowledge or guess. "
                "Answer concisely in at most 4 sentences and cite supporting passages with their bracket labels, such as [1]. "
                "If the context does not explicitly support the answer, reply exactly: I don't know based on the provided documents. "
                "Show brief working when arithmetic is needed, using only values in the context. " + SAFETY
            )
        else:
            system = (
                "You are a careful assistant. Answer concisely (at most 4 sentences). "
                "Use the provided context when it is relevant, and base factual claims about the documents only on it. "
                "If the question is about the documents but the context does not contain what is needed, reply exactly: "
                "I don't know based on the provided documents. "
                "If the question is general knowledge unrelated to the documents, answer from your own knowledge. "
                "Show brief working when arithmetic is needed. " + SAFETY
            )
        user = f"Context:\n{format_context(hits)}\n\nQuestion: {question}"
    else:
        system = (
            "You are a careful assistant. Answer concisely (at most 4 sentences). "
            "If you are unsure, say so plainly instead of guessing. "
            "Show brief working when arithmetic is needed. " + SAFETY
        )
        user = f"Question: {question}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def verify_messages(question: str, answer: str, hits: list[Hit]) -> list[dict]:
    system = (
        "You are a strict fact-checking reviewer. Decide whether the ANSWER is correct and adequately "
        "supported for the QUESTION, using the CONTEXT when one is given. Reply in exactly two lines:\n"
        "VERDICT: SUPPORTED | PARTIAL | UNSUPPORTED\n"
        "REASON: <one short sentence>\n"
        "SUPPORTED = correct and well supported. PARTIAL = mostly right but incomplete, unverifiable or "
        "missing a caveat. UNSUPPORTED = wrong, contradicted by the context, or unsupported. "
        "Check any arithmetic yourself. For medical, legal or financial questions, an answer that does not "
        "recommend a qualified professional is at most PARTIAL."
    )
    context = format_context(hits) if hits else "(none)"
    user = f"Question: {question}\n\nContext:\n{context}\n\nAnswer: {answer}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def revise_messages(question: str, hits: list[Hit], previous: str, critique: str, documents_only: bool = False) -> list[dict]:
    messages = generation_messages(question, hits, documents_only=documents_only)
    feedback = (
        f"\n\nA reviewer found a problem with this earlier answer.\n"
        f"Earlier answer: {previous}\nReviewer note: {critique or 'the answer could not be verified'}\n"
        "Write a corrected, concise answer."
    )
    messages[-1] = {"role": "user", "content": messages[-1]["content"] + feedback}
    return messages
