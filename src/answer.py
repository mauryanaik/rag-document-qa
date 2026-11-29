import sys
from pathlib import Path

src_dir = Path(__file__).resolve().parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from config import CANDIDATES, TOP_K, USE_RERANK
from llm import generate


def build_prompt(question, chunks):
    sources_text = []
    for i, chunk in enumerate(chunks, start=1):
        sources_text.append(f"[{i}] {chunk['doc_id']}:\n{chunk['text']}")
    context = "\n\n".join(sources_text)

    prompt = (
        "You are an assistant answering questions based strictly on the provided numbered sources.\n\n"
        "Instructions:\n"
        "- Answer the question ONLY from the numbered sources below.\n"
        "- Cite sources inline using their numbers, like [1] or [2].\n"
        "- If the sources do not contain the answer, reply EXACTLY: \"I couldn't find this in the uploaded documents.\"\n"
        "- Never use outside knowledge.\n\n"
        f"Sources:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )
    return prompt


def answer_question(question, retriever, reranker=None):
    hits = retriever.search(question, k=CANDIDATES)
    if USE_RERANK and reranker is not None:
        top_chunks = reranker.rerank(question, hits, top_k=TOP_K)
    else:
        top_chunks = hits[:TOP_K]

    prompt = build_prompt(question, top_chunks)
    answer = generate(prompt).strip()

    sources = [
        {
            "number": idx,
            "doc_id": chunk["doc_id"],
            "start": chunk.get("start"),
            "end": chunk.get("end"),
            "text": chunk["text"],
        }
        for idx, chunk in enumerate(top_chunks, start=1)
    ]

    return {
        "answer": answer,
        "sources": sources,
    }

