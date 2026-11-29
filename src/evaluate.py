import csv
import json
import os
import time

from loader import load_documents
from chunking import fixed_chunks
from retriever import Retriever

KS = [1, 3, 5, 10]


def load_golden(path="eval/golden.jsonl"):
    return [json.loads(line) for line in open(path) if line.strip()]


def is_relevant(chunk, gold, threshold=0.5):
    if chunk["doc_id"] != gold["doc_id"]:
        return False
    overlap = min(chunk["end"], gold["end"]) - max(chunk["start"], gold["start"])
    if overlap <= 0:
        return False
    shorter = min(chunk["end"] - chunk["start"], gold["end"] - gold["start"])
    return overlap / shorter >= threshold


def evaluate(search_fn, golden, name, ks=KS):
    """search_fn(question, k) -> list of chunks (dicts with doc_id, start, end)."""
    ranks = []
    t0 = time.time()
    for g in golden:
        hits = search_fn(g["question"], max(ks))
        rank = next((i + 1 for i, h in enumerate(hits) if is_relevant(h, g)), None)
        ranks.append(rank)
    ms = (time.time() - t0) / len(golden) * 1000

    n = len(golden)
    result = {"config": name, "n_queries": n}
    for k in ks:
        result[f"hit@{k}"] = round(sum(1 for r in ranks if r and r <= k) / n, 3)
    result["mrr"] = round(sum(1 / r for r in ranks if r) / n, 3)
    result["ms_per_query"] = round(ms, 1)
    return result, ranks


def save_result(result, path="eval/results.csv"):
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(result.keys()))
        if new_file:
            w.writeheader()
        w.writerow(result)


if __name__ == "__main__":
    docs = load_documents("data")
    chunks = fixed_chunks(docs)
    retriever = Retriever(chunks)
    golden = load_golden()

    result, ranks = evaluate(lambda q, k: retriever.search(q, k), golden, "fixed_1000_no_rerank")
    save_result(result)

    print("\n=== RESULT ===")
    for key, value in result.items():
        print(f"{key}: {value}")

    print("\n=== Questions with no relevant chunk in top 10 ===")
    for g, r in zip(golden, ranks):
        if r is None:
            print(f"- [{g['doc_id']}] {g['question']}")
