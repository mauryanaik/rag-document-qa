import sys
from pathlib import Path
import numpy as np

src_dir = Path(__file__).resolve().parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

import config
import evaluate as ev
from loader import load_documents
from chunking import fixed_chunks
from retriever import Retriever
from reranker import Reranker
from hybrid import HybridRetriever


def main():
    docs = load_documents("data")
    chunks = fixed_chunks(
        docs, chunk_size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP
    )
    golden = ev.load_golden()

    dense_retriever = Retriever(chunks)
    hybrid_retriever = HybridRetriever(dense_retriever)
    reranker = Reranker()

    search_dense = lambda q, k: dense_retriever.search(q, k)
    search_hybrid = lambda q, k: hybrid_retriever.search(q, k)
    search_dense_rerank = lambda q, k: reranker.rerank(
        q, dense_retriever.search(q, 20), top_k=k
    )
    search_hybrid_rerank = lambda q, k: reranker.rerank(
        q, hybrid_retriever.search(q, 20), top_k=k
    )

    res_dense, ranks_dense = ev.evaluate(search_dense, golden, "dense")
    res_hybrid, ranks_hybrid = ev.evaluate(search_hybrid, golden, "hybrid")
    res_dense_rerank, ranks_dense_rerank = ev.evaluate(
        search_dense_rerank, golden, "dense_rerank"
    )
    res_hybrid_rerank, ranks_hybrid_rerank = ev.evaluate(
        search_hybrid_rerank, golden, "hybrid_rerank"
    )

    print("=== a) Per-config ranks for hybrid and hybrid_rerank (top 10; None when no relevant chunk found) ===")
    for i, (g, rh, rhr) in enumerate(zip(golden, ranks_hybrid, ranks_hybrid_rerank), start=1):
        print(f"[{i:02d}] {g['question'][:65]:<65} | hybrid: {str(rh):<4} | hybrid_rerank: {str(rhr):<4}")

    def rr(ranks):
        return np.array([1.0 / r if (r is not None and r <= 10) else 0.0 for r in ranks])

    rr_hybrid = rr(ranks_hybrid)
    rr_hybrid_rerank = rr(ranks_hybrid_rerank)
    rr_dense_rerank = rr(ranks_dense_rerank)

    rng = np.random.default_rng(0)

    def boot(diff, n=5000):
        idx = rng.integers(0, len(diff), size=(n, len(diff)))
        return np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])

    print("\n=== b) Paired differences in reciprocal rank (5000 bootstrap resamples, seed 0) ===")
    diff1 = rr_hybrid_rerank - rr_hybrid
    lo1, hi1 = boot(diff1)
    verdict1 = "REAL" if (lo1 > 0 or hi1 < 0) else "not significant"
    print(f"hybrid_rerank - hybrid: {diff1.mean():+.3f}  [{lo1:+.3f}, {hi1:+.3f}]  {verdict1}")

    diff2 = rr_hybrid - rr_dense_rerank
    lo2, hi2 = boot(diff2)
    verdict2 = "REAL" if (lo2 > 0 or hi2 < 0) else "not significant"
    print(f"hybrid - dense_rerank: {diff2.mean():+.3f}  [{lo2:+.3f}, {hi2:+.3f}]  {verdict2}")

    print("\n=== c) Rank comparison (hybrid_rerank vs. hybrid) ===")
    better = 0
    same = 0
    worse = 0
    worse_indices = []

    for idx, (rh, rhr) in enumerate(zip(ranks_hybrid, ranks_hybrid_rerank)):
        rr_h = 1.0 / rh if rh is not None else 0.0
        rr_hr = 1.0 / rhr if rhr is not None else 0.0

        if rr_hr > rr_h:
            better += 1
        elif rr_hr == rr_h:
            same += 1
        else:
            worse += 1
            worse_indices.append(idx)

    print(f"Better rank with hybrid_rerank: {better}")
    print(f"Same rank with hybrid_rerank:   {same}")
    print(f"Worse rank with hybrid_rerank:  {worse}")

    print("\n=== d) Questions where hybrid_rerank has a worse rank than hybrid ===")
    for idx in worse_indices:
        g = golden[idx]
        rh = ranks_hybrid[idx]
        rhr = ranks_hybrid_rerank[idx]

        cand = hybrid_retriever.search(g["question"], 20)
        reranked = reranker.rerank(g["question"], cand, top_k=1)
        top1_chunk = reranked[0]
        snippet = top1_chunk["text"][:120].replace("\n", " ")

        print(f"\nQuestion:        {g['question']}")
        print(f"Gold doc_id:     {g['doc_id']}")
        print(f"Hybrid rank:     {rh}")
        print(f"Hybrid+rerank:   {rhr}")
        print(f"Rank-1 doc_id:   {top1_chunk['doc_id']}")
        print(f"Rank-1 snippet:  {snippet}")

    print("\n=== e) Candidate Recall @ 20 ===")
    dense_recall_count = 0
    hybrid_recall_count = 0

    for g in golden:
        top20_dense = dense_retriever.search(g["question"], 20)
        if any(ev.is_relevant(c, g) for c in top20_dense):
            dense_recall_count += 1

        top20_hybrid = hybrid_retriever.search(g["question"], 20)
        if any(ev.is_relevant(c, g) for c in top20_hybrid):
            hybrid_recall_count += 1

    n_total = len(golden)
    dense_recall = dense_recall_count / n_total
    hybrid_recall = hybrid_recall_count / n_total

    print(f"Dense candidate recall @ 20:  {dense_recall:.3f} ({dense_recall_count}/{n_total})")
    print(f"Hybrid candidate recall @ 20: {hybrid_recall:.3f} ({hybrid_recall_count}/{n_total})")


if __name__ == "__main__":
    main()

