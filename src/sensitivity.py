import sys
from pathlib import Path
from collections import Counter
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

    # Pre-retrieve top 10 chunks for each config and each question
    retrieved = {
        "dense": [],
        "hybrid": [],
        "dense_rerank": [],
        "hybrid_rerank": [],
    }

    for g in golden:
        q = g["question"]

        # Dense
        cand_dense = dense_retriever.search(q, 20)
        retrieved["dense"].append(cand_dense[:10])
        retrieved["dense_rerank"].append(reranker.rerank(q, cand_dense, top_k=10))

        # Hybrid
        cand_hybrid = hybrid_retriever.search(q, 20)
        retrieved["hybrid"].append(cand_hybrid[:10])
        retrieved["hybrid_rerank"].append(reranker.rerank(q, cand_hybrid, top_k=10))

    thresholds = [0.25, 0.5, 0.75]
    configs = ["dense", "hybrid", "dense_rerank", "hybrid_rerank"]

    # Compute ranks for each threshold
    ranks_data = {}
    rr_data = {}
    metrics = {}

    for t in thresholds:
        for cfg in configs:
            ranks = []
            for g, top10 in zip(golden, retrieved[cfg]):
                rank = next(
                    (
                        i + 1
                        for i, chunk in enumerate(top10)
                        if ev.is_relevant(chunk, g, threshold=t)
                    ),
                    None,
                )
                ranks.append(rank)

            ranks_data[(t, cfg)] = ranks
            rr = np.array(
                [1.0 / r if (r is not None and r <= 10) else 0.0 for r in ranks]
            )
            rr_data[(t, cfg)] = rr

            hit1 = sum(1 for r in ranks if r == 1) / len(golden)
            mrr = rr.mean()
            metrics[(t, cfg)] = {"hit@1": hit1, "mrr": mrr}

    print("=== a) Table: Hit@1 and MRR by Configuration and Relevance Threshold ===")
    header = f"{'Threshold':<12} {'Config':<18} {'Hit@1':<10} {'MRR':<10}"
    print(header)
    print("-" * len(header))
    for t in thresholds:
        for cfg in configs:
            m = metrics[(t, cfg)]
            print(f"{t:<12.2f} {cfg:<18} {m['hit@1']:<10.3f} {m['mrr']:<10.3f}")

    print("\n=== b) Paired Differences in Reciprocal Rank (5000 bootstrap resamples, seed 0) ===")
    rng = np.random.default_rng(0)

    def boot(diff, n=5000):
        idx = rng.integers(0, len(diff), size=(n, len(diff)))
        return np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])

    comparisons = [
        ("dense", "hybrid", "hybrid - dense"),
        ("hybrid", "hybrid_rerank", "hybrid_rerank - hybrid"),
        ("dense", "dense_rerank", "dense_rerank - dense"),
    ]

    for t in thresholds:
        print(f"\n--- Threshold {t:.2f} ---")
        for base, target, label in comparisons:
            diff = rr_data[(t, target)] - rr_data[(t, base)]
            lo, hi = boot(diff)
            verdict = "REAL" if (lo > 0 or hi < 0) else "not significant"
            print(f"{label:<25}: {diff.mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]  {verdict}")

    print("\n=== c) Near-Miss Analysis at Threshold 0.5 ===")
    # Find questions where hybrid_rerank has a worse rank than hybrid
    ranks_h = ranks_data[(0.5, "hybrid")]
    ranks_hr = ranks_data[(0.5, "hybrid_rerank")]

    categories = []

    for idx, (g, rh, rhr) in enumerate(zip(golden, ranks_h, ranks_hr)):
        rr_h = 1.0 / rh if rh is not None else 0.0
        rr_hr = 1.0 / rhr if rhr is not None else 0.0

        if rr_hr < rr_h:
            top1_chunk = retrieved["hybrid_rerank"][idx][0]

            if top1_chunk["doc_id"] != g["doc_id"]:
                cat = "different doc"
                overlap_frac = 0.0
            else:
                overlap = min(top1_chunk["end"], g["end"]) - max(
                    top1_chunk["start"], g["start"]
                )
                shorter = min(
                    top1_chunk["end"] - top1_chunk["start"], g["end"] - g["start"]
                )
                if overlap > 0:
                    cat = "same doc, partial overlap with the gold span"
                    overlap_frac = overlap / shorter if shorter > 0 else 0.0
                else:
                    cat = "same doc, no overlap with the gold span"
                    overlap_frac = 0.0

            categories.append(cat)
            q_short = g["question"][:60]
            print(f"{q_short:<60} | {cat:<46} | overlap={overlap_frac:.3f}")

    print("\nCounts per category:")
    counts = Counter(categories)
    for cat in [
        "same doc, partial overlap with the gold span",
        "same doc, no overlap with the gold span",
        "different doc",
    ]:
        print(f"  {cat}: {counts.get(cat, 0)}")


if __name__ == "__main__":
    main()

