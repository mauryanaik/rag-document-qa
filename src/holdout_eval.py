import json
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
    print("Loading documents from data_holdout/...")
    docs = load_documents("data_holdout")
    print(f"Loaded {len(docs)} documents.")

    chunks = fixed_chunks(docs, chunk_size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP)
    print(f"Created {len(chunks)} fixed chunks (size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP}).")

    golden_path = Path("eval_holdout/golden.jsonl")
    if not golden_path.exists():
        print("Error: eval_holdout/golden.jsonl not found.")
        sys.exit(1)

    golden = [json.loads(line) for line in open(golden_path, "r", encoding="utf-8") if line.strip()]
    n = len(golden)
    print(f"Loaded {n} golden questions from {golden_path}.")
    print(f"Total number of questions: {n}")

    print("\nInitializing Dense Retriever...")
    dense_retriever = Retriever(chunks)

    print("Initializing Hybrid Retriever (pool=50, k=60)...")
    hybrid_retriever = HybridRetriever(dense_retriever, pool=50)

    print("Initializing Reranker...")
    reranker = Reranker()

    # Pre-retrieve chunks for each configuration
    print("\nRetrieving chunks for each configuration...")
    retrieved = {
        "dense": [],
        "hybrid": [],
        "hybrid_rerank": [],
    }

    for i, g in enumerate(golden):
        q = g["question"]
        # Dense: top 10
        cand_dense = dense_retriever.search(q, 10)
        retrieved["dense"].append(cand_dense)

        # Hybrid: top 20, keep top 10 for hybrid, rerank to 10 for hybrid_rerank
        cand_hybrid_20 = hybrid_retriever.search(q, 20)
        retrieved["hybrid"].append(cand_hybrid_20[:10])
        retrieved["hybrid_rerank"].append(reranker.rerank(q, cand_hybrid_20, top_k=10))

        if (i + 1) % 10 == 0 or (i + 1) == n:
            print(f"  Processed {i + 1}/{n} questions...")

    thresholds = [0.25, 0.5, 0.75]
    configs = ["dense", "hybrid", "hybrid_rerank"]

    # Compute ranks and metrics
    ranks_data = {}
    rr_data = {}
    metrics = {}

    for t in thresholds:
        for cfg in configs:
            ranks = []
            for g, hits in zip(golden, retrieved[cfg]):
                rank = next(
                    (idx + 1 for idx, chunk in enumerate(hits) if ev.is_relevant(chunk, g, threshold=t)),
                    None,
                )
                ranks.append(rank)

            ranks_data[(t, cfg)] = ranks
            rr = np.array([1.0 / r if (r is not None and r <= 10) else 0.0 for r in ranks])
            rr_data[(t, cfg)] = rr

            hit1 = sum(1 for r in ranks if r == 1) / n
            hit5 = sum(1 for r in ranks if (r is not None and r <= 5)) / n
            hit10 = sum(1 for r in ranks if (r is not None and r <= 10)) / n
            mrr = float(rr.mean())
            metrics[(t, cfg)] = {
                "hit@1": hit1,
                "hit@5": hit5,
                "hit@10": hit10,
                "mrr": mrr,
            }

    print("\n" + "=" * 70)
    print("=== Table: Hit@1, Hit@5, Hit@10, and MRR by Config and Threshold ===")
    print("=" * 70)
    header = f"{'Threshold':<12} {'Config':<18} {'Hit@1':<10} {'Hit@5':<10} {'Hit@10':<10} {'MRR':<10}"
    print(header)
    print("-" * len(header))
    for t in thresholds:
        for cfg in configs:
            m = metrics[(t, cfg)]
            print(
                f"{t:<12.2f} {cfg:<18} {m['hit@1']:<10.3f} {m['hit@5']:<10.3f} {m['hit@10']:<10.3f} {m['mrr']:<10.3f}"
            )

    print("\n" + "=" * 70)
    print("=== Paired Differences in Reciprocal Rank (5000 bootstrap resamples, seed 0) ===")
    print("=" * 70)
    rng = np.random.default_rng(0)

    def boot(diff, n_resamples=5000):
        idx = rng.integers(0, len(diff), size=(n_resamples, len(diff)))
        return np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])

    print("\n--- Threshold 0.50 (PRIMARY TEST) ---")
    diff_primary = rr_data[(0.5, "hybrid")] - rr_data[(0.5, "dense")]
    lo, hi = boot(diff_primary)
    verdict = "REAL" if (lo > 0 or hi < 0) else "NOT SIGNIFICANT"
    print(f"{'hybrid - dense [PRIMARY]':<35}: {diff_primary.mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]  {verdict}")

    diff_rerank = rr_data[(0.5, "hybrid_rerank")] - rr_data[(0.5, "hybrid")]
    lo, hi = boot(diff_rerank)
    verdict = "REAL" if (lo > 0 or hi < 0) else "NOT SIGNIFICANT"
    print(f"{'hybrid_rerank - hybrid':<35}: {diff_rerank.mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]  {verdict}")

    print("\n--- Threshold 0.25 (Secondary Test) ---")
    diff_25 = rr_data[(0.25, "hybrid")] - rr_data[(0.25, "dense")]
    lo, hi = boot(diff_25)
    verdict = "REAL" if (lo > 0 or hi < 0) else "NOT SIGNIFICANT"
    print(f"{'hybrid - dense [secondary]':<35}: {diff_25.mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]  {verdict}")

    diff_rerank_25 = rr_data[(0.25, "hybrid_rerank")] - rr_data[(0.25, "hybrid")]
    lo, hi = boot(diff_rerank_25)
    verdict = "REAL" if (lo > 0 or hi < 0) else "NOT SIGNIFICANT"
    print(f"{'hybrid_rerank - hybrid':<35}: {diff_rerank_25.mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]  {verdict}")

    print("\n--- Threshold 0.75 (Secondary Test) ---")
    diff_75 = rr_data[(0.75, "hybrid")] - rr_data[(0.75, "dense")]
    lo, hi = boot(diff_75)
    verdict = "REAL" if (lo > 0 or hi < 0) else "NOT SIGNIFICANT"
    print(f"{'hybrid - dense [secondary]':<35}: {diff_75.mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]  {verdict}")

    diff_rerank_75 = rr_data[(0.75, "hybrid_rerank")] - rr_data[(0.75, "hybrid")]
    lo, hi = boot(diff_rerank_75)
    verdict = "REAL" if (lo > 0 or hi < 0) else "NOT SIGNIFICANT"
    print(f"{'hybrid_rerank - hybrid':<35}: {diff_rerank_75.mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]  {verdict}")

    print(f"\nTotal number of questions evaluated: {n}")


if __name__ == "__main__":
    main()

