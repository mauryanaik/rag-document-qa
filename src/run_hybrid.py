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

    configs = {
        "dense": lambda q, k: dense_retriever.search(q, k),
        "hybrid": lambda q, k: hybrid_retriever.search(q, k),
        "dense_rerank": lambda q, k: reranker.rerank(
            q, dense_retriever.search(q, 20), top_k=k
        ),
        "hybrid_rerank": lambda q, k: reranker.rerank(
            q, hybrid_retriever.search(q, 20), top_k=k
        ),
    }

    results = {}
    ranks_map = {}

    for name, search_fn in configs.items():
        save_name = f"fixed_{name}_final"
        res, ranks = ev.evaluate(search_fn, golden, save_name)
        ev.save_result(res)
        results[name] = res
        ranks_map[name] = ranks

    print("\n== Retrieval Performance on Golden Set (61 Questions) ==")
    header = f"{'Config':<18} {'hit@1':<8} {'hit@3':<8} {'hit@5':<8} {'hit@10':<8} {'mrr':<8} {'ms_per_query':<12}"
    print(header)
    print("-" * len(header))
    for name, res in results.items():
        print(
            f"{name:<18} {res['hit@1']:<8.3f} {res['hit@3']:<8.3f} {res['hit@5']:<8.3f} {res['hit@10']:<8.3f} {res['mrr']:<8.3f} {res['ms_per_query']:<12.1f}"
        )

    # Reciprocal rank calculation: 1/rank if found in top 10, else 0
    def rr(ranks):
        return np.array([1.0 / r if (r is not None and r <= 10) else 0.0 for r in ranks])

    rng = np.random.default_rng(0)

    def boot(vals, n=5000):
        idx = rng.integers(0, len(vals), size=(n, len(vals)))
        return np.percentile(vals[idx].mean(axis=1), [2.5, 97.5])

    rr_map = {name: rr(ranks) for name, ranks in ranks_map.items()}

    print("\n== Paired Differences in Reciprocal Rank (5000 bootstrap resamples) ==")
    comparisons = [
        ("dense", "hybrid"),
        ("dense_rerank", "hybrid_rerank"),
        ("dense", "dense_rerank"),
        ("dense", "hybrid_rerank"),
    ]

    for base, target in comparisons:
        diff = rr_map[target] - rr_map[base]
        lo, hi = boot(diff)
        verdict = "REAL" if (lo > 0 or hi < 0) else "not significant"
        print(
            f"{target} - {base}: {diff.mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]  {verdict}"
        )


if __name__ == "__main__":
    main()

