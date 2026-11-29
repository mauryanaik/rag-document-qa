import numpy as np
import evaluate as ev
from loader import load_documents
from chunking import fixed_chunks
from semantic_chunking import semantic_chunks
from retriever import Retriever
from reranker import Reranker

rng = np.random.default_rng(0)
docs = load_documents("data")
golden = ev.load_golden()
reranker = Reranker()


def ranks_for(chunks, rerank):
    r = Retriever(chunks)
    if rerank:
        fn = lambda q, k: reranker.rerank(q, r.search(q, 20), top_k=k)
    else:
        fn = lambda q, k: r.search(q, k)
    _, ranks = ev.evaluate(fn, golden, "tmp")
    return ranks


def rr(ranks):
    return np.array([1 / r if r else 0.0 for r in ranks])


def boot(vals, n=5000):
    idx = rng.integers(0, len(vals), size=(n, len(vals)))
    return np.percentile(vals[idx].mean(axis=1), [2.5, 97.5])


fixed = fixed_chunks(docs)
sem = semantic_chunks(docs, percentile=90)
R = {
    "fixed": ranks_for(fixed, False),
    "fixed+rerank": ranks_for(fixed, True),
    "semantic": ranks_for(sem, False),
    "semantic+rerank": ranks_for(sem, True),
}

print("\n== MRR with 95% bootstrap CI ==")
for name, ranks in R.items():
    v = rr(ranks)
    lo, hi = boot(v)
    print(f"{name:16s} {v.mean():.3f}  [{lo:.3f}, {hi:.3f}]")

print("\n== Paired differences in MRR (b - a) ==")
for a, b in [("fixed", "fixed+rerank"), ("semantic", "semantic+rerank"),
             ("semantic", "fixed"), ("semantic+rerank", "fixed+rerank")]:
    d = rr(R[b]) - rr(R[a])
    lo, hi = boot(d)
    verdict = "REAL" if (lo > 0 or hi < 0) else "not significant (CI includes 0)"
    print(f"{b} - {a}: {d.mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]  {verdict}")
