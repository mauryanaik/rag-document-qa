import evaluate as ev
from loader import load_documents
from chunking import fixed_chunks
from semantic_chunking import semantic_chunks
from retriever import Retriever
from reranker import Reranker

orig_is_relevant = ev.is_relevant
docs = load_documents("data")
golden = ev.load_golden()
reranker = Reranker()

setups = [
    ("fixed_1000", fixed_chunks(docs)),
    ("semantic_p90", semantic_chunks(docs, percentile=90)),
]

for cname, chunks in setups:
    r = Retriever(chunks)
    searchers = {
        "no_rerank": lambda q, k, r=r: r.search(q, k),
        "rerank": lambda q, k, r=r: reranker.rerank(q, r.search(q, 20), top_k=k),
    }
    for sname, fn in searchers.items():
        for t in (0.25, 0.5, 0.75):
            ev.is_relevant = lambda c, g, t=t: orig_is_relevant(c, g, t)
            res, _ = ev.evaluate(fn, golden, f"{cname}_{sname}_thr{t}")
            ev.save_result(res)
            print(f"{cname:13s} {sname:10s} thr={t:<4}  hit@1={res['hit@1']}  "
                  f"hit@5={res['hit@5']}  mrr={res['mrr']}  ms={res['ms_per_query']}")
