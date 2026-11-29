from loader import load_documents
from chunking import fixed_chunks
from semantic_chunking import semantic_chunks
from retriever import Retriever
from evaluate import load_golden, evaluate, save_result

docs = load_documents("data")
golden = load_golden()

configs = [("fixed_1000_no_rerank", fixed_chunks(docs))]
for p in (80, 90, 95):
    configs.append((f"semantic_p{p}_no_rerank", semantic_chunks(docs, percentile=p)))

for name, chunks in configs:
    r = Retriever(chunks)
    result, _ = evaluate(lambda q, k: r.search(q, k), golden, name)
    save_result(result)
    avg = sum(c["end"] - c["start"] for c in chunks) / len(chunks)
    print(f"\n{name}: {len(chunks)} chunks, avg {avg:.0f} chars")
    print(f"  hit@1={result['hit@1']}  hit@3={result['hit@3']}  hit@5={result['hit@5']}  "
          f"hit@10={result['hit@10']}  mrr={result['mrr']}")
