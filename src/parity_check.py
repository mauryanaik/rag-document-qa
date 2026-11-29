import os
import shutil
import sys
import tempfile
from pathlib import Path

src_dir = Path(__file__).resolve().parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

import config
from chunking import fixed_chunks
import evaluate
from hybrid import HybridRetriever
from loader import load_documents
from retriever import Retriever
import store


def compute_metrics(ranks, n):
    hit1 = sum(1 for r in ranks if r == 1) / n
    hit3 = sum(1 for r in ranks if r is not None and r <= 3) / n
    hit5 = sum(1 for r in ranks if r is not None and r <= 5) / n
    hit10 = sum(1 for r in ranks if r is not None and r <= 10) / n
    mrr = sum(1.0 / r for r in ranks if r is not None and r <= 10) / n
    return {
        "hit@1": hit1,
        "hit@3": hit3,
        "hit@5": hit5,
        "hit@10": hit10,
        "mrr": mrr,
    }


def main():
    print("=== Qdrant / Store Parity Check ===")
    temp_dir = tempfile.mkdtemp(prefix="parity_storage_")
    os.environ["STORAGE_DIR"] = temp_dir
    store.close()

    try:
        # 1. Ingest all PDFs in data/
        data_dir = Path("data")
        pdf_files = sorted(data_dir.glob("*.pdf"))
        print(f"Uploading {len(pdf_files)} PDFs from data/ into temporary store...")

        doc_id_to_filename = {}
        for pdf_path in pdf_files:
            file_bytes = pdf_path.read_bytes()
            res = store.add_document(pdf_path.name, file_bytes)
            doc_id_to_filename[res["id"]] = res["filename"]
            print(f"  Added {res['filename']} ({res['n_chunks']} chunks, id={res['id']})")

        # 2. Load golden dataset
        golden = evaluate.load_golden("eval/golden.jsonl")
        n = len(golden)
        print(f"\nLoaded {n} golden evaluation questions.")

        # 3. Evaluate store.search (Dense & Hybrid)
        print("\nRunning store.search across golden questions...")
        dense_ranks = []
        hybrid_ranks = []

        for g in golden:
            q = g["question"]

            # Dense search (hybrid=False)
            d_hits = store.search(q, 10, hybrid=False)
            d_converted = [
                {
                    "doc_id": h.get("filename") or doc_id_to_filename.get(h["doc_id"]),
                    "start": h["start"],
                    "end": h["end"],
                }
                for h in d_hits
            ]
            d_rank = next(
                (i + 1 for i, chunk in enumerate(d_converted) if evaluate.is_relevant(chunk, g, 0.5)),
                None,
            )
            dense_ranks.append(d_rank)

            # Hybrid search (hybrid=True)
            h_hits = store.search(q, 10, hybrid=True)
            h_converted = [
                {
                    "doc_id": h.get("filename") or doc_id_to_filename.get(h["doc_id"]),
                    "start": h["start"],
                    "end": h["end"],
                }
                for h in h_hits
            ]
            h_rank = next(
                (i + 1 for i, chunk in enumerate(h_converted) if evaluate.is_relevant(chunk, g, 0.5)),
                None,
            )
            hybrid_ranks.append(h_rank)

        dense_metrics = compute_metrics(dense_ranks, n)
        hybrid_metrics = compute_metrics(hybrid_ranks, n)

        # 4. Rebuild reference evaluation pipeline
        print("Building reference evaluation path (in-memory FAISS & BM25)...")
        ref_docs = load_documents("data")
        ref_chunks = fixed_chunks(
            ref_docs, chunk_size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP
        )
        ref_dense = Retriever(ref_chunks)
        ref_hybrid = HybridRetriever(ref_dense, pool=50)

        ref_dense_ranks = []
        ref_hybrid_ranks = []
        for g in golden:
            q = g["question"]
            d_hits = ref_dense.search(q, 10)
            d_rank = next(
                (i + 1 for i, chunk in enumerate(d_hits) if evaluate.is_relevant(chunk, g, 0.5)),
                None,
            )
            ref_dense_ranks.append(d_rank)

            h_hits = ref_hybrid.search(q, 10)
            h_rank = next(
                (i + 1 for i, chunk in enumerate(h_hits) if evaluate.is_relevant(chunk, g, 0.5)),
                None,
            )
            ref_hybrid_ranks.append(h_rank)

        # 5. Print results comparison
        ref_dense_expected = {
            "hit@1": 0.590,
            "hit@3": 0.869,
            "hit@5": 0.934,
            "hit@10": 0.984,
            "mrr": 0.740,
        }
        ref_hybrid_expected = {
            "hit@1": 0.770,
            "hit@3": 0.934,
            "hit@5": 0.967,
            "hit@10": 1.000,
            "mrr": 0.859,
        }

        print("\n" + "=" * 70)
        print(f"{'Configuration':<16} {'Metric':<10} {'Qdrant/Store':<15} {'README Reference':<18} {'Diff':<10}")
        print("-" * 70)

        all_within_tol = True
        for cfg, metrics, ref_exp in [
            ("Dense", dense_metrics, ref_dense_expected),
            ("Hybrid", hybrid_metrics, ref_hybrid_expected),
        ]:
            for m_key in ["hit@1", "hit@3", "hit@5", "hit@10", "mrr"]:
                val = metrics[m_key]
                ref_val = ref_exp[m_key]
                diff = val - ref_val
                if abs(diff) > 0.01:
                    all_within_tol = False
                print(f"{cfg:<16} {m_key:<10} {val:<15.3f} {ref_val:<18.3f} {diff:+.3f}")
        print("=" * 70)

        # 6. Rank-by-rank difference inspection
        dense_diff_indices = [
            i for i, (r_new, r_ref) in enumerate(zip(dense_ranks, ref_dense_ranks)) if r_new != r_ref
        ]
        hybrid_diff_indices = [
            i for i, (r_new, r_ref) in enumerate(zip(hybrid_ranks, ref_hybrid_ranks)) if r_new != r_ref
        ]

        print(f"\nDense differences vs reference path: {len(dense_diff_indices)} / {n}")
        for idx in dense_diff_indices:
            print(f"  Q: {golden[idx]['question'][:60]}")
            print(f"     Ref rank: {ref_dense_ranks[idx]} | Qdrant rank: {dense_ranks[idx]}")

        print(f"\nHybrid differences vs reference path: {len(hybrid_diff_indices)} / {n}")
        for idx in hybrid_diff_indices:
            print(f"  Q: {golden[idx]['question'][:60]}")
            print(f"     Ref rank: {ref_hybrid_ranks[idx]} | Qdrant rank: {hybrid_ranks[idx]}")

        # 7. Final PASS / FAIL verdict
        verdict = "PASS" if all_within_tol else "FAIL"
        print(f"\nParity Result: {verdict}")

    finally:
        store.close()
        shutil.rmtree(temp_dir, ignore_errors=True)
        print("Temporary storage cleaned up.")


if __name__ == "__main__":
    main()
