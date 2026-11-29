import argparse
import sys
from pathlib import Path

src_dir = Path(__file__).resolve().parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from config import CHUNK_SIZE, CHUNK_OVERLAP, USE_RERANK
from loader import load_file, load_documents
from chunking import fixed_chunks
from retriever import Retriever
from reranker import Reranker
from answer import answer_question


def main():
    parser = argparse.ArgumentParser(description="Ask questions from a document or folder.")
    parser.add_argument("--path", required=True, help="Path to a file or folder of documents")
    args = parser.parse_args()

    target_path = Path(args.path)
    if not target_path.exists():
        print(f"Error: Path '{args.path}' does not exist.")
        sys.exit(1)

    if target_path.is_file():
        doc = load_file(target_path)
        docs = [doc] if doc is not None else []
    elif target_path.is_dir():
        docs = load_documents(target_path)
    else:
        print(f"Error: '{args.path}' is not a valid file or directory.")
        sys.exit(1)

    if not docs:
        print(f"Error: No readable documents found at '{args.path}'.")
        sys.exit(1)

    chunks = fixed_chunks(docs, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
    if not chunks:
        print(f"Error: No chunks generated from documents at '{args.path}'.")
        sys.exit(1)

    print(f"Loaded {len(docs)} document(s), created {len(chunks)} chunks.")
    retriever = Retriever(chunks)
    reranker = Reranker() if USE_RERANK else None

    while True:
        try:
            question = input("\nAsk a question (or type quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question:
            continue
        if question.lower() == "quit":
            break

        try:
            result = answer_question(question, retriever, reranker)
            print(f"\n{result['answer']}\n")
            print("Sources:")
            for s in result["sources"]:
                snippet = s["text"][:150].replace("\n", " ")
                print(f"[{s['number']}] {s['doc_id']} (chars {s['start']}-{s['end']}): {snippet}")
        except RuntimeError as e:
            print(f"\nError: {e}\n")


if __name__ == "__main__":
    main()
