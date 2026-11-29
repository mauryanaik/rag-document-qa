import json
import random
import sys
from pathlib import Path

src_dir = Path(__file__).resolve().parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from loader import load_documents

PER_DOC = 12
LENGTH = 700
MAX_ATTEMPTS = 200


def overlaps(s1, e1, intervals):
    return any(max(s1, s2) < min(e1, e2) for s2, e2 in intervals)


def is_valid_candidate(piece):
    if len(piece) != LENGTH:
        return False
    # Reject if fewer than 75% of characters are letters or whitespace
    alpha_space = sum(c.isalpha() or c.isspace() for c in piece)
    if alpha_space / len(piece) < 0.75:
        return False
    # Reject if contains "arXiv"
    if "arXiv" in piece:
        return False
    # Reject if contains more than 15 digit characters
    digits = sum(c.isdigit() for c in piece)
    if digits > 15:
        return False
    return True


def main():
    random.seed(11)
    docs = load_documents("data_holdout")
    out_dir = Path("eval_holdout")
    out_dir.mkdir(parents=True, exist_ok=True)

    passages = []
    doc_counts = {}

    for d in docs:
        text = d["text"]
        max_limit = int(len(text) * 0.8)
        max_start = max_limit - LENGTH
        if max_start <= 0:
            print(f"Warning: {d['doc_id']} text is too short for sampling ({len(text)} chars)")
            continue

        intervals = []
        doc_passages = 0

        for _ in range(PER_DOC):
            for _ in range(MAX_ATTEMPTS):
                start = random.randint(0, max_start)
                end = start + LENGTH
                if overlaps(start, end, intervals):
                    continue
                piece = text[start:end]
                if not is_valid_candidate(piece):
                    continue

                intervals.append((start, end))
                passage_id = f"h{len(passages):03d}"
                passages.append({
                    "passage_id": passage_id,
                    "doc_id": d["doc_id"],
                    "start": start,
                    "end": end,
                    "text": piece,
                })
                doc_passages += 1
                break

        doc_counts[d["doc_id"]] = doc_passages

    out_file = out_dir / "passages.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(passages, f, indent=2)

    print(f"Total passages saved: {len(passages)}")
    print("Passages saved per document:")
    for doc_id, count in doc_counts.items():
        print(f"  {doc_id}: {count}")


if __name__ == "__main__":
    main()

