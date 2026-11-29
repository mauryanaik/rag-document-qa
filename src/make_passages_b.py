import json
import random
import sys
from pathlib import Path

# Ensure src directory is in sys.path
src_dir = Path(__file__).resolve().parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from loader import load_documents

random.seed(7)
PER_DOC = 7
LENGTH = 700
MAX_ATTEMPTS = 100


def looks_like_text(s):
    ok = sum(c.isalpha() or c.isspace() for c in s)
    return (ok / max(len(s), 1)) >= 0.8


def overlaps(s1, e1, intervals):
    return any(max(s1, s2) < min(e1, e2) for s2, e2 in intervals)


with open("eval/passages.json", "r", encoding="utf-8") as f:
    existing = json.load(f)

existing_by_doc = {}
for p in existing:
    existing_by_doc.setdefault(p["doc_id"], []).append((p["start"], p["end"]))

docs = load_documents("data")
passages = []

for d in docs:
    text = d["text"]
    if len(text) < 2000:
        print(f"skipping {d['doc_id']} (too short)")
        continue

    intervals = list(existing_by_doc.get(d["doc_id"], []))
    for _ in range(PER_DOC):
        for _ in range(MAX_ATTEMPTS):
            start = random.randint(0, len(text) - LENGTH)
            end = start + LENGTH
            if overlaps(start, end, intervals):
                continue
            piece = text[start:end]
            if not looks_like_text(piece):
                continue
            intervals.append((start, end))
            passages.append({
                "passage_id": f"p{100 + len(passages)}",
                "doc_id": d["doc_id"],
                "start": start,
                "end": end,
                "text": piece,
            })
            break

with open("eval/passages_b.json", "w", encoding="utf-8") as f:
    json.dump(passages, f, indent=1)

prompt = (
    "For each passage below, write ONE question that can be answered using "
    "only that passage.\nRules:\n"
    "- The question must make sense on its own (never say 'in this passage' or 'the text').\n"
    "- Be specific; avoid copying long phrases from the passage.\n"
    "- If a passage is mostly boilerplate, headers or junk, use null as the question.\n"
    "Output ONLY JSON lines, no code fences, one per passage, like:\n"
    '{"passage_id": "p100", "question": "..."}\n\n'
)
for p in passages:
    prompt += f"### {p['passage_id']}\n{p['text']}\n\n"

with open("eval/prompt_b.txt", "w", encoding="utf-8") as f:
    f.write(prompt)

print(f"Saved {len(passages)} passages to eval/passages_b.json and eval/prompt_b.txt")

