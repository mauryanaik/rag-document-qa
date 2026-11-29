import json, random
from loader import load_documents

random.seed(42)
PER_DOC = 5
LENGTH = 700


def looks_like_text(s):
    ok = sum(c.isalpha() or c.isspace() for c in s)
    return ok / max(len(s), 1) > 0.8


docs = load_documents("data")
passages = []
for d in docs:
    text = d["text"]
    if len(text) < 2000:
        print(f"skipping {d['doc_id']} (too short)")
        continue
    seg = (len(text) - LENGTH) // PER_DOC
    for i in range(PER_DOC):
        for _ in range(20):
            start = i * seg + random.randint(0, max(seg - 1, 0))
            piece = text[start:start + LENGTH]
            if looks_like_text(piece):
                passages.append({
                    "passage_id": f"p{len(passages):03d}",
                    "doc_id": d["doc_id"],
                    "start": start,
                    "end": start + LENGTH,
                    "text": piece,
                })
                break

with open("eval/passages.json", "w") as f:
    json.dump(passages, f, indent=1)

prompt = (
    "For each passage below, write ONE question that can be answered using "
    "only that passage.\nRules:\n"
    "- The question must make sense on its own (never say 'in this passage' or 'the text').\n"
    "- Be specific; avoid copying long phrases from the passage.\n"
    "- If a passage is mostly boilerplate, headers or junk, use null as the question.\n"
    "Output ONLY JSON lines, no code fences, one per passage, like:\n"
    '{"passage_id": "p000", "question": "..."}\n\n'
)
for p in passages:
    prompt += f"### {p['passage_id']}\n{p['text']}\n\n"

with open("eval/prompt.txt", "w") as f:
    f.write(prompt)

print(f"Saved {len(passages)} passages and eval/prompt.txt")
