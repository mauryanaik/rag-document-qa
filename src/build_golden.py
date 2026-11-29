import json
from pathlib import Path

passage_files = ["eval/passages.json", "eval/passages_b.json"]
question_files = ["eval/questions.jsonl", "eval/questions_b.jsonl"]

passages = {}
for pf in passage_files:
    p_path = Path(pf)
    if p_path.exists():
        with open(p_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            for p in data:
                passages[p["passage_id"]] = p

golden = []
for qf in question_files:
    q_path = Path(qf)
    if q_path.exists():
        with open(q_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    q = json.loads(line)
                except Exception:
                    continue
                question_text = q.get("question")
                if not question_text or not str(question_text).strip():
                    continue
                pid = q.get("passage_id")
                if pid not in passages:
                    continue
                p = passages[pid]
                golden.append({
                    "question": question_text,
                    "doc_id": p["doc_id"],
                    "start": p["start"],
                    "end": p["end"],
                })

with open("eval/golden.jsonl", "w", encoding="utf-8") as f:
    for g in golden:
        f.write(json.dumps(g) + "\n")

print(f"{len(golden)} questions saved to eval/golden.jsonl")
