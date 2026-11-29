import json
from pathlib import Path

FORBIDDEN_PHRASES = [
    "the text",
    "the passage",
    "the document",
    "provided",
    "mentioned",
    "described",
    "listed",
    "the following",
    "this slide",
    "the slide",
    "the table",
    "the figure",
    "the example above",
]

input_path = Path("eval/questions_b_all.jsonl")
clean_path = Path("eval/questions_b.jsonl")
flagged_path = Path("eval/questions_b_flagged.jsonl")

clean_lines = []
flagged_lines = []
flagged_questions = []

with open(input_path, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        question = item.get("question")

        if not question or not isinstance(question, str):
            is_flagged = True
        else:
            q_lower = question.lower()
            is_flagged = len(question) < 30 or any(phrase in q_lower for phrase in FORBIDDEN_PHRASES)

        if is_flagged:
            flagged_lines.append(json.dumps(item) + "\n")
            flagged_questions.append(str(question))
        else:
            clean_lines.append(json.dumps(item) + "\n")

with open(clean_path, "w", encoding="utf-8") as f:
    f.writelines(clean_lines)

with open(flagged_path, "w", encoding="utf-8") as f:
    f.writelines(flagged_lines)

print(f"Clean lines: {len(clean_lines)}")
print(f"Flagged lines: {len(flagged_lines)}")
print("\nFlagged questions:")
for q in flagged_questions:
    print(q)

