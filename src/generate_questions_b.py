import json
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

# Load passages_b.json
with open("eval/passages_b.json", "r", encoding="utf-8") as f:
    passages_b = json.load(f)

all_passage_ids = [p["passage_id"] for p in passages_b]
passage_by_id = {p["passage_id"]: p for p in passages_b}
valid_id_set = set(all_passage_ids)

# Read eval/prompt_b.txt
with open("eval/prompt_b.txt", "r", encoding="utf-8") as f:
    prompt_b = f.read()


def parse_reply_lines(text, allowed_ids):
    parsed = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Strip any code fence markers
        if line.startswith("```json"):
            line = line[7:].strip()
        elif line.startswith("```"):
            line = line[3:].strip()
        if line.endswith("```"):
            line = line[:-3].strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if isinstance(obj, dict) and "passage_id" in obj:
            pid = obj["passage_id"]
            if pid in allowed_ids:
                parsed.append({"passage_id": pid, "question": obj.get("question")})
    return parsed


# Send prompt_b.txt as a single request
resp = client.models.generate_content(
    model="gemini-3.1-flash-lite",
    contents=prompt_b,
    config=types.GenerateContentConfig(temperature=0),
)

valid_lines = parse_reply_lines(resp.text or "", valid_id_set)

# Write initial valid lines to eval/questions_b.jsonl
with open("eval/questions_b.jsonl", "w", encoding="utf-8") as f:
    for item in valid_lines:
        f.write(json.dumps({"passage_id": item["passage_id"], "question": item["question"]}) + "\n")

seen_ids = {item["passage_id"] for item in valid_lines}
missing_ids = [pid for pid in all_passage_ids if pid not in seen_ids]
null_count = sum(1 for item in valid_lines if item["question"] is None)

print(f"Valid lines: {len(valid_lines)}")
print(f"Questions with null: {null_count}")
print(f"Missing passage_ids: {missing_ids}")

# Retry once if more than 5 passage_ids are missing
if len(missing_ids) > 5:
    print(f"More than 5 passage_ids missing ({len(missing_ids)}), retrying once for missing passages...")
    retry_prompt = (
        "For each passage below, write ONE question that can be answered using "
        "only that passage.\nRules:\n"
        "- The question must make sense on its own (never say 'in this passage' or 'the text').\n"
        "- Be specific; avoid copying long phrases from the passage.\n"
        "- If a passage is mostly boilerplate, headers or junk, use null as the question.\n"
        "Output ONLY JSON lines, no code fences, one per passage, like:\n"
        '{"passage_id": "p100", "question": "..."}\n\n'
    )
    for pid in missing_ids:
        p = passage_by_id[pid]
        retry_prompt += f"### {p['passage_id']}\n{p['text']}\n\n"

    retry_resp = client.models.generate_content(
        model="gemini-3.1-flash-lite",
        contents=retry_prompt,
        config=types.GenerateContentConfig(temperature=0),
    )

    retry_lines = parse_reply_lines(retry_resp.text or "", set(missing_ids))

    with open("eval/questions_b.jsonl", "a", encoding="utf-8") as f:
        for item in retry_lines:
            f.write(json.dumps({"passage_id": item["passage_id"], "question": item["question"]}) + "\n")

    valid_lines.extend(retry_lines)
    seen_ids.update(item["passage_id"] for item in retry_lines)
    missing_ids = [pid for pid in all_passage_ids if pid not in seen_ids]
    null_count = sum(1 for item in valid_lines if item["question"] is None)

    print("After retry:")
    print(f"Total valid lines: {len(valid_lines)}")
    print(f"Total questions with null: {null_count}")
    print(f"Still missing passage_ids: {missing_ids}")

