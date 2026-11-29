import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

src_dir = Path(__file__).resolve().parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

import llm

BATCH_SIZE = 15

FORBIDDEN_PHRASES = [
    "the text",
    "the passage",
    "the document",
    "provided",
    "mentioned",
    "described",
    "listed",
    "the following",
    "the table",
    "the figure",
    "the paper",
    "the authors",
]

PROMPT_INSTRUCTION = (
    "Generate a single concise, specific, factual question that can be answered from the provided text excerpt. "
    "The question must be self-contained and must NOT use phrases like 'the text', 'the passage', 'the document', "
    "'provided', 'mentioned', 'described', 'listed', 'the following', 'the table', 'the figure', 'the paper', or 'the authors'."
)


def parse_reply(text, allowed_ids):
    results = {}
    lines = text.splitlines()
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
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
            if isinstance(obj, dict) and "passage_id" in obj:
                pid = obj["passage_id"]
                if pid in allowed_ids and pid not in results:
                    results[pid] = obj.get("question")
        except Exception:
            continue

    # Fallback pattern match if some lines had extra text
    missing = [pid for pid in allowed_ids if pid not in results]
    if missing:
        pattern = re.compile(r'\{[^{}]*"passage_id"[^{}]*\}')
        for match in pattern.finditer(text):
            try:
                obj = json.loads(match.group(0))
                if isinstance(obj, dict) and "passage_id" in obj:
                    pid = obj["passage_id"]
                    if pid in allowed_ids and pid not in results:
                        results[pid] = obj.get("question")
            except Exception:
                continue

    return results


def call_batch_with_retry(batch):
    allowed_ids = set(p["passage_id"] for p in batch)
    prompt = (
        f"{PROMPT_INSTRUCTION}\n\n"
        "For each passage below, output ONE JSON line in this exact format:\n"
        '{"passage_id": "<passage_id>", "question": "<question>"}\n'
        "If a passage is not suitable for a factual question, set question to null.\n"
        "Output ONLY JSON lines, no surrounding markdown fences or explanation.\n\n"
    )
    for p in batch:
        prompt += f"--- Passage {p['passage_id']} ---\n{p['text']}\n\n"

    try:
        resp = llm.generate(prompt)
        parsed = parse_reply(resp, allowed_ids)
        # Check if we got at least some answers
        if len(parsed) >= len(batch) // 2:
            return parsed
    except Exception as e:
        print(f"Batch generation exception: {e}")

    # Retry once after 10s
    print("Retrying batch after 10 seconds sleep...")
    time.sleep(10)
    try:
        resp = llm.generate(prompt)
        parsed = parse_reply(resp, allowed_ids)
        if len(parsed) >= len(batch) // 2:
            return parsed
    except Exception as e:
        print(f"Batch retry exception: {e}")

    # Fallback: individual calls with 2s sleep
    print("Batch failed. Falling back to individual calls with 2s sleep...")
    parsed = {}
    for p in batch:
        pid = p["passage_id"]
        single_prompt = (
            f"{PROMPT_INSTRUCTION}\n\n"
            f"Passage ({pid}):\n{p['text']}\n\n"
            f'Output ONLY a single JSON line: {{"passage_id": "{pid}", "question": "<question>"}}'
        )
        try:
            resp = llm.generate(single_prompt)
            time.sleep(2)
            single_parsed = parse_reply(resp, {pid})
            parsed[pid] = single_parsed.get(pid)
        except Exception as e:
            print(f"FATAL: Individual generation failed for passage {pid}: {e}")
            sys.exit(1)

    return parsed


def main():
    passages_path = Path("eval_holdout/passages.json")
    if not passages_path.exists():
        print("Error: eval_holdout/passages.json not found.")
        sys.exit(1)

    with open(passages_path, "r", encoding="utf-8") as f:
        passages = json.load(f)

    passage_by_id = {p["passage_id"]: p for p in passages}
    print(f"Loaded {len(passages)} passages. Generating questions in batches of {BATCH_SIZE}...")

    all_questions = {}
    for i in range(0, len(passages), BATCH_SIZE):
        batch = passages[i : i + BATCH_SIZE]
        print(f"Processing batch {i // BATCH_SIZE + 1} ({len(batch)} passages: {batch[0]['passage_id']} to {batch[-1]['passage_id']})...")
        batch_results = call_batch_with_retry(batch)
        all_questions.update(batch_results)

    print(f"Total raw questions received: {len(all_questions)}")

    kept = []
    dropped = []

    for pid, p in sorted(passage_by_id.items()):
        q = all_questions.get(pid)
        if q is None:
            dropped.append((pid, "null", "question is null"))
            continue

        q_str = str(q).strip()
        if len(q_str) < 30:
            dropped.append((pid, q_str, "shorter than 30 characters"))
            continue

        q_lower = q_str.lower()
        matched = next((phrase for phrase in FORBIDDEN_PHRASES if phrase in q_lower), None)
        if matched:
            dropped.append((pid, q_str, f"contains forbidden phrase '{matched}'"))
            continue

        kept.append({
            "question": q_str,
            "doc_id": p["doc_id"],
            "start": p["start"],
            "end": p["end"],
        })

    # Save kept questions to eval_holdout/golden.jsonl
    golden_path = Path("eval_holdout/golden.jsonl")
    with open(golden_path, "w", encoding="utf-8") as f:
        for item in kept:
            f.write(json.dumps(item) + "\n")

    print("\n" + "=" * 50)
    print(f"Total passages: {len(passages)}")
    print(f"Total questions generated (non-missing): {len(all_questions)}")
    print(f"Total questions kept: {len(kept)}")
    print(f"Total questions dropped: {len(dropped)}")
    print("=" * 50)

    counts_by_doc = Counter(item["doc_id"] for item in kept)
    print("\nQuestions kept per document:")
    for doc_id in sorted(set(p["doc_id"] for p in passages)):
        print(f"  {doc_id}: {counts_by_doc.get(doc_id, 0)}")

    print("\nDropped questions with reasons:")
    if dropped:
        for pid, q_text, reason in dropped:
            print(f"  [{pid}] ({reason}): {q_text}")
    else:
        print("  None")


if __name__ == "__main__":
    main()
