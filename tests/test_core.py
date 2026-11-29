import sys
from pathlib import Path

src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from evaluate import is_relevant
from chunking import fixed_chunks
from loader import load_file
from answer import build_prompt


def test_is_relevant_same_doc_full_overlap():
    chunk = {"doc_id": "doc1", "start": 100, "end": 300}
    gold = {"doc_id": "doc1", "start": 100, "end": 300}
    assert is_relevant(chunk, gold) is True


def test_is_relevant_different_doc():
    chunk = {"doc_id": "doc1", "start": 100, "end": 300}
    gold = {"doc_id": "doc2", "start": 100, "end": 300}
    assert is_relevant(chunk, gold) is False


def test_is_relevant_no_overlap():
    chunk = {"doc_id": "doc1", "start": 100, "end": 200}
    gold = {"doc_id": "doc1", "start": 200, "end": 300}
    assert is_relevant(chunk, gold) is False

    chunk_far = {"doc_id": "doc1", "start": 100, "end": 200}
    gold_far = {"doc_id": "doc1", "start": 400, "end": 500}
    assert is_relevant(chunk_far, gold_far) is False


def test_is_relevant_threshold():
    gold = {"doc_id": "doc1", "start": 0, "end": 100}

    # overlap = 40 (60 to 100) -> 40/100 = 0.4 < 0.5 -> False
    chunk_below = {"doc_id": "doc1", "start": 60, "end": 160}
    assert is_relevant(chunk_below, gold, threshold=0.5) is False

    # overlap = 50 (50 to 100) -> 50/100 = 0.5 >= 0.5 -> True
    chunk_at = {"doc_id": "doc1", "start": 50, "end": 150}
    assert is_relevant(chunk_at, gold, threshold=0.5) is True

    # overlap = 80 (20 to 100) -> 80/100 = 0.8 >= 0.5 -> True
    chunk_above = {"doc_id": "doc1", "start": 20, "end": 120}
    assert is_relevant(chunk_above, gold, threshold=0.5) is True


def test_fixed_chunks_properties():
    raw_text = "Sentence number " + "word " * 500
    docs = [{"doc_id": "doc_test", "text": raw_text}]
    chunk_size = 500
    overlap = 100
    step = chunk_size - overlap

    chunks = fixed_chunks(docs, chunk_size=chunk_size, overlap=overlap)

    assert len(chunks) > 0

    for i, c in enumerate(chunks):
        assert len(c["text"].strip()) > 0
        assert len(c["text"]) <= chunk_size
        assert raw_text[c["start"]:c["end"]] == c["text"]
        assert c["start"] == i * step

    for i in range(len(chunks) - 1):
        assert chunks[i + 1]["start"] == chunks[i]["start"] + step
        overlap_len = chunks[i]["end"] - chunks[i + 1]["start"]
        assert overlap_len == overlap


def test_load_file_unsupported_extension(tmp_path):
    bad_file = tmp_path / "test.jpg"
    bad_file.write_bytes(b"\xff\xd8\xff")
    assert load_file(bad_file) is None


def test_load_file_empty_text(tmp_path):
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("   \n\t  ", encoding="utf-8")
    assert load_file(empty_file) is None


def test_load_file_valid_txt(tmp_path):
    sample = tmp_path / "sample.txt"
    content = "Hello world! This is a valid document."
    sample.write_text(content, encoding="utf-8")

    result = load_file(sample)
    assert result is not None
    assert result["doc_id"] == "sample.txt"
    assert result["text"] == content


def test_build_prompt():
    chunks = [
        {"doc_id": "nlp_intro.pdf", "text": "NLP stands for natural language processing."},
        {"doc_id": "parsing.pdf", "text": "Parsing constructs a syntax tree."},
    ]
    prompt = build_prompt("What is NLP?", chunks)

    assert "[1] nlp_intro.pdf:" in prompt
    assert "[2] parsing.pdf:" in prompt
    assert "I couldn't find this in the uploaded documents." in prompt
    assert "What is NLP?" in prompt

