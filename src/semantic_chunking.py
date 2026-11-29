import re
import numpy as np
from sentence_transformers import SentenceTransformer

SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n\s*\n|•")
_model = None


def split_units(text, min_len=25):
    """Split text into sentence-like units, returned as (start, end) positions."""
    spans, pos = [], 0
    for m in SPLIT_RE.finditer(text):
        if m.start() > pos:
            spans.append((pos, m.start()))
        pos = m.end()
    if pos < len(text):
        spans.append((pos, len(text)))
    merged = []
    for s, e in spans:
        if not text[s:e].strip():
            continue
        if merged and (e - s) < min_len:
            merged[-1] = (merged[-1][0], e)  # glue tiny fragments to the previous unit
        else:
            merged.append((s, e))
    return merged


def _make(chunks, doc, start, end):
    piece = doc["text"][start:end]
    if piece.strip():
        chunks.append({
            "chunk_id": f"{doc['doc_id']}::{len(chunks)}",
            "doc_id": doc["doc_id"],
            "start": start,
            "end": end,
            "text": piece,
        })


def semantic_chunks(docs, percentile=90, min_chars=300, max_chars=1500,
                    model_name="BAAI/bge-small-en-v1.5"):
    global _model
    if _model is None:
        _model = SentenceTransformer(model_name)
    chunks = []
    for doc in docs:
        text = doc["text"]
        units = split_units(text)
        if not units:
            continue
        embs = _model.encode([text[s:e] for s, e in units],
                             normalize_embeddings=True, batch_size=64)
        dists = 1 - np.sum(embs[:-1] * embs[1:], axis=1)  # distance between neighbours
        threshold = np.percentile(dists, percentile) if len(dists) else 1.0

        cur_start, cur_end = units[0]
        for i in range(1, len(units)):
            s, e = units[i]
            too_long = (e - cur_start) > max_chars
            topic_shift = dists[i - 1] > threshold and (cur_end - cur_start) >= min_chars
            if too_long or topic_shift:
                _make(chunks, doc, cur_start, cur_end)
                cur_start = s
            cur_end = e
        _make(chunks, doc, cur_start, cur_end)
    return chunks
