def fixed_chunks(docs, chunk_size=1000, overlap=200):
    """Cut each document into pieces of chunk_size characters,
    where each piece overlaps the previous one by `overlap` characters."""
    chunks = []
    step = chunk_size - overlap
    for doc in docs:
        text = doc["text"]
        for start in range(0, len(text), step):
            end = min(start + chunk_size, len(text))
            piece = text[start:end]
            if piece.strip():
                chunks.append({
                    "chunk_id": f"{doc['doc_id']}::{len(chunks)}",
                    "doc_id": doc["doc_id"],
                    "start": start,   # character position in the original doc
                    "end": end,
                    "text": piece,
                })
            if end == len(text):
                break
    return chunks