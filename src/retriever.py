import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Retriever:
    def __init__(self, chunks, model_name="BAAI/bge-small-en-v1.5"):
        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        texts = [c["text"] for c in chunks]
        emb = self.model.encode(
            texts, normalize_embeddings=True, batch_size=32, show_progress_bar=True
        )
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(np.asarray(emb, dtype="float32"))

    def search(self, query, k=5):
        q = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True)
        scores, ids = self.index.search(np.asarray(q, dtype="float32"), k)
        return [{**self.chunks[i], "score": float(s)} for s, i in zip(scores[0], ids[0])]