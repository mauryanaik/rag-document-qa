from sentence_transformers import CrossEncoder


class Reranker:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)

    def rerank(self, query, hits, top_k=10):
        scores = self.model.predict([(query, h["text"]) for h in hits])
        ranked = sorted(zip(scores, hits), key=lambda x: -x[0])
        return [{**h, "rerank_score": float(s)} for s, h in ranked[:top_k]]
