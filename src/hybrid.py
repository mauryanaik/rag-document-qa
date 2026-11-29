import re
import sys
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
from rank_bm25 import BM25Okapi

src_dir = Path(__file__).resolve().parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from retriever import Retriever


def tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def rrf_fuse(rankings: List[List[int]], k: int = 60) -> List[int]:
    """
    RRF fusion over multiple ranked lists of chunk indices.
    Each item's score is sum(1 / (k + rank)) where rank starts at 1.
    Ties are broken by lower index.
    """
    scores: Dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)

    return sorted(scores.keys(), key=lambda idx: (-scores[idx], idx))


class HybridRetriever:
    def __init__(self, dense_retriever: Retriever, pool: int = 50):
        self.dense_retriever = dense_retriever
        self.pool = pool
        self.chunks = dense_retriever.chunks
        self.chunk_id_to_idx = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}

        tokenized_corpus = [tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        # 1. Retrieve top `pool` from dense retriever
        dense_hits = self.dense_retriever.search(query, k=self.pool)
        dense_indices = [
            self.chunk_id_to_idx[h["chunk_id"]]
            for h in dense_hits
            if h["chunk_id"] in self.chunk_id_to_idx
        ]

        # 2. Retrieve top `pool` from BM25
        tokenized_query = tokenize(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        top_bm25_indices = np.argsort(-bm25_scores)[: self.pool].tolist()

        # 3. Fuse the two rankings
        fused_indices = rrf_fuse([dense_indices, top_bm25_indices], k=60)

        # 4. Compute RRF scores for return dicts
        scores: Dict[int, float] = {}
        for ranking in [dense_indices, top_bm25_indices]:
            for rank, idx in enumerate(ranking, start=1):
                scores[idx] = scores.get(idx, 0.0) + 1.0 / (60 + rank)

        return [
            {**self.chunks[i], "score": float(scores.get(i, 0.0))}
            for i in fused_indices[:k]
        ]

