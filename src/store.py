import hashlib
import os
import re
import sqlite3
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

src_dir = Path(__file__).resolve().parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from chunking import fixed_chunks
import config
import hybrid as hybrid_mod
import loader

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB
EMBEDDING_DIM = 384

_embedding_model = None
_qdrant_client: Optional[QdrantClient] = None
_qdrant_initialized_dir = None
_cached_bm25: Dict[Optional[Tuple[str, ...]], Tuple[List[dict], Any, Dict[int, int]]] = {}
_cached_bm25_storage_dir = None


def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    return _embedding_model


def get_storage_dir() -> Path:
    env_dir = os.environ.get("STORAGE_DIR")
    if env_dir:
        storage_dir = Path(env_dir).resolve()
    else:
        storage_dir = (Path(__file__).resolve().parent.parent / "storage").resolve()
    storage_dir.mkdir(parents=True, exist_ok=True)
    (storage_dir / "uploads").mkdir(parents=True, exist_ok=True)
    return storage_dir


def get_db():
    storage_dir = get_storage_dir()
    db_path = storage_dir / "app.db"
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    with conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                filename TEXT,
                sha256 TEXT UNIQUE,
                n_chunks INTEGER,
                created_at TEXT
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT,
                start INTEGER,
                end INTEGER,
                text TEXT,
                embedding BLOB
            );
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks (doc_id);"
        )
    return conn


def invalidate_cache():
    global _cached_bm25, _cached_bm25_storage_dir
    _cached_bm25.clear()
    _cached_bm25_storage_dir = None


def close():
    global _qdrant_client, _qdrant_initialized_dir
    if _qdrant_client is not None:
        try:
            _qdrant_client.close()
        except Exception:
            pass
        _qdrant_client = None
    _qdrant_initialized_dir = None
    invalidate_cache()


def get_qdrant_client() -> QdrantClient:
    global _qdrant_client, _qdrant_initialized_dir
    current_storage_dir = str(get_storage_dir())

    # If storage dir changed, close existing client
    if _qdrant_client is not None and _qdrant_initialized_dir != current_storage_dir:
        close()

    if _qdrant_client is None:
        qdrant_url = os.environ.get("QDRANT_URL")
        if qdrant_url:
            client = QdrantClient(url=qdrant_url)
        else:
            qdrant_dir = get_storage_dir() / "qdrant"
            qdrant_dir.mkdir(parents=True, exist_ok=True)
            client = QdrantClient(path=str(qdrant_dir))

        _qdrant_client = client
        _qdrant_initialized_dir = current_storage_dir

        # Collection validation & consistency check runs ONLY ONCE per process per storage dir
        coll_name = config.QDRANT_COLLECTION
        exists = client.collection_exists(coll_name)

        conn = get_db()
        try:
            sqlite_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        finally:
            conn.close()

        needs_reindex = False
        if not exists:
            client.create_collection(
                collection_name=coll_name,
                vectors_config=models.VectorParams(
                    size=EMBEDDING_DIM,
                    distance=models.Distance.COSINE,
                ),
            )
            # Only reindex if SQLite has existing chunks
            if sqlite_count > 0:
                needs_reindex = True
        else:
            qdrant_count = client.count(collection_name=coll_name, exact=True).count
            if qdrant_count != sqlite_count:
                needs_reindex = True

        if needs_reindex:
            reindex()

    return _qdrant_client


def reindex():
    global _qdrant_client, _qdrant_initialized_dir
    if _qdrant_client is None:
        qdrant_url = os.environ.get("QDRANT_URL")
        if qdrant_url:
            _qdrant_client = QdrantClient(url=qdrant_url)
        else:
            qdrant_dir = get_storage_dir() / "qdrant"
            qdrant_dir.mkdir(parents=True, exist_ok=True)
            _qdrant_client = QdrantClient(path=str(qdrant_dir))
        _qdrant_initialized_dir = str(get_storage_dir())

    client = _qdrant_client
    coll_name = config.QDRANT_COLLECTION

    if client.collection_exists(coll_name):
        client.delete_collection(coll_name)

    client.create_collection(
        collection_name=coll_name,
        vectors_config=models.VectorParams(
            size=EMBEDDING_DIM,
            distance=models.Distance.COSINE,
        ),
    )

    conn = get_db()
    try:
        cursor = conn.execute("SELECT id, doc_id, embedding FROM chunks ORDER BY id")
        rows = cursor.fetchall()
    finally:
        conn.close()

    points = []
    for r in rows:
        emb = np.frombuffer(r["embedding"], dtype=np.float32).tolist()
        points.append(
            models.PointStruct(
                id=r["id"],
                vector=emb,
                payload={"doc_id": r["doc_id"], "chunk_id": r["id"]},
            )
        )

    batch_size = 256
    for i in range(0, len(points), batch_size):
        client.upsert(
            collection_name=coll_name,
            points=points[i : i + batch_size],
            wait=True,
        )

    print(f"Reindexed {len(points)} chunks into Qdrant collection '{coll_name}'.")
    invalidate_cache()


def add_document(filename: str, file_bytes: bytes) -> dict:
    if len(file_bytes) > MAX_FILE_SIZE:
        raise ValueError("File exceeds maximum allowed size of 20 MB")

    clean_filename = Path(filename).name
    ext = Path(clean_filename).suffix.lower()
    if ext not in (".pdf", ".txt", ".md"):
        raise ValueError("Only .pdf, .txt, and .md files are supported")

    # Run consistency check and ensure Qdrant client is ready BEFORE SQLite insert
    client = get_qdrant_client()

    sha256_hash = hashlib.sha256(file_bytes).hexdigest()

    conn = get_db()
    try:
        row = conn.execute(
            "SELECT id, filename, n_chunks FROM documents WHERE sha256 = ?",
            (sha256_hash,),
        ).fetchone()
        if row:
            return {
                "id": row["id"],
                "filename": row["filename"],
                "n_chunks": row["n_chunks"],
                "duplicate": True,
            }

        doc_id = uuid.uuid4().hex[:12]
        safe_name = re.sub(r"[^\w\.-]", "_", clean_filename)
        saved_name = f"{doc_id}_{safe_name}"
        uploads_dir = get_storage_dir() / "uploads"
        saved_path = uploads_dir / saved_name
        saved_path.write_bytes(file_bytes)

        extracted = loader.load_file(saved_path)
        if extracted is None or not extracted.get("text", "").strip():
            if saved_path.exists():
                saved_path.unlink()
            raise ValueError("No readable text found in this file")

        chunks = fixed_chunks(
            [{"doc_id": doc_id, "text": extracted["text"]}],
            chunk_size=config.CHUNK_SIZE,
            overlap=config.CHUNK_OVERLAP,
        )
        if not chunks:
            if saved_path.exists():
                saved_path.unlink()
            raise ValueError("No readable text found in this file")

        model = get_embedding_model()
        texts = [c["text"] for c in chunks]
        embeddings = model.encode(
            texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)

        created_at = datetime.now(timezone.utc).isoformat()
        chunk_ids = []
        with conn:
            conn.execute(
                "INSERT INTO documents (id, filename, sha256, n_chunks, created_at) VALUES (?, ?, ?, ?, ?)",
                (doc_id, clean_filename, sha256_hash, len(chunks), created_at),
            )
            for c, emb in zip(chunks, embeddings):
                cur = conn.execute(
                    "INSERT INTO chunks (doc_id, start, end, text, embedding) VALUES (?, ?, ?, ?, ?)",
                    (doc_id, c["start"], c["end"], c["text"], emb.tobytes()),
                )
                chunk_ids.append(cur.lastrowid)

        # Upsert ONLY the new chunks into Qdrant without reindexing
        points = [
            models.PointStruct(
                id=cid,
                vector=emb.tolist(),
                payload={"doc_id": doc_id, "chunk_id": cid},
            )
            for cid, emb in zip(chunk_ids, embeddings)
        ]
        if points:
            client.upsert(
                collection_name=config.QDRANT_COLLECTION,
                points=points,
                wait=True,
            )

        invalidate_cache()
        return {
            "id": doc_id,
            "filename": clean_filename,
            "n_chunks": len(chunks),
            "duplicate": False,
        }
    finally:
        conn.close()


def list_documents() -> List[dict]:
    conn = get_db()
    try:
        cursor = conn.execute(
            "SELECT id, filename, n_chunks, created_at FROM documents ORDER BY created_at DESC"
        )
        return [dict(row) for row in cursor.fetchall()]
    finally:
        conn.close()


def delete_document(doc_id: str) -> bool:
    conn = get_db()
    try:
        row = conn.execute("SELECT id FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if not row:
            return False

        with conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

        # Delete points from Qdrant
        client = get_qdrant_client()
        client.delete(
            collection_name=config.QDRANT_COLLECTION,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="doc_id",
                            match=models.MatchValue(value=doc_id),
                        )
                    ]
                )
            ),
            wait=True,
        )

        uploads_dir = get_storage_dir() / "uploads"
        for f in uploads_dir.glob(f"{doc_id}_*"):
            try:
                f.unlink()
            except OSError:
                pass

        invalidate_cache()
        return True
    finally:
        conn.close()


def search(
    query: str,
    k: int,
    doc_ids: Optional[List[str]] = None,
    hybrid: Optional[bool] = None,
) -> List[dict]:
    global _cached_bm25, _cached_bm25_storage_dir

    if hybrid is None:
        hybrid = config.USE_HYBRID

    current_storage_dir = str(get_storage_dir())
    if _cached_bm25_storage_dir != current_storage_dir:
        invalidate_cache()

    if doc_ids is not None and not doc_ids:
        return []

    cache_key = None if doc_ids is None else tuple(sorted(doc_ids))

    if cache_key in _cached_bm25:
        chunks_meta, bm25, chunk_id_to_idx = _cached_bm25[cache_key]
    else:
        conn = get_db()
        try:
            if doc_ids is None:
                cursor = conn.execute(
                    "SELECT c.id, c.doc_id, d.filename, c.start, c.end, c.text "
                    "FROM chunks c JOIN documents d ON c.doc_id = d.id ORDER BY c.id"
                )
            else:
                placeholders = ",".join("?" for _ in doc_ids)
                cursor = conn.execute(
                    f"SELECT c.id, c.doc_id, d.filename, c.start, c.end, c.text "
                    f"FROM chunks c JOIN documents d ON c.doc_id = d.id "
                    f"WHERE c.doc_id IN ({placeholders}) ORDER BY c.id",
                    doc_ids,
                )
            rows = cursor.fetchall()
        finally:
            conn.close()

        if not rows:
            return []

        chunks_meta = []
        chunk_id_to_idx = {}
        for idx, r in enumerate(rows):
            chunk_id_to_idx[r["id"]] = idx
            chunks_meta.append({
                "doc_id": r["doc_id"],
                "filename": r["filename"],
                "start": r["start"],
                "end": r["end"],
                "text": r["text"],
            })

        tokenized_corpus = [hybrid_mod.tokenize(c["text"]) for c in chunks_meta]
        bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

        _cached_bm25[cache_key] = (chunks_meta, bm25, chunk_id_to_idx)
        _cached_bm25_storage_dir = current_storage_dir

    if not chunks_meta:
        return []

    # Dense retrieval with Qdrant
    dense_limit = min(config.HYBRID_POOL, len(chunks_meta)) if hybrid else min(k, len(chunks_meta))
    if dense_limit <= 0:
        return []

    model = get_embedding_model()
    q_vec = model.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]
    q_vec_list = q_vec.tolist() if hasattr(q_vec, "tolist") else list(q_vec)

    query_filter = None
    if doc_ids is not None:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="doc_id",
                    match=models.MatchAny(any=list(doc_ids)),
                )
            ]
        )

    client = get_qdrant_client()
    q_res = client.query_points(
        collection_name=config.QDRANT_COLLECTION,
        query=q_vec_list,
        limit=dense_limit,
        query_filter=query_filter,
    )

    if not hybrid:
        results = []
        for p in q_res.points:
            if p.id in chunk_id_to_idx:
                idx = chunk_id_to_idx[p.id]
                results.append({
                    **chunks_meta[idx],
                    "score": float(p.score),
                })
        return results

    # Hybrid retrieval: Dense + BM25 with RRF
    dense_indices = [
        chunk_id_to_idx[p.id]
        for p in q_res.points
        if p.id in chunk_id_to_idx
    ]

    tokenized_query = hybrid_mod.tokenize(query)
    if bm25 is not None:
        bm25_scores = bm25.get_scores(tokenized_query)
        bm25_pool = min(config.HYBRID_POOL, len(chunks_meta))
        top_bm25_indices = np.argsort(-bm25_scores)[:bm25_pool].tolist()
    else:
        top_bm25_indices = []

    fused_indices = hybrid_mod.rrf_fuse(
        [dense_indices, top_bm25_indices], k=config.RRF_K
    )

    rrf_scores: Dict[int, float] = {}
    for ranking in [dense_indices, top_bm25_indices]:
        for rank, idx in enumerate(ranking, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (config.RRF_K + rank)

    return [
        {**chunks_meta[i], "score": float(rrf_scores.get(i, 0.0))}
        for i in fused_indices[:k]
    ]
