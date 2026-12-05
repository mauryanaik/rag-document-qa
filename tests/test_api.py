import os
import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

import api
from api import app
import config
import store


@pytest.fixture(autouse=True)
def fake_llm(monkeypatch):
    calls = {"count": 0}

    def _fake_generate(prompt: str) -> str:
        calls["count"] += 1
        return "Test answer [1]"

    monkeypatch.setattr(api.llm, "generate", _fake_generate)
    return calls


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    temp_storage = tmp_path_factory.mktemp("storage")
    os.environ["STORAGE_DIR"] = str(temp_storage)
    store.close()
    with TestClient(app) as test_client:
        yield test_client
    store.close()


def test_ask_empty_db(client):
    res = client.post("/ask", json={"question": "What is NLP?"})
    assert res.status_code == 400
    assert res.json()["detail"] == "Upload a document first."


def test_api_workflow(client, tmp_path):
    sample_file = tmp_path / "syllabus.txt"
    sample_file.write_text(
        "Syllabus topics for NLP include tokenization, syntactic parsing, "
        "semantic analysis, language models, and transformer architectures.",
        encoding="utf-8",
    )
    sample_bytes = sample_file.read_bytes()

    # 1. upload a document
    upload_res = client.post(
        "/documents",
        files={"file": (sample_file.name, sample_bytes, "text/plain")},
    )
    assert upload_res.status_code == 200
    doc_data = upload_res.json()
    assert "id" in doc_data
    assert doc_data["filename"] == sample_file.name
    assert doc_data["n_chunks"] > 0
    assert doc_data["duplicate"] is False
    doc_id = doc_data["id"]

    # 2. upload the same document again -> duplicate is True
    dup_res = client.post(
        "/documents",
        files={"file": (sample_file.name, sample_bytes, "text/plain")},
    )
    assert dup_res.status_code == 200
    dup_data = dup_res.json()
    assert dup_data["id"] == doc_id
    assert dup_data["duplicate"] is True

    # 3. list documents -> contains the uploaded document
    list_res = client.get("/documents")
    assert list_res.status_code == 200
    docs = list_res.json()
    assert any(d["id"] == doc_id for d in docs)

    # 4. ask a question -> response contains sources
    ask_res = client.post(
        "/ask",
        json={"question": "What topics are covered in the syllabus?", "doc_ids": [doc_id]},
    )
    assert ask_res.status_code == 200
    ask_data = ask_res.json()
    assert "sources" in ask_data
    assert isinstance(ask_data["sources"], list)
    assert len(ask_data["sources"]) > 0
    first_source = ask_data["sources"][0]
    assert first_source["doc_id"] == doc_id
    assert first_source["filename"] == sample_file.name
    assert "number" in first_source
    assert "text" in first_source

    # 5. delete the document -> 200, then 404 on second delete
    del_res = client.delete(f"/documents/{doc_id}")
    assert del_res.status_code == 200
    assert del_res.json() == {"deleted": True}

    del_res_again = client.delete(f"/documents/{doc_id}")
    assert del_res_again.status_code == 404
    assert del_res_again.json()["detail"] == "Document not found"

    # 6. upload a disallowed file type -> 400
    bad_res = client.post(
        "/documents",
        files={"file": ("malware.exe", b"binary content", "application/octet-stream")},
    )
    assert bad_res.status_code == 400
    assert "Only .pdf, .txt, and .md files are supported" in bad_res.json()["detail"]


def test_health(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_hybrid_search_and_cache_invalidation(client):
    text_content = (
        "First paragraph introduces basic concepts of astronomy and orbital mechanics in planetary systems.\n\n"
        "Second paragraph explores the linguistic roots of ancient European dialects and phonetic shifts.\n\n"
        "Third paragraph describes the rare and mystical creature zorbulax which lives in deep underground caverns.\n\n"
        "Fourth paragraph provides an overview of organic chemistry reaction mechanisms and synthesis pathways.\n"
    )

    upload_res = client.post(
        "/documents",
        files={"file": ("keywords.txt", text_content.encode("utf-8"), "text/plain")},
    )
    assert upload_res.status_code == 200
    doc_id = upload_res.json()["id"]

    try:
        # (a) store.search with hybrid=True returns the paragraph containing 'zorbulax' in the top 3
        hybrid_hits = store.search("zorbulax", k=3, hybrid=True)
        assert len(hybrid_hits) > 0
        assert any("zorbulax" in h["text"].lower() for h in hybrid_hits[:3])

        # (b) store.search with hybrid=False still works
        dense_hits = store.search("astronomy orbital mechanics", k=3, hybrid=False)
        assert len(dense_hits) > 0
        assert any("astronomy" in h["text"].lower() for h in dense_hits)

        # (c) deleting the document invalidates the caches, so that a later search returns no chunks from it
        del_res = client.delete(f"/documents/{doc_id}")
        assert del_res.status_code == 200

        later_hybrid_hits = store.search("zorbulax", k=5, hybrid=True)
        assert not any(h["doc_id"] == doc_id for h in later_hybrid_hits)

        later_dense_hits = store.search("zorbulax", k=5, hybrid=False)
        assert not any(h["doc_id"] == doc_id for h in later_dense_hits)
    finally:
        store.delete_document(doc_id)


def test_ask_rerank_options(client):
    text_content = (
        "Information retrieval systems can use dense retrieval, sparse BM25, or hybrid fusion.\n\n"
        "Cross-encoders score question-document pairs jointly for higher accuracy.\n\n"
        "Bi-encoders compute query and document embeddings separately for faster search.\n"
    )
    upload_res = client.post(
        "/documents",
        files={"file": ("rerank_test.txt", text_content.encode("utf-8"), "text/plain")},
    )
    assert upload_res.status_code == 200
    doc_id = upload_res.json()["id"]

    try:
        # POST /ask with rerank false
        res_no_rerank = client.post(
            "/ask",
            json={
                "question": "How do cross-encoders and bi-encoders differ?",
                "doc_ids": [doc_id],
                "rerank": False,
            },
        )
        assert res_no_rerank.status_code == 200
        data_no_rerank = res_no_rerank.json()
        assert "sources" in data_no_rerank
        assert isinstance(data_no_rerank["sources"], list)
        assert len(data_no_rerank["sources"]) > 0

        # POST /ask with rerank true
        res_rerank = client.post(
            "/ask",
            json={
                "question": "How do cross-encoders and bi-encoders differ?",
                "doc_ids": [doc_id],
                "rerank": True,
            },
        )
        assert res_rerank.status_code == 200
        data_rerank = res_rerank.json()
        assert "sources" in data_rerank
        assert isinstance(data_rerank["sources"], list)
        assert len(data_rerank["sources"]) > 0
    finally:
        client.delete(f"/documents/{doc_id}")


def test_qdrant_storage_and_reindex(client):
    import shutil
    import config

    # (a) after uploading a .txt file, Qdrant point count equals number of chunks in SQLite
    content1 = (
        "Machine learning models require training data to learn parameters.\n\n"
        "Supervised learning uses labeled inputs and target outputs.\n\n"
        "Unsupervised learning finds hidden patterns in unlabeled data.\n"
    )
    upload_res1 = client.post(
        "/documents",
        files={"file": ("doc_a.txt", content1.encode("utf-8"), "text/plain")},
    )
    assert upload_res1.status_code == 200
    doc_id_1 = upload_res1.json()["id"]
    n_chunks_1 = upload_res1.json()["n_chunks"]

    conn = store.get_db()
    try:
        sql_count_1 = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    finally:
        conn.close()
    assert sql_count_1 == n_chunks_1

    qdrant_client = store.get_qdrant_client()
    q_count_1 = qdrant_client.count(collection_name=config.QDRANT_COLLECTION, exact=True).count
    assert q_count_1 == sql_count_1

    # (c) a search with doc_ids set to one of two uploaded documents only returns chunks from that document
    content2 = (
        "Quantum computing uses qubits that can exist in superposition states.\n\n"
        "Quantum entanglement allows particles to share physical properties at a distance.\n"
    )
    upload_res2 = client.post(
        "/documents",
        files={"file": ("doc_b.txt", content2.encode("utf-8"), "text/plain")},
    )
    assert upload_res2.status_code == 200
    doc_id_2 = upload_res2.json()["id"]

    # search filtering on doc_id_1
    hits_doc1 = store.search("learning data patterns", k=10, doc_ids=[doc_id_1], hybrid=False)
    assert len(hits_doc1) > 0
    assert all(h["doc_id"] == doc_id_1 for h in hits_doc1)

    # search filtering on doc_id_2
    hits_doc2 = store.search("quantum qubits superposition", k=10, doc_ids=[doc_id_2], hybrid=False)
    assert len(hits_doc2) > 0
    assert all(h["doc_id"] == doc_id_2 for h in hits_doc2)

    # (d) deleting the Qdrant folder and creating a new store instance triggers reindex and a search still returns results
    store.close()
    qdrant_dir = store.get_storage_dir() / "qdrant"
    if qdrant_dir.exists():
        shutil.rmtree(qdrant_dir)

    new_q_client = store.get_qdrant_client()
    conn = store.get_db()
    try:
        total_sql_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    finally:
        conn.close()
    assert new_q_client.count(collection_name=config.QDRANT_COLLECTION, exact=True).count == total_sql_chunks

    reindexed_hits = store.search("quantum", k=5, hybrid=True)
    assert len(reindexed_hits) > 0
    assert any(h["doc_id"] == doc_id_2 for h in reindexed_hits)

    # (b) after deleting the document, point count is 0
    del1 = client.delete(f"/documents/{doc_id_1}")
    assert del1.status_code == 200
    del2 = client.delete(f"/documents/{doc_id_2}")
    assert del2.status_code == 200

    final_count = store.get_qdrant_client().count(collection_name=config.QDRANT_COLLECTION, exact=True).count
    assert final_count == 0


def test_ask_uses_fake_llm(client, fake_llm, tmp_path):
    sample_file = tmp_path / "sample_fake_llm.txt"
    sample_file.write_text(
        "Reciprocal Rank Fusion combines dense vector search and sparse BM25 rankings.",
        encoding="utf-8",
    )
    upload_res = client.post(
        "/documents",
        files={"file": (sample_file.name, sample_file.read_bytes(), "text/plain")},
    )
    assert upload_res.status_code == 200
    doc_id = upload_res.json()["id"]

    try:
        res = client.post(
            "/ask",
            json={"question": "How does Reciprocal Rank Fusion work?", "doc_ids": [doc_id]},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["answer"] == "Test answer [1]"
        assert isinstance(data["sources"], list)
        assert len(data["sources"]) > 0
        assert fake_llm["count"] == 1
    finally:
        client.delete(f"/documents/{doc_id}")


def test_ask_llm_unavailable_fallback(client, monkeypatch, tmp_path):
    sample_file = tmp_path / "sample_fallback.txt"
    sample_file.write_text(
        "Cross-encoders jointly encode the query and candidate chunk for reranking.",
        encoding="utf-8",
    )
    upload_res = client.post(
        "/documents",
        files={"file": (sample_file.name, sample_file.read_bytes(), "text/plain")},
    )
    assert upload_res.status_code == 200
    doc_id = upload_res.json()["id"]

    def _failing_generate(prompt: str) -> str:
        raise RuntimeError(
            "The language model is busy or unavailable right now. Please try again in a minute."
        )

    monkeypatch.setattr(api.llm, "generate", _failing_generate)

    try:
        res = client.post(
            "/ask",
            json={"question": "How do cross-encoders work?", "doc_ids": [doc_id]},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["answer"] is None
        assert "overloaded" in (data["note"] or "").lower()
        assert isinstance(data["sources"], list)
        assert len(data["sources"]) > 0
    finally:
        client.delete(f"/documents/{doc_id}")


def test_ask_api_key_rejected(client, monkeypatch, tmp_path):
    sample_file = tmp_path / "sample_key_rejected.txt"
    sample_file.write_text(
        "Dense retrieval embeds documents into vectors for nearest neighbor search.",
        encoding="utf-8",
    )
    upload_res = client.post(
        "/documents",
        files={"file": (sample_file.name, sample_file.read_bytes(), "text/plain")},
    )
    assert upload_res.status_code == 200
    doc_id = upload_res.json()["id"]

    def _rejected_generate(prompt: str) -> str:
        raise RuntimeError("API key rejected for gemini. Check it in .env.")

    monkeypatch.setattr(api.llm, "generate", _rejected_generate)

    try:
        res = client.post(
            "/ask",
            json={"question": "What is dense retrieval?", "doc_ids": [doc_id]},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["answer"] is None
        assert "API key rejected" in (data["note"] or "")
        assert isinstance(data["sources"], list)
        assert len(data["sources"]) > 0
    finally:
        client.delete(f"/documents/{doc_id}")


def test_no_repeated_reindex_during_uploads(tmp_path, monkeypatch):
    import shutil

    temp_storage = tmp_path / "fresh_storage"
    os.environ["STORAGE_DIR"] = str(temp_storage)
    store.close()

    reindex_calls = 0
    original_reindex = store.reindex

    def counting_reindex():
        nonlocal reindex_calls
        reindex_calls += 1
        return original_reindex()

    monkeypatch.setattr(store, "reindex", counting_reindex)

    try:
        # Upload first file
        content1 = "Document 1 explains vector databases and approximate nearest neighbor search algorithms.\n"
        res1 = store.add_document("doc1.txt", content1.encode("utf-8"))
        assert res1["n_chunks"] > 0

        # (a) reindex is not called during uploads
        assert reindex_calls == 0

        # (b) after each upload, Qdrant point count equals SQLite chunk count
        conn = store.get_db()
        try:
            sql_count_1 = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        finally:
            conn.close()
        q_client = store.get_qdrant_client()
        q_count_1 = q_client.count(collection_name=config.QDRANT_COLLECTION, exact=True).count
        assert q_count_1 == sql_count_1
        assert q_count_1 == res1["n_chunks"]

        # Upload second file
        content2 = "Document 2 discusses sparse lexical search with BM25 and inverted indices.\n"
        res2 = store.add_document("doc2.txt", content2.encode("utf-8"))
        assert res2["n_chunks"] > 0

        # (a) reindex is not called during second upload either
        assert reindex_calls == 0

        # (b) after second upload, point count equals SQLite count
        conn = store.get_db()
        try:
            sql_count_2 = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        finally:
            conn.close()
        q_count_2 = q_client.count(collection_name=config.QDRANT_COLLECTION, exact=True).count
        assert q_count_2 == sql_count_2
        assert q_count_2 == res1["n_chunks"] + res2["n_chunks"]

        # (c) deleting the Qdrant folder and creating a new store instance triggers exactly one reindex at first use
        store.close()
        qdrant_dir = temp_storage / "qdrant"
        if qdrant_dir.exists():
            shutil.rmtree(qdrant_dir)

        # Creating new store instance / first use triggers exactly one reindex
        assert reindex_calls == 0
        new_q_client = store.get_qdrant_client()
        assert reindex_calls == 1

        # verify point count restored
        restored_count = new_q_client.count(collection_name=config.QDRANT_COLLECTION, exact=True).count
        assert restored_count == sql_count_2

        # verify searches work
        hits = store.search("approximate nearest neighbor", k=5, hybrid=True)
        assert len(hits) > 0
        assert any("vector databases" in h["text"].lower() for h in hits)
    finally:
        store.close()




