import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

src_dir = Path(__file__).resolve().parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

import answer
import config
import llm
from reranker import Reranker
import store

_reranker = None


def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = Reranker()
    return _reranker


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(title="RAG QA Bot API", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str
    doc_ids: Optional[List[str]] = None
    rerank: Optional[bool] = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/documents")
async def upload_document(file: UploadFile = File(...)):
    filename = file.filename or "upload"
    try:
        content = await file.read()
        result = store.add_document(filename, content)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/documents")
def get_documents():
    return store.list_documents()


@app.delete("/documents/{id}")
def remove_document(id: str):
    deleted = store.delete_document(id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"deleted": True}


@app.post("/ask")
def ask(req: AskRequest):
    all_docs = store.list_documents()
    if not all_docs:
        raise HTTPException(status_code=400, detail="Upload a document first.")

    effective_rerank = req.rerank if req.rerank is not None else config.USE_RERANK
    k_retrieve = config.CANDIDATES if effective_rerank else config.TOP_K
    hits = store.search(
        req.question, k=k_retrieve, doc_ids=req.doc_ids, hybrid=config.USE_HYBRID
    )

    if effective_rerank and hits:
        reranker = get_reranker()
        top_chunks = reranker.rerank(req.question, hits, top_k=config.TOP_K)
    else:
        top_chunks = hits[:config.TOP_K]

    prompt = answer.build_prompt(req.question, top_chunks)

    sources = [
        {
            "number": idx,
            "doc_id": chunk["doc_id"],
            "filename": chunk.get("filename"),
            "start": chunk.get("start"),
            "end": chunk.get("end"),
            "text": chunk["text"],
        }
        for idx, chunk in enumerate(top_chunks, start=1)
    ]

    try:
        answer_text = llm.generate(prompt).strip()
        return {
            "answer": answer_text,
            "sources": sources,
            "note": None,
        }
    except RuntimeError as e:
        msg = str(e)
        note = (
            msg
            if msg.startswith("API key rejected")
            else "All models overloaded, try again shortly"
        )
        return {
            "answer": None,
            "sources": sources,
            "note": note,
        }

