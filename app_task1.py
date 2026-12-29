import os, io, uuid
from contextlib import asynccontextmanager
from typing import Optional, List
from fastapi import FastAPI, HTTPException, Depends, Security, UploadFile, File, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
import chromadb, fitz
from docx import Document

API_KEY = "my-secret-api-key-123"
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

async def verify_api_key(key: str = Security(api_key_header)):
    if key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API Key")

class SearchReq(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=20)
    doc_type: Optional[str] = None
    source: Optional[str] = None
    min_score: float = Field(0.0, ge=0.0, le=1.0)

class BatchSearchReq(BaseModel):
    queries: List[str] = Field(..., min_length=1, max_length=20)
    top_k: int = Field(5, ge=1, le=20)
    doc_type: Optional[str] = None
    source: Optional[str] = None
    min_score: float = Field(0.0, ge=0.0, le=1.0)

resources = {}

def extract_chunks(filename: str, content: bytes):
    ext = os.path.splitext(filename)[1].lower()
    allowed = {".pdf": "PDF", ".docx": "DOCX", ".txt": "TXT"}
    if ext not in allowed:
        raise HTTPException(status_code=415, detail="Unsupported file type")
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")

    doc_type = allowed[ext]
    units = []
    try:
        if ext == ".pdf":
            doc = fitz.open(stream=content, filetype="pdf")
            if doc.is_encrypted:
                raise HTTPException(status_code=400, detail="Encrypted PDF")
            units = [{"page": i + 1, "section": f"Page {i+1}", "text": p.get_text().strip()} for i, p in enumerate(doc) if p.get_text().strip()]
        elif ext == ".docx":
            doc = Document(io.BytesIO(content))
            units = [{"page": i + 1, "section": "Body", "text": p.text.strip()} for i, p in enumerate(doc.paragraphs) if p.text.strip()]
        elif ext == ".txt":
            parts = [p.strip() for p in content.decode("utf-8", errors="replace").split("\n\n") if p.strip()]
            units = [{"page": i + 1, "section": f"Section {i+1}", "text": p} for i, p in enumerate(parts)]
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Parse error: {e}")

    if not units:
        raise HTTPException(status_code=400, detail="No extractable text")
    return doc_type, units

@asynccontextmanager
async def lifespan(app: FastAPI):
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    col = chromadb.Client().get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})
    sample_texts = [
        "Employees are entitled to 20 days of paid annual leave per calendar year.",
        "All production API keys must be rotated every 90 days."
    ]
    col.add(
        ids=["s1", "s2"],
        embeddings=embedder.encode(sample_texts, normalize_embeddings=True).tolist(),
        documents=sample_texts,
        metadatas=[
            {"source": "leave_policy.pdf", "doc_type": "PDF", "page": 4, "section": "Annual Leave"},
            {"source": "security_guidelines.pdf", "doc_type": "PDF", "page": 2, "section": "Security"}
        ]
    )
    resources["embedder"] = embedder
    resources["collection"] = col
    yield
    resources.clear()

app = FastAPI(title="Search API Task 2", lifespan=lifespan)

def get_col():
    col = resources.get("collection")
    if col is None:
        raise HTTPException(status_code=503, detail="Vector storage unavailable")
    return col

@app.get("/health")
async def health():
    col = get_col()
    return {"status": "healthy", "chunks": col.count()}

@app.get("/documents", dependencies=[Depends(verify_api_key)])
async def list_docs():
    col = get_col()
    metas = col.get(include=["metadatas"]).get("metadatas", [])
    sources = sorted({m["source"] for m in metas})
    return {"total": len(sources), "documents": sources}

@app.post("/documents", status_code=201, dependencies=[Depends(verify_api_key)])
async def upload_doc(file: UploadFile = File(...)):
    content = await file.read()
    filename = file.filename or "doc.txt"
    doc_type, units = extract_chunks(filename, content)
    col = get_col()
    try:
        old = col.get(where={"source": filename}).get("ids", [])
        if old:
            col.delete(ids=old)
        texts = [u["text"] for u in units]
        metas = [{"source": filename, "doc_type": doc_type, "page": u["page"], "section": u["section"]} for u in units]
        ids = [f"{filename}_{uuid.uuid4().hex[:8]}" for _ in units]
        embs = resources["embedder"].encode(texts, normalize_embeddings=True).tolist()
        col.add(ids=ids, embeddings=embs, documents=texts, metadatas=metas)
        return {"source": filename, "doc_type": doc_type, "chunks_indexed": len(texts)}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Storage failure: {e}")

@app.delete("/documents/{source}", dependencies=[Depends(verify_api_key)])
async def delete_doc(source: str):
    col = get_col()
    try:
        ids = col.get(where={"source": source}).get("ids", [])
        if not ids:
            raise HTTPException(status_code=404, detail="Document not found")
        col.delete(ids=ids)
        return {"source": source, "chunks_deleted": len(ids)}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Storage failure: {e}")

def make_filter(doc_type: Optional[str], source: Optional[str]):
    conds = []
    if doc_type: conds.append({"doc_type": doc_type.upper()})
    if source: conds.append({"source": source})
    return conds[0] if len(conds) == 1 else ({"$and": conds} if len(conds) > 1 else None)

@app.post("/search", dependencies=[Depends(verify_api_key)])
async def search(req: SearchReq):
    col = get_col()
    try:
        q_emb = resources["embedder"].encode([req.query], normalize_embeddings=True).tolist()
        res = col.query(query_embeddings=q_emb, n_results=req.top_k, where=make_filter(req.doc_type, req.source))
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Search storage failure: {e}")

    out = []
    for txt, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        score = round(max(0.0, min(1.0, 1.0 - dist)), 4)
        if score >= req.min_score:
            out.append({"source": meta["source"], "page": meta["page"], "section": meta["section"], "score": score, "text": txt})
    return {"results": out}

@app.post("/search/batch", dependencies=[Depends(verify_api_key)])
async def batch_search(req: BatchSearchReq):
    col = get_col()
    try:
        q_embs = resources["embedder"].encode(req.queries, normalize_embeddings=True).tolist()
        res = col.query(query_embeddings=q_embs, n_results=req.top_k, where=make_filter(req.doc_type, req.source))
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Batch storage failure: {e}")

    batch_out = []
    for i in range(len(req.queries)):
        items = []
        for txt, meta, dist in zip(res["documents"][i], res["metadatas"][i], res["distances"][i]):
            score = round(max(0.0, min(1.0, 1.0 - dist)), 4)
            if score >= req.min_score:
                items.append({"source": meta["source"], "page": meta["page"], "section": meta["section"], "score": score, "text": txt})
        batch_out.append({"results": items})
    return {"batch_results": batch_out}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app_task1:app", host="0.0.0.0", port=8000, reload=True)
