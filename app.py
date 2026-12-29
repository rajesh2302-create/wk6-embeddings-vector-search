import os
from contextlib import asynccontextmanager
from typing import Optional, List
from fastapi import FastAPI, HTTPException, Depends, Security, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
import chromadb

# ==============================================================================
# 1. CONFIGURATION & API KEY SECURITY
# ==============================================================================
API_KEY = os.getenv("SEARCH_API_KEY", "my-secret-api-key-123")
API_KEY_NAME = "X-API-Key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)


async def verify_api_key(api_key: str = Security(api_key_header)):
    """Validates the X-API-Key header on protected endpoints."""
    if api_key != API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API Key. Pass 'X-API-Key' in headers.",
        )
    return api_key


# ==============================================================================
# 2. PYDANTIC REQUEST & RESPONSE MODELS
# ==============================================================================
class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Search query text")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of results (1-20)")
    doc_type: Optional[str] = Field(default=None, description="Filter by type (e.g., PDF, DOCX, TXT)")
    source: Optional[str] = Field(default=None, description="Filter by exact filename (e.g., leave_policy.pdf)")
    min_score: float = Field(default=0.0, ge=0.0, le=1.0, description="Minimum cosine similarity score (0.0 to 1.0)")


class SearchResultItem(BaseModel):
    source: str
    page: int
    section: str
    score: float
    text: str


class SearchResponse(BaseModel):
    results: List[SearchResultItem]


# ==============================================================================
# 3. STARTUP RESOURCE LOADING (LIFESPAN) & SAMPLE INDEXING
# ==============================================================================
resources = {}


def seed_sample_vector_db(collection, embedder):
    """Populates an in-memory ChromaDB collection with sample chunks if empty."""
    if collection.count() > 0:
        return

    sample_chunks = [
        {
            "id": "chunk_1",
            "text": "Employees are entitled to 20 days of paid annual leave per calendar year. Leave requests must be submitted 7 days in advance.",
            "metadata": {"source": "leave_policy.pdf", "doc_type": "PDF", "page": 4, "section": "Annual Leave"},
        },
        {
            "id": "chunk_2",
            "text": "Sick leave up to 10 days is covered with medical certificate submission for absences exceeding 2 consecutive days.",
            "metadata": {"source": "leave_policy.pdf", "doc_type": "PDF", "page": 5, "section": "Sick Leave"},
        },
        {
            "id": "chunk_3",
            "text": "Remote work is permitted up to 3 days a week upon manager approval and reliable internet availability.",
            "metadata": {"source": "hr_handbook_01.docx", "doc_type": "DOCX", "page": 1, "section": "Hybrid Work Policy"},
        },
        {
            "id": "chunk_4",
            "text": "All production API keys must be rotated every 90 days and stored in an encrypted vault.",
            "metadata": {"source": "security_guidelines.pdf", "doc_type": "PDF", "page": 2, "section": "Access Control"},
        },
        {
            "id": "chunk_5",
            "text": "Version 2.4 introduces faster vector indexing and support for metadata filtering across document types.",
            "metadata": {"source": "release_notes.txt", "doc_type": "TXT", "page": 1, "section": "Changelog"},
        },
    ]

    texts = [item["text"] for item in sample_chunks]
    embeddings = embedder.encode(texts, normalize_embeddings=True).tolist()

    collection.add(
        ids=[item["id"] for item in sample_chunks],
        embeddings=embeddings,
        documents=texts,
        metadatas=[item["metadata"] for item in sample_chunks],
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load embedding model & ChromaDB once at startup
    print("Loading embedding model at startup...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    # Use cosine similarity space so distance converts cleanly to similarity score
    chroma_client = chromadb.Client()
    collection = chroma_client.get_or_create_collection(
        name="company_docs",
        metadata={"hnsw:space": "cosine"},
    )

    seed_sample_vector_db(collection, embedder)

    resources["embedder"] = embedder
    resources["collection"] = collection
    print("Startup complete. API ready!")
    yield
    resources.clear()


app = FastAPI(
    title="Semantic Document Search API",
    version="1.0.0",
    lifespan=lifespan,
)


# ==============================================================================
# 4. ENDPOINTS: /health, /documents, /search
# ==============================================================================
@app.get("/health", tags=["System"])
async def health_check():
    """Public health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": "embedder" in resources,
        "indexed_chunks": resources["collection"].count() if "collection" in resources else 0,
    }


@app.get("/documents", dependencies=[Depends(verify_api_key)], tags=["Documents"])
async def list_documents():
    """Returns a unique list of all indexed documents and their metadata."""
    collection = resources["collection"]
    all_data = collection.get(include=["metadatas"])

    docs_map = {}
    for meta in all_data.get("metadatas", []):
        src = meta.get("source")
        if src not in docs_map:
            docs_map[src] = {
                "source": src,
                "doc_type": meta.get("doc_type"),
                "chunks_count": 0,
            }
        docs_map[src]["chunks_count"] += 1

    return {
        "total_documents": len(docs_map),
        "documents": list(docs_map.values()),
    }


@app.post("/search", response_model=SearchResponse, dependencies=[Depends(verify_api_key)], tags=["Search"])
async def semantic_search(request: SearchRequest):
    """Performs semantic vector search with metadata filters and min_score threshold."""
    embedder: SentenceTransformer = resources["embedder"]
    collection = resources["collection"]

    # 1. Embed the incoming query
    query_embedding = embedder.encode([request.query], normalize_embeddings=True).tolist()

    # 2. Build ChromaDB metadata filter if optional filters are provided
    filter_conditions = []
    if request.doc_type:
        filter_conditions.append({"doc_type": request.doc_type.upper()})
    if request.source:
        filter_conditions.append({"source": request.source})

    where_filter = None
    if len(filter_conditions) == 1:
        where_filter = filter_conditions[0]
    elif len(filter_conditions) > 1:
        where_filter = {"$and": filter_conditions}

    # 3. Query Vector DB
    raw_results = collection.query(
        query_embeddings=query_embedding,
        n_results=request.top_k,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

    # 4. Format, compute cosine similarity score, and filter by min_score
    formatted_results: List[SearchResultItem] = []

    if raw_results["documents"] and raw_results["documents"][0]:
        docs = raw_results["documents"][0]
        metas = raw_results["metadatas"][0]
        distances = raw_results["distances"][0]

        for doc_text, meta, dist in zip(docs, metas, distances):
            # In Chroma cosine space, distance = 1 - cosine_similarity
            similarity_score = round(max(0.0, min(1.0, 1.0 - dist)), 4)

            if similarity_score >= request.min_score:
                formatted_results.append(
                    SearchResultItem(
                        source=meta.get("source", "unknown"),
                        page=meta.get("page", 1),
                        section=meta.get("section", "General"),
                        score=similarity_score,
                        text=doc_text,
                    )
                )

    return SearchResponse(results=formatted_results)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
