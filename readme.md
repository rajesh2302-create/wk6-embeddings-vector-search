# 🔍 Semantic Document Search Engine

A FastAPI + ChromaDB semantic search service supporting multi-format document ingestion (`.pdf`, `.docx`, `.txt`), metadata filtering, batch search, and retrieval evaluation.

---

## 🏗️ Architecture Diagram

```text
[Client / Web UI / Swagger Docs]
         │
         ├──► POST /documents (PDF, DOCX, TXT) ──► Extract & Chunk ──► SentenceTransformer ──► [ChromaDB]
         │                                                               (all-MiniLM-L6-v2)
         ├──► POST /search & /search/batch ───────► Embed Query ──────► Cosine Search + Filters ──► Ranked Results
         │
         └──► DELETE /documents/{source} ─────────► Remove Chunks by Metadata
```

---

## ⚙️ Setup & Installation

```bash
# 1. Install dependencies
pip install fastapi uvicorn sentence-transformers chromadb pymupdf python-docx python-multipart pytest httpx numpy

# 2. Run the FastAPI server
python app_task1.py
```
* **Swagger API Docs:** `http://127.0.0`
* **Bonus Search Web UI:** `http://127.0.0`
* **API Key Header:** `X-API-Key: my-secret-api-key-123`

---

## 📥 How to Index & Search (API Examples)

### 1. Upload & Index a Document (`POST /documents`)
```bash
curl -X POST http://127.0.0 \
  -H "X-API-Key: my-secret-api-key-123" \
  -F "file=@leave_policy.pdf"
```

### 2. Semantic Search with Filters (`POST /search`)
```bash
curl -X POST http://127.0.0 \
  -H "Content-Type: application/json" \
  -H "X-API-Key: my-secret-api-key-123" \
  -d '{"query": "annual leave days", "top_k": 3, "doc_type": "PDF", "min_score": 0.4}'
```

### 3. Delete a Document (`DELETE /documents/{source}`)
```bash
curl -X DELETE http://127.0.0 \
  -H "X-API-Key: my-secret-api-key-123"
```

---

## 📊 Evaluation & Latency Results

### Endpoint & Latency Summary (20 Queries)
* **p50 Latency:** `30.37 ms` | **p95 Latency:** `39.01 ms`
* **Pytest Suite (`test_task2.py`):** `7 passed` (`200`, `201`, `400`, `401`, `404`, `415`, `503`)

### Retrieval Evaluation (`task3_eval.py` — 20 Queries)

| Experiment Config | Chunks | Hit@1 | Hit@3 | Hit@5 | MRR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Config A (Coarse: 30 words)** | 15 | 1.00 | 1.00 | 1.00 | 1.00 |
| **Config B (Fine: 10 words / 3 overlap)** | 39 | 0.95 | 1.00 | 1.00 | 0.97 |

---

## ⚠️ Limitations
1. **Scanned PDFs:** Image-only PDFs without an OCR text layer return `400 Bad Request`.
2. **In-Memory ChromaDB:** Current `chromadb.Client()` resets on server restart (use `PersistentClient` for production).
3. **Dense-Only Retrieval:** Exact keyword/acronym queries (e.g., `"wfh"`) have lower similarity scores than hybrid BM25 + dense search.
complete